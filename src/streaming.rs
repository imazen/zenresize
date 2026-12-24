//! Row-at-a-time streaming resize state machine.
//!
//! The streaming resizer uses vertical-first architecture with lazy pull-based
//! output production and natural backpressure:
//!
//! 1. `push_row()`: Linearize + premultiply the input row, cache it in the ring buffer
//! 2. `next_output_row()`: Lazily V-filter → H-filter one output row when enough cached rows exist
//! 3. Caller MUST drain all available output between `push_row` calls (ring buffer contract)
//!
//! V-first runs the H-filter only on output rows (not input rows), reducing H-filter
//! calls from `in_height` to `out_height` for downscaling.
//!
//! # Backpressure Contract
//!
//! The ring buffer has `max_taps + 2` slots. The caller MUST drain all
//! available output rows between `push_row` calls.
//!
//! ```ignore
//! // Single-row API:
//! for row in input_rows {
//!     resizer.push_row(row)?;
//!     while let Some(output) = resizer.next_output_row() {
//!         encoder.write_row(output);
//!     }
//! }
//! let remaining = resizer.finish();
//! for _ in 0..remaining {
//!     encoder.write_row(resizer.next_output_row().unwrap());
//! }
//!
//! // Batch API (for multi-row decode buffers):
//! let available = resizer.push_rows(&buf, stride, rows_read)?;
//! for _ in 0..available {
//!     encoder.write_row(resizer.next_output_row().unwrap());
//! }
//! ```

#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec, vec::Vec};

use crate::color;
use crate::composite::{self, Background, CompositeError, NoBackground};
use crate::filter::InterpolationDetails;
use crate::math::f64_ceil;
use crate::pixel::{ConfigError, ResizeConfig};
use crate::simd;
use crate::transfer::{Bt709, Hlg, Pq, Srgb, TransferCurve};
use crate::weights::{F32WeightTable, I16WeightTable};
use whereat::{At, ResultAtExt, at};
use zenpixels::{AlphaMode, SampleType, Transfer};

// WASM has no f16 arithmetic. Store the same half-rounded values widened
// once at ingress, rather than decoding the same samples for every tap.
#[cfg(target_arch = "wasm32")]
type FloatCacheSample = f32;
#[cfg(not(target_arch = "wasm32"))]
type FloatCacheSample = u16;

// Sixteen samples cover the widest enabled RGB8 bulk converter.
const RGB_F16_ROW_ALIGN: usize = 16;
const WASM_CACHE_ROW_ALIGN: usize = 32;
const GRAY_ALPHA_F16_ROW_ALIGN: usize = 64;

/// Estimate the maximum filter tap count for a given dimension and filter.
///
/// Used to decide whether the i16 integer pipeline would accumulate
/// unacceptable rounding error (falling back to f32 when taps are too many).
fn estimate_max_taps(in_size: u32, out_size: u32, filter: &InterpolationDetails) -> usize {
    let scale = out_size as f64 / in_size as f64;
    let downscale_factor = scale.min(1.0);
    // filter.window already incorporates blur
    let effective_window = filter.window / downscale_factor;
    // +2 margin for rounding and edge trimming variation
    f64_ceil(2.0 * effective_window) as usize + 2
}

/// Create an `InterpolationDetails` from a filter enum, applying all config modifiers
/// (kernel_width_scale and lobe_ratio).
fn create_filter_details(
    filter_enum: crate::filter::Filter,
    config: &ResizeConfig,
) -> InterpolationDetails {
    let mut filter = InterpolationDetails::create(filter_enum);
    if let Some(scale) = config.kernel_width_scale {
        filter = filter.with_blur(scale);
    }
    match &config.lobe_ratio {
        crate::pixel::LobeRatio::Natural => {}
        crate::pixel::LobeRatio::Exact(r) => filter = filter.with_lobe_ratio(*r),
        crate::pixel::LobeRatio::SharpenPercent(p) => filter = filter.with_sharpen_percent(*p),
    }
    filter
}

/// Select the appropriate filter for a given axis based on whether it is
/// upscaling or downscaling.
/// Select the filter for the entire resize operation based on net area change.
///
/// The up/down filter choice is made ONCE for the whole operation, not per-axis.
/// Both H and V passes use the same selected filter. This avoids directional
/// artifacts from mismatched filters on different axes (e.g., fitting 1000x500
/// into 800x800 is a net downscale — both axes should use the down filter even
/// though V is technically upscaling).
pub(crate) fn resolve_filter(config: &ResizeConfig) -> InterpolationDetails {
    let in_area = config.in_width as u64 * config.in_height as u64;
    let out_area = config.out_width as u64 * config.out_height as u64;
    let filter_enum = if out_area > in_area {
        // Net upscale — use up_filter if set, otherwise default filter
        config.up_filter.unwrap_or(config.filter)
    } else {
        // Net downscale or identity — always use the main filter
        config.filter
    };
    create_filter_details(filter_enum, config)
}

#[inline]
fn select_streaming_path(
    config: &ResizeConfig,
    filter: &InterpolationDetails,
    active_composite: bool,
) -> StreamingPath {
    let channels = config.channels();
    let needs_premul = config.needs_premultiply();
    let resize_in_w = config.resize_in_width();
    let resize_in_h = config.resize_in_height();
    // Path selection: mirrors fullframe Resizer paths 0/1.
    // I16Srgb: identity transfer (no linearization), u8 4ch.
    // I16Linear: sRGB→linear via compile-time LUTs, u8 4ch, no premul.
    // Both i16 paths hardcode their transfer functions, so they require
    // exact match — any other transfer (BT.709, PQ, HLG) goes to f32.
    let input_tf = config.effective_input_transfer();
    let output_tf = config.effective_output_transfer();
    let is_u8_io = config.input.layout().sample() == SampleType::U8
        && config.output.layout().sample() == SampleType::U8;
    // Positive adjusted weights sum to 1/(1-r). Near r=1/2 a coefficient
    // can reach the Q14 limit. Reserve a step for largest-remainder
    // correction; use f32 rather than saturating the rounded coefficient.
    let integer_lobes_fit = filter
        .lobe_ratio_goal
        .is_none_or(|r| (r as f64) < crate::weights::MAX_I16_LOBE_RATIO);
    let path = if integer_lobes_fit
        && !active_composite
        && is_u8_io
        && input_tf == Transfer::Linear
        && output_tf == Transfer::Linear
        && channels == 4
    {
        StreamingPath::I16Srgb
    } else if integer_lobes_fit
        && !active_composite
        && is_u8_io
        && input_tf == Transfer::Srgb
        && output_tf == Transfer::Srgb
        && channels == 4
        && !needs_premul
    {
        StreamingPath::I16Linear
    } else {
        StreamingPath::F32
    };

    // i16 precision guard: fall back to f32 when filter tap count is high
    // enough that integer rounding error accumulates beyond acceptable levels.
    //
    // The i16 pipeline rounds to i16 after the H-filter, then the V-filter
    // accumulates these rounded values. With many taps (heavy downscale),
    // the double-rounding error grows. For I16Linear, the sRGB delinearization
    // curve amplifies small linear errors into large u8 errors in darks.
    //
    // Thresholds chosen from measured max diff vs f32 reference:
    //   I16Srgb: ≤7 u8 at ≤2x, acceptable up to ~8x downscale
    //   I16Linear: up to 43 u8 at 2x, use only for ≤2x downscale
    match path {
        StreamingPath::I16Linear => {
            let h_taps = estimate_max_taps(resize_in_w, config.out_width, filter);
            let v_taps = estimate_max_taps(resize_in_h, config.out_height, filter);
            // 14 taps ≈ Lanczos3 at 2.3x downscale
            if h_taps.max(v_taps) > 14 {
                StreamingPath::F32
            } else {
                StreamingPath::I16Linear
            }
        }
        StreamingPath::I16Srgb => {
            let h_taps = estimate_max_taps(resize_in_w, config.out_width, filter);
            let v_taps = estimate_max_taps(resize_in_h, config.out_height, filter);
            // 50 taps ≈ Lanczos3 at 8x downscale
            if h_taps.max(v_taps) > 50 {
                StreamingPath::F32
            } else {
                StreamingPath::I16Srgb
            }
        }
        StreamingPath::F32 => StreamingPath::F32,
    }
}

#[cfg(feature = "convert")]
pub(crate) fn row_cache_sample_bytes(
    config: &ResizeConfig,
    filter: &InterpolationDetails,
) -> usize {
    match select_streaming_path(config, filter, false) {
        StreamingPath::F32 => core::mem::size_of::<FloatCacheSample>(),
        StreamingPath::I16Srgb | StreamingPath::I16Linear => core::mem::size_of::<i16>(),
    }
}

/// Post-resize orientation transform.
///
/// Applied after resize completes. For streaming, this means the resizer
/// buffers output rows internally and applies the transform before serving.
///
/// Variants match EXIF orientation values 1–8 and the `Orientation` enum
/// from `zenlayout`, but this type is always available (no feature gate).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrientOutput {
    /// No transform (EXIF 1).
    #[default]
    Identity,
    /// Horizontal flip — mirror each row (EXIF 2).
    /// Applied per-row; no buffering needed.
    FlipH,
    /// 180° rotation (EXIF 3).
    Rotate180,
    /// Vertical flip — reverse row order (EXIF 4).
    FlipV,
    /// Transpose — reflect over main diagonal (EXIF 5).
    Transpose,
    /// 90° clockwise rotation (EXIF 6).
    Rotate90,
    /// Reflect over anti-diagonal (EXIF 7).
    Transverse,
    /// 270° clockwise (90° counter-clockwise) rotation (EXIF 8).
    Rotate270,
}

impl OrientOutput {
    /// Whether this orientation swaps width and height.
    #[inline]
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270
        )
    }

    /// Whether this is a no-op.
    #[inline]
    pub const fn is_identity(self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Whether every row `y` stays at row index `y` (can be applied per-row without
    /// buffering the full image).
    #[inline]
    #[doc(alias = "is_row_local")]
    pub const fn keeps_row_index(self) -> bool {
        matches!(self, Self::Identity | Self::FlipH)
    }

    /// Compute output dimensions after applying this orientation.
    #[inline]
    pub const fn output_dimensions(self, w: u32, h: u32) -> (u32, u32) {
        if self.swaps_axes() { (h, w) } else { (w, h) }
    }
}

impl From<zenpixels::Orientation> for OrientOutput {
    /// Variants are 1:1 with `zenpixels::Orientation` (same EXIF semantics).
    ///
    /// `zenpixels::Orientation` is `#[non_exhaustive]`; any future variant
    /// that isn't yet mapped here falls back to [`Identity`](Self::Identity)
    /// — the safe no-op. If you grow a new variant upstream, also grow
    /// `OrientOutput` and update this match.
    fn from(o: zenpixels::Orientation) -> Self {
        match o {
            zenpixels::Orientation::Identity => Self::Identity,
            zenpixels::Orientation::FlipH => Self::FlipH,
            zenpixels::Orientation::Rotate180 => Self::Rotate180,
            zenpixels::Orientation::FlipV => Self::FlipV,
            zenpixels::Orientation::Transpose => Self::Transpose,
            zenpixels::Orientation::Rotate90 => Self::Rotate90,
            zenpixels::Orientation::Transverse => Self::Transverse,
            zenpixels::Orientation::Rotate270 => Self::Rotate270,
        }
    }
}

impl From<OrientOutput> for zenpixels::Orientation {
    fn from(o: OrientOutput) -> Self {
        match o {
            OrientOutput::Identity => Self::Identity,
            OrientOutput::FlipH => Self::FlipH,
            OrientOutput::Rotate180 => Self::Rotate180,
            OrientOutput::FlipV => Self::FlipV,
            OrientOutput::Transpose => Self::Transpose,
            OrientOutput::Rotate90 => Self::Rotate90,
            OrientOutput::Transverse => Self::Transverse,
            OrientOutput::Rotate270 => Self::Rotate270,
        }
    }
}

/// Build V-filter row references from a ring buffer cache.
///
/// Uses a 128-slot stack array for the common case (up to ~21× downscale with
/// Lanczos3). Falls back to heap allocation for extreme downscale ratios.
fn with_v_rows<T: Copy, R>(
    cache: &[Vec<T>],
    cache_size: usize,
    left: i32,
    tap_count: usize,
    in_height: u32,
    in_row_len: usize,
    f: impl FnOnce(&[&[T]]) -> R,
) -> R {
    const STACK_LIMIT: usize = 128;
    let clamp_max = in_height as i32 - 1;
    let empty: &[T] = &[];

    if tap_count <= STACK_LIMIT {
        let mut rows = [empty; STACK_LIMIT];
        for (t, slot) in rows.iter_mut().enumerate().take(tap_count) {
            let input_y = (left + t as i32).clamp(0, clamp_max) as usize;
            *slot = &cache[input_y % cache_size][..in_row_len];
        }
        f(&rows[..tap_count])
    } else {
        let rows: Vec<&[T]> = (0..tap_count)
            .map(|t| {
                let input_y = (left + t as i32).clamp(0, clamp_max) as usize;
                &cache[input_y % cache_size][..in_row_len]
            })
            .collect();
        f(&rows)
    }
}

/// Internal path selection for streaming resize.
///
/// Matches the fullframe Resizer's path 0/1/2 selection, adapted for
/// the V-first streaming architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamingPath {
    /// f32 path: sRGB u8 → linear f32 → filter → sRGB u8 (or f32 I/O)
    F32,
    /// sRGB gamma i16 H-first path: u8 → H-filter to i16 → ring buffer → V-filter → u8
    /// No linearization. 4ch only. Ring buffer is out_width wide.
    I16Srgb,
    /// Linear i12 i16 H-first path: sRGB u8 → i12 → H-filter to i16 → ring buffer → V-filter → sRGB u8
    /// 4ch, no premul (Rgbx or RgbaPremul). Ring buffer is out_width wide.
    I16Linear,
}

/// The internal working format of the streaming resizer.
///
/// Callers can use [`StreamingResize::working_format()`] to query this and
/// push data in the optimal format, avoiding redundant conversions. For
/// example, a JPEG decoder could fuse YCbCr→linear i12 conversion and
/// push via [`push_row_i16()`](StreamingResize::push_row_i16).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkingFormat {
    /// f32 linear-light (or f32 gamma for `Transfer::Linear`).
    F32,
    /// i16 in sRGB gamma space (u8 values zero-extended to i16).
    /// Only for 4ch, no linearization, u8 I/O.
    I16Srgb,
    /// i16 linear-light i12 (0–4095 range).
    /// Only for 4ch, linearized, no straight-alpha premul.
    I16Linear,
}

/// Errors from streaming resize push operations.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamingError {
    /// `push_row` was called after `finish()`.
    AlreadyFinished,
    /// Input row is too short for the configured width and channel count.
    InputTooShort,
    /// Ring buffer overflow: output rows were not drained between pushes.
    RingBufferOverflow,
}

impl core::fmt::Display for StreamingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::AlreadyFinished => write!(f, "push_row called after finish()"),
            Self::InputTooShort => write!(f, "input row too short for configured dimensions"),
            Self::RingBufferOverflow => {
                write!(
                    f,
                    "ring buffer overflow: drain output rows before pushing more input"
                )
            }
        }
    }
}

impl core::error::Error for StreamingError {}

use crate::orient::{self, ORIENT_STRIP_GUARD, ORIENT_TILE};

/// Typed backing buffer for non-row-local post-resize orientation transforms.
///
/// `None` when `orient.keeps_row_index()`.
/// Layout when populated: `oriented_w * oriented_h * channels` samples.
enum OrientBuf {
    None,
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

impl OrientBuf {
    fn alloc(sample: SampleType, len: usize) -> Self {
        match sample {
            SampleType::U8 => Self::U8(vec![0u8; len]),
            SampleType::U16 => Self::U16(vec![0u16; len]),
            SampleType::F32 => Self::F32(vec![0.0f32; len]),
            _ => unreachable!("ResizeConfig::validate restricts output to U8, U16, and F32"),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    #[inline]
    fn flip_h_slice(&mut self, offset: usize, row_len: usize, channels: usize) {
        match self {
            Self::None => {}
            Self::U8(v) => orient::flip_h_samples(&mut v[offset..offset + row_len], channels),
            Self::U16(v) => orient::flip_h_samples(&mut v[offset..offset + row_len], channels),
            Self::F32(v) => orient::flip_h_samples(&mut v[offset..offset + row_len], channels),
        }
    }
}

/// Streaming resize state machine.
///
/// Push input rows one at a time, pull output rows as they become available.
/// Uses lazy pull-based production with natural backpressure via the push/drain contract.
///
/// The pipeline is channel-order-agnostic: RGBA, BGRA, ARGB, BGRX all work
/// identically. The sRGB transfer function is the same for R, G, and B,
/// and the convolution kernels just operate on N floats per pixel. Pass
/// BGRA data straight through — no swizzle needed.
///
/// The generic parameter `B` controls background compositing. The default
/// [`NoBackground`] eliminates all composite code at compile time (zero overhead).
/// Use [`with_background()`](Self::with_background) to enable source-over compositing.
pub struct StreamingResize<B: Background = NoBackground> {
    config: ResizeConfig,
    /// Which internal pipeline path to use.
    path: StreamingPath,

    // === f32 path fields (empty when i16 path is active) ===
    h_weights: Option<F32WeightTable>,
    #[cfg(target_arch = "x86_64")]
    rgb_upscale: Option<simd::RgbUpscale>,
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    rgb_downscale: Option<simd::RgbDownscale>,
    /// V-weights always allocated (used for scheduling even in i16 mode).
    v_weights: F32WeightTable,
    channels: usize,
    needs_premul: bool,
    alpha_is_last: bool,

    /// Ring buffer of half-rounded input rows, linearized and premultiplied.
    /// Each row is `in_width * channels + h_padding` wide (zero-padded for V-filter SIMD).
    /// Empty when i16 path is active.
    v_cache: Vec<Vec<FloatCacheSample>>,
    /// Which ring buffer slot to write the next input row into.
    cache_write_idx: usize,
    /// Total number of cache slots.
    cache_size: usize,

    /// Temporary buffer for format conversion (u8/u16 → f32).
    temp_input_f32: Vec<f32>,
    /// Temporary buffer for V-filter output (in_width-wide, zero-padded for H-filter SIMD).
    temp_v_output: Vec<f32>,
    /// Temporary buffer for H-filter output (out_width-wide).
    temp_output_f32: Vec<f32>,

    /// Reusable u8 conversion buffer (allocated once, used by `next_output_row`).
    output_buf_u8: Vec<u8>,
    /// Reusable u16 conversion buffer (allocated once, used by `next_output_row_u16`).
    output_buf_u16: Vec<u16>,

    // === i16 path fields (empty when f32 path is active) ===
    i16_h_weights: Option<I16WeightTable>,
    i16_v_weights: Option<I16WeightTable>,
    /// Ring buffer of u8 input rows (I16Srgb path).
    u8_v_cache: Vec<Vec<u8>>,
    /// Ring buffer of i16 input rows (I16Linear path).
    i16_v_cache: Vec<Vec<i16>>,
    /// V-filter output buffer for I16Srgb path (u8, with H-filter SIMD padding).
    temp_v_output_u8: Vec<u8>,
    /// V-filter output buffer for I16Linear path (i16, with H-filter SIMD padding).
    temp_v_output_i16: Vec<i16>,
    /// H-filter output buffer for I16Linear path (i16).
    temp_h_output_i16: Vec<i16>,
    /// Linearized i16 row buffer for I16Linear push.
    linearized_row_i16: Vec<i16>,

    /// Number of input rows received.
    input_rows_received: u32,
    /// Number of output rows produced.
    output_rows_produced: u32,
    /// End-of-input marker. Returns error on future pushes.
    finished: bool,

    /// Paired-row buffer for i16 paths: when consecutive output rows share the
    /// same V-filter window, both are V-filtered in one pass (L1-hot input data).
    /// The second row is buffered here and served on the next next_output_row() call.
    paired_row_buf: Vec<u8>,
    /// Whether `paired_row_buf` contains a ready output row.
    paired_row_ready: bool,

    /// Background for compositing.
    background: B,
    /// Row buffer for non-solid backgrounds. Empty for NoBackground and SolidBackground.
    composite_bg_row: Vec<f32>,
    /// Blend mode for compositing (default: SrcOver).
    blend_mode: composite::BlendMode,

    /// Output mask (rounded corners, gradients, etc). Applied before composite and unpremul.
    mask: Option<Box<dyn zenblend::mask::MaskSource + Send>>,
    /// Per-row mask buffer (out_width elements). Empty when mask is None.
    mask_buf: Vec<f32>,

    // === Crop state (zero-cost when not cropping) ===
    /// Current source row index (0-based, tracks full source image rows pushed).
    source_row_index: u32,
    /// Byte offset into source rows for horizontal crop (crop_x * channels).
    crop_x_offset: usize,
    /// First source row to use (inclusive).
    crop_y_start: u32,
    /// Last source row to use (exclusive: crop_y + crop_h).
    crop_y_end: u32,
    /// Full source width for push_row validation (differs from resize_in_w when cropping).
    source_in_width: u32,
    /// Whether cropping is active.
    has_crop: bool,

    // === Post-resize orientation ===
    /// Orientation transform applied after resize.
    orient: OrientOutput,
    /// Buffer for the full oriented output image (`u8`, `u16`, or `f32`).
    /// `OrientBuf::None` when `orient.keeps_row_index()`.
    /// Layout: `oriented_w * oriented_h * channels` samples.
    orient_buf: OrientBuf,
    /// Small `min(32, total_h)`-row unoriented strip buffer used only for
    /// axis-swapping orientations (`Transpose`, `Rotate90`, `Transverse`, `Rotate270`).
    /// Flushed in 32×32 L1 tiles directly into `orient_buf` and freed at `finish()`.
    orient_strip: OrientBuf,
    /// Number of oriented rows already emitted.
    orient_rows_emitted: u32,
    /// Width after orientation (may differ from resize output if axes swap).
    oriented_w: u32,
    /// Height after orientation.
    oriented_h: u32,
    /// Whether all resize output has been captured into orient_buf.
    orient_ready: bool,
    /// Resize output rows captured so far (for non-row-local orientations).
    orient_captured: u32,
    /// When true (set by `Resizer::resize_into`), `push_row*` skips calling
    /// `eagerly_capture_orient_rows` so the caller can drive it with a `Stop` token.
    defer_orient_capture: bool,

    // === Padding state (zero-cost when not padding) ===
    /// Padding pixels above the content.
    pad_top: u32,
    /// Padding pixels below the content.
    pad_bottom: u32,
    /// Number of elements for left padding (pad_left * channels).
    pad_left_elements: usize,
    /// Pre-filled full-width padding row (u8). Empty when no padding.
    pad_full_row_u8: Vec<u8>,
    /// Padded output buffer for content rows (u8, pre-filled with pad color).
    padded_output_buf_u8: Vec<u8>,
    /// Pre-filled full-width padding row (f32). Empty when no padding or u8-only output.
    pad_full_row_f32: Vec<f32>,
    /// Padded output buffer for content rows (f32).
    padded_output_buf_f32: Vec<f32>,
    /// Pre-filled full-width padding row (u16). Empty when no padding or u8-only output.
    pad_full_row_u16: Vec<u16>,
    /// Padded output buffer for content rows (u16).
    padded_output_buf_u16: Vec<u16>,
    /// Top padding rows emitted so far.
    pad_top_emitted: u32,
    /// Bottom padding rows emitted so far.
    pad_bottom_emitted: u32,
    /// Whether padding is active.
    has_padding: bool,
}

impl StreamingResize<NoBackground> {
    /// Create a new streaming resizer (no background compositing).
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`ResizeConfig::validate`] (zero/overflowing
    /// dimensions, an oversized weight table, an output above
    /// [`max_output_pixels`](ResizeConfig::max_output_pixels), or non-finite
    /// numeric parameters). When `config` is derived from untrusted input, use
    /// [`try_new`](Self::try_new) to handle the error instead of panicking.
    pub fn new(config: &ResizeConfig) -> Self {
        Self::new_inner(config, NoBackground, false, 0)
    }

    /// Fallible constructor: returns the [`ResizeConfig::validate`] error
    /// instead of panicking. Prefer this when dimensions come from untrusted
    /// input.
    pub fn try_new(config: &ResizeConfig) -> Result<Self, At<ConfigError>> {
        config.validate().map_err(|msg| at!(ConfigError(msg)))?;
        Ok(Self::new_inner(config, NoBackground, false, 0))
    }

    /// Create a streaming resizer with a batch hint for [`push_rows()`](Self::push_rows).
    ///
    /// The `batch_hint` controls the ring buffer size: `max_taps + batch_hint + 2`.
    /// Set this to the number of rows you'll push per batch (e.g., 8 for zenjpeg).
    /// Without a hint (or 0), the buffer is sized for one-at-a-time push/drain.
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`ResizeConfig::validate`]. Prefer
    /// [`try_with_batch_hint`](Self::try_with_batch_hint) when dimensions come
    /// from untrusted input.
    pub fn with_batch_hint(config: &ResizeConfig, batch_hint: u32) -> Self {
        Self::new_inner(config, NoBackground, false, batch_hint)
    }

    /// Fallible counterpart to [`with_batch_hint`](Self::with_batch_hint):
    /// returns the [`ResizeConfig::validate`] error instead of panicking.
    pub fn try_with_batch_hint(
        config: &ResizeConfig,
        batch_hint: u32,
    ) -> Result<Self, At<ConfigError>> {
        config.validate().map_err(|msg| at!(ConfigError(msg)))?;
        Ok(Self::new_inner(config, NoBackground, false, batch_hint))
    }
}

impl<B: Background> StreamingResize<B> {
    /// Set a post-resize orientation transform.
    ///
    /// After all input rows have been pushed and all resize output produced,
    /// the resizer applies this orientation to the output. For non-row-local
    /// orientations (anything other than `Identity` or `FlipH`), the output is
    /// materialized in a single `out_w * out_h * channels` buffer in the
    /// configured output sample type (`u8`, `u16`, or `f32`):
    /// - `FlipV` and `Rotate180` write directly into inverted row order (1× RAM,
    ///   zero post-pass).
    /// - Axis-swapping transforms (`Transpose`, `Rotate90`, `Transverse`,
    ///   `Rotate270`) buffer up to 32 unoriented rows and flush 32×32 L1-tiled
    ///   contiguous spans directly into the single oriented output buffer
    ///   (1× RAM, zero second full-frame allocation).
    ///
    /// For FlipH, each output row is reversed in-place — no extra buffering.
    ///
    /// Drain oriented rows with the method matching the configured output sample
    /// type: [`next_output_row`](Self::next_output_row) /
    /// [`next_output_row_into`](Self::next_output_row_into) for `U8`,
    /// [`next_output_row_u16`](Self::next_output_row_u16) /
    /// [`next_output_row_u16_into`](Self::next_output_row_u16_into) for `U16`, or
    /// [`next_output_row_f32`](Self::next_output_row_f32) for `F32`.
    ///
    /// Must be called before pushing any rows.
    ///
    /// # Panics
    ///
    /// Panics if rows have already been pushed.
    pub fn with_orientation(mut self, orient: impl Into<OrientOutput>) -> Self {
        let orient = orient.into();
        assert_eq!(
            self.input_rows_received, 0,
            "with_orientation must be called before pushing rows"
        );
        let total_w = self.config.total_output_width();
        let total_h = self.config.total_output_height();
        let (ow, oh) = orient.output_dimensions(total_w, total_h);
        self.oriented_w = ow;
        self.oriented_h = oh;
        let sample = self.config.output_sample_type();
        if !orient.keeps_row_index() {
            let len = (ow as usize)
                .checked_mul(oh as usize)
                .and_then(|v| v.checked_mul(self.channels))
                .expect("with_orientation: oriented buffer size overflows usize");
            self.orient_buf = OrientBuf::alloc(sample, len);
        } else {
            self.orient_buf = OrientBuf::None;
        }
        if orient.swaps_axes() {
            let strip_rows = ORIENT_TILE.min(total_h as usize);
            let strip_len = strip_rows
                .checked_mul(total_w as usize)
                .and_then(|v| v.checked_mul(self.channels))
                .and_then(|v| v.checked_add(ORIENT_STRIP_GUARD))
                .expect("with_orientation: orientation strip buffer size overflows usize");
            self.orient_strip = OrientBuf::alloc(sample, strip_len);
        } else {
            self.orient_strip = OrientBuf::None;
        }
        self.orient = orient;
        self
    }

    /// Set the blend mode for compositing.
    ///
    /// Default is [`BlendMode::SrcOver`](crate::BlendMode::SrcOver) (Porter-Duff source-over).
    /// Only meaningful when a background is set via [`with_background`](Self::with_background).
    ///
    /// Panics if rows have already been pushed.
    pub fn with_blend_mode(mut self, mode: composite::BlendMode) -> Self {
        assert_eq!(
            self.input_rows_received, 0,
            "with_blend_mode must be called before pushing rows"
        );
        self.blend_mode = mode;
        self
    }

    /// Set an output mask (rounded corners, gradients, etc).
    ///
    /// The mask is applied before compositing and before unpremultiply,
    /// shaping the final output's transparency. In premultiplied space,
    /// all four RGBA channels are multiplied by the mask value.
    ///
    /// Forces the f32 pipeline path — i16 paths can't handle sub-pixel
    /// alpha modulation without precision loss.
    ///
    /// Panics if rows have already been pushed.
    pub fn with_mask(mut self, mask: impl zenblend::mask::MaskSource + Send + 'static) -> Self {
        assert_eq!(
            self.input_rows_received, 0,
            "with_mask must be called before pushing rows"
        );
        let out_width = self.config.out_width as usize;
        self.mask_buf = vec![0.0f32; out_width];
        self.mask = Some(Box::new(mask));
        // Mask requires f32 path for precision
        if self.path != StreamingPath::F32 {
            self.switch_to_f32_path();
        }
        self
    }

    /// Switch from an i16 path to f32 path after construction (before any rows pushed).
    /// Reallocates ring buffer and weight tables for f32 operation.
    fn switch_to_f32_path(&mut self) {
        debug_assert_eq!(self.input_rows_received, 0);
        let resize_in_w = self.config.resize_in_width();
        let filter = resolve_filter(&self.config);
        let h_weights = F32WeightTable::new(resize_in_w, self.config.out_width, &filter);
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        {
            self.rgb_downscale =
                if self.channels == 3 && self.config.output_sample_type() == SampleType::U8 {
                    simd::RgbDownscale::new(&h_weights, resize_in_w as usize)
                } else {
                    None
                };
        }
        #[cfg(target_arch = "x86_64")]
        {
            self.rgb_upscale =
                if self.channels == 3 && self.config.output_sample_type() == SampleType::U8 {
                    simd::RgbUpscale::new(&h_weights, resize_in_w as usize)
                } else {
                    None
                };
        }
        let h_padding = h_weights.max_taps * self.channels;
        let in_row_len = resize_in_w as usize * self.channels;
        let align = if self.channels == 2 {
            GRAY_ALPHA_F16_ROW_ALIGN
        } else if cfg!(target_arch = "wasm32") {
            WASM_CACHE_ROW_ALIGN
        } else {
            RGB_F16_ROW_ALIGN
        };
        let v_cache_row_len = (in_row_len + h_padding).next_multiple_of(align);
        let out_row_len = self.config.out_width as usize * self.channels;

        self.v_cache = (0..self.cache_size)
            .map(|_| vec![FloatCacheSample::default(); v_cache_row_len])
            .collect();
        self.temp_input_f32 = vec![0.0f32; v_cache_row_len];
        self.temp_v_output = vec![0.0f32; v_cache_row_len];
        self.temp_output_f32 = vec![0.0f32; out_row_len];
        self.output_buf_u16 = vec![0u16; out_row_len];
        self.h_weights = Some(h_weights);

        // Clear i16 buffers
        self.i16_h_weights = None;
        self.i16_v_weights = None;
        self.u8_v_cache = Vec::new();
        self.i16_v_cache = Vec::new();
        self.temp_v_output_u8 = Vec::new();
        self.temp_v_output_i16 = Vec::new();
        self.temp_h_output_i16 = Vec::new();
        self.linearized_row_i16 = Vec::new();

        self.path = StreamingPath::F32;
    }

    /// Create a streaming resizer with background compositing.
    ///
    /// Performs source-over compositing between the resized foreground and the
    /// given background. The compositing happens in premultiplied linear f32
    /// space, between the vertical filter and unpremultiply.
    ///
    /// # Errors
    ///
    /// Returns [`CompositeError::PremultipliedInput`] if the input format
    /// is `RgbaPremul` (compositing premultiplied input is mathematically incorrect).
    pub fn with_background(
        config: &ResizeConfig,
        background: B,
    ) -> Result<Self, At<CompositeError>> {
        if config.input.color().alpha() == AlphaMode::Premultiplied {
            return Err(at!(CompositeError::PremultipliedInput));
        }
        Ok(Self::new_inner(config, background, true, 0))
    }

    fn new_inner(
        config: &ResizeConfig,
        background: B,
        has_composite: bool,
        batch_hint: u32,
    ) -> Self {
        config.validate().expect("invalid resize config");

        let mut config = config.clone();
        // Compositing requires linear f32 path
        let active_composite = has_composite && !background.is_transparent();
        if active_composite {
            config.linear = true;
        }

        // Crop: use crop dimensions for weight tables
        let resize_in_w = config.resize_in_width();
        let resize_in_h = config.resize_in_height();

        // Select filter based on net area change (both axes use same filter)
        let filter = resolve_filter(&config);
        let v_weights = F32WeightTable::new(resize_in_h, config.out_height, &filter);

        let channels = config.channels();
        let needs_premul = config.needs_premultiply();
        let alpha_is_last = crate::pixel::format_has_alpha(&config.input);

        // Crop state
        let has_crop = config.source_region.is_some();
        let (crop_x_offset, crop_y_start, crop_y_end, source_in_width) =
            if let Some(ref r) = config.source_region {
                (
                    r.x as usize * channels,
                    r.y,
                    r.y + r.height,
                    config.in_width,
                )
            } else {
                (0, 0, config.in_height, config.in_width)
            };

        let path = select_streaming_path(&config, &filter, active_composite);

        let extra_slack = if batch_hint > 0 {
            batch_hint as usize + 2
        } else {
            2
        };
        let cache_size = v_weights.max_taps + extra_slack;
        let in_row_len = resize_in_w as usize * channels;
        let out_row_len = config.out_width as usize * channels;
        let cfg_total_w = config.total_output_width();
        let cfg_total_h = config.total_output_height();

        // Only allocate bg row buffer for non-solid, non-transparent backgrounds
        let needs_bg_row =
            has_composite && !background.is_transparent() && background.solid_pixel().is_none();
        let composite_bg_row = if needs_bg_row {
            vec![0.0f32; out_row_len]
        } else {
            Vec::new()
        };

        // Reusable output conversion buffers (always needed for u8 output)
        let output_buf_u8 = vec![0u8; out_row_len];

        // Padding buffers
        let has_padding = config.padding.as_ref().is_some_and(|p| !p.is_empty());
        let (
            pad_top,
            pad_bottom,
            pad_left_elements,
            pad_full_row_u8,
            padded_output_buf_u8,
            pad_full_row_f32,
            padded_output_buf_f32,
            pad_full_row_u16,
            padded_output_buf_u16,
        ) = if has_padding {
            let p = config.padding.as_ref().unwrap();
            let total_w = (p.left + config.out_width + p.right) as usize;
            let total_row_len = total_w * channels;
            let pad_left_el = p.left as usize * channels;

            let pad_sample = |i: usize| p.color[if channels == 2 && i == 1 { 3 } else { i.min(3) }];

            // Convert color to u8 pixel
            let mut pad_pixel_u8 = vec![0u8; channels];
            for (i, b) in pad_pixel_u8.iter_mut().enumerate() {
                *b = (pad_sample(i) * 255.0 + 0.5) as u8;
            }
            let mut full_u8 = vec![0u8; total_row_len];
            for pixel in full_u8.chunks_exact_mut(channels) {
                pixel.copy_from_slice(&pad_pixel_u8);
            }
            let padded_u8 = full_u8.clone();

            // f32 padding buffers
            let mut pad_pixel_f32 = vec![0.0f32; channels];
            for (i, v) in pad_pixel_f32.iter_mut().enumerate() {
                *v = pad_sample(i);
            }
            let mut full_f32 = vec![0.0f32; total_row_len];
            for pixel in full_f32.chunks_exact_mut(channels) {
                pixel.copy_from_slice(&pad_pixel_f32);
            }
            let padded_f32 = full_f32.clone();

            // u16 padding buffers
            let mut pad_pixel_u16 = vec![0u16; channels];
            for (i, v) in pad_pixel_u16.iter_mut().enumerate() {
                *v = (pad_sample(i) * 65535.0 + 0.5) as u16;
            }
            let mut full_u16 = vec![0u16; total_row_len];
            for pixel in full_u16.chunks_exact_mut(channels) {
                pixel.copy_from_slice(&pad_pixel_u16);
            }
            let padded_u16 = full_u16.clone();

            (
                p.top,
                p.bottom,
                pad_left_el,
                full_u8,
                padded_u8,
                full_f32,
                padded_f32,
                full_u16,
                padded_u16,
            )
        } else {
            (
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        match path {
            StreamingPath::F32 => {
                let h_weights = F32WeightTable::new(resize_in_w, config.out_width, &filter);
                #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                let rgb_downscale =
                    if channels == 3 && config.output_sample_type() == SampleType::U8 {
                        simd::RgbDownscale::new(&h_weights, resize_in_w as usize)
                    } else {
                        None
                    };
                #[cfg(target_arch = "x86_64")]
                let rgb_upscale = if channels == 3 && config.output_sample_type() == SampleType::U8
                {
                    simd::RgbUpscale::new(&h_weights, resize_in_w as usize)
                } else {
                    None
                };
                let h_padding = h_weights.max_taps * channels;
                let align = if channels == 2 {
                    GRAY_ALPHA_F16_ROW_ALIGN
                } else if cfg!(target_arch = "wasm32") {
                    WASM_CACHE_ROW_ALIGN
                } else {
                    RGB_F16_ROW_ALIGN
                };
                let v_cache_row_len = (in_row_len + h_padding).next_multiple_of(align);

                let v_cache = (0..cache_size)
                    .map(|_| vec![FloatCacheSample::default(); v_cache_row_len])
                    .collect();

                Self {
                    config,
                    path,
                    h_weights: Some(h_weights),
                    #[cfg(target_arch = "x86_64")]
                    rgb_upscale,
                    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                    rgb_downscale,
                    v_weights,
                    channels,
                    needs_premul,
                    alpha_is_last,
                    v_cache,
                    cache_write_idx: 0,
                    cache_size,
                    temp_input_f32: vec![0.0f32; v_cache_row_len],
                    temp_v_output: vec![0.0f32; v_cache_row_len],
                    temp_output_f32: vec![0.0f32; out_row_len],
                    output_buf_u8,
                    output_buf_u16: vec![0u16; out_row_len],
                    i16_h_weights: None,
                    i16_v_weights: None,
                    u8_v_cache: Vec::new(),
                    i16_v_cache: Vec::new(),
                    temp_v_output_u8: Vec::new(),
                    temp_v_output_i16: Vec::new(),
                    temp_h_output_i16: Vec::new(),
                    linearized_row_i16: Vec::new(),
                    input_rows_received: 0,
                    output_rows_produced: 0,
                    finished: false,
                    paired_row_buf: vec![0u8; out_row_len],
                    paired_row_ready: false,
                    background,
                    composite_bg_row,
                    blend_mode: composite::BlendMode::SrcOver,
                    mask: None,
                    mask_buf: Vec::new(),
                    source_row_index: 0,
                    crop_x_offset,
                    crop_y_start,
                    crop_y_end,
                    source_in_width,
                    has_crop,
                    pad_top,
                    pad_bottom,
                    pad_left_elements,
                    pad_full_row_u8,
                    padded_output_buf_u8,
                    pad_full_row_f32,
                    padded_output_buf_f32,
                    pad_full_row_u16,
                    padded_output_buf_u16,
                    pad_top_emitted: 0,
                    pad_bottom_emitted: 0,
                    has_padding,
                    orient: OrientOutput::Identity,
                    orient_buf: OrientBuf::None,
                    orient_strip: OrientBuf::None,
                    orient_rows_emitted: 0,
                    oriented_w: cfg_total_w,
                    oriented_h: cfg_total_h,
                    orient_ready: false,
                    orient_captured: 0,
                    defer_orient_capture: false,
                }
            }
            StreamingPath::I16Srgb => {
                let i16_h_weights = I16WeightTable::new(resize_in_w, config.out_width, &filter);
                let i16_v_weights = I16WeightTable::new(resize_in_h, config.out_height, &filter);

                // H-first: ring buffer stores H-filtered rows at out_width (not in_width)
                let h_padding_bytes = i16_h_weights.groups4 * 16;
                let i16_v_cache = (0..cache_size).map(|_| vec![0i16; out_row_len]).collect();

                Self {
                    config,
                    path,
                    h_weights: None,
                    #[cfg(target_arch = "x86_64")]
                    rgb_upscale: None,
                    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                    rgb_downscale: None,
                    v_weights,
                    channels,
                    needs_premul,
                    alpha_is_last,
                    v_cache: Vec::new(),
                    cache_write_idx: 0,
                    cache_size,
                    temp_input_f32: Vec::new(),
                    temp_v_output: Vec::new(),
                    temp_output_f32: Vec::new(),
                    output_buf_u8,
                    output_buf_u16: Vec::new(),
                    i16_h_weights: Some(i16_h_weights),
                    i16_v_weights: Some(i16_v_weights),
                    u8_v_cache: Vec::new(),
                    i16_v_cache,
                    // H-first: premul scratch and H-filter input buffer
                    temp_v_output_u8: if needs_premul {
                        vec![0u8; in_row_len + h_padding_bytes]
                    } else {
                        Vec::new()
                    },
                    // V-filter output buffer (out_width wide, for produce_next)
                    temp_v_output_i16: vec![0i16; out_row_len],
                    temp_h_output_i16: Vec::new(), // not used in H-first
                    linearized_row_i16: Vec::new(),
                    input_rows_received: 0,
                    output_rows_produced: 0,
                    finished: false,
                    paired_row_buf: vec![0u8; out_row_len],
                    paired_row_ready: false,
                    background,
                    composite_bg_row,
                    blend_mode: composite::BlendMode::SrcOver,
                    mask: None,
                    mask_buf: Vec::new(),
                    source_row_index: 0,
                    crop_x_offset,
                    crop_y_start,
                    crop_y_end,
                    source_in_width,
                    has_crop,
                    pad_top,
                    pad_bottom,
                    pad_left_elements,
                    pad_full_row_u8,
                    padded_output_buf_u8,
                    pad_full_row_f32,
                    padded_output_buf_f32,
                    pad_full_row_u16,
                    padded_output_buf_u16,
                    pad_top_emitted: 0,
                    pad_bottom_emitted: 0,
                    has_padding,
                    orient: OrientOutput::Identity,
                    orient_buf: OrientBuf::None,
                    orient_strip: OrientBuf::None,
                    orient_rows_emitted: 0,
                    oriented_w: cfg_total_w,
                    oriented_h: cfg_total_h,
                    orient_ready: false,
                    orient_captured: 0,
                    defer_orient_capture: false,
                }
            }
            StreamingPath::I16Linear => {
                let i16_h_weights = I16WeightTable::new(resize_in_w, config.out_width, &filter);
                let i16_v_weights = I16WeightTable::new(resize_in_h, config.out_height, &filter);

                // H-first: ring buffer stores H-filtered rows at out_width
                let h_padding_i16 = i16_h_weights.groups4 * 16;
                let i16_v_cache = (0..cache_size).map(|_| vec![0i16; out_row_len]).collect();

                Self {
                    config,
                    path,
                    h_weights: None,
                    #[cfg(target_arch = "x86_64")]
                    rgb_upscale: None,
                    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
                    rgb_downscale: None,
                    v_weights,
                    channels,
                    needs_premul,
                    alpha_is_last,
                    v_cache: Vec::new(),
                    cache_write_idx: 0,
                    cache_size,
                    temp_input_f32: Vec::new(),
                    temp_v_output: Vec::new(),
                    temp_output_f32: Vec::new(),
                    output_buf_u8,
                    output_buf_u16: Vec::new(),
                    i16_h_weights: Some(i16_h_weights),
                    i16_v_weights: Some(i16_v_weights),
                    u8_v_cache: Vec::new(),
                    i16_v_cache,
                    temp_v_output_u8: Vec::new(),
                    temp_v_output_i16: vec![0i16; out_row_len],
                    temp_h_output_i16: Vec::new(), // not used in H-first
                    linearized_row_i16: vec![0i16; in_row_len + h_padding_i16],
                    input_rows_received: 0,
                    output_rows_produced: 0,
                    finished: false,
                    paired_row_buf: vec![0u8; out_row_len],
                    paired_row_ready: false,
                    background,
                    composite_bg_row,
                    blend_mode: composite::BlendMode::SrcOver,
                    mask: None,
                    mask_buf: Vec::new(),
                    source_row_index: 0,
                    crop_x_offset,
                    crop_y_start,
                    crop_y_end,
                    source_in_width,
                    has_crop,
                    pad_top,
                    pad_bottom,
                    pad_left_elements,
                    pad_full_row_u8,
                    padded_output_buf_u8,
                    pad_full_row_f32,
                    padded_output_buf_f32,
                    pad_full_row_u16,
                    padded_output_buf_u16,
                    pad_top_emitted: 0,
                    pad_bottom_emitted: 0,
                    has_padding,
                    orient: OrientOutput::Identity,
                    orient_buf: OrientBuf::None,
                    orient_strip: OrientBuf::None,
                    orient_rows_emitted: 0,
                    oriented_w: cfg_total_w,
                    oriented_h: cfg_total_h,
                    orient_ready: false,
                    orient_captured: 0,
                    defer_orient_capture: false,
                }
            }
        }
    }

    // =========================================================================
    // Info accessors
    // =========================================================================

    /// Number of elements per input row (for sizing decode buffers).
    ///
    /// When a source region is set, this still returns the full source width
    /// (`in_width * channels`), since `push_row` accepts full-width rows.
    pub fn input_row_len(&self) -> usize {
        self.source_in_width as usize * self.channels
    }

    /// Number of elements per output row (for sizing encode buffers).
    ///
    /// When padding is set, this returns the padded width
    /// (`(left + out_width + right) * channels`).
    /// When orientation swaps axes, this returns the oriented width.
    pub fn output_row_len(&self) -> usize {
        if self.orient.is_identity() {
            self.config.total_output_row_len()
        } else {
            self.oriented_w as usize * self.channels
        }
    }

    /// Mutable reference to the background (e.g., for pushing rows to [`crate::StreamedBackground`]).
    pub fn background_mut(&mut self) -> &mut B {
        &mut self.background
    }

    /// Consume the streaming resizer and return the background.
    pub fn into_background(self) -> B {
        self.background
    }

    /// Query the internal working format.
    ///
    /// Callers can use this to produce input data in the optimal format,
    /// avoiding redundant conversions. For example, if `working_format()`
    /// returns [`WorkingFormat::I16Linear`], a JPEG decoder could fuse
    /// YCbCr→linear i12 conversion and push via [`push_row_i16()`](Self::push_row_i16).
    pub fn working_format(&self) -> WorkingFormat {
        match self.path {
            StreamingPath::F32 => WorkingFormat::F32,
            StreamingPath::I16Srgb => WorkingFormat::I16Srgb,
            StreamingPath::I16Linear => WorkingFormat::I16Linear,
        }
    }

    /// Reset the streaming resizer for reuse with a new image of the same dimensions.
    ///
    /// Clears all internal state (ring buffer indices, output counters, orientation
    /// buffers) while preserving weight tables and allocated buffers. This avoids
    /// the cost of recomputing weight tables (~1ms for 4K Lanczos3).
    pub fn reset(&mut self) {
        self.cache_write_idx = 0;
        self.input_rows_received = 0;
        self.output_rows_produced = 0;
        self.finished = false;
        self.paired_row_ready = false;
        self.source_row_index = 0;
        self.orient_rows_emitted = 0;
        self.orient_ready = false;
        self.orient_captured = 0;
        self.defer_orient_capture = false;
        self.pad_top_emitted = 0;
        self.pad_bottom_emitted = 0;
    }

    /// How many input rows must be pushed before the first output row.
    ///
    /// When padding is set and `pad_top > 0`, returns 0 since top padding
    /// rows are available immediately without any input.
    pub fn initial_input_rows_needed(&self) -> u32 {
        if !self.orient.keeps_row_index() {
            return self.crop_y_end;
        }
        if self.pad_top > 0 {
            return 0;
        }
        let first_right = self.first_output_row_max_input();
        let resize_in_h = self.config.resize_in_height();
        let crop_offset = self.crop_y_start;
        // Account for crop: the caller needs to push crop_y_start + needed rows
        (first_right + 1).min(resize_in_h) + crop_offset
    }

    /// Total output rows produced so far.
    pub fn output_rows_produced(&self) -> u32 {
        self.output_rows_produced
    }

    /// Total output rows produced so far, including padding rows.
    pub fn total_rows_emitted(&self) -> u32 {
        if !self.orient.keeps_row_index() {
            return self.orient_rows_emitted;
        }
        self.pad_top_emitted + self.output_rows_produced + self.pad_bottom_emitted
    }

    /// Total output height including padding and orientation.
    pub fn total_output_height(&self) -> u32 {
        self.oriented_h
    }

    /// Check if all output rows have been produced (including padding and orientation).
    pub fn is_complete(&self) -> bool {
        self.total_rows_emitted() >= self.total_output_height()
    }

    /// Count how many output rows can be produced right now without more input.
    ///
    /// This is the number of consecutive `next_output_row()` calls that will
    /// return `Some` before returning `None`. Includes padding rows.
    ///
    /// For non-row-local orientations, returns 0 until all resize output
    /// has been captured, then returns the remaining oriented rows.
    pub fn output_rows_available(&self) -> u32 {
        if !self.orient.keeps_row_index() {
            return if self.orient_ready {
                self.oriented_h - self.orient_rows_emitted
            } else {
                0
            };
        }
        self.output_rows_available_inner()
    }

    /// Inner implementation of output_rows_available (resize + padding only).
    fn output_rows_available_inner(&self) -> u32 {
        let mut count = 0u32;

        // Remaining top padding
        count += self.pad_top.saturating_sub(self.pad_top_emitted);

        // Content rows available
        let mut probe_y = self.output_rows_produced;
        let resize_in_h = self.config.resize_in_height();
        while probe_y < self.config.out_height {
            let left = self.v_weights.left[probe_y as usize];
            let tap_count = self.v_weights.tap_count(probe_y as usize);
            let right = left + tap_count as i32 - 1;
            let needed_max = right.min(resize_in_h as i32 - 1).max(0) as u32;
            if needed_max >= self.input_rows_received {
                break;
            }
            count += 1;
            probe_y += 1;
        }

        // Bottom padding (only available after all content is produced)
        if probe_y >= self.config.out_height {
            count += self.pad_bottom.saturating_sub(self.pad_bottom_emitted);
        }

        count
    }

    // =========================================================================
    // Input methods
    // =========================================================================

    /// Push one row of u8 input pixels. Linearizes, premultiplies, and caches the row.
    ///
    /// When a source region is set, rows outside the vertical range are skipped
    /// automatically. The row must be full-width (`in_width * channels` elements).
    ///
    /// Caller MUST drain all available output rows (via `next_output_row` or
    /// `next_output_row_into`) before pushing the next input row.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::AlreadyFinished`] if called after `finish()`.
    /// Returns [`StreamingError::InputTooShort`] if `row` is shorter than required.
    /// Returns [`StreamingError::RingBufferOverflow`] if output was not drained.
    pub fn push_row(&mut self, row: &[u8]) -> Result<(), At<StreamingError>> {
        if self.finished {
            return Err(at!(StreamingError::AlreadyFinished));
        }

        // The row must hold the entire packed pixel data (source_row_len).
        // Earlier code used `source_row_len.min(stride)`, which let a
        // user-supplied `in_stride` smaller than `source_row_len` (e.g.,
        // `in_stride = 1`) bypass the bounds check entirely and trigger a
        // panic on the subsequent slice into the row.
        let source_row_len = self.source_in_width as usize * self.channels;
        if row.len() < source_row_len {
            return Err(at!(StreamingError::InputTooShort));
        }

        // Vertical crop: skip rows outside the crop region
        if self.has_crop {
            let src_y = self.source_row_index;
            self.source_row_index += 1;
            if src_y < self.crop_y_start || src_y >= self.crop_y_end {
                return Ok(());
            }
        }

        // Extract horizontal crop region (or use full row)
        let resize_row_len = self.config.resize_in_width() as usize * self.channels;
        let pixel_data = &row[self.crop_x_offset..self.crop_x_offset + resize_row_len];
        let pixel_len = resize_row_len;

        match self.path {
            StreamingPath::I16Srgb => {
                // H-first: u8 → optional premul → H-filter to i16 → ring buffer
                self.check_ring_buffer().at()?;
                let cache_slot = self.cache_write_idx % self.cache_size;
                let i16_h_weights = self.i16_h_weights.as_ref().unwrap();
                let out_row_len = self.config.out_width as usize * self.channels;

                // Premultiply by 255 is an exact identity for the u8 kernel.
                // Check only the active pixels, excluding row padding and crop margins.
                let src = if self.needs_premul && !simd::rgba8_is_opaque(pixel_data) {
                    simd::premultiply_u8_row(pixel_data, &mut self.temp_v_output_u8[..pixel_len]);
                    &self.temp_v_output_u8[..]
                } else {
                    pixel_data
                };

                // H-filter u8 → i16 (unclamped, preserves ringing)
                simd::filter_h_u8_to_i16(
                    src,
                    &mut self.i16_v_cache[cache_slot][..out_row_len],
                    i16_h_weights,
                    self.channels,
                );
                self.cache_write_idx += 1;
                self.input_rows_received += 1;
                self.eagerly_capture_orient_rows();
                return Ok(());
            }
            StreamingPath::I16Linear => {
                // H-first: sRGB u8 → linear i12 (LUT) → H-filter i16 → ring buffer
                color::srgb_u8_to_linear_i12_row(
                    pixel_data,
                    &mut self.linearized_row_i16[..pixel_len],
                );
                // Zero SIMD padding
                for v in &mut self.linearized_row_i16[pixel_len..] {
                    *v = 0;
                }
                self.check_ring_buffer().at()?;
                let cache_slot = self.cache_write_idx % self.cache_size;
                let i16_h_weights = self.i16_h_weights.as_ref().unwrap();
                let out_row_len = self.config.out_width as usize * self.channels;
                simd::filter_h_i16_i16(
                    &self.linearized_row_i16,
                    &mut self.i16_v_cache[cache_slot][..out_row_len],
                    i16_h_weights,
                    self.channels,
                );
                self.cache_write_idx += 1;
                self.input_rows_received += 1;
                self.eagerly_capture_orient_rows();
                return Ok(());
            }
            StreamingPath::F32 => {}
        }

        // F32 path: linearize + premultiply → cache f32
        // Fused path: sRGB u8 → linear premultiplied f32 in a single pass
        // when channels == 4, needs_premul, and sRGB transfer.
        let tf = self.config.effective_input_transfer();
        #[cfg(not(target_arch = "wasm32"))]
        if tf == Transfer::Linear && self.channels == 3 {
            self.check_ring_buffer().at()?;
            let slot = self.cache_write_idx % self.cache_size;
            simd::rgb8_to_f16_row(pixel_data, &mut self.v_cache[slot][..pixel_len]);
            self.commit_f32_cache_row();
            return Ok(());
        }
        if tf == Transfer::Srgb && self.needs_premul && self.channels == 4 {
            linear_srgb::default::srgb_u8_to_linear_premultiply_rgba_slice(
                pixel_data,
                &mut self.temp_input_f32[..pixel_len],
            );
        } else {
            // Set by the arms that fuse premultiply into their conversion, so
            // the trailing premultiply pass is not run twice.
            let mut premul_done = false;
            match tf {
                Transfer::Srgb => {
                    // Fused sRGB->linear + premultiply (RGBA only) — see
                    // transfer.rs. The guard mirrors the fused kernel's
                    // contract; anything else takes the unfused path.
                    if self.needs_premul && self.channels == 4 && self.alpha_is_last {
                        simd::srgb_u8_to_linear_premultiply_f32(
                            pixel_data,
                            &mut self.temp_input_f32[..pixel_len],
                        );
                        premul_done = true;
                    } else {
                        color::srgb_u8_to_linear_f32(
                            pixel_data,
                            &mut self.temp_input_f32[..pixel_len],
                            self.channels,
                            self.alpha_is_last,
                        );
                    }
                }
                Transfer::Linear => {
                    // Fused u8->f32 + premultiply: see transfer.rs. `premul_done`
                    // suppresses the trailing pass below so the work is not
                    // repeated.
                    if self.needs_premul && self.channels == 4 {
                        simd::u8_to_f32_premultiply_row(
                            pixel_data,
                            &mut self.temp_input_f32[..pixel_len],
                        );
                        premul_done = true;
                    } else {
                        simd::u8_to_f32_row(pixel_data, &mut self.temp_input_f32[..pixel_len]);
                    }
                }
                t if t.is_bt709_curve() => {
                    Bt709.u8_to_linear_f32(
                        pixel_data,
                        &mut self.temp_input_f32[..pixel_len],
                        &(),
                        self.channels,
                        self.alpha_is_last,
                        false,
                    );
                }
                Transfer::Pq => {
                    Pq.u8_to_linear_f32(
                        pixel_data,
                        &mut self.temp_input_f32[..pixel_len],
                        &(),
                        self.channels,
                        self.alpha_is_last,
                        false,
                    );
                }
                Transfer::Hlg(_) => {
                    Hlg.u8_to_linear_f32(
                        pixel_data,
                        &mut self.temp_input_f32[..pixel_len],
                        &(),
                        self.channels,
                        self.alpha_is_last,
                        false,
                    );
                }
                _ => {
                    if self.needs_premul && self.channels == 4 {
                        simd::u8_to_f32_premultiply_row(
                            pixel_data,
                            &mut self.temp_input_f32[..pixel_len],
                        );
                        premul_done = true;
                    } else {
                        simd::u8_to_f32_row(pixel_data, &mut self.temp_input_f32[..pixel_len]);
                    }
                }
            }

            if self.needs_premul && !premul_done {
                simd::premultiply_row(&mut self.temp_input_f32[..pixel_len], self.channels);
            }
        }

        self.push_row_internal().at()
    }

    /// Push multiple rows of u8 input pixels from a contiguous buffer.
    ///
    /// Each row is `stride` bytes apart in `buf`. Pushes `count` rows and
    /// returns the number of output rows available to drain via `next_output_row()`.
    ///
    /// Caller MUST drain all available output rows between `push_rows` calls.
    /// The batch size must be small enough to fit in the ring buffer without
    /// draining (typically `max_taps + 2` slots). For typical photo sizes and
    /// filters, batches of 8 rows work well.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::AlreadyFinished`] if called after `finish()`.
    /// Returns [`StreamingError::InputTooShort`] if `buf` is too short for the
    /// given `stride` and `count`.
    /// Returns [`StreamingError::RingBufferOverflow`] if the batch is too large
    /// for the ring buffer. Use a smaller batch or drain between pushes.
    pub fn push_rows(
        &mut self,
        buf: &[u8],
        stride: usize,
        count: u32,
    ) -> Result<u32, At<StreamingError>> {
        let source_row_len = self
            .source_in_width
            .checked_mul(self.channels as u32)
            .ok_or(at!(StreamingError::InputTooShort))? as usize;
        let expected_len = if count == 0 {
            0
        } else {
            stride
                .checked_mul((count as usize).saturating_sub(1))
                .and_then(|v| v.checked_add(source_row_len))
                .ok_or(at!(StreamingError::InputTooShort))?
        };
        if buf.len() < expected_len {
            return Err(at!(StreamingError::InputTooShort));
        }
        for i in 0..count as usize {
            let off = i
                .checked_mul(stride)
                .ok_or(at!(StreamingError::InputTooShort))?;
            self.push_row(&buf[off..]).at()?;
        }
        Ok(self.output_rows_available())
    }

    /// Push one row of f32 input pixels. Premultiplies (if needed) and caches the row.
    ///
    /// When a source region is set, rows outside the vertical range are skipped.
    /// The row must be full-width (`in_width * channels` elements).
    ///
    /// Caller MUST drain all available output rows before pushing the next input row.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::AlreadyFinished`] if called after `finish()`.
    /// Returns [`StreamingError::InputTooShort`] if `row` is shorter than required.
    /// Returns [`StreamingError::RingBufferOverflow`] if output was not drained.
    pub fn push_row_f32(&mut self, row: &[f32]) -> Result<(), At<StreamingError>> {
        debug_assert_eq!(
            self.path,
            StreamingPath::F32,
            "push_row_f32 requires f32 path"
        );
        let Some(row) = self.typed_input_row(row)? else {
            return Ok(());
        };
        let pixel_len = row.len();
        self.temp_input_f32[..pixel_len].copy_from_slice(row);

        if self.needs_premul {
            simd::premultiply_row(&mut self.temp_input_f32[..pixel_len], self.channels);
        }

        self.push_row_internal().at()
    }

    /// Push one row of f32 input by writing directly into the resizer's internal buffer.
    ///
    /// The closure receives `&mut [f32]` of length `resize_in_width * channels`
    /// (crop width if cropping, else full width). Write your f32 pixel data into
    /// this slice. After the closure returns, premultiply and cache run without
    /// a `copy_from_slice` (saves one memcpy vs `push_row_f32`).
    ///
    /// When a source region is set, the caller must handle vertical crop
    /// externally and only call this for rows within the crop region.
    ///
    /// Caller MUST drain all available output rows before pushing the next input row.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::AlreadyFinished`] if called after `finish()`.
    /// Returns [`StreamingError::RingBufferOverflow`] if output was not drained.
    pub fn push_row_f32_with<F: FnOnce(&mut [f32])>(
        &mut self,
        f: F,
    ) -> Result<(), At<StreamingError>> {
        debug_assert_eq!(
            self.path,
            StreamingPath::F32,
            "push_row_f32_with requires f32 path"
        );
        if self.finished {
            return Err(at!(StreamingError::AlreadyFinished));
        }
        let pixel_len = self.config.resize_in_width() as usize * self.channels;
        f(&mut self.temp_input_f32[..pixel_len]);

        if self.needs_premul {
            simd::premultiply_row(&mut self.temp_input_f32[..pixel_len], self.channels);
        }

        self.push_row_internal().at()
    }

    /// Push one row of u16 input pixels. Linearizes, premultiplies, and caches the row.
    ///
    /// Uses the sRGB transfer function to linearize u16 values (0-65535)
    /// before filtering in f32 linear-light space.
    ///
    /// Caller MUST drain all available output rows before pushing the next input row.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::AlreadyFinished`] if called after `finish()`.
    /// Returns [`StreamingError::InputTooShort`] if `row` is shorter than required.
    /// Returns [`StreamingError::RingBufferOverflow`] if output was not drained.
    pub fn push_row_u16(&mut self, row: &[u16]) -> Result<(), At<StreamingError>> {
        let Some(pixel_data) = self.typed_input_row(row)? else {
            return Ok(());
        };
        let pixel_len = pixel_data.len();

        if self.channels == 2
            && matches!(
                self.config.effective_input_transfer(),
                Transfer::Linear | Transfer::Srgb
            )
        {
            let row = &mut self.temp_input_f32[..pixel_len];
            for (sample, &source) in row.iter_mut().zip(pixel_data) {
                *sample = f32::from(source) * (1.0 / 65535.0);
            }
            if self.config.effective_input_transfer() == Transfer::Srgb {
                color::map_gray(row, linear_srgb::default::srgb_to_linear_extended_slice);
            }
            if self.needs_premul {
                simd::gray_alpha::premultiply(row);
            }
            return self.push_row_internal().at();
        }

        match self.config.effective_input_transfer() {
            Transfer::Srgb => {
                Srgb.u16_to_linear_f32(
                    pixel_data,
                    &mut self.temp_input_f32[..pixel_len],
                    &(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul && self.channels == 4,
                );
            }
            Transfer::Linear => {
                crate::transfer::NoTransfer.u16_to_linear_f32(
                    pixel_data,
                    &mut self.temp_input_f32[..pixel_len],
                    &(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul && self.channels == 4,
                );
            }
            t if t.is_bt709_curve() => {
                Bt709.u16_to_linear_f32(
                    pixel_data,
                    &mut self.temp_input_f32[..pixel_len],
                    &(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul && self.channels == 4,
                );
            }
            Transfer::Pq => {
                Pq.u16_to_linear_f32(
                    pixel_data,
                    &mut self.temp_input_f32[..pixel_len],
                    &(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul && self.channels == 4,
                );
            }
            Transfer::Hlg(_) => {
                Hlg.u16_to_linear_f32(
                    pixel_data,
                    &mut self.temp_input_f32[..pixel_len],
                    &(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul && self.channels == 4,
                );
            }
            _ => {
                crate::transfer::NoTransfer.u16_to_linear_f32(
                    pixel_data,
                    &mut self.temp_input_f32[..pixel_len],
                    &(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul && self.channels == 4,
                );
            }
        }

        if self.needs_premul && self.channels == 2 {
            simd::gray_alpha::premultiply(&mut self.temp_input_f32[..pixel_len]);
        }

        self.push_row_internal().at()
    }

    fn typed_input_row<'a, T>(
        &mut self,
        row: &'a [T],
    ) -> Result<Option<&'a [T]>, At<StreamingError>> {
        if self.finished {
            return Err(at!(StreamingError::AlreadyFinished));
        }
        if row.len() < self.source_in_width as usize * self.channels {
            return Err(at!(StreamingError::InputTooShort));
        }
        if self.has_crop {
            let src_y = self.source_row_index;
            self.source_row_index += 1;
            if src_y < self.crop_y_start || src_y >= self.crop_y_end {
                return Ok(None);
            }
        }
        let len = self.config.resize_in_width() as usize * self.channels;
        Ok(Some(&row[self.crop_x_offset..self.crop_x_offset + len]))
    }

    #[cfg(feature = "convert")]
    pub(crate) fn push_row_native_f16(&mut self, row: &[u16]) -> Result<(), At<StreamingError>> {
        let Some(row) = self.typed_input_row(row)? else {
            return Ok(());
        };
        if self.needs_premul {
            let work = &mut self.temp_input_f32[..row.len()];
            simd::f16_to_f32_row(row, work);
            simd::premultiply_row(work, self.channels);
            return self.push_row_internal();
        }

        self.check_ring_buffer().at()?;
        let slot = self.cache_write_idx % self.cache_size;
        let dst = &mut self.v_cache[slot][..row.len()];
        #[cfg(target_arch = "wasm32")]
        simd::f16_to_f32_row(row, dst);
        #[cfg(not(target_arch = "wasm32"))]
        dst.copy_from_slice(row);
        self.cache_write_idx += 1;
        self.input_rows_received += 1;
        self.eagerly_capture_orient_rows();
        Ok(())
    }

    /// Push one row of i16 data directly into the i16 ring buffer.
    ///
    /// For [`WorkingFormat::I16Srgb`]: values are u8-range (0–255) zero-extended to i16.
    /// For [`WorkingFormat::I16Linear`]: values are linear i12 (0–4095).
    ///
    /// This skips the input transfer function entirely — the caller is responsible
    /// for providing correctly-formatted data. Use [`working_format()`](Self::working_format)
    /// to determine what format is expected.
    ///
    /// # Panics (debug)
    ///
    /// Panics if `working_format()` is [`WorkingFormat::F32`].
    pub fn push_row_i16(&mut self, row: &[i16]) -> Result<(), At<StreamingError>> {
        debug_assert!(
            matches!(self.path, StreamingPath::I16Srgb | StreamingPath::I16Linear),
            "push_row_i16 requires an i16 path"
        );
        if self.finished {
            return Err(at!(StreamingError::AlreadyFinished));
        }
        let source_row_len = self.source_in_width as usize * self.channels;
        if row.len() < source_row_len {
            return Err(at!(StreamingError::InputTooShort));
        }

        // Vertical crop
        if self.has_crop {
            let src_y = self.source_row_index;
            self.source_row_index += 1;
            if src_y < self.crop_y_start || src_y >= self.crop_y_end {
                return Ok(());
            }
        }

        let pixel_len = self.config.resize_in_width() as usize * self.channels;
        let row = &row[self.crop_x_offset..self.crop_x_offset + pixel_len];

        match self.path {
            StreamingPath::I16Srgb => {
                // H-first: H-filter i16 input → ring buffer (out_width wide)
                self.check_ring_buffer().at()?;
                let cache_slot = self.cache_write_idx % self.cache_size;
                let i16_h_weights = self.i16_h_weights.as_ref().unwrap();
                let out_row_len = self.config.out_width as usize * self.channels;
                // Copy to linearized_row for SIMD padding, then H-filter
                self.linearized_row_i16
                    .resize(pixel_len + i16_h_weights.groups4 * 16, 0);
                self.linearized_row_i16[..pixel_len].copy_from_slice(&row[..pixel_len]);
                for v in &mut self.linearized_row_i16[pixel_len..] {
                    *v = 0;
                }
                simd::filter_h_i16_i16(
                    &self.linearized_row_i16,
                    &mut self.i16_v_cache[cache_slot][..out_row_len],
                    i16_h_weights,
                    self.channels,
                );
                self.cache_write_idx += 1;
                self.input_rows_received += 1;
                self.eagerly_capture_orient_rows();
                Ok(())
            }
            StreamingPath::I16Linear => {
                // H-first: H-filter i16 input → ring buffer (out_width wide)
                self.linearized_row_i16[..pixel_len].copy_from_slice(&row[..pixel_len]);
                for v in &mut self.linearized_row_i16[pixel_len..] {
                    *v = 0;
                }
                self.check_ring_buffer().at()?;
                let cache_slot = self.cache_write_idx % self.cache_size;
                let i16_h_weights = self.i16_h_weights.as_ref().unwrap();
                let out_row_len = self.config.out_width as usize * self.channels;
                simd::filter_h_i16_i16(
                    &self.linearized_row_i16,
                    &mut self.i16_v_cache[cache_slot][..out_row_len],
                    i16_h_weights,
                    self.channels,
                );
                self.cache_write_idx += 1;
                self.input_rows_received += 1;
                self.eagerly_capture_orient_rows();
                Ok(())
            }
            StreamingPath::F32 => unreachable!("guarded by debug_assert"),
        }
    }

    /// Push one row of linear f32 data, skipping the input transfer function.
    ///
    /// Data must already be in linear-light f32 space. The resizer will still
    /// premultiply if needed, but skips linearization.
    ///
    /// # Panics (debug)
    ///
    /// Panics if `working_format()` is not [`WorkingFormat::F32`].
    pub fn push_row_linear_f32(&mut self, row: &[f32]) -> Result<(), At<StreamingError>> {
        debug_assert_eq!(
            self.path,
            StreamingPath::F32,
            "push_row_linear_f32 requires f32 path"
        );
        if self.finished {
            return Err(at!(StreamingError::AlreadyFinished));
        }
        let source_row_len = self.source_in_width as usize * self.channels;
        if row.len() < source_row_len {
            return Err(at!(StreamingError::InputTooShort));
        }

        // Vertical crop
        if self.has_crop {
            let src_y = self.source_row_index;
            self.source_row_index += 1;
            if src_y < self.crop_y_start || src_y >= self.crop_y_end {
                return Ok(());
            }
        }

        let pixel_len = self.config.resize_in_width() as usize * self.channels;
        self.temp_input_f32[..pixel_len]
            .copy_from_slice(&row[self.crop_x_offset..self.crop_x_offset + pixel_len]);

        if self.needs_premul {
            simd::premultiply_row(&mut self.temp_input_f32[..pixel_len], self.channels);
        }

        self.push_row_internal().at()
    }

    /// Signal end of input. No more rows may be pushed after this call.
    ///
    /// Returns the number of output rows still available to drain.
    ///
    /// After calling `finish()`, drain remaining output rows:
    /// ```ignore
    /// let remaining = resizer.finish();
    /// for _ in 0..remaining {
    ///     if let Some(row) = resizer.next_output_row() {
    ///         encoder.write_row(row);
    ///     }
    /// }
    /// ```
    pub fn finish(&mut self) -> u32 {
        self.finished = true;
        if !self.orient.keeps_row_index() {
            self.eagerly_capture_orient_rows();
            self.apply_orient_transform();
        }
        self.output_rows_available()
    }

    /// Control whether `push_row*` defers eager orientation capture to the caller.
    #[inline]
    pub(crate) fn set_defer_orient_capture(&mut self, defer: bool) {
        self.defer_orient_capture = defer;
    }

    /// Signal end of input with cooperative cancellation during orientation capture.
    ///
    /// Returns `(output_rows_available, newly_captured_orient_rows)`.
    pub(crate) fn finish_with_stop(
        &mut self,
        stop: Option<&dyn how_far::Stop>,
    ) -> Result<(u32, u32), how_far::StopReason> {
        self.finished = true;
        let mut captured = 0;
        if !self.orient.keeps_row_index() {
            captured = self.eagerly_capture_orient_rows_with_stop(stop)?;
            if let Some(s) = stop {
                s.check()?;
            }
            self.apply_orient_transform();
        }
        Ok((self.output_rows_available(), captured))
    }

    // =========================================================================
    // Output methods — lazy pull-based production
    // =========================================================================

    /// Pull the next output row as u8. Returns `None` if more input is needed
    /// or all output rows have been produced.
    ///
    /// When padding is set, emits padding rows (top/bottom) and pads content
    /// rows (left/right) automatically. The returned slice length is
    /// `output_row_len()` (which includes padding width).
    ///
    /// When orientation is set, non-row-local transforms buffer internally
    /// and only return rows after `finish()` has been called. FlipH is
    /// applied per-row with no buffering.
    ///
    /// Lazily produces one output row: V-filter → H-filter → composite → unpremultiply → u8 convert.
    /// The returned slice borrows from the resizer's internal buffer and is valid
    /// until the next method call on this resizer.
    /// Returns `None` without consuming output when
    /// [`with_orientation`](Self::with_orientation) selects a non-identity transform
    /// and the configured output sample type is not `U8`.
    pub fn next_output_row(&mut self) -> Option<&[u8]> {
        // Identity: produce normally (most common path)
        if self.orient.is_identity() {
            return self.next_output_row_unoriented();
        }

        if self.config.output_sample_type() != SampleType::U8 {
            return None;
        }

        // Non-row-local orientation: serve from orient_buf after transform is applied
        if !self.orient.keeps_row_index() {
            if !self.orient_ready || self.orient_rows_emitted >= self.oriented_h {
                return None;
            }
            let OrientBuf::U8(ref buf) = self.orient_buf else {
                return None;
            };
            let row_len = self.oriented_w as usize * self.channels;
            let offset = self.orient_rows_emitted as usize * row_len;
            self.orient_rows_emitted += 1;
            return Some(&buf[offset..offset + row_len]);
        }

        // FlipH: produce into output_buf_u8, flip pixels in-place.
        // We produce directly and flip, avoiding borrow aliasing.
        if !self.has_padding {
            if !self.can_produce_next_output() {
                return None;
            }
            let row_len = self.config.out_width as usize * self.channels;
            let mut tmp = core::mem::take(&mut self.output_buf_u8);
            match self.path {
                StreamingPath::I16Srgb => self.produce_next_i16_srgb(&mut tmp[..row_len]),
                StreamingPath::I16Linear => self.produce_next_i16_linear(&mut tmp[..row_len]),
                StreamingPath::F32 => {
                    self.produce_next_f32_composited();
                    Self::unpremul_and_encode_u8(
                        &mut self.temp_output_f32[..row_len],
                        &mut tmp[..row_len],
                        self.config.effective_output_transfer(),
                        self.channels,
                        self.alpha_is_last,
                        self.needs_premul,
                    );
                }
            }
            orient::flip_h_samples(&mut tmp[..row_len], self.channels);
            self.output_buf_u8 = tmp;
            Some(&self.output_buf_u8[..row_len])
        } else {
            // Padded FlipH: produce into padded buffer, flip entire row
            let total_row_len = self.config.total_output_row_len();

            // Phase 1: top padding
            if self.pad_top_emitted < self.pad_top {
                self.pad_top_emitted += 1;
                // Padding is uniform color — flipping is identity, but do it for correctness
                if self.output_buf_u8.len() < total_row_len {
                    self.output_buf_u8.resize(total_row_len, 0);
                }
                self.output_buf_u8[..total_row_len]
                    .copy_from_slice(&self.pad_full_row_u8[..total_row_len]);
                orient::flip_h_samples(&mut self.output_buf_u8[..total_row_len], self.channels);
                return Some(&self.output_buf_u8[..total_row_len]);
            }

            // Phase 2: content rows with left/right padding. Produce into a
            // copy of the padding template and flip the copy: flipping the
            // template itself would mirror its padding, and the next row's
            // content would land beside the previous row's flipped pixels
            // when the margins are uneven (#25).
            if self.output_rows_produced < self.config.out_height {
                if !self.can_produce_next_output() {
                    return None;
                }
                self.produce_content_row_to_output_buf(total_row_len);
                orient::flip_h_samples(&mut self.output_buf_u8[..total_row_len], self.channels);
                return Some(&self.output_buf_u8[..total_row_len]);
            }

            // Phase 3: bottom padding
            if self.pad_bottom_emitted < self.pad_bottom {
                self.pad_bottom_emitted += 1;
                if self.output_buf_u8.len() < total_row_len {
                    self.output_buf_u8.resize(total_row_len, 0);
                }
                self.output_buf_u8[..total_row_len]
                    .copy_from_slice(&self.pad_full_row_u8[..total_row_len]);
                orient::flip_h_samples(&mut self.output_buf_u8[..total_row_len], self.channels);
                return Some(&self.output_buf_u8[..total_row_len]);
            }

            None
        }
    }

    /// Pull the next output row directly into a caller-provided u8 buffer.
    /// Returns `true` if a row was produced, `false` if more input is needed.
    ///
    /// `dst` must be at least `output_row_len()` elements long.
    /// For identity orientation, writes directly to the caller's buffer.
    /// Other orientations copy the same row returned by
    /// [`next_output_row`](Self::next_output_row), with the same availability.
    pub fn next_output_row_into(&mut self, dst: &mut [u8]) -> bool {
        if !self.orient.is_identity() {
            if self.config.output_sample_type() != SampleType::U8 {
                return false;
            }
            let dst = &mut dst[..self.output_row_len()];
            let Some(row) = self.next_output_row() else {
                return false;
            };
            dst.copy_from_slice(row);
            return true;
        }

        if !self.has_padding {
            return self.next_content_row_u8_into(dst);
        }
        let total_row_len = self.config.total_output_row_len();

        // Phase 1: top padding
        if self.pad_top_emitted < self.pad_top {
            self.pad_top_emitted += 1;
            dst[..total_row_len].copy_from_slice(&self.pad_full_row_u8[..total_row_len]);
            return true;
        }

        // Phase 2: content rows with left/right padding
        if self.output_rows_produced < self.config.out_height {
            if !self.can_produce_next_output() {
                return false;
            }
            let content_len = self.config.out_width as usize * self.channels;
            let content_start = self.pad_left_elements;
            // Fill left and right padding
            dst[..content_start].copy_from_slice(&self.pad_full_row_u8[..content_start]);
            let right_start = content_start + content_len;
            dst[right_start..total_row_len]
                .copy_from_slice(&self.pad_full_row_u8[right_start..total_row_len]);
            // Produce content
            match self.path {
                StreamingPath::I16Srgb => {
                    self.produce_next_i16_srgb(
                        &mut dst[content_start..content_start + content_len],
                    );
                }
                StreamingPath::I16Linear => {
                    self.produce_next_i16_linear(
                        &mut dst[content_start..content_start + content_len],
                    );
                }
                StreamingPath::F32 => {
                    self.produce_next_f32_composited();
                    Self::unpremul_and_encode_u8(
                        &mut self.temp_output_f32[..content_len],
                        &mut dst[content_start..content_start + content_len],
                        self.config.effective_output_transfer(),
                        self.channels,
                        self.alpha_is_last,
                        self.needs_premul,
                    );
                }
            }
            return true;
        }

        // Phase 3: bottom padding
        if self.pad_bottom_emitted < self.pad_bottom {
            self.pad_bottom_emitted += 1;
            dst[..total_row_len].copy_from_slice(&self.pad_full_row_u8[..total_row_len]);
            return true;
        }

        false
    }

    /// Pull the next output row as f32. Returns `None` if more input is needed.
    ///
    /// When padding is set, includes padding pixels in the returned slice.
    /// The returned slice borrows from the resizer's internal buffer.
    /// When [`with_orientation`](Self::with_orientation) selects a non-identity
    /// transform, applies the orientation when the configured output sample type
    /// is `F32`, and returns `None` without consuming output otherwise.
    pub fn next_output_row_f32(&mut self) -> Option<&[f32]> {
        if self.orient.is_identity() {
            return self.produce_unoriented_row_f32_mut(false).map(|r| &*r);
        }
        if self.config.output_sample_type() != SampleType::F32 {
            return None;
        }
        if !self.orient.keeps_row_index() {
            if !self.orient_ready || self.orient_rows_emitted >= self.oriented_h {
                return None;
            }
            let OrientBuf::F32(ref buf) = self.orient_buf else {
                return None;
            };
            let row_len = self.oriented_w as usize * self.channels;
            let offset = self.orient_rows_emitted as usize * row_len;
            self.orient_rows_emitted += 1;
            return Some(&buf[offset..offset + row_len]);
        }
        let channels = self.channels;
        let row = self.produce_unoriented_row_f32_mut(true)?;
        orient::flip_h_samples(row, channels);
        Some(&*row)
    }

    /// Pull the next `f32` output row directly into a caller-provided slice.
    ///
    /// `dst` must have length `>= self.output_row_len()`. Returns `true` if a row
    /// was written, or `false` if more input is needed, all rows have been emitted,
    /// or a non-identity orientation was configured with a non-`F32` output format.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len() < self.output_row_len()`.
    pub fn next_output_row_f32_into(&mut self, dst: &mut [f32]) -> bool {
        let row_len = self.output_row_len();
        assert!(
            dst.len() >= row_len,
            "dst buffer too small: {} < {}",
            dst.len(),
            row_len
        );
        if let Some(row) = self.next_output_row_f32() {
            dst[..row_len].copy_from_slice(row);
            true
        } else {
            false
        }
    }

    fn produce_unoriented_row_f32_mut(&mut self, restore_padding: bool) -> Option<&mut [f32]> {
        debug_assert_eq!(
            self.path,
            StreamingPath::F32,
            "next_output_row_f32 requires f32 path"
        );

        if !self.has_padding {
            if !self.can_produce_next_output() {
                return None;
            }
            self.produce_next_f32();
            let row_len = self.config.out_width as usize * self.channels;
            return Some(&mut self.temp_output_f32[..row_len]);
        }

        let total_row_len = self.config.total_output_row_len();

        // Phase 1: top padding
        if self.pad_top_emitted < self.pad_top {
            self.pad_top_emitted += 1;
            self.padded_output_buf_f32[..total_row_len]
                .copy_from_slice(&self.pad_full_row_f32[..total_row_len]);
            return Some(&mut self.padded_output_buf_f32[..total_row_len]);
        }

        // Phase 2: content rows
        if self.output_rows_produced < self.config.out_height {
            if !self.can_produce_next_output() {
                return None;
            }
            self.produce_next_f32();
            let content_len = self.config.out_width as usize * self.channels;
            let content_start = self.pad_left_elements;
            if restore_padding {
                self.padded_output_buf_f32[..total_row_len]
                    .copy_from_slice(&self.pad_full_row_f32[..total_row_len]);
            }
            self.padded_output_buf_f32[content_start..content_start + content_len]
                .copy_from_slice(&self.temp_output_f32[..content_len]);
            return Some(&mut self.padded_output_buf_f32[..total_row_len]);
        }

        // Phase 3: bottom padding
        if self.pad_bottom_emitted < self.pad_bottom {
            self.pad_bottom_emitted += 1;
            self.padded_output_buf_f32[..total_row_len]
                .copy_from_slice(&self.pad_full_row_f32[..total_row_len]);
            return Some(&mut self.padded_output_buf_f32[..total_row_len]);
        }

        None
    }

    /// Pull the next output row as u16. Returns `None` if more input is needed.
    ///
    /// Uses the configured transfer function to convert from linear f32 to encoded u16.
    /// When [`with_orientation`](Self::with_orientation) selects a non-identity
    /// transform, applies the orientation when the configured output sample type
    /// is `U16`, and returns `None` without consuming output otherwise.
    pub fn next_output_row_u16(&mut self) -> Option<&[u16]> {
        if self.orient.is_identity() {
            return self.produce_unoriented_row_u16_mut(false).map(|r| &*r);
        }
        if self.config.output_sample_type() != SampleType::U16 {
            return None;
        }
        if !self.orient.keeps_row_index() {
            if !self.orient_ready || self.orient_rows_emitted >= self.oriented_h {
                return None;
            }
            let OrientBuf::U16(ref buf) = self.orient_buf else {
                return None;
            };
            let row_len = self.oriented_w as usize * self.channels;
            let offset = self.orient_rows_emitted as usize * row_len;
            self.orient_rows_emitted += 1;
            return Some(&buf[offset..offset + row_len]);
        }
        let channels = self.channels;
        let row = self.produce_unoriented_row_u16_mut(true)?;
        orient::flip_h_samples(row, channels);
        Some(&*row)
    }

    fn produce_unoriented_row_u16_mut(&mut self, restore_padding: bool) -> Option<&mut [u16]> {
        debug_assert_eq!(
            self.path,
            StreamingPath::F32,
            "next_output_row_u16 requires f32 path"
        );

        if !self.has_padding {
            if !self.can_produce_next_output() {
                return None;
            }
            self.produce_next_f32();
            let row_len = self.config.out_width as usize * self.channels;
            Self::encode_output_u16(
                &self.temp_output_f32[..row_len],
                &mut self.output_buf_u16[..row_len],
                self.config.effective_output_transfer(),
                self.channels,
                self.alpha_is_last,
            );
            return Some(&mut self.output_buf_u16[..row_len]);
        }

        let total_row_len = self.config.total_output_row_len();

        // Phase 1: top padding
        if self.pad_top_emitted < self.pad_top {
            self.pad_top_emitted += 1;
            self.padded_output_buf_u16[..total_row_len]
                .copy_from_slice(&self.pad_full_row_u16[..total_row_len]);
            return Some(&mut self.padded_output_buf_u16[..total_row_len]);
        }

        // Phase 2: content rows
        if self.output_rows_produced < self.config.out_height {
            if !self.can_produce_next_output() {
                return None;
            }
            self.produce_next_f32();
            let content_len = self.config.out_width as usize * self.channels;
            let content_start = self.pad_left_elements;
            if restore_padding {
                self.padded_output_buf_u16[..total_row_len]
                    .copy_from_slice(&self.pad_full_row_u16[..total_row_len]);
            }
            Self::encode_output_u16(
                &self.temp_output_f32[..content_len],
                &mut self.padded_output_buf_u16[content_start..content_start + content_len],
                self.config.effective_output_transfer(),
                self.channels,
                self.alpha_is_last,
            );
            return Some(&mut self.padded_output_buf_u16[..total_row_len]);
        }

        // Phase 3: bottom padding
        if self.pad_bottom_emitted < self.pad_bottom {
            self.pad_bottom_emitted += 1;
            self.padded_output_buf_u16[..total_row_len]
                .copy_from_slice(&self.pad_full_row_u16[..total_row_len]);
            return Some(&mut self.padded_output_buf_u16[..total_row_len]);
        }

        None
    }

    /// Pull the next output row directly into a caller-provided u16 buffer.
    /// Returns `true` if a row was produced, `false` if more input is needed.
    ///
    /// `dst` must be at least `output_row_len()` elements long.
    /// For identity orientation, writes directly to the caller's buffer.
    /// For other orientations, copies the oriented row when the configured
    /// output sample type is `U16`, and returns `false` without consuming
    /// output otherwise.
    pub fn next_output_row_u16_into(&mut self, dst: &mut [u16]) -> bool {
        if !self.orient.is_identity() {
            if self.config.output_sample_type() != SampleType::U16 {
                return false;
            }
            let row_len = self.output_row_len();
            let Some(row) = self.next_output_row_u16() else {
                return false;
            };
            dst[..row_len].copy_from_slice(row);
            return true;
        }
        debug_assert_eq!(
            self.path,
            StreamingPath::F32,
            "next_output_row_u16_into requires f32 path"
        );

        if !self.has_padding {
            if !self.can_produce_next_output() {
                return false;
            }
            self.produce_next_f32();
            let row_len = self.config.out_width as usize * self.channels;
            Self::encode_output_u16(
                &self.temp_output_f32[..row_len],
                &mut dst[..row_len],
                self.config.effective_output_transfer(),
                self.channels,
                self.alpha_is_last,
            );
            return true;
        }

        let total_row_len = self.config.total_output_row_len();

        // Phase 1: top padding
        if self.pad_top_emitted < self.pad_top {
            self.pad_top_emitted += 1;
            dst[..total_row_len].copy_from_slice(&self.pad_full_row_u16[..total_row_len]);
            return true;
        }

        // Phase 2: content rows
        if self.output_rows_produced < self.config.out_height {
            if !self.can_produce_next_output() {
                return false;
            }
            let content_len = self.config.out_width as usize * self.channels;
            let content_start = self.pad_left_elements;
            // Fill padding
            dst[..content_start].copy_from_slice(&self.pad_full_row_u16[..content_start]);
            let right_start = content_start + content_len;
            dst[right_start..total_row_len]
                .copy_from_slice(&self.pad_full_row_u16[right_start..total_row_len]);
            // Produce content
            self.produce_next_f32();
            Self::encode_output_u16(
                &self.temp_output_f32[..content_len],
                &mut dst[content_start..content_start + content_len],
                self.config.effective_output_transfer(),
                self.channels,
                self.alpha_is_last,
            );
            return true;
        }

        // Phase 3: bottom padding
        if self.pad_bottom_emitted < self.pad_bottom {
            self.pad_bottom_emitted += 1;
            dst[..total_row_len].copy_from_slice(&self.pad_full_row_u16[..total_row_len]);
            return true;
        }

        false
    }

    /// Pull the next output row as premultiplied linear f32 — **before** compositing
    /// and unpremultiply. This is the building block for external two-stream compositing.
    ///
    /// Returns `None` if more input rows are needed. Applies the
    /// [`with_mask`](Self::with_mask) mask, if any, but NOT the owned
    /// background or unpremultiply — the caller handles both.
    ///
    /// Requires the f32 path (panics on i16 paths). The f32 path is selected
    /// automatically for compositing-eligible configs (linear, 3ch, f32 I/O, u16 I/O),
    /// or can be forced with `.linear()` on the builder.
    ///
    /// Padding is NOT included in the returned slice — only resize content rows are
    /// returned. Use [`total_output_width()`](ResizeConfig::total_output_width) and
    /// the padding config to assemble the final output.
    ///
    /// # Two-stream compositing example
    ///
    /// ```ignore
    /// let mut fg = StreamingResize::new(&fg_config);
    /// let mut bg = StreamingResize::new(&bg_config);
    ///
    /// // Push rows to both resizers...
    ///
    /// // Pull and composite:
    /// let fg_row = fg.next_output_row_premul_linear_f32().unwrap();
    /// let mut composited = fg_row.to_vec();
    /// let bg_row = bg.next_output_row_premul_linear_f32().unwrap();
    /// composite_over_premul(&mut composited, bg_row, 4);
    /// unpremultiply_f32_row(&mut composited);
    /// // encode composited to u8...
    /// ```
    /// Returns `None` without consuming output when
    /// [`with_orientation`](Self::with_orientation) selects a non-identity transform.
    pub fn next_output_row_premul_linear_f32(&mut self) -> Option<&[f32]> {
        if !self.orient.is_identity() {
            return None;
        }
        self.next_premul_linear_row::<false>()
    }

    #[cfg(feature = "convert")]
    pub(crate) fn next_output_row_premul_linear_exact(&mut self) -> Option<&[f32]> {
        self.next_premul_linear_row::<true>()
    }

    #[cfg(feature = "convert")]
    pub(crate) fn next_native_float_row(&mut self) -> Option<&[f32]> {
        if !self.can_produce_next_output() {
            return None;
        }
        self.produce_next_f32_raw::<true>();
        let len = self.output_row_len();
        let tf = self.config.effective_output_transfer();
        let row = &mut self.temp_output_f32[..len];
        if self.needs_premul && self.channels == 2 {
            simd::gray_alpha::unpremultiply::<true>(row);
        } else if self.needs_premul {
            for [r, g, b, a] in row.as_chunks_mut::<4>().0 {
                // Preserve conversion semantics for all positive alpha, including subnormals.
                if *a > 0.0 {
                    *r /= *a;
                    *g /= *a;
                    *b /= *a;
                } else {
                    [*r, *g, *b] = [0.0; 3];
                }
            }
        }
        if self.channels == 2 {
            if tf == Transfer::Srgb {
                color::map_gray(row, linear_srgb::default::linear_to_srgb_extended_slice);
            }
            // Preserve quantization from the old RGBA-to-gray output path.
            let [r, g, b] = zenpixels::Primaries::Bt709.luma_weights();
            for [gray, _] in row.as_chunks_mut::<2>().0 {
                let y = *gray;
                *gray = r * y + g * y + b * y;
            }
        }
        Some(row)
    }

    #[cfg(feature = "convert")]
    pub(crate) fn next_native_u8(&mut self) -> Option<&[u8]> {
        let len = self.next_native_float_row()?.len();
        let tf = self.native_output_transfer();
        Self::encode_output_u8(
            &self.temp_output_f32[..len],
            &mut self.output_buf_u8[..len],
            tf,
            self.channels,
            self.alpha_is_last,
        );
        Some(&self.output_buf_u8[..len])
    }

    #[cfg(feature = "convert")]
    pub(crate) fn native_output_transfer(&self) -> Transfer {
        if self.channels == 2 {
            Transfer::Linear
        } else {
            self.config.effective_output_transfer()
        }
    }

    #[cfg(feature = "convert")]
    pub(crate) fn encode_native_u16(&self, tf: Transfer, dst: &mut [u16]) {
        let src = &self.temp_output_f32[..dst.len()];
        if tf == Transfer::Srgb {
            if self.channels == 4 && self.alpha_is_last {
                linear_srgb::default::linear_to_srgb_u16_rgba_slice(src, dst);
            } else {
                linear_srgb::default::linear_to_srgb_u16_slice(src, dst);
            }
        } else {
            Self::encode_output_u16(src, dst, tf, self.channels, self.alpha_is_last);
        }
    }

    fn next_premul_linear_row<const EXACT: bool>(&mut self) -> Option<&[f32]> {
        assert_eq!(
            self.path,
            StreamingPath::F32,
            "next_output_row_premul_linear_f32 requires f32 path (use .linear() on config)"
        );

        if !self.can_produce_next_output() {
            return None;
        }
        self.produce_next_f32_raw::<EXACT>();
        self.apply_mask_f32();
        let row_len = self.config.out_width as usize * self.channels;
        Some(&self.temp_output_f32[..row_len])
    }

    /// Pull the next output row, compositing the resized foreground over a
    /// caller-provided premultiplied linear f32 background row.
    ///
    /// This is the clean API for two-stream compositing: the caller manages the
    /// background stream independently and provides one row at a time.
    ///
    /// `bg_premul_linear` must have at least `out_width * channels` elements.
    /// The compositing uses Porter-Duff source-over in premultiplied linear space.
    /// The [`with_mask`](Self::with_mask) mask, if any, is applied to the
    /// foreground first.
    ///
    /// Requires the f32 path.
    /// Returns `None` without consuming output when
    /// [`with_orientation`](Self::with_orientation) selects a non-identity transform.
    pub fn next_output_row_over(&mut self, bg_premul_linear: &[f32]) -> Option<&[u8]> {
        if !self.orient.is_identity() {
            return None;
        }
        assert_eq!(
            self.path,
            StreamingPath::F32,
            "next_output_row_over requires f32 path"
        );

        if !self.can_produce_next_output() {
            return None;
        }
        self.produce_next_f32_raw::<false>();
        self.apply_mask_f32();
        let row_len = self.config.out_width as usize * self.channels;

        // Composite fg over bg
        if self.channels == 4 {
            composite::composite_over_premul(
                &mut self.temp_output_f32[..row_len],
                &bg_premul_linear[..row_len],
                4,
            );
        }

        // Fused unpremultiply + encode
        Self::unpremul_and_encode_u8(
            &mut self.temp_output_f32[..row_len],
            &mut self.output_buf_u8[..row_len],
            self.config.effective_output_transfer(),
            self.channels,
            self.alpha_is_last,
            self.needs_premul,
        );
        Some(&self.output_buf_u8[..row_len])
    }

    // Non-padded content row helpers (factored out to avoid duplication)

    fn next_content_row_u8(&mut self) -> Option<&[u8]> {
        if !self.can_produce_next_output() {
            return None;
        }
        let row_len = self.config.out_width as usize * self.channels;
        match self.path {
            StreamingPath::I16Srgb | StreamingPath::I16Linear => {
                let mut tmp = core::mem::take(&mut self.output_buf_u8);
                match self.path {
                    StreamingPath::I16Srgb => self.produce_next_i16_srgb(&mut tmp[..row_len]),
                    StreamingPath::I16Linear => self.produce_next_i16_linear(&mut tmp[..row_len]),
                    StreamingPath::F32 => unreachable!(),
                }
                self.output_buf_u8 = tmp;
            }
            StreamingPath::F32 => {
                self.produce_next_f32_composited();
                Self::unpremul_and_encode_u8(
                    &mut self.temp_output_f32[..row_len],
                    &mut self.output_buf_u8[..row_len],
                    self.config.effective_output_transfer(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul,
                );
            }
        }
        Some(&self.output_buf_u8[..row_len])
    }

    fn next_content_row_u8_into(&mut self, dst: &mut [u8]) -> bool {
        if !self.can_produce_next_output() {
            return false;
        }
        let row_len = self.config.out_width as usize * self.channels;
        match self.path {
            StreamingPath::I16Srgb => self.produce_next_i16_srgb(&mut dst[..row_len]),
            StreamingPath::I16Linear => self.produce_next_i16_linear(&mut dst[..row_len]),
            StreamingPath::F32 => {
                self.produce_next_f32_composited();
                Self::unpremul_and_encode_u8(
                    &mut self.temp_output_f32[..row_len],
                    &mut dst[..row_len],
                    self.config.effective_output_transfer(),
                    self.channels,
                    self.alpha_is_last,
                    self.needs_premul,
                );
            }
        }
        true
    }

    // =========================================================================
    // Internal
    // =========================================================================

    /// Fused unpremultiply + sRGB encode when possible, otherwise separate passes.
    fn unpremul_and_encode_u8(
        src: &mut [f32],
        dst: &mut [u8],
        tf: Transfer,
        channels: usize,
        alpha_is_last: bool,
        needs_premul: bool,
    ) {
        // The sRGB encoder clears colors at and below the 1/1024 alpha threshold.
        if needs_premul && tf == Transfer::Srgb && channels == 4 {
            #[cfg(target_arch = "aarch64")]
            if simd::try_unpremultiply_encode_srgb_neon(src, dst) {
                return;
            }
            linear_srgb::default::unpremultiply_linear_to_srgb_u8_rgba_slice(src, dst);
            return;
        }

        // Fallback: separate unpremultiply + encode
        if needs_premul {
            simd::unpremultiply_row(src, channels);
        }
        Self::encode_output_u8(src, dst, tf, channels, alpha_is_last);
    }

    /// Encode linear f32 to u8 using the specified transfer function.
    fn encode_output_u8(
        src: &[f32],
        dst: &mut [u8],
        tf: Transfer,
        channels: usize,
        alpha_is_last: bool,
    ) {
        match tf {
            Transfer::Srgb => color::linear_f32_to_srgb_u8(src, dst, channels, alpha_is_last),
            t if t.is_bt709_curve() => {
                Bt709.linear_f32_to_u8(src, dst, &(), channels, alpha_is_last, false)
            }
            Transfer::Pq => Pq.linear_f32_to_u8(src, dst, &(), channels, alpha_is_last, false),
            Transfer::Hlg(_) => Hlg.linear_f32_to_u8(src, dst, &(), channels, alpha_is_last, false),
            _ if matches!(channels, 2 | 3) => simd::f32_to_u8_row_exact(src, dst),
            _ => simd::f32_to_u8_row(src, dst),
        }
    }

    /// Encode linear f32 to u16 using the specified transfer function.
    fn encode_output_u16(
        src: &[f32],
        dst: &mut [u16],
        tf: Transfer,
        channels: usize,
        alpha_is_last: bool,
    ) {
        match tf {
            Transfer::Srgb => Srgb.linear_f32_to_u16(src, dst, &(), channels, alpha_is_last, false),
            Transfer::Linear => crate::transfer::NoTransfer.linear_f32_to_u16(
                src,
                dst,
                &(),
                channels,
                alpha_is_last,
                false,
            ),
            t if t.is_bt709_curve() => {
                Bt709.linear_f32_to_u16(src, dst, &(), channels, alpha_is_last, false)
            }
            Transfer::Pq => Pq.linear_f32_to_u16(src, dst, &(), channels, alpha_is_last, false),
            Transfer::Hlg(_) => {
                Hlg.linear_f32_to_u16(src, dst, &(), channels, alpha_is_last, false)
            }
            _ => crate::transfer::NoTransfer.linear_f32_to_u16(
                src,
                dst,
                &(),
                channels,
                alpha_is_last,
                false,
            ),
        }
    }

    fn first_output_row_max_input(&self) -> u32 {
        if self.v_weights.is_empty() {
            return 0;
        }
        let left = self.v_weights.left[0];
        let taps = self.v_weights.tap_count(0);
        let right = left + taps as i32 - 1;
        right.max(0) as u32
    }

    /// Check if the next output row can be produced (enough input rows available).
    fn can_produce_next_output(&self) -> bool {
        let out_y = self.output_rows_produced;
        if out_y >= self.config.out_height {
            return false;
        }

        let left = self.v_weights.left[out_y as usize];
        let tap_count = self.v_weights.tap_count(out_y as usize);
        let right = left + tap_count as i32 - 1;

        let resize_in_h = self.config.resize_in_height();
        let needed_max = right.min(resize_in_h as i32 - 1).max(0) as u32;
        needed_max < self.input_rows_received
    }

    /// V-filter → H-filter one output row into `temp_output_f32` (premultiplied linear).
    /// Does NOT apply composite or unpremultiply. Increments `output_rows_produced`.
    /// Caller must check `can_produce_next_output` first.
    fn produce_next_f32_raw<const EXACT: bool>(&mut self) {
        let out_y = self.output_rows_produced;

        let left = self.v_weights.left[out_y as usize];
        let tap_count = self.v_weights.tap_count(out_y as usize);
        let weights = self.v_weights.weights(out_y as usize);
        let resize_in_h = self.config.resize_in_height();
        let in_row_len = self.config.resize_in_width() as usize * self.channels;
        let out_row_len = self.config.out_width as usize * self.channels;

        // Step 1: V-filter the cached samples before the horizontal pass.
        let v_row_len = self.float_cache_active_len(in_row_len);
        #[cfg(not(target_arch = "wasm32"))]
        let exact_packed_vertical = self.uses_exact_rgb8_vertical() || self.channels == 2;
        with_v_rows(
            &self.v_cache,
            self.cache_size,
            left,
            tap_count,
            resize_in_h,
            v_row_len,
            |rows| {
                let dst = &mut self.temp_v_output[..v_row_len];
                #[cfg(target_arch = "wasm32")]
                simd::filter_v_row_f32(rows, dst, weights);
                #[cfg(not(target_arch = "wasm32"))]
                {
                    #[cfg(feature = "convert")]
                    if EXACT && self.channels != 2 {
                        return simd::exact::filter_v(rows, &mut dst[..in_row_len], weights);
                    }
                    if exact_packed_vertical {
                        simd::filter_v_row_f16_exact(rows, dst, weights);
                    } else {
                        simd::filter_v_row_f16(rows, dst, weights);
                    }
                }
            },
        );

        // Step 2: H-filter from temp_v_output into temp_output_f32 (out_width-wide)
        // temp_v_output has h_padding zeros beyond in_row_len for SIMD safety
        let h_weights = self.h_weights.as_ref().unwrap();
        if self.channels == 2 {
            simd::gray_alpha::filter_h(
                &self.temp_v_output[..in_row_len],
                &mut self.temp_output_f32[..out_row_len],
                h_weights,
            );
            self.output_rows_produced += 1;
            return;
        }
        #[cfg(feature = "convert")]
        if EXACT {
            simd::exact::filter_h(
                &self.temp_v_output,
                &mut self.temp_output_f32[..out_row_len],
                h_weights,
                self.channels,
            );
            self.output_rows_produced += 1;
            return;
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(plan) = &self.rgb_downscale
            && plan.filter(
                &self.temp_v_output,
                &mut self.temp_input_f32,
                &mut self.temp_output_f32[..out_row_len],
                h_weights,
            )
        {
            self.output_rows_produced += 1;
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(plan) = &self.rgb_upscale
            && plan.apply(
                &self.temp_v_output,
                &mut self.temp_output_f32[..out_row_len],
                h_weights,
            )
        {
            self.output_rows_produced += 1;
            return;
        }
        simd::filter_h_row_f32(
            &self.temp_v_output,
            &mut self.temp_output_f32[..out_row_len],
            h_weights,
            self.channels,
        );

        self.output_rows_produced += 1;
    }

    /// V-filter → H-filter → mask → composite → unpremultiply one output row.
    /// Result in `temp_output_f32`. Increments `output_rows_produced`.
    ///
    /// Mask runs before composite so that:
    /// - Mask-only (PNG): mask shapes alpha → no composite → transparent output
    /// - Composite-only (JPEG): no mask → composite over bg → opaque output
    /// - Mask + composite (rounded corners on white → JPEG): mask cuts corners
    ///   to transparent → composite fills transparent with bg → white corners
    ///
    /// Produce one f32 output row: V-filter → H-filter → mask → composite → unpremultiply.
    fn produce_next_f32(&mut self) {
        self.produce_next_f32_composited();

        if self.needs_premul {
            let out_row_len = self.config.out_width as usize * self.channels;
            simd::unpremultiply_row(&mut self.temp_output_f32[..out_row_len], self.channels);
        }
    }

    /// Apply the output mask (if any) to the row `produce_next_f32_raw` just
    /// produced in `temp_output_f32`: before composite, before unpremultiply.
    /// Uses span hints to skip the opaque centre and zero transparent edges,
    /// only running the per-pixel multiply on partial spans.
    fn apply_mask_f32(&mut self) {
        if let Some(ref mask) = self.mask {
            let out_y = self.output_rows_produced - 1; // raw already incremented
            let out_row_len = self.config.out_width as usize * self.channels;
            let row = &mut self.temp_output_f32[..out_row_len];
            if self.channels == 2 {
                use zenblend::mask::MaskFill;
                match mask.fill_mask_row(&mut self.mask_buf, out_y) {
                    MaskFill::AllOpaque => {}
                    MaskFill::AllTransparent => row.fill(0.0),
                    MaskFill::Partial => {
                        for ([gray, alpha], &m) in
                            row.as_chunks_mut::<2>().0.iter_mut().zip(&self.mask_buf)
                        {
                            *gray *= m;
                            *alpha *= m;
                        }
                    }
                }
            } else {
                zenblend::apply_mask_spans(row, &mut self.mask_buf, mask.as_ref(), out_y);
            }
        }
    }

    /// Produce one f32 output row through composite, but skip unpremultiply.
    /// Used by callers that fuse unpremultiply with encoding.
    fn produce_next_f32_composited(&mut self) {
        self.produce_next_f32_raw::<false>();

        let out_y = self.output_rows_produced - 1; // raw already incremented
        let out_row_len = self.config.out_width as usize * self.channels;

        self.apply_mask_f32();

        // composite: blend over background (operates on temp_output_f32)
        composite::composite_dispatch(
            &mut self.temp_output_f32[..out_row_len],
            &mut self.background,
            &mut self.composite_bg_row,
            out_y,
            self.channels as u8,
            self.blend_mode,
        );
    }

    /// Produce one output row via the I16Srgb H-first path.
    /// Ring buffer already contains H-filtered i16 rows (out_width wide).
    /// V-filter directly produces the output — no H-filter step needed.
    ///
    /// Paired-row optimization: when consecutive output rows share the same
    /// V-filter window, both are V-filtered back-to-back (L1-hot data).
    fn produce_next_i16_srgb(&mut self, dst: &mut [u8]) {
        let out_y = self.output_rows_produced as usize;
        let out_h = self.config.out_height as usize;
        let i16_v_weights = self.i16_v_weights.as_ref().unwrap();

        if self.paired_row_ready {
            let out_row_len = self.config.out_width as usize * self.channels;
            dst[..out_row_len].copy_from_slice(&self.paired_row_buf[..out_row_len]);
            self.paired_row_ready = false;
            self.output_rows_produced += 1;
            return;
        }

        let left = i16_v_weights.left[out_y];
        let tap_count = i16_v_weights.tap_count(out_y);
        let weights_a = i16_v_weights.weights(out_y);
        let resize_in_h = self.config.resize_in_height();
        let out_row_len = self.config.out_width as usize * self.channels;

        let can_pair = out_y + 1 < out_h
            && i16_v_weights.left[out_y + 1] == left
            && i16_v_weights.tap_count(out_y + 1) == tap_count;

        // V-filter row A from ring buffer (out_width wide) → temp i16
        with_v_rows(
            &self.i16_v_cache,
            self.cache_size,
            left,
            tap_count,
            resize_in_h,
            out_row_len,
            |rows| {
                simd::filter_v_row_i16(rows, &mut self.temp_v_output_i16[..out_row_len], weights_a);
            },
        );

        simd::encode_i16_output(
            &self.temp_v_output_i16[..out_row_len],
            &mut dst[..out_row_len],
            self.needs_premul,
        );
        self.output_rows_produced += 1;

        // Paired row B: same V-filter rows (L1-hot), different weights
        if can_pair {
            let weights_b = i16_v_weights.weights(out_y + 1);
            with_v_rows(
                &self.i16_v_cache,
                self.cache_size,
                left,
                tap_count,
                resize_in_h,
                out_row_len,
                |rows| {
                    simd::filter_v_row_i16(
                        rows,
                        &mut self.temp_v_output_i16[..out_row_len],
                        weights_b,
                    );
                },
            );

            simd::encode_i16_output(
                &self.temp_v_output_i16[..out_row_len],
                &mut self.paired_row_buf[..out_row_len],
                self.needs_premul,
            );
            self.paired_row_ready = true;
        }
    }

    /// Produce one output row via the I16Linear H-first path.
    /// Ring buffer contains H-filtered linear i16 rows (out_width wide).
    /// V-filter directly produces output — no H-filter step needed.
    fn produce_next_i16_linear(&mut self, dst: &mut [u8]) {
        let out_y = self.output_rows_produced as usize;
        let out_h = self.config.out_height as usize;
        let i16_v_weights = self.i16_v_weights.as_ref().unwrap();

        if self.paired_row_ready {
            let out_row_len = self.config.out_width as usize * self.channels;
            dst[..out_row_len].copy_from_slice(&self.paired_row_buf[..out_row_len]);
            self.paired_row_ready = false;
            self.output_rows_produced += 1;
            return;
        }

        let left = i16_v_weights.left[out_y];
        let tap_count = i16_v_weights.tap_count(out_y);
        let weights_a = i16_v_weights.weights(out_y);
        let resize_in_h = self.config.resize_in_height();
        let out_row_len = self.config.out_width as usize * self.channels;

        let can_pair = out_y + 1 < out_h
            && i16_v_weights.left[out_y + 1] == left
            && i16_v_weights.tap_count(out_y + 1) == tap_count;

        // V-filter row A from ring buffer (out_width wide) → temp i16
        with_v_rows(
            &self.i16_v_cache,
            self.cache_size,
            left,
            tap_count,
            resize_in_h,
            out_row_len,
            |rows| {
                simd::filter_v_row_i16(rows, &mut self.temp_v_output_i16[..out_row_len], weights_a);
            },
        );

        // Linear i12 → sRGB u8 (LUT clamps to [0,4095])
        color::linear_i12_to_srgb_u8_row(
            &self.temp_v_output_i16[..out_row_len],
            &mut dst[..out_row_len],
        );
        self.output_rows_produced += 1;

        // Paired row B
        if can_pair {
            let weights_b = i16_v_weights.weights(out_y + 1);
            with_v_rows(
                &self.i16_v_cache,
                self.cache_size,
                left,
                tap_count,
                resize_in_h,
                out_row_len,
                |rows| {
                    simd::filter_v_row_i16(
                        rows,
                        &mut self.temp_v_output_i16[..out_row_len],
                        weights_b,
                    );
                },
            );

            color::linear_i12_to_srgb_u8_row(
                &self.temp_v_output_i16[..out_row_len],
                &mut self.paired_row_buf[..out_row_len],
            );
            self.paired_row_ready = true;
        }
    }

    /// Check ring buffer overflow before any cache write.
    #[track_caller]
    fn check_ring_buffer(&self) -> Result<(), At<StreamingError>> {
        if self.output_rows_produced < self.config.out_height {
            let oldest_needed =
                self.v_weights.left[self.output_rows_produced as usize].max(0) as usize;
            if self.cache_write_idx > oldest_needed
                && self.cache_write_idx - oldest_needed >= self.cache_size
            {
                return Err(at!(StreamingError::RingBufferOverflow));
            }
        }
        Ok(())
    }

    fn uses_exact_rgb8_vertical(&self) -> bool {
        self.channels == 3 && self.config.output.layout().sample() == SampleType::U8
    }

    // RGB8 uses identical arithmetic in its vector lanes and scalar remainder.
    // The existing f32 input buffer keeps zeroed spare lanes after conversion.
    fn float_cache_active_len(&self, logical_len: usize) -> usize {
        if self.channels == 2 {
            logical_len.next_multiple_of(GRAY_ALPHA_F16_ROW_ALIGN)
        } else if cfg!(target_arch = "wasm32") {
            logical_len.next_multiple_of(WASM_CACHE_ROW_ALIGN)
        } else if self.uses_exact_rgb8_vertical() {
            logical_len.next_multiple_of(RGB_F16_ROW_ALIGN)
        } else {
            logical_len
        }
    }

    /// Round input values to half precision and cache the row.
    #[track_caller]
    fn push_row_internal(&mut self) -> Result<(), At<StreamingError>> {
        self.check_ring_buffer().at()?;

        let cache_slot = self.cache_write_idx % self.cache_size;
        let pixel_len = self.config.resize_in_width() as usize * self.channels;
        let store_len = self.float_cache_active_len(pixel_len);
        let input = &self.temp_input_f32[..store_len];
        let output = &mut self.v_cache[cache_slot][..store_len];
        #[cfg(target_arch = "wasm32")]
        simd::round_to_f16_values(input, output);
        #[cfg(not(target_arch = "wasm32"))]
        simd::f32_to_f16_row(input, output);

        self.commit_f32_cache_row();
        Ok(())
    }

    fn commit_f32_cache_row(&mut self) {
        self.cache_write_idx += 1;
        self.input_rows_received += 1;
        self.eagerly_capture_orient_rows();
    }

    /// Internal: cache i16 row from `linearized_row_i16` into the i16 ring buffer (I16Linear path).
    #[track_caller]
    #[allow(dead_code)]
    fn push_row_internal_i16(&mut self) -> Result<(), At<StreamingError>> {
        self.check_ring_buffer().at()?;

        let cache_slot = self.cache_write_idx % self.cache_size;
        let pixel_len = self.config.resize_in_width() as usize * self.channels;
        self.i16_v_cache[cache_slot][..pixel_len]
            .copy_from_slice(&self.linearized_row_i16[..pixel_len]);

        self.cache_write_idx += 1;
        self.input_rows_received += 1;
        self.eagerly_capture_orient_rows();
        Ok(())
    }

    /// Ensure the 32-row orientation strip scratch buffer is allocated.
    fn ensure_orient_strip(&mut self) {
        if self.orient_strip.len() == 0 {
            let total_w = self.config.total_output_width() as usize;
            let total_h = self.config.total_output_height() as usize;
            let strip_len = ORIENT_TILE.min(total_h) * total_w * self.channels + ORIENT_STRIP_GUARD;
            self.orient_strip = OrientBuf::alloc(self.config.output_sample_type(), strip_len);
        }
    }

    /// Flush `strip_h` (`1..=ORIENT_TILE`) captured unoriented rows starting at
    /// `strip_y0` from `orient_strip` into `orient_buf` using SIMD / L1 tiles.
    fn flush_orient_strip(&mut self, strip_y0: usize, strip_h: usize) {
        let src_w = self.config.total_output_width() as usize;
        let src_h = self.config.total_output_height() as usize;
        let ch = self.channels;
        let orient = self.orient;
        match (&self.orient_strip, &mut self.orient_buf) {
            (OrientBuf::U8(strip), OrientBuf::U8(dst)) => {
                orient::flush_strip_u8(strip, dst, orient, src_w, src_h, strip_y0, strip_h, ch);
            }
            (OrientBuf::U16(strip), OrientBuf::U16(dst)) => {
                orient::flush_strip_u16(strip, dst, orient, src_w, src_h, strip_y0, strip_h, ch);
            }
            (OrientBuf::F32(strip), OrientBuf::F32(dst)) => {
                orient::flush_strip_f32(strip, dst, orient, src_w, src_h, strip_y0, strip_h, ch);
            }
            _ => {}
        }
    }

    /// Eagerly produce all available resize output rows into the orientation buffer.
    ///
    /// Only does work for non-row-local orientations. For Identity/FlipH, this is a no-op.
    /// This keeps the ring buffer from overflowing by consuming output rows as they
    /// become available, even though the caller won't see them until after `finish()`.
    fn eagerly_capture_orient_rows(&mut self) {
        if self.defer_orient_capture {
            return;
        }
        let _ = self.eagerly_capture_orient_rows_with_stop(None);
    }

    /// Eagerly capture available orientation rows, checking `stop` periodically.
    ///
    /// Returns the number of newly captured pre-orientation rows.
    pub(crate) fn eagerly_capture_orient_rows_with_stop(
        &mut self,
        stop: Option<&dyn how_far::Stop>,
    ) -> Result<u32, how_far::StopReason> {
        if self.orient.keeps_row_index() {
            return Ok(0);
        }
        let total_w = self.config.total_output_width().max(1);
        let total_h = self.config.total_output_height();
        let row_len = self.config.total_output_row_len();
        let check_every = (16_384 / total_w).max(1);
        let mut captured_now = 0u32;
        let mut since_check = 0u32;

        if !self.orient.swaps_axes() {
            while self.orient_captured < total_h {
                if let Some(s) = stop
                    && since_check >= check_every
                {
                    s.check()?;
                    since_check = 0;
                }
                let dst_row = (total_h - 1 - self.orient_captured) as usize;
                let dst_offset = dst_row * row_len;
                if dst_offset + row_len > self.orient_buf.len() {
                    break;
                }
                if !self.capture_one_orient_row(false, dst_offset, row_len) {
                    break;
                }
                if self.orient == OrientOutput::Rotate180 {
                    self.orient_buf
                        .flip_h_slice(dst_offset, row_len, self.channels);
                }
                self.orient_captured += 1;
                captured_now += 1;
                since_check += 1;
            }
            return Ok(captured_now);
        }

        self.ensure_orient_strip();
        while self.orient_captured < total_h {
            if let Some(s) = stop
                && since_check >= check_every
            {
                s.check()?;
                since_check = 0;
            }
            let slot = (self.orient_captured as usize) % ORIENT_TILE;
            let dst_offset = slot * row_len;
            if dst_offset + row_len > self.orient_strip.len() {
                break;
            }
            if !self.capture_one_orient_row(true, dst_offset, row_len) {
                break;
            }
            self.orient_captured += 1;
            captured_now += 1;
            since_check += 1;
            if slot + 1 == ORIENT_TILE {
                if let Some(s) = stop {
                    s.check()?;
                    since_check = 0;
                }
                let strip_y0 = (self.orient_captured as usize) - ORIENT_TILE;
                self.flush_orient_strip(strip_y0, ORIENT_TILE);
            }
        }
        Ok(captured_now)
    }

    /// Produce one unoriented output row and copy it into `orient_strip` (when
    /// `use_strip` is true) or `orient_buf` at `dst_offset..dst_offset + row_len`.
    ///
    /// Returns `true` if a row was produced, `false` if no more available.
    fn capture_one_orient_row(
        &mut self,
        use_strip: bool,
        dst_offset: usize,
        row_len: usize,
    ) -> bool {
        // Phase 1: top padding
        if self.pad_top_emitted < self.pad_top {
            self.pad_top_emitted += 1;
            let target = if use_strip {
                &mut self.orient_strip
            } else {
                &mut self.orient_buf
            };
            match target {
                OrientBuf::U8(buf) => {
                    buf[dst_offset..dst_offset + row_len]
                        .copy_from_slice(&self.pad_full_row_u8[..row_len]);
                }
                OrientBuf::U16(buf) => {
                    buf[dst_offset..dst_offset + row_len]
                        .copy_from_slice(&self.pad_full_row_u16[..row_len]);
                }
                OrientBuf::F32(buf) => {
                    buf[dst_offset..dst_offset + row_len]
                        .copy_from_slice(&self.pad_full_row_f32[..row_len]);
                }
                OrientBuf::None => return false,
            }
            return true;
        }

        // Phase 2: content rows
        if self.output_rows_produced < self.config.out_height && self.can_produce_next_output() {
            match self.config.output_sample_type() {
                SampleType::U8 => {
                    self.produce_content_row_to_output_buf(row_len);
                    let target = if use_strip {
                        &mut self.orient_strip
                    } else {
                        &mut self.orient_buf
                    };
                    if let OrientBuf::U8(buf) = target {
                        buf[dst_offset..dst_offset + row_len]
                            .copy_from_slice(&self.output_buf_u8[..row_len]);
                    }
                }
                SampleType::U16 => {
                    self.produce_next_f32();
                    let tf = self.config.effective_output_transfer();
                    let channels = self.channels;
                    let alpha_is_last = self.alpha_is_last;
                    let content_len = self.config.out_width as usize * channels;
                    let content_start = self.pad_left_elements;
                    let has_padding = self.has_padding;
                    let target = if use_strip {
                        &mut self.orient_strip
                    } else {
                        &mut self.orient_buf
                    };
                    if let OrientBuf::U16(buf) = target {
                        if has_padding {
                            buf[dst_offset..dst_offset + row_len]
                                .copy_from_slice(&self.pad_full_row_u16[..row_len]);
                            Self::encode_output_u16(
                                &self.temp_output_f32[..content_len],
                                &mut buf[dst_offset + content_start
                                    ..dst_offset + content_start + content_len],
                                tf,
                                channels,
                                alpha_is_last,
                            );
                        } else {
                            Self::encode_output_u16(
                                &self.temp_output_f32[..row_len],
                                &mut buf[dst_offset..dst_offset + row_len],
                                tf,
                                channels,
                                alpha_is_last,
                            );
                        }
                    }
                }
                SampleType::F32 => {
                    self.produce_next_f32();
                    let content_len = self.config.out_width as usize * self.channels;
                    let content_start = self.pad_left_elements;
                    let has_padding = self.has_padding;
                    let target = if use_strip {
                        &mut self.orient_strip
                    } else {
                        &mut self.orient_buf
                    };
                    if let OrientBuf::F32(buf) = target {
                        if has_padding {
                            buf[dst_offset..dst_offset + row_len]
                                .copy_from_slice(&self.pad_full_row_f32[..row_len]);
                            buf[dst_offset + content_start
                                ..dst_offset + content_start + content_len]
                                .copy_from_slice(&self.temp_output_f32[..content_len]);
                        } else {
                            buf[dst_offset..dst_offset + row_len]
                                .copy_from_slice(&self.temp_output_f32[..row_len]);
                        }
                    }
                }
                _ => return false,
            }
            return true;
        }

        // Phase 3: bottom padding, once every content row is out. This runs
        // eagerly after each pushed row, usually before the first content
        // row can be produced; without the guard the bottom margin would be
        // captured right after the top one (#25).
        if self.output_rows_produced >= self.config.out_height
            && self.pad_bottom_emitted < self.pad_bottom
        {
            self.pad_bottom_emitted += 1;
            let target = if use_strip {
                &mut self.orient_strip
            } else {
                &mut self.orient_buf
            };
            match target {
                OrientBuf::U8(buf) => {
                    buf[dst_offset..dst_offset + row_len]
                        .copy_from_slice(&self.pad_full_row_u8[..row_len]);
                }
                OrientBuf::U16(buf) => {
                    buf[dst_offset..dst_offset + row_len]
                        .copy_from_slice(&self.pad_full_row_u16[..row_len]);
                }
                OrientBuf::F32(buf) => {
                    buf[dst_offset..dst_offset + row_len]
                        .copy_from_slice(&self.pad_full_row_f32[..row_len]);
                }
                OrientBuf::None => return false,
            }
            return true;
        }

        false
    }

    /// Produce one content row (with optional padding) into `output_buf_u8`.
    fn produce_content_row_to_output_buf(&mut self, total_row_len: usize) {
        if self.has_padding {
            let content_len = self.config.out_width as usize * self.channels;
            let content_start = self.pad_left_elements;
            // Ensure output_buf_u8 is large enough for padded row
            if self.output_buf_u8.len() < total_row_len {
                self.output_buf_u8.resize(total_row_len, 0);
            }
            // Copy padding template
            self.output_buf_u8[..total_row_len]
                .copy_from_slice(&self.padded_output_buf_u8[..total_row_len]);
            // Produce content into the content region
            let mut tmp = core::mem::take(&mut self.output_buf_u8);
            match self.path {
                StreamingPath::I16Srgb => {
                    self.produce_next_i16_srgb(
                        &mut tmp[content_start..content_start + content_len],
                    );
                }
                StreamingPath::I16Linear => {
                    self.produce_next_i16_linear(
                        &mut tmp[content_start..content_start + content_len],
                    );
                }
                StreamingPath::F32 => {
                    self.produce_next_f32_composited();
                    Self::unpremul_and_encode_u8(
                        &mut self.temp_output_f32[..content_len],
                        &mut tmp[content_start..content_start + content_len],
                        self.config.effective_output_transfer(),
                        self.channels,
                        self.alpha_is_last,
                        self.needs_premul,
                    );
                }
            }
            self.output_buf_u8 = tmp;
        } else {
            // No padding — produce content directly
            let mut tmp = core::mem::take(&mut self.output_buf_u8);
            match self.path {
                StreamingPath::I16Srgb => self.produce_next_i16_srgb(&mut tmp[..total_row_len]),
                StreamingPath::I16Linear => self.produce_next_i16_linear(&mut tmp[..total_row_len]),
                StreamingPath::F32 => {
                    self.produce_next_f32_composited();
                    Self::unpremul_and_encode_u8(
                        &mut self.temp_output_f32[..total_row_len],
                        &mut tmp[..total_row_len],
                        self.config.effective_output_transfer(),
                        self.channels,
                        self.alpha_is_last,
                        self.needs_premul,
                    );
                }
            }
            self.output_buf_u8 = tmp;
        }
    }

    /// Produce the next output row WITHOUT orientation — raw resize + padding output.
    ///
    /// This is the core output pipeline that `next_output_row` delegates to.
    /// Returns `None` if no row is available (not enough input or all done).
    fn next_output_row_unoriented(&mut self) -> Option<&[u8]> {
        if !self.has_padding {
            return self.next_content_row_u8();
        }
        let total_row_len = self.config.total_output_row_len();

        // Phase 1: top padding
        if self.pad_top_emitted < self.pad_top {
            self.pad_top_emitted += 1;
            return Some(&self.pad_full_row_u8[..total_row_len]);
        }

        // Phase 2: content rows with left/right padding
        if self.output_rows_produced < self.config.out_height {
            if !self.can_produce_next_output() {
                return None;
            }
            let content_len = self.config.out_width as usize * self.channels;
            let content_start = self.pad_left_elements;
            let mut tmp = core::mem::take(&mut self.padded_output_buf_u8);
            match self.path {
                StreamingPath::I16Srgb => {
                    self.produce_next_i16_srgb(
                        &mut tmp[content_start..content_start + content_len],
                    );
                }
                StreamingPath::I16Linear => {
                    self.produce_next_i16_linear(
                        &mut tmp[content_start..content_start + content_len],
                    );
                }
                StreamingPath::F32 => {
                    self.produce_next_f32_composited();
                    Self::unpremul_and_encode_u8(
                        &mut self.temp_output_f32[..content_len],
                        &mut tmp[content_start..content_start + content_len],
                        self.config.effective_output_transfer(),
                        self.channels,
                        self.alpha_is_last,
                        self.needs_premul,
                    );
                }
            }
            self.padded_output_buf_u8 = tmp;
            return Some(&self.padded_output_buf_u8[..total_row_len]);
        }

        // Phase 3: bottom padding
        if self.pad_bottom_emitted < self.pad_bottom {
            self.pad_bottom_emitted += 1;
            return Some(&self.pad_full_row_u8[..total_row_len]);
        }

        None
    }

    /// Accessor for the current orientation.
    pub fn orientation(&self) -> OrientOutput {
        self.orient
    }

    /// Finalize the orientation buffer at `finish()`.
    ///
    /// `FlipV` and `Rotate180` are already materialized in final row order during
    /// capture (zero second buffer, zero post-pass). Axis-swapping transforms
    /// flush any remaining `< 32`-row tail strip into `orient_buf` while keeping
    /// `orient_strip` allocated for zero-reallocation warm `reset()` reuse.
    ///
    /// If the stream ended before all pre-orientation rows could be produced,
    /// leaves `orient_ready = false` so incomplete frames never expose
    /// uninitialized zeros or stale pixels from a previous `reset()` cycle.
    fn apply_orient_transform(&mut self) {
        if self.orient.keeps_row_index() || self.orient_ready {
            return;
        }
        let total_h = self.config.total_output_height() as usize;
        let captured = self.orient_captured as usize;
        if captured < total_h {
            return;
        }
        if self.orient.swaps_axes() {
            let rem = captured % ORIENT_TILE;
            if rem > 0 {
                self.flush_orient_strip(captured - rem, rem);
            }
        }
        self.orient_ready = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite::SolidBackground;
    use crate::filter::Filter;
    use zenpixels::{AlphaMode, HlgMode, PixelFormat, Transfer};

    fn make_config(in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> ResizeConfig {
        ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build()
    }

    /// Helper: push all input rows with interleaved drain, collect u8 output.
    fn push_drain_collect_u8(
        resizer: &mut StreamingResize<impl Background>,
        input_row: &[u8],
        in_h: u32,
    ) -> Vec<Vec<u8>> {
        let mut rows = Vec::new();
        for _ in 0..in_h {
            resizer.push_row(input_row).unwrap();
            while let Some(out) = resizer.next_output_row() {
                rows.push(out.to_vec());
            }
        }
        resizer.finish();
        while let Some(out) = resizer.next_output_row() {
            rows.push(out.to_vec());
        }
        rows
    }

    #[test]
    fn fused_integer_output_matches_exact_division() {
        // The justfile runs this filtered test in its own process for each tier.
        #[cfg(feature = "std")]
        if std::env::var_os("ZENRESIZE_MAGIC_SCALAR").is_some() {
            #[cfg(target_arch = "x86_64")]
            archmage::X64V3Token::dangerously_disable_token_process_wide(true).unwrap();
            #[cfg(target_arch = "aarch64")]
            archmage::NeonToken::dangerously_disable_token_process_wide(true).unwrap();
        }
        // Every nonnegative i16 alpha/color pair; negative lanes and the
        // 1/2/3-pixel tail are covered separately below.
        let mut input = vec![0i16; 32768 * 4];
        let mut output = vec![0u8; input.len()];
        for alpha in 0..=i16::MAX {
            for (color, pixel) in input.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *pixel = [color as i16, color as i16, color as i16, alpha];
            }
            simd::encode_i16_output(&input, &mut output, true);
            for (color, pixel) in output.as_chunks::<4>().0.iter().enumerate() {
                let a = i32::from(alpha);
                let expected = if a == 0 {
                    0
                } else {
                    ((color as i32 * 255 + a / 2) / a).min(255) as u8
                };
                assert_eq!(
                    *pixel,
                    [expected, expected, expected, alpha.min(255) as u8],
                    "a={alpha} c={color}"
                );
            }
        }
        // Mix different signed colors and alphas within each SIMD block;
        // the exhaustive domain above intentionally holds alpha fixed per row.
        let mut state = 0x12345678u32;
        for width in 1..=33 {
            let mut input: Vec<i16> = (0..width * 4)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 16) as i16
                })
                .collect();
            // Opaque blocks inside a mixed row exercise the SIMD bypass.
            for (index, pixel) in input.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if index / 4 % 2 == 1 {
                    pixel[3] = 255;
                }
            }
            let mut output = vec![0; input.len()];
            simd::encode_i16_output(&input, &mut output, true);
            for (src, dst) in input
                .as_chunks::<4>()
                .0
                .iter()
                .zip(output.as_chunks::<4>().0)
            {
                let a = i32::from(src[3]).max(0);
                for c in 0..3 {
                    let expected = if a == 0 {
                        0
                    } else {
                        ((i32::from(src[c]).max(0) * 255 + a / 2) / a).min(255) as u8
                    };
                    assert_eq!(dst[c], expected, "mixed a={a} c={c}");
                }
                assert_eq!(dst[3], a.min(255) as u8);
            }
        }
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9] {
            for alpha in [i16::MIN, -1, 0, 1, 254, 255, 256, i16::MAX] {
                let input: Vec<i16> = (0..n)
                    .flat_map(|_| [i16::MIN, -1, i16::MAX, alpha])
                    .collect();
                let mut output = vec![0; input.len()];
                simd::encode_i16_output(&input, &mut output, true);
                for p in output.as_chunks::<4>().0 {
                    assert_eq!(
                        *p,
                        [
                            0,
                            0,
                            if alpha > 0 { 255 } else { 0 },
                            alpha.clamp(0, 255) as u8
                        ]
                    );
                }
                simd::encode_i16_output(&input, &mut output, false);
                for p in output.as_chunks::<4>().0 {
                    assert_eq!(*p, [0, 0, 255, alpha.clamp(0, 255) as u8]);
                }
            }
        }
    }

    #[test]
    fn test_streaming_produces_correct_row_count() {
        let config = make_config(100, 100, 50, 50);
        let mut resizer = StreamingResize::new(&config);

        let row = vec![128u8; 100 * 4];
        let mut output_count = 0;
        for _ in 0..100 {
            resizer.push_row(&row).unwrap();
            while resizer.next_output_row().is_some() {
                output_count += 1;
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            output_count += 1;
        }

        assert_eq!(output_count, 50);
        assert_eq!(resizer.output_rows_produced(), 50);
    }

    #[test]
    fn test_streaming_constant_color() {
        let config = make_config(20, 20, 10, 10);
        let mut resizer = StreamingResize::new(&config);

        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let mut total_rows = 0;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                        "R channel off: {}",
                        pixel[0]
                    );
                    assert!(
                        (pixel[3] as i16 - 255).unsigned_abs() <= 1,
                        "A channel off: {}",
                        pixel[3]
                    );
                }
            }
        }
        resizer.finish();
        while let Some(out_row) = resizer.next_output_row() {
            total_rows += 1;
            for pixel in out_row.as_chunks::<4>().0 {
                assert!(
                    (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                    "R channel off: {}",
                    pixel[0]
                );
                assert!(
                    (pixel[3] as i16 - 255).unsigned_abs() <= 1,
                    "A channel off: {}",
                    pixel[3]
                );
            }
        }
        assert_eq!(total_rows, 10);
    }

    #[test]
    fn test_streaming_upscale() {
        let config = make_config(10, 10, 20, 20);
        let mut resizer = StreamingResize::new(&config);

        let row = vec![200u8; 10 * 4];
        let mut count = 0;
        for _ in 0..10 {
            resizer.push_row(&row).unwrap();
            while resizer.next_output_row().is_some() {
                count += 1;
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            count += 1;
        }

        assert_eq!(count, 20);
        assert_eq!(resizer.output_rows_produced(), 20);
    }

    #[test]
    fn test_streaming_same_size() {
        let config = make_config(10, 10, 10, 10);
        let mut resizer = StreamingResize::new(&config);

        let row = vec![100u8; 10 * 4];
        let mut count = 0;
        for _ in 0..10 {
            resizer.push_row(&row).unwrap();
            while resizer.next_output_row().is_some() {
                count += 1;
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            count += 1;
        }

        assert_eq!(count, 10);
        assert_eq!(resizer.output_rows_produced(), 10);
    }

    #[test]
    fn test_builder_defaults() {
        let config = ResizeConfig::builder(100, 100, 50, 50).build();

        assert_eq!(config.filter, Filter::default());
        assert!(config.linear);
        assert_eq!(config.post_sharpen, 0.0);
        assert_eq!(config.in_stride, 0);
        assert_eq!(config.out_stride, 0);
    }

    #[test]
    fn test_input_output_row_len() {
        let config = ResizeConfig::builder(100, 100, 50, 50)
            .format(PixelFormat::RGBA8_SRGB)
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.input_row_len(), 100 * 4);
        assert_eq!(resizer.output_row_len(), 50 * 4);
    }

    #[test]
    fn test_next_output_row_into() {
        let config = make_config(20, 20, 10, 10);
        let mut resizer = StreamingResize::new(&config);

        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let row_len = resizer.output_row_len();
        let mut output_buf = vec![0u8; row_len];
        let mut total_rows = 0;

        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while resizer.next_output_row_into(&mut output_buf) {
                total_rows += 1;
                for pixel in output_buf.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                        "R channel off: {}",
                        pixel[0]
                    );
                }
            }
        }
        resizer.finish();
        while resizer.next_output_row_into(&mut output_buf) {
            total_rows += 1;
        }
        assert_eq!(total_rows, 10);
    }

    #[test]
    fn test_push_row_f32_with() {
        let config = ResizeConfig::builder(10, 10, 5, 5)
            .format(PixelFormat::RGBAF32_LINEAR)
            .build();
        let mut resizer = StreamingResize::new(&config);

        let mut count = 0;
        for _ in 0..10 {
            resizer
                .push_row_f32_with(|buf| {
                    for pixel in buf.as_chunks_mut::<4>().0 {
                        pixel[0] = 0.5;
                        pixel[1] = 0.5;
                        pixel[2] = 0.5;
                        pixel[3] = 1.0;
                    }
                })
                .unwrap();
            while resizer.next_output_row_f32().is_some() {
                count += 1;
            }
        }
        resizer.finish();
        while resizer.next_output_row_f32().is_some() {
            count += 1;
        }
        assert_eq!(count, 5);
    }

    #[test]
    fn test_push_after_finish_returns_error() {
        let config = make_config(10, 10, 5, 5);
        let mut resizer = StreamingResize::new(&config);
        resizer.finish();

        let row = vec![128u8; 10 * 4];
        assert_eq!(
            resizer.push_row(&row).unwrap_err().decompose().0,
            StreamingError::AlreadyFinished
        );
    }

    #[test]
    fn test_input_too_short_returns_error() {
        let config = make_config(10, 10, 5, 5);
        let mut resizer = StreamingResize::new(&config);

        let short_row = vec![128u8; 10]; // needs 10*4=40
        assert_eq!(
            resizer.push_row(&short_row).unwrap_err().decompose().0,
            StreamingError::InputTooShort
        );
    }

    #[test]
    fn test_push_rows_batch_matches_single() {
        // Use with_batch_hint(8) to size the ring buffer for batch=8 pushes.
        let (in_w, in_h, out_w, out_h) = (400, 400, 100, 100);
        let config = make_config(in_w, in_h, out_w, out_h);
        let row = vec![128u8; in_w as usize * 4];

        // Collect output using single-row API
        let mut r1 = StreamingResize::new(&config);
        let single_output = push_drain_collect_u8(&mut r1, &row, in_h);

        // Collect output using batch API (push 8 rows at a time, like zenjpeg)
        let mut r2 = StreamingResize::with_batch_hint(&config, 8);
        let stride = in_w as usize * 4;
        let batch = 8usize;
        let buf: Vec<u8> = row.iter().copied().cycle().take(stride * batch).collect();
        let mut batch_output = Vec::new();
        for chunk_start in (0..in_h).step_by(batch) {
            let count = batch.min((in_h - chunk_start) as usize) as u32;
            let available = r2
                .push_rows(&buf[..stride * count as usize], stride, count)
                .unwrap();
            for _ in 0..available {
                batch_output.push(r2.next_output_row().unwrap().to_vec());
            }
        }
        let remaining = r2.finish();
        for _ in 0..remaining {
            batch_output.push(r2.next_output_row().unwrap().to_vec());
        }

        assert_eq!(single_output.len(), batch_output.len());
        assert_eq!(single_output.len(), out_h as usize);
        for (a, b) in single_output.iter().zip(batch_output.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn test_output_rows_available_accurate() {
        let config = make_config(20, 20, 10, 10);
        let mut resizer = StreamingResize::new(&config);
        let row = vec![128u8; 20 * 4];

        // Initially no output available
        assert_eq!(resizer.output_rows_available(), 0);

        // Push rows until some output becomes available
        let mut first_available = 0u32;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            let avail = resizer.output_rows_available();
            if avail > 0 && first_available == 0 {
                first_available = avail;
                // The count should match what next_output_row actually produces
                let mut actual = 0;
                while resizer.next_output_row().is_some() {
                    actual += 1;
                }
                assert_eq!(first_available, actual);
                break;
            }
        }
        assert!(first_available > 0, "should have produced output");
    }

    #[test]
    fn test_finish_returns_remaining_count() {
        let config = make_config(20, 20, 10, 10);
        let mut resizer = StreamingResize::new(&config);
        let row = vec![128u8; 20 * 4];

        let mut produced = 0u32;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while resizer.next_output_row().is_some() {
                produced += 1;
            }
        }

        let remaining = resizer.finish();
        let mut after_finish = 0u32;
        while resizer.next_output_row().is_some() {
            after_finish += 1;
        }

        assert_eq!(remaining, after_finish);
        assert_eq!(produced + after_finish, 10);
    }

    // === Composite tests ===

    #[test]
    fn no_background_matches_new() {
        let config = make_config(20, 20, 10, 10);
        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 200;
        }

        // Path A: new()
        let mut r1 = StreamingResize::new(&config);
        let rows1 = push_drain_collect_u8(&mut r1, &row, 20);

        // Path B: with_background(NoBackground)
        let mut r2 = StreamingResize::with_background(&config, NoBackground).unwrap();
        let rows2 = push_drain_collect_u8(&mut r2, &row, 20);

        assert_eq!(rows1, rows2);
    }

    #[test]
    fn transparent_background_matches_no_background() {
        let config = make_config(20, 20, 10, 10);
        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 100;
            pixel[1] = 150;
            pixel[2] = 200;
            pixel[3] = 180;
        }

        let mut r1 = StreamingResize::new(&config);
        let rows1 = push_drain_collect_u8(&mut r1, &row, 20);

        let bg = SolidBackground::transparent(PixelFormat::RGBA8_SRGB);
        let mut r2 = StreamingResize::with_background(&config, bg).unwrap();
        let rows2 = push_drain_collect_u8(&mut r2, &row, 20);

        assert_eq!(rows1, rows2);
    }

    #[test]
    fn solid_opaque_bg_makes_output_opaque() {
        let config = ResizeConfig::builder(10, 10, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();

        // Semi-transparent input
        let mut row = vec![0u8; 10 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 128; // 50% alpha
        }

        let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let mut resizer = StreamingResize::with_background(&config, bg).unwrap();

        for _ in 0..10 {
            resizer.push_row(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row() {
                for pixel in out_row.as_chunks::<4>().0 {
                    assert_eq!(pixel[3], 255, "output alpha must be 255 with opaque bg");
                    assert!(pixel[0] > 0, "R should have content");
                }
            }
        }
        resizer.finish();
        while let Some(out_row) = resizer.next_output_row() {
            for pixel in out_row.as_chunks::<4>().0 {
                assert_eq!(pixel[3], 255, "output alpha must be 255 with opaque bg");
                assert!(pixel[0] > 0, "R should have content");
            }
        }
    }

    #[test]
    fn rejects_premultiplied_input() {
        let config = ResizeConfig::builder(10, 10, 5, 5)
            .format(
                PixelFormat::RGBA8_SRGB
                    .with_alpha(AlphaMode::Premultiplied)
                    .unwrap(),
            )
            .build();

        let bg = SolidBackground::white(
            PixelFormat::RGBA8_SRGB
                .with_alpha(AlphaMode::Premultiplied)
                .unwrap(),
        );
        let result = StreamingResize::with_background(&config, bg);
        assert!(
            matches!(
                result.as_ref().map_err(|e| e.error()),
                Err(&CompositeError::PremultipliedInput)
            ),
            "expected PremultipliedInput error"
        );
    }

    // === u16 tests ===

    #[test]
    fn test_streaming_u16_constant_color() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA16_SRGB)
            .build();

        let mut resizer = StreamingResize::new(&config);

        let mut row = vec![0u16; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 32768;
            pixel[1] = 32768;
            pixel[2] = 32768;
            pixel[3] = 65535;
        }

        let mut total_rows = 0;
        for _ in 0..20 {
            resizer.push_row_u16(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row_u16() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i32 - 32768).unsigned_abs() <= 100,
                        "R off: {} (expected ~32768)",
                        pixel[0]
                    );
                    assert!(
                        (pixel[3] as i32 - 65535).unsigned_abs() <= 1,
                        "A off: {} (expected 65535)",
                        pixel[3]
                    );
                }
            }
        }
        resizer.finish();
        while let Some(out_row) = resizer.next_output_row_u16() {
            total_rows += 1;
            for pixel in out_row.as_chunks::<4>().0 {
                assert!(
                    (pixel[0] as i32 - 32768).unsigned_abs() <= 100,
                    "R off: {} (expected ~32768)",
                    pixel[0]
                );
                assert!(
                    (pixel[3] as i32 - 65535).unsigned_abs() <= 1,
                    "A off: {} (expected 65535)",
                    pixel[3]
                );
            }
        }
        assert_eq!(total_rows, 10);
    }

    #[test]
    fn test_streaming_u16_matches_fullframe() {
        let config = ResizeConfig::builder(40, 40, 20, 20)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA16_SRGB)
            .build();

        // Gradient input
        let mut input = vec![0u16; 40 * 40 * 4];
        for y in 0..40 {
            for x in 0..40 {
                let idx = (y * 40 + x) * 4;
                input[idx] = ((x * 65535) / 39) as u16;
                input[idx + 1] = ((y * 65535) / 39) as u16;
                input[idx + 2] = 32768;
                input[idx + 3] = 65535;
            }
        }

        // Fullframe
        let fullframe = {
            use crate::resize::Resizer;
            Resizer::new(&config).resize_u16(&input)
        };

        // Streaming with interleaved drain
        let mut resizer = StreamingResize::new(&config);
        let mut streaming = Vec::new();
        for y in 0..40 {
            let start = y * 40 * 4;
            let end = start + 40 * 4;
            resizer.push_row_u16(&input[start..end]).unwrap();
            while let Some(row) = resizer.next_output_row_u16() {
                streaming.extend_from_slice(row);
            }
        }
        resizer.finish();
        while let Some(row) = resizer.next_output_row_u16() {
            streaming.extend_from_slice(row);
        }

        assert_eq!(fullframe.len(), streaming.len());
        for (i, (&a, &b)) in fullframe.iter().zip(streaming.iter()).enumerate() {
            // ±16 tolerance: f16 quantization at different pipeline stages
            // (H-first fullframe vs V-first streaming) compounds quantization errors.
            // Observed max diff ~11 in u16 space (0.017%).
            assert!(
                (a as i32 - b as i32).unsigned_abs() <= 16,
                "mismatch at element {}: fullframe={}, streaming={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_streaming_u16_rgb_3ch() {
        let config = ResizeConfig::builder(16, 16, 8, 8)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGB16_SRGB)
            .build();

        let mut resizer = StreamingResize::new(&config);

        let mut row = vec![0u16; 16 * 3];
        for pixel in row.as_chunks_mut::<3>().0 {
            pixel[0] = 40000;
            pixel[1] = 20000;
            pixel[2] = 60000;
        }

        let mut total_rows = 0;
        for _ in 0..16 {
            resizer.push_row_u16(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row_u16() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<3>().0 {
                    assert!(
                        (pixel[0] as i32 - 40000).unsigned_abs() <= 200,
                        "R off: {}",
                        pixel[0]
                    );
                }
            }
        }
        resizer.finish();
        while let Some(out_row) = resizer.next_output_row_u16() {
            total_rows += 1;
            for pixel in out_row.as_chunks::<3>().0 {
                assert!(
                    (pixel[0] as i32 - 40000).unsigned_abs() <= 200,
                    "R off: {}",
                    pixel[0]
                );
            }
        }
        assert_eq!(total_rows, 8);
    }

    // === i16 path tests ===

    #[test]
    fn test_i16_srgb_path_selected() {
        // Srgb8 + srgb() + Rgba = I16Srgb (no linearization, 4ch)
        let config = make_config(20, 20, 10, 10);
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Srgb);
    }

    #[test]
    fn test_i16_linear_path_selected() {
        // Srgb8 + linear() + Rgbx = I16Linear (linearize, 4ch, no premul)
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Linear);
    }

    #[test]
    fn test_f32_path_for_rgba_linear() {
        // Srgb8 + linear() + Rgba = F32 (needs premul → not I16Linear)
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::F32);
    }

    #[test]
    fn test_i16_linear_fallback_heavy_downscale() {
        // 4x downscale → max_taps ~25, exceeds I16Linear threshold → F32
        let config = ResizeConfig::builder(400, 400, 100, 100)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::F32);
    }

    #[test]
    fn test_i16_linear_kept_mild_downscale() {
        // 2x downscale → max_taps ~13, within I16Linear threshold → I16Linear
        let config = ResizeConfig::builder(200, 200, 100, 100)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Linear);
    }

    #[test]
    fn test_i16_srgb_kept_moderate_downscale() {
        // 4x downscale → max_taps ~25, within I16Srgb threshold → I16Srgb
        let config = ResizeConfig::builder(400, 400, 100, 100)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Srgb);
    }

    #[test]
    fn test_i16_srgb_fallback_extreme_downscale() {
        // 10x downscale → max_taps ~63, exceeds I16Srgb threshold → F32
        let config = ResizeConfig::builder(1000, 1000, 100, 100)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::F32);
    }

    #[test]
    fn test_f32_path_for_3ch() {
        // Srgb8 + srgb() + Rgb = F32 (3ch → not i16)
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGB8_SRGB)
            .srgb()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::F32);
    }

    #[test]
    fn test_i16_srgb_constant_color() {
        let config = make_config(20, 20, 10, 10); // I16Srgb
        let mut resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Srgb);

        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let mut total_rows = 0;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                        "R channel off: {} (I16Srgb path)",
                        pixel[0]
                    );
                    assert!(
                        (pixel[3] as i16 - 255).unsigned_abs() <= 1,
                        "A channel off: {} (I16Srgb path)",
                        pixel[3]
                    );
                }
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            total_rows += 1;
        }
        assert_eq!(total_rows, 10);
    }

    #[test]
    fn test_i16_linear_constant_color() {
        // Rgbx + linear = I16Linear path
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();
        let mut resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Linear);

        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let mut total_rows = 0;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                        "R channel off: {} (I16Linear path)",
                        pixel[0]
                    );
                }
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            total_rows += 1;
        }
        assert_eq!(total_rows, 10);
    }

    #[test]
    fn test_i16_srgb_matches_fullframe() {
        // Srgb8 + srgb + Rgba = both fullframe and streaming use i16 srgb path
        let config = ResizeConfig::builder(40, 40, 20, 20)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();

        // Gradient input
        let mut input = vec![0u8; 40 * 40 * 4];
        for y in 0..40u32 {
            for x in 0..40u32 {
                let idx = (y * 40 + x) as usize * 4;
                input[idx] = ((x * 255) / 39) as u8;
                input[idx + 1] = ((y * 255) / 39) as u8;
                input[idx + 2] = 128;
                input[idx + 3] = 255;
            }
        }

        // Fullframe
        let fullframe = {
            use crate::resize::Resizer;
            Resizer::new(&config).resize_u8(&input)
        };

        // Streaming
        let mut resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Srgb);
        let mut streaming = Vec::new();
        for y in 0..40 {
            let start = y * 40 * 4;
            let end = start + 40 * 4;
            resizer.push_row(&input[start..end]).unwrap();
            while let Some(row) = resizer.next_output_row() {
                streaming.extend_from_slice(row);
            }
        }
        resizer.finish();
        while let Some(row) = resizer.next_output_row() {
            streaming.extend_from_slice(row);
        }

        assert_eq!(fullframe.len(), streaming.len());
        let max_diff: u8 = fullframe
            .iter()
            .zip(streaming.iter())
            .map(|(&a, &b)| (a as i16 - b as i16).unsigned_abs() as u8)
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "i16_srgb streaming vs fullframe max diff {} exceeds tolerance 2",
            max_diff
        );
    }

    #[test]
    fn test_i16_linear_matches_fullframe() {
        // Srgb8 + linear + Rgbx = both fullframe and streaming use i16 linear path
        let config = ResizeConfig::builder(40, 40, 20, 20)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();

        // Gradient input
        let mut input = vec![0u8; 40 * 40 * 4];
        for y in 0..40u32 {
            for x in 0..40u32 {
                let idx = (y * 40 + x) as usize * 4;
                input[idx] = ((x * 255) / 39) as u8;
                input[idx + 1] = ((y * 255) / 39) as u8;
                input[idx + 2] = 128;
                input[idx + 3] = 255;
            }
        }

        // Fullframe
        let fullframe = {
            use crate::resize::Resizer;
            Resizer::new(&config).resize_u8(&input)
        };

        // Streaming
        let mut resizer = StreamingResize::new(&config);
        assert_eq!(resizer.path, StreamingPath::I16Linear);
        let mut streaming = Vec::new();
        for y in 0..40 {
            let start = y * 40 * 4;
            let end = start + 40 * 4;
            resizer.push_row(&input[start..end]).unwrap();
            while let Some(row) = resizer.next_output_row() {
                streaming.extend_from_slice(row);
            }
        }
        resizer.finish();
        while let Some(row) = resizer.next_output_row() {
            streaming.extend_from_slice(row);
        }

        assert_eq!(fullframe.len(), streaming.len());
        let max_diff: u8 = fullframe
            .iter()
            .zip(streaming.iter())
            .map(|(&a, &b)| (a as i16 - b as i16).unsigned_abs() as u8)
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "i16_linear streaming vs fullframe max diff {} exceeds tolerance 2",
            max_diff
        );
    }

    // === WorkingFormat tests ===

    #[test]
    fn test_working_format_i16_srgb() {
        let config = make_config(20, 20, 10, 10); // srgb() + Rgba = I16Srgb
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.working_format(), super::WorkingFormat::I16Srgb);
    }

    #[test]
    fn test_working_format_i16_linear() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.working_format(), super::WorkingFormat::I16Linear);
    }

    #[test]
    fn test_working_format_f32() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.working_format(), super::WorkingFormat::F32);
    }

    #[test]
    fn test_pq_forces_f32_path() {
        let pq = PixelFormat::RGBA8_SRGB.with_transfer(Transfer::Pq).unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(pq)
            .srgb()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.working_format(), super::WorkingFormat::F32);
    }

    #[test]
    fn test_hlg_forces_f32_path() {
        let hlg = PixelFormat::RGBX8_SRGB
            .with_transfer(Transfer::Hlg(HlgMode::Scene))
            .unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(hlg)
            .linear()
            .build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.working_format(), super::WorkingFormat::F32);
    }

    #[test]
    fn test_bt709_allows_f32_path() {
        // BT.709 is not identity/srgb so it goes to F32 anyway.
        let bt709 = PixelFormat::RGBA8_SRGB
            .with_transfer(Transfer::Bt709)
            .unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10).format(bt709).build();
        let resizer = StreamingResize::new(&config);
        assert_eq!(resizer.working_format(), super::WorkingFormat::F32);
    }

    // === push_row_i16 tests ===

    #[test]
    fn test_push_row_i16_srgb_matches_push_row() {
        let config = make_config(20, 20, 10, 10); // I16Srgb path
        let mut row_u8 = vec![0u8; 20 * 4];
        for pixel in row_u8.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 255;
        }

        // Via push_row (u8)
        let mut r1 = StreamingResize::new(&config);
        let rows1 = push_drain_collect_u8(&mut r1, &row_u8, 20);

        // Via push_row_i16 (zero-extend u8 to i16)
        let row_i16: Vec<i16> = row_u8.iter().map(|&v| v as i16).collect();
        let mut r2 = StreamingResize::new(&config);
        assert_eq!(r2.working_format(), super::WorkingFormat::I16Srgb);
        let mut rows2 = Vec::new();
        for _ in 0..20 {
            r2.push_row_i16(&row_i16).unwrap();
            while let Some(out) = r2.next_output_row() {
                rows2.push(out.to_vec());
            }
        }
        r2.finish();
        while let Some(out) = r2.next_output_row() {
            rows2.push(out.to_vec());
        }

        assert_eq!(rows1, rows2);
    }

    #[test]
    fn test_push_row_i16_linear_matches_push_row() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBX8_SRGB)
            .linear()
            .build();

        let mut row_u8 = vec![0u8; 20 * 4];
        for pixel in row_u8.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 255;
        }

        // Via push_row (u8 → sRGB LUT → i12)
        let mut r1 = StreamingResize::new(&config);
        assert_eq!(r1.working_format(), super::WorkingFormat::I16Linear);
        let rows1 = push_drain_collect_u8(&mut r1, &row_u8, 20);

        // Via push_row_i16 (pre-convert u8 → i12, push directly)
        let mut row_i16 = vec![0i16; 20 * 4];
        crate::color::srgb_u8_to_linear_i12_row(&row_u8, &mut row_i16);

        let mut r2 = StreamingResize::new(&config);
        let mut rows2 = Vec::new();
        for _ in 0..20 {
            r2.push_row_i16(&row_i16).unwrap();
            while let Some(out) = r2.next_output_row() {
                rows2.push(out.to_vec());
            }
        }
        r2.finish();
        while let Some(out) = r2.next_output_row() {
            rows2.push(out.to_vec());
        }

        assert_eq!(rows1, rows2);
    }

    // === push_row_linear_f32 tests ===

    #[test]
    fn test_push_row_linear_f32_matches_push_row() {
        // Use F32 path: Srgb8 + linear + Rgba
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();

        let mut row_u8 = vec![0u8; 20 * 4];
        for pixel in row_u8.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 255;
        }

        // Via push_row (u8 → sRGB linearize → f32)
        let mut r1 = StreamingResize::new(&config);
        assert_eq!(r1.working_format(), super::WorkingFormat::F32);
        let rows1 = push_drain_collect_u8(&mut r1, &row_u8, 20);

        // Via push_row_linear_f32 (pre-linearize, push directly)
        let mut row_f32 = vec![0.0f32; 20 * 4];
        crate::color::srgb_u8_to_linear_f32(&row_u8, &mut row_f32, 4, true);

        let mut r2 = StreamingResize::new(&config);
        let mut rows2 = Vec::new();
        for _ in 0..20 {
            r2.push_row_linear_f32(&row_f32).unwrap();
            while let Some(out) = r2.next_output_row() {
                rows2.push(out.to_vec());
            }
        }
        r2.finish();
        while let Some(out) = r2.next_output_row() {
            rows2.push(out.to_vec());
        }

        assert_eq!(rows1, rows2);
    }

    // === Resize with new transfer functions ===

    #[test]
    fn test_bt709_resize_constant_color() {
        let bt709 = PixelFormat::RGBA8_SRGB
            .with_transfer(Transfer::Bt709)
            .unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10).format(bt709).build();

        let mut resizer = StreamingResize::new(&config);
        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let mut total_rows = 0;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                        "BT.709 R off: {}",
                        pixel[0]
                    );
                }
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            total_rows += 1;
        }
        assert_eq!(total_rows, 10);
    }

    #[test]
    fn test_pq_resize_streaming_matches_fullframe() {
        let pq = PixelFormat::RGBA8_SRGB.with_transfer(Transfer::Pq).unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10).format(pq).build();

        let mut input = vec![0u8; 20 * 20 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 255;
        }

        // Fullframe
        let fullframe = {
            use crate::resize::Resizer;
            Resizer::new(&config).resize_u8(&input)
        };

        // Streaming
        let mut resizer = StreamingResize::new(&config);
        let mut streaming = Vec::new();
        for y in 0..20 {
            let start = y * 20 * 4;
            let end = start + 20 * 4;
            resizer.push_row(&input[start..end]).unwrap();
            while let Some(row) = resizer.next_output_row() {
                streaming.extend_from_slice(row);
            }
        }
        resizer.finish();
        while let Some(row) = resizer.next_output_row() {
            streaming.extend_from_slice(row);
        }

        assert_eq!(fullframe.len(), streaming.len());
        for (i, (&a, &b)) in fullframe.iter().zip(streaming.iter()).enumerate() {
            assert!(
                (a as i16 - b as i16).unsigned_abs() <= 2,
                "PQ mismatch at {}: fullframe={}, streaming={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn test_hlg_resize_constant_color() {
        let hlg = PixelFormat::RGBA8_SRGB
            .with_transfer(Transfer::Hlg(HlgMode::Scene))
            .unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10).format(hlg).build();

        let mut resizer = StreamingResize::new(&config);
        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let mut total_rows = 0;
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while let Some(out_row) = resizer.next_output_row() {
                total_rows += 1;
                for pixel in out_row.as_chunks::<4>().0 {
                    assert!(
                        (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                        "HLG R off: {}",
                        pixel[0]
                    );
                }
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            total_rows += 1;
        }
        assert_eq!(total_rows, 10);
    }

    // =========================================================================
    // Crop tests
    // =========================================================================

    #[test]
    fn test_streaming_crop_basic() {
        // 100×100 input, crop a 50×50 region at (25,25), resize to 25×25
        let config = ResizeConfig::builder(100, 100, 25, 25)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .crop(25, 25, 50, 50)
            .build();
        let mut resizer = StreamingResize::new(&config);

        // input_row_len should be full source width
        assert_eq!(resizer.input_row_len(), 100 * 4);

        let row = vec![200u8; 100 * 4];
        let mut output_count = 0;
        for _ in 0..100 {
            resizer.push_row(&row).unwrap();
            while resizer.next_output_row().is_some() {
                output_count += 1;
            }
        }
        resizer.finish();
        while resizer.next_output_row().is_some() {
            output_count += 1;
        }

        assert_eq!(output_count, 25);
        assert!(resizer.is_complete());
    }

    #[test]
    fn test_streaming_crop_constant_color() {
        // Crop a 20×20 region from a 40×40 constant-color image, resize to 10×10
        let config = ResizeConfig::builder(40, 40, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .crop(10, 10, 20, 20)
            .build();
        let mut resizer = StreamingResize::new(&config);

        let mut row = vec![0u8; 40 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 100;
            pixel[1] = 100;
            pixel[2] = 100;
            pixel[3] = 255;
        }

        let rows = push_drain_collect_u8(&mut resizer, &row, 40);
        assert_eq!(rows.len(), 10);

        // All pixels should be close to the input value
        for out_row in &rows {
            for pixel in out_row.as_chunks::<4>().0 {
                assert!(
                    (pixel[0] as i16 - 100).unsigned_abs() <= 2,
                    "crop constant color R off: {}",
                    pixel[0]
                );
            }
        }
    }

    #[test]
    fn test_streaming_crop_no_resize() {
        // Crop-only: 50×50 from 100×100, output same as crop size (1:1)
        let config = ResizeConfig::builder(100, 100, 50, 50)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .crop(0, 0, 50, 50)
            .build();
        let mut resizer = StreamingResize::new(&config);

        let row = vec![128u8; 100 * 4];
        let rows = push_drain_collect_u8(&mut resizer, &row, 100);
        assert_eq!(rows.len(), 50);
    }

    // =========================================================================
    // Padding tests
    // =========================================================================

    #[test]
    fn test_streaming_padding_basic() {
        // 20×20 → 10×10 with 5px padding on all sides
        // Total output: 20×20
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .padding_uniform(5)
            .padding_color([0.0, 0.0, 0.0, 1.0]) // black padding
            .build();
        let mut resizer = StreamingResize::new(&config);

        // output_row_len should be (5+10+5)*4 = 80
        assert_eq!(resizer.output_row_len(), 20 * 4);
        assert_eq!(resizer.total_output_height(), 20);

        let mut row = vec![0u8; 20 * 4];
        for pixel in row.as_chunks_mut::<4>().0 {
            pixel[0] = 255;
            pixel[1] = 255;
            pixel[2] = 255;
            pixel[3] = 255;
        }

        let mut all_rows = Vec::new();
        for _ in 0..20 {
            resizer.push_row(&row).unwrap();
            while let Some(out) = resizer.next_output_row() {
                all_rows.push(out.to_vec());
            }
        }
        resizer.finish();
        while let Some(out) = resizer.next_output_row() {
            all_rows.push(out.to_vec());
        }

        assert_eq!(all_rows.len(), 20);
        assert!(resizer.is_complete());

        // First 5 rows should be black padding
        for row in &all_rows[..5] {
            for pixel in row.as_chunks::<4>().0 {
                assert_eq!(pixel[0], 0, "top padding should be black");
                assert_eq!(pixel[3], 255, "top padding alpha");
            }
        }

        // Last 5 rows should be black padding
        for row in &all_rows[15..] {
            for pixel in row.as_chunks::<4>().0 {
                assert_eq!(pixel[0], 0, "bottom padding should be black");
                assert_eq!(pixel[3], 255, "bottom padding alpha");
            }
        }

        // Content rows: first 5 pixels should be black (left pad)
        for row in &all_rows[5..15] {
            // Left padding
            for pixel in row[..20].as_chunks::<4>().0 {
                assert_eq!(pixel[0], 0, "left padding should be black");
            }
            // Right padding
            for pixel in row[60..].as_chunks::<4>().0 {
                assert_eq!(pixel[0], 0, "right padding should be black");
            }
        }
    }

    #[test]
    fn test_streaming_padding_no_resize() {
        // Pad-only: 10×10 → 10×10 with 2px padding
        let config = ResizeConfig::builder(10, 10, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .padding(2, 2, 2, 2)
            .padding_color([1.0, 0.0, 0.0, 1.0]) // red padding
            .build();
        let mut resizer = StreamingResize::new(&config);

        assert_eq!(resizer.total_output_height(), 14);
        assert_eq!(resizer.output_row_len(), 14 * 4);

        let row = vec![128u8; 10 * 4];
        let rows = push_drain_collect_u8(&mut resizer, &row, 10);
        assert_eq!(rows.len(), 14);

        // Top padding rows should be red
        for pixel in rows[0].as_chunks::<4>().0 {
            assert_eq!(pixel[0], 255, "red padding R");
            assert_eq!(pixel[1], 0, "red padding G");
            assert_eq!(pixel[2], 0, "red padding B");
        }
    }

    #[test]
    fn test_streaming_padding_top_available_immediately() {
        // With top padding, output should be available before any input
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .padding(3, 0, 0, 0)
            .build();
        let resizer = StreamingResize::new(&config);

        assert_eq!(resizer.initial_input_rows_needed(), 0);
        assert_eq!(resizer.output_rows_available(), 3); // 3 top padding rows
    }

    // =========================================================================
    // Crop + Padding combined tests
    // =========================================================================

    #[test]
    fn test_streaming_crop_and_padding() {
        // Crop 30×30 from 50×50 at (10,10), resize to 15×15, pad 5px
        let config = ResizeConfig::builder(50, 50, 15, 15)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .crop(10, 10, 30, 30)
            .padding_uniform(5)
            .padding_color([0.0, 0.0, 0.0, 1.0])
            .build();
        let mut resizer = StreamingResize::new(&config);

        assert_eq!(resizer.input_row_len(), 50 * 4);
        assert_eq!(resizer.output_row_len(), 25 * 4); // 5+15+5
        assert_eq!(resizer.total_output_height(), 25); // 5+15+5

        let row = vec![128u8; 50 * 4];
        let rows = push_drain_collect_u8(&mut resizer, &row, 50);
        assert_eq!(rows.len(), 25);
        assert!(resizer.is_complete());
    }

    #[test]
    fn test_streaming_crop_validation() {
        // Crop region exceeds input bounds — should panic on build
        let config = ResizeConfig::builder(100, 100, 50, 50)
            .format(PixelFormat::RGBA8_SRGB)
            .crop(80, 0, 50, 50) // x+w=130 > 100
            .build();
        let result = config.validate();
        assert!(result.is_err());
    }

    #[test]
    fn test_streaming_padding_f32_output() {
        // Test padding with f32 output
        let config = ResizeConfig::builder(10, 10, 5, 5)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBAF32_LINEAR)
            .padding(2, 2, 2, 2)
            .padding_color([0.5, 0.5, 0.5, 1.0])
            .build();
        let mut resizer = StreamingResize::new(&config);

        assert_eq!(resizer.output_row_len(), 9 * 4); // (2+5+2)*4

        let row = vec![0.8f32; 10 * 4];
        let mut all_rows = Vec::new();
        for _ in 0..10 {
            resizer.push_row_f32(&row).unwrap();
            while let Some(out) = resizer.next_output_row_f32() {
                all_rows.push(out.to_vec());
            }
        }
        resizer.finish();
        while let Some(out) = resizer.next_output_row_f32() {
            all_rows.push(out.to_vec());
        }

        assert_eq!(all_rows.len(), 9); // 2+5+2

        // Top padding row should have pad color
        let first_row = &all_rows[0];
        for pixel in first_row.as_chunks::<4>().0 {
            assert!((pixel[0] - 0.5).abs() < 0.01, "f32 padding R: {}", pixel[0]);
            assert!((pixel[3] - 1.0).abs() < 0.01, "f32 padding A: {}", pixel[3]);
        }
    }

    #[test]
    fn test_premul_linear_f32_output() {
        // Test that next_output_row_premul_linear_f32 returns premultiplied data
        let config = ResizeConfig::builder(4, 4, 2, 2)
            .filter(crate::Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .linear() // force f32 path
            .build();

        let mut resizer = StreamingResize::new(&config);
        let row = vec![128u8; 4 * 4];
        for _ in 0..4 {
            resizer.push_row(&row).unwrap();
            while let Some(out) = resizer.next_output_row_premul_linear_f32() {
                // Should be premul linear f32, not u8
                assert_eq!(out.len(), 2 * 4);
                // Values should be in [0, 1] range (linear f32)
                for &v in out {
                    assert!((0.0..=1.1).contains(&v), "premul value out of range: {v}");
                }
            }
        }
        resizer.finish();
        while let Some(out) = resizer.next_output_row_premul_linear_f32() {
            assert_eq!(out.len(), 2 * 4);
        }
    }

    #[test]
    fn test_next_output_row_over_matches_with_background() {
        // Compare next_output_row_over() against with_background(SolidBackground)
        let config = ResizeConfig::builder(8, 8, 4, 4)
            .filter(crate::Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();

        // Semi-transparent input
        let mut input = vec![0u8; 8 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 200; // R
            pixel[1] = 100; // G
            pixel[2] = 50; // B
            pixel[3] = 128; // A = 50%
        }

        // Path A: with_background(SolidBackground::white)
        let bg = crate::composite::SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let mut resizer_a = StreamingResize::with_background(&config, bg).unwrap();
        let mut rows_a = Vec::new();
        for _ in 0..8 {
            resizer_a.push_row(&input).unwrap();
            while let Some(out) = resizer_a.next_output_row() {
                rows_a.push(out.to_vec());
            }
        }
        resizer_a.finish();
        while let Some(out) = resizer_a.next_output_row() {
            rows_a.push(out.to_vec());
        }

        // Path B: next_output_row_over with white bg row
        let mut resizer_b = StreamingResize::new(&config);
        // White in premul linear = [1.0, 1.0, 1.0, 1.0]
        let white_bg = vec![1.0f32; 4 * 4];
        let mut rows_b = Vec::new();
        for _ in 0..8 {
            resizer_b.push_row(&input).unwrap();
            while let Some(out) = resizer_b.next_output_row_over(&white_bg) {
                rows_b.push(out.to_vec());
            }
        }
        resizer_b.finish();
        while let Some(out) = resizer_b.next_output_row_over(&white_bg) {
            rows_b.push(out.to_vec());
        }

        assert_eq!(rows_a.len(), rows_b.len());
        for (i, (a, b)) in rows_a.iter().zip(rows_b.iter()).enumerate() {
            assert_eq!(
                a, b,
                "row {i} mismatch between with_background and next_output_row_over"
            );
        }
    }

    #[test]
    fn test_background_mut_accessible() {
        let bg = crate::composite::StreamedBackground::new(4, 8);
        let config = ResizeConfig::builder(4, 4, 2, 2)
            .filter(crate::Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();
        let mut resizer = StreamingResize::with_background(&config, bg).unwrap();

        // Should be able to push rows via background_mut
        let bg_row = vec![0.5f32; 8];
        resizer.background_mut().push_row(&bg_row);
        assert_eq!(resizer.background_mut().rows_pushed(), 1);
    }

    // === Orientation tests ===

    #[test]
    fn test_orient_identity_passthrough() {
        let config = make_config(4, 4, 4, 4);
        let mut r1 = StreamingResize::new(&config);
        let mut r2 = StreamingResize::new(&config).with_orientation(OrientOutput::Identity);

        let row = vec![128u8; 4 * 4];
        let rows1 = push_drain_collect_u8(&mut r1, &row, 4);
        let rows2 = push_drain_collect_u8(&mut r2, &row, 4);
        assert_eq!(rows1, rows2);
    }

    #[test]
    fn test_orient_flip_h() {
        // 4x2 image with distinct columns — compare oriented vs unoriented
        let config = ResizeConfig::builder(4, 2, 4, 2)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();

        let row = vec![
            10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255,
        ];

        // Get unoriented output
        let mut plain = StreamingResize::new(&config);
        let plain_rows = push_drain_collect_u8(&mut plain, &row, 2);

        // Get FlipH output
        let mut flipped = StreamingResize::new(&config).with_orientation(OrientOutput::FlipH);
        let flip_rows = push_drain_collect_u8(&mut flipped, &row, 2);

        assert_eq!(flip_rows.len(), plain_rows.len());
        // Each row should have its pixels reversed relative to the unoriented output
        for (plain_row, flip_row) in plain_rows.iter().zip(flip_rows.iter()) {
            let plain_pixels: Vec<&[u8; 4]> = plain_row.as_chunks::<4>().0.iter().collect();
            let flip_pixels: Vec<&[u8; 4]> = flip_row.as_chunks::<4>().0.iter().collect();
            let reversed: Vec<&[u8; 4]> = plain_pixels.iter().rev().copied().collect();
            assert_eq!(
                flip_pixels, reversed,
                "FlipH should reverse pixel order per row"
            );
        }
    }

    #[test]
    fn test_orient_flip_v() {
        // 2x4 image — compare oriented vs unoriented
        let config = ResizeConfig::builder(2, 4, 2, 4)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();

        let rows_in = [
            vec![10u8, 0, 0, 255, 10, 0, 0, 255],
            vec![20, 0, 0, 255, 20, 0, 0, 255],
            vec![30, 0, 0, 255, 30, 0, 0, 255],
            vec![40, 0, 0, 255, 40, 0, 0, 255],
        ];

        // Get unoriented output
        let mut plain = StreamingResize::new(&config);
        for row in &rows_in {
            plain.push_row(row).unwrap();
        }
        plain.finish();
        let mut plain_rows = Vec::new();
        while let Some(row) = plain.next_output_row() {
            plain_rows.push(row.to_vec());
        }

        // Get FlipV output
        let mut flipped = StreamingResize::new(&config).with_orientation(OrientOutput::FlipV);
        for row in &rows_in {
            flipped.push_row(row).unwrap();
            // FlipV is non-row-local — no output until finish()
            assert!(flipped.next_output_row().is_none());
        }
        let remaining = flipped.finish();
        assert_eq!(remaining, 4);
        let mut flip_rows = Vec::new();
        while let Some(row) = flipped.next_output_row() {
            flip_rows.push(row.to_vec());
        }

        assert_eq!(flip_rows.len(), plain_rows.len());
        // Rows should be in reverse order relative to unoriented output
        for (i, flip_row) in flip_rows.iter().enumerate() {
            let plain_row = &plain_rows[plain_rows.len() - 1 - i];
            assert_eq!(
                flip_row, plain_row,
                "FlipV row {i} should match reversed plain row"
            );
        }
    }

    #[test]
    fn test_orient_rotate90() {
        // 4x2 identity resize with Rotate90 → output should be 2x4
        let config = ResizeConfig::builder(4, 2, 4, 2)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();
        let mut resizer = StreamingResize::new(&config).with_orientation(OrientOutput::Rotate90);

        assert_eq!(resizer.output_row_len(), 2 * 4); // oriented width = 2
        assert_eq!(resizer.total_output_height(), 4); // oriented height = 4

        let row0 = vec![10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255, 40, 0, 0, 255];
        let row1 = vec![50, 0, 0, 255, 60, 0, 0, 255, 70, 0, 0, 255, 80, 0, 0, 255];

        resizer.push_row(&row0).unwrap();
        resizer.push_row(&row1).unwrap();
        let remaining = resizer.finish();
        assert_eq!(remaining, 4);

        let mut output = Vec::new();
        while let Some(row) = resizer.next_output_row() {
            output.push(row.to_vec());
        }
        assert_eq!(output.len(), 4);
        assert!(resizer.is_complete());
    }

    #[test]
    fn test_orient_dimensions_reporting() {
        let config = ResizeConfig::builder(10, 20, 10, 20)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build();

        // Identity: 10x20
        let r = StreamingResize::new(&config).with_orientation(OrientOutput::Identity);
        assert_eq!(r.output_row_len(), 10 * 4);
        assert_eq!(r.total_output_height(), 20);

        // Rotate90: 20x10
        let r = StreamingResize::new(&config).with_orientation(OrientOutput::Rotate90);
        assert_eq!(r.output_row_len(), 20 * 4);
        assert_eq!(r.total_output_height(), 10);

        // FlipH: 10x20 (same dims)
        let r = StreamingResize::new(&config).with_orientation(OrientOutput::FlipH);
        assert_eq!(r.output_row_len(), 10 * 4);
        assert_eq!(r.total_output_height(), 20);
    }

    // === Mask pipeline ordering tests ===

    #[test]
    fn mask_only_corner_pixels_transparent() {
        // Mask-only (no background): corner pixels should have alpha ≈ 0
        let config = make_config(20, 20, 20, 20);
        let mask = zenblend::mask::RoundedRectMask::uniform(20, 20, 8.0);
        let mut resizer = StreamingResize::new(&config).with_mask(mask);

        // Opaque red input
        let row = vec![255u8; 20 * 4];
        let rows = push_drain_collect_u8(&mut resizer, &row, 20);
        assert_eq!(rows.len(), 20);

        // Corner pixel (0,0): should be transparent (alpha ≈ 0)
        assert!(
            rows[0][3] < 10,
            "corner alpha should be near 0, got {}",
            rows[0][3]
        );
        // Center pixel (10,10): should be opaque (alpha ≈ 255)
        assert!(
            rows[10][10 * 4 + 3] > 245,
            "center alpha should be near 255, got {}",
            rows[10][10 * 4 + 3]
        );
    }

    #[test]
    fn mask_forces_f32_path() {
        // with_mask should switch from i16 to f32 path
        let config = make_config(20, 20, 20, 20);
        let resizer = StreamingResize::new(&config);
        // Default for RGBA8_SRGB identity is I16Srgb
        assert_ne!(resizer.working_format(), WorkingFormat::F32);

        let mask = zenblend::mask::RoundedRectMask::uniform(20, 20, 5.0);
        let resizer = StreamingResize::new(&config).with_mask(mask);
        assert_eq!(resizer.working_format(), WorkingFormat::F32);
    }

    #[test]
    fn mask_applies_to_premul_linear_and_over_outputs() {
        // Issue #21: both caller-composite APIs used to skip the mask.
        let config = ResizeConfig::builder(20, 20, 13, 17)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();
        let mask = || zenblend::mask::RoundedRectMask::uniform(13, 17, 5.0);
        let mut row = vec![0u8; 20 * 4];
        for (i, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [(i * 12) as u8, 200, (255 - i * 9) as u8, 255];
        }

        // Reference: the regular u8 output, which has always applied the mask.
        let mut r = StreamingResize::new(&config).with_mask(mask());
        let reference = push_drain_collect_u8(&mut r, &row, 20);
        assert!(reference[0][3] < 10, "reference corner must be masked");

        // next_output_row_over with a fully transparent background is the
        // same operation: SrcOver onto zero is the identity.
        let zeros = vec![0.0f32; 13 * 4];
        let mut r = StreamingResize::new(&config).with_mask(mask());
        let mut over = Vec::new();
        for _ in 0..20 {
            r.push_row(&row).unwrap();
            while let Some(o) = r.next_output_row_over(&zeros) {
                over.push(o.to_vec());
            }
        }
        r.finish();
        while let Some(o) = r.next_output_row_over(&zeros) {
            over.push(o.to_vec());
        }
        assert_eq!(over, reference);

        // Premultiplied rows carry the same alpha as the unpremultiplied
        // f32 output (unpremultiply leaves alpha alone).
        let collect_alpha = |premul: bool| -> Vec<f32> {
            let mut r = StreamingResize::new(&config).with_mask(mask());
            let mut alpha = Vec::new();
            let take = |r: &mut StreamingResize, alpha: &mut Vec<f32>| loop {
                let out = if premul {
                    r.next_output_row_premul_linear_f32()
                } else {
                    r.next_output_row_f32()
                };
                match out {
                    Some(o) => alpha.extend(o.as_chunks::<4>().0.iter().map(|p| p[3])),
                    None => break,
                }
            };
            for _ in 0..20 {
                r.push_row(&row).unwrap();
                take(&mut r, &mut alpha);
            }
            r.finish();
            take(&mut r, &mut alpha);
            alpha
        };
        let premul_alpha = collect_alpha(true);
        assert_eq!(premul_alpha.len(), 13 * 17);
        assert!(premul_alpha[0] < 0.05, "corner alpha {}", premul_alpha[0]);
        assert_eq!(premul_alpha, collect_alpha(false));
    }

    #[test]
    fn mask_plus_background_white_corners() {
        // Mask + white background: corner pixels should be white, not transparent
        let config = make_config(20, 20, 20, 20);
        let mask = zenblend::mask::RoundedRectMask::uniform(20, 20, 8.0);
        let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let mut resizer = StreamingResize::with_background(&config, bg)
            .unwrap()
            .with_mask(mask);

        // Opaque red input
        let mut row = vec![0u8; 20 * 4];
        for px in row.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[255, 0, 0, 255]); // red
        }
        let rows = push_drain_collect_u8(&mut resizer, &row, 20);
        assert_eq!(rows.len(), 20);

        // Corner pixel (0,0): mask cuts to transparent, then composite fills
        // with white. Should be near white (255,255,255,255).
        let r = rows[0][0];
        let g = rows[0][1];
        let b = rows[0][2];
        let a = rows[0][3];
        assert!(
            r > 240 && g > 240 && b > 240 && a > 240,
            "corner should be near white, got ({r},{g},{b},{a})"
        );

        // Center pixel (10,10): mask is opaque (1.0), composite blends red
        // over white with SrcOver. Since red is fully opaque, result is red.
        let cx = 10 * 4;
        let r = rows[10][cx];
        let g = rows[10][cx + 1];
        let b = rows[10][cx + 2];
        let a = rows[10][cx + 3];
        assert!(
            r > 240 && g < 15 && b < 15 && a > 240,
            "center should be red, got ({r},{g},{b},{a})"
        );
    }

    #[test]
    fn no_mask_no_background_unchanged() {
        // Baseline: no mask, no background → output matches input (identity resize)
        let config = make_config(10, 10, 10, 10);
        let mut resizer = StreamingResize::new(&config);
        let row = vec![128u8; 10 * 4];
        let rows = push_drain_collect_u8(&mut resizer, &row, 10);
        assert_eq!(rows.len(), 10);
        // All pixels should be approximately 128 (identity resize)
        for r in &rows {
            for &v in r.iter() {
                assert!(
                    (v as i32 - 128).unsigned_abs() < 3,
                    "expected ~128, got {v}"
                );
            }
        }
    }

    /// H3: a small `in_stride` (e.g., 1) must not let an undersized row
    /// bypass the length check. Earlier code used `min(stride, source_row_len)`
    /// and would panic on the subsequent slice.
    #[test]
    fn push_row_rejects_short_row_with_small_stride() {
        let mut config = make_config(8, 4, 4, 2);
        config.in_stride = 1; // smaller than source_row_len = 32
        let mut resizer = StreamingResize::new(&config);
        // Row of length 2: shorter than source_row_len = 32. Must error,
        // not panic.
        let short_row = vec![0u8; 2];
        let err = resizer.push_row(&short_row);
        assert!(matches!(
            err.as_ref().map_err(|e| e.error()),
            Err(&StreamingError::InputTooShort)
        ));
    }

    #[test]
    fn push_row_u16_rejects_short_row_with_small_stride() {
        let mut config = ResizeConfig::builder(8, 4, 4, 2)
            .format(PixelFormat::RGBA16_SRGB)
            .srgb()
            .build();
        config.in_stride = 1;
        let mut resizer = StreamingResize::new(&config);
        let short_row = vec![0u16; 2];
        let err = resizer.push_row_u16(&short_row);
        assert!(matches!(
            err.as_ref().map_err(|e| e.error()),
            Err(&StreamingError::InputTooShort)
        ));
    }

    #[test]
    fn push_rows_overflow_in_arithmetic_returns_error() {
        let config = make_config(8, 4, 4, 2);
        let mut resizer = StreamingResize::new(&config);
        // count != 0, stride = usize::MAX would overflow `stride * (count-1) + ...`.
        // Empty slice with usize::MAX stride must return InputTooShort, not panic.
        let buf: &[u8] = &[];
        let err = resizer.push_rows(buf, usize::MAX, 2);
        assert!(matches!(
            err.as_ref().map_err(|e| e.error()),
            Err(&StreamingError::InputTooShort)
        ));
    }
}
