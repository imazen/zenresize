//! Transfer function traits and implementations.
//!
//! A transfer function (TF) maps between a perceptual/encoded space and linear light.
//! sRGB, PQ (HDR10), HLG, and gamma curves are all transfer functions.
//!
//! The [`TransferCurve`] trait provides batch methods for converting pixel rows
//! between encoded and working space. Implementations fuse linearization with
//! premultiply/unpremultiply for efficiency.
//!
//! # Standard implementations
//!
//! - [`NoTransfer`] — Identity (no conversion). Zero overhead.
//! - [`Srgb`] — sRGB gamma curve. Uses compile-time LUTs for u8 and
//!   the `linear-srgb` crate's SIMD-friendly LUTs for f32.
//!
//! # LUT caching
//!
//! Standard TFs permanently cache runtime LUTs via `OnceLock` (with the `std` feature).
//! For `Srgb`, the u8↔i12 tables are compile-time constants — no runtime allocation.

#[cfg(feature = "std")]
use core::cell::RefCell;

use crate::color;
use crate::fastmath;
use crate::simd;

// =============================================================================
// Scratch buffer for unpremultiply (avoids per-row heap allocation)
// =============================================================================

/// Prepare an unpremultiplied copy of `src` without per-call allocation.
///
/// With `std`, reuses a thread-local scratch buffer that grows to the
/// high-water mark and stays allocated for the thread's lifetime.
/// Without `std`, falls back to `src.to_vec()`.
#[cfg(feature = "std")]
fn unpremultiply_to_scratch(src: &[f32], f: impl FnOnce(&[f32])) {
    thread_local! {
        static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.clear();
        scratch.extend_from_slice(src);
        simd::unpremultiply_alpha_row(&mut scratch);
        f(&scratch);
    });
}

#[cfg(not(feature = "std"))]
fn unpremultiply_to_scratch(src: &[f32], f: impl FnOnce(&[f32])) {
    let mut tmp = src.to_vec();
    simd::unpremultiply_alpha_row(&mut tmp);
    f(&tmp);
}

// =============================================================================
// TransferCurve trait
// =============================================================================

/// Transfer function for encoding/decoding pixel values to/from linear light.
///
/// Provides batch scanline methods for converting between encoded element types
/// and the working-space type used during filtering. The `channels` parameter
/// and `premul`/`unpremul` flags handle arbitrary layouts — RGB (3ch, no alpha),
/// RGBA (4ch, alpha last), CMYK (4ch, no alpha), Gray (1ch), etc.
///
/// # Implementing a custom TF
///
/// Implement `to_linear` and `from_linear` for the scalar curve. The batch
/// methods have default implementations that call these in a loop, but
/// optimized implementations should override the batch methods with LUT-based
/// or SIMD-based versions.
pub trait TransferCurve: Send + Sync + 'static {
    /// Cached state (LUTs, etc.). Built once by `build_luts()`, passed to batch methods.
    ///
    /// Standard TFs use `&'static RuntimeLuts` (permanently cached via `OnceLock`).
    /// Custom TFs can use owned `RuntimeLuts` or `()`.
    type Luts: Send + Sync;

    // --- Scalar (for LUT building and testing) ---

    /// Encode a linear-light value to this TF's encoded space.
    /// Both input and output are in [0, 1] for SDR TFs.
    fn to_linear(&self, encoded: f32) -> f32;

    /// Decode a value from this TF's encoded space to linear light.
    #[allow(clippy::wrong_self_convention)]
    fn from_linear(&self, linear: f32) -> f32;

    /// Whether this TF is the identity (no conversion needed).
    fn is_identity(&self) -> bool {
        false
    }

    /// Build or retrieve cached LUTs.
    fn build_luts(&self) -> Self::Luts;

    // --- Batch: u8 encoded → working f32 ---

    /// Convert a row of u8 encoded pixels to premultiplied linear f32.
    ///
    /// Fuses linearize + premultiply. If `premul` is false, only linearizes.
    /// `channels` is the number of components per pixel (1, 3, or 4).
    /// Alpha (if present) is assumed to be the last channel and is NOT linearized
    /// — it's scaled linearly (v/255).
    fn u8_to_linear_f32(
        &self,
        src: &[u8],
        dst: &mut [f32],
        luts: &Self::Luts,
        channels: usize,
        has_alpha: bool,
        premul: bool,
    );

    /// Convert a row of premultiplied linear f32 to u8 encoded pixels.
    ///
    /// Fuses unpremultiply + delinearize + quantize. Clamps to [0, 255].
    fn linear_f32_to_u8(
        &self,
        src: &[f32],
        dst: &mut [u8],
        luts: &Self::Luts,
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    );

    // --- Batch: u16 encoded ↔ working f32 ---

    /// Convert a row of u16 encoded pixels to premultiplied linear f32.
    ///
    /// Values span full 0-65535 range. Alpha (if present, last channel)
    /// is scaled linearly (v/65535). Non-alpha channels go through the TF.
    fn u16_to_linear_f32(
        &self,
        src: &[u16],
        dst: &mut [f32],
        luts: &Self::Luts,
        channels: usize,
        has_alpha: bool,
        premul: bool,
    );

    /// Convert premultiplied linear f32 to u16 encoded pixels.
    fn linear_f32_to_u16(
        &self,
        src: &[f32],
        dst: &mut [u16],
        luts: &Self::Luts,
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    );

    // --- Batch: u8 encoded → i12 linear (for I16Work path) ---

    /// Convert a row of u8 encoded pixels to linear i12 (0-4095).
    /// All channels converted; no premul/unpremul (I16Work doesn't support premul).
    fn u8_to_linear_i12(&self, src: &[u8], dst: &mut [i16], luts: &Self::Luts);

    /// Convert a row of linear i12 to u8 encoded pixels.
    fn linear_i12_to_u8(&self, src: &[i16], dst: &mut [u8], luts: &Self::Luts);

    // --- Batch: f32 encoded ↔ linear f32 (in-place) ---

    /// Convert f32 encoded values to premultiplied linear f32 in-place.
    fn f32_to_linear_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        premul: bool,
    );

    /// Convert premultiplied linear f32 to f32 encoded in-place.
    /// Does NOT clamp — output can have values outside [0, 1] for wide gamut.
    fn linear_to_f32_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    );
}

// =============================================================================
// NoTransfer — identity transfer function
// =============================================================================

/// Identity transfer function: no conversion.
///
/// Used when pixel data is already in the desired space, or when
/// resizing should happen in the encoded domain (gamma-space resize).
/// All batch methods are trivial copies/scales.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoTransfer;

impl TransferCurve for NoTransfer {
    type Luts = ();

    #[inline]
    fn to_linear(&self, v: f32) -> f32 {
        v
    }

    #[inline]
    fn from_linear(&self, v: f32) -> f32 {
        v
    }

    #[inline]
    fn is_identity(&self) -> bool {
        true
    }

    #[inline]
    fn build_luts(&self) -> Self::Luts {}

    fn u8_to_linear_f32(
        &self,
        src: &[u8],
        dst: &mut [f32],
        _luts: &(),
        _channels: usize,
        _has_alpha: bool,
        premul: bool,
    ) {
        // Fused when both steps run: one pass and one #[arcane] region instead
        // of writing 30 KB of f32 and immediately re-reading it. Measured
        // 1.12-1.14x on a 1920px row (benches/kernel_tiers.rs, "u8_to_f32 +
        // premultiply").
        if premul {
            simd::u8_to_f32_premultiply_row(src, dst);
        } else {
            simd::u8_to_f32_row(src, dst);
        }
    }

    fn linear_f32_to_u8(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _luts: &(),
        _channels: usize,
        _has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            unpremultiply_to_scratch(src, |s| simd::f32_to_u8_row(s, dst));
        } else {
            simd::f32_to_u8_row(src, dst);
        }
    }

    fn u16_to_linear_f32(
        &self,
        src: &[u16],
        dst: &mut [f32],
        _luts: &(),
        _channels: usize,
        _has_alpha: bool,
        premul: bool,
    ) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = *s as f32 / 65535.0;
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u16(
        &self,
        src: &[f32],
        dst: &mut [u16],
        _luts: &(),
        _channels: usize,
        _has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            unpremultiply_to_scratch(src, |s| {
                for (sv, d) in s.iter().zip(dst.iter_mut()) {
                    *d = (*sv * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            });
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = (*s * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            }
        }
    }

    fn u8_to_linear_i12(&self, src: &[u8], dst: &mut [i16], _luts: &()) {
        // Identity: scale u8 (0-255) → i12 (0-4095)
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            // Exact: (v * 4095 + 127) / 255
            *d = ((*s as u32 * 4095 + 127) / 255) as i16;
        }
    }

    fn linear_i12_to_u8(&self, src: &[i16], dst: &mut [u8], _luts: &()) {
        // Identity: scale i12 (0-4095) → u8 (0-255)
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let clamped = (*s).clamp(0, 4095) as u32;
            *d = ((clamped * 255 + 2047) / 4095) as u8;
        }
    }

    fn f32_to_linear_inplace(
        &self,
        row: &mut [f32],
        _channels: usize,
        _has_alpha: bool,
        premul: bool,
    ) {
        if premul {
            simd::premultiply_alpha_row(row);
        }
    }

    fn linear_to_f32_inplace(
        &self,
        row: &mut [f32],
        _channels: usize,
        _has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            simd::unpremultiply_alpha_row(row);
        }
    }
}

// =============================================================================
// Srgb — sRGB transfer function
// =============================================================================

/// sRGB transfer function.
///
/// Uses the `linear-srgb` crate's LUT-based conversion for u8↔f32 and
/// compile-time constant tables for u8↔i12. The u8 path is heavily optimized
/// with SIMD-friendly LUT lookups.
///
/// For u16 input, values are normalized to [0, 1] and passed through the
/// scalar sRGB curve. This is slower than the u8 LUT path but exact.
#[derive(Debug, Clone, Copy, Default)]
pub struct Srgb;

impl TransferCurve for Srgb {
    type Luts = ();

    #[inline]
    fn to_linear(&self, encoded: f32) -> f32 {
        fastmath::srgb_to_linear(encoded)
    }

    #[inline]
    fn from_linear(&self, linear: f32) -> f32 {
        fastmath::srgb_from_linear(linear)
    }

    #[inline]
    fn build_luts(&self) -> Self::Luts {
        // Srgb uses compile-time LUTs and the linear-srgb crate — no runtime LUTs needed.
    }

    fn u8_to_linear_f32(
        &self,
        src: &[u8],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        // Fused when both steps run AND the layout is RGBA: collapses the
        // alpha-fixup pass and the premultiply pass into one traversal.
        // Measured 1.06-1.07x (benches/kernel_tiers.rs, "srgb_u8_to_linear +
        // premultiply"). sRGB is the default transfer function, so this is the
        // highest-traffic pairing in the crate.
        if premul && channels == 4 && has_alpha {
            simd::srgb_u8_to_linear_premultiply_f32(src, dst);
        } else {
            color::srgb_u8_to_linear_f32(src, dst, channels, has_alpha);
            if premul {
                simd::premultiply_alpha_row(dst);
            }
        }
    }

    fn linear_f32_to_u8(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            unpremultiply_to_scratch(src, |s| {
                color::linear_f32_to_srgb_u8(s, dst, channels, has_alpha);
            });
        } else {
            color::linear_f32_to_srgb_u8(src, dst, channels, has_alpha);
        }
    }

    fn u16_to_linear_f32(
        &self,
        src: &[u16],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        // Use linear-srgb's 65536-entry const LUT for u16 sRGB decode.
        use linear_srgb::default::{srgb_u16_to_linear, srgb_u16_to_linear_rgba_slice};

        if has_alpha && channels == 4 {
            srgb_u16_to_linear_rgba_slice(src, dst);
        } else if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = srgb_u16_to_linear(src_px[i]);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 65535.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = srgb_u16_to_linear(*s);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u16(
        &self,
        src: &[f32],
        dst: &mut [u16],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        // Encode uses the rational polynomial (not the LUT) for perfect roundtrip
        // accuracy with the LUT decode path. The polynomial is 10× slower than the
        // LUT but encode is rarely the bottleneck — decode dominates in pipelines
        // that read u16 images (camera RAW, TIFF, PNG16).
        let encode = |src: &[f32], dst: &mut [u16]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] = (self.from_linear(src_px[i]) * 65535.0 + 0.5)
                            .clamp(0.0, 65535.0) as u16;
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = (self.from_linear(*s) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u8_to_linear_i12(&self, src: &[u8], dst: &mut [i16], _luts: &()) {
        color::srgb_u8_to_linear_i12_row(src, dst);
    }

    fn linear_i12_to_u8(&self, src: &[i16], dst: &mut [u8], _luts: &()) {
        color::linear_i12_to_srgb_u8_row(src, dst);
    }

    fn f32_to_linear_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_exceptional_color(row, channels, has_alpha) {
            apply_srgb_row_mixed(
                row,
                channels,
                has_alpha,
                simd::srgb_to_linear_row,
                linear_srgb::default::srgb_to_linear_extended_slice,
            );
        } else {
            simd::srgb_to_linear_row(row, channels, has_alpha);
        }
        if premul {
            simd::premultiply_alpha_row(row);
        }
    }

    fn linear_to_f32_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            simd::unpremultiply_alpha_row(row);
        }
        if has_exceptional_color(row, channels, has_alpha) {
            apply_srgb_row_mixed(
                row,
                channels,
                has_alpha,
                simd::srgb_from_linear_row,
                linear_srgb::default::linear_to_srgb_extended_slice,
            );
        } else {
            simd::srgb_from_linear_row(row, channels, has_alpha);
        }
    }
}

#[inline(always)]
fn is_exceptional_finite_color(v: f32) -> bool {
    v.is_finite() && !(0.0..=1.0).contains(&v)
}

/// Check whether any color lane in `row` is finite and outside `[0.0, 1.0]`.
///
/// Uses a branchless out-of-range scan so LLVM autovectorizes the common
/// all-normalized fast path; both `+0.0` and `-0.0` (and `NaN`) evaluate
/// `(v < 0.0) | (v > 1.0) == false`. Only when an out-of-range value is found
/// does it confirm finiteness (excluding `±inf`). Alpha lanes are ignored.
#[inline]
fn has_exceptional_color(row: &[f32], channels: usize, has_alpha: bool) -> bool {
    let any_oob = if has_alpha && channels == 4 {
        let mut oob = false;
        for px in row.as_chunks::<4>().0 {
            oob |= (px[0] < 0.0)
                | (px[0] > 1.0)
                | (px[1] < 0.0)
                | (px[1] > 1.0)
                | (px[2] < 0.0)
                | (px[2] > 1.0);
        }
        oob
    } else if has_alpha && channels >= 2 {
        let color_ch = channels - 1;
        let mut oob = false;
        for pixel in row.chunks_exact(channels) {
            for &v in &pixel[..color_ch] {
                oob |= (v < 0.0) | (v > 1.0);
            }
        }
        oob
    } else {
        let mut oob = false;
        for &v in row {
            oob |= (v < 0.0) | (v > 1.0);
        }
        oob
    };

    if !any_oob {
        return false;
    }

    // Cold path: confirm at least one out-of-range color lane is finite (not ±inf).
    if has_alpha && channels >= 2 {
        let color_ch = channels - 1;
        for pixel in row.chunks_exact(channels) {
            for &v in &pixel[..color_ch] {
                if is_exceptional_finite_color(v) {
                    return true;
                }
            }
        }
        false
    } else {
        row.iter().any(|&v| is_exceptional_finite_color(v))
    }
}

/// Apply `normalized_row` while routing only finite out-of-range color lanes
/// (`v < 0.0 || v > 1.0`) through the portable `extended_slice` kernel.
///
/// Fixed-size stack blocks aligned to the SIMD row widths (8 floats for AVX2,
/// 4 for NEON/WASM128/RGBA) and pixel channel stride keep every normalized
/// neighbor at its exact original vector or tail position with no heap scratch.
#[cold]
#[inline(never)]
fn apply_srgb_row_mixed(
    row: &mut [f32],
    channels: usize,
    has_alpha: bool,
    normalized_row: fn(&mut [f32], usize, bool),
    extended_slice: fn(&mut [f32]),
) {
    const BLOCK: usize = 256;

    if has_alpha && channels > BLOCK {
        let color_ch = channels - 1;
        for pixel in row.chunks_exact_mut(channels) {
            for slot in &mut pixel[..color_ch] {
                let v = *slot;
                if is_exceptional_finite_color(v) {
                    let mut one = [v];
                    extended_slice(&mut one);
                    *slot = one[0];
                } else {
                    let mut one = [v];
                    normalized_row(&mut one, 1, false);
                    *slot = one[0];
                }
            }
        }
        return;
    }

    let block_len = if has_alpha && channels >= 2 {
        let stride = (BLOCK / channels) * channels;
        if channels == 4 {
            // Multiple of 8 floats (2 RGBA pixels) preserves AVX2 & 4-wide parity.
            (stride / 8) * 8
        } else {
            stride
        }
    } else {
        BLOCK
    };

    let mut exc_idx = [0u16; BLOCK];
    let mut exc_val = [0.0f32; BLOCK];

    let mut offset = 0;
    while offset < row.len() {
        let end = (offset + block_len).min(row.len());
        let block = &mut row[offset..end];
        let mut exc_count = 0usize;

        if has_alpha && channels >= 2 {
            let color_ch = channels - 1;
            for (px_i, pixel) in block.chunks_exact(channels).enumerate() {
                let base = px_i * channels;
                for (c, &v) in pixel[..color_ch].iter().enumerate() {
                    if is_exceptional_finite_color(v) {
                        exc_idx[exc_count] = (base + c) as u16;
                        exc_val[exc_count] = v;
                        exc_count += 1;
                    }
                }
            }
        } else {
            for (i, &v) in block.iter().enumerate() {
                if is_exceptional_finite_color(v) {
                    exc_idx[exc_count] = i as u16;
                    exc_val[exc_count] = v;
                    exc_count += 1;
                }
            }
        }

        normalized_row(block, channels, has_alpha);

        if exc_count > 0 {
            extended_slice(&mut exc_val[..exc_count]);
            for i in 0..exc_count {
                block[exc_idx[i] as usize] = exc_val[i];
            }
        }

        offset = end;
    }
}

// =============================================================================
// Bt709 — BT.709/BT.601 transfer function
// =============================================================================

/// BT.709 transfer function (also used for BT.601).
///
/// Close to sRGB but with a different linear toe segment. For u8 input the
/// difference from sRGB is small enough that LUT-based fast paths are not
/// provided — the scalar curve is used via the default batch implementations.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bt709;

// BT.709 constants are in fastmath.rs (used by fast polynomial approximation).

impl TransferCurve for Bt709 {
    type Luts = ();

    #[inline]
    fn to_linear(&self, v: f32) -> f32 {
        fastmath::bt709_to_linear(v)
    }

    #[inline]
    fn from_linear(&self, v: f32) -> f32 {
        fastmath::bt709_from_linear(v)
    }

    fn build_luts(&self) -> Self::Luts {}

    fn u8_to_linear_f32(
        &self,
        src: &[u8],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = self.to_linear(src_px[i] as f32 / 255.0);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 255.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = self.to_linear(*s as f32 / 255.0);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u8(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        let encode = |src: &[f32], dst: &mut [u8]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] =
                            (self.from_linear(src_px[i]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = (self.from_linear(*s) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u16_to_linear_f32(
        &self,
        src: &[u16],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = self.to_linear(src_px[i] as f32 / 65535.0);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 65535.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = self.to_linear(*s as f32 / 65535.0);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u16(
        &self,
        src: &[f32],
        dst: &mut [u16],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        let encode = |src: &[f32], dst: &mut [u16]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] = (self.from_linear(src_px[i]) * 65535.0 + 0.5)
                            .clamp(0.0, 65535.0) as u16;
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = (self.from_linear(*s) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u8_to_linear_i12(&self, src: &[u8], dst: &mut [i16], _luts: &()) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let linear = self.to_linear(*s as f32 / 255.0);
            *d = (linear * 4095.0 + 0.5).clamp(0.0, 4095.0) as i16;
        }
    }

    fn linear_i12_to_u8(&self, src: &[i16], dst: &mut [u8], _luts: &()) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let linear = (*s).clamp(0, 4095) as f32 / 4095.0;
            *d = (self.from_linear(linear) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }

    fn f32_to_linear_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        simd::bt709_to_linear_row(row, channels, has_alpha);
        if premul {
            simd::premultiply_alpha_row(row);
        }
    }

    fn linear_to_f32_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            simd::unpremultiply_alpha_row(row);
        }
        simd::bt709_from_linear_row(row, channels, has_alpha);
    }
}

// =============================================================================
// Pq — SMPTE ST 2084 (PQ / HDR10) transfer function
// =============================================================================

/// SMPTE ST 2084 (PQ) transfer function for HDR10 content.
///
/// Maps normalized signal values [0, 1] to linear light [0, 10000] cd/m².
/// For resize purposes, the pipeline works in normalized PQ signal space,
/// so `to_linear` / `from_linear` map between [0, 1] signal and [0, 1]
/// normalized linear (where 1.0 = 10000 cd/m²).
#[derive(Debug, Clone, Copy, Default)]
pub struct Pq;

// PQ constants are in fastmath.rs (used by rational polynomial approximation).

impl TransferCurve for Pq {
    type Luts = ();

    #[inline]
    fn to_linear(&self, v: f32) -> f32 {
        fastmath::pq_to_linear(v)
    }

    #[inline]
    fn from_linear(&self, v: f32) -> f32 {
        fastmath::pq_from_linear(v)
    }

    fn build_luts(&self) -> Self::Luts {}

    fn u8_to_linear_f32(
        &self,
        src: &[u8],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = self.to_linear(src_px[i] as f32 / 255.0);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 255.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = self.to_linear(*s as f32 / 255.0);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u8(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        let encode = |src: &[f32], dst: &mut [u8]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] = linear_srgb::precise::linear_to_pq_u8(src_px[i]);
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = linear_srgb::precise::linear_to_pq_u8(*s);
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u16_to_linear_f32(
        &self,
        src: &[u16],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = self.to_linear(src_px[i] as f32 / 65535.0);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 65535.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = self.to_linear(*s as f32 / 65535.0);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u16(
        &self,
        src: &[f32],
        dst: &mut [u16],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        let encode = |src: &[f32], dst: &mut [u16]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] = linear_srgb::precise::linear_to_pq_u16(src_px[i]);
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = linear_srgb::precise::linear_to_pq_u16(*s);
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u8_to_linear_i12(&self, src: &[u8], dst: &mut [i16], _luts: &()) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let linear = self.to_linear(*s as f32 / 255.0);
            *d = (linear * 4095.0 + 0.5).clamp(0.0, 4095.0) as i16;
        }
    }

    fn linear_i12_to_u8(&self, src: &[i16], dst: &mut [u8], _luts: &()) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let linear = (*s).clamp(0, 4095) as f32 / 4095.0;
            *d = linear_srgb::precise::linear_to_pq_u8(linear);
        }
    }

    fn f32_to_linear_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        simd::pq_to_linear_row(row, channels, has_alpha);
        if premul {
            simd::premultiply_alpha_row(row);
        }
    }

    fn linear_to_f32_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            simd::unpremultiply_alpha_row(row);
        }
        simd::pq_from_linear_row(row, channels, has_alpha);
    }
}

// =============================================================================
// Hlg — ARIB STD-B67 (HLG) transfer function
// =============================================================================

/// HLG (Hybrid Log-Gamma) transfer function for broadcast HDR.
///
/// The OETF maps linear light [0, 1] to signal [0, 1]. `to_linear` is the
/// inverse OETF (signal → scene linear). `from_linear` is the OETF (scene
/// linear → signal).
#[derive(Debug, Clone, Copy, Default)]
pub struct Hlg;

// HLG constants are in fastmath.rs (used by fast log2/pow2 approximation).

impl TransferCurve for Hlg {
    type Luts = ();

    #[inline]
    fn to_linear(&self, v: f32) -> f32 {
        fastmath::hlg_to_linear(v)
    }

    #[inline]
    fn from_linear(&self, v: f32) -> f32 {
        fastmath::hlg_from_linear(v)
    }

    fn build_luts(&self) -> Self::Luts {}

    fn u8_to_linear_f32(
        &self,
        src: &[u8],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = self.to_linear(src_px[i] as f32 / 255.0);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 255.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = self.to_linear(*s as f32 / 255.0);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u8(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        let encode = |src: &[f32], dst: &mut [u8]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] =
                            (self.from_linear(src_px[i]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = (self.from_linear(*s) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u16_to_linear_f32(
        &self,
        src: &[u16],
        dst: &mut [f32],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        if has_alpha && channels >= 2 {
            for (src_px, dst_px) in src
                .chunks_exact(channels)
                .zip(dst.chunks_exact_mut(channels))
            {
                for i in 0..channels - 1 {
                    dst_px[i] = self.to_linear(src_px[i] as f32 / 65535.0);
                }
                dst_px[channels - 1] = src_px[channels - 1] as f32 / 65535.0;
            }
        } else {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = self.to_linear(*s as f32 / 65535.0);
            }
        }
        if premul {
            simd::premultiply_alpha_row(dst);
        }
    }

    fn linear_f32_to_u16(
        &self,
        src: &[f32],
        dst: &mut [u16],
        _luts: &(),
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        let encode = |src: &[f32], dst: &mut [u16]| {
            if has_alpha && channels >= 2 {
                for (src_px, dst_px) in src
                    .chunks_exact(channels)
                    .zip(dst.chunks_exact_mut(channels))
                {
                    for i in 0..channels - 1 {
                        dst_px[i] = (self.from_linear(src_px[i]) * 65535.0 + 0.5)
                            .clamp(0.0, 65535.0) as u16;
                    }
                    dst_px[channels - 1] =
                        (src_px[channels - 1] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            } else {
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    *d = (self.from_linear(*s) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        };

        if unpremul {
            unpremultiply_to_scratch(src, |s| encode(s, dst));
        } else {
            encode(src, dst);
        }
    }

    fn u8_to_linear_i12(&self, src: &[u8], dst: &mut [i16], _luts: &()) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let linear = self.to_linear(*s as f32 / 255.0);
            *d = (linear * 4095.0 + 0.5).clamp(0.0, 4095.0) as i16;
        }
    }

    fn linear_i12_to_u8(&self, src: &[i16], dst: &mut [u8], _luts: &()) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let linear = (*s).clamp(0, 4095) as f32 / 4095.0;
            *d = (self.from_linear(linear) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }

    fn f32_to_linear_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        premul: bool,
    ) {
        simd::hlg_to_linear_row(row, channels, has_alpha);
        if premul {
            simd::premultiply_alpha_row(row);
        }
    }

    fn linear_to_f32_inplace(
        &self,
        row: &mut [f32],
        channels: usize,
        has_alpha: bool,
        unpremul: bool,
    ) {
        if unpremul {
            simd::unpremultiply_alpha_row(row);
        }
        simd::hlg_from_linear_row(row, channels, has_alpha);
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::{vec, vec::Vec};

    #[test]
    fn no_transfer_roundtrip_u8() {
        let tf = NoTransfer;
        tf.build_luts();
        let src: Vec<u8> = (0..=255).collect();
        let mut f32_buf = vec![0.0f32; 256];
        let mut out = vec![0u8; 256];

        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 1, false, false);
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 1, false, false);

        for i in 0..256 {
            assert_eq!(src[i], out[i], "NoTransfer roundtrip mismatch at {}", i);
        }
    }

    #[test]
    fn srgb_roundtrip_u8() {
        let tf = Srgb;
        tf.build_luts();
        let src: Vec<u8> = (0..=255).collect();
        let mut f32_buf = vec![0.0f32; 256];
        let mut out = vec![0u8; 256];

        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 1, false, false);
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 1, false, false);

        for i in 0..256 {
            let diff = (src[i] as i16 - out[i] as i16).unsigned_abs();
            assert!(diff <= 1, "sRGB roundtrip off by {} at {}", diff, i);
        }
    }

    #[test]
    fn srgb_roundtrip_u16() {
        let tf = Srgb;
        tf.build_luts();

        // Test a spread of u16 values
        let values: Vec<u16> = (0..=65535).step_by(257).collect(); // 256 values
        let mut f32_buf = vec![0.0f32; values.len()];
        let mut out = vec![0u16; values.len()];

        tf.u16_to_linear_f32(&values, &mut f32_buf, &(), 1, false, false);
        tf.linear_f32_to_u16(&f32_buf, &mut out, &(), 1, false, false);

        for i in 0..values.len() {
            let diff = (values[i] as i32 - out[i] as i32).unsigned_abs();
            // LUT decode + polynomial encode: exact LUT forward, polynomial inverse.
            // Roundtrip should be ±1 from f32 intermediate rounding.
            assert!(
                diff <= 1,
                "sRGB u16 roundtrip off by {} at value {}: {} -> {} -> {}",
                diff,
                values[i],
                values[i],
                f32_buf[i],
                out[i]
            );
        }
    }

    #[test]
    fn srgb_i12_matches_existing() {
        let tf = Srgb;
        tf.build_luts();

        let src: Vec<u8> = (0..=255).collect();
        let mut via_tf = vec![0i16; 256];
        let mut via_direct = vec![0i16; 256];

        tf.u8_to_linear_i12(&src, &mut via_tf, &());
        crate::color::srgb_u8_to_linear_i12_row(&src, &mut via_direct);

        assert_eq!(via_tf, via_direct, "TF i12 path should match direct LUT");
    }

    #[test]
    fn srgb_scalar_matches_lut() {
        let tf = Srgb;
        // Verify scalar to_linear matches the LUT-based path
        for i in 0..=255u8 {
            let from_scalar = tf.to_linear(i as f32 / 255.0);
            // The LUT gives us the same thing the linear-srgb crate computes
            let mut f32_buf = [0.0f32];
            crate::color::srgb_u8_to_linear_f32(&[i], &mut f32_buf, 1, false);

            let diff = (from_scalar - f32_buf[0]).abs();
            assert!(
                diff < 1e-5,
                "sRGB scalar vs LUT mismatch at {}: scalar={}, lut={}",
                i,
                from_scalar,
                f32_buf[0]
            );
        }
    }

    #[test]
    fn no_transfer_identity() {
        let tf = NoTransfer;
        assert!(tf.is_identity());
        assert_eq!(tf.to_linear(0.5), 0.5);
        assert_eq!(tf.from_linear(0.5), 0.5);
    }

    #[test]
    fn srgb_not_identity() {
        let tf = Srgb;
        assert!(!tf.is_identity());
        // sRGB mid-gray (0.5 encoded) should be ~0.214 linear
        let linear = tf.to_linear(0.5);
        assert!(
            (linear - 0.214).abs() < 0.01,
            "sRGB 0.5 → linear = {} (expected ~0.214)",
            linear
        );
    }

    #[test]
    fn srgb_u8_to_f32_with_alpha() {
        let tf = Srgb;
        tf.build_luts();

        // RGBA pixel: [128, 64, 32, 200]
        let src = [128u8, 64, 32, 200];
        let mut dst = [0.0f32; 4];

        tf.u8_to_linear_f32(&src, &mut dst, &(), 4, true, false);

        // RGB should be linearized, alpha should be v/255
        assert!(dst[0] > 0.2 && dst[0] < 0.3, "R linear: {}", dst[0]);
        assert!((dst[3] - 200.0 / 255.0).abs() < 0.01, "A: {}", dst[3]);
    }

    #[test]
    fn srgb_u8_premul_unpremul_roundtrip() {
        let tf = Srgb;
        tf.build_luts();

        let src = [128u8, 64, 32, 200];
        let mut f32_buf = [0.0f32; 4];
        let mut out = [0u8; 4];

        // Encode → premul linear
        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 4, true, true);
        // Premul linear → decode (with unpremul)
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 4, true, true);

        for i in 0..4 {
            let diff = (src[i] as i16 - out[i] as i16).unsigned_abs();
            assert!(
                diff <= 1,
                "Premul roundtrip off by {} at channel {}: {} vs {}",
                diff,
                i,
                src[i],
                out[i]
            );
        }
    }

    #[test]
    fn no_alpha_3ch_roundtrip() {
        let tf = Srgb;
        tf.build_luts();

        let src = [128u8, 64, 32, 200, 100, 50]; // 2 RGB pixels
        let mut f32_buf = [0.0f32; 6];
        let mut out = [0u8; 6];

        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 3, false, false);
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 3, false, false);

        for i in 0..6 {
            let diff = (src[i] as i16 - out[i] as i16).unsigned_abs();
            assert!(
                diff <= 1,
                "3ch roundtrip off by {} at {}: {} vs {}",
                diff,
                i,
                src[i],
                out[i]
            );
        }
    }

    // === BT.709 tests ===

    #[test]
    fn bt709_roundtrip_u8() {
        let tf = Bt709;
        tf.build_luts();
        let src: Vec<u8> = (0..=255).collect();
        let mut f32_buf = vec![0.0f32; 256];
        let mut out = vec![0u8; 256];

        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 1, false, false);
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 1, false, false);

        for i in 0..256 {
            let diff = (src[i] as i16 - out[i] as i16).unsigned_abs();
            assert!(diff <= 1, "BT.709 roundtrip off by {} at {}", diff, i);
        }
    }

    #[test]
    fn bt709_monotonic() {
        let tf = Bt709;
        let mut prev = 0.0f32;
        for i in 0..=255u8 {
            let linear = tf.to_linear(i as f32 / 255.0);
            assert!(
                linear >= prev,
                "BT.709 to_linear not monotonic at {}: {} < {}",
                i,
                linear,
                prev
            );
            prev = linear;
        }
    }

    #[test]
    fn bt709_endpoints() {
        let tf = Bt709;
        assert!((tf.to_linear(0.0)).abs() < 1e-7);
        assert!((tf.to_linear(1.0) - 1.0).abs() < 1e-5);
        assert!((tf.from_linear(0.0)).abs() < 1e-7);
        assert!((tf.from_linear(1.0) - 1.0).abs() < 1e-5);
    }

    // === PQ tests ===

    #[test]
    fn pq_roundtrip_u8() {
        let tf = Pq;
        tf.build_luts();
        let src: Vec<u8> = (0..=255).collect();
        let mut f32_buf = vec![0.0f32; 256];
        let mut out = vec![0u8; 256];

        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 1, false, false);
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 1, false, false);

        for i in 0..256 {
            let diff = (src[i] as i16 - out[i] as i16).unsigned_abs();
            assert!(diff <= 1, "PQ roundtrip off by {} at {}", diff, i);
        }
    }

    #[test]
    fn pq_monotonic() {
        let tf = Pq;
        let mut prev = 0.0f32;
        for i in 0..=255u8 {
            let linear = tf.to_linear(i as f32 / 255.0);
            assert!(
                linear >= prev,
                "PQ to_linear not monotonic at {}: {} < {}",
                i,
                linear,
                prev
            );
            prev = linear;
        }
    }

    #[test]
    fn pq_endpoints() {
        let tf = Pq;
        assert!((tf.to_linear(0.0)).abs() < 1e-7);
        assert!((tf.to_linear(1.0) - 1.0).abs() < 1e-4);
        assert!((tf.from_linear(0.0)).abs() < 1e-7);
        assert!((tf.from_linear(1.0) - 1.0).abs() < 1e-4);
    }

    // === HLG tests ===

    #[test]
    fn hlg_roundtrip_u8() {
        let tf = Hlg;
        tf.build_luts();
        let src: Vec<u8> = (0..=255).collect();
        let mut f32_buf = vec![0.0f32; 256];
        let mut out = vec![0u8; 256];

        tf.u8_to_linear_f32(&src, &mut f32_buf, &(), 1, false, false);
        tf.linear_f32_to_u8(&f32_buf, &mut out, &(), 1, false, false);

        for i in 0..256 {
            let diff = (src[i] as i16 - out[i] as i16).unsigned_abs();
            assert!(diff <= 1, "HLG roundtrip off by {} at {}", diff, i);
        }
    }

    #[test]
    fn hlg_monotonic() {
        let tf = Hlg;
        let mut prev = 0.0f32;
        for i in 0..=255u8 {
            let linear = tf.to_linear(i as f32 / 255.0);
            assert!(
                linear >= prev,
                "HLG to_linear not monotonic at {}: {} < {}",
                i,
                linear,
                prev
            );
            prev = linear;
        }
    }

    #[test]
    fn hlg_endpoints() {
        let tf = Hlg;
        assert!((tf.to_linear(0.0)).abs() < 1e-7);
        // HLG OETF inverse at 1.0 should give ~1/3 (since HLG maps [0,1/3] scene linear)
        // Actually at signal=1.0, scene linear = (exp((1.0 - C)/A) + B) / 12
        let at_one = tf.to_linear(1.0);
        assert!(at_one > 0.0, "HLG(1.0) should be positive: {}", at_one);
        // And from_linear should round-trip
        let back = tf.from_linear(at_one);
        assert!(
            (back - 1.0).abs() < 1e-5,
            "HLG roundtrip at 1.0: {} -> {} -> {}",
            1.0,
            at_one,
            back
        );
    }

    // === CICP constructor tests ===

    #[test]
    fn cicp_transfer_known_codes() {
        use zenpixels::{HlgMode, Transfer};
        assert_eq!(Transfer::from_cicp(1), Some(Transfer::Bt709));
        // TC=6 (SMPTE 170M / BT.601) has its own lossless variant in zenpixels 0.5
        // while evaluating the exact same curve as BT.709.
        assert_eq!(Transfer::from_cicp(6), Some(Transfer::Bt601));
        assert!(Transfer::Bt601.is_bt709_curve());
        assert_eq!(Transfer::from_cicp(8), Some(Transfer::Linear));
        assert_eq!(Transfer::from_cicp(13), Some(Transfer::Srgb));
        assert_eq!(Transfer::from_cicp(16), Some(Transfer::Pq));
        assert_eq!(Transfer::from_cicp(18), Some(Transfer::Hlg(HlgMode::Scene)));
    }

    #[test]
    fn cicp_transfer_unknown_codes() {
        use zenpixels::Transfer;
        assert_eq!(Transfer::from_cicp(0), None);
        assert_eq!(Transfer::from_cicp(2), None);
        assert_eq!(Transfer::from_cicp(255), None);
    }
}
