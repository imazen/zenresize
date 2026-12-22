//! Pixel format descriptors, element types, and color space configuration.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use zenpixels::{
    AlphaMode, ChannelOrder, ColorError, ColorSpace, HlgMode, PixelFormat, SampleType, SignalRange,
    Transfer,
};

/// Whether `format` carries an active alpha channel (`Straight`, `Premultiplied`, or `Opaque`).
///
/// Returns `false` for formats without alpha (`AlphaMode::None`) and padding formats
/// such as `RGBX8` / `BGRX8` (`AlphaMode::Undefined`).
#[inline]
pub(crate) const fn format_has_alpha(format: &PixelFormat) -> bool {
    format.has_alpha() || matches!(format.alpha(), AlphaMode::Opaque)
}

/// Extract the transfer curve carried by `format`'s color space.
///
/// Linear-only spaces (`Xyz`), ink spaces (`Cmyk`), and numeric (`Untagged`)
/// payloads return [`Transfer::Linear`] (identity). Unsupported spaces (`Icc`,
/// `Oklab`, `Perceptual`) return [`Transfer::Unknown`].
#[inline]
pub(crate) const fn format_transfer(format: &PixelFormat) -> Transfer {
    if let Some(tf) = format.transfer() {
        tf
    } else {
        match *format.color() {
            ColorSpace::Xyz { .. } | ColorSpace::Cmyk { .. } | ColorSpace::Untagged { .. } => {
                Transfer::Linear
            }
            _ => Transfer::Unknown,
        }
    }
}

/// Whether `zenresize` has a transfer curve implementation for `tf`.
#[inline]
pub(crate) const fn is_supported_transfer(tf: Transfer) -> bool {
    matches!(
        tf,
        Transfer::Linear | Transfer::Srgb | Transfer::Pq | Transfer::Hlg(HlgMode::Scene)
    ) || tf.is_bt709_curve()
}

fn validate_pixel_format(format: &PixelFormat) -> Result<(), &'static str> {
    if let Err(err) = format.validate() {
        return Err(match err.error() {
            ColorError::AlphaLayoutMismatch => {
                "invalid pixel format: alpha mode does not match channel order"
            }
            ColorError::ColorLayoutMismatch => {
                "invalid pixel format: color space does not match channel order or sample type"
            }
            ColorError::NarrowRangeRequiresInteger => {
                "narrow signal range is not supported; expand to full range first"
            }
            ColorError::HlgDisplayRequiresBt2020Full => {
                "invalid pixel format: HLG display rendering requires BT.2020 primaries and full range"
            }
            ColorError::InvalidIccProfile => "invalid pixel format: malformed ICC profile",
            ColorError::Layout(_) => "invalid pixel format: invalid sample layout",
            _ => "invalid pixel format",
        });
    }
    if !format.layout().packing().is_full() {
        return Err("bit-packed sample layouts are not supported; unpack to full samples first");
    }
    match format.layout().sample() {
        SampleType::U8 | SampleType::U16 | SampleType::F32 => {}
        SampleType::F16 => {
            return Err("F16 sample type is not supported; convert to F32 first");
        }
        _ => {
            return Err("unsupported sample type; only U8, U16, and F32 are supported");
        }
    }
    let supported_order = matches!(
        format.layout().order(),
        ChannelOrder::Gray
            | ChannelOrder::GrayAlpha
            | ChannelOrder::Rgb
            | ChannelOrder::Bgr
            | ChannelOrder::Rgba
            | ChannelOrder::Bgra
            | ChannelOrder::Rgbx
            | ChannelOrder::Bgrx
            | ChannelOrder::Cmyk
            | ChannelOrder::CmykInverted
            | ChannelOrder::Xyz
            | ChannelOrder::XyzA
            | ChannelOrder::Generic(1 | 3 | 4)
    );
    if !supported_order {
        return Err("unsupported channel order; convert to a supported layout first");
    }
    match &format.color() {
        ColorSpace::Rgb {
            transfer, range, ..
        }
        | ColorSpace::RgbCustom {
            transfer, range, ..
        }
        | ColorSpace::Gray {
            transfer, range, ..
        } => {
            if *range == SignalRange::Narrow {
                return Err("narrow signal range is not supported; expand to full range first");
            }
            if *transfer == Transfer::Unknown {
                return Err(
                    "unknown transfer function; specify Srgb, Linear, Bt709, Pq, or Hlg(HlgMode::Scene)",
                );
            }
            if !is_supported_transfer(*transfer) {
                return Err(
                    "unsupported transfer function; convert to Linear, Srgb, Bt709, Pq, or Hlg(HlgMode::Scene) first",
                );
            }
        }
        ColorSpace::Xyz { .. } | ColorSpace::Cmyk { .. } | ColorSpace::Untagged { .. } => {}
        ColorSpace::Icc { .. } => {
            return Err(
                "ICC color spaces are not supported directly; convert to a parametric color space first",
            );
        }
        _ => {
            return Err("unsupported color space; convert to a supported color space first");
        }
    }
    Ok(())
}

// =============================================================================
// Element trait
// =============================================================================

/// Pixel element type.
///
/// Implemented for `u8`, `u16`, and `f32`. Determines the memory layout of
/// input and output pixel data. The resize pipeline converts elements to a
/// working type internally — see the `WorkingType` trait.
#[deprecated(
    since = "0.4.1",
    note = "internal trait scheduled to become crate-private in 0.5.0; use typed Resizer / StreamingResize methods or ConvertedResize instead"
)]
pub trait Element: Copy + Default + Send + Sync + 'static {
    /// Allocate a zeroed output buffer of the given length.
    fn alloc_output(len: usize) -> Vec<Self>;
}

#[allow(deprecated)]
impl Element for u8 {
    #[inline]
    fn alloc_output(len: usize) -> Vec<Self> {
        crate::proven::alloc_output::<u8>(len)
    }
}

#[allow(deprecated)]
impl Element for u16 {
    #[inline]
    fn alloc_output(len: usize) -> Vec<Self> {
        vec![0u16; len]
    }
}

#[allow(deprecated)]
impl Element for f32 {
    #[inline]
    fn alloc_output(len: usize) -> Vec<Self> {
        vec![0.0f32; len]
    }
}

// =============================================================================
// LobeRatio
// =============================================================================

/// Negative-lobe ratio control for resampling weights.
///
/// Controls the balance between positive and negative resampling weights.
/// The ratio `r = |negative_sum| / positive_sum` determines overshoot
/// and ringing behavior. Higher ratios produce sharper edges but more
/// ringing artifacts; lower ratios produce smoother output.
///
/// # Weight profiles at different ratios (Lanczos, natural ≈ 0.067)
///
/// ```text
///    ratio=0.0 (flatten)     ratio=0.067 (natural)    ratio=0.15 (sharpen)
///
///  1.0 |    ****              1.0 |    ***              1.2 |    **
///      |   *    *                 |   *   *                 |   *  *
///  0.5 |  *      *            0.5 |  *     *            0.6 |  *    *
///      | *        *               | *       *               | *      *
///  0.0 +*----------*--        0.0 +*----*----*--         0.0 +*--*----*--*
///      |                          |     *    *               |    *    *
///      |                     -0.1 |                    -0.2  |    *    *
/// ```
///
/// # Natural ratios for common filters
///
/// | Filter       | Natural |   | Filter       | Natural |
/// |--------------|---------|---|--------------|---------|
/// | Box          |  0.000  |   | Mitchell     |  0.013  |
/// | Triangle     |  0.000  |   | CatmullRom   |  0.065  |
/// | Hermite      |  0.000  |   | Lanczos      |  0.067  |
/// | CubicBSpline |  0.000  |   | Lanczos2     |  0.043  |
/// | Robidoux     |  0.009  |   | RobidouxSharp|  0.033  |
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub enum LobeRatio {
    /// Use the filter's natural negative-lobe ratio (default).
    #[default]
    Natural,

    /// Set the exact target ratio (bidirectional).
    ///
    /// - `0.0` — flatten: zero all negative lobes (maximum smoothness)
    /// - Below natural — reduce negative lobes (softer)
    /// - Above natural — amplify negative lobes (sharper, more ringing)
    ///
    /// Range: `0.0` to `< 1.0`. Typical values: `0.0`–`0.5`.
    Exact(f32),

    /// Imageflow-compatible sharpening (amplify only, percentage 0–100).
    ///
    /// Sets an absolute target ratio of `pct / 100`. If the filter's
    /// natural ratio already meets or exceeds this target, it's a no-op.
    /// Can only amplify negative lobes, never reduce them.
    ///
    /// Matches imageflow's `f.sharpen` / `sharpen_percent_goal` exactly
    /// (see `imageflow_core/src/graphics/weights.rs:648-650`):
    /// ```text
    /// desired = min(1.0, max(natural_ratio, goal / 100))
    /// // applied only when desired > natural_ratio
    /// ```
    ///
    /// Examples with Lanczos (natural ≈ 6.7%):
    /// - `SharpenPercent(5.0)` — no-op (5% < 6.7% natural)
    /// - `SharpenPercent(15.0)` — amplifies to 15%
    /// - `SharpenPercent(50.0)` — amplifies to 50% (aggressive)
    ///
    /// Use [`Exact`](Self::Exact) for bidirectional control (can also
    /// reduce or flatten).
    SharpenPercent(f32),
}

// =============================================================================
// SourceRegion
// =============================================================================

/// Region of the source image to use for resizing.
///
/// When set on a [`ResizeConfig`], only the specified rectangle is read from the
/// input. The streaming API still accepts full-width input rows; the resizer
/// extracts the region internally. Rows outside the vertical range are skipped.
///
/// # Example
///
/// ```
/// use zenresize::SourceRegion;
///
/// // Extract a 400×300 region starting at (100, 50)
/// let region = SourceRegion { x: 100, y: 50, width: 400, height: 300 };
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRegion {
    /// Left edge in pixels.
    pub x: u32,
    /// Top edge in pixels.
    pub y: u32,
    /// Width of the region in pixels.
    pub width: u32,
    /// Height of the region in pixels.
    pub height: u32,
}

// =============================================================================
// Padding
// =============================================================================

/// Padding to add around the resized output.
///
/// The final output dimensions become:
/// - width: `left + out_width + right`
/// - height: `top + out_height + bottom`
///
/// Padding pixels are filled with [`color`](Self::color). Works with all pixel
/// formats (u8, u16, f32) and all channel counts.
///
/// # Example
///
/// ```
/// use zenresize::Padding;
///
/// // 10px black border on all sides
/// let pad = Padding::uniform(10).with_color([0.0, 0.0, 0.0, 1.0]);
///
/// // Asymmetric letterboxing
/// let pad = Padding { top: 40, bottom: 40, left: 0, right: 0, color: [0.0; 4] };
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Padding {
    /// Rows of padding above the content.
    pub top: u32,
    /// Rows of padding below the content.
    pub bottom: u32,
    /// Columns of padding left of the content.
    pub left: u32,
    /// Columns of padding right of the content.
    pub right: u32,
    /// Padding color per channel, 0.0–1.0 in the output's color space.
    ///
    /// For sRGB u8 output, 0.5 → 128. For linear f32, 0.5 → 0.5.
    /// Only the first `channels` values are used.
    pub color: [f32; 4],
}

impl Default for Padding {
    fn default() -> Self {
        Self {
            top: 0,
            bottom: 0,
            left: 0,
            right: 0,
            color: [0.0; 4],
        }
    }
}

impl Padding {
    /// Create uniform padding on all sides.
    pub fn uniform(px: u32) -> Self {
        Self {
            top: px,
            bottom: px,
            left: px,
            right: px,
            color: [0.0; 4],
        }
    }

    /// Set the padding color.
    pub fn with_color(mut self, color: [f32; 4]) -> Self {
        self.color = color;
        self
    }

    /// Whether all padding values are zero.
    pub fn is_empty(&self) -> bool {
        self.top == 0 && self.bottom == 0 && self.left == 0 && self.right == 0
    }
}

// =============================================================================
// ResizeConfig
// =============================================================================

/// Error returned by the fallible resizer constructors
/// ([`Resizer::try_new`](crate::Resizer::try_new) /
/// [`StreamingResize::try_new`](crate::StreamingResize::try_new)) when a
/// configuration fails [`ResizeConfig::validate`].
///
/// Wraps the validation message. The infallible `new` constructors panic on
/// the same conditions; prefer `try_new` when dimensions come from untrusted
/// input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigError(pub &'static str);

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ConfigError {}

/// Resize configuration built with [`ResizeConfigBuilder`].
///
/// Use [`ResizeConfig::builder()`] to create one.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ResizeConfig {
    /// Filter to use for resampling.
    pub filter: crate::filter::Filter,
    /// Optional override filter for upscaling. When `None`, the `filter` field
    /// is used for both up and down. When `Some`, this filter is used when
    /// the output dimension exceeds the input dimension on a given axis.
    pub up_filter: Option<crate::filter::Filter>,
    /// Input image width in pixels.
    pub in_width: u32,
    /// Input image height in pixels.
    pub in_height: u32,
    /// Output image width in pixels.
    pub out_width: u32,
    /// Output image height in pixels.
    pub out_height: u32,
    /// Input pixel format.
    pub input: PixelFormat,
    /// Output pixel format.
    pub output: PixelFormat,
    /// Post-resize unsharp mask amount (0.0 = none).
    ///
    /// Runs a separate unsharp-mask pass over the output.
    /// Consider [`resize_sharpen`](ResizeConfigBuilder::resize_sharpen)
    /// for zero-cost sharpening during resampling.
    pub post_sharpen: f32,
    /// Post-resize Gaussian blur sigma (0.0 = none).
    ///
    /// Runs a separate all-positive Gaussian convolution pass.
    /// Not equivalent to [`kernel_width_scale`](ResizeConfigBuilder::kernel_width_scale),
    /// which stretches the resampling kernel including its negative lobes.
    pub post_blur_sigma: f32,
    /// Kernel width scale factor (`None` = use preset default).
    ///
    /// Multiplied with the filter preset's built-in blur. `> 1.0` widens the
    /// kernel (softer), `< 1.0` narrows it (sharper, more aliasing risk).
    /// Zero cost — applied during weight computation.
    pub kernel_width_scale: Option<f64>,
    /// Negative-lobe ratio control. See [`LobeRatio`] for details.
    ///
    /// Zero cost — applied during weight computation.
    pub lobe_ratio: LobeRatio,
    /// Whether to resize in linear light (true) or sRGB gamma space (false).
    ///
    /// Linear light (default) converts sRGB u8 to linear f32 before resampling.
    /// Produces correct results on gradients and avoids darkening halos.
    ///
    /// sRGB mode resamples directly in gamma space. Faster (i16 integer path
    /// for 4-channel u8), but slightly incorrect on gradients.
    pub linear: bool,
    /// Input row stride in elements (0 = tightly packed, i.e., width * channels).
    pub in_stride: usize,
    /// Output row stride in elements (0 = tightly packed).
    pub out_stride: usize,
    /// Source region to crop from input before resizing.
    ///
    /// When set, only the specified rectangle of the input is used.
    /// The streaming API still accepts full-width rows and extracts the
    /// region internally. Rows outside the vertical range are skipped.
    pub source_region: Option<SourceRegion>,
    /// Padding to add around the resized output.
    ///
    /// When set, the output is padded with the specified color on all sides.
    /// The total output dimensions become `(left + out_width + right)` by
    /// `(top + out_height + bottom)`.
    pub padding: Option<Padding>,
    /// Maximum total output pixels (`out_width * out_height`) accepted by
    /// [`validate`](Self::validate), bounding the output-buffer allocation
    /// when target dimensions come from untrusted input.
    ///
    /// The weight-table cap in `validate` binds *downscales* (large tap
    /// counts) but **not upscales** — an upscale uses a small fixed tap
    /// count, so a tiny header advertising huge target dimensions could still
    /// force a multi-gigabyte `vec![0; out_w * out_h * channels]`. This cap
    /// closes that gap.
    ///
    /// The cap applies both to `out_width * out_height` and to the full
    /// padded canvas (`total_output_width * total_output_height`), so
    /// [`Padding`] cannot inflate the allocation past it. Independently of
    /// the cap, `validate` rejects any canvas whose byte size would not fit
    /// `usize` on the current target (relevant on 32-bit / wasm32).
    ///
    /// Defaults to `Some(120_000_000)` (120 MP — admits 108 MP phone photos).
    /// Set to `None` to disable the cap (not recommended for untrusted dims).
    pub max_output_pixels: Option<u64>,
}

impl ResizeConfig {
    /// Create a builder for `ResizeConfig`.
    pub fn builder(
        in_width: u32,
        in_height: u32,
        out_width: u32,
        out_height: u32,
    ) -> ResizeConfigBuilder {
        ResizeConfigBuilder::new(in_width, in_height, out_width, out_height)
    }

    /// Validate the configuration.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.in_width == 0 || self.in_height == 0 {
            return Err("input dimensions must be positive");
        }
        if self.out_width == 0 || self.out_height == 0 {
            return Err("output dimensions must be positive");
        }

        // Bound the resulting weight-table size.
        //
        // The weight-table allocation is `out_size * max_taps` per axis, where
        // `max_taps ≈ 2 * window * in_size / out_size + 2` for downscales.
        // Adversarial inputs (e.g., `in_width = u32::MAX`, `out_width = 1`)
        // would request tens of GB from a tiny container header.
        //
        // We cap the total weight-table elements per axis at
        // MAX_WEIGHT_TABLE_ELEMENTS (~256 MB at f32). For `out_size = 1` this
        // means `max_taps` can be up to ~64M, but `max_taps` itself never
        // exceeds `2 * MAX_FILTER_WINDOW * in_size + 2`, which for
        // `in_size = u32::MAX` is `~2^36` — well beyond the cap. So the
        // element-count cap is the binding constraint.
        //
        // The largest legitimate filter window in this crate is `Ginseng` at
        // 6.0 input pixels (half-width); we use 8.0 as an upper bound.
        const MAX_WEIGHT_TABLE_ELEMENTS: u64 = 64 * 1024 * 1024; // ~256 MB at f32
        const MAX_FILTER_WINDOW: u64 = 8;

        let estimate_axis = |in_size: u32, out_size: u32| -> Result<u64, &'static str> {
            let in_size = in_size as u64;
            let out_size = out_size as u64;
            // max_taps ≈ 2 * window * ceil(in_size / out_size) + 2 (downscale)
            //          ≈ 2 * window + 2                            (upscale, taps fixed)
            let downscale = in_size.div_ceil(out_size).max(1);
            let scale_for_window = MAX_FILTER_WINDOW.saturating_mul(2);
            let max_taps_estimate = scale_for_window
                .checked_mul(downscale)
                .and_then(|v| v.checked_add(2))
                .ok_or("weight table size overflows u64")?;
            let elements = out_size
                .checked_mul(max_taps_estimate)
                .ok_or("weight table size overflows u64")?;
            if elements > MAX_WEIGHT_TABLE_ELEMENTS {
                return Err("weight table size exceeds memory cap (~256 MB)");
            }
            Ok(elements)
        };

        let h_axis = estimate_axis(self.in_width, self.out_width)?;
        let v_axis = estimate_axis(self.in_height, self.out_height)?;
        if h_axis
            .checked_add(v_axis)
            .is_none_or(|sum| sum > MAX_WEIGHT_TABLE_ELEMENTS)
        {
            return Err("combined weight table size exceeds memory cap");
        }

        // Bound the OUTPUT-buffer allocation. The weight-table cap above binds
        // downscales (large taps) but NOT upscales (fixed small taps), so a
        // tiny header advertising huge target dimensions could still force a
        // multi-gigabyte `vec![0; out_w * out_h * channels]`. Cap the total
        // output pixel count. `out_width`/`out_height` are `u32` (validated
        // `> 0` above); their product fits in `u64` (`u32::MAX² < u64::MAX`).
        if let Some(max) = self.max_output_pixels {
            let out_pixels = self.out_width as u64 * self.out_height as u64;
            if out_pixels > max {
                return Err("output pixel count exceeds max_output_pixels cap");
            }
        }

        // Reject non-finite (NaN / infinity) numeric configuration. These
        // values flow into weight calculations and would produce NaN-poisoned
        // weight tables, all-zero outputs, or infinite loops in normalization.
        // Zero post_sharpen / post_blur_sigma is allowed (means "no-op").
        if !self.post_sharpen.is_finite() || self.post_sharpen < 0.0 {
            return Err("post_sharpen must be finite and non-negative");
        }
        if !self.post_blur_sigma.is_finite() || self.post_blur_sigma < 0.0 {
            return Err("post_blur_sigma must be finite and non-negative");
        }
        if let Some(scale) = self.kernel_width_scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err("kernel_width_scale must be finite and positive");
        }
        match self.lobe_ratio {
            LobeRatio::Natural => {}
            LobeRatio::Exact(r) => {
                if !r.is_finite() || !(0.0..1.0).contains(&r) {
                    return Err("lobe_ratio Exact value must be finite and in [0.0, 1.0)");
                }
            }
            LobeRatio::SharpenPercent(p) => {
                if !p.is_finite() || !(0.0..=100.0).contains(&p) {
                    return Err("lobe_ratio SharpenPercent must be finite and in [0.0, 100.0]");
                }
            }
        }
        // Validate input and output pixel formats
        validate_pixel_format(&self.input)?;
        validate_pixel_format(&self.output)?;
        // Channel count must match between input and output
        if self.input.layout().channels() != self.output.layout().channels() {
            return Err("input and output must have the same number of channels");
        }
        // Validate source region
        if let Some(ref r) = self.source_region {
            if r.width == 0 || r.height == 0 {
                return Err("source region dimensions must be positive");
            }
            if r.x
                .checked_add(r.width)
                .is_none_or(|end| end > self.in_width)
            {
                return Err("source region exceeds input width");
            }
            if r.y
                .checked_add(r.height)
                .is_none_or(|end| end > self.in_height)
            {
                return Err("source region exceeds input height");
            }
        }
        // Validate padding
        if let Some(ref p) = self.padding {
            if p.left
                .checked_add(self.out_width)
                .and_then(|v| v.checked_add(p.right))
                .is_none()
            {
                return Err("padded output width overflows u32");
            }
            if p.top
                .checked_add(self.out_height)
                .and_then(|v| v.checked_add(p.bottom))
                .is_none()
            {
                return Err("padded output height overflows u32");
            }
        }

        // Bound the TOTAL (padded) output canvas. The `max_output_pixels`
        // check above covers `out_width * out_height`, but `Padding` fields
        // are independent `u32`s, so a 1×1 resize padded to 2^31 × 2^31 would
        // pass it and then wrap `total_output_height * total_output_row_len`
        // (an unchecked `usize` multiply) — undersized allocation followed by
        // an out-of-bounds row copy. Even under the cap, on 32-bit targets
        // `pixels * channels * elem_size` can exceed `usize`. Compute in u64
        // with checked arithmetic and require the byte count to fit an
        // allocation on this target (`Vec` is limited to `isize::MAX` bytes).
        // Must run after the padding checks: `total_output_*` add unchecked.
        let total_pixels = self.total_output_width() as u64 * self.total_output_height() as u64;
        if let Some(max) = self.max_output_pixels
            && total_pixels > max
        {
            return Err("total padded output pixel count exceeds max_output_pixels cap");
        }
        let elem_size = self.output.layout().sample().byte_size() as u64;
        if total_pixels
            .checked_mul(self.output.layout().channels() as u64)
            .and_then(|v| v.checked_mul(elem_size))
            .is_none_or(|bytes| bytes > isize::MAX as u64)
        {
            return Err("total output buffer size overflows usize on this target");
        }
        Ok(())
    }

    /// Effective input row stride in elements.
    pub fn effective_in_stride(&self) -> usize {
        if self.in_stride == 0 {
            self.in_width as usize * self.input.layout().channels()
        } else {
            self.in_stride
        }
    }

    /// Effective output row stride in elements.
    pub fn effective_out_stride(&self) -> usize {
        if self.out_stride == 0 {
            self.out_width as usize * self.output.layout().channels()
        } else {
            self.out_stride
        }
    }

    /// Pixel-packed input row length (no padding).
    pub fn input_row_len(&self) -> usize {
        self.in_width as usize * self.input.layout().channels()
    }

    /// Pixel-packed output row length (no padding).
    pub fn output_row_len(&self) -> usize {
        self.out_width as usize * self.output.layout().channels()
    }

    /// Effective input width for the resize kernel (crop width if set, else full width).
    pub fn resize_in_width(&self) -> u32 {
        self.source_region
            .as_ref()
            .map_or(self.in_width, |r| r.width)
    }

    /// Effective input height for the resize kernel (crop height if set, else full height).
    pub fn resize_in_height(&self) -> u32 {
        self.source_region
            .as_ref()
            .map_or(self.in_height, |r| r.height)
    }

    /// Total output width including padding.
    pub fn total_output_width(&self) -> u32 {
        let base = self.out_width;
        self.padding
            .as_ref()
            .map_or(base, |p| p.left + base + p.right)
    }

    /// Total output height including padding.
    pub fn total_output_height(&self) -> u32 {
        let base = self.out_height;
        self.padding
            .as_ref()
            .map_or(base, |p| p.top + base + p.bottom)
    }

    /// Row length for the total output including padding.
    pub fn total_output_row_len(&self) -> usize {
        self.total_output_width() as usize * self.output.layout().channels()
    }

    /// Element count of the full padded output buffer
    /// (`total_output_height * total_output_row_len`), with a checked multiply.
    ///
    /// [`validate`](Self::validate) guarantees this fits `usize`; the checked
    /// multiply turns a violated invariant into a panic instead of a wrapped,
    /// undersized allocation (which would surface later as an out-of-bounds
    /// row copy on 32-bit targets).
    pub(crate) fn total_output_len(&self) -> usize {
        (self.total_output_height() as usize)
            .checked_mul(self.total_output_row_len())
            .expect("total output buffer size overflows usize; ResizeConfig::validate rejects this")
    }

    /// Whether linear-light processing is needed.
    ///
    /// True when `linear` is set and the input uses an integer type with
    /// a non-linear transfer function, and alpha is not premultiplied
    /// (linearizing premultiplied sRGB data is mathematically incorrect).
    pub fn needs_linearization(&self) -> bool {
        self.linear
            && self.input.layout().sample().is_integer()
            && format_transfer(&self.input) != Transfer::Linear
            && self.input.color().alpha() != AlphaMode::Premultiplied
    }

    /// Effective input transfer function after inference.
    ///
    /// Returns `Transfer::Linear` (identity) when no linearization
    /// should occur:
    /// - Premultiplied alpha → identity (linearizing premul sRGB is wrong)
    /// - Already linear transfer → identity
    /// - `linear=false` and u8 input → identity (gamma-space filtering)
    /// - f32 input with linear transfer → identity
    ///
    /// Otherwise returns the format's transfer function.
    pub fn effective_input_transfer(&self) -> Transfer {
        // Premultiplied sRGB data must not be linearized
        if self.input.color().alpha() == AlphaMode::Premultiplied {
            return Transfer::Linear;
        }
        let transfer = format_transfer(&self.input);
        // Already linear → identity
        if transfer == Transfer::Linear {
            return Transfer::Linear;
        }
        // For u8 sRGB: linear=false means gamma-space filtering (no linearization).
        // Non-standard transfers (PQ, HLG, Bt709) are always respected.
        if !self.linear
            && self.input.layout().sample() == SampleType::U8
            && transfer == Transfer::Srgb
        {
            return Transfer::Linear;
        }
        // Use the format's transfer
        transfer
    }

    /// Effective output transfer function after inference.
    ///
    /// Same logic as [`effective_input_transfer()`](Self::effective_input_transfer)
    /// but for the output format.
    pub fn effective_output_transfer(&self) -> Transfer {
        if self.output.color().alpha() == AlphaMode::Premultiplied {
            return Transfer::Linear;
        }
        let transfer = format_transfer(&self.output);
        if transfer == Transfer::Linear {
            return Transfer::Linear;
        }
        if !self.linear
            && self.output.layout().sample() == SampleType::U8
            && transfer == Transfer::Srgb
        {
            return Transfer::Linear;
        }
        transfer
    }

    /// Number of channels per pixel (from input format).
    #[inline]
    pub fn channels(&self) -> usize {
        self.input.layout().channels()
    }

    /// Whether the pipeline needs to premultiply alpha.
    #[inline]
    pub fn needs_premultiply(&self) -> bool {
        self.input.color().alpha() == AlphaMode::Straight
    }

    /// Input sample type.
    #[inline]
    #[doc(alias = "input_channel_type")]
    pub fn input_sample_type(&self) -> SampleType {
        self.input.layout().sample()
    }

    /// Output sample type.
    #[inline]
    #[doc(alias = "output_channel_type")]
    pub fn output_sample_type(&self) -> SampleType {
        self.output.layout().sample()
    }
}

/// Builder for [`ResizeConfig`].
///
/// # Example
/// ```
/// use zenresize::{ResizeConfig, Filter, PixelFormat};
///
/// let config = ResizeConfig::builder(1024, 768, 512, 384)
///     .filter(Filter::Lanczos)
///     .format(PixelFormat::RGBA8_SRGB)
///     .linear()
///     .build();
/// ```
pub struct ResizeConfigBuilder {
    in_width: u32,
    in_height: u32,
    out_width: u32,
    out_height: u32,
    filter: crate::filter::Filter,
    up_filter: Option<crate::filter::Filter>,
    input: PixelFormat,
    output: Option<PixelFormat>,
    post_sharpen: f32,
    post_blur_sigma: f32,
    kernel_width_scale: Option<f64>,
    lobe_ratio: LobeRatio,
    linear: bool,
    in_stride: usize,
    out_stride: usize,
    source_region: Option<SourceRegion>,
    padding: Option<Padding>,
    max_output_pixels: Option<u64>,
}

impl ResizeConfigBuilder {
    fn new(in_width: u32, in_height: u32, out_width: u32, out_height: u32) -> Self {
        Self {
            in_width,
            in_height,
            out_width,
            out_height,
            filter: crate::filter::Filter::default(),
            up_filter: None,
            input: PixelFormat::RGBA8_SRGB,
            output: None,
            post_sharpen: 0.0,
            post_blur_sigma: 0.0,
            kernel_width_scale: None,
            lobe_ratio: LobeRatio::Natural,
            linear: true,
            in_stride: 0,
            out_stride: 0,
            source_region: None,
            padding: None,
            max_output_pixels: Some(120_000_000),
        }
    }

    /// Set the resampling filter.
    pub fn filter(mut self, filter: crate::filter::Filter) -> Self {
        self.filter = filter;
        self
    }

    /// Set a separate filter for upscaling. By default, the main `filter`
    /// is used for both up and down operations.
    pub fn up_filter(mut self, filter: crate::filter::Filter) -> Self {
        self.up_filter = Some(filter);
        self
    }

    /// Set both input and output pixel format.
    pub fn format(mut self, format: impl Into<PixelFormat>) -> Self {
        let format = format.into();
        self.input = format.clone();
        self.output = Some(format);
        self
    }

    /// Set input pixel format.
    pub fn input(mut self, format: impl Into<PixelFormat>) -> Self {
        self.input = format.into();
        self
    }

    /// Set output pixel format.
    pub fn output(mut self, format: impl Into<PixelFormat>) -> Self {
        self.output = Some(format.into());
        self
    }

    /// Set post-resize unsharp mask amount (0.0 = none).
    ///
    /// Runs a separate pass after resampling. For zero-cost sharpening
    /// during resampling, use [`resize_sharpen`](Self::resize_sharpen).
    pub fn post_sharpen(mut self, amount: f32) -> Self {
        self.post_sharpen = amount;
        self
    }

    /// Deprecated alias for [`post_sharpen`](Self::post_sharpen).
    #[doc(hidden)]
    pub fn sharpen(mut self, amount: f32) -> Self {
        self.post_sharpen = amount;
        self
    }

    /// Set post-resize Gaussian blur sigma (0.0 = none).
    ///
    /// Runs a separate all-positive Gaussian convolution pass. Not equivalent
    /// to [`kernel_width_scale`](Self::kernel_width_scale) — Gaussian blur
    /// kills high frequencies more aggressively and has no negative lobes.
    pub fn post_blur(mut self, sigma: f32) -> Self {
        self.post_blur_sigma = sigma;
        self
    }

    /// Scale the resampling kernel width (zero cost, default 1.0).
    ///
    /// `> 1.0`: wider kernel, softer output. `< 1.0`: narrower, sharper.
    /// Multiplied with the filter preset's built-in blur value.
    /// Can be combined with [`lobe_ratio`](Self::lobe_ratio).
    pub fn kernel_width_scale(mut self, factor: f64) -> Self {
        self.kernel_width_scale = Some(factor);
        self
    }

    /// Set negative-lobe ratio control (zero cost).
    ///
    /// See [`LobeRatio`] for variants and documentation.
    /// Can be combined with [`kernel_width_scale`](Self::kernel_width_scale).
    pub fn lobe_ratio(mut self, ratio: LobeRatio) -> Self {
        self.lobe_ratio = ratio;
        self
    }

    /// Sharpen during resampling by amplifying negative lobes (zero cost).
    ///
    /// `pct` is a percentage (0–100). Sets an absolute target ratio of
    /// `pct / 100`. Only amplifies — values below the filter's natural
    /// negative-lobe ratio are no-ops. For example, Lanczos has a natural
    /// ratio of ~6.7%, so `resize_sharpen(5.0)` is a no-op but
    /// `resize_sharpen(15.0)` amplifies.
    ///
    /// Shorthand for `.lobe_ratio(LobeRatio::SharpenPercent(pct))`.
    /// See [`LobeRatio::SharpenPercent`] for details.
    pub fn resize_sharpen(mut self, pct: f32) -> Self {
        self.lobe_ratio = LobeRatio::SharpenPercent(pct);
        self
    }

    /// Set negative-lobe amplification as a percentage (imageflow compat).
    ///
    /// Alias for [`resize_sharpen`](Self::resize_sharpen).
    #[doc(hidden)]
    pub fn sharpen_percent(self, pct: f32) -> Self {
        self.resize_sharpen(pct)
    }

    /// Resize in linear light (correct, default).
    pub fn linear(mut self) -> Self {
        self.linear = true;
        self
    }

    /// Resize in sRGB space (fast, slight quality loss).
    pub fn srgb(mut self) -> Self {
        self.linear = false;
        self
    }

    /// Set input row stride in elements (default: tightly packed).
    pub fn in_stride(mut self, stride: usize) -> Self {
        self.in_stride = stride;
        self
    }

    /// Set output row stride in elements (default: tightly packed).
    pub fn out_stride(mut self, stride: usize) -> Self {
        self.out_stride = stride;
        self
    }

    /// Crop a region from the input before resizing.
    ///
    /// Only the specified rectangle of the input is used. The streaming API
    /// still accepts full-width rows; the resizer extracts the region internally.
    ///
    /// The resize kernel maps this region to the output dimensions.
    pub fn crop(mut self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.source_region = Some(SourceRegion {
            x,
            y,
            width,
            height,
        });
        self
    }

    /// Set the source region (alternative to [`crop`](Self::crop)).
    pub fn source_region(mut self, region: SourceRegion) -> Self {
        self.source_region = Some(region);
        self
    }

    /// Add padding around the resized output.
    ///
    /// The final output dimensions become `(left + out_width + right)` by
    /// `(top + out_height + bottom)`. Padding is filled with transparent black
    /// by default; use [`padding_color`](Self::padding_color) to change.
    pub fn padding(mut self, top: u32, right: u32, bottom: u32, left: u32) -> Self {
        let color = self.padding.as_ref().map_or([0.0; 4], |p| p.color);
        self.padding = Some(Padding {
            top,
            bottom,
            left,
            right,
            color,
        });
        self
    }

    /// Add uniform padding on all sides.
    pub fn padding_uniform(self, px: u32) -> Self {
        self.padding(px, px, px, px)
    }

    /// Set the padding color (0.0–1.0 per channel in the output's color space).
    ///
    /// Must be called after [`padding`](Self::padding) or [`padding_uniform`](Self::padding_uniform).
    pub fn padding_color(mut self, color: [f32; 4]) -> Self {
        if let Some(ref mut p) = self.padding {
            p.color = color;
        } else {
            self.padding = Some(Padding {
                top: 0,
                bottom: 0,
                left: 0,
                right: 0,
                color,
            });
        }
        self
    }

    /// Set a [`Padding`] struct directly.
    pub fn with_padding(mut self, padding: Padding) -> Self {
        self.padding = Some(padding);
        self
    }

    /// Set output dimensions by fitting the input into a target box.
    ///
    /// Shorthand that calls [`fit_dims`](crate::fit_dims) and sets
    /// `out_width`/`out_height`. See [`FitMode`](crate::FitMode) for
    /// mode semantics.
    ///
    /// For [`FitMode::Cover`](crate::FitMode::Cover), this ALSO sets a center-anchored source
    /// region crop (via [`fit_cover_source_crop`](crate::fit_cover_source_crop))
    /// so the final output is `(max_w, max_h)` exactly — imageflow-style
    /// "fit=crop" behavior. Any previously-configured `source_region` is
    /// overwritten. Use [`fit_dims`](crate::fit_dims) directly if you want
    /// raw dimensions without the crop.
    ///
    /// # Example
    ///
    /// ```
    /// use zenresize::{FitMode, PixelFormat, ResizeConfig};
    ///
    /// // 1600x900 source, fit into 800x600 letterbox (450 tall, no crop).
    /// let cfg = ResizeConfig::builder(1600, 900, 0, 0)
    ///     .format(PixelFormat::RGBA8_SRGB)
    ///     .fit(FitMode::Fit, 800, 600)
    ///     .build();
    /// assert_eq!((cfg.out_width, cfg.out_height), (800, 450));
    /// ```
    pub fn fit(mut self, mode: crate::fit::FitMode, max_w: u32, max_h: u32) -> Self {
        if matches!(mode, crate::fit::FitMode::Cover) {
            let (cx, cy, cw, ch) =
                crate::fit::fit_cover_source_crop(self.in_width, self.in_height, max_w, max_h);
            if cw > 0 && ch > 0 {
                self.source_region = Some(SourceRegion {
                    x: cx,
                    y: cy,
                    width: cw,
                    height: ch,
                });
                self.out_width = max_w;
                self.out_height = max_h;
                return self;
            }
        }
        let (w, h) = crate::fit::fit_dims(self.in_width, self.in_height, max_w, max_h, mode);
        self.out_width = w;
        self.out_height = h;
        self
    }

    /// Set the maximum total output pixels (`out_width * out_height`) accepted
    /// by [`ResizeConfig::validate`].
    ///
    /// Defaults to `Some(120_000_000)` (120 MP). Pass `None` to disable the
    /// cap — not recommended when target dimensions come from untrusted input,
    /// since an upscale's output buffer would otherwise be unbounded.
    pub fn max_output_pixels(mut self, max: Option<u64>) -> Self {
        self.max_output_pixels = max;
        self
    }

    /// Build the configuration.
    pub fn build(self) -> ResizeConfig {
        let output = self.output.unwrap_or_else(|| self.input.clone());
        ResizeConfig {
            filter: self.filter,
            up_filter: self.up_filter,
            in_width: self.in_width,
            in_height: self.in_height,
            out_width: self.out_width,
            out_height: self.out_height,
            input: self.input,
            output,
            post_sharpen: self.post_sharpen,
            post_blur_sigma: self.post_blur_sigma,
            kernel_width_scale: self.kernel_width_scale,
            lobe_ratio: self.lobe_ratio,
            linear: self.linear,
            in_stride: self.in_stride,
            out_stride: self.out_stride,
            source_region: self.source_region,
            padding: self.padding,
            max_output_pixels: self.max_output_pixels,
        }
    }
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    fn base_config() -> ResizeConfig {
        ResizeConfig::builder(4, 4, 2, 2)
            .filter(crate::filter::Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .build()
    }

    #[test]
    fn default_output_pixel_cap_is_120mp() {
        assert_eq!(base_config().max_output_pixels, Some(120_000_000));
    }

    #[test]
    fn rejects_output_exceeding_pixel_cap() {
        // 12000x11000 = 132 MP output exceeds the default 120 MP cap. This is
        // an *upscale* (small fixed taps) so the weight-table cap does not
        // bind — only the output-pixel cap rejects it.
        let cfg = ResizeConfig::builder(100, 100, 12_000, 11_000).build();
        assert!(
            cfg.validate().is_err(),
            "output above max_output_pixels must be rejected"
        );
    }

    #[test]
    fn accepts_108mp_within_default_cap() {
        // 12000x9000 = 108 MP (common phone-photo size) must pass the cap.
        let cfg = ResizeConfig::builder(100, 100, 12_000, 9_000).build();
        assert!(cfg.validate().is_ok(), "108 MP output must be accepted");
    }

    #[test]
    fn output_pixel_cap_opt_out_with_none() {
        let cfg = ResizeConfig::builder(100, 100, 12_000, 11_000)
            .max_output_pixels(None)
            .build();
        assert!(
            cfg.validate().is_ok(),
            "disabling the cap must allow large upscales"
        );
    }

    // Regression for #10 (part 3): the output-pixel cap must cover the full
    // PADDED canvas, and the canvas byte size must fit `usize`. Before the
    // fix, `validate` capped only `out_width * out_height`, so padding could
    // inflate the canvas without bound and `total_output_height as usize *
    // total_output_row_len` wrapped (undersized allocation, then an
    // out-of-bounds row copy) — on 64-bit too, not just i686/wasm32.
    #[test]
    fn rejects_padded_canvas_exceeding_pixel_cap() {
        // Inner 1000x1000 = 1 MP is well under the cap; padding to a
        // 20000x20000 canvas (400 MP) must be rejected by the default cap.
        let cfg = ResizeConfig::builder(100, 100, 1000, 1000)
            .padding(9500, 9500, 9500, 9500)
            .build();
        assert_eq!(
            cfg.validate(),
            Err("total padded output pixel count exceeds max_output_pixels cap")
        );
    }

    #[test]
    fn accepts_padded_canvas_within_pixel_cap() {
        // 1000x1000 inner padded to 10000x10000 = 100 MP: under the cap.
        let cfg = ResizeConfig::builder(100, 100, 1000, 1000)
            .padding(4500, 4500, 4500, 4500)
            .build();
        assert_eq!(cfg.validate(), Ok(()));
    }

    #[test]
    fn rejects_padded_canvas_overflowing_usize_even_without_cap() {
        // 1x1 resize padded to (2^31 + 1)^2 pixels x 4 channels x 1 byte
        // ≈ 2^64 bytes: exceeds isize::MAX on every target. With the cap
        // disabled, only the usize-fit check can reject it.
        let cfg = ResizeConfig::builder(1, 1, 1, 1)
            .format(PixelFormat::RGBA8_SRGB)
            .padding(1 << 31, 0, 0, 1 << 31)
            .max_output_pixels(None)
            .build();
        assert_eq!(
            cfg.validate(),
            Err("total output buffer size overflows usize on this target")
        );
    }

    #[test]
    fn padded_canvas_len_is_checked_for_valid_config() {
        let cfg = ResizeConfig::builder(4, 4, 2, 2)
            .format(PixelFormat::RGBA8_SRGB)
            .padding(1, 2, 3, 4)
            .build();
        assert_eq!(cfg.validate(), Ok(()));
        // (2 + 4 + 2) wide x (1 + 2 + 3) tall x 4 channels
        assert_eq!(cfg.total_output_len(), 8 * 6 * 4);
    }

    #[test]
    fn rejects_extreme_downscale_ratio() {
        // Adversarial in_size = u32::MAX, out_size = 1 would allocate ~24 GB.
        let mut cfg = base_config();
        cfg.in_width = u32::MAX;
        cfg.in_height = 4;
        cfg.out_width = 1;
        cfg.out_height = 2;
        assert!(
            cfg.validate().is_err(),
            "extreme downscale must be rejected"
        );
    }

    #[test]
    fn rejects_extreme_downscale_height() {
        let mut cfg = base_config();
        cfg.in_width = 4;
        cfg.in_height = u32::MAX;
        cfg.out_width = 2;
        cfg.out_height = 1;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn accepts_realistic_large_downscale() {
        // 16k -> 64 px is a realistic thumbnail scenario, must succeed.
        let mut cfg = base_config();
        cfg.in_width = 16384;
        cfg.in_height = 16384;
        cfg.out_width = 64;
        cfg.out_height = 64;
        assert!(
            cfg.validate().is_ok(),
            "realistic downscale must succeed: {:?}",
            cfg.validate()
        );
    }

    #[test]
    fn rejects_nan_post_sharpen() {
        let mut cfg = base_config();
        cfg.post_sharpen = f32::NAN;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_inf_post_blur_sigma() {
        let mut cfg = base_config();
        cfg.post_blur_sigma = f32::INFINITY;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_negative_post_sharpen() {
        let mut cfg = base_config();
        cfg.post_sharpen = -1.0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_nan_kernel_width_scale() {
        let mut cfg = base_config();
        cfg.kernel_width_scale = Some(f64::NAN);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_zero_kernel_width_scale() {
        let mut cfg = base_config();
        cfg.kernel_width_scale = Some(0.0);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_inf_kernel_width_scale() {
        let mut cfg = base_config();
        cfg.kernel_width_scale = Some(f64::INFINITY);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_nan_lobe_ratio_exact() {
        let mut cfg = base_config();
        cfg.lobe_ratio = LobeRatio::Exact(f32::NAN);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_lobe_ratio_exact_one_or_more() {
        let mut cfg = base_config();
        cfg.lobe_ratio = LobeRatio::Exact(1.0);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_nan_sharpen_percent() {
        let mut cfg = base_config();
        cfg.lobe_ratio = LobeRatio::SharpenPercent(f32::NAN);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_inf_sharpen_percent() {
        let mut cfg = base_config();
        cfg.lobe_ratio = LobeRatio::SharpenPercent(f32::INFINITY);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn accepts_zero_post_sharpen() {
        let mut cfg = base_config();
        cfg.post_sharpen = 0.0;
        cfg.post_blur_sigma = 0.0;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn accepts_natural_lobe_ratio() {
        let mut cfg = base_config();
        cfg.lobe_ratio = LobeRatio::Natural;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validates_zenpixels_05_formats() {
        use zenpixels::SampleLayout;

        // Supported 0.5 formats
        for fmt in [
            PixelFormat::RGB8_SRGB,
            PixelFormat::RGBA8_SRGB,
            PixelFormat::RGBX8_SRGB,
            PixelFormat::BGR8_SRGB,
            PixelFormat::BGRA8_SRGB,
            PixelFormat::BGRX8_SRGB,
            PixelFormat::GRAY8_SRGB,
            PixelFormat::GRAYA8_SRGB,
            PixelFormat::RGB16_SRGB,
            PixelFormat::RGBA16_SRGB,
            PixelFormat::GRAY16_SRGB,
            PixelFormat::RGBF32_LINEAR,
            PixelFormat::RGBAF32_LINEAR,
            PixelFormat::GRAYF32_LINEAR,
            PixelFormat::RGB16_BT2100_PQ,
            PixelFormat::RGB16_BT2100_HLG_SCENE,
            PixelFormat::cmyk8(None).unwrap(),
            PixelFormat::RGBA8_SRGB
                .with_transfer(Transfer::Bt601)
                .unwrap(),
            PixelFormat::RGBA8_SRGB
                .with_alpha(AlphaMode::Opaque)
                .unwrap(),
        ] {
            let cfg = ResizeConfig::builder(4, 4, 2, 2)
                .format(fmt.clone())
                .build();
            assert!(
                cfg.validate().is_ok(),
                "expected {fmt:?} to validate, got {:?}",
                cfg.validate()
            );
        }

        assert!(PixelFormat::RGBA8_SRGB.with_alpha(AlphaMode::None).is_err());

        // Rejected 0.5 formats
        let rejected = [
            PixelFormat::RGBF16_LINEAR,
            PixelFormat::RGBAF16_LINEAR,
            PixelFormat::OKLAB_F32,
            PixelFormat::OKLABA_F32,
            PixelFormat::RGB16_BT2100_HLG_1000,
            PixelFormat::RGBA8_SRGB
                .with_transfer(Transfer::Unknown)
                .unwrap(),
            PixelFormat::RGBA8_SRGB
                .with_transfer(Transfer::Gamma22)
                .unwrap(),
            PixelFormat::RGBA8_SRGB
                .with_range(SignalRange::Narrow)
                .unwrap(),
            PixelFormat::new(SampleLayout::RGB565, ColorSpace::SRGB).unwrap(),
            PixelFormat::new(SampleLayout::RGB10A2, ColorSpace::SRGB_ALPHA).unwrap(),
        ];
        for fmt in rejected {
            let cfg = ResizeConfig::builder(4, 4, 2, 2)
                .format(fmt.clone())
                .build();
            assert!(
                cfg.validate().is_err(),
                "expected {fmt:?} to be rejected by validate()"
            );
        }
    }

    #[test]
    fn rgb_custom_preserves_linear_and_pq_transfers() {
        let custom_linear = PixelFormat::new(
            zenpixels::SampleLayout::RGBF32,
            ColorSpace::rgb_custom_arc(
                zenpixels::CustomPrimaries::PROPHOTO_RGB.into(),
                Transfer::Linear,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        assert_eq!(format_transfer(&custom_linear), Transfer::Linear);
        let cfg_lin = ResizeConfig::builder(4, 4, 2, 2)
            .format(custom_linear)
            .build();
        assert!(cfg_lin.validate().is_ok());

        let custom_pq = PixelFormat::new(
            zenpixels::SampleLayout::RGB16,
            ColorSpace::rgb_custom_arc(
                zenpixels::CustomPrimaries::ACES_CG.into(),
                Transfer::Pq,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        assert_eq!(format_transfer(&custom_pq), Transfer::Pq);
        let cfg_pq = ResizeConfig::builder(4, 4, 2, 2).format(custom_pq).build();
        assert!(cfg_pq.validate().is_ok());
    }
}
