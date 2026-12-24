//! Bounded conversion at the edges of the streaming resizer.

use alloc::vec::Vec;
use core::fmt;

use how_far::{NoPulse, Pulse, Stop, StopReason, Total};
use whereat::{At, at};
use zenpixels::{
    AlphaMode, HlgRendering, PixelBuf, PixelFormat, PixelView, PixelViewMut, Transfer,
};
use zenpixels_convert::{Accelerators, AlphaPolicy, ConvertPolicy, RowPlan};

use crate::{ResizeConfig, StreamingResize};

mod native;
use native::NativeRows;

const CONVERT_PIXELS: usize = 1024;

/// Limits checked before allocating conversion or resampling buffers.
#[derive(Clone, Copy, Debug)]
pub struct ConvertResizeLimits {
    pub(crate) max_pixels: u64,
    pub(crate) max_working_bytes: u64,
    pub(crate) max_tap_samples: u64,
}

impl ConvertResizeLimits {
    /// Limit pixels per image, estimated working bytes and channel-tap samples.
    ///
    /// The byte budget counts owned working buffers. The caller's two views
    /// remain caller-owned. The work budget bounds the two convolution passes.
    pub const fn new(max_pixels: u64, max_working_bytes: u64, max_tap_samples: u64) -> Self {
        Self {
            max_pixels,
            max_working_bytes,
            max_tap_samples,
        }
    }
}

/// A converted resize request could not be prepared or completed.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConvertResizeError {
    /// The views differ from the configured geometry, formats or orientation.
    Views,
    /// The streaming configuration is invalid or requests full-frame processing.
    Config,
    /// The estimate overflows or exceeds a supplied budget.
    Limit,
    /// A working buffer allocation failed.
    Allocation,
    /// The requested color or layout conversion is unavailable.
    Conversion,
    /// The streaming resizer rejected a row.
    Stream,
    /// Processing stopped after zero or more successful output strips.
    Stopped(StopReason),
}

impl fmt::Display for ConvertResizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Views => {
                f.write_str("resize views differ from the configured formats or geometry")
            }
            Self::Config => f.write_str("invalid configuration for a converted streaming resize"),
            Self::Limit => f.write_str("converted resize exceeds its resource budget"),
            Self::Allocation => f.write_str("could not allocate converted resize scratch"),
            Self::Conversion => f.write_str("unsupported pixel conversion"),
            Self::Stream => f.write_str("converted resize could not process a row"),
            Self::Stopped(reason) => write!(f, "converted resize stopped ({reason})"),
        }
    }
}

impl core::error::Error for ConvertResizeError {}

impl how_far::AsStopReason for ConvertResizeError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Stopped(reason) => Some(*reason),
            _ => None,
        }
    }
}

struct Edges {
    input: RowPlan,
    output: RowPlan,
    input_row: Vec<f32>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "Keep fixed-size row plans inline without another allocation"
)]
enum Rows {
    Native(NativeRows),
    Convert(Edges),
}

/// A reusable streaming resize with zenpixels conversion at its boundaries.
///
/// Compatible layouts use native typed streaming and reorder channels at the
/// output when required. Other routes convert through premultiplied linear
/// RGBA in bounded strips. Source and
/// destination dimensions and formats come from `ResizeConfig`.
pub struct ConvertedResize {
    config: ResizeConfig,
    stream: StreamingResize,
    rows: Rows,
    estimated_bytes: u64,
}

impl ConvertedResize {
    /// Prepare the resizer, its conversion routes and its bounded scratch.
    ///
    /// The views supply byte strides at execution. Cropping and filters come
    /// from the config. Padding and full-frame post filters are
    /// unavailable on the converted streaming path.
    ///
    /// Conversion uses the output RGB primaries when present, clamps only at
    /// bounded outputs, uses BT.2408 diffuse white and reference HLG rendering,
    /// and leaves HDR tone mapping to the caller. If the output has no alpha,
    /// it composites over linear black before encoding.
    pub fn try_new(
        config: &ResizeConfig,
        limits: ConvertResizeLimits,
    ) -> Result<Self, At<ConvertResizeError>> {
        if config.padding.as_ref().is_some_and(|p| !p.is_empty())
            || config.post_blur_sigma != 0.0
            || config.post_sharpen != 0.0
            || config.in_width == 0
            || config.in_height == 0
            || config.out_width == 0
            || config.out_height == 0
        {
            return Err(at!(ConvertResizeError::Config));
        }

        let mut working_config = config.clone();
        working_config.in_stride = 0;
        working_config.out_stride = 0;
        let native = NativeRows::configuration(config).is_some_and(|(input, output)| {
            let mut native_config = working_config.clone();
            native_config.input = input;
            native_config.output = output;
            if config.channels() == 2
                || config.input_sample_type() != config.output_sample_type()
                || config.input.transfer() != config.output.transfer()
            {
                native_config.linear = true;
            }
            if native_config.validate().is_err() {
                return false;
            }
            working_config = native_config;
            true
        });
        if !native {
            let working = working_format(&config.output, true)?;
            working_config.input = working.clone();
            working_config.output = working;
            working_config.linear = true;
        }
        working_config
            .validate()
            .map_err(|why| at!(ConvertResizeError::Config).at_str(why))?;
        let estimated_bytes = estimate(&working_config, limits)?;
        let rows = if native {
            Rows::Native(NativeRows::new(config)?)
        } else {
            let policy = conversion_policy().with_accelerators(
                Accelerators::LAYOUT
                    .with_strip_simd()
                    .with_srgb()
                    .with_f16(),
            );
            let input = RowPlan::build(&config.input, &working_config.input, &policy, None)
                .map_err(|why| at!(ConvertResizeError::Conversion).at_data(|| why))?;
            let output = RowPlan::build(&working_config.output, &config.output, &policy, None)
                .map_err(|why| at!(ConvertResizeError::Conversion).at_data(|| why))?;
            let samples = (config.in_width as usize)
                .checked_mul(4)
                .ok_or(at!(ConvertResizeError::Limit))?;
            let input_row = bytemuck::allocation::try_zeroed_vec(samples)
                .map_err(|_| at!(ConvertResizeError::Allocation))?;
            Rows::Convert(Edges {
                input,
                output,
                input_row,
            })
        };
        let stream = StreamingResize::try_new(&working_config)
            .map_err(|why| at!(ConvertResizeError::Config).at_data(|| why))?;
        Ok(Self {
            config: config.clone(),
            stream,
            rows,
            estimated_bytes,
        })
    }

    /// Conservatively estimated peak bytes for the owned streaming buffers.
    pub const fn estimated_working_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    /// Resize in storage order, allocating and returning an owned [`PixelBuf`].
    ///
    /// Pass `None` for `pulse` when cancellation and progress are not needed,
    /// `Some(&pulse)` for a [`how_far::Pulse`], or
    /// `Some(&how_far::StopOnly::borrowed(&stop))` for a bare [`how_far::Stop`].
    /// Progress is reported in completed output rows (`Total::Exact(out_height)`).
    ///
    /// Preserves `input.orientation()`, preserves `ColorOrigin` when the color
    /// space is unchanged, and preserves `HdrMetadata` when the color space is
    /// unchanged or output is linear. The plan can be reused after the call returns.
    pub fn resize(
        &mut self,
        input: PixelView<'_>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ConvertResizeError>> {
        if input.size() != (self.config.in_width, self.config.in_height)
            || input.format() != &self.config.input
        {
            return Err(at!(ConvertResizeError::Views));
        }
        check_stop(pulse.unwrap_or(&NoPulse))?;
        let out_fmt = self.config.output.clone();
        let mut out_buf = if out_fmt.color().alpha() == AlphaMode::Opaque
            && out_fmt.layout().order().has_alpha_slot()
        {
            PixelBuf::new(self.config.out_width, self.config.out_height, out_fmt)
        } else {
            PixelBuf::new_raw_zeroed(self.config.out_width, self.config.out_height, out_fmt)
        }
        .map_err(|why| at!(ConvertResizeError::Allocation).at_data(|| why))?;
        out_buf.set_orientation(input.orientation());
        self.resize_into(input.reborrow(), out_buf.as_view_mut(), pulse)?;
        if self.config.output.color() == self.config.input.color() {
            if let Some(origin) = input.origin() {
                out_buf.set_origin(origin.clone());
            }
            if let Some(hdr) = input.hdr_ref() {
                out_buf.set_hdr(hdr.clone());
            }
        } else if self.config.output.transfer() == Some(Transfer::Linear)
            && let Some(hdr) = input.hdr_ref()
        {
            out_buf.set_hdr(hdr.clone());
        }
        Ok(out_buf)
    }

    /// Resize in storage order into a caller-owned view.
    ///
    /// Pass `None` for `pulse` when cancellation and progress are not needed,
    /// `Some(&pulse)` for a [`how_far::Pulse`], or
    /// `Some(&how_far::StopOnly::borrowed(&stop))` for a bare [`how_far::Stop`].
    /// Progress is reported in completed output rows (`Total::Exact(out_height)`).
    ///
    /// Row padding is preserved. On error or cancellation, discard the partial
    /// result. The plan can be reused after the call returns.
    pub fn resize_into(
        &mut self,
        input: PixelView<'_>,
        mut output: PixelViewMut<'_>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ConvertResizeError>> {
        if input.size() != (self.config.in_width, self.config.in_height)
            || output.size() != (self.config.out_width, self.config.out_height)
            || input.format() != &self.config.input
            || output.format() != &self.config.output
            || input.orientation() != output.orientation()
        {
            return Err(at!(ConvertResizeError::Views));
        }

        let pulse = pulse.unwrap_or(&NoPulse);
        check_stop(pulse)?;
        let total_rows = u64::from(output.height());
        let may_report = pulse.may_report();
        if may_report {
            let _ = pulse.set_total(Total::Exact(total_rows));
        }
        let report_every = total_rows.div_ceil(64).max(1);
        let mut pending_rows = 0u64;

        self.stream.reset();
        let mut out_y = 0;
        for y in 0..input.height() {
            check_stop(pulse)?;
            let row = input.row(y);
            match &mut self.rows {
                Rows::Native(native) => native.push(&mut self.stream, row)?,
                Rows::Convert(edges) => {
                    convert_strips(
                        &edges.input,
                        row,
                        bytemuck::cast_slice_mut(&mut edges.input_row),
                        self.config.input.layout().bytes_per_pixel(),
                        16,
                        pulse,
                    )?;
                    self.stream
                        .push_row_linear_f32(&edges.input_row)
                        .map_err(|why| at!(ConvertResizeError::Stream).at_data(|| why))?;
                }
            }
            self.drain(
                &mut output,
                &mut out_y,
                pulse,
                may_report,
                report_every,
                &mut pending_rows,
            )?;
        }
        self.stream.finish();
        self.drain(
            &mut output,
            &mut out_y,
            pulse,
            may_report,
            report_every,
            &mut pending_rows,
        )?;
        if out_y != output.height() {
            return Err(at!(ConvertResizeError::Stream));
        }
        if may_report && pending_rows > 0 {
            pulse.advance(pending_rows);
        }
        Ok(())
    }

    fn drain(
        &mut self,
        output: &mut PixelViewMut<'_>,
        y: &mut u32,
        pulse: &dyn Pulse,
        may_report: bool,
        report_every: u64,
        pending_rows: &mut u64,
    ) -> Result<(), At<ConvertResizeError>> {
        while *y < output.height() {
            check_stop(pulse)?;
            let dst = output.row_mut(*y);
            if let Rows::Convert(edges) = &self.rows {
                let Some(row) = self.stream.next_output_row_premul_linear_exact() else {
                    break;
                };
                convert_strips(
                    &edges.output,
                    bytemuck::cast_slice(row),
                    dst,
                    16,
                    self.config.output.layout().bytes_per_pixel(),
                    pulse,
                )?;
            } else if let Rows::Native(native) = &mut self.rows
                && !native.drain(
                    &mut self.stream,
                    dst,
                    self.config.output.layout().bytes_per_pixel(),
                    pulse,
                )?
            {
                break;
            }
            *y += 1;
            if may_report {
                *pending_rows += 1;
                if *pending_rows >= report_every {
                    pulse.advance(*pending_rows);
                    *pending_rows = 0;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn working_format(
    output: &PixelFormat,
    linear: bool,
) -> Result<PixelFormat, At<ConvertResizeError>> {
    let mut working = PixelFormat::RGBAF32_LINEAR;
    if let Some(primaries) = output.primaries() {
        working = working
            .with_primaries(primaries)
            .map_err(|why| at!(ConvertResizeError::Config).at_data(|| why))?;
    }
    if !linear {
        working = working
            .with_transfer(Transfer::Srgb)
            .map_err(|why| at!(ConvertResizeError::Config).at_data(|| why))?;
    }
    working
        .with_alpha(AlphaMode::Premultiplied)
        .map_err(|why| at!(ConvertResizeError::Config).at_data(|| why))
}

pub(crate) fn conversion_policy() -> ConvertPolicy {
    ConvertPolicy::working_linear()
        .with_icc_substitution(false)
        .with_hlg_rendering(HlgRendering::REFERENCE_1000_NIT)
        .with_alpha(AlphaPolicy::CompositeOnto(zenpixels::Color::BLACK))
}

pub(crate) fn check_stop(stop: &dyn Stop) -> Result<(), At<ConvertResizeError>> {
    stop.check()
        .map_err(|why| at!(ConvertResizeError::Stopped(why)))
}

pub(crate) fn convert_strips(
    plan: &RowPlan,
    input: &[u8],
    output: &mut [u8],
    input_bytes: usize,
    output_bytes: usize,
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    let input = input.chunks(CONVERT_PIXELS * input_bytes);
    let output = output.chunks_mut(CONVERT_PIXELS * output_bytes);
    for (src, dst) in input.zip(output) {
        check_stop(stop)?;
        plan.convert_row(src, dst, (src.len() / input_bytes) as u32)
            .map_err(|why| at!(ConvertResizeError::Conversion).at_data(|| why))?;
    }
    Ok(())
}

fn estimate(
    config: &ResizeConfig,
    limits: ConvertResizeLimits,
) -> Result<u64, At<ConvertResizeError>> {
    let [sw, sh, dw, dh] = [
        config.in_width,
        config.in_height,
        config.out_width,
        config.out_height,
    ]
    .map(u128::from);
    if (sw * sh).max(dw * dh) > u128::from(limits.max_pixels) {
        return Err(at!(ConvertResizeError::Limit));
    }
    // Use the same effective window and crop as the streaming resizer. The
    // tap count is stored in u16 in its coefficient tables.
    let filter = crate::streaming::resolve_filter(config);
    let taps = |input: u32, output: u32| {
        let scale = (f64::from(output) / f64::from(input)).min(1.0);
        let count = libm::ceil(2.0 * filter.window / scale) + 2.0;
        if !(0.0..=f64::from(u16::MAX)).contains(&count) {
            return Err(at!(ConvertResizeError::Limit));
        }
        Ok(count as u128)
    };
    let ht = taps(config.resize_in_width(), config.out_width)?;
    let vt = taps(config.resize_in_height(), config.out_height)?;
    let work = 4 * (sh.max(dh) * dw * ht + sw.max(dw) * dh * vt);
    if work > u128::from(limits.max_tap_samples) {
        return Err(at!(ConvertResizeError::Limit));
    }
    // Coefficient build temporaries, padded/expanded tables and row handles.
    let tables = (dw * ht + dh * vt) * 64 + (dw + dh) * 64;
    let row_samples = sw.max(dw) * 4 + ht * 4 + 128;
    let cache_sample_bytes = crate::streaming::row_cache_sample_bytes(config, &filter) as u128;
    let cache = (vt + 2) * (cache_sample_bytes * row_samples + 64);
    // Input and output staging plus scratch for streaming and conversion.
    let scratch = row_samples * 80 + 16 * 1024;
    let bytes =
        u64::try_from(tables + cache + scratch).map_err(|_| at!(ConvertResizeError::Limit))?;
    if bytes > limits.max_working_bytes || bytes > isize::MAX as u64 {
        return Err(at!(ConvertResizeError::Limit));
    }
    Ok(bytes)
}
