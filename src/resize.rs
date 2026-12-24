//! Full-frame resize via [`Resizer`] and one-shot [`resize`] / [`resize_to_fit`].
//!
//! `Resizer` pre-computes weight tables and allocates intermediate buffers once,
//! then reuses them across calls. Its primary methods operate on [`zenpixels`]
//! carriers ([`PixelView`], [`PixelViewMut`], [`PixelBuf`]) with fallible
//! validation, strided and multi-band support, metadata preservation, and full
//! cross-depth (`u8` / `u16` / `f32`) dispatch.

use alloc::{vec, vec::Vec};

use crate::composite::{Background, CompositeError, NoBackground};
use crate::filter::Filter;
use crate::pixel::{ConfigError, ResizeConfig};
use crate::proven;
use crate::streaming::{OrientOutput, StreamingError, StreamingResize};
use how_far::{NoPulse, ProgressExt, Pulse, Stop, StopReason, Total};
use whereat::{At, ResultAtExt, at};
use zenpixels::{
    AlphaMode, BufferError, Orientation, PixelBuf, PixelView, PixelViewMut, SampleType, Transfer,
};

// =============================================================================
// ResizeError
// =============================================================================

/// Error returned by fallible [`PixelView`] / [`PixelBuf`] resize operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResizeError {
    /// Invalid resize configuration (dimensions, filter parameters, pixel cap,
    /// or unsupported pixel format).
    Config(ConfigError),
    /// Input or output [`PixelView`] dimensions or [`PixelFormat`](crate::PixelFormat)
    /// did not match the [`ResizeConfig`].
    ViewMismatch(&'static str),
    /// Output [`PixelBuf`] allocation or typed sample borrow failed.
    Buffer(BufferError),
    /// Compositing configuration error.
    Composite(CompositeError),
    /// Streaming pipeline error.
    Stream(StreamingError),
    /// Processing stopped cooperatively via a [`Pulse`](crate::Pulse) or [`Stop`](crate::Stop) token.
    Stopped(StopReason),
}

impl core::fmt::Display for ResizeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Config(e) => write!(f, "invalid resize config: {e}"),
            Self::ViewMismatch(msg) => write!(f, "pixel view mismatch: {msg}"),
            Self::Buffer(e) => write!(f, "pixel buffer error: {e}"),
            Self::Composite(e) => write!(f, "compositing error: {e}"),
            Self::Stream(e) => write!(f, "streaming resize error: {e}"),
            Self::Stopped(reason) => write!(f, "resize stopped ({reason})"),
        }
    }
}

impl core::error::Error for ResizeError {}

impl how_far::AsStopReason for ResizeError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Stopped(reason) => Some(*reason),
            _ => None,
        }
    }
}

impl From<StopReason> for ResizeError {
    fn from(reason: StopReason) -> Self {
        Self::Stopped(reason)
    }
}

impl From<ConfigError> for ResizeError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<BufferError> for ResizeError {
    fn from(e: BufferError) -> Self {
        Self::Buffer(e)
    }
}

impl From<CompositeError> for ResizeError {
    fn from(e: CompositeError) -> Self {
        Self::Composite(e)
    }
}

impl From<StreamingError> for ResizeError {
    fn from(e: StreamingError) -> Self {
        Self::Stream(e)
    }
}

/// Paced cooperative cancellation and progress tracker for [`Resizer`].
///
/// Batches cancellation checks every `CHECK_UNITS` work-pixels (`<= 10 ms` stop
/// gaps even on slow high-tap paths while staying well below `100_000/s` check
/// frequency) and progress reports every `REPORT_UNITS` work-pixels (well below
/// `10_000/s` report frequency and `< 50 ms` report gaps). When the supplied
/// pulse is `None`, [`NoPulse`], or `StopOnly(&Unstoppable)`, `live` is `None`
/// and every checkpoint compiles to a single hoisted branch.
struct WorkPulse<'a> {
    live: Option<&'a dyn Pulse>,
    may_report: bool,
    since_check: u64,
    unreported: u64,
}

impl<'a> WorkPulse<'a> {
    const CHECK_UNITS: u64 = 32_768;
    const REPORT_UNITS: u64 = 262_144;

    fn start(pulse: Option<&'a dyn Pulse>, total_units: u64) -> Result<Self, At<ResizeError>> {
        let p = pulse.unwrap_or(&NoPulse);
        p.check().map_err(|r| at!(ResizeError::Stopped(r)))?;
        let live = p.live();
        let may_report = live.is_some_and(|l| l.may_report());
        if let Some(l) = live
            && may_report
        {
            let _ = l.set_total(Total::Exact(total_units));
        }
        Ok(Self {
            live,
            may_report,
            since_check: 0,
            unreported: 0,
        })
    }

    #[inline]
    fn stop(&self) -> Option<&'a dyn Stop> {
        self.live.map(|p| p as &dyn Stop)
    }

    #[inline]
    fn step_raw(&mut self, units: u64) -> Result<(), StopReason> {
        let Some(live) = self.live else {
            return Ok(());
        };
        self.since_check = self.since_check.saturating_add(units);
        self.unreported = self.unreported.saturating_add(units);
        if self.unreported >= Self::REPORT_UNITS {
            if self.may_report {
                live.advance(self.unreported);
            }
            self.unreported = 0;
            self.since_check = 0;
            live.check()?;
        } else if self.since_check >= Self::CHECK_UNITS {
            self.since_check = 0;
            live.check()?;
        }
        Ok(())
    }

    #[inline]
    fn step(&mut self, units: u64) -> Result<(), At<ResizeError>> {
        self.step_raw(units)
            .map_err(|r| at!(ResizeError::Stopped(r)))
    }

    fn finish(mut self) -> Result<(), At<ResizeError>> {
        if let Some(live) = self.live {
            if self.may_report && self.unreported > 0 {
                live.advance(self.unreported);
                self.unreported = 0;
            }
            live.check().map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        Ok(())
    }
}

impl Drop for WorkPulse<'_> {
    fn drop(&mut self) {
        if let Some(live) = self.live
            && self.may_report
            && self.unreported > 0
        {
            live.advance(self.unreported);
            self.unreported = 0;
        }
    }
}

// =============================================================================
// One-shot zenpixels helpers
// =============================================================================

/// Resize a [`PixelView`] to exact dimensions `(out_width, out_height)` in
/// linear light using `filter`, returning a new [`PixelBuf`].
///
/// Pass `None` for `pulse` when cancellation and progress are not needed,
/// `Some(&pulse)` for a [`Pulse`](crate::Pulse), or
/// `Some(&StopOnly::borrowed(&stop))` for a bare [`Stop`](crate::Stop).
///
/// Resizes in storage order and preserves `input.orientation()`,
/// `input.origin()`, and `input.hdr_ref()`. For repeated resizes, aspect-ratio
/// cropping, padding, compositing, or baking EXIF orientation during resize,
/// build a [`ResizeConfig`] with [`ResizeConfig::from_view`] and use [`Resizer`].
///
/// # Errors
///
/// Returns [`ResizeError::Config`] if dimensions are zero, exceed the default
/// 120 MP output cap, or the view's [`PixelFormat`](crate::PixelFormat) is not
/// natively supported (use [`ConvertedResize`](crate::ConvertedResize) with
/// `feature = "convert"` for `f16`, narrow-range, or cross-gamut conversion).
/// Returns [`ResizeError::Stopped`] if `pulse` cancels the operation.
pub fn resize(
    input: PixelView<'_>,
    out_width: u32,
    out_height: u32,
    filter: Filter,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ResizeError>> {
    let config = ResizeConfig::from_view(&input, out_width, out_height)
        .filter(filter)
        .build();
    config
        .validate()
        .map_err(|msg| at!(ResizeError::Config(ConfigError(msg))))?;
    pulse
        .unwrap_or(&NoPulse)
        .check()
        .map_err(|r| at!(ResizeError::Stopped(r)))?;
    let mut resizer = Resizer::try_new(&config).map_err_at(ResizeError::Config)?;
    resizer.resize(input, pulse)
}

/// Resize a [`PixelView`] to fit within `(max_width, max_height)` while
/// preserving aspect ratio and never upscaling (`FitMode::Within`), returning
/// a new [`PixelBuf`].
///
/// Pass `None` for `pulse` when cancellation and progress are not needed,
/// `Some(&pulse)` for a [`Pulse`](crate::Pulse), or
/// `Some(&StopOnly::borrowed(&stop))` for a bare [`Stop`](crate::Stop).
///
/// Resizes in storage order and preserves `input.orientation()`,
/// `input.origin()`, and `input.hdr_ref()`.
///
/// # Errors
///
/// Returns [`ResizeError::Config`] if `max_width` or `max_height` is zero, the
/// resulting dimensions fail validation, or the view's
/// [`PixelFormat`](crate::PixelFormat) is not natively supported.
/// Returns [`ResizeError::Stopped`] if `pulse` cancels the operation.
pub fn resize_to_fit(
    input: PixelView<'_>,
    max_width: u32,
    max_height: u32,
    filter: Filter,
    pulse: Option<&dyn Pulse>,
) -> Result<PixelBuf, At<ResizeError>> {
    if max_width == 0 || max_height == 0 {
        return Err(at!(ResizeError::Config(ConfigError(
            "max_width and max_height must be non-zero"
        ))));
    }
    let config = ResizeConfig::from_view(&input, 0, 0)
        .filter(filter)
        .fit(crate::FitMode::Within, max_width, max_height)
        .build();
    config
        .validate()
        .map_err(|msg| at!(ResizeError::Config(ConfigError(msg))))?;
    pulse
        .unwrap_or(&NoPulse)
        .check()
        .map_err(|r| at!(ResizeError::Stopped(r)))?;
    let mut resizer = Resizer::try_new(&config).map_err_at(ResizeError::Config)?;
    resizer.resize(input, pulse)
}

// =============================================================================
// Resizer
// =============================================================================

/// Reusable resizer with pre-computed weight tables.
///
/// When resizing many images with the same dimensions and filter,
/// `Resizer` avoids recomputing weight tables on each call. This
/// saves significant overhead for repeated resize operations.
///
/// The generic parameter `B` controls background compositing. The default
/// [`NoBackground`] eliminates all composite code at compile time (zero overhead).
/// Use [`with_background()`](Self::with_background) to enable source-over compositing.
///
/// # Example
///
/// ```
/// use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};
///
/// let src = PixelBuf::new(20, 20, PixelFormat::RGBA8_SRGB)?;
/// let config = ResizeConfig::from_view(&src.as_view(), 10, 10)
///     .filter(Filter::Lanczos)
///     .build();
///
/// let mut resizer = Resizer::try_new(&config)?;
/// let dst = resizer.resize(src.as_view(), None)?;
/// assert_eq!(dst.size(), (10, 10));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Resizer<B: Background = NoBackground> {
    config: ResizeConfig,
    /// Cached streaming resizer — created once, reset per resize call.
    stream: StreamingResize<B>,
}

impl Resizer<NoBackground> {
    /// Create a new resizer for the given configuration.
    /// Pre-computes weight tables.
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`ResizeConfig::validate`]. When `config` is
    /// derived from untrusted input, use [`try_new`](Self::try_new) instead.
    pub fn new(config: &ResizeConfig) -> Self {
        Resizer {
            config: config.clone(),
            stream: StreamingResize::new(config),
        }
    }

    /// Fallible constructor: returns the [`ResizeConfig::validate`] error
    /// instead of panicking. Prefer this when dimensions come from untrusted
    /// input.
    pub fn try_new(config: &ResizeConfig) -> Result<Self, At<ConfigError>> {
        Ok(Resizer {
            config: config.clone(),
            stream: StreamingResize::try_new(config)?,
        })
    }
}

impl<B: Background> Resizer<B> {
    /// Create a resizer with background compositing.
    ///
    /// Performs source-over compositing between the resized foreground and the
    /// given background. The compositing happens in premultiplied linear f32
    /// space, between the vertical filter and unpremultiply.
    ///
    /// # Errors
    ///
    /// Returns [`CompositeError::PremultipliedInput`] if the input format
    /// uses premultiplied alpha (compositing premultiplied input is
    /// mathematically incorrect).
    pub fn with_background(
        config: &ResizeConfig,
        background: B,
    ) -> Result<Self, At<CompositeError>> {
        let stream = StreamingResize::with_background(config, background)?;
        Ok(Resizer {
            config: config.clone(),
            stream,
        })
    }

    /// Mutable reference to the background.
    pub fn background_mut(&mut self) -> &mut B {
        self.stream.background_mut()
    }

    /// Consume the resizer and return the background.
    pub fn into_background(self) -> B {
        self.stream.into_background()
    }

    /// Set the blend mode for compositing.
    ///
    /// Default is [`BlendMode::SrcOver`](crate::BlendMode::SrcOver).
    /// Only meaningful when a background is set via [`with_background`](Self::with_background).
    pub fn with_blend_mode(mut self, mode: crate::composite::BlendMode) -> Self {
        self.stream = self.stream.with_blend_mode(mode);
        self
    }

    /// Apply a post-resize EXIF orientation transform (rotate / flip) in
    /// 1× output-frame RAM.
    ///
    /// Accepts either [`zenpixels::Orientation`] or [`OrientOutput`]. When a
    /// non-identity orientation is configured, [`resize`](Self::resize) emits a
    /// [`PixelBuf`] with oriented dimensions and [`Orientation::Identity`].
    pub fn with_orientation(mut self, orient: impl Into<OrientOutput>) -> Self {
        self.stream = self.stream.with_orientation(orient);
        self
    }

    /// Currently configured post-resize orientation.
    pub fn orientation(&self) -> OrientOutput {
        self.stream.orientation()
    }

    /// Set an output mask (rounded corners, gradients, etc.) applied between
    /// resize and compositing.
    pub fn with_mask(mut self, mask: impl zenblend::mask::MaskSource + Send + 'static) -> Self {
        self.stream = self.stream.with_mask(mask);
        self
    }

    /// Expected output canvas dimensions `(width, height)` after padding and
    /// any configured [`with_orientation`](Self::with_orientation).
    #[inline]
    fn expected_output_dims(&self) -> (u32, u32) {
        self.stream.orientation().output_dimensions(
            self.config.total_output_width(),
            self.config.total_output_height(),
        )
    }

    // =========================================================================
    // Primary zenpixels carrier API
    // =========================================================================

    /// Resize a [`PixelView`], allocating and returning a new [`PixelBuf`].
    ///
    /// Pass `None` for `pulse` when cancellation and progress are not needed,
    /// `Some(&pulse)` for a [`Pulse`](crate::Pulse), or
    /// `Some(&StopOnly::borrowed(&stop))` for a bare [`Stop`](crate::Stop).
    ///
    /// Works across all native sample types (`u8`, `u16`, `f32`) including
    /// cross-depth conversions (`u8 <-> u16 <-> f32`), strided and multi-band
    /// inputs, crop, canvas padding, compositing, masking, post-filters, and
    /// [`with_orientation`](Self::with_orientation).
    ///
    /// Metadata preservation on the returned [`PixelBuf`]:
    /// - `ColorOrigin` is preserved when `input` and `output` share the same `ColorSpace`.
    /// - `HdrMetadata` is preserved when the `ColorSpace` is unchanged or output is linear.
    /// - `Orientation` is preserved when `self.orientation().is_identity()`, and reset to
    ///   [`Orientation::Identity`] when this resizer physically baked an orientation.
    pub fn resize(
        &mut self,
        input: PixelView<'_>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<PixelBuf, At<ResizeError>> {
        if input.size() != (self.config.in_width, self.config.in_height) {
            return Err(at!(ResizeError::ViewMismatch(
                "input view dimensions do not match ResizeConfig"
            )));
        }
        if input.format() != &self.config.input {
            return Err(at!(ResizeError::ViewMismatch(
                "input view PixelFormat does not match ResizeConfig.input"
            )));
        }
        pulse
            .unwrap_or(&NoPulse)
            .check()
            .map_err(|r| at!(ResizeError::Stopped(r)))?;

        let (out_w, out_h) = self.expected_output_dims();
        let out_fmt = self.config.output.clone();
        let mut out_buf = if out_fmt.color().alpha() == AlphaMode::Opaque
            && out_fmt.layout().order().has_alpha_slot()
        {
            PixelBuf::new(out_w, out_h, out_fmt)
        } else {
            PixelBuf::new_raw_zeroed(out_w, out_h, out_fmt)
        }
        .map_err_at(ResizeError::Buffer)?;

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

        if self.stream.orientation().is_identity() {
            out_buf.set_orientation(input.orientation());
        } else {
            out_buf.set_orientation(Orientation::Identity);
        }

        Ok(out_buf)
    }

    /// Resize a [`PixelView`] into a caller-owned [`PixelViewMut`].
    ///
    /// Pass `None` for `pulse` when cancellation and progress are not needed,
    /// `Some(&pulse)` for a [`Pulse`](crate::Pulse), or
    /// `Some(&StopOnly::borrowed(&stop))` for a bare [`Stop`](crate::Stop).
    ///
    /// Preserves row padding in strided outputs and works with multi-band
    /// [`PixelBuf`] views. Works across all native sample types (`u8`, `u16`,
    /// `f32`) including cross-depth conversions (`u8 <-> u16 <-> f32`). On
    /// error or cancellation, discard the partial result; the resizer can be
    /// reused cleanly on subsequent calls.
    pub fn resize_into(
        &mut self,
        input: PixelView<'_>,
        mut output: PixelViewMut<'_>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<(), At<ResizeError>> {
        if input.size() != (self.config.in_width, self.config.in_height) {
            return Err(at!(ResizeError::ViewMismatch(
                "input view dimensions do not match ResizeConfig"
            )));
        }
        if input.format() != &self.config.input {
            return Err(at!(ResizeError::ViewMismatch(
                "input view PixelFormat does not match ResizeConfig.input"
            )));
        }
        let (expected_w, expected_h) = self.expected_output_dims();
        if output.size() != (expected_w, expected_h) {
            return Err(at!(ResizeError::ViewMismatch(
                "output view dimensions do not match ResizeConfig output"
            )));
        }
        if output.format() != &self.config.output {
            return Err(at!(ResizeError::ViewMismatch(
                "output view PixelFormat does not match ResizeConfig.output"
            )));
        }

        let in_sample = self.config.input_sample_type();
        let out_sample = self.config.output_sample_type();
        let in_w = u64::from(self.config.in_width);
        let in_h = self.config.in_height;
        let keeps_row_index = self.stream.orientation().keeps_row_index();
        let total_orient_w = u64::from(self.config.total_output_width());
        let orient_units = if keeps_row_index {
            0
        } else {
            total_orient_w * u64::from(self.config.total_output_height())
        };
        let out_units = u64::from(expected_w) * u64::from(expected_h);
        let sharpen_units = if self.config.post_sharpen > 0.0 && expected_w > 0 && expected_h > 0 {
            8 * out_units
        } else {
            0
        };
        let blur_units = if self.config.post_blur_sigma > 0.0 && expected_w > 0 && expected_h > 0 {
            8 * out_units
        } else {
            0
        };
        let total_units =
            in_w * u64::from(in_h) + orient_units + out_units + sharpen_units + blur_units;

        let mut work = WorkPulse::start(pulse, total_units)?;

        self.stream.reset();
        if !keeps_row_index {
            self.stream.set_defer_orient_capture(true);
        }
        let mut out_y = 0u32;

        for y in 0..in_h {
            match in_sample {
                SampleType::U8 => self
                    .stream
                    .push_row(input.row(y))
                    .map_err_at(ResizeError::Stream)?,
                SampleType::U16 => {
                    let row = input
                        .row_samples::<u16>(y)
                        .map_err_at(ResizeError::Buffer)?;
                    self.stream
                        .push_row_u16(row)
                        .map_err_at(ResizeError::Stream)?;
                }
                SampleType::F32 => {
                    let row = input
                        .row_samples::<f32>(y)
                        .map_err_at(ResizeError::Buffer)?;
                    self.stream
                        .push_row_f32(row)
                        .map_err_at(ResizeError::Stream)?;
                }
                _ => {
                    return Err(at!(ResizeError::Config(ConfigError(
                        "unsupported input sample type"
                    ))));
                }
            }
            work.step(in_w)?;
            if !keeps_row_index {
                let captured = self
                    .stream
                    .eagerly_capture_orient_rows_with_stop(work.stop())
                    .map_err(|r| at!(ResizeError::Stopped(r)))?;
                if captured > 0 {
                    work.step(u64::from(captured) * total_orient_w)?;
                }
            }
            self.drain_view_rows(
                out_sample,
                &mut output,
                &mut out_y,
                expected_w,
                expected_h,
                &mut work,
            )?;
        }

        let (_, captured) = self
            .stream
            .finish_with_stop(work.stop())
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        if captured > 0 {
            work.step(u64::from(captured) * total_orient_w)?;
        }
        self.drain_view_rows(
            out_sample,
            &mut output,
            &mut out_y,
            expected_w,
            expected_h,
            &mut work,
        )?;
        debug_assert_eq!(out_y, expected_h);

        if self.config.post_sharpen > 0.0 || self.config.post_blur_sigma > 0.0 {
            self.apply_post_filters_view(
                out_sample,
                &mut output,
                expected_w,
                expected_h,
                &mut work,
            )?;
        }
        work.finish()
    }

    fn drain_view_rows(
        &mut self,
        out_sample: SampleType,
        output: &mut PixelViewMut<'_>,
        out_y: &mut u32,
        expected_w: u32,
        expected_h: u32,
        work: &mut WorkPulse<'_>,
    ) -> Result<(), At<ResizeError>> {
        let out_w = u64::from(expected_w);
        while *out_y < expected_h {
            let produced = match out_sample {
                SampleType::U8 => self.stream.next_output_row_into(output.row_mut(*out_y)),
                SampleType::U16 => {
                    let dst = output
                        .row_samples_mut::<u16>(*out_y)
                        .map_err_at(ResizeError::Buffer)?;
                    self.stream.next_output_row_u16_into(dst)
                }
                SampleType::F32 => {
                    let dst = output
                        .row_samples_mut::<f32>(*out_y)
                        .map_err_at(ResizeError::Buffer)?;
                    self.stream.next_output_row_f32_into(dst)
                }
                _ => {
                    return Err(at!(ResizeError::Config(ConfigError(
                        "unsupported output sample type"
                    ))));
                }
            };
            if !produced {
                break;
            }
            *out_y += 1;
            work.step(out_w)?;
        }
        Ok(())
    }

    fn apply_post_filters_view(
        &self,
        out_sample: SampleType,
        output: &mut PixelViewMut<'_>,
        w: u32,
        h: u32,
        work: &mut WorkPulse<'_>,
    ) -> Result<(), At<ResizeError>> {
        let channels = self.config.output.layout().channels();
        let row_elems = w as usize * channels;
        let total = row_elems * h as usize;
        match out_sample {
            SampleType::U8 => {
                let mut buf = vec![0u8; total];
                for y in 0..h {
                    let start = y as usize * row_elems;
                    buf[start..start + row_elems].copy_from_slice(output.row(y));
                }
                self.try_apply_post_filters_u8(&mut buf, w, h, channels, work)?;
                for y in 0..h {
                    let start = y as usize * row_elems;
                    output
                        .row_mut(y)
                        .copy_from_slice(&buf[start..start + row_elems]);
                }
            }
            SampleType::U16 => {
                let mut buf = vec![0u16; total];
                for y in 0..h {
                    let start = y as usize * row_elems;
                    let src = output
                        .as_view()
                        .row_samples::<u16>(y)
                        .map_err_at(ResizeError::Buffer)?;
                    buf[start..start + row_elems].copy_from_slice(src);
                }
                self.try_apply_post_filters_u16(&mut buf, w, h, channels, work)?;
                for y in 0..h {
                    let start = y as usize * row_elems;
                    let dst = output
                        .row_samples_mut::<u16>(y)
                        .map_err_at(ResizeError::Buffer)?;
                    dst.copy_from_slice(&buf[start..start + row_elems]);
                }
            }
            SampleType::F32 => {
                let mut buf = vec![0.0f32; total];
                for y in 0..h {
                    let start = y as usize * row_elems;
                    let src = output
                        .as_view()
                        .row_samples::<f32>(y)
                        .map_err_at(ResizeError::Buffer)?;
                    buf[start..start + row_elems].copy_from_slice(src);
                }
                self.try_apply_post_filters_f32(&mut buf, w, h, channels, work)?;
                for y in 0..h {
                    let start = y as usize * row_elems;
                    let dst = output
                        .row_samples_mut::<f32>(y)
                        .map_err_at(ResizeError::Buffer)?;
                    dst.copy_from_slice(&buf[start..start + row_elems]);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn try_apply_post_filters_u8(
        &self,
        output: &mut [u8],
        w: u32,
        h: u32,
        channels: usize,
        work: &mut WorkPulse<'_>,
    ) -> Result<(), At<ResizeError>> {
        if self.config.post_sharpen > 0.0 {
            crate::blur::try_unsharp_mask_u8(
                output,
                w,
                h,
                channels,
                self.config.post_sharpen,
                self.config.post_sharpen * 0.5 + 0.5,
                |px| work.step_raw(px * 4),
            )
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        if self.config.post_blur_sigma > 0.0 {
            crate::blur::try_blur_u8(output, w, h, channels, self.config.post_blur_sigma, |px| {
                work.step_raw(px * 4)
            })
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        Ok(())
    }

    fn try_apply_post_filters_u16(
        &self,
        output: &mut [u16],
        w: u32,
        h: u32,
        channels: usize,
        work: &mut WorkPulse<'_>,
    ) -> Result<(), At<ResizeError>> {
        if self.config.post_sharpen > 0.0 {
            crate::blur::try_unsharp_mask_u16(
                output,
                w,
                h,
                channels,
                self.config.post_sharpen,
                self.config.post_sharpen * 0.5 + 0.5,
                |px| work.step_raw(px * 4),
            )
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        if self.config.post_blur_sigma > 0.0 {
            crate::blur::try_blur_u16(output, w, h, channels, self.config.post_blur_sigma, |px| {
                work.step_raw(px * 4)
            })
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        Ok(())
    }

    fn try_apply_post_filters_f32(
        &self,
        output: &mut [f32],
        w: u32,
        h: u32,
        channels: usize,
        work: &mut WorkPulse<'_>,
    ) -> Result<(), At<ResizeError>> {
        if self.config.post_sharpen > 0.0 {
            crate::blur::try_unsharp_mask_f32(
                output,
                w,
                h,
                channels,
                self.config.post_sharpen,
                self.config.post_sharpen * 0.5 + 0.5,
                |px| work.step_raw(px * 4),
            )
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        if self.config.post_blur_sigma > 0.0 {
            crate::blur::try_blur_f32(output, w, h, channels, self.config.post_blur_sigma, |px| {
                work.step_raw(px * 4)
            })
            .map_err(|r| at!(ResizeError::Stopped(r)))?;
        }
        Ok(())
    }

    fn apply_post_filters_u8(&self, output: &mut [u8], w: u32, h: u32, channels: usize) {
        if self.config.post_sharpen > 0.0 {
            crate::blur::unsharp_mask_u8(
                output,
                w,
                h,
                channels,
                self.config.post_sharpen,
                self.config.post_sharpen * 0.5 + 0.5,
            );
        }
        if self.config.post_blur_sigma > 0.0 {
            crate::blur::blur_u8(output, w, h, channels, self.config.post_blur_sigma);
        }
    }

    fn apply_post_filters_u16(&self, output: &mut [u16], w: u32, h: u32, channels: usize) {
        if self.config.post_sharpen > 0.0 {
            crate::blur::unsharp_mask_u16(
                output,
                w,
                h,
                channels,
                self.config.post_sharpen,
                self.config.post_sharpen * 0.5 + 0.5,
            );
        }
        if self.config.post_blur_sigma > 0.0 {
            crate::blur::blur_u16(output, w, h, channels, self.config.post_blur_sigma);
        }
    }

    fn apply_post_filters_f32(&self, output: &mut [f32], w: u32, h: u32, channels: usize) {
        if self.config.post_sharpen > 0.0 {
            crate::blur::unsharp_mask_f32(
                output,
                w,
                h,
                channels,
                self.config.post_sharpen,
                self.config.post_sharpen * 0.5 + 0.5,
            );
        }
        if self.config.post_blur_sigma > 0.0 {
            crate::blur::blur_f32(output, w, h, channels, self.config.post_blur_sigma);
        }
    }

    // =========================================================================
    // Low-level raw-slice helpers (same sample type in & out)
    // =========================================================================

    /// Low-level u8-to-u8 slice resize, allocating and returning a `Vec<u8>`.
    ///
    /// Prefer [`resize`](Self::resize) with [`PixelView`] for fallible,
    /// cross-depth, metadata-preserving resizes.
    ///
    /// # Panics
    ///
    /// Panics if either `config.input` or `config.output` is not `SampleType::U8`,
    /// or if `input` is shorter than required by `in_height` and `in_stride`.
    pub fn resize_u8(&mut self, input: &[u8]) -> Vec<u8> {
        assert!(
            self.config.input.layout().sample() == SampleType::U8
                && self.config.output.layout().sample() == SampleType::U8,
            "resize_u8() requires U8 input and output; use resize(PixelView) for cross-depth"
        );
        let (out_w, out_h) = self.expected_output_dims();
        let len = (out_w as usize) * (out_h as usize) * self.config.output.layout().channels();
        let mut output = proven::alloc_output::<u8>(len);
        self.resize_u8_into(input, &mut output);
        output
    }

    /// Low-level u8-to-u8 slice resize into a caller-provided buffer.
    ///
    /// # Panics
    ///
    /// Panics if either `config.input` or `config.output` is not `SampleType::U8`,
    /// or if either slice is too short.
    pub fn resize_u8_into(&mut self, input: &[u8], output: &mut [u8]) {
        assert!(
            self.config.input.layout().sample() == SampleType::U8
                && self.config.output.layout().sample() == SampleType::U8,
            "resize_u8_into() requires U8 input and output; use resize_into(PixelView, PixelViewMut) for cross-depth"
        );
        let config = &self.config;
        let in_stride = config.effective_in_stride();
        let in_row_len = config.input_row_len();
        let (out_w, out_h) = self.expected_output_dims();
        let out_channels = config.output.layout().channels();
        let out_row_len = out_w as usize * out_channels;
        let in_h = config.in_height as usize;

        self.stream.reset();
        let mut out_y = 0usize;
        for y in 0..in_h {
            self.stream
                .push_row(&input[y * in_stride..y * in_stride + in_row_len])
                .expect("push_row failed in fullframe delegation");
            while let Some(row) = self.stream.next_output_row() {
                let start = out_y * out_row_len;
                output[start..start + out_row_len].copy_from_slice(row);
                out_y += 1;
            }
        }
        let remaining = self.stream.finish();
        for _ in 0..remaining {
            let row = self
                .stream
                .next_output_row()
                .expect("finish promised remaining rows");
            let start = out_y * out_row_len;
            output[start..start + out_row_len].copy_from_slice(row);
            out_y += 1;
        }
        debug_assert_eq!(out_y, out_h as usize);

        self.apply_post_filters_u8(output, out_w, out_h, out_channels);
    }

    /// Low-level u16-to-u16 slice resize, allocating and returning a `Vec<u16>`.
    ///
    /// Dispatches natively on the descriptor's transfer (`Srgb`, `Linear`,
    /// `Bt709`, `Pq`, `Hlg`). Prefer [`resize`](Self::resize) with [`PixelView`]
    /// for fallible, cross-depth, metadata-preserving resizes.
    ///
    /// # Panics
    ///
    /// Panics if either `config.input` or `config.output` is not `SampleType::U16`,
    /// or if `input` is too short.
    pub fn resize_u16(&mut self, input: &[u16]) -> Vec<u16> {
        assert!(
            self.config.input.layout().sample() == SampleType::U16
                && self.config.output.layout().sample() == SampleType::U16,
            "resize_u16() requires U16 input and output; use resize(PixelView) for cross-depth"
        );
        let (out_w, out_h) = self.expected_output_dims();
        let len = (out_w as usize) * (out_h as usize) * self.config.output.layout().channels();
        let mut output = vec![0u16; len];
        self.resize_u16_into(input, &mut output);
        output
    }

    /// Low-level u16-to-u16 slice resize into a caller-provided buffer.
    ///
    /// # Panics
    ///
    /// Panics if either `config.input` or `config.output` is not `SampleType::U16`,
    /// or if either slice is too short.
    pub fn resize_u16_into(&mut self, input: &[u16], output: &mut [u16]) {
        assert!(
            self.config.input.layout().sample() == SampleType::U16
                && self.config.output.layout().sample() == SampleType::U16,
            "resize_u16_into() requires U16 input and output; use resize_into(PixelView, PixelViewMut) for cross-depth"
        );
        let config = &self.config;
        let in_stride = config.effective_in_stride();
        let in_row_len = config.input_row_len();
        let (out_w, out_h) = self.expected_output_dims();
        let out_channels = config.output.layout().channels();
        let out_row_len = out_w as usize * out_channels;
        let in_h = config.in_height as usize;

        self.stream.reset();
        let mut out_y = 0usize;
        for y in 0..in_h {
            self.stream
                .push_row_u16(&input[y * in_stride..y * in_stride + in_row_len])
                .expect("push_row_u16 failed in fullframe delegation");
            while let Some(row) = self.stream.next_output_row_u16() {
                let start = out_y * out_row_len;
                output[start..start + out_row_len].copy_from_slice(row);
                out_y += 1;
            }
        }
        let remaining = self.stream.finish();
        for _ in 0..remaining {
            let row = self
                .stream
                .next_output_row_u16()
                .expect("finish promised remaining rows");
            let start = out_y * out_row_len;
            output[start..start + out_row_len].copy_from_slice(row);
            out_y += 1;
        }
        debug_assert_eq!(out_y, out_h as usize);

        self.apply_post_filters_u16(output, out_w, out_h, out_channels);
    }

    /// Low-level f32-to-f32 slice resize, allocating and returning a `Vec<f32>`.
    ///
    /// Prefer [`resize`](Self::resize) with [`PixelView`] for fallible,
    /// cross-depth, metadata-preserving resizes.
    ///
    /// # Panics
    ///
    /// Panics if either `config.input` or `config.output` is not `SampleType::F32`,
    /// or if `input` is too short.
    pub fn resize_f32(&mut self, input: &[f32]) -> Vec<f32> {
        assert!(
            self.config.input.layout().sample() == SampleType::F32
                && self.config.output.layout().sample() == SampleType::F32,
            "resize_f32() requires F32 input and output; use resize(PixelView) for cross-depth"
        );
        let (out_w, out_h) = self.expected_output_dims();
        let len = (out_w as usize) * (out_h as usize) * self.config.output.layout().channels();
        let mut output = vec![0.0f32; len];
        self.resize_f32_into(input, &mut output);
        output
    }

    /// Low-level f32-to-f32 slice resize into a caller-provided buffer.
    ///
    /// # Panics
    ///
    /// Panics if either `config.input` or `config.output` is not `SampleType::F32`,
    /// or if either slice is too short.
    pub fn resize_f32_into(&mut self, input: &[f32], output: &mut [f32]) {
        assert!(
            self.config.input.layout().sample() == SampleType::F32
                && self.config.output.layout().sample() == SampleType::F32,
            "resize_f32_into() requires F32 input and output; use resize_into(PixelView, PixelViewMut) for cross-depth"
        );
        let config = &self.config;
        let in_stride = config.effective_in_stride();
        let in_row_len = config.input_row_len();
        let (out_w, out_h) = self.expected_output_dims();
        let out_channels = config.output.layout().channels();
        let out_row_len = out_w as usize * out_channels;
        let in_h = config.in_height as usize;

        self.stream.reset();
        let mut out_y = 0usize;
        for y in 0..in_h {
            self.stream
                .push_row_f32(&input[y * in_stride..y * in_stride + in_row_len])
                .expect("push_row_f32 failed in fullframe delegation");
            while let Some(row) = self.stream.next_output_row_f32() {
                let start = out_y * out_row_len;
                output[start..start + out_row_len].copy_from_slice(row);
                out_y += 1;
            }
        }
        let remaining = self.stream.finish();
        for _ in 0..remaining {
            let row = self
                .stream
                .next_output_row_f32()
                .expect("finish promised remaining rows");
            let start = out_y * out_row_len;
            output[start..start + out_row_len].copy_from_slice(row);
            out_y += 1;
        }
        debug_assert_eq!(out_y, out_h as usize);

        self.apply_post_filters_f32(output, out_w, out_h, out_channels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite::SolidBackground;
    use crate::filter::Filter;
    use zenpixels::{AlphaMode, ChannelOrder, ColorSpace, PixelFormat, SampleLayout};

    fn test_config(in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> ResizeConfig {
        ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .build()
    }

    #[test]
    fn try_new_surfaces_validate_error_instead_of_panicking() {
        assert!(Resizer::try_new(&test_config(8, 8, 4, 4)).is_ok());

        let mut bad = test_config(8, 8, 4, 4);
        bad.out_width = 0;
        assert!(
            Resizer::try_new(&bad).is_err(),
            "invalid config must be a try_new error, not a panic"
        );
    }

    #[test]
    fn streaming_try_new_surfaces_validate_error() {
        assert!(StreamingResize::try_new(&test_config(8, 8, 4, 4)).is_ok());
        let mut bad = test_config(8, 8, 4, 4);
        bad.out_height = 0;
        assert!(StreamingResize::try_new(&bad).is_err());
    }

    #[test]
    fn test_resize_constant_color() {
        let config = test_config(20, 20, 10, 10);
        let mut input = vec![0u8; 20 * 20 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 128;
            pixel[2] = 128;
            pixel[3] = 255;
        }

        let output = Resizer::new(&config).resize_u8(&input);
        assert_eq!(output.len(), 10 * 10 * 4);

        for pixel in output.as_chunks::<4>().0 {
            assert!(
                (pixel[0] as i16 - 128).unsigned_abs() <= 2,
                "R off: {}",
                pixel[0]
            );
            assert!(
                (pixel[3] as i16 - 255).unsigned_abs() <= 1,
                "A off: {}",
                pixel[3]
            );
        }
    }

    #[test]
    fn test_resize_into_matches_resize() {
        let config = test_config(20, 20, 10, 10);
        let input = vec![100u8; 20 * 20 * 4];

        let output_alloc = Resizer::new(&config).resize_u8(&input);
        let mut output_into = vec![0u8; 10 * 10 * 4];
        Resizer::new(&config).resize_u8_into(&input, &mut output_into);

        assert_eq!(output_alloc, output_into);
    }

    #[test]
    fn test_resize_upscale() {
        let config = test_config(10, 10, 20, 20);
        let input = vec![200u8; 10 * 10 * 4];

        let output = Resizer::new(&config).resize_u8(&input);
        assert_eq!(output.len(), 20 * 20 * 4);
    }

    #[test]
    fn test_resize_1x1() {
        let config = test_config(1, 1, 1, 1);
        let input = vec![128, 64, 32, 255];

        let output = Resizer::new(&config).resize_u8(&input);
        assert_eq!(output.len(), 4);
        assert!((output[0] as i16 - 128).unsigned_abs() <= 2);
    }

    #[test]
    fn test_resize_with_stride() {
        let config = ResizeConfig::builder(10, 10, 5, 5)
            .format(PixelFormat::RGBA8_SRGB)
            .srgb()
            .in_stride(10 * 4 + 8)
            .build();

        let stride = 10 * 4 + 8;
        let mut input = vec![0u8; 10 * stride];
        for y in 0..10 {
            for x in 0..10 * 4 {
                input[y * stride + x] = 128;
            }
        }

        let output = Resizer::new(&config).resize_u8(&input);
        assert_eq!(output.len(), 5 * 5 * 4);
    }

    #[test]
    fn test_resizer_reuse() {
        let config = test_config(20, 20, 10, 10);
        let mut resizer = Resizer::new(&config);

        let input1 = vec![100u8; 20 * 20 * 4];
        let output1 = resizer.resize_u8(&input1);

        let input2 = vec![200u8; 20 * 20 * 4];
        let output2 = resizer.resize_u8(&input2);

        assert_ne!(output1, output2);
        let output1b = resizer.resize_u8(&input1);
        assert_eq!(output1, output1b);
    }

    #[test]
    fn test_resize_f32() {
        let rgbx_f32 = PixelFormat::new(
            SampleLayout::new(SampleType::F32, ChannelOrder::Rgbx),
            ColorSpace::LINEAR_SRGB.with_alpha(AlphaMode::Undefined),
        )
        .unwrap();
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .filter(Filter::Lanczos)
            .format(rgbx_f32)
            .build();

        let input = vec![0.5f32; 20 * 20 * 4];
        let output = Resizer::new(&config).resize_f32(&input);
        assert_eq!(output.len(), 10 * 10 * 4);
        for &v in &output {
            assert!((v - 0.5).abs() < 0.05, "value off: {}", v);
        }
    }

    #[test]
    fn test_resize_view_matches_raw_slice() {
        let mut raw = vec![0u8; 20 * 20 * 4];
        for pixel in raw.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 255;
        }
        let fmt = PixelFormat::RGBA8_SRGB;
        let view = PixelView::from_bytes(&raw, 20, 20, &fmt).unwrap();
        let out_buf = resize(view, 10, 10, Filter::Lanczos, None).unwrap();
        assert_eq!(out_buf.size(), (10, 10));

        let config = ResizeConfig::builder(20, 20, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .build();
        let expected = Resizer::new(&config).resize_u8(&raw);
        assert_eq!(out_buf.as_contiguous_bytes().unwrap(), expected.as_slice());
    }

    // === Composite tests ===

    #[test]
    fn no_background_matches_new() {
        let config = test_config(20, 20, 10, 10);
        let mut input = vec![0u8; 20 * 20 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 200;
        }

        let output_new = Resizer::new(&config).resize_u8(&input);
        let output_bg = Resizer::with_background(&config, NoBackground)
            .unwrap()
            .resize_u8(&input);
        assert_eq!(output_new, output_bg);
    }

    #[test]
    fn solid_opaque_bg_makes_output_opaque() {
        let config = ResizeConfig::builder(10, 10, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();

        let mut input = vec![0u8; 10 * 10 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 128;
            pixel[1] = 64;
            pixel[2] = 32;
            pixel[3] = 128;
        }

        let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let output = Resizer::with_background(&config, bg)
            .unwrap()
            .resize_u8(&input);
        assert_eq!(output.len(), 10 * 10 * 4);

        for pixel in output.as_chunks::<4>().0 {
            assert_eq!(pixel[3], 255, "output alpha must be 255 with opaque bg");
            assert!(pixel[0] > 0, "R should have content");
        }
    }

    #[test]
    fn resizer_composite_matches_streaming() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .linear()
            .build();

        let mut input = vec![0u8; 20 * 20 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 100;
            pixel[1] = 150;
            pixel[2] = 200;
            pixel[3] = 180;
        }

        let bg1 = SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let resizer_output = Resizer::with_background(&config, bg1)
            .unwrap()
            .resize_u8(&input);

        let bg2 = SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let mut streamer = StreamingResize::with_background(&config, bg2).unwrap();
        let mut streaming_output = Vec::new();
        for y in 0..20 {
            let start = y * 20 * 4;
            let end = start + 20 * 4;
            streamer.push_row(&input[start..end]).unwrap();
            while let Some(row) = streamer.next_output_row() {
                streaming_output.extend_from_slice(row);
            }
        }
        streamer.finish();
        while let Some(row) = streamer.next_output_row() {
            streaming_output.extend_from_slice(row);
        }

        assert_eq!(resizer_output.len(), streaming_output.len());
        for (i, (&a, &b)) in resizer_output
            .iter()
            .zip(streaming_output.iter())
            .enumerate()
        {
            assert!(
                (a as i16 - b as i16).unsigned_abs() <= 2,
                "mismatch at byte {}: resizer={}, streaming={}",
                i,
                a,
                b
            );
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
        let result = Resizer::with_background(&config, bg);
        assert!(
            matches!(
                result.as_ref().map_err(|e| e.error()),
                Err(&CompositeError::PremultipliedInput)
            ),
            "expected PremultipliedInput error"
        );
    }

    #[test]
    fn f32_composite_opaque_bg() {
        let config = ResizeConfig::builder(10, 10, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBAF32_LINEAR)
            .build();

        let mut input = vec![0.0f32; 10 * 10 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 0.5;
            pixel[1] = 0.3;
            pixel[2] = 0.1;
            pixel[3] = 0.5;
        }

        let bg = SolidBackground::from_linear(1.0, 1.0, 1.0, 1.0, PixelFormat::RGBAF32_LINEAR);
        let output = Resizer::with_background(&config, bg)
            .unwrap()
            .resize_f32(&input);
        assert_eq!(output.len(), 10 * 10 * 4);

        for pixel in output.as_chunks::<4>().0 {
            assert!(
                (pixel[3] - 1.0).abs() < 0.02,
                "alpha should be ~1.0, got {}",
                pixel[3]
            );
        }
    }

    // === u16 tests ===

    #[test]
    fn test_resize_u16_constant_color() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA16_SRGB)
            .build();

        let mut input = vec![0u16; 20 * 20 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 32768;
            pixel[1] = 32768;
            pixel[2] = 32768;
            pixel[3] = 65535;
        }

        let output = Resizer::new(&config).resize_u16(&input);
        assert_eq!(output.len(), 10 * 10 * 4);

        for pixel in output.as_chunks::<4>().0 {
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

    #[test]
    fn test_resize_u16_into_matches_alloc() {
        let config = ResizeConfig::builder(20, 20, 10, 10)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA16_SRGB)
            .build();

        let input = vec![40000u16; 20 * 20 * 4];

        let output_alloc = Resizer::new(&config).resize_u16(&input);
        let mut output_into = vec![0u16; 10 * 10 * 4];
        Resizer::new(&config).resize_u16_into(&input, &mut output_into);

        assert_eq!(output_alloc, output_into);
    }

    #[test]
    fn test_resize_u16_upscale() {
        let config = ResizeConfig::builder(10, 10, 20, 20)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA16_SRGB)
            .build();

        let mut input = vec![0u16; 10 * 10 * 4];
        for pixel in input.as_chunks_mut::<4>().0 {
            pixel[0] = 50000;
            pixel[1] = 30000;
            pixel[2] = 10000;
            pixel[3] = 65535;
        }

        let output = Resizer::new(&config).resize_u16(&input);
        assert_eq!(output.len(), 20 * 20 * 4);

        let center_start = (10 * 20 + 10) * 4;
        let px = &output[center_start..center_start + 4];
        assert!(
            (px[0] as i32 - 50000).unsigned_abs() <= 200,
            "R off: {} (expected ~50000)",
            px[0]
        );
    }

    #[test]
    fn test_resize_u16_rgb_3ch() {
        let config = ResizeConfig::builder(16, 16, 8, 8)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGB16_SRGB)
            .build();

        let mut input = vec![0u16; 16 * 16 * 3];
        for pixel in input.as_chunks_mut::<3>().0 {
            pixel[0] = 40000;
            pixel[1] = 20000;
            pixel[2] = 60000;
        }

        let output = Resizer::new(&config).resize_u16(&input);
        assert_eq!(output.len(), 8 * 8 * 3);

        for pixel in output.as_chunks::<3>().0 {
            assert!(
                (pixel[0] as i32 - 40000).unsigned_abs() <= 200,
                "R off: {}",
                pixel[0]
            );
        }
    }

    #[test]
    fn test_resize_u16_gray() {
        let config = ResizeConfig::builder(16, 16, 8, 8)
            .filter(Filter::Lanczos)
            .format(PixelFormat::GRAY16_SRGB)
            .build();

        let input = vec![50000u16; 16 * 16];
        let output = Resizer::new(&config).resize_u16(&input);
        assert_eq!(output.len(), 8 * 8);

        for &v in &output {
            assert!((v as i32 - 50000).unsigned_abs() <= 200, "Gray off: {}", v);
        }
    }
}
