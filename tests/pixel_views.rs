//! Integration tests for zenpixels 0.6 carrier-native APIs (`PixelBuf`,
//! `PixelView`, `PixelViewMut`, `resize`, `resize_to_fit`, `ResizeConfig::from_view`,
//! `Resizer::resize`, `Resizer::resize_into`, `Resizer::with_orientation`,
//! `Resizer::with_mask`, metadata preservation, and `ResizeError`).

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use how_far::{Child, Execution, PhaseSpec, PlanError, Report, SharedPulse, Total};
use zenpixels::{BandSizing, ContentLightLevel, RowAlign};
use zenresize::{
    AsStopReason, ColorOrigin, Filter, FitMode, HdrMetadata, NoPulse, OrientOutput, Orientation,
    PixelBuf, PixelFormat, PixelView, PixelViewMut, Pulse, ResizeConfig, ResizeError, Resizer,
    RoundedRectMask, SolidBackground, Stop, StopOnly, StopReason, StreamingResize, Transfer,
};

fn pattern_rgba8(w: u32, h: u32) -> PixelBuf {
    let mut buf = PixelBuf::new(w, h, PixelFormat::RGBA8_SRGB).unwrap();
    for y in 0..h {
        let row = buf.row_mut(y);
        for x in 0..w {
            let off = x as usize * 4;
            row[off] = ((x * 7 + y * 13) % 256) as u8;
            row[off + 1] = ((x * 11 + y * 5 + 40) % 256) as u8;
            row[off + 2] = ((x * 3 + y * 17 + 80) % 256) as u8;
            row[off + 3] = 160 + ((x + y) % 96) as u8;
        }
    }
    buf
}

#[test]
fn oneshot_resize_and_resize_to_fit() {
    let src = pattern_rgba8(160, 90);

    let exact = zenresize::resize(src.as_view(), 80, 45, Filter::Lanczos, None).unwrap();
    assert_eq!(exact.size(), (80, 45));
    assert_eq!(exact.format(), &PixelFormat::RGBA8_SRGB);

    // Aspect-preserving Within fit (160x90 -> 80x45 inside 80x80)
    let fitted = zenresize::resize_to_fit(src.as_view(), 80, 80, Filter::Lanczos, None).unwrap();
    assert_eq!(fitted.size(), (80, 45));
    assert_eq!(
        fitted.as_contiguous_bytes().unwrap(),
        exact.as_contiguous_bytes().unwrap()
    );

    // Within never upscales when source already fits
    let no_upscale =
        zenresize::resize_to_fit(src.as_view(), 400, 400, Filter::Lanczos, None).unwrap();
    assert_eq!(no_upscale.size(), (160, 90));

    // Zero target dims return ConfigError without panicking
    let err0 = zenresize::resize(src.as_view(), 0, 45, Filter::Lanczos, None).unwrap_err();
    assert!(matches!(err0.error(), ResizeError::Config(_)));
    let err_fit =
        zenresize::resize_to_fit(src.as_view(), 0, 80, Filter::Lanczos, None).unwrap_err();
    assert!(matches!(err_fit.error(), ResizeError::Config(_)));

    // Unsupported native format (F16) returns ConfigError cleanly
    let f16_buf = PixelBuf::new(8, 8, PixelFormat::RGBAF16_LINEAR).unwrap();
    let err_f16 = zenresize::resize(f16_buf.as_view(), 4, 4, Filter::Lanczos, None).unwrap_err();
    assert!(matches!(err_f16.error(), ResizeError::Config(_)));
}

#[test]
fn from_view_and_resizer_match_streaming_across_depths() {
    let src_u8 = pattern_rgba8(32, 24);
    let mut src_u16 = PixelBuf::new(32, 24, PixelFormat::RGBA16_SRGB).unwrap();
    for y in 0..24 {
        let s = src_u8.row(y);
        let d = src_u16.try_cow_row_samples_mut::<u16>(y).unwrap();
        for (o, &b) in d.iter_mut().zip(s) {
            *o = b as u16 * 257;
        }
    }
    let mut src_f32 = PixelBuf::new(32, 24, PixelFormat::RGBAF32_LINEAR).unwrap();
    for y in 0..24 {
        let s = src_u8.row(y);
        let d = src_f32.try_cow_row_samples_mut::<f32>(y).unwrap();
        for (o, &b) in d.iter_mut().zip(s) {
            *o = b as f32 / 255.0;
        }
    }

    let out_formats = [
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGBA16_SRGB,
        PixelFormat::RGBAF32_LINEAR,
    ];

    for src in [&src_u8, &src_u16, &src_f32] {
        for out_fmt in &out_formats {
            let config = ResizeConfig::from_view(&src.as_view(), 16, 12)
                .filter(Filter::Lanczos)
                .output(out_fmt.clone())
                .build();
            let mut resizer = Resizer::try_new(&config).unwrap();
            let out_buf = resizer.resize(src.as_view(), None).unwrap();
            assert_eq!(out_buf.size(), (16, 12));
            assert_eq!(out_buf.format(), out_fmt);

            // Compare bit-for-bit with StreamingResize
            let mut stream = StreamingResize::try_new(&config).unwrap();
            let mut expected = PixelBuf::new(16, 12, out_fmt.clone()).unwrap();
            let mut out_y = 0u32;
            let drain = |stream: &mut StreamingResize, expected: &mut PixelBuf, out_y: &mut u32| {
                while *out_y < 12 {
                    let ok = match out_fmt.layout().sample() {
                        zenresize::SampleType::U8 => {
                            stream.next_output_row_into(expected.row_mut(*out_y))
                        }
                        zenresize::SampleType::U16 => stream.next_output_row_u16_into(
                            expected.try_cow_row_samples_mut::<u16>(*out_y).unwrap(),
                        ),
                        _ => stream.next_output_row_f32_into(
                            expected.try_cow_row_samples_mut::<f32>(*out_y).unwrap(),
                        ),
                    };
                    if !ok {
                        break;
                    }
                    *out_y += 1;
                }
            };
            for y in 0..24 {
                match src.format().layout().sample() {
                    zenresize::SampleType::U8 => stream.push_row(src.row(y)).unwrap(),
                    zenresize::SampleType::U16 => stream
                        .push_row_u16(src.row_samples::<u16>(y).unwrap())
                        .unwrap(),
                    _ => stream
                        .push_row_f32(src.row_samples::<f32>(y).unwrap())
                        .unwrap(),
                }
                drain(&mut stream, &mut expected, &mut out_y);
            }
            stream.finish();
            drain(&mut stream, &mut expected, &mut out_y);
            assert_eq!(out_y, 12);
            assert_eq!(
                out_buf.as_contiguous_bytes().unwrap(),
                expected.as_contiguous_bytes().unwrap()
            );
        }
    }
}

#[test]
fn strided_views_preserve_padding_and_banded_buffers_work() {
    let src = pattern_rgba8(24, 18);
    let in_stride = 24 * 4 + 16;
    let out_stride = 12 * 4 + 20;
    let mut in_raw = vec![0xA5u8; in_stride * 18];
    for y in 0..18 {
        in_raw[y as usize * in_stride..y as usize * in_stride + 24 * 4].copy_from_slice(src.row(y));
    }
    let mut out_raw = vec![0x5Au8; out_stride * 9];

    let fmt = PixelFormat::RGBA8_SRGB;
    let src_view = PixelView::new(&in_raw, 24, 18, in_stride, &fmt).unwrap();
    let dst_view = PixelViewMut::new(&mut out_raw, 12, 9, out_stride, &fmt).unwrap();

    let cfg = ResizeConfig::from_view(&src_view, 12, 9)
        .filter(Filter::Lanczos)
        .build();
    let mut resizer = Resizer::try_new(&cfg).unwrap();
    resizer.resize_into(src_view, dst_view, None).unwrap();

    let expected = resizer.resize(src.as_view(), None).unwrap();
    for y in 0..9usize {
        let row = &out_raw[y * out_stride..(y + 1) * out_stride];
        assert_eq!(&row[..12 * 4], expected.row(y as u32));
        assert!(
            row[12 * 4..].iter().all(|&b| b == 0x5A),
            "destination row padding corrupted on row {y}"
        );
    }

    // Multi-band PixelBuf input and output
    let mut banded_in = PixelBuf::new_banded_aligned(
        24,
        18,
        PixelFormat::RGBA8_SRGB,
        RowAlign::Cache64,
        BandSizing::RowsPerBand(5),
    )
    .unwrap();
    assert!(banded_in.band_count() > 1);
    for y in 0..18 {
        banded_in.row_mut(y).copy_from_slice(src.row(y));
    }
    let mut banded_out = PixelBuf::new_banded_aligned(
        12,
        9,
        PixelFormat::RGBA8_SRGB,
        RowAlign::Cache64,
        BandSizing::RowsPerBand(4),
    )
    .unwrap();
    assert!(banded_out.band_count() > 1);

    resizer
        .resize_into(banded_in.as_view(), banded_out.as_view_mut(), None)
        .unwrap();
    for y in 0..9 {
        assert_eq!(banded_out.row(y), expected.row(y));
    }
}

#[test]
fn resizer_orientation_padding_composite_mask_and_metadata() {
    let mut hdr = HdrMetadata::default();
    hdr.content_light_level = Some(ContentLightLevel {
        max_content_light_level: 1000,
        max_frame_average_light_level: 300,
    });
    let origin = ColorOrigin::assumed();

    let src = pattern_rgba8(20, 14)
        .with_orientation(Orientation::Rotate90)
        .with_hdr(hdr.clone())
        .with_origin(origin.clone());

    // 1. Storage-order resize (identity Resizer) preserves orientation, hdr, origin
    let cfg = ResizeConfig::from_view(&src.as_view(), 10, 7)
        .filter(Filter::Lanczos)
        .build();
    let kept = Resizer::try_new(&cfg)
        .unwrap()
        .resize(src.as_view(), None)
        .unwrap();
    assert_eq!(kept.size(), (10, 7));
    assert_eq!(kept.orientation(), Orientation::Rotate90);
    assert_eq!(kept.hdr_ref(), Some(&hdr));
    assert_eq!(kept.origin(), &origin);

    // 2. Baking orientation on Resizer accepts zenpixels::Orientation directly,
    //    swaps dimensions for Rotate90, and resets output orientation to Identity.
    for orient in Orientation::ALL {
        let cfg = ResizeConfig::from_view(&src.as_view(), 10, 7)
            .filter(Filter::Lanczos)
            .padding(1, 2, 3, 4)
            .build();
        let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
        let mask = RoundedRectMask::uniform(10, 7, 2.0);
        let mut resizer = Resizer::with_background(&cfg, bg)
            .unwrap()
            .with_mask(mask)
            .with_orientation(orient);
        assert_eq!(Orientation::from(resizer.orientation()), orient);
        let out = resizer.resize(src.as_view(), None).unwrap();
        let (exp_w, exp_h) = orient.output_dimensions(10 + 2 + 4, 7 + 1 + 3);
        assert_eq!(out.size(), (exp_w, exp_h));
        if orient.is_identity() {
            assert_eq!(out.orientation(), Orientation::Rotate90);
        } else {
            assert_eq!(out.orientation(), Orientation::Identity);
        }
    }

    // 3. Changing transfer clears ColorOrigin, keeps HdrMetadata on linear output
    let lin_cfg = ResizeConfig::from_view(&src.as_view(), 10, 7)
        .output(PixelFormat::RGBAF32_LINEAR)
        .build();
    let lin = Resizer::try_new(&lin_cfg)
        .unwrap()
        .resize(src.as_view(), None)
        .unwrap();
    assert_eq!(lin.hdr_ref(), Some(&hdr));
    assert_eq!(lin.format().transfer(), Some(Transfer::Linear));
}

#[test]
fn u16_post_sharpen_and_post_blur_apply_on_view_resize() {
    let mut src = PixelBuf::new(24, 24, PixelFormat::RGBA16_SRGB).unwrap();
    for y in 0..24 {
        let row = src.try_cow_row_samples_mut::<u16>(y).unwrap();
        for x in 0..24 {
            let v: u16 = if x < 12 { 10_000 } else { 55_000 };
            let off = x as usize * 4;
            row[off] = v;
            row[off + 1] = v;
            row[off + 2] = v;
            row[off + 3] = 65535;
        }
    }

    let plain_cfg = ResizeConfig::from_view(&src.as_view(), 12, 12)
        .filter(Filter::Lanczos)
        .build();
    let sharp_cfg = ResizeConfig::from_view(&src.as_view(), 12, 12)
        .filter(Filter::Lanczos)
        .post_sharpen(0.8)
        .build();
    let blur_cfg = ResizeConfig::from_view(&src.as_view(), 12, 12)
        .filter(Filter::Lanczos)
        .post_blur(1.5)
        .build();

    let plain = Resizer::try_new(&plain_cfg)
        .unwrap()
        .resize(src.as_view(), None)
        .unwrap();
    let sharp = Resizer::try_new(&sharp_cfg)
        .unwrap()
        .resize(src.as_view(), None)
        .unwrap();
    let blur = Resizer::try_new(&blur_cfg)
        .unwrap()
        .resize(src.as_view(), None)
        .unwrap();

    assert_ne!(
        plain.as_contiguous_bytes().unwrap(),
        sharp.as_contiguous_bytes().unwrap()
    );
    assert_ne!(
        plain.as_contiguous_bytes().unwrap(),
        blur.as_contiguous_bytes().unwrap()
    );
}

#[test]
fn view_mismatch_errors_do_not_panic() {
    let src = pattern_rgba8(16, 12);
    let cfg = ResizeConfig::from_view(&src.as_view(), 8, 6)
        .fit(FitMode::Stretch, 8, 6)
        .build();
    let mut resizer = Resizer::try_new(&cfg).unwrap();

    // Wrong input dims
    let wrong_dims = pattern_rgba8(12, 12);
    assert!(matches!(
        resizer
            .resize(wrong_dims.as_view(), None)
            .unwrap_err()
            .error(),
        ResizeError::ViewMismatch(_)
    ));

    // Wrong input format
    let wrong_fmt = PixelBuf::new(16, 12, PixelFormat::RGB8_SRGB).unwrap();
    assert!(matches!(
        resizer
            .resize(wrong_fmt.as_view(), None)
            .unwrap_err()
            .error(),
        ResizeError::ViewMismatch(_)
    ));

    // Wrong output dims
    let mut wrong_out = PixelBuf::new(6, 6, PixelFormat::RGBA8_SRGB).unwrap();
    assert!(matches!(
        resizer
            .resize_into(src.as_view(), wrong_out.as_view_mut(), None)
            .unwrap_err()
            .error(),
        ResizeError::ViewMismatch(_)
    ));

    // Wrong output format
    let mut wrong_out_fmt = PixelBuf::new(8, 6, PixelFormat::RGB8_SRGB).unwrap();
    assert!(matches!(
        resizer
            .resize_into(src.as_view(), wrong_out_fmt.as_view_mut(), None)
            .unwrap_err()
            .error(),
        ResizeError::ViewMismatch(_)
    ));
}

struct StopAfter {
    limit: usize,
    checks: AtomicUsize,
}

impl StopAfter {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            checks: AtomicUsize::new(0),
        }
    }
}

impl Stop for StopAfter {
    fn check(&self) -> Result<(), StopReason> {
        if self.checks.fetch_add(1, Ordering::Relaxed) < self.limit {
            Ok(())
        } else {
            Err(StopReason::Cancelled)
        }
    }
}

struct CountingPulse {
    total: AtomicU64,
    advanced: AtomicU64,
    checks: AtomicUsize,
    limit: usize,
}

impl CountingPulse {
    fn unlimited() -> Self {
        Self::stop_after(usize::MAX)
    }

    fn stop_after(limit: usize) -> Self {
        Self {
            total: AtomicU64::new(0),
            advanced: AtomicU64::new(0),
            checks: AtomicUsize::new(0),
            limit,
        }
    }
}

impl Stop for CountingPulse {
    fn check(&self) -> Result<(), StopReason> {
        if self.checks.fetch_add(1, Ordering::Relaxed) < self.limit {
            Ok(())
        } else {
            Err(StopReason::Cancelled)
        }
    }
}

impl Report for CountingPulse {
    fn advance(&self, units: u64) {
        self.advanced.fetch_add(units, Ordering::Relaxed);
    }

    fn may_report(&self) -> bool {
        true
    }
}

impl Pulse for CountingPulse {
    fn set_total(&self, total: Total) -> Result<(), PlanError> {
        if let Total::Exact(n) = total {
            self.total.store(n, Ordering::Relaxed);
        }
        Ok(())
    }

    fn split(
        &self,
        execution: Execution,
        parts: &[PhaseSpec<'_>],
    ) -> Result<Vec<Child<'_>>, PlanError> {
        NoPulse.split(execution, parts)
    }

    fn share(&self) -> Result<SharedPulse, PlanError> {
        Err(PlanError::NotShareable)
    }
}

#[test]
fn pulse_pre_cancellation_and_reuse_across_carrier_entry_points() {
    let src = pattern_rgba8(64, 48);
    let stop0 = StopAfter::new(0);
    let cancelled = StopOnly::borrowed(&stop0);

    let err =
        zenresize::resize(src.as_view(), 32, 24, Filter::Lanczos, Some(&cancelled)).unwrap_err();
    assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));
    assert!(!format!("{}", err.error()).is_empty());

    let stop0b = StopAfter::new(0);
    let cancelled_b = StopOnly::borrowed(&stop0b);
    let err = zenresize::resize_to_fit(src.as_view(), 32, 32, Filter::Lanczos, Some(&cancelled_b))
        .unwrap_err();
    assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));

    let cfg = ResizeConfig::from_view(&src.as_view(), 32, 24)
        .filter(Filter::Lanczos)
        .build();
    let mut resizer = Resizer::try_new(&cfg).unwrap();

    let stop0c = StopAfter::new(0);
    let cancelled_c = StopOnly::borrowed(&stop0c);
    let err = resizer
        .resize(src.as_view(), Some(&cancelled_c))
        .unwrap_err();
    assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));

    // Destination bytes remain completely untouched on entry cancellation
    let fmt = PixelFormat::RGBA8_SRGB;
    let mut raw = vec![0xA5u8; 32 * 24 * 4];
    let dst = PixelViewMut::from_bytes(&mut raw, 32, 24, &fmt).unwrap();
    let stop0d = StopAfter::new(0);
    let cancelled_d = StopOnly::borrowed(&stop0d);
    let err = resizer
        .resize_into(src.as_view(), dst, Some(&cancelled_d))
        .unwrap_err();
    assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));
    assert!(raw.iter().all(|&b| b == 0xA5));

    // Subsequent call with None succeeds cleanly
    let dst = PixelViewMut::from_bytes(&mut raw, 32, 24, &fmt).unwrap();
    resizer.resize_into(src.as_view(), dst, None).unwrap();
    let fresh = Resizer::try_new(&cfg)
        .unwrap()
        .resize(src.as_view(), None)
        .unwrap();
    assert_eq!(raw.as_slice(), fresh.as_contiguous_bytes().unwrap());
}

#[test]
fn pulse_mid_stream_cancellation_and_exact_progress_across_modes() {
    // 1. Standard multi-row resize (512x512 -> 256x256, ~327k work units)
    {
        let src = pattern_rgba8(512, 512);
        let cfg = ResizeConfig::from_view(&src.as_view(), 256, 256)
            .filter(Filter::Lanczos)
            .build();
        let mut resizer = Resizer::try_new(&cfg).unwrap();

        let mid = CountingPulse::stop_after(3);
        let err = resizer.resize(src.as_view(), Some(&mid)).unwrap_err();
        assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));

        let observer = CountingPulse::unlimited();
        let out = resizer.resize(src.as_view(), Some(&observer)).unwrap();
        let fresh = Resizer::try_new(&cfg)
            .unwrap()
            .resize(src.as_view(), None)
            .unwrap();
        assert_eq!(
            out.as_contiguous_bytes().unwrap(),
            fresh.as_contiguous_bytes().unwrap()
        );
        let total = observer.total.load(Ordering::Relaxed);
        let advanced = observer.advanced.load(Ordering::Relaxed);
        assert!(total > 0);
        assert_eq!(advanced, total);
    }

    // 2. Single-row upscale with non-row-local Rotate90 (64x1 -> 256x1024)
    {
        let src = pattern_rgba8(64, 1);
        let cfg = ResizeConfig::from_view(&src.as_view(), 256, 1024)
            .filter(Filter::Box)
            .build();
        let mut resizer = Resizer::try_new(&cfg)
            .unwrap()
            .with_orientation(OrientOutput::Rotate90);

        let mid = CountingPulse::stop_after(3);
        let err = resizer.resize(src.as_view(), Some(&mid)).unwrap_err();
        assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));

        let observer = CountingPulse::unlimited();
        let out = resizer.resize(src.as_view(), Some(&observer)).unwrap();
        assert_eq!(out.size(), (1024, 256));
        let fresh = Resizer::try_new(&cfg)
            .unwrap()
            .with_orientation(OrientOutput::Rotate90)
            .resize(src.as_view(), None)
            .unwrap();
        assert_eq!(
            out.as_contiguous_bytes().unwrap(),
            fresh.as_contiguous_bytes().unwrap()
        );
        let total = observer.total.load(Ordering::Relaxed);
        let advanced = observer.advanced.load(Ordering::Relaxed);
        assert!(total > 0);
        assert_eq!(advanced, total);
    }

    // 3. Post-sharpen + post-blur (256x256 -> 128x128)
    {
        let src = pattern_rgba8(256, 256);
        let cfg = ResizeConfig::from_view(&src.as_view(), 128, 128)
            .filter(Filter::Lanczos)
            .post_sharpen(0.8)
            .post_blur(1.5)
            .build();
        let mut resizer = Resizer::try_new(&cfg).unwrap();

        let mid = CountingPulse::stop_after(5);
        let err = resizer.resize(src.as_view(), Some(&mid)).unwrap_err();
        assert_eq!(err.error().as_stop_reason(), Some(StopReason::Cancelled));

        let observer = CountingPulse::unlimited();
        let out = resizer.resize(src.as_view(), Some(&observer)).unwrap();
        let fresh = Resizer::try_new(&cfg)
            .unwrap()
            .resize(src.as_view(), None)
            .unwrap();
        assert_eq!(
            out.as_contiguous_bytes().unwrap(),
            fresh.as_contiguous_bytes().unwrap()
        );
        let total = observer.total.load(Ordering::Relaxed);
        let advanced = observer.advanced.load(Ordering::Relaxed);
        assert!(total > 0);
        assert_eq!(advanced, total);
    }
}
