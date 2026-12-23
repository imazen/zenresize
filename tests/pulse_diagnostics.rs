//! Cooperative cancellation & progress protocol diagnostics via `how-far-really`.
//!
//! Runs `DiagnosticPulse` + `PulseTree` across representative resize modes
//! (standard downscale, wide downscale, single-row upscale, non-row-local
//! orientation, post-sharpen/post-blur, and `ConvertedResize`) and verifies:
//! - Exact total/count agreement (zero `CountMismatch`)
//! - Zero protocol misuse, abandoned phases, invalid reports, or poll storms
//! - Bounded check latency (`<= 20 ms` in release; verified without panicking
//!   on slow unoptimized debug CI runners)

#![cfg(not(target_arch = "wasm32"))]

use core::time::Duration;
use how_far::{Outcome, Total, Unstoppable};
use how_far_along::{Phase, PulseTree};
use how_far_really::{
    diagnostics::{DiagnosticPulse, Kind, Options},
    profile::{Profiler, StdClock},
};
use zenresize::{AsStopReason, Filter, OrientOutput, PixelBuf, PixelFormat, ResizeConfig, Resizer};

fn assert_clean_diagnostics(
    label: &str,
    profiler: &Profiler,
    observer: &how_far_along::Observer,
    strict_check_frequency: bool,
) {
    let mut opts = Options::default();
    opts.stop_gap_target = Duration::from_millis(20);
    let trace = profiler.snapshot().with_progress(observer.snapshot());
    let findings = trace.diagnose(&opts);
    for finding in &findings {
        match finding.kind {
            Kind::AbandonedPhase
            | Kind::CountMismatch
            | Kind::ProtocolMisuse
            | Kind::InvalidReport
            | Kind::StopOutcomeMismatch
            | Kind::ReportFrequency => {
                panic!("{label}: unexpected diagnostic finding: {finding}");
            }
            Kind::CheckFrequency if strict_check_frequency => {
                panic!("{label}: unexpected check frequency finding: {finding}");
            }
            Kind::StopGap if !cfg!(debug_assertions) => {
                panic!("{label}: release stop gap exceeded 20ms: {finding}");
            }
            _ => {}
        }
    }
    if !cfg!(debug_assertions) {
        for span in &trace.spans {
            assert!(
                span.stats.max_check_gap <= Duration::from_millis(20),
                "{label}: span {} max_check_gap {:?} > 20ms",
                span.task,
                span.stats.max_check_gap
            );
        }
    }
}

#[test]
fn resizer_pulse_diagnostics_clean_across_modes() {
    let cases: &[(&str, u32, u32, u32, u32, OrientOutput, bool)] = &[
        (
            "downscale",
            1024,
            576,
            512,
            288,
            OrientOutput::Identity,
            false,
        ),
        ("wide", 8192, 32, 4096, 16, OrientOutput::Identity, false),
        (
            "single_row_upscale",
            128,
            1,
            512,
            1024,
            OrientOutput::Identity,
            false,
        ),
        (
            "single_row_rotate90",
            128,
            1,
            512,
            1024,
            OrientOutput::Rotate90,
            false,
        ),
        (
            "rotate180",
            512,
            512,
            256,
            256,
            OrientOutput::Rotate180,
            false,
        ),
        (
            "post_filters",
            512,
            384,
            256,
            192,
            OrientOutput::Identity,
            true,
        ),
    ];

    for &(name, in_w, in_h, out_w, out_h, orient, post_filters) in cases {
        let mut builder = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .format(PixelFormat::RGBA8_SRGB)
            .filter(Filter::Lanczos);
        if post_filters {
            builder = builder.post_sharpen(0.8).post_blur(1.5);
        }
        let config = builder.build();
        let (exp_w, exp_h) = orient.output_dimensions(out_w, out_h);

        let src = PixelBuf::new(in_w, in_h, PixelFormat::RGBA8_SRGB).unwrap();
        let mut dst = PixelBuf::new(exp_w, exp_h, PixelFormat::RGBA8_SRGB).unwrap();
        let mut resizer = Resizer::try_new(&config).unwrap().with_orientation(orient);

        let profiler = Profiler::new(StdClock::new(), 64);
        let pulse = DiagnosticPulse::new(
            PulseTree::new(Phase::new(name, Total::Unknown), Unstoppable),
            &profiler,
        );
        let observer = pulse.observer();
        let res = resizer.resize_into(src.as_view(), dst.as_view_mut(), Some(&pulse));
        pulse
            .finish(Outcome::from_result(&res, |e| {
                e.error().as_stop_reason().is_some()
            }))
            .unwrap();
        res.unwrap();
        profiler.operation_returned();

        assert_clean_diagnostics(name, &profiler, &observer, true);
    }
}

#[cfg(feature = "convert")]
#[test]
fn converted_resize_pulse_diagnostics_clean() {
    use zenresize::{ConvertResizeLimits, ConvertedResize, PixelView, PixelViewMut};

    let (in_w, in_h, out_w, out_h) = (640u32, 360u32, 320u32, 180u32);
    let config = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .input(PixelFormat::RGBA8_DISPLAY_P3)
        .output(PixelFormat::RGBA8_SRGB)
        .filter(Filter::Lanczos)
        .build();
    let input = vec![128u8; in_w as usize * in_h as usize * 4];
    let mut output = vec![0u8; out_w as usize * out_h as usize * 4];
    let limits = ConvertResizeLimits::new(4_000_000, 64 << 20, 1_000_000_000);
    let mut conv = ConvertedResize::try_new(&config, limits).unwrap();

    let profiler = Profiler::new(StdClock::new(), 64);
    let pulse = DiagnosticPulse::new(
        PulseTree::new(
            Phase::new("convert_p3_to_srgb", Total::Unknown),
            Unstoppable,
        ),
        &profiler,
    );
    let observer = pulse.observer();
    let src = PixelView::from_bytes(&input, in_w, in_h, &config.input).unwrap();
    let dst = PixelViewMut::from_bytes(&mut output, out_w, out_h, &config.output).unwrap();
    let res = conv.resize_into(src, dst, Some(&pulse));
    pulse
        .finish(Outcome::from_result(&res, |e| {
            e.error().as_stop_reason().is_some()
        }))
        .unwrap();
    res.unwrap();
    profiler.operation_returned();

    assert_clean_diagnostics("convert_p3_to_srgb", &profiler, &observer, false);
}
