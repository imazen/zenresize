//! Measure checkpoint gaps and diagnostics in both core `Resizer` and
//! `ConvertedResize` execution paths.
//!
//! Run with `cargo run --release --features convert --example typed_cancel_latency`.
//! Measurement starts after the plan and views are prepared.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use how_far::{Outcome, Total, Unstoppable};
    use how_far_along::{Phase, PulseTree};
    use how_far_really::{
        diagnostics::DiagnosticPulse,
        profile::{Profiler, StdClock},
    };
    use zenpixels::{PixelView, PixelViewMut};
    use zenresize::{
        AsStopReason, ConvertResizeLimits, ConvertedResize, Filter, OrientOutput, PixelFormat,
        ResizeConfig, Resizer,
    };

    let profiler = Profiler::new(StdClock::new(), 128);

    // 1. ConvertedResize scenarios
    for (name, in_w, in_h, out_w, out_h, output_format) in [
        (
            "ConvertedResize RGB8 downscale",
            3840,
            2160,
            1920,
            1080,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "ConvertedResize RGB8 upscale",
            1920,
            1080,
            3840,
            2160,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "ConvertedResize wide downscale",
            32_768,
            64,
            16_384,
            32,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "ConvertedResize upscale single row",
            256,
            1,
            1024,
            4096,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "ConvertedResize RGB8 to RGBA8 downscale",
            3840,
            2160,
            1920,
            1080,
            PixelFormat::RGBA8_SRGB,
        ),
    ] {
        let config = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .input(PixelFormat::RGB8_SRGB)
            .output(output_format)
            .filter(Filter::Lanczos)
            .build();
        let input: Vec<_> = (0..in_w as usize * in_h as usize * 3)
            .map(|i| (i ^ (i >> 8)) as u8)
            .collect();
        let mut output =
            vec![0; out_w as usize * out_h as usize * config.output.layout().bytes_per_pixel()];
        let limits = ConvertResizeLimits::new(9_000_000, 256 << 20, 1_000_000_000);
        let mut resizer = ConvertedResize::try_new(&config, limits).unwrap();
        for _ in 0..3 {
            let source = PixelView::from_bytes(&input, in_w, in_h, &config.input).unwrap();
            let dest = PixelViewMut::from_bytes(&mut output, out_w, out_h, &config.output).unwrap();
            let pulse = DiagnosticPulse::new(
                PulseTree::new(Phase::new(name, Total::Unknown), Unstoppable),
                &profiler,
            );
            let res = resizer.resize_into(source, dest, Some(&pulse));
            pulse
                .finish(Outcome::from_result(&res, |e| {
                    e.error().as_stop_reason().is_some()
                }))
                .unwrap();
            res.unwrap();
        }
    }

    // 2. Core Resizer scenarios (4K, wide, single-row upscale, Rotate90, post-filters)
    for (name, in_w, in_h, out_w, out_h, orient, post_filters) in [
        (
            "Resizer RGBA8 4K->1080p",
            3840u32,
            2160u32,
            1920u32,
            1080u32,
            OrientOutput::Identity,
            false,
        ),
        (
            "Resizer RGBA8 4K->1080p Rotate90",
            3840,
            2160,
            1920,
            1080,
            OrientOutput::Rotate90,
            false,
        ),
        (
            "Resizer RGBA8 wide downscale",
            32_768,
            64,
            16_384,
            32,
            OrientOutput::Identity,
            false,
        ),
        (
            "Resizer RGBA8 single-row upscale Rotate90",
            256,
            1,
            1024,
            4096,
            OrientOutput::Rotate90,
            false,
        ),
        (
            "Resizer RGBA8 1080p post_sharpen+blur",
            1920,
            1080,
            960,
            540,
            OrientOutput::Identity,
            true,
        ),
    ] {
        let mut builder = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .format(PixelFormat::RGBA8_SRGB)
            .filter(Filter::Lanczos);
        if post_filters {
            builder = builder.post_sharpen(0.8).post_blur(1.5);
        }
        let config = builder.build();
        let (exp_w, exp_h) = orient.output_dimensions(out_w, out_h);
        let input: Vec<u8> = (0..in_w as usize * in_h as usize * 4)
            .map(|i| (i ^ (i >> 8)) as u8)
            .collect();
        let mut output = vec![0u8; exp_w as usize * exp_h as usize * 4];
        let mut resizer = Resizer::try_new(&config).unwrap().with_orientation(orient);
        for _ in 0..3 {
            let source = PixelView::from_bytes(&input, in_w, in_h, &config.input).unwrap();
            let dest = PixelViewMut::from_bytes(&mut output, exp_w, exp_h, &config.output).unwrap();
            let pulse = DiagnosticPulse::new(
                PulseTree::new(Phase::new(name, Total::Unknown), Unstoppable),
                &profiler,
            );
            let res = resizer.resize_into(source, dest, Some(&pulse));
            pulse
                .finish(Outcome::from_result(&res, |e| {
                    e.error().as_stop_reason().is_some()
                }))
                .unwrap();
            res.unwrap();
        }
    }

    let snapshot = profiler.snapshot();
    for span in &snapshot.spans {
        println!(
            "{}: {:?} max gap ({} checks, {} reports)",
            span.task, span.stats.max_check_gap, span.stats.checks, span.stats.reports
        );
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}
