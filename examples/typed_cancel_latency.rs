//! Measure gaps between checks in the typed resize execution path.
//!
//! Run with `cargo run --release --features convert --example typed_cancel_latency`.
//! Measurement starts after the plan and views are prepared.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use how_far::{Outcome, Unstoppable};
    use how_far_really::profile::{Profiler, SpanKind, StdClock};
    use zenpixels::{PixelView, PixelViewMut};
    use zenresize::{ConvertResizeLimits, ConvertedResize, Filter, PixelFormat, ResizeConfig};

    let profiler = Profiler::new(StdClock::new(), 16);
    for (name, in_w, in_h, out_w, out_h, output_format) in [
        (
            "RGB8 downscale",
            3840,
            2160,
            1920,
            1080,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "RGB8 upscale",
            1920,
            1080,
            3840,
            2160,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "wide downscale",
            32_768,
            64,
            16_384,
            32,
            PixelFormat::RGB8_SRGB,
        ),
        (
            "upscale single row",
            256,
            1,
            1024,
            4096,
            PixelFormat::RGB8_SRGB,
        ),
        (
            // Exercise the typed conversion route on a large output.
            "RGB8 to RGBA8 downscale",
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
            let span = profiler.span(None, name, SpanKind::Work);
            let stop = span.instrument(Unstoppable);
            resizer.resize_into(source, dest, &stop).unwrap();
            span.finish(Outcome::Succeeded);
        }
    }
    for span in profiler.snapshot().spans {
        println!(
            "{}: {:?} max gap ({} checks)",
            span.task, span.stats.max_check_gap, span.stats.checks
        );
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}
