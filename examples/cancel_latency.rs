//! Profile the longest elapsed interval between cancellation checks.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use how_far::{Outcome, Unstoppable};
    use how_far_really::profile::{Profiler, SpanKind, StdClock};
    use zenresize::{Filter, PixelFormat, ResizeConfig, Resizer};

    let profiler = Profiler::new(StdClock::new(), 16);
    for (name, in_w, in_h, out_w, out_h, post) in [
        ("rgb8 downscale", 3840, 2160, 1920, 1080, false),
        ("rgb8 upscale", 1920, 1080, 3840, 2160, false),
        ("wide downscale", 32_768, 64, 16_384, 32, false),
        ("upscale single row", 256, 1, 1024, 4096, false),
        ("rgb8 4K sharpen and blur", 3840, 2160, 3840, 2160, true),
    ] {
        let mut config = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGB8_SRGB);
        if post {
            config = config.post_sharpen(0.8).post_blur(2.0);
        }
        let config = config.build();
        let input: Vec<_> = (0..in_w as usize * in_h as usize * 3)
            .map(|i| (i ^ (i >> 8)) as u8)
            .collect();
        let mut output = vec![0; out_w as usize * out_h as usize * 3];
        let mut resizer = Resizer::new(&config);
        for _ in 0..3 {
            let span = profiler.span(None, name, SpanKind::Work);
            let stop = span.instrument(Unstoppable);
            resizer.try_resize_into(&input, &mut output, &stop).unwrap();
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
