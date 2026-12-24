#![cfg(feature = "nonseparable")]

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use core::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use how_far::{Outcome, Total, Unstoppable};
use how_far::{Stop, StopOnly, StopReason};
#[cfg(not(target_arch = "wasm32"))]
use how_far_along::{Phase, PulseTree};
#[cfg(not(target_arch = "wasm32"))]
use how_far_really::{
    diagnostics::{DiagnosticPulse, Kind, Options},
    profile::{Profiler, StdClock},
};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};
use zenresize::{
    ConvertResizeError, ConvertResizeLimits, NonSeparableFilter, NonSeparableResize, ResizeConfig,
};

const LIMITS: ConvertResizeLimits = ConvertResizeLimits::new(2_000_000, 16 << 20, 100_000_000);
const FILTERS: [NonSeparableFilter; 2] = [NonSeparableFilter::NoHalo, NonSeparableFilter::LoHalo];

#[test]
fn nonseparable_float_stencils_are_exact_across_tiers_and_keep_stride() {
    let format = PixelFormat::RGBAF32_LINEAR;
    let input_width = 31;
    let input_height = 22;
    let source_stride = (input_width as usize + 5) * 4;
    let mut input = vec![f32::NAN; source_stride * input_height as usize];
    let mut state = 0xd885_8ed1u32;
    for row in input.chunks_mut(source_stride) {
        for sample in &mut row[..input_width as usize * 4] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *sample = (state & 1023) as f32 / 1023.0;
        }
    }
    let mut expected = Vec::new();
    let mut first = true;
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        let mut index = 0;
        for filter in FILTERS {
            for (width, height, linear) in [(61, 47, true), (9, 7, true), (23, 37, false)] {
                let stride = (width as usize + 7) * 4;
                let mut output = vec![f32::NAN; stride * height as usize];
                let mut cfg = ResizeConfig::builder(input_width, input_height, width, height)
                    .format(format.clone())
                    .build();
                cfg.linear = linear;
                let mut resize = NonSeparableResize::try_new(&cfg, filter, LIMITS).unwrap();
                let source = PixelView::new(
                    bytemuck::cast_slice(&input),
                    input_width,
                    input_height,
                    source_stride * 4,
                    &format,
                )
                .unwrap();
                let dest = PixelViewMut::new(
                    bytemuck::cast_slice_mut(&mut output),
                    width,
                    height,
                    stride * 4,
                    &format,
                )
                .unwrap();

                resize.resize_into(source, dest, None).unwrap();
                assert!(output.chunks(stride).all(|row| {
                    row[..width as usize * 4].iter().all(|v| v.is_finite())
                        && row[width as usize * 4..].iter().all(|v| v.is_nan())
                }));
                let witness = output.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                if first {
                    expected.push(witness);
                } else {
                    if let Some(pos) = witness
                        .iter()
                        .zip(&expected[index])
                        .position(|(a, b)| a != b)
                    {
                        panic!(
                            "{filter:?} {width}×{height}, sample {pos}: expected {:#010x}, got {:#010x}",
                            expected[index][pos], witness[pos]
                        );
                    }
                }
                index += 1;
            }
        }
        first = false;
    });
    eprintln!("{report}");
}

#[test]
fn resamples_opaque_rgb8_into_f16_and_gray16() {
    let (iw, ih, ow, oh) = (15, 11, 3, 7);
    let input = [255u8; 15 * 11 * 3];
    let mut cfg = ResizeConfig::builder(iw, ih, ow, oh).build();
    cfg.input = PixelFormat::RGB8_SRGB;
    for filter in FILTERS {
        for (format, code) in [
            (PixelFormat::RGBAF16_LINEAR, 0x3c00u16),
            (PixelFormat::GRAY16_SRGB, 65535),
        ] {
            cfg.output = format;
            let mut data =
                vec![0u16; ow as usize * oh as usize * (cfg.output.layout().bytes_per_pixel() / 2)];
            let source = PixelView::from_bytes(&input, iw, ih, &cfg.input).unwrap();
            let dest =
                PixelViewMut::from_bytes(bytemuck::cast_slice_mut(&mut data), ow, oh, &cfg.output)
                    .unwrap();
            let mut resize = NonSeparableResize::try_new(&cfg, filter, LIMITS).unwrap();
            resize.resize_into(source, dest, None).unwrap();
            assert!(
                data.iter().all(|&actual| actual == code),
                "{filter:?} {:?}",
                cfg.output
            );
        }
    }
}

struct StopAfterRows(AtomicUsize);
impl Stop for StopAfterRows {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.fetch_add(1, Ordering::Relaxed) < 8 {
            Ok(())
        } else {
            Err(StopReason::Cancelled)
        }
    }
}

#[test]
fn work_budget_and_cancellation_are_enforced() {
    let cfg = ResizeConfig::builder(32, 32, 9, 9)
        .format(PixelFormat::RGBA8_SRGB)
        .build();
    let tiny = ConvertResizeLimits::new(1_000, 1, 1);
    let error = NonSeparableResize::try_new(&cfg, NonSeparableFilter::NoHalo, tiny)
        .err()
        .unwrap();
    assert!(matches!(error.error(), ConvertResizeError::Limit));

    let mut resize = NonSeparableResize::try_new(&cfg, NonSeparableFilter::LoHalo, LIMITS).unwrap();
    let input = [255; 32 * 32 * 4];
    let mut out = [0; 9 * 9 * 4];
    let bg = PixelView::from_bytes(&input, 32, 32, &cfg.input).unwrap();
    let dst = PixelViewMut::from_bytes(&mut out, 9, 9, &cfg.output).unwrap();
    let stop = StopAfterRows(AtomicUsize::new(0));
    let pulse = StopOnly::borrowed(&stop);
    let error = resize.resize_into(bg, dst, Some(&pulse)).unwrap_err();
    assert!(matches!(
        error.error(),
        ConvertResizeError::Stopped(StopReason::Cancelled)
    ));
    let bg = PixelView::from_bytes(&input, 32, 32, &cfg.input).unwrap();
    let dst = PixelViewMut::from_bytes(&mut out, 9, 9, &cfg.output).unwrap();
    resize.resize_into(bg, dst, None).unwrap();
    assert!(out.into_iter().all(|byte| byte == 255));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn pulse_reports_completed_output_rows() {
    let (iw, ih, ow, oh) = (24, 18, 11, 9);
    let cfg = ResizeConfig::builder(iw, ih, ow, oh)
        .format(PixelFormat::RGBA8_SRGB)
        .build();
    let input = vec![127; iw as usize * ih as usize * 4];
    let mut output = vec![0; ow as usize * oh as usize * 4];
    let source = PixelView::from_bytes(&input, iw, ih, &cfg.input).unwrap();
    let dest = PixelViewMut::from_bytes(&mut output, ow, oh, &cfg.output).unwrap();
    let mut resize = NonSeparableResize::try_new(&cfg, NonSeparableFilter::NoHalo, LIMITS).unwrap();

    let profiler = Profiler::new(StdClock::new(), 64);
    let pulse = DiagnosticPulse::new(
        PulseTree::new(Phase::new("nonseparable", Total::Unknown), Unstoppable),
        &profiler,
    );
    let observer = pulse.observer();
    let result = resize.resize_into(source, dest, Some(&pulse));
    pulse
        .finish(Outcome::from_result(&result, |error| {
            matches!(error.error(), ConvertResizeError::Stopped(_))
        }))
        .unwrap();
    result.unwrap();
    profiler.operation_returned();

    let trace = profiler.snapshot().with_progress(observer.snapshot());
    let mut options = Options::default();
    options.stop_gap_target = Duration::from_millis(20);
    for finding in trace.diagnose(&options) {
        assert!(
            !matches!(
                finding.kind,
                Kind::AbandonedPhase
                    | Kind::CountMismatch
                    | Kind::ProtocolMisuse
                    | Kind::InvalidReport
                    | Kind::StopOutcomeMismatch
                    | Kind::ReportFrequency
            ),
            "unexpected pulse diagnostic: {finding}"
        );
    }
}

#[test]
fn matches_gegl_scale_size_for_opaque_srgb() {
    // GEGL 0.4.34, gegl:scale-size with clamp abyss and an 8-bit PNG sink.
    let input: Vec<u8> = (0..5)
        .flat_map(|y| {
            (0..7).flat_map(move |x| {
                [
                    (17 * x + 11 * y + 14) as u8,
                    (37 * x + 3 * y + 11) as u8,
                    (3 * x + 31 * y + 63) as u8,
                    255,
                ]
            })
        })
        .collect();
    for (filter, width, height, expected) in [
        (NonSeparableFilter::NoHalo, 13, 9, 0x3fe8_4bf2_5a18_d0db),
        (NonSeparableFilter::NoHalo, 3, 2, 0xe226_ac32_3370_8a80),
        (NonSeparableFilter::LoHalo, 13, 9, 0xa3f8_6ee0_699a_fc73),
        (NonSeparableFilter::LoHalo, 3, 2, 0xb582_2c72_6895_e8e2),
    ] {
        let format = PixelFormat::RGBA8_SRGB;
        let cfg = ResizeConfig::builder(7, 5, width, height)
            .format(format.clone())
            .build();
        let src = PixelView::from_bytes(&input, 7, 5, &format).unwrap();
        let mut output = vec![0; width as usize * height as usize * 4];
        let dst = PixelViewMut::from_bytes(&mut output, width, height, &format).unwrap();
        let mut resize = NonSeparableResize::try_new(&cfg, filter, LIMITS).unwrap();
        resize.resize_into(src, dst, None).unwrap();
        let witness = output
            .into_iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |state, byte| {
                (state ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            });
        assert_eq!(witness, expected, "{filter:?} {width}×{height}");
    }
}

#[test]
fn two_channel_transparent_input_discards_hidden_gray() {
    let mut cfg = ResizeConfig::builder(12, 11, 9, 7).build();
    cfg.input = PixelFormat::GRAYA8_SRGB;
    cfg.output = PixelFormat::RGBAF32_LINEAR;
    let input = [255u8, 0].repeat(12 * 11);
    for filter in FILTERS {
        let src = PixelView::from_bytes(&input, 12, 11, &cfg.input).unwrap();
        let mut output = [f32::NAN; 9 * 7 * 4];
        let dst = PixelViewMut::from_samples(&mut output, 9, 7, &cfg.output).unwrap();
        let mut resize = NonSeparableResize::try_new(&cfg, filter, LIMITS).unwrap();
        resize.resize_into(src, dst, None).unwrap();
        assert!(output.into_iter().all(|v| v == 0.0));
    }
}
