#![cfg(feature = "nonseparable")]

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use core::sync::atomic::{AtomicUsize, Ordering};
use how_far::{Stop, StopReason, Unstoppable};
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
            for (width, height, linear) in [
                (61, 47, true),
                (9, 7, true),
                (23, 37, false),
                // Repeat x phases across the cached ellipse and 2× stencil.
                (15, 11, true),
                (62, 44, true),
            ] {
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

                resize.resize_into(source, dest, &Unstoppable).unwrap();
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
            resize.resize_into(source, dest, &Unstoppable).unwrap();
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
    let error = resize
        .resize_into(bg, dst, &StopAfterRows(AtomicUsize::new(0)))
        .unwrap_err();
    assert!(matches!(
        error.error(),
        ConvertResizeError::Stopped(StopReason::Cancelled)
    ));
    let bg = PixelView::from_bytes(&input, 32, 32, &cfg.input).unwrap();
    let dst = PixelViewMut::from_bytes(&mut out, 9, 9, &cfg.output).unwrap();
    resize.resize_into(bg, dst, &Unstoppable).unwrap();
    assert!(out.into_iter().all(|byte| byte == 255));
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
        resize.resize_into(src, dst, &Unstoppable).unwrap();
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
        resize.resize_into(src, dst, &Unstoppable).unwrap();
        assert!(output.into_iter().all(|v| v == 0.0));
    }
}

#[test]
fn nohalo_shared_grid_respects_budget_and_retry() {
    for (ow, oh) in [(77, 43), (74, 38)] {
        let (iw, ih) = (37, 19);
        let format = PixelFormat::RGBA8_SRGB;
        let cfg = ResizeConfig::builder(iw, ih, ow, oh)
            .format(format.clone())
            .build();
        let mut cached =
            NonSeparableResize::try_new(&cfg, NonSeparableFilter::NoHalo, LIMITS).unwrap();
        let tight =
            ConvertResizeLimits::new(2_000_000, cached.estimated_working_bytes() - 1, 100_000_000);
        let mut streamed =
            NonSeparableResize::try_new(&cfg, NonSeparableFilter::NoHalo, tight).unwrap();
        assert!(streamed.estimated_working_bytes() < cached.estimated_working_bytes());
        let input: Vec<_> = (0..iw * ih * 4)
            .map(|i| (i * 29 + i / 7 * 113) as u8)
            .collect();
        let source = || PixelView::from_bytes(&input, iw, ih, &format).unwrap();
        let mut actual = vec![0; (ow * oh * 4) as usize];
        let dst = PixelViewMut::from_bytes(&mut actual, ow, oh, &format).unwrap();
        assert!(
            cached
                .resize_into(source(), dst, &StopAfterRows(AtomicUsize::new(0)))
                .is_err()
        );
        let dst = PixelViewMut::from_bytes(&mut actual, ow, oh, &format).unwrap();
        cached.resize_into(source(), dst, &Unstoppable).unwrap();

        let mut expected = vec![0; actual.len()];
        let dst = PixelViewMut::from_bytes(&mut expected, ow, oh, &format).unwrap();
        streamed.resize_into(source(), dst, &Unstoppable).unwrap();
        assert_eq!(actual, expected);

        actual.fill(0);
        let dst = PixelViewMut::from_bytes(&mut actual, ow, oh, &format).unwrap();
        cached.resize_into(source(), dst, &Unstoppable).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn lohalo_opaque_lut_matches_the_generic_inverse_with_mixed_rows() {
    let input: Vec<u8> = (0..12)
        .flat_map(|y| {
            (0..256).flat_map(move |x| {
                [
                    x as u8,
                    (255 - x) as u8,
                    (x * 13 + y) as u8,
                    if y % 3 == 2 { (x * 17) as u8 } else { 255 },
                ]
            })
        })
        .collect();
    let format = PixelFormat::RGBA8_SRGB;
    for (ow, oh) in [(128, 6), (512, 24)] {
        for linear in [false, true] {
            let builder = ResizeConfig::builder(256, 12, ow, oh).format(format.clone());
            let cfg = if linear {
                builder.linear()
            } else {
                builder.srgb()
            }
            .build();
            let mut lut =
                NonSeparableResize::try_new(&cfg, NonSeparableFilter::LoHalo, LIMITS).unwrap();
            let tight =
                ConvertResizeLimits::new(2_000_000, lut.estimated_working_bytes() - 1, 100_000_000);
            let mut generic =
                NonSeparableResize::try_new(&cfg, NonSeparableFilter::LoHalo, tight).unwrap();
            assert!(generic.estimated_working_bytes() < lut.estimated_working_bytes());
            let mut expected = vec![0; (ow * oh * 4) as usize];
            let mut actual = expected.clone();
            for (plan, dst) in [(&mut generic, &mut expected), (&mut lut, &mut actual)] {
                let src = PixelView::from_bytes(&input, 256, 12, &format).unwrap();
                let dst = PixelViewMut::from_bytes(dst, ow, oh, &format).unwrap();
                plan.resize_into(src, dst, &Unstoppable).unwrap();
            }
            assert_eq!(expected, actual);
        }
    }
}

#[test]
fn lohalo_alpha_lookup_matches_the_generic_inverse_for_every_byte_pair() {
    let width = 256u32;
    let height = 258u32;
    let out_width = 127;
    let out_height = 119;
    let input: Vec<u8> = (0..height)
        .flat_map(|alpha| {
            (0..width).flat_map(move |c| {
                let alpha = alpha.min(255) as u8;
                [c as u8, (255 - c) as u8, (c * 13) as u8, alpha]
            })
        })
        .collect();
    let format = PixelFormat::RGBA8_SRGB;
    for linear in [false, true] {
        let builder =
            ResizeConfig::builder(width, height, out_width, out_height).format(format.clone());
        let cfg = if linear {
            builder.linear()
        } else {
            builder.srgb()
        }
        .build();
        let mut lut =
            NonSeparableResize::try_new(&cfg, NonSeparableFilter::LoHalo, LIMITS).unwrap();
        let tight =
            ConvertResizeLimits::new(2_000_000, lut.estimated_working_bytes() - 1, 100_000_000);
        let mut generic =
            NonSeparableResize::try_new(&cfg, NonSeparableFilter::LoHalo, tight).unwrap();
        assert_eq!(
            lut.estimated_working_bytes() - generic.estimated_working_bytes(),
            256 << 10
        );

        let mut expected = vec![0; (out_width * out_height * 4) as usize];
        let mut actual = expected.clone();
        for (plan, dst) in [(&mut generic, &mut expected), (&mut lut, &mut actual)] {
            let src = PixelView::from_bytes(&input, width, height, &format).unwrap();
            let dst = PixelViewMut::from_bytes(dst, out_width, out_height, &format).unwrap();
            plan.resize_into(src, dst, &Unstoppable).unwrap();
        }
        assert_eq!(expected, actual);
    }
}
