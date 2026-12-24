#![cfg(feature = "convert")]

use core::sync::atomic::{AtomicUsize, Ordering};
use how_far::{AsStopReason, Stop, StopOnly, StopReason};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};
use zenresize::{
    ConvertResizeError, ConvertResizeLimits, ConvertedResize, Filter, ResizeConfig, StreamingResize,
};

const LIMITS: ConvertResizeLimits = ConvertResizeLimits::new(1_000_000, 16 << 20, 100_000_000);

fn views<'a>(
    input: &'a [u8],
    output: &'a mut [u8],
    config: &'a ResizeConfig,
) -> (PixelView<'a>, PixelViewMut<'a>) {
    (
        PixelView::from_bytes(input, config.in_width, config.in_height, &config.input).unwrap(),
        PixelViewMut::from_bytes(output, config.out_width, config.out_height, &config.output)
            .unwrap(),
    )
}

#[test]
fn strided_bgra_into_rgba16_crosses_conversion_strip_boundaries() {
    const WIDTH: u32 = 2051;
    const HEIGHT: u32 = 2;
    let input_fmt = PixelFormat::BGRA8_SRGB;
    let output_fmt = PixelFormat::RGBA16_SRGB;
    let mut config = ResizeConfig::builder(WIDTH, HEIGHT, WIDTH, HEIGHT)
        .filter(Filter::Box)
        .build();
    config.input = input_fmt;
    config.output = output_fmt;

    let width = WIDTH as usize;
    let in_stride = width * 4 + 11;
    let out_stride = width * 8 + 18;
    let mut input = vec![0xce; in_stride * HEIGHT as usize];
    let mut output = vec![0xc8; out_stride * HEIGHT as usize];
    for (y, row) in input.chunks_exact_mut(in_stride).enumerate() {
        for (x, pixel) in row[..width * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            *pixel = if (x + y) % 2 == 0 {
                [0, 255, 0, 255]
            } else {
                [255, 0, 0, 255]
            };
        }
    }
    let source = PixelView::new(&input, WIDTH, HEIGHT, in_stride, &config.input).unwrap();
    let dest = PixelViewMut::new(&mut output, WIDTH, HEIGHT, out_stride, &config.output).unwrap();
    let mut converter = ConvertedResize::try_new(&config, LIMITS).unwrap();
    assert!(converter.estimated_working_bytes() < 16 << 20);
    converter.resize_into(source, dest, None).unwrap();
    for (y, row) in output.chunks_exact(out_stride).enumerate() {
        for (x, pixel) in row[..width * 8].as_chunks::<8>().0.iter().enumerate() {
            let expected = if (x + y) % 2 == 0 {
                [0, 0, 255, 255, 0, 0, 255, 255]
            } else {
                [0, 0, 0, 0, 255, 255, 255, 255]
            };
            assert_eq!(*pixel, expected);
        }
        assert_eq!(row[width * 8..], [0xc8; 18]);
    }
}

#[test]
fn native_rgba8_keeps_the_streaming_selector_and_output() {
    let config = ResizeConfig::builder(129, 5, 61, 3)
        .format(PixelFormat::RGBA8_SRGB)
        .srgb()
        .build();
    let input = (0..129 * 5 * 4)
        .map(|i| (i ^ (i >> 7)) as u8)
        .collect::<Vec<_>>();
    let mut stream = StreamingResize::new(&config);
    let mut expected = Vec::new();
    for row in input.as_chunks::<{ 129 * 4 }>().0 {
        stream.push_row(row).unwrap();
        while let Some(out) = stream.next_output_row() {
            expected.extend_from_slice(out);
        }
    }
    stream.finish();
    while let Some(out) = stream.next_output_row() {
        expected.extend_from_slice(out);
    }
    let mut actual = vec![0; 61 * 3 * 4];
    let (src, dst) = views(&input, &mut actual, &config);
    let mut converter = ConvertedResize::try_new(&config, LIMITS).unwrap();
    converter.resize_into(src, dst, None).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn untrusted_resource_budgets_are_checked_before_allocation() {
    let config = ResizeConfig::builder(1920, 1080, 960, 540).build();
    let limits = ConvertResizeLimits::new(10_000, 256 << 20, 1_000_000_000);
    assert!(matches!(
        ConvertedResize::try_new(&config, limits)
            .err()
            .unwrap()
            .error(),
        ConvertResizeError::Limit
    ));
    let config = ResizeConfig::builder(20_000, 1, 1, 1)
        .filter(Filter::Lanczos)
        .build();
    assert!(matches!(
        ConvertedResize::try_new(&config, LIMITS)
            .err()
            .unwrap()
            .error(),
        ConvertResizeError::Limit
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

#[test]
fn cancelled_conversion_can_reuse_the_plan() {
    let width = 2051;
    let height = 4;
    let mut config = ResizeConfig::builder(width, height, width, height)
        .filter(Filter::Box)
        .build();
    config.input = PixelFormat::BGRA8_SRGB;
    config.output = PixelFormat::RGBA8_SRGB;
    let image_len = width as usize * height as usize * 4;
    let input = vec![255; image_len];
    let mut output = vec![0xab; image_len];
    let mut resizer = ConvertedResize::try_new(&config, LIMITS).unwrap();
    let (src, dst) = views(&input, &mut output, &config);
    let stop = StopAfter::new(4);
    let stop_pulse = StopOnly::borrowed(&stop);
    let err = resizer
        .resize_into(src, dst, Some(&stop_pulse))
        .unwrap_err();
    assert!(matches!(
        err.error(),
        ConvertResizeError::Stopped(StopReason::Cancelled)
    ));

    let (src, dst) = views(&input, &mut output, &config);
    resizer.resize_into(src, dst, None).unwrap();
    assert!(output.iter().all(|&v| v == 255));
}

#[test]
fn converted_integer_output_matches_forced_scalar() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    let mut cfg = ResizeConfig::builder(223, 73, 116, 51)
        .filter(Filter::Lanczos)
        .build();
    cfg.input = PixelFormat::BGRA8_SRGB;
    cfg.output = PixelFormat::RGBA16_SRGB;
    let mut state = 0x2e52_391bu32;
    let input: Vec<_> = (0..223 * 73 * 4)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let mut reference: Vec<u16> = Vec::new();
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        let mut result = vec![0u16; 116 * 51 * 4];
        let (src, dst) = views(&input, bytemuck::cast_slice_mut(&mut result), &cfg);
        ConvertedResize::try_new(&cfg, LIMITS)
            .unwrap()
            .resize_into(src, dst, None)
            .unwrap();
        if reference.is_empty() {
            reference = result;
        } else if let Some(i) = reference.iter().zip(&result).position(|(r, a)| r != a) {
            panic!("sample {i}: expected {}, got {}", reference[i], result[i]);
        }
    });
    eprintln!("{report}");
}

#[test]
fn same_semantics_swizzles_match_native_rgba() {
    let width = 39;
    let height = 13;
    let out_width = 21;
    let out_height = 8;
    let rgba: Vec<u8> = (0..width * height * 4)
        .map(|n| (n ^ (n >> 3)) as u8)
        .collect();
    let mut bgra = rgba.clone();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    for linear in [true, false] {
        let mut config = ResizeConfig::builder(width, height, out_width, out_height)
            .format(PixelFormat::RGBA8_SRGB)
            .filter(Filter::Lanczos)
            .build();
        config.linear = linear;
        let mut expected = vec![0; (out_width * out_height * 4) as usize];
        let (source, dest) = views(&rgba, &mut expected, &config);
        ConvertedResize::try_new(&config, LIMITS)
            .unwrap()
            .resize_into(source, dest, None)
            .unwrap();
        for px in expected.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        config.output = PixelFormat::BGRA8_SRGB;
        for input in [&rgba[..], &bgra[..]] {
            let mut result = vec![0; expected.len()];
            let (source, dest) = views(input, &mut result, &config);
            ConvertedResize::try_new(&config, LIMITS)
                .unwrap()
                .resize_into(source, dest, None)
                .unwrap();
            assert_eq!(result, expected);
            config.input = PixelFormat::BGRA8_SRGB;
        }
    }
}

#[test]
fn native_wide_samples_are_exact_across_tiers_with_padded_rows() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    use zenpixels::{SampleLayout, SampleType};

    let (width, height, ow, oh) = (29, 17, 16, 9);
    for format in [
        PixelFormat::RGBA16_SRGB,
        PixelFormat::RGBAF16_LINEAR,
        PixelFormat::RGBAF32_LINEAR,
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::GRAY8_SRGB
            .with_layout(SampleLayout::new(
                SampleType::U16,
                zenpixels::ChannelOrder::Gray,
            ))
            .unwrap(),
    ] {
        let config = ResizeConfig::builder(width, height, ow, oh)
            .format(format.clone())
            .filter(Filter::Lanczos)
            .build();
        let bytes = format.layout().bytes_per_pixel();
        let sample_bytes = format.layout().sample().byte_size();
        let input_stride = width as usize * bytes + sample_bytes;
        let output_stride = ow as usize * bytes + sample_bytes;
        let mut source = vec![0xa9; input_stride * height as usize];
        for (y, row) in source.chunks_exact_mut(input_stride).enumerate() {
            for (x, sample) in row[..width as usize * bytes]
                .chunks_exact_mut(format.layout().sample().byte_size())
                .enumerate()
            {
                let n = ((y * 17 + x * 53) % 257) as u16;
                match format.layout().sample() {
                    SampleType::U16 => sample.copy_from_slice(&(n * 255).to_ne_bytes()),
                    SampleType::F16 => sample.copy_from_slice(
                        &zenpixels::F16Sample::from_f32(f32::from(n) / 256.0)
                            .to_bits()
                            .to_ne_bytes(),
                    ),
                    SampleType::F32 => {
                        sample.copy_from_slice(&(f32::from(n) / 256.0).to_ne_bytes())
                    }
                    _ => unreachable!(),
                }
            }
        }
        let input = PixelView::new(&source, width, height, input_stride, &config.input).unwrap();
        let mut expected = Vec::new();
        let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
            let mut output = vec![0xad; output_stride * oh as usize];
            let output_view =
                PixelViewMut::new(&mut output, ow, oh, output_stride, &config.output).unwrap();
            ConvertedResize::try_new(&config, LIMITS)
                .unwrap()
                .resize_into(input.clone(), output_view, None)
                .unwrap();
            for row in output.chunks_exact(output_stride) {
                assert!(row[ow as usize * bytes..].iter().all(|&byte| byte == 0xad));
            }
            if expected.is_empty() {
                expected = output;
            } else if let Some(i) = expected.iter().zip(&output).position(|(a, b)| a != b) {
                panic!(
                    "{format:?}, byte {i}: expected {}, got {}",
                    expected[i], output[i]
                );
            }
        });
        eprintln!("{report}");
    }
}

#[test]
fn bulk_display_p3_conversion_keeps_the_scalar_witness() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    let (width, height, ow, oh) = (1051, 11, 633, 7);
    for (input_fmt, output_fmt, witness) in [
        (
            PixelFormat::RGBA8_DISPLAY_P3,
            PixelFormat::RGBA8_SRGB,
            0x6938_9832_725c_c974_u64,
        ),
        (
            PixelFormat::RGBA16_DISPLAY_P3,
            PixelFormat::RGBA16_SRGB,
            0x1eca_9e7f_6f47_b895_u64,
        ),
    ] {
        let mut config = ResizeConfig::builder(width, height, ow, oh)
            .filter(Filter::Lanczos)
            .build();
        config.input = input_fmt;
        config.output = output_fmt;
        let mut state = 0x27c9_bdb5_u32;
        let samples: Vec<u32> = (0..width * height * 4)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state
            })
            .collect();
        let input_u8;
        let input_u16;
        let input = if config.input_sample_type() == zenpixels::SampleType::U8 {
            input_u8 = samples.iter().map(|&v| v as u8).collect::<Vec<_>>();
            input_u8.as_slice()
        } else {
            input_u16 = samples.iter().map(|&v| v as u16).collect::<Vec<_>>();
            bytemuck::cast_slice(&input_u16)
        };
        let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
            let mut output = vec![0; (ow * oh) as usize * config.output.layout().bytes_per_pixel()];
            let (source, dest) = views(input, &mut output, &config);
            ConvertedResize::try_new(&config, LIMITS)
                .unwrap()
                .resize_into(source, dest, None)
                .unwrap();
            if cfg!(target_endian = "big")
                && config.output_sample_type() == zenpixels::SampleType::U16
            {
                for sample in output.as_chunks_mut::<2>().0 {
                    sample.swap(0, 1);
                }
            }
            let hash = output
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
                });
            assert_eq!(hash, witness, "{:?}", config.output_sample_type());
        });
        eprintln!("{report}");
    }
}

#[path = "convert/gray_alpha.rs"]
mod gray_alpha;

#[cfg(target_arch = "wasm32")]
#[test]
fn wasm_cache_budget_follows_the_selected_pipeline() {
    let config = || {
        ResizeConfig::builder(1920, 1080, 960, 540)
            .format(PixelFormat::RGBA8_SRGB)
            .filter(Filter::Lanczos)
    };
    let q14 = config().srgb().build();
    let linear = config().linear().build();
    let limits = ConvertResizeLimits::new(4_000_000, 64 << 20, 1_000_000_000);
    let q14_bytes = ConvertedResize::try_new(&q14, limits)
        .unwrap()
        .estimated_working_bytes();
    let linear_bytes = ConvertedResize::try_new(&linear, limits)
        .unwrap()
        .estimated_working_bytes();
    assert!(linear_bytes > q14_bytes);
    let q14_budget = ConvertResizeLimits::new(4_000_000, q14_bytes, 1_000_000_000);
    assert!(ConvertedResize::try_new(&q14, q14_budget).is_ok());
    assert!(matches!(
        ConvertedResize::try_new(&linear, q14_budget)
            .err()
            .unwrap()
            .error(),
        ConvertResizeError::Limit
    ));
}

#[test]
fn native_and_converted_output_cancel_mid_drain_and_retry_exactly() {
    const INPUT_WIDTH: u32 = 7;
    const OUTPUT_WIDTH: u32 = 2051;
    const OUTPUT_HEIGHT: u32 = 256;
    const SENTINEL: u8 = 0xa5;
    let input = [255; INPUT_WIDTH as usize * 3];
    for output_format in [PixelFormat::RGB8_SRGB, PixelFormat::RGBA8_SRGB] {
        let config = ResizeConfig::builder(INPUT_WIDTH, 1, OUTPUT_WIDTH, OUTPUT_HEIGHT)
            .input(PixelFormat::RGB8_SRGB)
            .output(output_format)
            .filter(Filter::Box)
            .build();
        let row_len = OUTPUT_WIDTH as usize * config.output.layout().bytes_per_pixel();
        let stride = row_len + 11;
        let mut output = vec![SENTINEL; stride * OUTPUT_HEIGHT as usize];
        let mut resizer = ConvertedResize::try_new(&config, LIMITS).unwrap();
        let run = |resizer: &mut ConvertedResize, dest: &mut [u8], stop: Option<&dyn Stop>| {
            let source = PixelView::from_bytes(&input, INPUT_WIDTH, 1, &config.input).unwrap();
            let view = PixelViewMut::new(dest, OUTPUT_WIDTH, OUTPUT_HEIGHT, stride, &config.output)
                .unwrap();
            let adapter = stop.map(StopOnly::borrowed);
            resizer.resize_into(
                source,
                view,
                adapter.as_ref().map(|p| p as &dyn how_far::Pulse),
            )
        };

        let cancelled = run(&mut resizer, &mut output, Some(&StopAfter::new(0))).unwrap_err();
        assert_eq!(
            cancelled.error().as_stop_reason(),
            Some(StopReason::Cancelled)
        );
        assert!(output.iter().all(|&sample| sample == SENTINEL));

        let cancelled = run(&mut resizer, &mut output, Some(&StopAfter::new(12))).unwrap_err();
        assert!(matches!(
            cancelled.error(),
            ConvertResizeError::Stopped(StopReason::Cancelled)
        ));
        assert!(output[..row_len].iter().all(|&sample| sample == 255));
        assert!(
            output[output.len() - stride..]
                .iter()
                .all(|&sample| sample == SENTINEL)
        );

        let mut reference = vec![SENTINEL; output.len()];
        run(
            &mut ConvertedResize::try_new(&config, LIMITS).unwrap(),
            &mut reference,
            None,
        )
        .unwrap();
        run(&mut resizer, &mut output, Some(&StopAfter::new(usize::MAX))).unwrap();
        assert_eq!(output, reference);
        assert!(output.chunks_exact(stride).all(|row| {
            row[..row_len].iter().all(|&sample| sample == 255)
                && row[row_len..].iter().all(|&sample| sample == SENTINEL)
        }));
    }
}

#[test]
fn convert_error_paths_display_and_native_wide_swizzles() {
    use zenpixels::{ChannelOrder, Orientation, SampleLayout, SampleType, Transfer};

    // 1. Config rejections (padding, post_blur_sigma, post_sharpen, zero dims)
    let bad_configs = [
        ResizeConfig::builder(8, 8, 4, 4).padding_uniform(2).build(),
        ResizeConfig::builder(8, 8, 4, 4).post_blur(1.0).build(),
        ResizeConfig::builder(8, 8, 4, 4).post_sharpen(0.5).build(),
        ResizeConfig::builder(0, 8, 4, 4).build(),
    ];
    for cfg in bad_configs {
        let err = ConvertedResize::try_new(&cfg, LIMITS).err().unwrap();
        assert!(matches!(err.error(), ConvertResizeError::Config));
        assert_eq!(err.error().as_stop_reason(), None);
        assert!(!format!("{}", err.error()).is_empty());
    }

    // 2. Limit rejection (byte budget) + Display
    let big_cfg = ResizeConfig::builder(64, 64, 32, 32).build();
    let tiny_mem = ConvertResizeLimits::new(1_000_000, 64, 100_000_000);
    let lim_err = ConvertedResize::try_new(&big_cfg, tiny_mem).err().unwrap();
    assert!(matches!(lim_err.error(), ConvertResizeError::Limit));
    assert!(!format!("{}", lim_err.error()).is_empty());

    // 3. Views mismatch rejection (dimensions, format, orientation)
    let cfg = ResizeConfig::builder(8, 8, 4, 4)
        .format(PixelFormat::RGBA8_SRGB)
        .build();
    let mut conv = ConvertedResize::try_new(&cfg, LIMITS).unwrap();
    let in_buf = vec![128u8; 8 * 8 * 4];
    let mut out_buf = vec![0u8; 4 * 4 * 4];
    let bad_src = PixelView::from_bytes(&in_buf[..4 * 4 * 4], 4, 4, &cfg.input).unwrap();
    let dst = PixelViewMut::from_bytes(&mut out_buf, 4, 4, &cfg.output).unwrap();
    let view_err = conv.resize_into(bad_src, dst, None).unwrap_err();
    assert!(matches!(view_err.error(), ConvertResizeError::Views));
    assert!(!format!("{}", view_err.error()).is_empty());

    let oriented_src = PixelView::from_bytes(&in_buf, 8, 8, &cfg.input)
        .unwrap()
        .with_orientation(Orientation::Rotate90);
    let dst = PixelViewMut::from_bytes(&mut out_buf, 4, 4, &cfg.output).unwrap();
    let orient_err = conv.resize_into(oriented_src, dst, None).unwrap_err();
    assert!(matches!(orient_err.error(), ConvertResizeError::Views));

    // 4. Display coverage on remaining ConvertResizeError variants
    for err in [
        ConvertResizeError::Allocation,
        ConvertResizeError::Conversion,
        ConvertResizeError::Stream,
        ConvertResizeError::Stopped(StopReason::Cancelled),
    ] {
        assert!(!format!("{err}").is_empty());
    }

    // 5. Native transfer change (sRGB -> Linear) and wide-sample native channel swap (RGBA <-> BGRA)
    let bgra16 = PixelFormat::RGBA16_SRGB
        .with_layout(SampleLayout::new(SampleType::U16, ChannelOrder::Bgra))
        .unwrap();
    let rgba8_linear = PixelFormat::RGBA8_SRGB
        .with_transfer(Transfer::Linear)
        .unwrap();
    let bgraf32 = PixelFormat::RGBAF32_LINEAR
        .with_layout(SampleLayout::new(SampleType::F32, ChannelOrder::Bgra))
        .unwrap();
    for (in_fmt, out_fmt) in [
        (PixelFormat::RGBA8_SRGB, rgba8_linear),
        (PixelFormat::RGBA16_SRGB, bgra16),
        (PixelFormat::RGBAF32_LINEAR, bgraf32),
    ] {
        let mut c = ResizeConfig::builder(16, 12, 8, 6)
            .filter(Filter::Lanczos)
            .build();
        c.input = in_fmt;
        c.output = out_fmt;
        let in_bytes = vec![64u8; 16 * 12 * c.input.layout().bytes_per_pixel()];
        let mut out_bytes = vec![0u8; 8 * 6 * c.output.layout().bytes_per_pixel()];
        let (s, d) = views(&in_bytes, &mut out_bytes, &c);
        ConvertedResize::try_new(&c, LIMITS)
            .unwrap()
            .resize_into(s, d, None)
            .unwrap();
    }
}

#[test]
fn converted_resize_allocating_returns_pixel_buf_with_metadata() {
    use zenpixels::{ColorOrigin, HdrMetadata, Orientation};

    // 1. Native route: BGRA8 -> RGBA16 with orientation + HDR metadata
    let mut cfg = ResizeConfig::builder(16, 12, 8, 6)
        .filter(Filter::Lanczos)
        .build();
    cfg.input = PixelFormat::BGRA8_SRGB;
    cfg.output = PixelFormat::RGBA16_SRGB;

    let in_bytes: Vec<u8> = (0..16 * 12 * 4).map(|i| (i % 251) as u8).collect();
    let mut hdr = HdrMetadata::default();
    hdr.content_light_level = Some(zenpixels::ContentLightLevel {
        max_content_light_level: 1000,
        max_frame_average_light_level: 400,
    });
    let origin = ColorOrigin::assumed();
    let src = PixelView::from_bytes(&in_bytes, 16, 12, &cfg.input)
        .unwrap()
        .with_orientation(Orientation::Rotate90)
        .with_hdr(hdr.clone())
        .with_origin(&origin);

    let mut conv = ConvertedResize::try_new(&cfg, LIMITS).unwrap();
    let out_buf = conv.resize(src.reborrow(), None).unwrap();
    assert_eq!(out_buf.size(), (8, 6));
    assert_eq!(out_buf.format(), &cfg.output);
    assert_eq!(out_buf.orientation(), Orientation::Rotate90);
    assert_eq!(out_buf.hdr_ref(), Some(&hdr));

    // Must match resize_into byte-for-byte
    let mut expected = vec![0u8; 8 * 6 * 8];
    let dst = PixelViewMut::from_bytes(&mut expected, 8, 6, &cfg.output)
        .unwrap()
        .with_orientation(Orientation::Rotate90);
    conv.resize_into(src, dst, None).unwrap();
    assert_eq!(out_buf.as_contiguous_bytes().unwrap(), expected.as_slice());

    // 2. Converted route: Display P3 -> sRGB RGBA8 clears ColorOrigin when color changes
    let mut p3_cfg = ResizeConfig::builder(12, 10, 6, 5)
        .filter(Filter::Lanczos)
        .build();
    p3_cfg.input = PixelFormat::RGBA8_DISPLAY_P3;
    p3_cfg.output = PixelFormat::RGBA8_SRGB;
    let p3_bytes = vec![180u8; 12 * 10 * 4];
    let p3_src = PixelView::from_bytes(&p3_bytes, 12, 10, &p3_cfg.input)
        .unwrap()
        .with_orientation(Orientation::FlipH);
    let p3_out = ConvertedResize::try_new(&p3_cfg, LIMITS)
        .unwrap()
        .resize(p3_src, None)
        .unwrap();
    assert_eq!(p3_out.size(), (6, 5));
    assert_eq!(p3_out.format(), &PixelFormat::RGBA8_SRGB);
    assert_eq!(p3_out.orientation(), Orientation::FlipH);

    // 3. Mismatched input view returns ConvertResizeError::Views before allocating
    let bad = PixelView::from_bytes(&in_bytes[..8 * 8 * 4], 8, 8, &cfg.input).unwrap();
    let err = conv.resize(bad, None).unwrap_err();
    assert!(matches!(err.error(), ConvertResizeError::Views));

    // 4. Pre-cancelled stop token returns Stopped without allocating
    let stop = StopAfter::new(0);
    let stop_pulse = StopOnly::borrowed(&stop);
    let src2 = PixelView::from_bytes(&in_bytes, 16, 12, &cfg.input).unwrap();
    let err = conv.resize(src2, Some(&stop_pulse)).unwrap_err();
    assert!(matches!(
        err.error(),
        ConvertResizeError::Stopped(StopReason::Cancelled)
    ));
}
