#![cfg(feature = "convert")]

use core::sync::atomic::{AtomicUsize, Ordering};
use how_far::{Stop, StopReason, Unstoppable};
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
    converter.resize_into(source, dest, &Unstoppable).unwrap();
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
    converter.resize_into(src, dst, &Unstoppable).unwrap();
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

struct StopAfterFew(AtomicUsize);

impl Stop for StopAfterFew {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.fetch_add(1, Ordering::Relaxed) < 4 {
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
    let err = resizer
        .resize_into(src, dst, &StopAfterFew(AtomicUsize::new(0)))
        .unwrap_err();
    assert!(matches!(
        err.error(),
        ConvertResizeError::Stopped(StopReason::Cancelled)
    ));

    let (src, dst) = views(&input, &mut output, &config);
    resizer.resize_into(src, dst, &Unstoppable).unwrap();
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
            .resize_into(src, dst, &Unstoppable)
            .unwrap();
        if reference.is_empty() {
            reference = result;
        } else if let Some(i) = reference.iter().zip(&result).position(|(r, a)| r != a) {
            panic!("sample {i}: expected {}, got {}", reference[i], result[i]);
        }
    });
    eprintln!("{report}");
}
