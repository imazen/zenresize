use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use how_far::Unstoppable;
use zenpixels::{PixelFormat, PixelView, PixelViewMut, SampleLayout, Transfer};
use zenresize::{ConvertResizeLimits, ConvertedResize, Filter, ResizeConfig};

const LIMITS: ConvertResizeLimits = ConvertResizeLimits::new(1_000_000, 16 << 20, 100_000_000);

// Output from the previous four-channel conversion path, including row padding.
#[cfg(target_endian = "little")]
const LEGACY: [u64; 18] = [
    0xb25e_361e_17fe_f201,
    0x34c9_dde8_17b4_1fb1,
    0x77ea_1570_dcac_110c,
    0xb25e_361e_17fe_f201,
    0x0ad0_406f_eef4_f8e4,
    0x1935_54ed_b865_b473,
    0x8e50_62eb_7a17_2ee3,
    0xa06a_4d31_7f5e_b134,
    0x1885_ced2_a59f_0a32,
    0xf4b3_1490_63a0_228e,
    0x7210_f247_2d53_5ceb,
    0x3caa_3ad7_ac2c_a7d3,
    0x8a96_1738_a7be_14b2,
    0x9d2c_7602_4bd3_a4a6,
    0x0fb8_2153_79eb_cda2,
    0xe062_6e59_32f0_c8ad,
    0x5052_1775_9f1b_b157,
    0xcb93_262b_2bb1_50ab,
];

#[test]
fn typed_gray_alpha_keeps_exact_bytes_on_every_tier() {
    let base = PixelFormat::GRAYA8_SRGB;
    let linear = base.clone().with_transfer(Transfer::Linear).unwrap();
    let mut references = Vec::new();
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        let mut case = 0;
        for (input_format, output_format) in [
            (base.clone(), base.clone()),
            (linear.clone(), linear.clone()),
            (
                base.clone().with_layout(SampleLayout::GRAYA16).unwrap(),
                base.clone().with_layout(SampleLayout::GRAYA16).unwrap(),
            ),
            (
                linear.clone().with_layout(SampleLayout::GRAYAF16).unwrap(),
                linear.clone().with_layout(SampleLayout::GRAYAF16).unwrap(),
            ),
            (
                linear.clone().with_layout(SampleLayout::GRAYAF32).unwrap(),
                linear.clone().with_layout(SampleLayout::GRAYAF32).unwrap(),
            ),
            (
                base.clone(),
                linear.clone().with_layout(SampleLayout::GRAYAF32).unwrap(),
            ),
        ] {
            for (iw, ih, ow, oh) in [(1, 1, 1, 1), (515, 19, 257, 9), (37, 19, 74, 38)] {
                let mut config = ResizeConfig::builder(iw, ih, ow, oh)
                    .filter(Filter::Lanczos)
                    .build();
                config.input = input_format.clone();
                config.output = output_format.clone();
                let in_bpp = input_format.layout().bytes_per_pixel();
                let out_bpp = output_format.layout().bytes_per_pixel();
                let in_stride = (iw as usize + 3) * in_bpp;
                let out_stride = (ow as usize + 5) * out_bpp;
                let mut input = vec![0xc3; in_stride * ih as usize];
                let mut output = vec![0xa7; out_stride * oh as usize];
                let mut seed = 0x56ae_a891_u32;
                for row in input.chunks_exact_mut(in_stride) {
                    for sample in row[..iw as usize * in_bpp].chunks_exact_mut(in_bpp / 2) {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        let normal = (seed & 65535) as f32 * (1.0 / 65535.0);
                        match input_format.layout().sample() {
                            zenpixels::SampleType::U8 => sample[0] = seed as u8,
                            zenpixels::SampleType::U16 => {
                                sample.copy_from_slice(&(seed as u16).to_ne_bytes())
                            }
                            zenpixels::SampleType::F16 => sample
                                .copy_from_slice(&(0x1000 + (seed as u16 % 0x2c01)).to_ne_bytes()),
                            zenpixels::SampleType::F32 => {
                                sample.copy_from_slice(&normal.to_ne_bytes())
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                let src = PixelView::new(&input, iw, ih, in_stride, &input_format).unwrap();
                let dst =
                    PixelViewMut::new(&mut output, ow, oh, out_stride, &output_format).unwrap();
                let mut resizer = ConvertedResize::try_new(&config, LIMITS).unwrap();
                resizer.resize_into(src, dst, &Unstoppable).unwrap();
                for row in output.chunks_exact(out_stride) {
                    assert!(row[ow as usize * out_bpp..].iter().all(|&b| b == 0xa7));
                }
                if let Some(expected) = references.get(case) {
                    let first_diff = output.iter().zip(expected).position(|(a, b)| a != b);
                    assert_eq!(first_diff, None, "case {case}");
                } else {
                    #[cfg(target_endian = "little")]
                    {
                        let digest = output.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
                            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
                        });
                        assert_eq!(digest, LEGACY[case], "legacy output for case {case}");
                    }
                    references.push(output);
                }
                case += 1;
            }
        }
    });
    eprintln!("{report}");
}

#[test]
fn raw_gray_alpha_matches_scalar_with_pitch_and_padding() {
    let mut references = Vec::new();
    let width = 97usize;
    let stride = width * 2 + 3;
    let input: Vec<_> = (0..stride * 11).map(|x| (x ^ (x >> 5)) as u8).collect();
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        for (i, linear) in [false, true].into_iter().enumerate() {
            let builder = ResizeConfig::builder(width as u32, 11, 49, 5)
                .format(PixelFormat::GRAYA8_SRGB)
                .filter(Filter::Lanczos)
                .in_stride(stride)
                .padding(1, 2, 1, 1)
                .padding_color([0.25, 0.0, 0.0, 0.5]);
            let config = if linear {
                builder.linear()
            } else {
                builder.srgb()
            }
            .build();
            let output = zenresize::Resizer::new(&config).resize_u8(&input);
            assert_eq!(&output[..2], &[64, 128]);

            let mut stream = zenresize::StreamingResize::new(&config);
            let mut actual = Vec::new();
            for row in input.chunks_exact(stride) {
                stream.push_row(row).unwrap();
                while let Some(out) = stream.next_output_row() {
                    actual.extend_from_slice(out);
                }
            }
            stream.finish();
            while let Some(out) = stream.next_output_row() {
                actual.extend_from_slice(out);
            }
            assert_eq!(output, actual);
            if let Some(expected) = references.get(i) {
                assert_eq!(expected, &actual);
            } else {
                references.push(actual);
            }
        }
    });
    eprintln!("{report}");
}
