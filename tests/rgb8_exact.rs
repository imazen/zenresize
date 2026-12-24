use archmage::SimdToken;
use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use std::collections::BTreeSet;
use zenresize::{Filter, PixelFormat, ResizeConfig, Resizer, StreamingResize};

fn tier() -> &'static str {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if archmage::X64V4Token::summon().is_some() {
        return "V4";
    }
    #[cfg(target_arch = "x86_64")]
    if archmage::X64V3Token::summon().is_some() {
        return "V3";
    }
    #[cfg(target_arch = "aarch64")]
    if archmage::NeonToken::summon().is_some() {
        return "NEON";
    }
    #[cfg(target_arch = "wasm32")]
    if archmage::Wasm128Token::summon().is_some() {
        return "WASM128";
    }
    "scalar"
}

fn resize(config: &ResizeConfig, input: &[u8], strides: bool) -> Vec<u8> {
    let expected = Resizer::new(config).resize_u8(input);
    let mut stream = StreamingResize::new(config);
    let mut output = Vec::new();
    let mut row = vec![0x83; stream.output_row_len() + usize::from(strides) * 3];
    let mut drain = |stream: &mut StreamingResize| {
        while stream.next_output_row_into(&mut row) {
            let len = stream.output_row_len();
            assert!(row[len..].iter().all(|&x| x == 0x83));
            output.extend_from_slice(&row[..len]);
        }
    };
    for src in input.chunks(config.effective_in_stride()) {
        stream.push_row(src).unwrap();
        drain(&mut stream);
    }
    stream.finish();
    drain(&mut stream);
    assert_eq!(output, expected, "{config:?}");
    // The reference includes only output pixels. The caller's extra output
    // row capacity above is checked independently.
    expected
}

#[test]
fn rgb8_both_apis_match_scalar_at_every_available_tier() {
    let highest_tier = tier();
    let mut covered = BTreeSet::new();
    let mut reference: Vec<Vec<u8>> = Vec::new();
    let mut reference_tier = "";
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        let current_tier = tier();
        if !covered.insert(current_tier) {
            return;
        }
        let mut index = 0;
        for &filter in Filter::all() {
            for width in (1u32..=67).chain([960]) {
                for (out_w, in_h, out_h) in [
                    (width.div_ceil(2), 11, 5),
                    (width * 2 + 1, 5, 13),
                    (width * 2, 7, 14),
                ] {
                    for linearize in [false, true] {
                        let padded = width % 2 == 1;
                        let stride = width as usize * 3 + usize::from(padded) * 5;
                        let mut builder = ResizeConfig::builder(width, in_h, out_w, out_h)
                            .format(PixelFormat::RGB8_SRGB)
                            .filter(filter)
                            .in_stride(stride);
                        if padded {
                            builder = builder.padding(1, 2, 3, 1);
                        }
                        let config = if linearize {
                            builder.linear()
                        } else {
                            builder.srgb()
                        }
                        .build();
                        let mut state = 0x19bc_7629u32 ^ width ^ out_w ^ filter as u32;
                        let input: Vec<_> = (0..stride * in_h as usize)
                            .map(|_| {
                                state ^= state << 13;
                                state ^= state >> 17;
                                state ^= state << 5;
                                state as u8
                            })
                            .collect();
                        let actual = resize(&config, &input, padded);
                        if reference_tier.is_empty() {
                            reference.push(actual);
                        } else {
                            let expected = &reference[index];
                            if let Some(i) = expected.iter().zip(&actual).position(|(a, b)| a != b)
                            {
                                panic!(
                                    "{filter:?} {width}x{in_h} → {out_w}x{out_h}, linearize={linearize}, byte {i}: {reference_tier}={} {current_tier}={}",
                                    expected[i], actual[i]
                                );
                            }
                        }
                        index += 1;
                    }
                }
            }
        }
        if reference_tier.is_empty() {
            reference_tier = current_tier;
        }
    });
    assert!(covered.contains(highest_tier));
    assert!(covered.contains("scalar"));
    eprintln!("{covered:?}: {report}");
}

#[test]
fn rgb8_repeating_downscale_phases_keep_tap_order() {
    let width = 3840;
    let height = 45;
    let stride = width as usize * 3 + 5;
    let mut state = 0x2eed_1777_u32;
    let input: Vec<_> = (0..stride * height as usize)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let mut expected = Vec::new();
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        for (i, (out_width, out_height)) in [(1024, 12), (1920, 22)].into_iter().enumerate() {
            let config = ResizeConfig::builder(width, height, out_width, out_height)
                .format(PixelFormat::RGB8_SRGB)
                .filter(Filter::Lanczos)
                .in_stride(stride)
                .srgb()
                .build();
            let actual = resize(&config, &input, true);
            if expected.len() == i {
                expected.push(actual);
            } else {
                assert_eq!(expected[i], actual, "4K RGB8 to {out_width}, {}", tier());
            }
        }
    });
    eprintln!("{report}");
}
