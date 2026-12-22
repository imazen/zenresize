use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use zenresize::filter::{Filter, InterpolationDetails};
use zenresize::simd::__bench_kernels::filter_h_u8_to_i16;
use zenresize::weights::I16WeightTable;
use zenresize::{PixelFormat, ResizeConfig, Resizer, StreamingResize};

fn pixels(size: usize, opaque: bool) -> Vec<u8> {
    let mut state = 0xb365_7c19u32;
    (0..size)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if opaque && i % 4 == 3 {
                255
            } else {
                state as u8
            }
        })
        .collect()
}

#[test]
fn horizontal_q14_handles_unpadded_edges_on_every_tier() {
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        for &filter in Filter::all() {
            let details = InterpolationDetails::create(filter);
            for (iw, ow) in [(1, 1), (3, 7), (67, 33), (33, 67), (1920, 960), (129, 19)] {
                let weights = I16WeightTable::new(iw, ow, &details);
                let active = iw as usize * 4;
                let input = pixels(active + 4 * (weights.max_taps + 4), false);
                let mut expected = Vec::with_capacity(ow as usize * 4);
                for x in 0..ow as usize {
                    let left = weights.left[x] as usize;
                    for c in 0..4 {
                        let acc: i32 = weights
                            .weights(x)
                            .iter()
                            .enumerate()
                            .map(|(i, &w)| i32::from(input[(left + i) * 4 + c]) * i32::from(w))
                            .sum();
                        expected.push(((acc + (1 << 13)) >> 14) as i16);
                    }
                }
                for len in [active, input.len()] {
                    let mut got = vec![0; ow as usize * 4];
                    filter_h_u8_to_i16(&input[..len], &mut got, &weights, 4);
                    let diff = expected.iter().zip(&got).position(|(a, b)| a != b);
                    assert_eq!(diff, None, "{filter:?}, {iw} → {ow}, {len} input bytes");
                }
            }
        }
    });
    eprintln!("{report}");
}

#[test]
fn q14_rgba8_matches_scalar_with_opaque_and_mixed_alpha() {
    let mut reference = Vec::new();
    let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
        for (i, opaque) in [true, false].into_iter().enumerate() {
            let (iw, ih, ow, oh) = (193, 29, 96, 14);
            let stride = iw as usize * 4 + 5;
            let mut input = Vec::with_capacity(stride * ih as usize);
            for y in 0..ih {
                let row = pixels(stride + y as usize * 4, opaque);
                input.extend_from_slice(&row[y as usize * 4..]);
            }
            let config = ResizeConfig::builder(iw, ih, ow, oh)
                .format(PixelFormat::RGBA8_SRGB)
                .filter(Filter::Lanczos)
                .in_stride(stride)
                .srgb()
                .build();
            let full = Resizer::new(&config).resize_u8(&input);
            let mut stream = StreamingResize::new(&config);
            let mut actual = Vec::new();
            for row in input.chunks_exact(stride) {
                stream.push_row(row).unwrap();
                while let Some(row) = stream.next_output_row() {
                    actual.extend_from_slice(row);
                }
            }
            stream.finish();
            while let Some(row) = stream.next_output_row() {
                actual.extend_from_slice(row);
            }
            assert_eq!(actual, full);
            if let Some(expected) = reference.get(i) {
                assert_eq!(expected, &actual, "opaque={opaque}");
            } else {
                reference.push(actual);
            }
        }
    });
    eprintln!("{report}");
}
