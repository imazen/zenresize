//! SIMD vs forced-scalar tier parity for all 8 orientations and all 12 pixel
//! formats (`{U8, U16, F32} × {1, 2, 3, 4}` channels).
//!
//! Isolated in its own integration test binary because
//! `archmage::testing::for_each_token_permutation` mutates process-global SIMD
//! token gates and would otherwise perturb concurrent tests in another module.

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use zenresize::{
    ChannelOrder, Filter, OrientOutput, PixelFormat, ResizeConfig, SampleLayout, SampleType,
    StreamingResize, Transfer,
};

const ORIENTATIONS: [OrientOutput; 8] = [
    OrientOutput::Identity,
    OrientOutput::FlipH,
    OrientOutput::Rotate180,
    OrientOutput::FlipV,
    OrientOutput::Transpose,
    OrientOutput::Rotate90,
    OrientOutput::Transverse,
    OrientOutput::Rotate270,
];

fn gray_u16() -> PixelFormat {
    PixelFormat::GRAY8_SRGB
        .with_layout(SampleLayout::new(SampleType::U16, ChannelOrder::Gray))
        .unwrap()
}

fn graya_u16() -> PixelFormat {
    PixelFormat::GRAYA8_SRGB
        .with_layout(SampleLayout::new(SampleType::U16, ChannelOrder::GrayAlpha))
        .unwrap()
}

fn gray_f32() -> PixelFormat {
    PixelFormat::GRAY8_SRGB
        .with_layout(SampleLayout::new(SampleType::F32, ChannelOrder::Gray))
        .unwrap()
        .with_transfer(Transfer::Linear)
        .unwrap()
}

fn graya_f32() -> PixelFormat {
    PixelFormat::GRAYA8_SRGB
        .with_layout(SampleLayout::new(SampleType::F32, ChannelOrder::GrayAlpha))
        .unwrap()
        .with_transfer(Transfer::Linear)
        .unwrap()
}

fn make_u8_rows(w: u32, h: u32, ch: usize) -> Vec<Vec<u8>> {
    (0..h)
        .map(|y| {
            (0..w)
                .flat_map(|x| {
                    (0..ch).map(move |c| {
                        if c == ch - 1 && (ch == 2 || ch == 4) {
                            ((x.wrapping_mul(11) ^ y.wrapping_mul(7)) % 200 + 55) as u8
                        } else {
                            ((x.wrapping_mul(13))
                                .wrapping_add(y.wrapping_mul(29))
                                .wrapping_add((c as u32).wrapping_mul(53)))
                                as u8
                        }
                    })
                })
                .collect()
        })
        .collect()
}

fn make_u16_rows(w: u32, h: u32, ch: usize) -> Vec<Vec<u16>> {
    (0..h)
        .map(|y| {
            (0..w)
                .flat_map(|x| {
                    (0..ch).map(move |c| {
                        if c == ch - 1 && (ch == 2 || ch == 4) {
                            ((x * 313 + y * 571) % 50_000 + 15_535) as u16
                        } else {
                            ((x * 733 + y * 1109 + (c as u32) * 4099) % 65_535) as u16
                        }
                    })
                })
                .collect()
        })
        .collect()
}

fn make_f32_rows(w: u32, h: u32, ch: usize) -> Vec<Vec<f32>> {
    (0..h)
        .map(|y| {
            (0..w)
                .flat_map(|x| {
                    (0..ch).map(move |c| {
                        if c == ch - 1 && (ch == 2 || ch == 4) {
                            0.25 + ((x * 7 + y * 13) % 75) as f32 / 100.0
                        } else {
                            ((x * 17 + y * 31 + (c as u32) * 59) % 256) as f32 / 255.0
                        }
                    })
                })
                .collect()
        })
        .collect()
}

#[test]
fn simd_vs_scalar_tier_parity_all_orientations_and_widths() {
    // Multi-strip prime output dimensions (45×71): 2 full 32-row strips + a
    // 7-row tail strip AND SIMD tiles + right/bottom scalar remainders for
    // every tile width (2, 4, 8, 16).
    let (in_w, in_h, out_w, out_h) = (53u32, 69u32, 45u32, 71u32);

    for fmt in [
        PixelFormat::GRAY8_SRGB,
        PixelFormat::GRAYA8_SRGB,
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
    ] {
        let ch = fmt.layout().channels();
        let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Box)
            .format(fmt)
            .build();
        let rows = make_u8_rows(in_w, in_h, ch);
        for o in ORIENTATIONS {
            let mut reference: Option<Vec<u8>> = None;
            let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
                let mut r = StreamingResize::new(&cfg).with_orientation(o);
                let mut got = Vec::new();
                for row in &rows {
                    r.push_row(row).unwrap();
                    while let Some(s) = r.next_output_row() {
                        got.extend_from_slice(s);
                    }
                }
                r.finish();
                while let Some(s) = r.next_output_row() {
                    got.extend_from_slice(s);
                }
                if let Some(ref exp) = reference {
                    assert_eq!(&got, exp, "tier mismatch u8 ch={ch} {o:?}");
                } else {
                    reference = Some(got);
                }
            });
            assert!(report.permutations_run >= 1);
        }
    }

    for fmt in [
        gray_u16(),
        graya_u16(),
        PixelFormat::RGB16_SRGB,
        PixelFormat::RGBA16_SRGB,
    ] {
        let ch = fmt.layout().channels();
        let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Box)
            .format(fmt)
            .build();
        let rows = make_u16_rows(in_w, in_h, ch);
        for o in ORIENTATIONS {
            let mut reference: Option<Vec<u16>> = None;
            let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
                let mut r = StreamingResize::new(&cfg).with_orientation(o);
                let mut got = Vec::new();
                for row in &rows {
                    r.push_row_u16(row).unwrap();
                    while let Some(s) = r.next_output_row_u16() {
                        got.extend_from_slice(s);
                    }
                }
                r.finish();
                while let Some(s) = r.next_output_row_u16() {
                    got.extend_from_slice(s);
                }
                if let Some(ref exp) = reference {
                    assert_eq!(&got, exp, "tier mismatch u16 ch={ch} {o:?}");
                } else {
                    reference = Some(got);
                }
            });
            assert!(report.permutations_run >= 1);
        }
    }

    for fmt in [
        gray_f32(),
        graya_f32(),
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::RGBAF32_LINEAR,
    ] {
        let ch = fmt.layout().channels();
        let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Box)
            .format(fmt)
            .build();
        let rows = make_f32_rows(in_w, in_h, ch);
        for o in ORIENTATIONS {
            let mut reference: Option<Vec<u32>> = None;
            let report = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
                let mut r = StreamingResize::new(&cfg).with_orientation(o);
                let mut got = Vec::new();
                for row in &rows {
                    r.push_row_f32(row).unwrap();
                    while let Some(s) = r.next_output_row_f32() {
                        got.extend(s.iter().map(|v| v.to_bits()));
                    }
                }
                r.finish();
                while let Some(s) = r.next_output_row_f32() {
                    got.extend(s.iter().map(|v| v.to_bits()));
                }
                if let Some(ref exp) = reference {
                    assert_eq!(&got, exp, "tier mismatch f32 ch={ch} {o:?}");
                } else {
                    reference = Some(got);
                }
            });
            assert!(report.permutations_run >= 1);
        }
    }
}
