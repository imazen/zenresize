//! A padded resize under an output orientation (issue 25): the oriented output
//! must be the unoriented padded output turned by the orientation, sample for
//! sample. The reference is this crate's own unoriented output, so resampling
//! cancels out and only placement is judged; the turn is written out here from
//! the EXIF definitions rather than taken from the crate.

use zenresize::{Filter, OrientOutput, PixelFormat, ResizeConfig, StreamingResize};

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

/// Where sample `(x, y)` of a `w`×`h` raster lands under `o`.
fn turn(o: OrientOutput, x: u32, y: u32, w: u32, h: u32) -> (u32, u32) {
    match o {
        OrientOutput::Identity => (x, y),
        OrientOutput::FlipH => (w - 1 - x, y),
        OrientOutput::Rotate180 => (w - 1 - x, h - 1 - y),
        OrientOutput::FlipV => (x, h - 1 - y),
        OrientOutput::Transpose => (y, x),
        OrientOutput::Rotate90 => (h - 1 - y, x),
        OrientOutput::Transverse => (h - 1 - y, w - 1 - x),
        OrientOutput::Rotate270 => (y, w - 1 - x),
        _ => unreachable!("eight EXIF orientations"),
    }
}

/// Opaque RGBA8 rows, samples unique per row and column.
fn input(w: u32, h: u32) -> Vec<Vec<u8>> {
    (0..h)
        .map(|y| {
            (0..w)
                .flat_map(|x| {
                    [
                        (x * 6) as u8,
                        (y * 10) as u8,
                        ((x * 7) ^ (y * 5)) as u8,
                        255,
                    ]
                })
                .collect()
        })
        .collect()
}

/// Uneven margins: top 1, right 5, bottom 3, left 2.
fn padded_config(in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> ResizeConfig {
    ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .filter(Filter::Robidoux)
        .format(PixelFormat::RGBA8_SRGB)
        .padding(1, 5, 3, 2)
        .padding_color([0.2, 0.4, 0.6, 1.0])
        .build()
}

/// Push every row, draining what the resizer offers after each push, then
/// finish and drain the rest.
fn run(resizer: &mut StreamingResize, rows: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows {
        resizer.push_row(row).unwrap();
        while let Some(r) = resizer.next_output_row() {
            out.extend_from_slice(r);
        }
    }
    resizer.finish();
    while let Some(r) = resizer.next_output_row() {
        out.extend_from_slice(r);
    }
    out
}

#[test]
fn uneven_padding_turns_with_the_output() {
    let mut wrong = Vec::new();
    // A downscale and a same-size pass: in both, the first output row needs
    // several input rows, so rows are captured while input is still arriving.
    for (in_w, in_h, out_w, out_h) in [(40u32, 24u32, 20u32, 12u32), (20, 12, 20, 12)] {
        let rows = input(in_w, in_h);
        let config = padded_config(in_w, in_h, out_w, out_h);
        let (pw, ph) = (out_w + 2 + 5, out_h + 1 + 3);
        let plain = run(&mut StreamingResize::new(&config), &rows);
        assert_eq!(plain.len(), (pw * ph * 4) as usize, "unoriented size");
        for o in ORIENTATIONS {
            let tw = if o.swaps_axes() { ph } else { pw };
            let mut expected = vec![0u8; plain.len()];
            for y in 0..ph {
                for x in 0..pw {
                    let (dx, dy) = turn(o, x, y, pw, ph);
                    let s = ((y * pw + x) * 4) as usize;
                    let d = ((dy * tw + dx) * 4) as usize;
                    expected[d..d + 4].copy_from_slice(&plain[s..s + 4]);
                }
            }
            let got = run(
                &mut StreamingResize::new(&config).with_orientation(o),
                &rows,
            );
            let differ = got
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected.as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            if got.len() != expected.len() || differ != 0 {
                wrong.push(format!(
                    "{in_w}x{in_h} -> {out_w}x{out_h} {o:?}: {differ} of {} pixels differ, {} bytes for {}",
                    pw * ph,
                    got.len(),
                    expected.len()
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn flip_h_keeps_uneven_padding_clean_on_every_row() {
    let (in_w, in_h, out_w, out_h) = (40u32, 24u32, 20u32, 12u32);
    let rows = input(in_w, in_h);
    let config = padded_config(in_w, in_h, out_w, out_h);
    let pw = out_w + 2 + 5;
    let plain = run(&mut StreamingResize::new(&config), &rows);
    let pad = &plain[..4];
    let got = run(
        &mut StreamingResize::new(&config).with_orientation(OrientOutput::FlipH),
        &rows,
    );
    // Flipped, the 5 right columns come first and the 2 left ones last.
    let row_len = (pw * 4) as usize;
    let mut stale = Vec::new();
    for (r, row) in got.chunks(row_len).enumerate().skip(1).take(out_h as usize) {
        let dirty = row
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|&(x, px)| !(5..5 + out_w as usize).contains(&x) && &px[..] != pad)
            .count();
        if dirty != 0 {
            stale.push(format!(
                "row {r}: {dirty} padding pixels are not the padding color"
            ));
        }
    }
    assert!(stale.is_empty(), "{}", stale.join("\n"));
}

#[test]
fn caller_buffer_receives_oriented_rows() {
    let rows = input(40, 24);
    let config = padded_config(40, 24, 20, 12);
    for orientation in ORIENTATIONS {
        let mut copy = StreamingResize::new(&config).with_orientation(orientation);
        let mut view = StreamingResize::new(&config).with_orientation(orientation);
        let width = copy.output_row_len();
        let mut dst = vec![0xa5; width + 3];
        let mut drain = |copy: &mut StreamingResize, view: &mut StreamingResize| {
            while let Some(expected) = view.next_output_row() {
                assert!(copy.next_output_row_into(&mut dst), "{orientation:?}");
                assert_eq!(&dst[..width], expected, "{orientation:?}");
                assert_eq!(&dst[width..], &[0xa5; 3]);
            }
            assert!(!copy.next_output_row_into(&mut dst), "{orientation:?}");
        };
        for row in &rows {
            copy.push_row(row).unwrap();
            view.push_row(row).unwrap();
            drain(&mut copy, &mut view);
        }
        copy.finish();
        view.finish();
        drain(&mut copy, &mut view);
        assert!(copy.is_complete());
    }
}

#[test]
fn unsupported_oriented_drains_leave_the_u8_rows_available() {
    let rows = input(8, 5);
    let config = ResizeConfig::builder(8, 5, 6, 3)
        .format(PixelFormat::RGBA8_SRGB)
        .linear()
        .build();
    for orientation in [OrientOutput::FlipH, OrientOutput::Rotate90] {
        let expected = run(
            &mut StreamingResize::new(&config).with_orientation(orientation),
            &rows,
        );
        let mut stream = StreamingResize::new(&config).with_orientation(orientation);
        let mut actual = Vec::new();
        let mut words = vec![0xa5a5; stream.output_row_len()];
        let bg = vec![0.0; stream.output_row_len()];
        let mut drain = |stream: &mut StreamingResize| {
            assert!(stream.next_output_row_f32().is_none());
            assert!(stream.next_output_row_u16().is_none());
            assert!(!stream.next_output_row_u16_into(&mut words));
            assert!(words.iter().all(|&word| word == 0xa5a5));
            assert!(stream.next_output_row_premul_linear_f32().is_none());
            assert!(stream.next_output_row_over(&bg).is_none());
            while let Some(row) = stream.next_output_row() {
                actual.extend_from_slice(row);
            }
        };
        for row in &rows {
            stream.push_row(row).unwrap();
            drain(&mut stream);
        }
        stream.finish();
        drain(&mut stream);
        assert_eq!(actual, expected, "{orientation:?}");
    }
}

#[test]
fn uneven_padding_turns_with_the_output_u16_and_f32() {
    let (in_w, in_h, out_w, out_h) = (25u32, 17u32, 13u32, 9u32);
    let (pw, ph) = (out_w + 2 + 5, out_h + 1 + 3);

    // U16 padded resize + orient
    let cfg_u16 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .filter(Filter::Robidoux)
        .format(PixelFormat::RGBA16_SRGB)
        .padding(1, 5, 3, 2)
        .padding_color([0.2, 0.4, 0.6, 1.0])
        .build();
    let rows_u16: Vec<Vec<u16>> = (0..in_h)
        .map(|y| {
            (0..in_w)
                .flat_map(|x| {
                    [
                        (x * 1500) as u16,
                        (y * 2500) as u16,
                        ((x * 1700) ^ (y * 1300)) as u16,
                        65535,
                    ]
                })
                .collect()
        })
        .collect();
    let run_u16 = |r: &mut StreamingResize| -> Vec<u16> {
        let mut out = Vec::new();
        for row in &rows_u16 {
            r.push_row_u16(row).unwrap();
            while let Some(s) = r.next_output_row_u16() {
                out.extend_from_slice(s);
            }
        }
        r.finish();
        while let Some(s) = r.next_output_row_u16() {
            out.extend_from_slice(s);
        }
        out
    };
    let plain_u16 = run_u16(&mut StreamingResize::new(&cfg_u16));
    assert_eq!(plain_u16.len(), (pw * ph * 4) as usize);

    for o in ORIENTATIONS {
        let tw = if o.swaps_axes() { ph } else { pw };
        let mut expected = vec![0u16; plain_u16.len()];
        for y in 0..ph {
            for x in 0..pw {
                let (dx, dy) = turn(o, x, y, pw, ph);
                let s = ((y * pw + x) * 4) as usize;
                let d = ((dy * tw + dx) * 4) as usize;
                expected[d..d + 4].copy_from_slice(&plain_u16[s..s + 4]);
            }
        }
        let mut resizer = StreamingResize::new(&cfg_u16).with_orientation(o);
        let got = run_u16(&mut resizer);
        assert_eq!(got, expected, "u16 padded {o:?}");
        // Verify reset() reuses the oriented resizer cleanly across frames.
        resizer.reset();
        let got_again = run_u16(&mut resizer);
        assert_eq!(got_again, expected, "u16 padded after reset {o:?}");
    }

    // F32 padded resize + orient
    let cfg_f32 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .filter(Filter::Robidoux)
        .format(PixelFormat::RGBAF32_LINEAR)
        .padding(1, 5, 3, 2)
        .padding_color([0.2, 0.4, 0.6, 1.0])
        .build();
    let rows_f32: Vec<Vec<f32>> = (0..in_h)
        .map(|y| {
            (0..in_w)
                .flat_map(|x| {
                    [
                        x as f32 / in_w as f32,
                        y as f32 / in_h as f32,
                        ((x ^ y) as f32) / 32.0,
                        1.0,
                    ]
                })
                .collect()
        })
        .collect();
    let run_f32 = |r: &mut StreamingResize| -> Vec<f32> {
        let mut out = Vec::new();
        for row in &rows_f32 {
            r.push_row_f32(row).unwrap();
            while let Some(s) = r.next_output_row_f32() {
                out.extend_from_slice(s);
            }
        }
        r.finish();
        while let Some(s) = r.next_output_row_f32() {
            out.extend_from_slice(s);
        }
        out
    };
    let plain_f32 = run_f32(&mut StreamingResize::new(&cfg_f32));
    assert_eq!(plain_f32.len(), (pw * ph * 4) as usize);

    for o in ORIENTATIONS {
        let tw = if o.swaps_axes() { ph } else { pw };
        let mut expected = vec![0.0f32; plain_f32.len()];
        for y in 0..ph {
            for x in 0..pw {
                let (dx, dy) = turn(o, x, y, pw, ph);
                let s = ((y * pw + x) * 4) as usize;
                let d = ((dy * tw + dx) * 4) as usize;
                expected[d..d + 4].copy_from_slice(&plain_f32[s..s + 4]);
            }
        }
        let mut resizer = StreamingResize::new(&cfg_f32).with_orientation(o);
        let got = run_f32(&mut resizer);
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let exp_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, exp_bits, "f32 padded {o:?}");
        resizer.reset();
        let got_again = run_f32(&mut resizer);
        let again_bits: Vec<u32> = got_again.iter().map(|v| v.to_bits()).collect();
        assert_eq!(again_bits, exp_bits, "f32 padded after reset {o:?}");
    }
}

#[test]
fn compositing_with_solid_background_and_orientation_u8_u16_f32() {
    use zenresize::SolidBackground;
    let (in_w, in_h, out_w, out_h) = (16u32, 12u32, 11u32, 7u32);
    let (pw, ph) = (out_w + 2 + 3, out_h + 1 + 2);

    // U8 compositing over solid background + uneven padding + all 8 orientations
    let fmt_u8 = PixelFormat::RGBA8_SRGB;
    let cfg_u8 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .filter(Filter::Lanczos)
        .format(fmt_u8.clone())
        .padding(1, 3, 2, 2)
        .padding_color([0.1, 0.2, 0.3, 1.0])
        .build();
    let rows_u8: Vec<Vec<u8>> = (0..in_h)
        .map(|y| {
            (0..in_w)
                .flat_map(|x| [(x * 15) as u8, (y * 20) as u8, 80, 128])
                .collect()
        })
        .collect();
    let run_comp_u8 = |o: OrientOutput| -> Vec<u8> {
        let bg = SolidBackground::from_srgb_u8(240, 220, 200, 255, fmt_u8.clone());
        let mut r = StreamingResize::with_background(&cfg_u8, bg)
            .unwrap()
            .with_orientation(o);
        let mut out = Vec::new();
        for row in &rows_u8 {
            r.push_row(row).unwrap();
            while let Some(s) = r.next_output_row() {
                out.extend_from_slice(s);
            }
        }
        r.finish();
        while let Some(s) = r.next_output_row() {
            out.extend_from_slice(s);
        }
        out
    };
    let plain_u8 = run_comp_u8(OrientOutput::Identity);
    assert_eq!(plain_u8.len(), (pw * ph * 4) as usize);
    for o in ORIENTATIONS {
        let tw = if o.swaps_axes() { ph } else { pw };
        let mut expected = vec![0u8; plain_u8.len()];
        for y in 0..ph {
            for x in 0..pw {
                let (dx, dy) = turn(o, x, y, pw, ph);
                let s = ((y * pw + x) * 4) as usize;
                let d = ((dy * tw + dx) * 4) as usize;
                expected[d..d + 4].copy_from_slice(&plain_u8[s..s + 4]);
            }
        }
        assert_eq!(run_comp_u8(o), expected, "composited padded u8 {o:?}");
    }

    // U16 compositing over solid background + uneven padding + all 8 orientations
    let fmt_u16 = PixelFormat::RGBA16_SRGB;
    let cfg_u16 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .filter(Filter::Lanczos)
        .format(fmt_u16.clone())
        .padding(1, 3, 2, 2)
        .padding_color([0.1, 0.2, 0.3, 1.0])
        .build();
    let rows_u16: Vec<Vec<u16>> = (0..in_h)
        .map(|y| {
            (0..in_w)
                .flat_map(|x| [(x * 3500) as u16, (y * 5000) as u16, 20000, 32768])
                .collect()
        })
        .collect();
    let run_comp_u16 = |o: OrientOutput| -> Vec<u16> {
        let bg = SolidBackground::from_srgb_u8(240, 220, 200, 255, fmt_u16.clone());
        let mut r = StreamingResize::with_background(&cfg_u16, bg)
            .unwrap()
            .with_orientation(o);
        let mut out = Vec::new();
        for row in &rows_u16 {
            r.push_row_u16(row).unwrap();
            while let Some(s) = r.next_output_row_u16() {
                out.extend_from_slice(s);
            }
        }
        r.finish();
        while let Some(s) = r.next_output_row_u16() {
            out.extend_from_slice(s);
        }
        out
    };
    let plain_u16 = run_comp_u16(OrientOutput::Identity);
    assert_eq!(plain_u16.len(), (pw * ph * 4) as usize);
    for o in ORIENTATIONS {
        let tw = if o.swaps_axes() { ph } else { pw };
        let mut expected = vec![0u16; plain_u16.len()];
        for y in 0..ph {
            for x in 0..pw {
                let (dx, dy) = turn(o, x, y, pw, ph);
                let s = ((y * pw + x) * 4) as usize;
                let d = ((dy * tw + dx) * 4) as usize;
                expected[d..d + 4].copy_from_slice(&plain_u16[s..s + 4]);
            }
        }
        assert_eq!(run_comp_u16(o), expected, "composited padded u16 {o:?}");
    }

    // F32 compositing over solid background + uneven padding + all 8 orientations
    let fmt = PixelFormat::RGBAF32_LINEAR;
    let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .filter(Filter::Lanczos)
        .format(fmt.clone())
        .padding(1, 3, 2, 2)
        .padding_color([0.1, 0.2, 0.3, 1.0])
        .build();
    let rows_f32: Vec<Vec<f32>> = (0..in_h)
        .map(|y| {
            (0..in_w)
                .flat_map(|x| [x as f32 / 16.0, y as f32 / 12.0, 0.3, 0.5])
                .collect()
        })
        .collect();
    let run_comp_f32 = |o: OrientOutput| -> Vec<f32> {
        let bg = SolidBackground::from_linear(0.1, 0.8, 0.2, 1.0, fmt.clone());
        let mut r = StreamingResize::with_background(&cfg, bg)
            .unwrap()
            .with_orientation(o);
        let mut out = Vec::new();
        for row in &rows_f32 {
            r.push_row_f32(row).unwrap();
            while let Some(s) = r.next_output_row_f32() {
                out.extend_from_slice(s);
            }
        }
        r.finish();
        while let Some(s) = r.next_output_row_f32() {
            out.extend_from_slice(s);
        }
        out
    };
    let plain = run_comp_f32(OrientOutput::Identity);
    assert_eq!(plain.len(), (pw * ph * 4) as usize);
    for o in ORIENTATIONS {
        let tw = if o.swaps_axes() { ph } else { pw };
        let mut expected = vec![0.0f32; plain.len()];
        for y in 0..ph {
            for x in 0..pw {
                let (dx, dy) = turn(o, x, y, pw, ph);
                let s = ((y * pw + x) * 4) as usize;
                let d = ((dy * tw + dx) * 4) as usize;
                expected[d..d + 4].copy_from_slice(&plain[s..s + 4]);
            }
        }
        let got = run_comp_f32(o);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "composited padded f32 {o:?}"
        );
    }
}

#[test]
fn multi_strip_and_exact_tile_heights_orient_bit_identically() {
    // 70x45 exercises mid-stream full 32-row strip flush + 13-row tail flush at finish().
    // 64x32 exercises exact 32-row strip flush + rem == 0 at finish().
    // Also covers 1/2/3/4 channels across U8, U16, and F32.
    for (w, h) in [(70u32, 45u32), (64u32, 32u32)] {
        // U8 across 1, 2, 3, 4 channels
        for (fmt, ch) in [
            (PixelFormat::GRAY8_SRGB, 1usize),
            (PixelFormat::GRAYA8_SRGB, 2usize),
            (PixelFormat::RGB8_SRGB, 3usize),
            (PixelFormat::RGBA8_SRGB, 4usize),
        ] {
            let cfg = ResizeConfig::builder(w, h, w, h)
                .filter(Filter::Robidoux)
                .format(fmt)
                .build();
            let rows: Vec<Vec<u8>> = (0..h)
                .map(|y| {
                    (0..w)
                        .flat_map(|x| {
                            (0..ch).map(move |c| {
                                ((x.wrapping_mul(13) ^ y.wrapping_mul(29))
                                    .wrapping_add((c as u32) * 53))
                                    as u8
                            })
                        })
                        .collect()
                })
                .collect();
            let plain = run(&mut StreamingResize::new(&cfg), &rows);
            for o in ORIENTATIONS {
                let tw = if o.swaps_axes() { h } else { w } as usize;
                let mut expected = vec![0u8; plain.len()];
                for y in 0..h {
                    for x in 0..w {
                        let (dx, dy) = turn(o, x, y, w, h);
                        let s = (y as usize * w as usize + x as usize) * ch;
                        let d = (dy as usize * tw + dx as usize) * ch;
                        expected[d..d + ch].copy_from_slice(&plain[s..s + ch]);
                    }
                }
                let mut resizer = StreamingResize::new(&cfg).with_orientation(o);
                let got = run(&mut resizer, &rows);
                assert_eq!(got, expected, "u8 {w}x{h} ch={ch} {o:?}");
                resizer.reset();
                let got_again = run(&mut resizer, &rows);
                assert_eq!(got_again, expected, "u8 reset {w}x{h} ch={ch} {o:?}");
            }
        }

        // U16 3-channel
        {
            let ch = 3usize;
            let cfg = ResizeConfig::builder(w, h, w, h)
                .filter(Filter::Robidoux)
                .format(PixelFormat::RGB16_SRGB)
                .build();
            let rows: Vec<Vec<u16>> = (0..h)
                .map(|y| {
                    (0..w)
                        .flat_map(|x| {
                            [
                                (x * 701 + y * 919) as u16,
                                ((x * 409) ^ (y * 1231)) as u16,
                                (x * 17 + y * 503) as u16,
                            ]
                        })
                        .collect()
                })
                .collect();
            let run_u16 = |r: &mut StreamingResize| -> Vec<u16> {
                let mut out = Vec::new();
                for row in &rows {
                    r.push_row_u16(row).unwrap();
                    while let Some(s) = r.next_output_row_u16() {
                        out.extend_from_slice(s);
                    }
                }
                r.finish();
                while let Some(s) = r.next_output_row_u16() {
                    out.extend_from_slice(s);
                }
                out
            };
            let plain = run_u16(&mut StreamingResize::new(&cfg));
            for o in ORIENTATIONS {
                let tw = if o.swaps_axes() { h } else { w } as usize;
                let mut expected = vec![0u16; plain.len()];
                for y in 0..h {
                    for x in 0..w {
                        let (dx, dy) = turn(o, x, y, w, h);
                        let s = (y as usize * w as usize + x as usize) * ch;
                        let d = (dy as usize * tw + dx as usize) * ch;
                        expected[d..d + ch].copy_from_slice(&plain[s..s + ch]);
                    }
                }
                let mut resizer = StreamingResize::new(&cfg).with_orientation(o);
                assert_eq!(run_u16(&mut resizer), expected, "u16 {w}x{h} {o:?}");
                resizer.reset();
                assert_eq!(run_u16(&mut resizer), expected, "u16 reset {w}x{h} {o:?}");
            }
        }

        // F32 4-channel
        {
            let ch = 4usize;
            let cfg = ResizeConfig::builder(w, h, w, h)
                .filter(Filter::Robidoux)
                .format(PixelFormat::RGBAF32_LINEAR)
                .build();
            let rows: Vec<Vec<f32>> = (0..h)
                .map(|y| {
                    (0..w)
                        .flat_map(|x| {
                            [
                                x as f32 / w as f32,
                                y as f32 / h as f32,
                                ((x ^ y) as f32) / 128.0,
                                0.75,
                            ]
                        })
                        .collect()
                })
                .collect();
            let run_f32 = |r: &mut StreamingResize| -> Vec<f32> {
                let mut out = Vec::new();
                for row in &rows {
                    r.push_row_f32(row).unwrap();
                    while let Some(s) = r.next_output_row_f32() {
                        out.extend_from_slice(s);
                    }
                }
                r.finish();
                while let Some(s) = r.next_output_row_f32() {
                    out.extend_from_slice(s);
                }
                out
            };
            let plain = run_f32(&mut StreamingResize::new(&cfg));
            for o in ORIENTATIONS {
                let tw = if o.swaps_axes() { h } else { w } as usize;
                let mut expected = vec![0.0f32; plain.len()];
                for y in 0..h {
                    for x in 0..w {
                        let (dx, dy) = turn(o, x, y, w, h);
                        let s = (y as usize * w as usize + x as usize) * ch;
                        let d = (dy as usize * tw + dx as usize) * ch;
                        expected[d..d + ch].copy_from_slice(&plain[s..s + ch]);
                    }
                }
                let mut resizer = StreamingResize::new(&cfg).with_orientation(o);
                let got = run_f32(&mut resizer);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "f32 {w}x{h} {o:?}"
                );
                resizer.reset();
                let got_again = run_f32(&mut resizer);
                assert_eq!(
                    got_again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "f32 reset {w}x{h} {o:?}"
                );
            }
        }
    }
}

#[test]
fn mismatched_oriented_drains_leave_u16_and_f32_rows_available() {
    let (in_w, in_h, out_w, out_h) = (8u32, 5u32, 6u32, 3u32);

    let cfg_u16 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .format(PixelFormat::RGBA16_SRGB)
        .build();
    let rows_u16: Vec<Vec<u16>> = (0..in_h)
        .map(|y| vec![(y * 7000 + 1000) as u16; (in_w * 4) as usize])
        .collect();
    for orientation in [OrientOutput::FlipH, OrientOutput::Rotate90] {
        let mut ref_stream = StreamingResize::new(&cfg_u16).with_orientation(orientation);
        let mut expected = Vec::new();
        for row in &rows_u16 {
            ref_stream.push_row_u16(row).unwrap();
            while let Some(r) = ref_stream.next_output_row_u16() {
                expected.extend_from_slice(r);
            }
        }
        ref_stream.finish();
        while let Some(r) = ref_stream.next_output_row_u16() {
            expected.extend_from_slice(r);
        }

        let mut stream = StreamingResize::new(&cfg_u16).with_orientation(orientation);
        let mut actual = Vec::new();
        let mut bytes = vec![0x5au8; stream.output_row_len()];
        let mut drain = |s: &mut StreamingResize| {
            assert!(s.next_output_row().is_none());
            assert!(!s.next_output_row_into(&mut bytes));
            assert!(bytes.iter().all(|&b| b == 0x5a));
            assert!(s.next_output_row_f32().is_none());
            while let Some(r) = s.next_output_row_u16() {
                actual.extend_from_slice(r);
            }
        };
        for row in &rows_u16 {
            stream.push_row_u16(row).unwrap();
            drain(&mut stream);
        }
        stream.finish();
        drain(&mut stream);
        assert_eq!(actual, expected, "u16 mismatch drain {orientation:?}");
    }

    let cfg_f32 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
        .format(PixelFormat::RGBAF32_LINEAR)
        .build();
    let rows_f32: Vec<Vec<f32>> = (0..in_h)
        .map(|y| vec![(y as f32 + 0.5) / 8.0; (in_w * 4) as usize])
        .collect();
    for orientation in [OrientOutput::FlipH, OrientOutput::Rotate90] {
        let mut ref_stream = StreamingResize::new(&cfg_f32).with_orientation(orientation);
        let mut expected = Vec::new();
        for row in &rows_f32 {
            ref_stream.push_row_f32(row).unwrap();
            while let Some(r) = ref_stream.next_output_row_f32() {
                expected.extend_from_slice(r);
            }
        }
        ref_stream.finish();
        while let Some(r) = ref_stream.next_output_row_f32() {
            expected.extend_from_slice(r);
        }

        let mut stream = StreamingResize::new(&cfg_f32).with_orientation(orientation);
        let mut actual = Vec::new();
        let mut bytes = vec![0x5au8; stream.output_row_len()];
        let mut words = vec![0xa5a5u16; stream.output_row_len()];
        let mut drain = |s: &mut StreamingResize| {
            assert!(s.next_output_row().is_none());
            assert!(!s.next_output_row_into(&mut bytes));
            assert!(bytes.iter().all(|&b| b == 0x5a));
            assert!(s.next_output_row_u16().is_none());
            assert!(!s.next_output_row_u16_into(&mut words));
            assert!(words.iter().all(|&w| w == 0xa5a5));
            while let Some(r) = s.next_output_row_f32() {
                actual.extend_from_slice(r);
            }
        };
        for row in &rows_f32 {
            stream.push_row_f32(row).unwrap();
            drain(&mut stream);
        }
        stream.finish();
        drain(&mut stream);
        assert_eq!(actual, expected, "f32 mismatch drain {orientation:?}");
    }
}
