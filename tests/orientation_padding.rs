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

fn gray_u16_format() -> PixelFormat {
    PixelFormat::GRAY8_SRGB
        .with_layout(zenresize::SampleLayout::new(
            zenresize::SampleType::U16,
            zenresize::ChannelOrder::Gray,
        ))
        .unwrap()
}

fn graya_u16_format() -> PixelFormat {
    PixelFormat::GRAYA8_SRGB
        .with_layout(zenresize::SampleLayout::new(
            zenresize::SampleType::U16,
            zenresize::ChannelOrder::GrayAlpha,
        ))
        .unwrap()
}

fn gray_f32_format() -> PixelFormat {
    PixelFormat::GRAY8_SRGB
        .with_layout(zenresize::SampleLayout::new(
            zenresize::SampleType::F32,
            zenresize::ChannelOrder::Gray,
        ))
        .unwrap()
        .with_transfer(zenresize::Transfer::Linear)
        .unwrap()
}

fn graya_f32_format() -> PixelFormat {
    PixelFormat::GRAYA8_SRGB
        .with_layout(zenresize::SampleLayout::new(
            zenresize::SampleType::F32,
            zenresize::ChannelOrder::GrayAlpha,
        ))
        .unwrap()
        .with_transfer(zenresize::Transfer::Linear)
        .unwrap()
}

fn to_zenpixels_orientation(o: OrientOutput) -> zenresize::Orientation {
    match o {
        OrientOutput::Identity => zenresize::Orientation::Identity,
        OrientOutput::FlipH => zenresize::Orientation::FlipH,
        OrientOutput::Rotate180 => zenresize::Orientation::Rotate180,
        OrientOutput::FlipV => zenresize::Orientation::FlipV,
        OrientOutput::Transpose => zenresize::Orientation::Transpose,
        OrientOutput::Rotate90 => zenresize::Orientation::Rotate90,
        OrientOutput::Transverse => zenresize::Orientation::Transverse,
        OrientOutput::Rotate270 => zenresize::Orientation::Rotate270,
        _ => unreachable!("eight EXIF orientations"),
    }
}

fn orient_ref<T: Copy + Default>(
    plain: &[T],
    w: u32,
    h: u32,
    ch: usize,
    o: OrientOutput,
) -> Vec<T> {
    let zp_o = to_zenpixels_orientation(o);
    let (tw, th) = zp_o.output_dimensions(w, h);
    assert_eq!((tw, th), o.output_dimensions(w, h));
    let mut expected = vec![T::default(); (tw as usize) * (th as usize) * ch];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = zp_o.map_pixel_coordinates((x, y), (w, h));
            assert_eq!((dx, dy), turn(o, x, y, w, h));
            let s = (y as usize * w as usize + x as usize) * ch;
            let d = (dy as usize * tw as usize + dx as usize) * ch;
            expected[d..d + ch].copy_from_slice(&plain[s..s + ch]);
        }
    }
    expected
}

fn make_u8_rows(w: u32, h: u32, ch: usize) -> Vec<Vec<u8>> {
    (0..h)
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize * ch);
            for x in 0..w {
                for c in 0..ch {
                    let v = if c == ch - 1 && (ch == 2 || ch == 4) {
                        ((x.wrapping_mul(11) ^ y.wrapping_mul(7)) % 200 + 55) as u8
                    } else {
                        ((x.wrapping_mul(13))
                            .wrapping_add(y.wrapping_mul(29))
                            .wrapping_add((c as u32).wrapping_mul(53)))
                            as u8
                    };
                    row.push(v);
                }
            }
            row
        })
        .collect()
}

fn make_u16_rows(w: u32, h: u32, ch: usize) -> Vec<Vec<u16>> {
    (0..h)
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize * ch);
            for x in 0..w {
                for c in 0..ch {
                    let v = if c == ch - 1 && (ch == 2 || ch == 4) {
                        ((x * 313 + y * 571) % 50_000 + 15_535) as u16
                    } else {
                        ((x * 733 + y * 1109 + (c as u32) * 4099) % 65_535) as u16
                    };
                    row.push(v);
                }
            }
            row
        })
        .collect()
}

fn make_f32_rows(w: u32, h: u32, ch: usize) -> Vec<Vec<f32>> {
    (0..h)
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize * ch);
            for x in 0..w {
                for c in 0..ch {
                    let v = if c == ch - 1 && (ch == 2 || ch == 4) {
                        0.25 + ((x * 7 + y * 13) % 75) as f32 / 100.0
                    } else {
                        ((x * 17 + y * 31 + (c as u32) * 59) % 256) as f32 / 255.0
                    };
                    row.push(v);
                }
            }
            row
        })
        .collect()
}

fn run_u8_stream<B: zenresize::Background>(
    r: &mut StreamingResize<B>,
    rows: &[Vec<u8>],
) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows {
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
}

fn run_u16_stream<B: zenresize::Background>(
    r: &mut StreamingResize<B>,
    rows: &[Vec<u16>],
) -> Vec<u16> {
    let mut out = Vec::new();
    for row in rows {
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
}

fn run_f32_stream<B: zenresize::Background>(
    r: &mut StreamingResize<B>,
    rows: &[Vec<f32>],
) -> Vec<f32> {
    let mut out = Vec::new();
    for row in rows {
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
}

#[test]
fn all_twelve_formats_and_edge_dims_across_all_eight_orientations() {
    let cases = [
        (73u32, 67u32, 53u32, 37u32),
        (1, 1, 1, 1),
        (1, 35, 1, 35),
        (35, 1, 35, 1),
        (7, 9, 7, 9),
        (16, 16, 16, 16),
        (32, 32, 32, 32),
        (33, 31, 33, 31),
    ];

    let u8_formats = [
        PixelFormat::GRAY8_SRGB,
        PixelFormat::GRAYA8_SRGB,
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
    ];
    let u16_formats = [
        gray_u16_format(),
        graya_u16_format(),
        PixelFormat::RGB16_SRGB,
        PixelFormat::RGBA16_SRGB,
    ];
    let f32_formats = [
        gray_f32_format(),
        graya_f32_format(),
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::RGBAF32_LINEAR,
    ];

    for (in_w, in_h, out_w, out_h) in cases {
        for fmt in &u8_formats {
            let ch = fmt.layout().channels();
            let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Robidoux)
                .format(fmt.clone())
                .build();
            let rows = make_u8_rows(in_w, in_h, ch);
            let plain = run_u8_stream(&mut StreamingResize::new(&cfg), &rows);
            for o in ORIENTATIONS {
                let expected = orient_ref(&plain, out_w, out_h, ch, o);
                let mut r = StreamingResize::new(&cfg).with_orientation(o);
                assert_eq!(
                    run_u8_stream(&mut r, &rows),
                    expected,
                    "u8 ch={ch} {in_w}x{in_h}->{out_w}x{out_h} {o:?}"
                );
                r.reset();
                assert_eq!(
                    run_u8_stream(&mut r, &rows),
                    expected,
                    "u8 reset ch={ch} {in_w}x{in_h}->{out_w}x{out_h} {o:?}"
                );
            }
        }

        for fmt in &u16_formats {
            let ch = fmt.layout().channels();
            let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Robidoux)
                .format(fmt.clone())
                .build();
            let rows = make_u16_rows(in_w, in_h, ch);
            let plain = run_u16_stream(&mut StreamingResize::new(&cfg), &rows);
            for o in ORIENTATIONS {
                let expected = orient_ref(&plain, out_w, out_h, ch, o);
                let mut r = StreamingResize::new(&cfg).with_orientation(o);
                assert_eq!(
                    run_u16_stream(&mut r, &rows),
                    expected,
                    "u16 ch={ch} {in_w}x{in_h}->{out_w}x{out_h} {o:?}"
                );
                r.reset();
                assert_eq!(
                    run_u16_stream(&mut r, &rows),
                    expected,
                    "u16 reset ch={ch} {in_w}x{in_h}->{out_w}x{out_h} {o:?}"
                );
            }
        }

        for fmt in &f32_formats {
            let ch = fmt.layout().channels();
            let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Robidoux)
                .format(fmt.clone())
                .build();
            let rows = make_f32_rows(in_w, in_h, ch);
            let plain = run_f32_stream(&mut StreamingResize::new(&cfg), &rows);
            for o in ORIENTATIONS {
                let expected = orient_ref(&plain, out_w, out_h, ch, o);
                let exp_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
                let mut r = StreamingResize::new(&cfg).with_orientation(o);
                let got = run_f32_stream(&mut r, &rows);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    exp_bits,
                    "f32 ch={ch} {in_w}x{in_h}->{out_w}x{out_h} {o:?}"
                );
                r.reset();
                let got2 = run_f32_stream(&mut r, &rows);
                assert_eq!(
                    got2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    exp_bits,
                    "f32 reset ch={ch} {in_w}x{in_h}->{out_w}x{out_h} {o:?}"
                );
            }
        }
    }
}

#[test]
fn straight_alpha_f32_path_bit_identical_across_all_eight_orientations_and_padding() {
    // Sharp opaque-colored to transparent-nonzero-RGB step under Lanczos + linear
    // F32 path produces ringing with 0 < alpha <= 1/1024 and alpha < 0.
    // Every orientation (and padded Identity) must match Identity bit-for-bit
    // via fused unpremul_and_encode_u8.
    let (in_w, in_h, out_w, out_h) = (32u32, 24u32, 21u32, 17u32);
    let rows: Vec<Vec<u8>> = (0..in_h)
        .map(|y| {
            (0..in_w)
                .flat_map(|x| {
                    if x < in_w / 2 && y < in_h / 2 {
                        [240u8, 120, 40, 255]
                    } else if (x + y) % 5 == 0 {
                        // Tiny non-zero alpha with bright color to probe threshold
                        [255, 200, 100, 1]
                    } else {
                        // Transparent with non-zero RGB
                        [200, 150, 90, 0]
                    }
                })
                .collect()
        })
        .collect();

    for padded in [false, true] {
        let mut builder = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .linear();
        if padded {
            builder = builder
                .padding(1, 3, 2, 4)
                .padding_color([0.0, 0.0, 0.0, 0.0]);
        }
        let cfg = builder.build();
        let (pw, ph) = (cfg.total_output_width(), cfg.total_output_height());
        let plain = run_u8_stream(&mut StreamingResize::new(&cfg), &rows);

        // Check padded Identity matches unpadded Identity bit-for-bit in the content window.
        if padded {
            let unpadded_cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Lanczos)
                .format(PixelFormat::RGBA8_SRGB)
                .linear()
                .build();
            let unpadded = run_u8_stream(&mut StreamingResize::new(&unpadded_cfg), &rows);
            for y in 0..out_h {
                let p_off = ((y + 1) * pw + 4) as usize * 4;
                let u_off = (y * out_w) as usize * 4;
                assert_eq!(
                    &plain[p_off..p_off + out_w as usize * 4],
                    &unpadded[u_off..u_off + out_w as usize * 4],
                    "padded Identity content diverged from unpadded Identity at row {y}"
                );
            }
        }

        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, pw, ph, 4, o);
            let got = run_u8_stream(&mut StreamingResize::new(&cfg).with_orientation(o), &rows);
            assert_eq!(got, expected, "straight-alpha F32 padded={padded} {o:?}");
        }
    }
}

#[test]
fn all_three_streaming_paths_and_paired_rows_across_all_orientations() {
    let (in_w, in_h, out_w, out_h) = (40u32, 30u32, 30u32, 22u32);
    let configs = [
        (
            "I16Srgb",
            ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Robidoux)
                .format(PixelFormat::RGBA8_SRGB)
                .srgb()
                .build(),
            zenresize::WorkingFormat::I16Srgb,
        ),
        (
            "I16Linear",
            ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Robidoux)
                .format(PixelFormat::RGBX8_SRGB)
                .linear()
                .build(),
            zenresize::WorkingFormat::I16Linear,
        ),
        (
            "F32",
            ResizeConfig::builder(in_w, in_h, out_w, out_h)
                .filter(Filter::Lanczos)
                .format(PixelFormat::RGBA8_SRGB)
                .linear()
                .build(),
            zenresize::WorkingFormat::F32,
        ),
    ];

    for (label, cfg, expected_wf) in configs {
        let ch = cfg.channels();
        let rows = make_u8_rows(in_w, in_h, ch);
        let mut base = StreamingResize::new(&cfg);
        assert_eq!(base.working_format(), expected_wf, "{label}");
        let plain = run_u8_stream(&mut base, &rows);
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, out_w, out_h, ch, o);
            let got = run_u8_stream(&mut StreamingResize::new(&cfg).with_orientation(o), &rows);
            assert_eq!(got, expected, "{label} {o:?}");
        }
    }
}

#[test]
fn crop_padding_mask_composite_batch_and_mixed_bitdepth_all_orientations() {
    use zenresize::{RoundedRectMask, SolidBackground};

    // 1. source_region crop + uneven padding across all 8 orientations (U8/U16/F32)
    {
        let (in_w, in_h, out_w, out_h) = (48u32, 40u32, 19u32, 15u32);
        let cfg_u8 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Robidoux)
            .format(PixelFormat::RGBA8_SRGB)
            .crop(5, 7, 30, 25)
            .padding(2, 4, 1, 3)
            .padding_color([0.1, 0.3, 0.7, 1.0])
            .build();
        let (pw, ph) = (cfg_u8.total_output_width(), cfg_u8.total_output_height());
        let rows = make_u8_rows(in_w, in_h, 4);
        let plain = run_u8_stream(&mut StreamingResize::new(&cfg_u8), &rows);
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, pw, ph, 4, o);
            let got = run_u8_stream(
                &mut StreamingResize::new(&cfg_u8).with_orientation(o),
                &rows,
            );
            assert_eq!(got, expected, "crop+pad u8 {o:?}");
        }

        // U16 crop+pad + next_output_row_u16_into
        let cfg_u16 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Robidoux)
            .format(PixelFormat::RGBA16_SRGB)
            .crop(5, 7, 30, 25)
            .padding(2, 4, 1, 3)
            .padding_color([0.1, 0.3, 0.7, 1.0])
            .build();
        let rows_u16 = make_u16_rows(in_w, in_h, 4);
        let plain_u16 = run_u16_stream(&mut StreamingResize::new(&cfg_u16), &rows_u16);
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain_u16, pw, ph, 4, o);
            let mut r = StreamingResize::new(&cfg_u16).with_orientation(o);
            let row_len = r.output_row_len();
            let mut dst = vec![0xbeefu16; row_len + 2];
            let mut got = Vec::new();
            for row in &rows_u16 {
                r.push_row_u16(row).unwrap();
                while r.next_output_row_u16_into(&mut dst) {
                    assert_eq!(&dst[row_len..], &[0xbeef, 0xbeef]);
                    got.extend_from_slice(&dst[..row_len]);
                }
            }
            r.finish();
            while r.next_output_row_u16_into(&mut dst) {
                assert_eq!(&dst[row_len..], &[0xbeef, 0xbeef]);
                got.extend_from_slice(&dst[..row_len]);
            }
            assert_eq!(got, expected, "crop+pad u16_into {o:?}");
        }
    }

    // 2. with_mask + with_background(SolidBackground) across all 8 orientations
    {
        let (in_w, in_h, out_w, out_h) = (28u32, 22u32, 20u32, 16u32);
        let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .build();
        let rows = make_u8_rows(in_w, in_h, 4);
        let bg = SolidBackground::from_srgb_u8(240, 245, 250, 255, PixelFormat::RGBA8_SRGB);
        let plain = run_u8_stream(
            &mut StreamingResize::with_background(&cfg, bg.clone())
                .unwrap()
                .with_mask(RoundedRectMask::uniform(out_w, out_h, 6.0)),
            &rows,
        );
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, out_w, out_h, 4, o);
            let got = run_u8_stream(
                &mut StreamingResize::with_background(&cfg, bg.clone())
                    .unwrap()
                    .with_mask(RoundedRectMask::uniform(out_w, out_h, 6.0))
                    .with_orientation(o),
                &rows,
            );
            assert_eq!(got, expected, "mask+bg {o:?}");
        }
    }

    // 3. Bug 3 regression: narrow RGBA8 & GRAYA8 + Filter::Box + with_mask (switch_to_f32_path align)
    for fmt in [PixelFormat::RGBA8_SRGB, PixelFormat::GRAYA8_SRGB] {
        let ch = fmt.layout().channels();
        let cfg = ResizeConfig::builder(3, 3, 3, 3)
            .filter(Filter::Box)
            .format(fmt)
            .srgb()
            .build();
        let rows = make_u8_rows(3, 3, ch);
        let plain = run_u8_stream(
            &mut StreamingResize::new(&cfg).with_mask(RoundedRectMask::uniform(3, 3, 1.0)),
            &rows,
        );
        let got = run_u8_stream(
            &mut StreamingResize::new(&cfg)
                .with_mask(RoundedRectMask::uniform(3, 3, 1.0))
                .with_orientation(OrientOutput::Rotate90),
            &rows,
        );
        assert_eq!(got, orient_ref(&plain, 3, 3, ch, OrientOutput::Rotate90));
    }

    // 4. Batch push_rows with_batch_hint(8) across all 8 orientations
    {
        let (in_w, in_h, out_w, out_h) = (45u32, 37u32, 29u32, 23u32);
        let cfg = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .filter(Filter::Lanczos)
            .format(PixelFormat::RGBA8_SRGB)
            .build();
        let rows = make_u8_rows(in_w, in_h, 4);
        let stride = in_w as usize * 4 + 7;
        let mut flat = vec![0xeeu8; stride * in_h as usize];
        for (y, row) in rows.iter().enumerate() {
            flat[y * stride..y * stride + row.len()].copy_from_slice(row);
        }
        let plain = run_u8_stream(&mut StreamingResize::new(&cfg), &rows);
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, out_w, out_h, 4, o);
            let mut r = StreamingResize::with_batch_hint(&cfg, 8).with_orientation(o);
            let mut out = Vec::new();
            let mut y = 0u32;
            while y < in_h {
                let batch = (in_h - y).min(8);
                let avail = r
                    .push_rows(&flat[y as usize * stride..], stride, batch)
                    .unwrap();
                let mut drained = 0u32;
                while let Some(row) = r.next_output_row() {
                    out.extend_from_slice(row);
                    drained += 1;
                }
                assert_eq!(drained, avail, "batch avail mismatch {o:?}");
                y += batch;
            }
            let rem = r.finish();
            let mut drained = 0u32;
            while let Some(row) = r.next_output_row() {
                out.extend_from_slice(row);
                drained += 1;
            }
            assert_eq!(drained, rem, "batch finish mismatch {o:?}");
            assert_eq!(out, expected, "batch push_rows {o:?}");
        }
    }

    // 5. Mixed bit-depth input/output across all 8 orientations
    {
        let (in_w, in_h, out_w, out_h) = (21u32, 17u32, 13u32, 11u32);
        // RGBA8 -> RGBAF32
        let cfg_8_to_f32 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .input(PixelFormat::RGBA8_SRGB)
            .output(PixelFormat::RGBAF32_LINEAR)
            .build();
        let rows_u8 = make_u8_rows(in_w, in_h, 4);
        let run_8_to_f32 = |r: &mut StreamingResize| -> Vec<u32> {
            let mut out = Vec::new();
            for row in &rows_u8 {
                r.push_row(row).unwrap();
                while let Some(s) = r.next_output_row_f32() {
                    out.extend(s.iter().map(|v| v.to_bits()));
                }
            }
            r.finish();
            while let Some(s) = r.next_output_row_f32() {
                out.extend(s.iter().map(|v| v.to_bits()));
            }
            out
        };
        let plain = run_8_to_f32(&mut StreamingResize::new(&cfg_8_to_f32));
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, out_w, out_h, 4, o);
            let got = run_8_to_f32(&mut StreamingResize::new(&cfg_8_to_f32).with_orientation(o));
            assert_eq!(got, expected, "u8->f32 {o:?}");
        }

        // RGBAF32 -> RGBA8
        let cfg_f32_to_8 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .input(PixelFormat::RGBAF32_LINEAR)
            .output(PixelFormat::RGBA8_SRGB)
            .build();
        let rows_f32 = make_f32_rows(in_w, in_h, 4);
        let run_f32_to_8 = |r: &mut StreamingResize| -> Vec<u8> {
            let mut out = Vec::new();
            for row in &rows_f32 {
                r.push_row_f32(row).unwrap();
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
        let plain = run_f32_to_8(&mut StreamingResize::new(&cfg_f32_to_8));
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, out_w, out_h, 4, o);
            let got = run_f32_to_8(&mut StreamingResize::new(&cfg_f32_to_8).with_orientation(o));
            assert_eq!(got, expected, "f32->u8 {o:?}");
        }

        // RGBA16 -> RGBA8
        let cfg_16_to_8 = ResizeConfig::builder(in_w, in_h, out_w, out_h)
            .input(PixelFormat::RGBA16_SRGB)
            .output(PixelFormat::RGBA8_SRGB)
            .build();
        let rows_u16 = make_u16_rows(in_w, in_h, 4);
        let run_16_to_8 = |r: &mut StreamingResize| -> Vec<u8> {
            let mut out = Vec::new();
            for row in &rows_u16 {
                r.push_row_u16(row).unwrap();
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
        let plain = run_16_to_8(&mut StreamingResize::new(&cfg_16_to_8));
        for o in ORIENTATIONS {
            let expected = orient_ref(&plain, out_w, out_h, 4, o);
            let got = run_16_to_8(&mut StreamingResize::new(&cfg_16_to_8).with_orientation(o));
            assert_eq!(got, expected, "u16->u8 {o:?}");
        }
    }
}

#[test]
fn initial_input_rows_needed_and_incomplete_finish_safety_after_reset() {
    let cfg = ResizeConfig::builder(24, 20, 12, 10)
        .filter(Filter::Robidoux)
        .format(PixelFormat::RGBA8_SRGB)
        .padding(2, 1, 2, 1)
        .build();
    let cfg_cropped = ResizeConfig::builder(24, 20, 12, 10)
        .filter(Filter::Robidoux)
        .format(PixelFormat::RGBA8_SRGB)
        .crop(2, 3, 16, 12)
        .padding(2, 1, 2, 1)
        .build();

    for o in ORIENTATIONS {
        let r = StreamingResize::new(&cfg).with_orientation(o);
        let rc = StreamingResize::new(&cfg_cropped).with_orientation(o);
        if o.keeps_row_index() {
            // pad_top > 0 -> top padding rows available immediately
            assert_eq!(r.initial_input_rows_needed(), 0, "{o:?}");
            assert_eq!(rc.initial_input_rows_needed(), 0, "cropped {o:?}");
        } else {
            assert_eq!(r.initial_input_rows_needed(), 20, "{o:?}");
            assert_eq!(rc.initial_input_rows_needed(), 15, "cropped {o:?}");
        }
    }

    // Bug 2 regression: partial stream + finish() after reset() must return 0
    // rows instead of leaking stale frame-1 pixels from orient_buf.
    let frame1 = make_u8_rows(24, 20, 4);
    let frame3: Vec<Vec<u8>> = frame1
        .iter()
        .map(|r| r.iter().map(|&b| b.wrapping_add(77)).collect())
        .collect();
    let plain3 = run_u8_stream(&mut StreamingResize::new(&cfg), &frame3);
    let (pw, ph) = (cfg.total_output_width(), cfg.total_output_height());

    for o in [
        OrientOutput::FlipV,
        OrientOutput::Rotate180,
        OrientOutput::Transpose,
        OrientOutput::Rotate90,
        OrientOutput::Transverse,
        OrientOutput::Rotate270,
    ] {
        let mut r = StreamingResize::new(&cfg).with_orientation(o);
        let out1 = run_u8_stream(&mut r, &frame1);
        assert_eq!(out1.len(), (pw * ph * 4) as usize);

        // Reset, push only half of frame 2, then call finish().
        r.reset();
        for row in &frame1[..10] {
            r.push_row(row).unwrap();
        }
        assert_eq!(
            r.finish(),
            0,
            "incomplete stream must not emit oriented rows for {o:?}"
        );
        assert!(r.next_output_row().is_none(), "{o:?}");
        assert_eq!(r.output_rows_available(), 0, "{o:?}");

        // Reset again and process frame 3 completely.
        r.reset();
        let out3 = run_u8_stream(&mut r, &frame3);
        assert_eq!(out3, orient_ref(&plain3, pw, ph, 4, o), "frame 3 {o:?}");
    }
}

#[test]
fn try_with_batch_hint_and_f32_into_and_gray_alpha_orient() {
    use zenpixels::{Orientation, SampleLayout};
    use zenresize::StreamingError;

    // 1. OrientOutput::from(Orientation) across all 8 variants
    let pairs = [
        (Orientation::Identity, OrientOutput::Identity),
        (Orientation::FlipH, OrientOutput::FlipH),
        (Orientation::Rotate180, OrientOutput::Rotate180),
        (Orientation::FlipV, OrientOutput::FlipV),
        (Orientation::Transpose, OrientOutput::Transpose),
        (Orientation::Rotate90, OrientOutput::Rotate90),
        (Orientation::Transverse, OrientOutput::Transverse),
        (Orientation::Rotate270, OrientOutput::Rotate270),
    ];
    for (src, expected) in pairs {
        let converted = OrientOutput::from(src);
        assert_eq!(converted, expected);
        assert_eq!(converted.swaps_axes(), src.swaps_axes());
        assert_eq!(converted.keeps_row_index(), src.keeps_row_index());
        assert_eq!(converted.is_identity(), src == Orientation::Identity);
        let (ow, oh) = converted.output_dimensions(17, 9);
        if converted.swaps_axes() {
            assert_eq!((ow, oh), (9, 17));
        } else {
            assert_eq!((ow, oh), (17, 9));
        }
    }

    // 2. StreamingError Display formatting
    for err in [
        StreamingError::AlreadyFinished,
        StreamingError::InputTooShort,
        StreamingError::RingBufferOverflow,
    ] {
        assert!(!format!("{err}").is_empty());
    }

    // 3. try_with_batch_hint: rejects invalid config, succeeds on valid config
    let bad = ResizeConfig::builder(0, 10, 10, 10).build();
    let cfg_err = StreamingResize::try_with_batch_hint(&bad, 8)
        .err()
        .expect("zero width must fail");
    assert!(!format!("{cfg_err}").is_empty());

    let cfg_u16 = ResizeConfig::builder(17, 13, 11, 9)
        .filter(Filter::Lanczos)
        .format(PixelFormat::RGBA16_SRGB)
        .build();
    let rows_u16 = make_u16_rows(17, 13, 4);
    let plain_u16 = run_u16_stream(&mut StreamingResize::new(&cfg_u16), &rows_u16);
    {
        // Unpadded Identity next_output_row_u16_into + try_with_batch_hint
        let mut r = StreamingResize::try_with_batch_hint(&cfg_u16, 4).unwrap();
        let row_len = r.output_row_len();
        let mut dst = vec![0xbeefu16; row_len + 2];
        let mut got = Vec::new();
        for row in &rows_u16 {
            r.push_row_u16(row).unwrap();
            while r.next_output_row_u16_into(&mut dst) {
                assert_eq!(&dst[row_len..], &[0xbeef, 0xbeef]);
                got.extend_from_slice(&dst[..row_len]);
            }
        }
        r.finish();
        while r.next_output_row_u16_into(&mut dst) {
            assert_eq!(&dst[row_len..], &[0xbeef, 0xbeef]);
            got.extend_from_slice(&dst[..row_len]);
        }
        assert_eq!(got, plain_u16);
    }

    // 4. next_output_row_f32_into across Identity, FlipH, Rotate90, Rotate270 with padding
    let cfg_f32 = ResizeConfig::builder(19, 15, 11, 9)
        .filter(Filter::Lanczos)
        .format(PixelFormat::RGBAF32_LINEAR)
        .padding(1, 2, 3, 1)
        .padding_color([0.1, 0.2, 0.3, 1.0])
        .build();
    let rows_f32 = make_f32_rows(19, 15, 4);
    let plain_f32 = run_f32_stream(&mut StreamingResize::new(&cfg_f32), &rows_f32);
    let (pw, ph) = (cfg_f32.total_output_width(), cfg_f32.total_output_height());
    for o in [
        OrientOutput::Identity,
        OrientOutput::FlipH,
        OrientOutput::Rotate90,
        OrientOutput::Rotate270,
    ] {
        let expected = orient_ref(&plain_f32, pw, ph, 4, o);
        let mut r = StreamingResize::try_with_batch_hint(&cfg_f32, 4)
            .unwrap()
            .with_orientation(o);
        let row_len = r.output_row_len();
        let mut dst = vec![-99.0f32; row_len + 2];
        let mut got = Vec::new();
        for row in &rows_f32 {
            r.push_row_f32(row).unwrap();
            while r.next_output_row_f32_into(&mut dst) {
                assert_eq!(&dst[row_len..], &[-99.0, -99.0]);
                got.extend_from_slice(&dst[..row_len]);
            }
        }
        r.finish();
        while r.next_output_row_f32_into(&mut dst) {
            assert_eq!(&dst[row_len..], &[-99.0, -99.0]);
            got.extend_from_slice(&dst[..row_len]);
        }
        assert_eq!(got, expected, "f32_into {o:?}");
    }

    // Mismatched sample type guard on next_output_row_f32_into with non-identity orient
    {
        let mut r = StreamingResize::new(&cfg_u16).with_orientation(OrientOutput::Rotate90);
        for row in &rows_u16 {
            r.push_row_u16(row).unwrap();
        }
        r.finish();
        let mut dst = vec![0.0f32; r.output_row_len()];
        assert!(!r.next_output_row_f32_into(&mut dst));
    }

    // 5. Native 2-channel GrayAlpha across U8, U16, F32 and all 8 orientations
    let (gw, gh, gow, goh) = (21u32, 15u32, 13u32, 9u32);
    {
        let cfg = ResizeConfig::builder(gw, gh, gow, goh)
            .filter(Filter::Lanczos)
            .format(PixelFormat::GRAYA8_SRGB)
            .build();
        let rows = make_u8_rows(gw, gh, 2);
        let plain = run_u8_stream(&mut StreamingResize::new(&cfg), &rows);
        for o in ORIENTATIONS {
            let got = run_u8_stream(&mut StreamingResize::new(&cfg).with_orientation(o), &rows);
            assert_eq!(got, orient_ref(&plain, gow, goh, 2, o), "GRAYA8 {o:?}");
        }
    }
    {
        let fmt = PixelFormat::GRAYA8_SRGB
            .with_layout(SampleLayout::GRAYA16)
            .unwrap();
        let cfg = ResizeConfig::builder(gw, gh, gow, goh)
            .filter(Filter::Lanczos)
            .format(fmt)
            .build();
        let rows = make_u16_rows(gw, gh, 2);
        let plain = run_u16_stream(&mut StreamingResize::new(&cfg), &rows);
        for o in ORIENTATIONS {
            let got = run_u16_stream(&mut StreamingResize::new(&cfg).with_orientation(o), &rows);
            assert_eq!(got, orient_ref(&plain, gow, goh, 2, o), "GRAYA16 {o:?}");
        }
    }
    {
        let fmt = PixelFormat::GRAYA8_SRGB
            .with_transfer(zenpixels::Transfer::Linear)
            .unwrap()
            .with_layout(SampleLayout::GRAYAF32)
            .unwrap();
        let cfg = ResizeConfig::builder(gw, gh, gow, goh)
            .filter(Filter::Lanczos)
            .format(fmt)
            .build();
        let rows = make_f32_rows(gw, gh, 2);
        let plain = run_f32_stream(&mut StreamingResize::new(&cfg), &rows);
        for o in ORIENTATIONS {
            let got = run_f32_stream(&mut StreamingResize::new(&cfg).with_orientation(o), &rows);
            assert_eq!(got, orient_ref(&plain, gow, goh, 2, o), "GRAYAF32 {o:?}");
        }
    }
}
