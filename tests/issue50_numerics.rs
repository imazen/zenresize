//! Exact PQ integer-boundary and signed floating-point sRGB tests (issue #50).

use linear_srgb::default::{linear_to_srgb_extended_slice, srgb_to_linear_extended_slice};
use zenresize::{Pq, Srgb, TransferCurve};

/// Independent ST 2084 EOTF (signal -> normalized linear) in f64.
fn st2084_eotf_f64(signal: f64) -> f64 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let vp = signal.powf(1.0 / m2);
    ((vp - c1).max(0.0) / (c2 - c3 * vp)).powf(1.0 / m1)
}

/// Independent ST 2084 inverse EOTF + single ties-up integer rounding in f64.
fn st2084_inv_round_f64(linear: f32, scale: f64) -> u32 {
    if linear.is_nan() || linear <= 0.0 {
        return 0;
    }
    if linear >= 1.0 {
        return scale as u32;
    }
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let vp = f64::from(linear).powf(m1);
    let scaled = ((c1 + c2 * vp) / (1.0 + c3 * vp)).powf(m2) * scale;
    let floor = scaled as u32;
    floor + u32::from(scaled - f64::from(floor) >= 0.5)
}

fn extended_s2l_one(v: f32) -> f32 {
    let mut a = [v];
    srgb_to_linear_extended_slice(&mut a);
    a[0]
}

fn extended_l2s_one(v: f32) -> f32 {
    let mut a = [v];
    linear_to_srgb_extended_slice(&mut a);
    a[0]
}

// ============================================================================
// PQ integer writers: named witnesses, all 255/65535 boundaries, i12, decode
// ============================================================================

#[test]
fn pq_named_issue_50_witnesses_via_consumer_writers() {
    // 9 equal Gray samples (8 vector lanes + tail)
    let input = [f32::from_bits(0x34e0_6325); 9];
    let mut out_u8 = [0u8; 9];
    Pq.linear_f32_to_u8(&input, &mut out_u8, &(), 1, false, false);
    assert_eq!(out_u8, [3; 9]);

    let input = [f32::from_bits(0x33bd_ede2); 9];
    Pq.linear_f32_to_u8(&input, &mut out_u8, &(), 1, false, false);
    assert_eq!(out_u8, [2; 9]);

    let input = [f32::from_bits(0x3420_7e9e); 9];
    let mut out_u16 = [0u16; 9];
    Pq.linear_f32_to_u16(&input, &mut out_u16, &(), 1, false, false);
    assert_eq!(out_u16, [516; 9]);

    let input = [f32::from_bits(0x3262_618e); 9];
    Pq.linear_f32_to_u16(&input, &mut out_u16, &(), 1, false, false);
    assert_eq!(out_u16, [128; 9]);

    // Alpha preservation & unpremultiply ordering on RGBA PQ writers
    let rgba = [
        f32::from_bits(0x34e0_6325) * 0.5,
        f32::from_bits(0x33bd_ede2) * 0.5,
        f32::from_bits(0x3420_7e9e) * 0.5,
        0.5,
    ];
    let mut rgba_u8 = [0u8; 4];
    Pq.linear_f32_to_u8(&rgba, &mut rgba_u8, &(), 4, true, true);
    assert_eq!(rgba_u8[0], 3);
    assert_eq!(rgba_u8[1], 2);
    assert_eq!(rgba_u8[3], 128); // (0.5 * 255.0 + 0.5) as u8

    let mut rgba_u16 = [0u16; 4];
    Pq.linear_f32_to_u16(&rgba, &mut rgba_u16, &(), 4, true, true);
    assert_eq!(rgba_u16[2], 516);
    assert_eq!(rgba_u16[3], 32768); // (0.5 * 65535.0 + 0.5) as u16
}

#[test]
fn pq_endpoints_and_nonfinite_via_consumer_writers() {
    let inputs = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        f32::from_bits(1),
        1.0,
        1.5,
        f32::INFINITY,
    ];
    let mut out_u8 = vec![99u8; inputs.len()];
    let mut out_u16 = vec![99u16; inputs.len()];
    Pq.linear_f32_to_u8(&inputs, &mut out_u8, &(), 1, false, false);
    Pq.linear_f32_to_u16(&inputs, &mut out_u16, &(), 1, false, false);

    assert_eq!(&out_u8[..8], &[0; 8]);
    assert_eq!(&out_u8[8..], &[255; 3]);
    assert_eq!(&out_u16[..8], &[0; 8]);
    assert_eq!(&out_u16[8..], &[65535; 3]);
}

#[test]
fn pq_all_255_u8_and_65535_u16_boundaries_via_consumer_writers() {
    // All 255 u8 half-step boundaries (lower + upper/tie binary32 neighbors)
    let mut u8_in = Vec::with_capacity(255 * 2);
    let mut u8_exp = Vec::with_capacity(255 * 2);
    for k in 0u8..255 {
        let x_mid = st2084_eotf_f64((f64::from(k) + 0.5) / 255.0);
        let approx = x_mid as f32;
        let (x_lo, x_hi) = if f64::from(approx) < x_mid {
            (approx, approx.next_up())
        } else {
            (approx.next_down(), approx)
        };
        assert!(f64::from(x_lo) < x_mid && f64::from(x_hi) >= x_mid);
        u8_in.push(x_lo);
        u8_exp.push(k);
        u8_in.push(x_hi);
        u8_exp.push(k + 1);
    }
    let mut u8_out = vec![0u8; u8_in.len()];
    Pq.linear_f32_to_u8(&u8_in, &mut u8_out, &(), 1, false, false);
    assert_eq!(u8_out, u8_exp);

    // Also test RGBA with alpha preserved
    let mut rgba_in = Vec::with_capacity(255 * 4);
    for pair in u8_in.as_chunks::<2>().0 {
        rgba_in.extend_from_slice(&[pair[0], pair[1], pair[0], 0.5]);
    }
    let mut rgba_out = vec![0u8; rgba_in.len()];
    Pq.linear_f32_to_u8(&rgba_in, &mut rgba_out, &(), 4, true, false);
    for (k, px) in rgba_out.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(px[0], k as u8);
        assert_eq!(px[1], k as u8 + 1);
        assert_eq!(px[2], k as u8);
        assert_eq!(px[3], 128);
    }

    // All 65,535 u16 half-step boundaries
    let mut u16_in = Vec::with_capacity(65535 * 2);
    let mut u16_exp = Vec::with_capacity(65535 * 2);
    for k in 0u16..65535 {
        let x_mid = st2084_eotf_f64((f64::from(k) + 0.5) / 65535.0);
        let approx = x_mid as f32;
        let (x_lo, x_hi) = if f64::from(approx) < x_mid {
            (approx, approx.next_up())
        } else {
            (approx.next_down(), approx)
        };
        assert!(f64::from(x_lo) < x_mid && f64::from(x_hi) >= x_mid);
        u16_in.push(x_lo);
        u16_exp.push(k);
        u16_in.push(x_hi);
        u16_exp.push(k + 1);
    }
    let mut u16_out = vec![0u16; u16_in.len()];
    Pq.linear_f32_to_u16(&u16_in, &mut u16_out, &(), 1, false, false);
    assert_eq!(u16_out, u16_exp);
}

#[test]
fn pq_all_4096_i12_values_exact() {
    let mut src: Vec<i16> = (-4..=4100).collect();
    let mut dst = vec![0u8; src.len()];
    Pq.linear_i12_to_u8(&src, &mut dst, &());
    for (&s, &got) in src.iter().zip(&dst) {
        let linear = s.clamp(0, 4095) as f32 / 4095.0;
        let exp = st2084_inv_round_f64(linear, 255.0) as u8;
        assert_eq!(got, exp, "i12={s} linear={linear:e}");
    }
    src.clear();
}

#[test]
fn pq_decode_65536_recovery_dark_witness_and_transition_triplets() {
    // Dark decode witness 0x3baacd1c across vector + tail
    let mut dark = [f32::from_bits(0x3baa_cd1c); 9];
    Pq.f32_to_linear_inplace(&mut dark, 1, false, false);
    assert!(dark.iter().all(|v| v.to_bits() == 0x3399_5368));

    // All 65,536 u16 normalized PQ codes roundtrip through consumer decode -> encode
    let codes: Vec<u16> = (0..=65535u16).collect();
    let mut linear = vec![0.0f32; codes.len()];
    Pq.u16_to_linear_f32(&codes, &mut linear, &(), 1, false, false);
    assert!(linear.iter().all(|&v| v >= 0.0));
    let mut roundtrip = vec![0u16; codes.len()];
    Pq.linear_f32_to_u16(&linear, &mut roundtrip, &(), 1, false, false);
    assert_eq!(roundtrip, codes);

    // Transition triplets across vector + tail
    for &(bits, exp_u8, exp_u16) in &[
        (0x33d6_bf94u32, 2u8, 413u16),
        (0x33d6_bf95, 2, 413),
        (0x33d6_bf96, 2, 413),
        (0x38d1_b716, 38, 9827),
        (0x38d1_b717, 38, 9827),
        (0x38d1_b718, 38, 9827),
    ] {
        let mut row = [f32::from_bits(bits); 9];
        Pq.linear_to_f32_inplace(&mut row, 1, false, false);
        assert!(row.iter().all(|v| v.to_bits() == row[0].to_bits()));

        let mut u8_out = [0u8; 9];
        let mut u16_out = [0u16; 9];
        let src = [f32::from_bits(bits); 9];
        Pq.linear_f32_to_u8(&src, &mut u8_out, &(), 1, false, false);
        Pq.linear_f32_to_u16(&src, &mut u16_out, &(), 1, false, false);
        assert_eq!(u8_out, [exp_u8; 9]);
        assert_eq!(u16_out, [exp_u16; 9]);
    }
}

// ============================================================================
// Signed floating-point sRGB: exceptional-only portable extension
// ============================================================================

#[test]
fn srgb_white_bipolar_zero_and_signed_witnesses() {
    // Exact white and canonical +0 in all positions (vector + tail)
    for &x in &[0.0f32, -0.0f32, 1.0f32] {
        let exp_bits = if x == 1.0 { 0x3f80_0000 } else { 0x0000_0000 };
        let mut enc = [x; 9];
        Srgb.linear_to_f32_inplace(&mut enc, 1, false, false);
        assert!(
            enc.iter().all(|v| v.to_bits() == exp_bits),
            "enc failed for 0x{:08x}",
            x.to_bits()
        );

        let mut dec = [x; 9];
        Srgb.f32_to_linear_inplace(&mut dec, 1, false, false);
        assert!(
            dec.iter().all(|v| v.to_bits() == exp_bits),
            "dec failed for 0x{:08x}",
            x.to_bits()
        );
    }

    // Signed toe (-0.001), negative power segment (-0.02), and superwhite (1.25)
    for &x in &[-0.001f32, -0.02, -0.00304, -0.00305, 1.25, 8.5, 65.0] {
        let mut enc = [x; 9];
        Srgb.linear_to_f32_inplace(&mut enc, 1, false, false);
        let exp_enc = extended_l2s_one(x);
        assert!(
            enc.iter().all(|v| v.to_bits() == exp_enc.to_bits()),
            "l2s mismatch for {x}: got 0x{:08x}, exp 0x{:08x}",
            enc[0].to_bits(),
            exp_enc.to_bits()
        );

        let mut dec = [x; 9];
        Srgb.f32_to_linear_inplace(&mut dec, 1, false, false);
        let exp_dec = extended_s2l_one(x);
        assert!(
            dec.iter().all(|v| v.to_bits() == exp_dec.to_bits()),
            "s2l mismatch for {x}: got 0x{:08x}, exp 0x{:08x}",
            dec[0].to_bits(),
            exp_dec.to_bits()
        );
    }

    // Named signed-toe and curve witnesses
    let mut v = [-0.001f32; 9];
    Srgb.linear_to_f32_inplace(&mut v, 1, false, false);
    assert!(v.iter().all(|x| x.to_bits() == 0xbc53_ae69)); // -0.0129200
    // Native FMA library-curve witnesses (on default WASM without precise-portable,
    // unfused SIMD128 differs by <=1 ULP while still matching extended_l2s_one bit-for-bit above).
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(extended_l2s_one(-0.02).to_bits(), 0xbe1b_55f4);
        assert_eq!(extended_l2s_one(1.25).to_bits(), 0x3f8d_286c);
    }

    // Signed roundtrip (ingress then egress) preserves negative & superwhite values
    let mut rt = [-0.001f32, -0.02, 0.0, -0.0, 0.5, 1.0, 1.25, -0.5, 2.0];
    let orig = rt;
    Srgb.f32_to_linear_inplace(&mut rt, 1, false, false);
    Srgb.linear_to_f32_inplace(&mut rt, 1, false, false);
    assert_eq!(rt[2].to_bits(), 0x0000_0000);
    assert_eq!(rt[3].to_bits(), 0x0000_0000);
    assert_eq!(rt[5].to_bits(), 0x3f80_0000);
    for i in [0, 1, 4, 6, 7, 8] {
        assert!(
            (rt[i] - orig[i]).abs() < 1e-5,
            "roundtrip failed at {i}: {} -> {}",
            orig[i],
            rt[i]
        );
    }
}

#[test]
fn srgb_mixed_rows_preserve_normalized_neighbors_at_exact_positions() {
    // Test rotations through 17-lane rows (2 AVX2 vectors + tail, 4 NEON vectors + tail)
    // and multi-block rows (301 lanes spanning >256-float stack block).
    let exceptional = [-0.001f32, -0.02, 1.25, -1.5, 2.5];
    for len in [9usize, 17, 256, 257, 301] {
        let base_norm: Vec<f32> = (0..len)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => 1.0,
                3 => 0.00304,
                4 => 0.04045,
                5 => 0.5,
                _ => (i as f32 / len as f32).clamp(0.0, 1.0),
            })
            .collect();

        for encode in [false, true] {
            let mut ref_norm = base_norm.clone();
            if encode {
                Srgb.linear_to_f32_inplace(&mut ref_norm, 1, false, false);
            } else {
                Srgb.f32_to_linear_inplace(&mut ref_norm, 1, false, false);
            }

            // Place exceptional samples at rotating positions across vector, block boundary, and tail.
            let positions: Vec<usize> = if len <= 17 {
                (0..len).collect()
            } else {
                [0, 3, 7, 8, 254, 255, 256, 257, len - 2, len - 1]
                    .into_iter()
                    .filter(|&p| p < len)
                    .collect()
            };
            for &pos in &positions {
                let mut mixed = base_norm.clone();
                let exc_v = exceptional[pos % exceptional.len()];
                mixed[pos] = exc_v;
                if encode {
                    Srgb.linear_to_f32_inplace(&mut mixed, 1, false, false);
                } else {
                    Srgb.f32_to_linear_inplace(&mut mixed, 1, false, false);
                }

                let exp_exc = if encode {
                    extended_l2s_one(exc_v)
                } else {
                    extended_s2l_one(exc_v)
                };
                assert_eq!(
                    mixed[pos].to_bits(),
                    exp_exc.to_bits(),
                    "exc mismatch len={len} pos={pos} encode={encode}"
                );
                for i in 0..len {
                    if i == pos {
                        continue;
                    }
                    assert_eq!(
                        mixed[i].to_bits(),
                        ref_norm[i].to_bits(),
                        "neighbor changed at len={len} exc_pos={pos} lane={i} encode={encode}"
                    );
                }
            }
        }
    }
}

#[test]
fn srgb_mixed_nonfinite_matches_normalized_kernel() {
    // Non-finite inputs must NOT be routed through extended_slice; they must
    // match the normalized kernel even when exceptional finite neighbors exist.
    for encode in [false, true] {
        let base = [
            0.25f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            1.0,
            0.75,
            0.5,
        ];
        let mut norm_ref = base;
        let mut mixed = base;
        mixed[0] = -0.02;
        mixed[8] = 1.25;

        if encode {
            Srgb.linear_to_f32_inplace(&mut norm_ref, 1, false, false);
            Srgb.linear_to_f32_inplace(&mut mixed, 1, false, false);
        } else {
            Srgb.f32_to_linear_inplace(&mut norm_ref, 1, false, false);
            Srgb.f32_to_linear_inplace(&mut mixed, 1, false, false);
        }

        for i in 1..8 {
            if norm_ref[i].is_nan() {
                assert!(mixed[i].is_nan(), "NaN changed at lane {i}");
            } else {
                assert_eq!(
                    mixed[i].to_bits(),
                    norm_ref[i].to_bits(),
                    "nonfinite/neighbor mismatch at lane {i} encode={encode}"
                );
            }
        }
    }
}

#[test]
fn srgb_mixed_layouts_alpha_and_premul_ordering() {
    // Test Gray (1ch), GrayA (2ch+a), RGB (3ch), RGBA (4ch+a), RGBX (4ch no-a)
    // across >256-float rows so multi-block boundaries are exercised.
    for &(channels, has_alpha) in &[(1, false), (2, true), (3, false), (4, true), (4, false)] {
        let pixels = 73; // 73*4 = 292 floats (spans 256-float block + 36-float tail)
        let mut base = vec![0.0f32; pixels * channels];
        for p in 0..pixels {
            for c in 0..channels {
                base[p * channels + c] = if has_alpha && c == channels - 1 {
                    // Include out-of-range alpha to prove alpha is untouched!
                    if p == 5 {
                        -0.25
                    } else if p == 70 {
                        1.5
                    } else {
                        0.5
                    }
                } else {
                    (p as f32 / pixels as f32).clamp(0.0, 1.0)
                };
            }
        }

        for encode in [false, true] {
            let mut norm_ref = base.clone();
            let mut mixed = base.clone();
            // Inject exceptional color samples at pixel 0, pixel 63 (block edge), pixel 64, pixel 72 (tail)
            let exc_pixels = [0usize, 63, 64, 72];
            for &p in &exc_pixels {
                mixed[p * channels] = if p % 2 == 0 { -0.02 } else { 1.25 };
            }

            if encode {
                Srgb.linear_to_f32_inplace(&mut norm_ref, channels, has_alpha, false);
                Srgb.linear_to_f32_inplace(&mut mixed, channels, has_alpha, false);
            } else {
                Srgb.f32_to_linear_inplace(&mut norm_ref, channels, has_alpha, false);
                Srgb.f32_to_linear_inplace(&mut mixed, channels, has_alpha, false);
            }

            for p in 0..pixels {
                for c in 0..channels {
                    let idx = p * channels + c;
                    if has_alpha && c == channels - 1 {
                        assert_eq!(
                            mixed[idx].to_bits(),
                            base[idx].to_bits(),
                            "alpha modified ch={channels} p={p} encode={encode}"
                        );
                    } else if c == 0 && exc_pixels.contains(&p) {
                        let orig = if p % 2 == 0 { -0.02 } else { 1.25 };
                        let exp = if encode {
                            extended_l2s_one(orig)
                        } else {
                            extended_s2l_one(orig)
                        };
                        assert_eq!(
                            mixed[idx].to_bits(),
                            exp.to_bits(),
                            "exc color mismatch ch={channels} a={has_alpha} p={p} encode={encode}"
                        );
                    } else {
                        assert_eq!(
                            mixed[idx].to_bits(),
                            norm_ref[idx].to_bits(),
                            "neighbor mismatch ch={channels} a={has_alpha} p={p} c={c} encode={encode}"
                        );
                    }
                }
            }
        }
    }

    // Premul ordering on ingress: transfer FIRST (extended on -0.02, 1.25), THEN premul by alpha=0.5
    let mut row_in = [-0.02f32, 0.5, 1.25, 0.5, -0.001, 1.0, -0.0, 0.25];
    Srgb.f32_to_linear_inplace(&mut row_in, 4, true, true);
    assert_eq!(
        row_in[0].to_bits(),
        (extended_s2l_one(-0.02) * 0.5).to_bits()
    );
    assert_eq!(
        row_in[2].to_bits(),
        (extended_s2l_one(1.25) * 0.5).to_bits()
    );
    assert_eq!(row_in[3].to_bits(), 0.5f32.to_bits());
    assert_eq!(
        row_in[4].to_bits(),
        (extended_s2l_one(-0.001) * 0.25).to_bits()
    );
    assert_eq!(row_in[5].to_bits(), 0.25f32.to_bits()); // 1.0 * 0.25
    assert_eq!(row_in[6].to_bits(), 0x0000_0000); // +0.0 * 0.25
    assert_eq!(row_in[7].to_bits(), 0.25f32.to_bits());

    // Unpremul ordering on egress: unpremul FIRST (0.625 / 0.5 = 1.25; -0.01 / 0.5 = -0.02),
    // THEN extended sRGB encode!
    let mut row_out = [-0.01f32, 0.25, 0.625, 0.5, -0.0005, 0.5, 0.0, 0.5];
    Srgb.linear_to_f32_inplace(&mut row_out, 4, true, true);
    assert_eq!(row_out[0].to_bits(), extended_l2s_one(-0.02).to_bits());
    assert_eq!(row_out[2].to_bits(), extended_l2s_one(1.25).to_bits());
    assert_eq!(row_out[3].to_bits(), 0.5f32.to_bits());
    assert_eq!(row_out[4].to_bits(), extended_l2s_one(-0.001).to_bits());
    assert_eq!(row_out[5].to_bits(), 0x3f80_0000); // 1.0 exact
    assert_eq!(row_out[6].to_bits(), 0x0000_0000); // +0.0 exact
    assert_eq!(row_out[7].to_bits(), 0.5f32.to_bits());
}
