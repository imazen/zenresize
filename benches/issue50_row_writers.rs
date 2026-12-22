#![allow(deprecated)]
//! Row-writer benchmarks for issue #50 numerical repair:
//! - sRGB float ingress/egress (all-normalized vs mixed signed/superwhite)
//!   across short tails (9 px) and long rows (1920 px), Gray & RGBA+alpha
//! - PQ integer writers (`linear_f32_to_u8`, `linear_f32_to_u16`) across
//!   short tails (9 px) and long rows (1920 px), Gray & RGBA+alpha+unpremul
//!
//! All mutable input clones happen in `with_input` (untimed).

use zenbench::prelude::*;
use zenresize::{Pq, Srgb, TransferCurve};

fn make_norm_row(pixels: usize, channels: usize, has_alpha: bool) -> Vec<f32> {
    let mut v = vec![0.0f32; pixels * channels];
    for p in 0..pixels {
        let t = (p as f32 + 0.5) / pixels as f32;
        for c in 0..channels {
            v[p * channels + c] = if has_alpha && c == channels - 1 {
                0.75
            } else {
                // Keep <= 0.75 when alpha=0.75 so unpremultiply stays in [0, 1].
                let scale = if has_alpha {
                    0.5 + 0.08 * c as f32
                } else {
                    0.6 + 0.15 * c as f32
                };
                (t * scale).clamp(0.0, 1.0)
            };
        }
    }
    v
}

fn make_mixed_row(pixels: usize, channels: usize, has_alpha: bool) -> Vec<f32> {
    let mut v = make_norm_row(pixels, channels, has_alpha);
    // ~5% exceptional pixels (97/1920 pixels; 97/5760 = 1.7% color lanes on RGBA, 5.05% on Gray)
    for p in (0..pixels).step_by(20) {
        let idx = p * channels;
        v[idx] = match (p / 20) % 3 {
            0 => -0.001,
            1 => -0.02,
            _ => 1.25,
        };
    }
    if pixels > 0 {
        // Also place one exceptional lane in the tail pixel
        v[(pixels - 1) * channels] = -0.001;
    }
    v
}

fn make_dense_mixed_row(pixels: usize, channels: usize, has_alpha: bool) -> Vec<f32> {
    let mut v = make_norm_row(pixels, channels, has_alpha);
    // Dense (~50% of color lanes exceptional across every SIMD chunk)
    let color_ch = if has_alpha { channels - 1 } else { channels };
    for p in 0..pixels {
        for c in 0..color_ch {
            if (p + c).is_multiple_of(2) {
                v[p * channels + c] = match (p * 3 + c) % 4 {
                    0 => -0.001,
                    1 => -0.02,
                    2 => 1.25,
                    _ => -0.5,
                };
            }
        }
    }
    v
}

fn make_pq_linear_row(pixels: usize, channels: usize, has_alpha: bool) -> Vec<f32> {
    let mut v = vec![0.0f32; pixels * channels];
    for p in 0..pixels {
        // Cover dark toe (<1e-7), small-poly ([1e-7, 1e-4)), and mid/bright ([1e-4, 1.0])
        let lin = match p % 8 {
            0 => f32::from_bits(0x33bd_ede2),
            1 => f32::from_bits(0x34e0_6325),
            2 => f32::from_bits(0x3420_7e9e),
            3 => 1e-5,
            4 => 1e-3,
            5 => 0.05,
            6 => 0.25,
            _ => 0.8,
        };
        for c in 0..channels {
            v[p * channels + c] = if has_alpha && c == channels - 1 {
                0.75
            } else {
                lin
            };
        }
    }
    v
}

fn bench_srgb_rows(suite: &mut Suite) {
    for &(label, pixels, channels, has_alpha, premul) in &[
        ("gray_9px", 9usize, 1usize, false, false),
        ("rgba_9px_alpha", 9, 4, true, false),
        ("gray_1920px", 1920, 1, false, false),
        ("rgba_1920px_alpha", 1920, 4, true, false),
        ("rgba_1920px_premul", 1920, 4, true, true),
    ] {
        let norm: &'static [f32] =
            Box::leak(make_norm_row(pixels, channels, has_alpha).into_boxed_slice());
        let mixed: &'static [f32] =
            Box::leak(make_mixed_row(pixels, channels, has_alpha).into_boxed_slice());
        let dense: &'static [f32] =
            Box::leak(make_dense_mixed_row(pixels, channels, has_alpha).into_boxed_slice());
        let bytes = (pixels * channels * 4) as u64;

        suite.group(format!("srgb_l2f_{label}"), |g| {
            g.throughput(Throughput::Bytes(bytes));
            g.bench("norm", move |b| {
                b.with_input(move || norm.to_vec()).run(move |mut row| {
                    Srgb.linear_to_f32_inplace(&mut row, channels, has_alpha, premul);
                    row
                })
            });
            g.bench("mixed", move |b| {
                b.with_input(move || mixed.to_vec()).run(move |mut row| {
                    Srgb.linear_to_f32_inplace(&mut row, channels, has_alpha, premul);
                    row
                })
            });
            g.bench("dense", move |b| {
                b.with_input(move || dense.to_vec()).run(move |mut row| {
                    Srgb.linear_to_f32_inplace(&mut row, channels, has_alpha, premul);
                    row
                })
            });
        });

        suite.group(format!("srgb_f2l_{label}"), |g| {
            g.throughput(Throughput::Bytes(bytes));
            g.bench("norm", move |b| {
                b.with_input(move || norm.to_vec()).run(move |mut row| {
                    Srgb.f32_to_linear_inplace(&mut row, channels, has_alpha, premul);
                    row
                })
            });
            g.bench("mixed", move |b| {
                b.with_input(move || mixed.to_vec()).run(move |mut row| {
                    Srgb.f32_to_linear_inplace(&mut row, channels, has_alpha, premul);
                    row
                })
            });
            g.bench("dense", move |b| {
                b.with_input(move || dense.to_vec()).run(move |mut row| {
                    Srgb.f32_to_linear_inplace(&mut row, channels, has_alpha, premul);
                    row
                })
            });
        });
    }
}

fn bench_pq_writers(suite: &mut Suite) {
    for &(label, pixels, channels, has_alpha, unpremul) in &[
        ("gray_9px", 9usize, 1usize, false, false),
        ("rgba_9px_alpha", 9, 4, true, false),
        ("gray_1920px", 1920, 1, false, false),
        ("rgba_1920px_alpha", 1920, 4, true, false),
        ("rgba_1920px_unpremul", 1920, 4, true, true),
    ] {
        let src = make_pq_linear_row(pixels, channels, has_alpha);
        let len = src.len();
        let bytes_in = (len * 4) as u64;

        let src_u8 = src.clone();
        suite.group(format!("pq_u8_{label}"), |g| {
            g.throughput(Throughput::Bytes(bytes_in));
            g.bench("linear_f32_to_u8", move |b| {
                let mut dst = vec![0u8; len];
                b.iter(|| {
                    Pq.linear_f32_to_u8(
                        black_box(&src_u8),
                        &mut dst,
                        &(),
                        channels,
                        has_alpha,
                        unpremul,
                    );
                    black_box(&dst);
                })
            });
        });

        suite.group(format!("pq_u16_{label}"), |g| {
            g.throughput(Throughput::Bytes(bytes_in));
            g.bench("linear_f32_to_u16", move |b| {
                let mut dst = vec![0u16; len];
                b.iter(|| {
                    Pq.linear_f32_to_u16(
                        black_box(&src),
                        &mut dst,
                        &(),
                        channels,
                        has_alpha,
                        unpremul,
                    );
                    black_box(&dst);
                })
            });
        });
    }
}

zenbench::main!(bench_srgb_rows, bench_pq_writers);
