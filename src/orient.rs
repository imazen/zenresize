//! Strip-tiled post-resize orientation kernels (pure safe Rust, `no_std`).
//!
//! Operates directly on the 32-row `orient_strip` buffer produced by
//! [`StreamingResize`](crate::StreamingResize) and writes contiguous horizontal
//! spans into the single oriented destination buffer (1× output-frame RAM).
//!
//! Architecture:
//! - Non-transposing row reversal (`FlipH`, `Rotate180`) dispatches to
//!   fixed-chunk `core::slice::reverse` (auto-vectorized for 1..=4 channels).
//! - Transposing orientations (`Transpose`, `Rotate90`, `Rotate270`,
//!   `Transverse`) use fixed-pixel-width direct L1-tiled gathers (zero stack
//!   scratch, zero runtime-length `memcpy`) plus compact `archmage` SIMD
//!   register-transpose kernels on the hot formats (`RGB8`, `RGBA8`, `RGBA16`
//!   on x86-64 AVX2; `RGBA8`, `RGBA16` on AArch64 NEON; `RGBA8` on WASM
//!   SIMD128). Every SIMD kernel uses pure integer-register shuffles (bit-exact
//!   for all bit patterns including signaling NaNs) and iterates column tiles
//!   outside strip sub-bands so only 4–8 destination rows / TLB entries are
//!   active while writing up to 32 contiguous pixels per destination row.

use crate::streaming::OrientOutput;

/// Strip height / L1 tile edge (in pixels) for strip-tiled transpose-on-write.
pub(crate) const ORIENT_TILE: usize = 32;

/// Extra guard elements allocated at the tail of `orient_strip` so 16-byte SIMD
/// loads on 3-byte `RGB8` pixels (`12 B + 4 B` load slop) stay unconditionally
/// in-bounds on every row and tile without edge-column guard branches.
pub(crate) const ORIENT_STRIP_GUARD: usize = 4;

/// Reverse the pixel order of a row in-place using fixed-size pixel chunks.
#[inline]
pub(crate) fn flip_h_samples<T: Copy>(row: &mut [T], channels: usize) {
    match channels {
        1 => row.reverse(),
        2 => row.as_chunks_mut::<2>().0.reverse(),
        3 => row.as_chunks_mut::<3>().0.reverse(),
        4 => row.as_chunks_mut::<4>().0.reverse(),
        _ => unreachable!("channels must be 1..=4"),
    }
}

#[inline]
fn transpose_flips(orient: OrientOutput) -> (bool, bool) {
    let rev_sy = matches!(orient, OrientOutput::Rotate90 | OrientOutput::Transverse);
    let rev_sx = matches!(orient, OrientOutput::Rotate270 | OrientOutput::Transverse);
    (rev_sy, rev_sx)
}

/// Flush a strip of `strip_h` (`1..=ORIENT_TILE`) `u8` rows starting at
/// `strip_y0` in a `src_w × src_h` raster into the transposed `src_h × src_w`
/// destination buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_strip_u8(
    strip: &[u8],
    dst: &mut [u8],
    orient: OrientOutput,
    src_w: usize,
    src_h: usize,
    strip_y0: usize,
    strip_h: usize,
    channels: usize,
) {
    debug_assert!(strip_h > 0 && strip_h <= ORIENT_TILE);
    debug_assert!((1..=4).contains(&channels));
    let (rev_sy, rev_sx) = transpose_flips(orient);

    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(token) = archmage::X64V3Token::summon() {
            match channels {
                3 if strip.len() >= strip_h * src_w * 3 + ORIENT_STRIP_GUARD => {
                    x86::transpose_3b_u8_v3(
                        token, strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h,
                    );
                    return;
                }
                4 => {
                    x86::transpose_4b_u8_v3(
                        token, strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if channels == 4
            && let Some(token) = archmage::NeonToken::summon()
        {
            neon::transpose_4b_u8_neon(
                token, strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h,
            );
            return;
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        use archmage::SimdToken;
        if channels == 4
            && let Some(token) = archmage::Wasm128Token::summon()
        {
            wasm128::transpose_4b_u8_wasm128(
                token, strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h,
            );
            return;
        }
    }

    flush_strip_scalar(
        strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, channels,
    );
}

/// Flush a strip of `strip_h` (`1..=ORIENT_TILE`) `u16` rows into `dst`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_strip_u16(
    strip: &[u16],
    dst: &mut [u16],
    orient: OrientOutput,
    src_w: usize,
    src_h: usize,
    strip_y0: usize,
    strip_h: usize,
    channels: usize,
) {
    debug_assert!(strip_h > 0 && strip_h <= ORIENT_TILE);
    debug_assert!((1..=4).contains(&channels));
    let (rev_sy, rev_sx) = transpose_flips(orient);

    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if channels == 4
            && let Some(token) = archmage::X64V3Token::summon()
        {
            x86::transpose_8b_u16_v3(
                token, strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h,
            );
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if channels == 4
            && let Some(token) = archmage::NeonToken::summon()
        {
            neon::transpose_8b_u16_neon(
                token, strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h,
            );
            return;
        }
    }

    flush_strip_scalar(
        strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, channels,
    );
}

/// Flush a strip of `strip_h` (`1..=ORIENT_TILE`) `f32` rows into `dst`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_strip_f32(
    strip: &[f32],
    dst: &mut [f32],
    orient: OrientOutput,
    src_w: usize,
    src_h: usize,
    strip_y0: usize,
    strip_h: usize,
    channels: usize,
) {
    debug_assert!(strip_h > 0 && strip_h <= ORIENT_TILE);
    debug_assert!((1..=4).contains(&channels));
    let (rev_sy, rev_sx) = transpose_flips(orient);
    flush_strip_scalar(
        strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, channels,
    );
}

/// Dispatch portable fixed-pixel-width direct gather across channel counts 1..=4.
#[allow(clippy::too_many_arguments)]
fn flush_strip_scalar<T: Copy>(
    strip: &[T],
    dst: &mut [T],
    rev_sy: bool,
    rev_sx: bool,
    src_w: usize,
    src_h: usize,
    strip_y0: usize,
    strip_h: usize,
    channels: usize,
) {
    match channels {
        1 => flush_strip_rect_chunks(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, 0, src_w, 0, strip_h,
        ),
        2 => flush_strip_rect_chunks(
            strip.as_chunks::<2>().0,
            dst.as_chunks_mut::<2>().0,
            rev_sy,
            rev_sx,
            src_w,
            src_h,
            strip_y0,
            0,
            src_w,
            0,
            strip_h,
        ),
        3 => flush_strip_rect_chunks(
            strip.as_chunks::<3>().0,
            dst.as_chunks_mut::<3>().0,
            rev_sy,
            rev_sx,
            src_w,
            src_h,
            strip_y0,
            0,
            src_w,
            0,
            strip_h,
        ),
        4 => flush_strip_rect_chunks(
            strip.as_chunks::<4>().0,
            dst.as_chunks_mut::<4>().0,
            rev_sy,
            rev_sx,
            src_w,
            src_h,
            strip_y0,
            0,
            src_w,
            0,
            strip_h,
        ),
        _ => unreachable!("channels must be 1..=4"),
    }
}

/// Flush the disjoint right (`[full_w, src_w) × [0, full_r)`) and bottom
/// (`[0, src_w) × [full_r, strip_h)`) edge strips left uncovered by a SIMD pass.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[allow(clippy::too_many_arguments)]
fn flush_strip_edges<T: Copy, const C: usize>(
    strip: &[T],
    dst: &mut [T],
    rev_sy: bool,
    rev_sx: bool,
    src_w: usize,
    src_h: usize,
    strip_y0: usize,
    strip_h: usize,
    full_w: usize,
    full_r: usize,
) {
    if full_w == src_w && full_r == strip_h {
        return;
    }
    let strip_px = strip.as_chunks::<C>().0;
    let dst_px = dst.as_chunks_mut::<C>().0;
    flush_strip_rect_chunks(
        strip_px, dst_px, rev_sy, rev_sx, src_w, src_h, strip_y0, full_w, src_w, 0, full_r,
    );
    flush_strip_rect_chunks(
        strip_px, dst_px, rev_sy, rev_sx, src_w, src_h, strip_y0, 0, src_w, full_r, strip_h,
    );
}

/// Zero-stack-scratch L1-tiled direct gather from `orient_strip` into `dst`
/// over pixel sub-rectangle `[x_start, x_end) × [r_start, r_end)`.
///
/// Single-loop body marked `#[inline(never)]` so LLVM keeps one compact
/// copy per pixel chunk type instead of duplicating/unrolling both directions
/// across every caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn flush_strip_rect_chunks<P: Copy>(
    strip: &[P],
    dst: &mut [P],
    rev_sy: bool,
    rev_sx: bool,
    src_w: usize,
    src_h: usize,
    strip_y0: usize,
    x_start: usize,
    x_end: usize,
    r_start: usize,
    r_end: usize,
) {
    let sub_h = r_end - r_start;
    if sub_h == 0 || x_start >= x_end {
        return;
    }
    let dst_w = src_h;
    let dx_base = if rev_sy {
        src_h - strip_y0 - r_end
    } else {
        strip_y0 + r_start
    };
    let sstep = if rev_sy { src_w.wrapping_neg() } else { src_w };
    let r_init = if rev_sy { r_end - 1 } else { r_start };
    let mut x0 = x_start;
    while x0 < x_end {
        let tile_w = (x_end - x0).min(ORIENT_TILE);
        for step in 0..tile_w {
            let (dy, sx) = if rev_sx {
                (src_w - x0 - tile_w + step, x0 + tile_w - 1 - step)
            } else {
                (x0 + step, x0 + step)
            };
            let mut soff = r_init * src_w + sx;
            for dpx in &mut dst[dy * dst_w + dx_base..][..sub_h] {
                *dpx = strip[soff];
                soff = soff.wrapping_add(sstep);
            }
        }
        x0 += tile_w;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::flush_strip_edges;
    use archmage::prelude::*;

    /// 4-col × 8-row 3-byte (`RGB8`) AVX2 strip transpose.
    ///
    /// Relies on [`ORIENT_STRIP_GUARD`](super::ORIENT_STRIP_GUARD) (`+4` bytes)
    /// so every 16-byte load (`12 B` of RGB8 + `4 B` slop) stays in-bounds.
    /// Stores are slop-free `16 + 8 = 24` bytes.
    #[allow(clippy::too_many_arguments)]
    #[arcane(import_intrinsics)]
    pub(super) fn transpose_3b_u8_v3(
        _token: X64V3Token,
        strip: &[u8],
        dst: &mut [u8],
        rev_sy: bool,
        rev_sx: bool,
        src_w: usize,
        src_h: usize,
        strip_y0: usize,
        strip_h: usize,
    ) {
        const EXPAND: [u8; 16] = [0, 1, 2, 128, 3, 4, 5, 128, 6, 7, 8, 128, 9, 10, 11, 128];
        const COMPRESS_FWD: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 128, 128, 128, 128];
        const COMPRESS_REV: [u8; 16] = [12, 13, 14, 8, 9, 10, 4, 5, 6, 0, 1, 2, 128, 128, 128, 128];

        let expand = _mm256_broadcastsi128_si256(_mm_loadu_si128(&EXPAND));
        let compress = _mm256_broadcastsi128_si256(_mm_loadu_si128(if rev_sy {
            &COMPRESS_REV
        } else {
            &COMPRESS_FWD
        }));
        let merge = if rev_sy {
            _mm256_setr_epi32(4, 5, 6, 0, 1, 2, 6, 7)
        } else {
            _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 6, 7)
        };

        let full_w = src_w & !3;
        let full_r = strip_h & !7;
        let ntiles = full_w / 4;
        let nbands = full_r / 8;
        let sstride = src_w * 3;
        let dstride = src_h * 3;

        for ti in 0..ntiles {
            let sx = if rev_sx {
                (ntiles - 1 - ti) * 4
            } else {
                ti * 4
            };
            for bi in 0..nbands {
                let r0 = if rev_sy {
                    (nbands - 1 - bi) * 8
                } else {
                    bi * 8
                };
                let dx = if rev_sy {
                    src_h - strip_y0 - r0 - 8
                } else {
                    strip_y0 + r0
                };
                let base = r0 * sstride + sx * 3;
                macro_rules! ld {
                    ($i:literal) => {{
                        let a: &[u8; 16] = strip[base + $i * sstride..base + $i * sstride + 16]
                            .try_into()
                            .unwrap();
                        _mm_loadu_si128(a)
                    }};
                }
                let p0 = _mm256_shuffle_epi8(_mm256_set_m128i(ld!(4), ld!(0)), expand);
                let p1 = _mm256_shuffle_epi8(_mm256_set_m128i(ld!(5), ld!(1)), expand);
                let p2 = _mm256_shuffle_epi8(_mm256_set_m128i(ld!(6), ld!(2)), expand);
                let p3 = _mm256_shuffle_epi8(_mm256_set_m128i(ld!(7), ld!(3)), expand);
                let t0 = _mm256_unpacklo_epi32(p0, p1);
                let t1 = _mm256_unpacklo_epi32(p2, p3);
                let t2 = _mm256_unpackhi_epi32(p0, p1);
                let t3 = _mm256_unpackhi_epi32(p2, p3);
                let cols = [
                    _mm256_unpacklo_epi64(t0, t1),
                    _mm256_unpackhi_epi64(t0, t1),
                    _mm256_unpacklo_epi64(t2, t3),
                    _mm256_unpackhi_epi64(t2, t3),
                ];
                for (c, &col) in cols.iter().enumerate() {
                    let packed =
                        _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(col, compress), merge);
                    let dy = if rev_sx { src_w - 1 - (sx + c) } else { sx + c };
                    let doff = dy * dstride + dx * 3;
                    let (head, tail) = dst[doff..doff + 24].split_at_mut(16);
                    let head: &mut [u8; 16] = head.try_into().unwrap();
                    let tail: &mut [u8; 8] = tail.try_into().unwrap();
                    _mm_storeu_si128(head, _mm256_castsi256_si128(packed));
                    _mm_storeu_si64(tail, _mm256_extracti128_si256::<1>(packed));
                }
            }
        }
        flush_strip_edges::<u8, 3>(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, full_w, full_r,
        );
    }

    /// 8×8 4-byte (`RGBA8`) AVX2 strip transpose.
    #[allow(clippy::too_many_arguments)]
    #[arcane(import_intrinsics)]
    pub(super) fn transpose_4b_u8_v3(
        _token: X64V3Token,
        strip: &[u8],
        dst: &mut [u8],
        rev_sy: bool,
        rev_sx: bool,
        src_w: usize,
        src_h: usize,
        strip_y0: usize,
        strip_h: usize,
    ) {
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let full_w = src_w & !7;
        let full_r = strip_h & !7;
        let ntiles = full_w / 8;
        let nbands = full_r / 8;
        let sstride = src_w * 4;
        let dstride = src_h * 4;

        for ti in 0..ntiles {
            let sx = if rev_sx {
                (ntiles - 1 - ti) * 8
            } else {
                ti * 8
            };
            for bi in 0..nbands {
                let r0 = if rev_sy {
                    (nbands - 1 - bi) * 8
                } else {
                    bi * 8
                };
                let dx = if rev_sy {
                    src_h - strip_y0 - r0 - 8
                } else {
                    strip_y0 + r0
                };
                let base = r0 * sstride + sx * 4;
                macro_rules! ld {
                    ($i:literal) => {{
                        let a: &[u8; 32] = strip[base + $i * sstride..base + $i * sstride + 32]
                            .try_into()
                            .unwrap();
                        _mm256_loadu_si256(a)
                    }};
                }
                let (r0v, r1v, r2v, r3v) = (ld!(0), ld!(1), ld!(2), ld!(3));
                let (r4v, r5v, r6v, r7v) = (ld!(4), ld!(5), ld!(6), ld!(7));
                let t0 = _mm256_unpacklo_epi32(r0v, r1v);
                let t1 = _mm256_unpackhi_epi32(r0v, r1v);
                let t2 = _mm256_unpacklo_epi32(r2v, r3v);
                let t3 = _mm256_unpackhi_epi32(r2v, r3v);
                let t4 = _mm256_unpacklo_epi32(r4v, r5v);
                let t5 = _mm256_unpackhi_epi32(r4v, r5v);
                let t6 = _mm256_unpacklo_epi32(r6v, r7v);
                let t7 = _mm256_unpackhi_epi32(r6v, r7v);
                let u0 = _mm256_unpacklo_epi64(t0, t2);
                let u1 = _mm256_unpackhi_epi64(t0, t2);
                let u2 = _mm256_unpacklo_epi64(t1, t3);
                let u3 = _mm256_unpackhi_epi64(t1, t3);
                let u4 = _mm256_unpacklo_epi64(t4, t6);
                let u5 = _mm256_unpackhi_epi64(t4, t6);
                let u6 = _mm256_unpacklo_epi64(t5, t7);
                let u7 = _mm256_unpackhi_epi64(t5, t7);
                let cols = [
                    _mm256_permute2x128_si256::<0x20>(u0, u4),
                    _mm256_permute2x128_si256::<0x20>(u1, u5),
                    _mm256_permute2x128_si256::<0x20>(u2, u6),
                    _mm256_permute2x128_si256::<0x20>(u3, u7),
                    _mm256_permute2x128_si256::<0x31>(u0, u4),
                    _mm256_permute2x128_si256::<0x31>(u1, u5),
                    _mm256_permute2x128_si256::<0x31>(u2, u6),
                    _mm256_permute2x128_si256::<0x31>(u3, u7),
                ];
                for (c, &col) in cols.iter().enumerate() {
                    let col = if rev_sy {
                        _mm256_permutevar8x32_epi32(col, rev)
                    } else {
                        col
                    };
                    let dy = if rev_sx { src_w - 1 - (sx + c) } else { sx + c };
                    let doff = dy * dstride + dx * 4;
                    let out: &mut [u8; 32] = (&mut dst[doff..doff + 32]).try_into().unwrap();
                    _mm256_storeu_si256(out, col);
                }
            }
        }
        flush_strip_edges::<u8, 4>(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, full_w, full_r,
        );
    }

    /// 4×4 8-byte (`RGBA16`) AVX2 strip transpose.
    #[allow(clippy::too_many_arguments)]
    #[arcane(import_intrinsics)]
    pub(super) fn transpose_8b_u16_v3(
        _token: X64V3Token,
        strip: &[u16],
        dst: &mut [u16],
        rev_sy: bool,
        rev_sx: bool,
        src_w: usize,
        src_h: usize,
        strip_y0: usize,
        strip_h: usize,
    ) {
        let full_w = src_w & !3;
        let full_r = strip_h & !3;
        let ntiles = full_w / 4;
        let nbands = full_r / 4;
        let sstride = src_w * 4;
        let dstride = src_h * 4;

        for ti in 0..ntiles {
            let sx = if rev_sx {
                (ntiles - 1 - ti) * 4
            } else {
                ti * 4
            };
            for bi in 0..nbands {
                let r0 = if rev_sy {
                    (nbands - 1 - bi) * 4
                } else {
                    bi * 4
                };
                let dx = if rev_sy {
                    src_h - strip_y0 - r0 - 4
                } else {
                    strip_y0 + r0
                };
                let base = r0 * sstride + sx * 4;
                macro_rules! ld {
                    ($i:literal) => {{
                        let a: &[u16; 16] = strip[base + $i * sstride..base + $i * sstride + 16]
                            .try_into()
                            .unwrap();
                        _mm256_loadu_si256(a)
                    }};
                }
                let (a0, a1, a2, a3) = (ld!(0), ld!(1), ld!(2), ld!(3));
                let b0 = _mm256_unpacklo_epi64(a0, a1);
                let b1 = _mm256_unpackhi_epi64(a0, a1);
                let b2 = _mm256_unpacklo_epi64(a2, a3);
                let b3 = _mm256_unpackhi_epi64(a2, a3);
                let cols = [
                    _mm256_permute2x128_si256::<0x20>(b0, b2),
                    _mm256_permute2x128_si256::<0x20>(b1, b3),
                    _mm256_permute2x128_si256::<0x31>(b0, b2),
                    _mm256_permute2x128_si256::<0x31>(b1, b3),
                ];
                for (c, &col) in cols.iter().enumerate() {
                    let col = if rev_sy {
                        _mm256_permute4x64_epi64::<0x1B>(col)
                    } else {
                        col
                    };
                    let dy = if rev_sx { src_w - 1 - (sx + c) } else { sx + c };
                    let doff = dy * dstride + dx * 4;
                    let out: &mut [u16; 16] = (&mut dst[doff..doff + 16]).try_into().unwrap();
                    _mm256_storeu_si256(out, col);
                }
            }
        }
        flush_strip_edges::<u16, 4>(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, full_w, full_r,
        );
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::flush_strip_edges;
    use archmage::prelude::*;

    /// 4×4 4-byte (`RGBA8`) NEON strip transpose.
    #[allow(clippy::too_many_arguments)]
    #[arcane(import_intrinsics)]
    pub(super) fn transpose_4b_u8_neon(
        _token: NeonToken,
        strip: &[u8],
        dst: &mut [u8],
        rev_sy: bool,
        rev_sx: bool,
        src_w: usize,
        src_h: usize,
        strip_y0: usize,
        strip_h: usize,
    ) {
        let full_w = src_w & !3;
        let full_r = strip_h & !3;
        let ntiles = full_w / 4;
        let nbands = full_r / 4;
        let sstride = src_w * 4;
        let dstride = src_h * 4;

        for ti in 0..ntiles {
            let sx = if rev_sx {
                (ntiles - 1 - ti) * 4
            } else {
                ti * 4
            };
            for bi in 0..nbands {
                let r0 = if rev_sy {
                    (nbands - 1 - bi) * 4
                } else {
                    bi * 4
                };
                let dx = if rev_sy {
                    src_h - strip_y0 - r0 - 4
                } else {
                    strip_y0 + r0
                };
                let base = r0 * sstride + sx * 4;
                macro_rules! ld {
                    ($i:literal) => {{
                        let a: &[u8; 16] = strip[base + $i * sstride..base + $i * sstride + 16]
                            .try_into()
                            .unwrap();
                        vreinterpretq_u32_u8(vld1q_u8(a))
                    }};
                }
                let (r0v, r1v, r2v, r3v) = (ld!(0), ld!(1), ld!(2), ld!(3));
                let t0 = vzipq_u32(r0v, r2v);
                let t1 = vzipq_u32(r1v, r3v);
                let c0 = vzipq_u32(t0.0, t1.0);
                let c1 = vzipq_u32(t0.1, t1.1);
                let cols = [c0.0, c0.1, c1.0, c1.1];
                for (c, &col) in cols.iter().enumerate() {
                    let v = if rev_sy {
                        let r = vrev64q_u32(col);
                        vextq_u32::<2>(r, r)
                    } else {
                        col
                    };
                    let dy = if rev_sx { src_w - 1 - (sx + c) } else { sx + c };
                    let doff = dy * dstride + dx * 4;
                    let out: &mut [u8; 16] = (&mut dst[doff..doff + 16]).try_into().unwrap();
                    vst1q_u8(out, vreinterpretq_u8_u32(v));
                }
            }
        }
        flush_strip_edges::<u8, 4>(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, full_w, full_r,
        );
    }

    /// 2×2 8-byte (`RGBA16`) NEON strip transpose.
    #[allow(clippy::too_many_arguments)]
    #[arcane(import_intrinsics)]
    pub(super) fn transpose_8b_u16_neon(
        _token: NeonToken,
        strip: &[u16],
        dst: &mut [u16],
        rev_sy: bool,
        rev_sx: bool,
        src_w: usize,
        src_h: usize,
        strip_y0: usize,
        strip_h: usize,
    ) {
        let full_w = src_w & !1;
        let full_r = strip_h & !1;
        let ntiles = full_w / 2;
        let nbands = full_r / 2;
        let sstride = src_w * 4;
        let dstride = src_h * 4;

        for ti in 0..ntiles {
            let sx = if rev_sx {
                (ntiles - 1 - ti) * 2
            } else {
                ti * 2
            };
            for bi in 0..nbands {
                let r0 = if rev_sy {
                    (nbands - 1 - bi) * 2
                } else {
                    bi * 2
                };
                let dx = if rev_sy {
                    src_h - strip_y0 - r0 - 2
                } else {
                    strip_y0 + r0
                };
                let base = r0 * sstride + sx * 4;
                let a0: &[u16; 8] = strip[base..base + 8].try_into().unwrap();
                let a1: &[u16; 8] = strip[base + sstride..base + sstride + 8]
                    .try_into()
                    .unwrap();
                let v0 = vld1q_u16(a0);
                let v1 = vld1q_u16(a1);
                let cols = if rev_sy {
                    [
                        vcombine_u16(vget_low_u16(v1), vget_low_u16(v0)),
                        vcombine_u16(vget_high_u16(v1), vget_high_u16(v0)),
                    ]
                } else {
                    [
                        vcombine_u16(vget_low_u16(v0), vget_low_u16(v1)),
                        vcombine_u16(vget_high_u16(v0), vget_high_u16(v1)),
                    ]
                };
                for (c, &col) in cols.iter().enumerate() {
                    let dy = if rev_sx { src_w - 1 - (sx + c) } else { sx + c };
                    let doff = dy * dstride + dx * 4;
                    let out: &mut [u16; 8] = (&mut dst[doff..doff + 8]).try_into().unwrap();
                    vst1q_u16(out, col);
                }
            }
        }
        flush_strip_edges::<u16, 4>(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, full_w, full_r,
        );
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm128 {
    use super::flush_strip_edges;
    use archmage::Wasm128Token;

    /// 4×4 4-byte (`RGBA8`) WASM SIMD128 strip transpose.
    #[allow(clippy::too_many_arguments)]
    #[archmage::attune(wasm128, import_intrinsics)]
    pub(super) fn transpose_4b_u8_wasm128(
        _token: Wasm128Token,
        strip: &[u8],
        dst: &mut [u8],
        rev_sy: bool,
        rev_sx: bool,
        src_w: usize,
        src_h: usize,
        strip_y0: usize,
        strip_h: usize,
    ) {
        let full_w = src_w & !3;
        let full_r = strip_h & !3;
        let ntiles = full_w / 4;
        let nbands = full_r / 4;
        let sstride = src_w * 4;
        let dstride = src_h * 4;

        for ti in 0..ntiles {
            let sx = if rev_sx {
                (ntiles - 1 - ti) * 4
            } else {
                ti * 4
            };
            for bi in 0..nbands {
                let r0 = if rev_sy {
                    (nbands - 1 - bi) * 4
                } else {
                    bi * 4
                };
                let dx = if rev_sy {
                    src_h - strip_y0 - r0 - 4
                } else {
                    strip_y0 + r0
                };
                let base = r0 * sstride + sx * 4;
                macro_rules! ld {
                    ($i:literal) => {{
                        let a: &[u8; 16] = strip[base + $i * sstride..base + $i * sstride + 16]
                            .try_into()
                            .unwrap();
                        v128_load(a)
                    }};
                }
                let (r0v, r1v, r2v, r3v) = (ld!(0), ld!(1), ld!(2), ld!(3));
                let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0v, r1v);
                let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0v, r1v);
                let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2v, r3v);
                let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2v, r3v);
                let cols = [
                    i32x4_shuffle::<0, 1, 4, 5>(t0, t2),
                    i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                    i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                    i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                ];
                for (c, &col) in cols.iter().enumerate() {
                    let v = if rev_sy {
                        i32x4_shuffle::<3, 2, 1, 0>(col, col)
                    } else {
                        col
                    };
                    let dy = if rev_sx { src_w - 1 - (sx + c) } else { sx + c };
                    let doff = dy * dstride + dx * 4;
                    let out: &mut [u8; 16] = (&mut dst[doff..doff + 16]).try_into().unwrap();
                    v128_store(out, v);
                }
            }
        }
        flush_strip_edges::<u8, 4>(
            strip, dst, rev_sy, rev_sx, src_w, src_h, strip_y0, strip_h, full_w, full_r,
        );
    }
}
