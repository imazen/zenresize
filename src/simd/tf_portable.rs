//! Portable transfer function row processor using magetypes f32x4.
//!
//! Generic over any token implementing `F32x4Convert` (NEON, WASM128, etc.).
//! Transfer function implementations now live in `linear-srgb`; this module
//! provides only the row-level batch processor with alpha handling.

use magetypes::simd::backends::F32x4Convert;
use magetypes::simd::generic::{f32x4, i32x4};

/// Apply a 4-wide transfer function to a row of f32 values in-place.
///
/// For RGBA (4ch, has_alpha): processes 4 floats (1 pixel) at a time,
/// restoring alpha channel. For no-alpha: processes 4 floats flat.
#[inline(always)]
pub(super) fn tf_row_inplace<T: F32x4Convert>(
    t: T,
    row: &mut [f32],
    channels: usize,
    has_alpha: bool,
    tf_x4: impl Fn(T, f32x4<T>) -> f32x4<T>,
    tf_scalar: fn(f32) -> f32,
) {
    if has_alpha && channels == 4 {
        // RGBA: process 4 floats (1 pixel) at a time, restore alpha
        let (chunks, _tail) = f32x4::<T>::partition_slice_mut_t(t, row);
        for chunk in chunks.iter_mut() {
            let alpha = chunk[3];
            let v = f32x4::load_t(t, chunk);
            let converted = tf_x4(t, v);
            converted.store(chunk);
            chunk[3] = alpha;
        }
        // No tail — RGBA row length is always a multiple of 4
    } else if has_alpha && channels >= 2 {
        // Non-4ch with alpha: per-pixel, skip last channel
        for pixel in row.chunks_exact_mut(channels) {
            for v in &mut pixel[..channels - 1] {
                *v = tf_scalar(*v);
            }
        }
    } else {
        // No alpha: process all values flat, 4 at a time
        let (chunks, tail) = f32x4::<T>::partition_slice_mut_t(t, row);
        for chunk in chunks.iter_mut() {
            let v = f32x4::load_t(t, chunk);
            let converted = tf_x4(t, v);
            converted.store(chunk);
        }
        for v in tail.iter_mut() {
            *v = tf_scalar(*v);
        }
    }
}

/// sRGB-specific 4-wide row processor with single-pass exceptional-lane
/// detection and batched portable `linear-srgb` extended-slice cold fallback.
#[inline(always)]
pub(super) fn srgb_row_inplace<T: F32x4Convert>(
    t: T,
    row: &mut [f32],
    channels: usize,
    has_alpha: bool,
    tf_x4: impl Fn(T, f32x4<T>) -> f32x4<T>,
    tf_scalar: fn(f32) -> f32,
    extended_slice: fn(&mut [f32]),
) {
    let zero = f32x4::splat_t(t, 0.0);
    let one = f32x4::splat_t(t, 1.0);

    if has_alpha && channels == 4 {
        let color_mask = i32x4::from_array_t(t, [-1, -1, -1, 0]);
        let (chunks, _tail) = f32x4::<T>::partition_slice_mut_t(t, row);
        let mut first_hit: Option<(usize, [f32; 4], u32)> = None;
        for (chunk_i, chunk) in chunks.iter_mut().enumerate() {
            let alpha = chunk[3];
            let v = f32x4::load_t(t, chunk);
            let converted = tf_x4(t, v);
            let oob =
                (v.simd_lt(zero).bitcast_to_i32() | v.simd_gt(one).bitcast_to_i32()) & color_mask;
            converted.store(chunk);
            chunk[3] = alpha;
            if oob.any_true() {
                let orig = v.to_array();
                let oob_bits = oob.bitmask();
                if super::any_finite_oob(&orig, oob_bits) {
                    first_hit = Some((chunk_i * 4, orig, oob_bits));
                    break;
                }
            }
        }
        if let Some((base, orig, oob_bits)) = first_hit {
            srgb_rgba_finish_mixed(t, row, base, &orig, oob_bits, &tf_x4, extended_slice);
        }
    } else if has_alpha && channels >= 2 {
        super::scalar::srgb_row_non4_alpha_batched(row, channels, tf_scalar, extended_slice);
    } else {
        let (chunks, _tail) = f32x4::<T>::partition_slice_mut_t(t, row);
        let mut first_hit: Option<(usize, [f32; 4], u32)> = None;
        for (chunk_i, chunk) in chunks.iter_mut().enumerate() {
            let v = f32x4::load_t(t, chunk);
            let converted = tf_x4(t, v);
            let oob = v.simd_lt(zero).bitcast_to_i32() | v.simd_gt(one).bitcast_to_i32();
            converted.store(chunk);
            if oob.any_true() {
                let orig = v.to_array();
                let oob_bits = oob.bitmask();
                if super::any_finite_oob(&orig, oob_bits) {
                    first_hit = Some((chunk_i * 4, orig, oob_bits));
                    break;
                }
            }
        }
        if let Some((base, orig, oob_bits)) = first_hit {
            srgb_flat_finish_mixed(
                t,
                row,
                base,
                &orig,
                oob_bits,
                &tf_x4,
                tf_scalar,
                extended_slice,
            );
            return;
        }
        let tail_start = (row.len() / 4) * 4;
        let tail_len = row.len() - tail_start;
        if tail_len > 0 {
            let mut exc_idx = [0usize; 3];
            let mut exc_val = [0.0f32; 3];
            let mut exc_count = 0usize;
            for i in 0..tail_len {
                let v = row[tail_start + i];
                if v.is_finite() && !(0.0..=1.0).contains(&v) {
                    exc_idx[exc_count] = tail_start + i;
                    exc_val[exc_count] = v;
                    exc_count += 1;
                } else {
                    row[tail_start + i] = tf_scalar(v);
                }
            }
            if exc_count > 0 {
                super::flush_srgb_extended_batch(
                    row,
                    &exc_idx[..exc_count],
                    &mut exc_val[..exc_count],
                    extended_slice,
                );
            }
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn srgb_rgba_finish_mixed<T: F32x4Convert>(
    t: T,
    row: &mut [f32],
    first_base: usize,
    first_orig: &[f32; 4],
    first_oob: u32,
    tf_x4: &impl Fn(T, f32x4<T>) -> f32x4<T>,
    extended_slice: fn(&mut [f32]),
) {
    let mut exc_idx = [0usize; super::SRGB_EXT_BATCH];
    let mut exc_val = [0.0f32; super::SRGB_EXT_BATCH];
    let mut exc_count = 0usize;

    super::push_srgb_extended_lanes(
        row,
        first_base,
        first_orig,
        first_oob,
        &mut exc_idx,
        &mut exc_val,
        &mut exc_count,
        extended_slice,
    );

    let zero = f32x4::splat_t(t, 0.0);
    let one = f32x4::splat_t(t, 1.0);
    let color_mask = i32x4::from_array_t(t, [-1, -1, -1, 0]);
    let n_chunks = row.len() / 4;
    for chunk_i in (first_base / 4 + 1)..n_chunks {
        let base = chunk_i * 4;
        let chunk: &mut [f32; 4] = (&mut row[base..base + 4]).try_into().unwrap();
        let alpha = chunk[3];
        let v = f32x4::load_t(t, chunk);
        let converted = tf_x4(t, v);
        let oob = (v.simd_lt(zero).bitcast_to_i32() | v.simd_gt(one).bitcast_to_i32()) & color_mask;
        converted.store(chunk);
        chunk[3] = alpha;
        if oob.any_true() {
            let orig = v.to_array();
            super::push_srgb_extended_lanes(
                row,
                base,
                &orig,
                oob.bitmask(),
                &mut exc_idx,
                &mut exc_val,
                &mut exc_count,
                extended_slice,
            );
        }
    }

    if exc_count > 0 {
        super::flush_srgb_extended_batch(
            row,
            &exc_idx[..exc_count],
            &mut exc_val[..exc_count],
            extended_slice,
        );
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn srgb_flat_finish_mixed<T: F32x4Convert>(
    t: T,
    row: &mut [f32],
    first_base: usize,
    first_orig: &[f32; 4],
    first_oob: u32,
    tf_x4: &impl Fn(T, f32x4<T>) -> f32x4<T>,
    tf_scalar: fn(f32) -> f32,
    extended_slice: fn(&mut [f32]),
) {
    let mut exc_idx = [0usize; super::SRGB_EXT_BATCH];
    let mut exc_val = [0.0f32; super::SRGB_EXT_BATCH];
    let mut exc_count = 0usize;

    super::push_srgb_extended_lanes(
        row,
        first_base,
        first_orig,
        first_oob,
        &mut exc_idx,
        &mut exc_val,
        &mut exc_count,
        extended_slice,
    );

    let zero = f32x4::splat_t(t, 0.0);
    let one = f32x4::splat_t(t, 1.0);
    let n_chunks = row.len() / 4;
    for chunk_i in (first_base / 4 + 1)..n_chunks {
        let base = chunk_i * 4;
        let chunk: &mut [f32; 4] = (&mut row[base..base + 4]).try_into().unwrap();
        let v = f32x4::load_t(t, chunk);
        let converted = tf_x4(t, v);
        let oob = v.simd_lt(zero).bitcast_to_i32() | v.simd_gt(one).bitcast_to_i32();
        converted.store(chunk);
        if oob.any_true() {
            let orig = v.to_array();
            super::push_srgb_extended_lanes(
                row,
                base,
                &orig,
                oob.bitmask(),
                &mut exc_idx,
                &mut exc_val,
                &mut exc_count,
                extended_slice,
            );
        }
    }

    let tail_start = n_chunks * 4;
    for i in tail_start..row.len() {
        let v = row[i];
        if v.is_finite() && !(0.0..=1.0).contains(&v) {
            exc_idx[exc_count] = i;
            exc_val[exc_count] = v;
            exc_count += 1;
            if exc_count == super::SRGB_EXT_BATCH {
                super::flush_srgb_extended_batch(
                    row,
                    &exc_idx[..],
                    &mut exc_val[..],
                    extended_slice,
                );
                exc_count = 0;
            }
        } else {
            row[i] = tf_scalar(v);
        }
    }

    if exc_count > 0 {
        super::flush_srgb_extended_batch(
            row,
            &exc_idx[..exc_count],
            &mut exc_val[..exc_count],
            extended_slice,
        );
    }
}
