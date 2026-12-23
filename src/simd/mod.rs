//! SIMD-accelerated convolution kernels.
//!
//! Uses archmage attuned! dispatch to select the best available implementation:
//! - x86_64: AVX2+FMA (X64V3Token)
//! - AArch64: NEON via magetypes (NeonToken)
//! - WASM32: SIMD128 via magetypes (Wasm128Token)
//! - Fallback: Scalar
#![allow(clippy::too_many_arguments)]

#[cfg(feature = "convert")]
pub(crate) mod exact;
mod opaque;
pub(crate) use opaque::rgba8 as rgba8_is_opaque;
pub(crate) mod gray_alpha;
mod output;
mod rgb;
pub(crate) use output::encode_i16_output;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub(crate) use rgb::RgbDownscale;
#[cfg(target_arch = "x86_64")]
pub(crate) use rgb::RgbUpscale;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use rgb::u8_to_f16 as rgb8_to_f16_row;

mod scalar;
#[allow(unused_imports)]
use scalar::*;

#[cfg(target_arch = "x86_64")]
#[allow(clippy::excessive_precision)]
mod x86;
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use x86::*;

// Portable SIMD kernels shared by NEON and WASM128.
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
mod wide_kernels;

// Portable transfer function SIMD kernels via magetypes f32x4
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
mod tf_portable;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)]
use neon::*;

#[cfg(target_arch = "wasm32")]
mod wasm128;
#[cfg(target_arch = "wasm32")]
#[allow(unused_imports)]
use wasm128::*;

use crate::weights::{F32WeightTable, I16WeightTable};

/// Widen half-rounded values into the WASM row cache.
#[cfg(target_arch = "wasm32")]
pub(crate) fn round_to_f16_values(input: &[f32], output: &mut [f32]) {
    archmage::attuned!(round_to_f16_values(input, output))
}

#[cfg(target_arch = "wasm32")]
fn round_to_f16_values_scalar_t(_: archmage::ScalarToken, input: &[f32], output: &mut [f32]) {
    for (&src, dst) in input.iter().zip(output) {
        *dst = scalar::f16_to_f32_soft(scalar::f32_to_f16_soft(src));
    }
}

/// Horizontally filter one row of f32 pixels.
pub(crate) fn filter_h_row_f32(
    input: &[f32],
    output: &mut [f32],
    weights: &F32WeightTable,
    channels: usize,
) {
    if channels == 3 {
        return rgb::filter_f32(input, output, weights);
    }
    archmage::attuned!(filter_h_row_f32(input, output, weights, channels))
}

/// Vertically filter accumulated rows into one output row.
pub(crate) fn filter_v_row_f32(rows: &[&[f32]], output: &mut [f32], weights: &[f32]) {
    archmage::attuned!(filter_v_row_f32(rows, output, weights))
}

/// Convert a row of u8 pixels to f32 (divide by 255).
pub(crate) fn u8_to_f32_row(input: &[u8], output: &mut [f32]) {
    // aarch64: the NEON kernel is SLOWER than the scalar one here. NEON is
    // baseline on AArch64, so LLVM autovectorises the scalar body, and this
    // kernel's per-4-pixel `i32x4::from_array_t([a as i32, b as i32, ...])`
    // widening is scalar lane-assembly that the autovectoriser does better.
    // Measured on a 1920-px RGBA row (benches/kernel_tiers.rs):
    //   neon 2.00us vs scalar 1.20us  (0.60x — 1.67x slower)
    // Bit-identical: verified 0 differing lanes at n = 7680/1023/17/4/3/1.
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        crate::simd::scalar::u8_to_f32_row_scalar_t(
            archmage::ScalarToken::summon().expect("scalar token is infallible"),
            input,
            output,
        )
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        archmage::attuned!(u8_to_f32_row(input, output))
    }
}

/// Convert a row of f32 pixels to u8 (multiply by 255, round, clamp).
pub(crate) fn f32_to_u8_row(input: &[f32], output: &mut [u8]) {
    archmage::attuned!(f32_to_u8_row(input, output))
}

/// Encode bytes with the scalar path's two roundings at every tier.
pub(crate) fn f32_to_u8_row_exact(input: &[f32], output: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(token) = archmage::X64V3Token::summon() {
            return x86::f32_to_u8_row_exact_v3_t(token, input, output);
        }
    }
    f32_to_u8_row(input, output);
}

/// FUSED `u8 -> f32` + premultiply for one RGBA row.
///
/// The pair `u8_to_f32_row(src, dst); premultiply_alpha_row(dst)` was the
/// shape every caller used (transfer.rs, streaming.rs). Run separately those
/// touch memory three times for a 1920px row: read 7.5 KB u8 + write 30 KB
/// f32, then read 30 KB f32 + write 30 KB f32. Fused it is read 7.5 KB +
/// write 30 KB, once — the intermediate never leaves registers.
///
/// This is the "widen the target-feature region" fix rather than a new
/// kernel: the win is the eliminated round trip through cache, plus one
/// fewer `#[arcane]` boundary per row (measured at ~8% of a row kernel in
/// `benches/kernel_tiers.rs`).
///
/// Bit-exact with running the two in sequence: each channel is
/// `(b as f32) * (1.0/255.0)` and then, for RGB only, `* a` — the same two
/// roundings in the same order. Gated by `fused_u8_premul_matches_sequence`.
pub(crate) fn u8_to_f32_premultiply_row(input: &[u8], output: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        use archmage::SimdToken;
        if let Some(t) = archmage::NeonToken::summon() {
            return neon::u8_to_f32_premultiply_row_neon(t, input, output);
        }
    }
    u8_to_f32_row(input, output);
    premultiply_alpha_row(output);
}

/// Premultiply alpha in-place on RGBA f32 row.
pub(crate) fn premultiply_alpha_row(row: &mut [f32]) {
    archmage::attuned!(premultiply_alpha_row(row))
}

/// Unpremultiply alpha in-place on RGBA f32 row.
pub(crate) fn unpremultiply_alpha_row(row: &mut [f32]) {
    archmage::attuned!(unpremultiply_alpha_row(row))
}

/// Unpremultiply and encode a linear RGBA f32 row when NEON is active.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn try_unpremultiply_encode_srgb_neon(row: &mut [f32], dst: &mut [u8]) -> bool {
    use archmage::SimdToken;

    let Some(token) = archmage::NeonToken::summon() else {
        return false;
    };
    neon::unpremultiply_encode_srgb_neon_t(token, row, dst);
    true
}

/// Alpha handling for the packed gray/alpha and RGBA layouts.
pub(crate) fn premultiply_row(row: &mut [f32], channels: usize) {
    if channels == 2 {
        gray_alpha::premultiply(row);
    } else {
        premultiply_alpha_row(row);
    }
}

pub(crate) fn unpremultiply_row(row: &mut [f32], channels: usize) {
    if channels == 2 {
        gray_alpha::unpremultiply::<false>(row);
    } else {
        unpremultiply_alpha_row(row);
    }
}

/// Integer horizontal filter: u8 input → u8 output via i16 weights.
pub(crate) fn filter_h_u8_i16(
    input: &[u8],
    output: &mut [u8],
    weights: &I16WeightTable,
    channels: usize,
) {
    archmage::attuned!(filter_h_u8_i16(input, output, weights, channels))
}

/// Integer horizontal filter: 4 rows at once, RGBA only.
/// Shares weight computation across rows for better throughput.
pub(crate) fn filter_h_u8_i16_4rows(
    in0: &[u8],
    in1: &[u8],
    in2: &[u8],
    in3: &[u8],
    out0: &mut [u8],
    out1: &mut [u8],
    out2: &mut [u8],
    out3: &mut [u8],
    weights: &I16WeightTable,
) {
    archmage::attuned!(filter_h_u8_i16_4rows(
        in0, in1, in2, in3, out0, out1, out2, out3, weights
    ))
}

/// Integer horizontal filter: u8 input → i16 output (unclamped) via i16 weights.
/// Preserves Lanczos ringing in the intermediate without [0,255] clamping.
pub(crate) fn filter_h_u8_to_i16(
    input: &[u8],
    output: &mut [i16],
    weights: &I16WeightTable,
    channels: usize,
) {
    archmage::attuned!(filter_h_u8_to_i16(input, output, weights, channels))
}

/// Integer horizontal filter: 4 rows at once, u8 input → i16 output (unclamped), RGBA only.
#[allow(dead_code)]
pub(crate) fn filter_h_u8_to_i16_4rows(
    in0: &[u8],
    in1: &[u8],
    in2: &[u8],
    in3: &[u8],
    out0: &mut [i16],
    out1: &mut [i16],
    out2: &mut [i16],
    out3: &mut [i16],
    weights: &I16WeightTable,
) {
    archmage::attuned!(filter_h_u8_to_i16_4rows(
        in0, in1, in2, in3, out0, out1, out2, out3, weights
    ))
}

/// Batch vertical filter: process all output rows from the intermediate buffer.
///
/// Avoids per-row dispatch overhead and row pointer construction.
pub fn filter_v_all_u8_i16(
    intermediate: &[u8],
    output: &mut [u8],
    h_row_len: usize,
    in_h: usize,
    out_h: usize,
    weights: &crate::weights::I16WeightTable,
) {
    archmage::attuned!(
        filter_v_all_u8_i16(intermediate, output, h_row_len, in_h, out_h, weights),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

/// Tiled batch V-filter: u8 intermediate → u8 output with column tiling.
///
/// `tile_chunks` is the number of 16-byte chunks per tile.
#[allow(dead_code)]
pub fn filter_v_all_u8_i16_tiled(
    intermediate: &[u8],
    output: &mut [u8],
    h_row_len: usize,
    in_h: usize,
    out_h: usize,
    weights: &crate::weights::I16WeightTable,
    tile_chunks: usize,
) {
    archmage::attuned!(filter_v_all_u8_i16_tiled(
        intermediate,
        output,
        h_row_len,
        in_h,
        out_h,
        weights,
        tile_chunks
    ))
}

/// Premultiply alpha on RGBA u8 row: input → output.
pub(crate) fn premultiply_u8_row(input: &[u8], output: &mut [u8]) {
    archmage::attuned!(premultiply_u8_row(input, output))
}

/// Unpremultiply alpha in-place on RGBA u8 row.
pub(crate) fn unpremultiply_u8_row(row: &mut [u8]) {
    archmage::attuned!(unpremultiply_u8_row(row))
}

/// Convert sRGB u8 → linear f32 (LUT-based, dispatched via token).
pub(crate) fn srgb_u8_to_linear_f32(
    input: &[u8],
    output: &mut [f32],
    channels: usize,
    has_alpha: bool,
) {
    archmage::attuned!(srgb_u8_to_linear_f32(input, output, channels, has_alpha))
}

/// FUSED sRGB u8 → linear f32 + premultiply (RGBA only).
///
/// See `crate::color::srgb_u8_to_linear_premultiply_f32_impl`. Collapses the
/// alpha-fixup pass and the caller's premultiply pass into one traversal.
/// Callers must only use this when `channels == 4 && has_alpha`.
pub(crate) fn srgb_u8_to_linear_premultiply_f32(input: &[u8], output: &mut [f32]) {
    crate::color::srgb_u8_to_linear_premultiply_f32_impl(input, output)
}

/// Convert linear f32 → sRGB u8 (LUT-based, dispatched via token).
pub(crate) fn linear_f32_to_srgb_u8(
    input: &[f32],
    output: &mut [u8],
    channels: usize,
    has_alpha: bool,
) {
    archmage::attuned!(linear_f32_to_srgb_u8(input, output, channels, has_alpha))
}

/// Integer horizontal filter: i16 input → i16 output via i16 weights.
/// For linear-light i12 path (values 0-4095).
pub(crate) fn filter_h_i16_i16(
    input: &[i16],
    output: &mut [i16],
    weights: &I16WeightTable,
    channels: usize,
) {
    archmage::attuned!(filter_h_i16_i16(input, output, weights, channels))
}

/// Streaming V-filter: u8 rows → u8 output via i16 weights.
/// For sRGB gamma i16 streaming path.
pub(crate) fn filter_v_row_u8_i16(rows: &[&[u8]], output: &mut [u8], weights: &[i16]) {
    archmage::attuned!(filter_v_row_u8_i16(rows, output, weights))
}

/// Streaming V-filter: i16 rows → i16 output via i16 weights.
/// For linear i12 streaming path.
pub(crate) fn filter_v_row_i16(rows: &[&[i16]], output: &mut [i16], weights: &[i16]) {
    archmage::attuned!(
        filter_v_row_i16(rows, output, weights),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

// =========================================================================
// f16 (half-precision) pipeline kernels
// =========================================================================

/// Bulk convert f32 → f16 (stored as u16).
pub(crate) fn f32_to_f16_row(input: &[f32], output: &mut [u16]) {
    archmage::attuned!(f32_to_f16_row(input, output))
}

/// Bulk convert f16 (stored as u16) → f32.
#[allow(dead_code)]
pub(crate) fn f16_to_f32_row(input: &[u16], output: &mut [f32]) {
    archmage::attuned!(f16_to_f32_row(input, output))
}

/// Horizontal filter: f32 input → f16 (u16) output.
/// Accumulates in f32, converts to f16 on store.
pub(crate) fn filter_h_row_f32_to_f16(
    input: &[f32],
    output: &mut [u16],
    weights: &F32WeightTable,
    channels: usize,
) {
    if channels == 3 {
        return rgb::filter_f16(input, output, weights);
    }
    archmage::attuned!(filter_h_row_f32_to_f16(input, output, weights, channels))
}

/// Streaming V-filter: f16 rows → f32 output via f32 weights.
pub(crate) fn filter_v_row_f16(rows: &[&[u16]], output: &mut [f32], weights: &[f32]) {
    archmage::attuned!(filter_v_row_f16(rows, output, weights))
}

#[cfg(not(target_arch = "wasm32"))]
/// Match scalar tap arithmetic for RGB8, where a changed rounding can
/// move the encoded value across a quantization boundary.
pub(crate) fn filter_v_row_f16_exact(rows: &[&[u16]], output: &mut [f32], weights: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        #[cfg(feature = "avx512")]
        if output.len() >= 64
            && output.len().is_multiple_of(64)
            && let Some(token) = archmage::X64V4Token::summon()
        {
            return x86::filter_v_row_f16_exact_v4_t(token, rows, output, weights);
        }
        if let Some(token) = archmage::X64V3Token::summon() {
            return x86::filter_v_row_f16_exact_v3_t(token, rows, output, weights);
        }
    }
    filter_v_row_f16(rows, output, weights);
}

/// Batch V-filter for fullframe: f16 intermediate → f32 output.
#[allow(dead_code)]
pub(crate) fn filter_v_all_f16(
    intermediate: &[u16],
    output: &mut [f32],
    h_row_len: usize,
    in_h: usize,
    out_h: usize,
    weights: &F32WeightTable,
) {
    archmage::attuned!(filter_v_all_f16(
        intermediate,
        output,
        h_row_len,
        in_h,
        out_h,
        weights
    ))
}

// =========================================================================
// Transfer function batch processors (SIMD-dispatched)
// =========================================================================

macro_rules! tf_dispatch {
    ($name:ident) => {
        pub(crate) fn $name(row: &mut [f32], channels: usize, has_alpha: bool) {
            archmage::attuned!($name(row, channels, has_alpha))
        }
    };
}

tf_dispatch!(srgb_to_linear_row);
tf_dispatch!(srgb_from_linear_row);
tf_dispatch!(bt709_to_linear_row);
tf_dispatch!(bt709_from_linear_row);
tf_dispatch!(pq_to_linear_row);
tf_dispatch!(pq_from_linear_row);
tf_dispatch!(hlg_to_linear_row);
tf_dispatch!(hlg_from_linear_row);

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
/// Batch size for deferred portable `default::*_extended_slice` flushes.
/// Multiple of 16 (AVX-512 x16), 8 (AVX2 x8), and 4 (NEON/WASM128 x4).
pub(super) const SRGB_EXT_BATCH: usize = 128;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
/// Evaluate a batch of finite out-of-range color lanes via the portable
/// `linear-srgb` extended slice and write only those active indices back.
#[cold]
#[inline(never)]
pub(super) fn flush_srgb_extended_batch(
    row: &mut [f32],
    indices: &[usize],
    values: &mut [f32],
    extended_slice: fn(&mut [f32]),
) {
    extended_slice(values);
    for (&idx, &val) in indices.iter().zip(values.iter()) {
        row[idx] = f32::from_bits(val.to_bits());
    }
}

#[cold]
#[inline(never)]
fn call_srgb_extended_one(v: f32, extended_slice: fn(&mut [f32])) -> f32 {
    let mut one = [v];
    extended_slice(&mut one);
    one[0]
}

/// Apply normalized scalar sRGB or (for finite out-of-range values) the
/// portable 1-element extended slice evaluator.
#[inline(always)]
pub(super) fn srgb_scalar_with_extended(
    v: f32,
    tf_scalar: fn(f32) -> f32,
    extended_slice: fn(&mut [f32]),
) -> f32 {
    if v.is_finite() && !(0.0..=1.0).contains(&v) {
        call_srgb_extended_one(v, extended_slice)
    } else {
        tf_scalar(v)
    }
}

/// Record any finite out-of-range lanes from `orig` flagged by `oob_bits`
/// into the batch buffers, flushing through `extended_slice` when full.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn push_srgb_extended_lanes<const N: usize>(
    row: &mut [f32],
    base_idx: usize,
    orig: &[f32; N],
    oob_bits: u32,
    exc_idx: &mut [usize; SRGB_EXT_BATCH],
    exc_val: &mut [f32; SRGB_EXT_BATCH],
    exc_count: &mut usize,
    extended_slice: fn(&mut [f32]),
) {
    for (i, &o) in orig.iter().enumerate() {
        if (oob_bits & (1u32 << i)) != 0 && o.is_finite() {
            exc_idx[*exc_count] = base_idx + i;
            exc_val[*exc_count] = o;
            *exc_count += 1;
            if *exc_count == SRGB_EXT_BATCH {
                flush_srgb_extended_batch(row, &exc_idx[..], &mut exc_val[..], extended_slice);
                *exc_count = 0;
            }
        }
    }
}

/// Test whether any lane flagged by `oob_bits` in `orig` is finite (not `±inf`).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[inline(always)]
pub(super) fn any_finite_oob<const N: usize>(orig: &[f32; N], oob_bits: u32) -> bool {
    for (i, &o) in orig.iter().enumerate() {
        if (oob_bits & (1u32 << i)) != 0 && o.is_finite() {
            return true;
        }
    }
    false
}

/// Batch vertical filter: i16 intermediate → i16 output, all rows at once.
/// For linear-light i12 path (values 0-4095).
pub(crate) fn filter_v_all_i16_i16(
    intermediate: &[i16],
    output: &mut [i16],
    h_row_len: usize,
    in_h: usize,
    out_h: usize,
    weights: &crate::weights::I16WeightTable,
) {
    archmage::attuned!(filter_v_all_i16_i16(
        intermediate,
        output,
        h_row_len,
        in_h,
        out_h,
        weights
    ))
}

/// Dev-only per-kernel access for `benches/kernel_tiers.rs`.
///
/// NOT public API and NOT semver-covered — `simd` is already `#[doc(hidden)]`.
/// These exist because the crate was only ever measured end-to-end (resize of a
/// whole image), which cannot show a single kernel being SLOWER than its own
/// scalar fallback. That failure mode was found in garb, zensim, zentone and
/// zenpng during the 2026-07-28 aarch64 sweep, so it is worth checking here.
#[doc(hidden)]
pub mod __bench_kernels {
    // Thin forwarders rather than `pub use`: the kernels are `pub(crate)`,
    // and re-exporting them directly would widen their visibility.
    pub fn u8_to_f32_row(i: &[u8], o: &mut [f32]) {
        super::u8_to_f32_row(i, o)
    }
    pub fn f32_to_u8_row(i: &[f32], o: &mut [u8]) {
        super::f32_to_u8_row(i, o)
    }
    pub fn premultiply_alpha_row(r: &mut [f32]) {
        super::premultiply_alpha_row(r)
    }
    pub fn unpremultiply_alpha_row(r: &mut [f32]) {
        super::unpremultiply_alpha_row(r)
    }
    pub fn premultiply_u8_row(i: &[u8], o: &mut [u8]) {
        super::premultiply_u8_row(i, o)
    }
    pub fn unpremultiply_u8_row(r: &mut [u8]) {
        super::unpremultiply_u8_row(r)
    }

    // ── The H/V filter kernels: the resizer's actual hot path. The six above
    // are per-pixel conversions; these are the convolutions every resize runs
    // once per output row, so a loss here costs far more.
    use crate::weights::{F32WeightTable, I16WeightTable};

    pub fn filter_h_row_f32(i: &[f32], o: &mut [f32], w: &F32WeightTable, c: usize) {
        super::filter_h_row_f32(i, o, w, c)
    }
    pub fn filter_v_row_f32(rows: &[&[f32]], o: &mut [f32], w: &[f32]) {
        super::filter_v_row_f32(rows, o, w)
    }
    pub fn filter_h_u8_i16(i: &[u8], o: &mut [u8], w: &I16WeightTable, c: usize) {
        super::filter_h_u8_i16(i, o, w, c)
    }
    pub fn filter_h_u8_to_i16(i: &[u8], o: &mut [i16], w: &I16WeightTable, c: usize) {
        super::filter_h_u8_to_i16(i, o, w, c)
    }
    pub fn filter_h_i16_i16(i: &[i16], o: &mut [i16], w: &I16WeightTable, c: usize) {
        super::filter_h_i16_i16(i, o, w, c)
    }
    pub fn filter_v_row_u8_i16(rows: &[&[u8]], o: &mut [u8], w: &[i16]) {
        super::filter_v_row_u8_i16(rows, o, w)
    }
    pub fn filter_v_row_i16(rows: &[&[i16]], o: &mut [i16], w: &[i16]) {
        super::filter_v_row_i16(rows, o, w)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn filter_h_u8_i16_4rows(
        i0: &[u8],
        i1: &[u8],
        i2: &[u8],
        i3: &[u8],
        o0: &mut [u8],
        o1: &mut [u8],
        o2: &mut [u8],
        o3: &mut [u8],
        w: &I16WeightTable,
    ) {
        super::filter_h_u8_i16_4rows(i0, i1, i2, i3, o0, o1, o2, o3, w)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn filter_h_u8_to_i16_4rows(
        i0: &[u8],
        i1: &[u8],
        i2: &[u8],
        i3: &[u8],
        o0: &mut [i16],
        o1: &mut [i16],
        o2: &mut [i16],
        o3: &mut [i16],
        w: &I16WeightTable,
    ) {
        super::filter_h_u8_to_i16_4rows(i0, i1, i2, i3, o0, o1, o2, o3, w)
    }
    pub fn filter_v_all_i16_i16(
        inter: &[i16],
        o: &mut [i16],
        h_row_len: usize,
        in_h: usize,
        out_h: usize,
        w: &I16WeightTable,
    ) {
        super::filter_v_all_i16_i16(inter, o, h_row_len, in_h, out_h, w)
    }

    // ── f16 pipeline
    pub fn f32_to_f16_row(i: &[f32], o: &mut [u16]) {
        super::f32_to_f16_row(i, o)
    }
    pub fn f16_to_f32_row(i: &[u16], o: &mut [f32]) {
        super::f16_to_f32_row(i, o)
    }
    pub fn filter_h_row_f32_to_f16(i: &[f32], o: &mut [u16], w: &F32WeightTable, c: usize) {
        super::filter_h_row_f32_to_f16(i, o, w, c)
    }
    pub fn filter_v_row_f16(rows: &[&[u16]], o: &mut [f32], w: &[f32]) {
        super::filter_v_row_f16(rows, o, w)
    }
    pub fn filter_v_all_f16(
        inter: &[u16],
        o: &mut [f32],
        h_row_len: usize,
        in_h: usize,
        out_h: usize,
        w: &F32WeightTable,
    ) {
        super::filter_v_all_f16(inter, o, h_row_len, in_h, out_h, w)
    }

    // ── colour / transfer
    pub fn srgb_u8_to_linear_f32(i: &[u8], o: &mut [f32], c: usize, a: bool) {
        super::srgb_u8_to_linear_f32(i, o, c, a)
    }
    pub fn linear_f32_to_srgb_u8(i: &[f32], o: &mut [u8], c: usize, a: bool) {
        super::linear_f32_to_srgb_u8(i, o, c, a)
    }
    pub fn srgb_to_linear_row(r: &mut [f32], c: usize, a: bool) {
        super::srgb_to_linear_row(r, c, a)
    }
    pub fn srgb_from_linear_row(r: &mut [f32], c: usize, a: bool) {
        super::srgb_from_linear_row(r, c, a)
    }
    pub fn pq_to_linear_row(r: &mut [f32], c: usize, a: bool) {
        super::pq_to_linear_row(r, c, a)
    }
    pub fn hlg_to_linear_row(r: &mut [f32], c: usize, a: bool) {
        super::hlg_to_linear_row(r, c, a)
    }
    pub fn u8_to_f32_premultiply_row(i: &[u8], o: &mut [f32]) {
        super::u8_to_f32_premultiply_row(i, o)
    }
    pub fn srgb_u8_to_linear_premultiply_f32(i: &[u8], o: &mut [f32]) {
        super::srgb_u8_to_linear_premultiply_f32(i, o)
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_resize_exact {
    extern crate alloc;

    use super::*;
    use alloc::{vec, vec::Vec};
    use archmage::{NeonToken, ScalarToken, SimdToken};

    #[test]
    fn f16_vertical_blocks_match_scalar_tap_order() {
        let Some(neon) = NeonToken::summon() else {
            panic!("aarch64 tests require baseline NEON");
        };
        let finite: Vec<_> = (0..=u16::MAX).filter(|v| v & 0x7c00 != 0x7c00).collect();
        let rows: Vec<Vec<_>> = (0..7)
            .map(|t| {
                (0..finite.len())
                    .map(|x| finite[(x + t * 7219) % finite.len()])
                    .collect()
            })
            .collect();
        let rows: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        let weights = [0.77, -0.25, 0.19, 0.13, -0.06, 0.18, 0.04];
        for width in (0..=33).chain([7679, 7680, finite.len()]) {
            let mut expected = vec![0.; width];
            let mut actual = vec![0.; width];
            filter_v_row_f16_scalar_t(ScalarToken, &rows, &mut expected, &weights);
            filter_v_row_f16_neon_t(neon, &rows, &mut actual, &weights);
            let diff = expected
                .iter()
                .zip(&actual)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(diff, None, "row width {width}");
        }
    }

    #[test]
    fn srgb_unpremultiply_matches_existing_encoder_at_lut_boundaries() {
        let neon = NeonToken::summon().expect("aarch64 baseline NEON");
        let threshold = linear_srgb::UNPREMUL_ALPHA_THRESHOLD;
        let alphas = [
            -0.0,
            -0.1,
            f32::NAN,
            f32::INFINITY,
            threshold.next_down(),
            threshold,
            threshold.next_up(),
            1.0 / 255.0,
            0.5,
            127.0 / 255.0,
            0.999_999_94,
            1.0,
            1.25,
        ];
        let pixels: Vec<f32> = alphas
            .into_iter()
            .flat_map(|alpha| {
                (0..4096).flat_map(move |code| {
                    let center = (code as f32 + 0.5) / 4095.0 * alpha;
                    [center.next_down(), center, center.next_up(), alpha]
                })
            })
            .chain([
                0.05,
                -1.,
                f32::INFINITY,
                0.25,
                0.2,
                0.3,
                0.4,
                0.,
                0.3,
                0.1,
                9.0,
                threshold,
            ])
            .collect();
        let mut actual = vec![0; pixels.len()];
        let mut expected = vec![0; pixels.len()];
        linear_srgb::default::unpremultiply_linear_to_srgb_u8_rgba_slice(&pixels, &mut expected);
        neon::unpremultiply_encode_srgb_neon_t(neon, &mut pixels.clone(), &mut actual);
        let diff = expected.iter().zip(&actual).position(|(a, b)| a != b);
        assert_eq!(
            diff,
            None,
            "first byte mismatch: {:?}",
            diff.map(|i| (&pixels[i / 4 * 4..i / 4 * 4 + 4], expected[i], actual[i]))
        );
    }
}
