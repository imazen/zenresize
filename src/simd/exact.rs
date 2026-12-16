//! Separate multiply and add for converted RGBA rows before integer encoding.

use archmage::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use magetypes::numerics::HalfConvert;
use magetypes::simd::generic::f32x4;

use crate::weights::F32WeightTable;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn filter_v(rows: &[&[u16]], output: &mut [f32], weights: &[f32]) {
    attuned!(
        vertical(rows, output, weights),
        [_v4(cfg(avx512)), _v3, _neon, _scalar]
    );
}

pub(crate) fn filter_h(
    input: &[f32],
    output: &mut [f32],
    weights: &F32WeightTable,
    channels: usize,
) {
    if channels != 4 {
        return super::scalar::filter_h_row_f32_scalar_t(
            ScalarToken,
            input,
            output,
            weights,
            channels,
        );
    }
    attuned!(
        horizontal(input, output, weights),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[attune(_*_t, +v4(cfg(avx512)))]
fn vertical(token: Token, rows: &[&[u16]], output: &mut [f32], weights: &[f32]) {
    const HALF: u32 = HalfConvert::new().all_floats().normalize().bits();

    let (pixels, tail) = output.as_chunks_mut::<4>();
    for (x, pixel) in pixels.iter_mut().enumerate() {
        let mut sum = f32x4::zero_t(token);
        for (&row, &weight) in rows.iter().zip(weights) {
            let src = f32x4::from_f16_with_t::<HALF>(token, &row.as_chunks::<4>().0[x]);
            sum += src * f32x4::splat_t(token, weight);
        }
        sum.store(pixel);
    }
    let offset = pixels.len() * 4;
    for (x, dst) in tail.iter_mut().enumerate() {
        *dst = rows.iter().zip(weights).fold(0.0, |sum, (row, weight)| {
            sum + super::scalar::f16_to_f32_soft(row[offset + x]) * weight
        });
    }
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn horizontal(token: Token, input: &[f32], output: &mut [f32], weights: &F32WeightTable) {
    let input = input.as_chunks::<4>().0;
    let output = output.as_chunks_mut::<4>().0;
    for (x, pixel) in output.iter_mut().enumerate() {
        let mut sum = f32x4::zero_t(token);
        let source = &input[weights.left[x] as usize..];
        for (src, &weight) in source.iter().zip(weights.weights(x)) {
            sum += f32x4::load_t(token, src) * f32x4::splat_t(token, weight);
        }
        sum.store(pixel);
    }
}
