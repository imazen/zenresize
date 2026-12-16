//! Alpha arithmetic and horizontal convolution on interleaved gray/alpha rows.

use archmage::prelude::*;

use crate::weights::F32WeightTable;

pub(crate) fn premultiply(row: &mut [f32]) {
    for [gray, alpha] in row.as_chunks_mut::<2>().0 {
        *gray *= *alpha;
    }
}

pub(crate) fn unpremultiply<const CONVERT: bool>(row: &mut [f32]) {
    attuned!(
        unpremultiply::<CONVERT>(row),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[attune(_v3_t, _v4_t(cfg(avx512)), _neon_t, _wasm128_t)]
fn unpremultiply<const CONVERT: bool>(token: Token, row: &mut [f32]) {
    use magetypes::simd::generic::f32x4;

    let (pairs, tail) = row.as_chunks_mut::<8>();
    let zero = f32x4::zero_t(token);
    let one = f32x4::splat_t(token, 1.0);
    let threshold = f32x4::splat_t(token, 1.0 / 1024.0);
    for [g0, a0, g1, a1, g2, a2, g3, a3] in pairs {
        let gray = f32x4::from_array_t(token, [*g0, *g1, *g2, *g3]);
        let alpha = f32x4::from_array_t(token, [*a0, *a1, *a2, *a3]);
        [*g0, *g1, *g2, *g3] = if CONVERT {
            f32x4::blend(alpha.simd_gt(zero), gray / alpha, zero)
        } else {
            f32x4::blend(alpha.simd_gt(threshold), gray * (one / alpha), gray)
        }
        .to_array();
    }
    unpremultiply_scalar_t::<CONVERT>(ScalarToken, tail);
}

fn unpremultiply_scalar_t<const CONVERT: bool>(_: ScalarToken, row: &mut [f32]) {
    for [gray, alpha] in row.as_chunks_mut::<2>().0 {
        if CONVERT {
            // ConvertedResize straightens every positive alpha with a direct division.
            *gray = if *alpha > 0.0 { *gray / *alpha } else { 0.0 };
        } else if *alpha > 1.0 / 1024.0 {
            *gray *= 1.0 / *alpha;
        }
    }
}

pub(crate) fn filter_h(input: &[f32], output: &mut [f32], weights: &F32WeightTable) {
    let input = input.as_chunks::<2>().0;
    for (x, pixel) in output.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let source = &input[weights.left[x] as usize..];
        let mut gray = 0.0;
        let mut alpha = 0.0;
        for (&[g, a], &weight) in source.iter().zip(weights.weights(x)) {
            gray += g * weight;
            alpha += a * weight;
        }
        *pixel = [gray, alpha];
    }
}
