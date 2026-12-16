//! Horizontal convolution for packed RGB samples.

use crate::weights::F32WeightTable;
use archmage::prelude::*;
use magetypes::numerics::HalfConvert;
use magetypes::simd::{backends::F32x4Backend, generic::f32x4};

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
mod v4_downscale;
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub(crate) use v4_downscale::RgbDownscale;

#[cfg(target_arch = "x86_64")]
mod upscale;
#[cfg(target_arch = "x86_64")]
pub(crate) use upscale::RgbUpscale;

#[inline(always)]
fn filter<T: F32x4Backend, O>(
    token: T,
    input: &[f32],
    output: &mut [O],
    weights: &F32WeightTable,
    first: usize,
    finish: impl Fn(f32x4<T>) -> [O; 3],
) {
    let pixels = output.as_chunks_mut::<3>().0;
    for (x, dst) in (first..).zip(pixels) {
        let start = weights.left[x] as usize * 3;
        let taps = weights.weights(x);
        let source = &input[start..];
        let mut sum = f32x4::zero_t(token);

        // RGB occupies lanes 0–2. Lane 3 reads the following pixel's red
        // sample when present and is never stored.
        let mut windows = source.windows(4).step_by(3);
        for (pixel, &weight) in (&mut windows).zip(taps) {
            let pixel = f32x4::load_t(token, pixel.try_into().unwrap());
            sum += pixel * f32x4::splat_t(token, weight);
        }

        // A tightly packed row has no fourth sample on its final pixel.
        if source.len() == taps.len() * 3 {
            let pixel = f32x4::load_padded_t(token, &source[source.len() - 3..], 0.0);
            sum += pixel * f32x4::splat_t(token, taps[taps.len() - 1]);
        }
        *dst = finish(sum);
    }
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn rgb_f32(token: Token, input: &[f32], output: &mut [f32], weights: &F32WeightTable) {
    filter(
        token,
        input,
        &mut output[..weights.len() * 3],
        weights,
        0,
        |sum| {
            let [r, g, b, _] = sum.to_array();
            [r, g, b]
        },
    );
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn rgb_f16(token: Token, input: &[f32], output: &mut [u16], weights: &F32WeightTable) {
    filter(
        token,
        input,
        &mut output[..weights.len() * 3],
        weights,
        0,
        |sum| {
            let [r, g, b, _] =
                sum.to_f16_bits_with::<{ HalfConvert::new().all_floats().normalize().bits() }>();
            [r, g, b]
        },
    );
}

pub(super) fn filter_f32(input: &[f32], output: &mut [f32], weights: &F32WeightTable) {
    attuned!(
        rgb_f32(input, output, weights),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

pub(super) fn filter_f16(input: &[f32], output: &mut [u16], weights: &F32WeightTable) {
    attuned!(
        rgb_f16(input, output, weights),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

/// Normalize directly into the half-precision streaming cache.
#[cfg(any(not(target_arch = "wasm32"), test))]
pub(crate) fn u8_to_f16(input: &[u8], output: &mut [u16]) {
    attuned!(
        normalize_u8_to_f16(input, output),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[attune(_v4_t(cfg(avx512)))]
fn normalize_u8_to_f16(token: Token, input: &[u8], output: &mut [u16]) {
    use magetypes::simd::generic::f32x16;
    const HALF: u32 = HalfConvert::new().all_floats().normalize().bits();
    const SCALE: f32 = 1.0 / 255.0;
    let (input, input_tail) = input.as_chunks::<16>();
    let (output, output_tail) = output.as_chunks_mut::<16>();
    let scale = f32x16::splat_t(token, SCALE);
    for (input, output) in input.iter().zip(output) {
        *output = (f32x16::from_u8_t(token, input) * scale).to_f16_bits_with::<HALF>();
    }
    normalize_u8_to_f16_v3_t(token.v3(), input_tail, output_tail);
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[attune(_*_t)]
fn normalize_u8_to_f16(token: Token, input: &[u8], output: &mut [u16]) {
    use magetypes::simd::generic::f32x8;
    const HALF: u32 = HalfConvert::new().all_floats().normalize().bits();
    const SCALE: f32 = 1.0 / 255.0;
    let (input, input_tail) = input.as_chunks::<8>();
    let (output, output_tail) = output.as_chunks_mut::<8>();
    let scale = f32x8::splat_t(token, SCALE);
    for (input, output) in input.iter().zip(output) {
        *output = (f32x8::from_u8_t(token, input) * scale).to_f16_bits_with::<HALF>();
    }
    for (&sample, output) in input_tail.iter().zip(output_tail) {
        *output = super::scalar::f32_to_f16_soft(sample as f32 * SCALE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::{Filter, InterpolationDetails};
    use crate::simd::scalar;
    #[cfg(not(feature = "std"))]
    use alloc::{vec, vec::Vec};

    #[test]
    fn rgb8_normalizes_directly_to_the_same_half_values() {
        let bytes: Vec<u8> = (0..263u16).map(|i| i as u8).collect();
        let mut expected = [0; 263];
        let mut float = [0.0; 263];
        let mut actual = [0; 263];
        scalar::u8_to_f32_row_scalar_t(ScalarToken, &bytes, &mut float);
        scalar::f32_to_f16_row_scalar_t(ScalarToken, &float, &mut expected);
        u8_to_f16(&bytes, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn rgb_horizontal_matches_the_original_scalar_kernels() {
        let widths = 1..=67u32;
        for &filter in Filter::all() {
            let details = InterpolationDetails::create(filter);
            for width in widths.clone() {
                let mut src: Vec<f32> = (0..width * 3)
                    .map(|i| match i % 11 {
                        0 => f32::from_bits(1),
                        1 => -0.0,
                        2 => 0.000_001,
                        3 => -0.000_001,
                        _ => ((i ^ (i << 7)) % 257) as f32 / 128.0 - 1.0,
                    })
                    .collect();
                let src_len = src.len();
                // Dirty padding detects accidental inclusion as a convolution tap.
                src.extend_from_slice(&[f32::NAN; 4]);
                for out_width in [width.div_ceil(2), width * 2 + 1] {
                    let weights = F32WeightTable::new(width, out_width, &details);
                    let len = out_width as usize * 3;
                    let mut expected = vec![42.0; len + 3];
                    let mut expected_half = vec![42; len + 3];
                    scalar::filter_h_row_f32_scalar_t(
                        ScalarToken,
                        &src[..src_len],
                        &mut expected,
                        &weights,
                        3,
                    );
                    scalar::filter_h_row_f32_to_f16_scalar_t(
                        ScalarToken,
                        &src[..src_len],
                        &mut expected_half,
                        &weights,
                        3,
                    );
                    for input in [&src[..src_len], &src] {
                        let mut actual = vec![42.0; len + 3];
                        let mut actual_half = vec![42; len + 3];
                        filter_f32(input, &mut actual, &weights);
                        filter_f16(input, &mut actual_half, &weights);
                        assert!(
                            expected
                                .iter()
                                .zip(actual)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{filter:?}: {width} → {out_width}"
                        );
                        assert_eq!(
                            actual_half, expected_half,
                            "{filter:?}: {width} → {out_width}"
                        );
                    }
                }
            }
        }
    }
}
