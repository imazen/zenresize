//! Exact horizontal convolution for the two repeating phases of an RGB8 upscale.

use super::*;

pub(crate) struct RgbUpscale {
    first: usize,
    end: usize,
}

impl RgbUpscale {
    pub(crate) fn new(weights: &F32WeightTable, input_width: usize) -> Option<Self> {
        if input_width.checked_mul(2)? != weights.len() || X64V3Token::summon().is_none() {
            return None;
        }
        let (mut first, mut best) = (0, 0..0);
        for pair in 1..input_width {
            let repeats = (pair * 2..pair * 2 + 2).all(|x| {
                weights.left[x] - weights.left[x - 2] == 1
                    && weights
                        .weights(x)
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(weights.weights(x - 2).iter().map(|v| v.to_bits()))
            });
            if !repeats {
                first = pair;
            }
            if pair + 1 - first > best.len() {
                best = first..pair + 1;
            }
        }
        // A block of sixteen phase pairs serves both x86 vector widths.
        let end = best.start + best.len() / 16 * 16;
        (end - best.start >= input_width.div_ceil(2)).then_some(Self {
            first: best.start * 2,
            end: end * 2,
        })
    }

    pub(crate) fn apply(
        &self,
        input: &[f32],
        output: &mut [f32],
        weights: &F32WeightTable,
    ) -> bool {
        #[cfg(feature = "avx512")]
        if let Some(token) = X64V4Token::summon() {
            horizontal_v4_t(token, input, output, weights, self);
            return true;
        }
        if let Some(token) = X64V3Token::summon() {
            horizontal_v3_t(token, input, output, weights, self);
            return true;
        }
        false
    }
}

macro_rules! horizontal {
    ($token:expr, $input:expr, $output:expr, $weights:expr, $plan:expr, $vector:ident, $lanes:literal) => {{
        use magetypes::simd::generic::$vector;

        let (prefix, rest) = $output.split_at_mut($plan.first * 3);
        let (middle, suffix) = rest.split_at_mut(($plan.end - $plan.first) * 3);
        filter($token, $input, prefix, $weights, 0, |sum| {
            let [r, g, b, _] = sum.to_array();
            [r, g, b]
        });
        filter($token, $input, suffix, $weights, $plan.end, |sum| {
            let [r, g, b, _] = sum.to_array();
            [r, g, b]
        });

        let left_even = $weights.left[$plan.first] as usize * 3;
        let left_odd = $weights.left[$plan.first + 1] as usize * 3;
        let even = $weights.weights($plan.first);
        let odd = $weights.weights($plan.first + 1);
        let phase = |input: &[f32], weights: &[f32]| {
            let mut acc = [$vector::zero_t($token); 3];
            for (tap, &weight) in weights.iter().enumerate() {
                let offset = tap * 3;
                let src = input[offset..offset + $lanes * 3].as_chunks::<$lanes>().0;
                let weight = $vector::splat_t($token, weight);
                for (acc, chunk) in acc.iter_mut().zip(src) {
                    *acc += $vector::load_t($token, chunk) * weight;
                }
            }
            acc.map(|vector| vector.to_array())
        };
        for (block, dst) in middle
            .as_chunks_mut::<{ $lanes * 6 }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let advance = block * $lanes * 3;
            let even = phase(&$input[left_even + advance..], even);
            let odd = phase(&$input[left_odd + advance..], odd);
            for ((dest, even), odd) in dst
                .as_chunks_mut::<6>()
                .0
                .iter_mut()
                .zip(even.as_flattened().as_chunks::<3>().0)
                .zip(odd.as_flattened().as_chunks::<3>().0)
            {
                let (left, right) = dest.split_at_mut(3);
                left.copy_from_slice(even);
                right.copy_from_slice(odd);
            }
        }
    }};
}

#[attune(_v3_t)]
fn horizontal(
    token: Token,
    input: &[f32],
    output: &mut [f32],
    weights: &F32WeightTable,
    plan: &RgbUpscale,
) {
    horizontal!(token, input, output, weights, plan, f32x8, 8);
}

#[attune(_v4_t(cfg(avx512)))]
fn horizontal(
    token: Token,
    input: &[f32],
    output: &mut [f32],
    weights: &F32WeightTable,
    plan: &RgbUpscale,
) {
    horizontal!(token, input, output, weights, plan, f32x16, 16);
}
