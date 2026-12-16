//! Exact horizontal convolution for short, repeating downscale phases.

use super::*;

const PIXELS: usize = 16;

/// Interior output blocks with bit-identical taps at every phase repetition.
pub(crate) struct RgbDownscale {
    first: usize,
    end: usize,
    period: usize,
    step: usize,
    input_width: usize,
}

impl RgbDownscale {
    pub(crate) fn new(weights: &F32WeightTable, input_width: usize) -> Option<Self> {
        let output_width = weights.len();
        if input_width <= output_width || X64V4Token::summon().is_none() {
            return None;
        }
        let period = [1, 2, 4].into_iter().find(|&period| {
            output_width.is_multiple_of(period) && input_width.is_multiple_of(output_width / period)
        })?;
        let step = input_width / (output_width / period);
        if step > 16 {
            return None;
        }

        // A reduction ratio suggests which phases repeat. Confirm with the
        // actual weights and window starts, including the sign of zero.
        let (mut begin, mut best) = (0, 0..0);
        for first in (period..output_width).step_by(period) {
            let repeats = (first..first + period).all(|x| {
                let prior = x - period;
                weights.left[x] - weights.left[prior] == step as i32
                    && weights
                        .weights(x)
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(weights.weights(prior).iter().map(|v| v.to_bits()))
            });
            if !repeats {
                begin = first;
            }
            if first + period - begin > best.len() {
                best = begin..first + period;
            }
        }
        let block = PIXELS * period;
        let end = best.start + best.len() / block * block;
        (end - best.start >= output_width.div_ceil(2)).then_some(Self {
            first: best.start,
            end,
            period,
            step,
            input_width,
        })
    }

    pub(crate) fn filter(
        &self,
        input: &[f32],
        scratch: &mut [f32],
        output: &mut [f32],
        weights: &F32WeightTable,
    ) -> bool {
        let Some(token) = X64V4Token::summon() else {
            return false;
        };
        horizontal_v4_t(token, self, input, scratch, output, weights);
        true
    }
}

#[attune(_v4_t)]
fn horizontal(
    token: Token,
    plan: &RgbDownscale,
    input: &[f32],
    scratch: &mut [f32],
    output: &mut [f32],
    weights: &F32WeightTable,
) {
    use magetypes::simd::generic::f32x16;

    let (head, rest) = output.split_at_mut(plan.first * 3);
    let (middle, tail) = rest.split_at_mut((plan.end - plan.first) * 3);
    let packed = |sum: f32x4<Token>| {
        let [r, g, b, _] = sum.to_array();
        [r, g, b]
    };
    filter(token, input, head, weights, 0, packed);
    filter(token, input, tail, weights, plan.end, packed);

    // Group input pixels whose positions differ by a whole phase cycle.
    // This runs once per row. The existing input conversion scratch is idle.
    let source = input[..plan.input_width * 3].as_chunks::<3>().0;
    let scratch = &mut scratch[..source.len() * 3];
    let residue_len = source.len() / plan.step;
    let scratch_pixels = scratch.as_chunks_mut::<3>().0;
    for (index, group) in source.chunks_exact(plan.step).enumerate() {
        for (residue, pixel) in scratch_pixels.chunks_exact_mut(residue_len).zip(group) {
            residue[index] = *pixel;
        }
    }
    let stride = residue_len * 3;
    for phase in 0..plan.period {
        let x = plan.first + phase;
        let start = weights.left[x] as usize;
        let taps = weights.weights(x);
        for (block, dst) in middle
            .chunks_exact_mut(PIXELS * 3 * plan.period)
            .enumerate()
        {
            let mut residue = start % plan.step;
            let mut offset = (start / plan.step + block * PIXELS) * 3;
            let mut sum = [f32x16::zero_t(token); 3];
            for &weight in taps {
                let sample = residue * stride + offset;
                let src = scratch[sample..sample + PIXELS * 3].as_chunks::<16>().0;
                let w = f32x16::splat_t(token, weight);
                for (sum, rgb) in sum.iter_mut().zip(src) {
                    *sum += f32x16::load_t(token, rgb) * w;
                }
                residue += 1;
                if residue == plan.step {
                    residue = 0;
                    offset += 3;
                }
            }
            if plan.period == 1 {
                for (dest, vector) in dst.as_chunks_mut::<16>().0.iter_mut().zip(sum) {
                    vector.store(dest);
                }
            } else {
                let pixels = sum.map(f32x16::to_array);
                for (dst, src) in dst
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .skip(phase)
                    .step_by(plan.period)
                    .zip(pixels.as_flattened().as_chunks::<3>().0)
                {
                    *dst = *src;
                }
            }
        }
    }
}
