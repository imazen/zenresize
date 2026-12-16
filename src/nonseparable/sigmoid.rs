//! Lane-wise specialization of libm's tanhf/expm1f for the LoHalo interval.
//! It preserves the scalar expression order and branch thresholds.
//
// The expm1f reduction and coefficients come from fdlibm via libm 0.2.16.
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.

use magetypes::simd::{
    backends::{F32x4Backend, F32x8Backend},
    generic::{f32x4, f32x8},
};

macro_rules! sigmoid_math {
    ($tanh:ident, $expm1:ident, $vec:ident, $backend:ident) => {
        /// Valid for finite inputs in [-0.847, 0.847]. The reduced expm1 exponent
        /// can only be -1, 0, 1 or 2, including the negative low-magnitude arm.
        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        pub(super) fn $tanh<T: $backend>(token: T, x: $vec<T>) -> $vec<T> {
            let consts = |v| $vec::splat_t(token, v);
            let magnitude = x.abs();
            let small = magnitude.simd_le(consts(f32::from_bits(0x3e82c578)));
            let large = magnitude.simd_gt(consts(f32::from_bits(0x3f0c9f54)));
            let arg = magnitude * $vec::blend(small, consts(-2.0), consts(2.0));
            let t = $expm1(token, arg);
            let numerator = $vec::blend(large, consts(2.0), $vec::blend(small, -t, t));
            let quotient = numerator / (t + consts(2.0));
            let tt = $vec::blend(large, consts(1.0) - quotient, quotient);
            let tt = $vec::blend(x.simd_lt(consts(0.0)), -tt, tt);
            $vec::blend(magnitude.simd_lt(consts(f32::MIN_POSITIVE)), x, tt)
        }

        #[inline(always)]
        fn $expm1<T: $backend>(token: T, arg: $vec<T>) -> $vec<T> {
            let v = |n| $vec::splat_t(token, n);
            let magnitude = arg.abs();
            let reduce = magnitude.simd_gt(v(f32::from_bits(0x3eb17218)));
            let twice = magnitude.simd_ge(v(f32::from_bits(0x3f851592)));
            let negative = arg.simd_lt(v(0.0));
            let exponent = $vec::blend(negative, v(-1.0), $vec::blend(twice, v(2.0), v(1.0)));
            let hi = arg - exponent * v(f32::from_bits(0x3f317180));
            let lo = exponent * v(f32::from_bits(0x3717f7d1));
            let x = $vec::blend(reduce, hi - lo, arg);
            let c = (hi - x) - lo;
            let half_x = v(0.5) * x;
            let half_x2 = x * half_x;
            let r1 = v(1.0) + half_x2 * (v(-3.333_321_2e-2) + half_x2 * v(1.580_717e-3));
            let t = v(3.0) - r1 * half_x;
            let e = half_x2 * ((r1 - t) / (v(6.0) - x * t));
            let unscaled = x - (x * e - half_x2);
            let e = (x * (e - c) - c) - half_x2;
            let delta = x - e;
            let positive = $vec::blend(
                x.simd_lt(v(-0.25)),
                v(-2.0) * (e - (x + v(0.5))),
                v(1.0) + v(2.0) * delta,
            );
            let positive = $vec::blend(twice, (delta + v(0.75)) * v(4.0), positive);
            let scaled = $vec::blend(negative, v(0.5) * delta - v(0.5), positive);
            let result = $vec::blend(reduce, scaled, unscaled);
            $vec::blend(
                magnitude.simd_lt(v(f32::from_bits(0x33000000))),
                arg,
                result,
            )
        }
    };
}

sigmoid_math!(tanh_small, expm1_small, f32x4, F32x4Backend);
sigmoid_math!(tanh_pair, expm1_pair, f32x8, F32x8Backend);

#[cfg(test)]
mod tests {
    use archmage::prelude::*;
    use magetypes::simd::generic::f32x4;

    #[attune(_*_t, +v4(cfg(avx512)))]
    fn evaluate(token: Token, sample: [f32; 4]) -> [f32; 4] {
        super::tanh_small(token, f32x4::from_array_t(token, sample)).to_array()
    }

    #[test]
    fn lohalo_tanh_matches_libm_at_all_branches() {
        let check = |sample: [f32; 4]| {
            let actual = attuned!(
                evaluate(sample),
                [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
            );
            assert_eq!(
                actual.map(f32::to_bits),
                sample.map(|x| libm::tanhf(x).to_bits()),
                "{sample:?}"
            );
        };
        for pivot in [
            0x00800000, 0x32800000, 0x3e317218, 0x3e82c578, 0x3f051592, 0x3f0c9f54,
        ] {
            for bits in pivot - 2048..pivot + 2048 {
                let x = f32::from_bits(bits);
                let next = f32::from_bits(bits + 1);
                check([x, -x, next, -next]);
            }
        }
        check([0.0, -0.0, f32::from_bits(1), -f32::from_bits(1)]);
        let mut state = 0x9068_27cbu32;
        for _ in 0..100_000 {
            check(core::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let sign = state & 0x8000_0000;
                let magnitude = (state & 0x7fff_ffff) % 0.8465f32.to_bits();
                f32::from_bits(sign | magnitude)
            }));
        }
    }
}
