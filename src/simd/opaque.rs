//! Detect alpha-identity rows without touching their color lanes.

use archmage::prelude::*;

pub(crate) fn rgba8(row: &[u8]) -> bool {
    debug_assert!(row.len().is_multiple_of(4));
    if !scalar(&row[..row.len().min(16)]) {
        return false;
    }
    attuned!(
        scan_rgba8(row),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[inline(always)]
fn scalar(row: &[u8]) -> bool {
    row.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255)
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
macro_rules! scan {
    ($token:expr, $row:expr, $vector:ident, $width:literal) => {{
        use magetypes::simd::generic::$vector;
        let (blocks, tail) = $row.as_chunks::<$width>();
        let max = $vector::splat_t($token, 255);
        let mask = $vector::from_array_t($token, alpha_lanes::<$width>());
        blocks.iter().all(|pixels| {
            let values = $vector::load_t($token, pixels);
            ((values | mask).simd_eq(max)).all_true()
        }) && scalar(tail)
    }};
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
const fn alpha_lanes<const N: usize>() -> [u8; N] {
    let mut mask = [255; N];
    let mut alpha = 3;
    while alpha < N {
        mask[alpha] = 0;
        alpha += 4;
    }
    mask
}

#[attune(_v4_t(cfg(avx512)))]
fn scan_rgba8(token: Token, row: &[u8]) -> bool {
    scan!(token, row, u8x64, 64)
}

#[attune(_v3_t)]
fn scan_rgba8(token: Token, row: &[u8]) -> bool {
    scan!(token, row, u8x32, 32)
}

#[attune(_neon_t, _wasm128_t)]
fn scan_rgba8(token: Token, row: &[u8]) -> bool {
    scan!(token, row, u8x16, 16)
}

#[attune(_scalar_t)]
fn scan_rgba8(_token: Token, row: &[u8]) -> bool {
    scalar(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd;
    #[cfg(not(feature = "std"))]
    use alloc::{vec, vec::Vec};

    type Scan<'a> = dyn Fn(&[u8]) -> bool + 'a;
    type Premultiply<'a> = dyn Fn(&[u8], &mut [u8]) + 'a;

    fn check_each_opaque_tier(mut check: impl FnMut(&Scan<'_>, &Premultiply<'_>)) {
        // Use explicit tokens so other unit tests keep their normal dispatch.
        check(&rgba8, &simd::premultiply_u8_row);
        check(&scalar, &|input, output| {
            simd::premultiply_u8_row_scalar_t(ScalarToken, input, output);
        });
        #[cfg(target_arch = "x86_64")]
        if let Some(token) = X64V3Token::summon() {
            check(&|row| scan_rgba8_v3_t(token, row), &|input, output| {
                simd::premultiply_u8_row_v3_t(token, input, output);
            });
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
        if let Some(token) = X64V4Token::summon() {
            check(&|row| scan_rgba8_v4_t(token, row), &|input, output| {
                simd::premultiply_u8_row_v3_t(token.v3(), input, output);
            });
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(token) = NeonToken::summon() {
            check(&|row| scan_rgba8_neon_t(token, row), &|input, output| {
                simd::premultiply_u8_row_neon_t(token, input, output);
            });
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(token) = Wasm128Token::summon() {
            check(&|row| scan_rgba8_wasm128_t(token, row), &|input, output| {
                simd::premultiply_u8_row_wasm128_t(token, input, output);
            });
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[test]
    fn opacity_tier_checks_preserve_parallel_integer_dispatch() {
        // The integer horizontal test determines its expected saturation
        // from this token and can run alongside the opacity tests. Sample
        // from a second thread while each tier check is active.
        let expected = X64V3Token::summon().is_some();
        check_each_opaque_tier(|_, _| {
            let observed = std::thread::spawn(|| X64V3Token::summon().is_some())
                .join()
                .unwrap();
            assert_eq!(
                observed, expected,
                "opacity check changed another thread's V3 dispatch"
            );
        });
    }

    #[test]
    fn opaque_alpha_is_identity_in_the_existing_row_kernels() {
        let mut rgba: Vec<u8> = (0..=u8::MAX)
            .flat_map(|v| [v, v.wrapping_mul(13), 255 - v, 255])
            .collect();
        check_each_opaque_tier(|scan, premultiply| {
            assert!(scan(&rgba));
            for alpha in (3..rgba.len()).step_by(4) {
                rgba[alpha] = 254;
                assert!(!scan(&rgba), "missed alpha at byte {alpha}");
                rgba[alpha] = 255;
            }
            for n in [1, 3, 7, 15, 17, 255, 256] {
                let src = &rgba[..n * 4];
                let mut bytes = vec![0; src.len()];
                premultiply(src, &mut bytes);
                assert_eq!(src, bytes, "{n} pixels");
            }
        });
    }
}
