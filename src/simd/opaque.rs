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
    use super::rgba8;
    use crate::simd;
    #[cfg(not(feature = "std"))]
    use alloc::{vec, vec::Vec};
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    #[test]
    fn opaque_alpha_is_identity_in_the_existing_row_kernels() {
        let mut rgba: Vec<u8> = (0..=u8::MAX)
            .flat_map(|v| [v, v.wrapping_mul(13), 255 - v, 255])
            .collect();
        let _ = for_each_token_permutation(CompileTimePolicy::Fail, |_| {
            assert!(rgba8(&rgba));
            for alpha in (3..rgba.len()).step_by(4) {
                rgba[alpha] = 254;
                assert!(!rgba8(&rgba), "missed alpha at byte {alpha}");
                rgba[alpha] = 255;
            }
            for n in [1, 3, 7, 15, 17, 255, 256] {
                let src = &rgba[..n * 4];
                let mut bytes = vec![0; src.len()];
                simd::premultiply_u8_row(src, &mut bytes);
                assert_eq!(src, bytes, "{n} pixels");
            }
        });
    }
}
