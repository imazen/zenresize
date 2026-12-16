//! Scalar setup math for hosted and bare-metal builds.

#[cfg(not(feature = "std"))]
pub(crate) use libm::{ceil as f64_ceil, ceilf as f32_ceil, exp as f64_exp, round as f64_round};

#[cfg(feature = "std")]
#[inline]
pub(crate) fn f32_ceil(value: f32) -> f32 {
    value.ceil()
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn f64_ceil(value: f64) -> f64 {
    value.ceil()
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn f64_round(value: f64) -> f64 {
    value.round()
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn f64_exp(value: f64) -> f64 {
    value.exp()
}
