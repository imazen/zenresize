//! Nohalo subdivision and local bicubic reconstruction from Racette's thesis.
//! LoHalo uses sigmoidized Mitchell reconstruction. Both share the EWA sampler.

use archmage::prelude::*;
use how_far::Stop;
use magetypes::simd::{
    backends::{F32x4Backend, F64x4Backend},
    generic::{f32x4, f64x4},
};
use whereat::At;

use super::{NonSeparableFilter, Rows, Sampling};
use crate::convert::{ConvertResizeError, check_stop};

pub(super) fn render(
    sampling: &Sampling,
    src: Rows<'_>,
    sigmoid: Rows<'_>,
    y: f64,
    output: &mut [[f32; 4]],
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    attuned!(
        render_row(sampling, src, sigmoid, y, output, stop),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn render_row(
    token: Token,
    sampling: &Sampling,
    src: Rows<'_>,
    sigmoid: Rows<'_>,
    y: f64,
    output: &mut [[f32; 4]],
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    for (ox, out) in output.iter_mut().enumerate() {
        if ox.is_multiple_of(32) {
            check_stop(stop)?;
        }
        let x = (ox as f64 + 0.5) * sampling.scale_x - 0.5;
        let up = match sampling.filter {
            NonSeparableFilter::NoHalo => nohalo_lbb(token, &src, x as f32, y as f32),
            NonSeparableFilter::LoHalo => {
                let [r, g, b, a] = mitchell_tensor(token, &sigmoid, x as f32, y as f32);
                [
                    sampling.sigmoid.forward(r),
                    sampling.sigmoid.forward(g),
                    sampling.sigmoid.forward(b),
                    a,
                ]
            }
        };
        *out = if let Some(ewa) = sampling.ewa {
            let avg = ewa.average(token, &src, x, y, stop)?;
            core::array::from_fn(|c| ewa.theta * up[c] + (1.0 - ewa.theta) * avg[c])
        } else {
            up
        };
    }
    Ok(())
}

/// Edge-clamped pixel read.
#[inline]
fn px(src: &Rows<'_>, x: isize, y: isize) -> [f32; 4] {
    let xi = x.clamp(0, src.width as isize - 1) as usize;
    let yi = y.clamp(0, src.height as isize - 1) as usize;
    src.pixels[(yi % src.capacity) * src.width + xi]
}

// =============================================================================
// NoHalo: one Nohalo subdivision, then LBB
// =============================================================================

/// The argument closest to zero if both have the same sign, else 0.
#[inline]
fn minmod(s: f32, t: f32) -> f32 {
    if s * t > 0.0 {
        if s.abs() <= t.abs() { s } else { t }
    } else {
        0.0
    }
}

/// Horizontal minmod slope at original pixel (i, j).
#[inline]
fn slope_x(src: &Rows<'_>, i: isize, j: isize) -> [f32; 4] {
    let (l, c, r) = (px(src, i - 1, j), px(src, i, j), px(src, i + 1, j));
    core::array::from_fn(|k| minmod(r[k] - c[k], c[k] - l[k]))
}

/// Vertical minmod slope at original pixel (i, j).
#[inline]
fn slope_y(src: &Rows<'_>, i: isize, j: isize) -> [f32; 4] {
    let (u, c, d) = (px(src, i, j - 1), px(src, i, j), px(src, i, j + 1));
    core::array::from_fn(|k| minmod(d[k] - c[k], c[k] - u[k]))
}

/// Value of the once-subdivided grid at fine index (p, q); original pixel
/// (i, j) sits at fine index (2i, 2j). Racette 2012, eq. 4.6–4.8.
fn nohalo_fine(src: &Rows<'_>, p: isize, q: isize) -> [f32; 4] {
    let (i, j) = (p.div_euclid(2), q.div_euclid(2));
    match (p.rem_euclid(2), q.rem_euclid(2)) {
        (0, 0) => px(src, i, j),
        (1, 0) => {
            let (a, b) = (px(src, i, j), px(src, i + 1, j));
            let (ma, mb) = (slope_x(src, i, j), slope_x(src, i + 1, j));
            core::array::from_fn(|k| 0.5 * (a[k] + b[k]) + 0.25 * (ma[k] - mb[k]))
        }
        (0, 1) => {
            let (a, b) = (px(src, i, j), px(src, i, j + 1));
            let (ma, mb) = (slope_y(src, i, j), slope_y(src, i, j + 1));
            core::array::from_fn(|k| 0.5 * (a[k] + b[k]) + 0.25 * (ma[k] - mb[k]))
        }
        _ => {
            let z = [
                px(src, i, j),
                px(src, i + 1, j),
                px(src, i, j + 1),
                px(src, i + 1, j + 1),
            ];
            let mx = [
                slope_x(src, i, j),
                slope_x(src, i + 1, j),
                slope_x(src, i, j + 1),
                slope_x(src, i + 1, j + 1),
            ];
            let my = [
                slope_y(src, i, j),
                slope_y(src, i + 1, j),
                slope_y(src, i, j + 1),
                slope_y(src, i + 1, j + 1),
            ];
            core::array::from_fn(|k| {
                0.25 * (z[0][k] + z[1][k] + z[2][k] + z[3][k])
                    + 0.125 * (mx[0][k] - mx[1][k] + mx[2][k] - mx[3][k])
                    + 0.125 * (my[0][k] + my[1][k] - my[2][k] - my[3][k])
            })
        }
    }
}

/// LBB value, x/y derivatives and cross derivative at the centre of a 3×3
/// block `n[row][col]` (unit spacing), limited so the bicubic stays between
/// the block's min `m` and max `M` (Racette 2012, §12.4.2).
///
/// First derivatives are clamped to `±3·min(z - m, M - z)`. The cross
/// derivative bounds come from the patch's Bézier form: the corner's interior
/// control point is `z ± dx/3 ± dy/3 ± dxy/9`, with signs set by the
/// quadrant the patch lies in, and must stay in [m, M] for each of the four
/// quadrants that share the corner. The thesis lists four of these eight
/// conditions; with only those four the result left the local range by up
/// to 3.4e-5 on random data (`nohalo_upsampling_is_locally_bounded`), so all
/// eight are enforced. They never cross: `|dx|, |dy| ≤ (M - m) / 2` for
/// centred differences inside the block, and `≤ 3·min(z - m, M - z)` after
/// the clamp.
#[inline]
fn lbb_corner(n: [[f32; 3]; 3]) -> [f32; 4] {
    let z = n[1][1];
    let mut m = z;
    let mut big_m = z;
    for row in &n {
        for &v in row {
            m = m.min(v);
            big_m = big_m.max(v);
        }
    }
    let lo = z - m;
    let hi = big_m - z;
    let d3 = 3.0 * lo.min(hi);
    let dx = (0.5 * (n[1][2] - n[1][0])).clamp(-d3, d3);
    let dy = (0.5 * (n[2][1] - n[0][1])).clamp(-d3, d3);
    let dxy = 0.25 * (n[2][2] - n[0][2] - n[2][0] + n[0][0]);
    let sum = 3.0 * (dx + dy).abs();
    let diff = 3.0 * (dx - dy).abs();
    let lower = (sum - 9.0 * lo).max(diff - 9.0 * hi);
    let upper = (9.0 * lo - diff).min(9.0 * hi - sum);
    [z, dx, dy, dxy.max(lower).min(upper)]
}

/// Cubic Hermite basis at t: (value at 0, slope at 0, value at 1, slope at 1).
#[inline]
fn hermite(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        2.0 * t3 - 3.0 * t2 + 1.0,
        t3 - 2.0 * t2 + t,
        -2.0 * t3 + 3.0 * t2,
        t3 - t2,
    ]
}

/// Nohalo-LBB at input position (x, y), pixel centres at integers.
fn nohalo_lbb<T: F32x4Backend>(token: T, src: &Rows<'_>, x: f32, y: f32) -> [f32; 4] {
    // Fine grid coordinates: original pixel i is fine index 2i.
    let fx = 2.0 * x;
    let fy = 2.0 * y;
    let x0 = libm::floorf(fx);
    let y0 = libm::floorf(fy);
    let (t, u) = (fx - x0, fy - y0);
    let (x0, y0) = (x0 as isize, y0 as isize);

    // 4×4 fine block covering the 3×3 neighbourhoods of the 2×2 corners.
    let mut f = [[[0.0f32; 4]; 4]; 4];
    for (r, frow) in f.iter_mut().enumerate() {
        for (c, v) in frow.iter_mut().enumerate() {
            *v = nohalo_fine(src, x0 - 1 + c as isize, y0 - 1 + r as isize);
        }
    }

    let hx = hermite(t);
    let hy = hermite(u);
    let mut acc = f32x4::zero_t(token);
    for (cy, wy) in [(0usize, (hy[0], hy[1])), (1, (hy[2], hy[3]))] {
        for (cx, wx) in [(0usize, (hx[0], hx[1])), (1, (hx[2], hx[3]))] {
            let corners = core::array::from_fn(|k| {
                let n = core::array::from_fn(|r| core::array::from_fn(|c| f[cy + r][cx + c][k]));
                f32x4::from_array_t(token, lbb_corner(n))
            });
            let [z, dx, dy, dxy] = f32x4::deinterleave_4ch(corners);
            let [wx0, wx1, wy0, wy1] = [wx.0, wx.1, wy.0, wy.1].map(|v| f32x4::splat_t(token, v));
            acc += z * wx0 * wy0 + dx * wx1 * wy0 + dy * wx0 * wy1 + dxy * wx1 * wy1;
        }
    }
    acc.to_array()
}

// =============================================================================
// LoHalo: sigmoidized Mitchell-Netravali
// =============================================================================

/// Sigmoidal contrast used by LoHalo.
const LOHALO_CONTRAST: f32 = 3.38589;

pub(super) struct Sigmoid {
    limit: f32,
    edge_slope: f32,
}

impl Sigmoid {
    pub(super) fn new() -> Self {
        let limit = libm::tanhf(0.25 * LOHALO_CONTRAST);
        let edge_slope = 0.25 * LOHALO_CONTRAST * (1.0 / limit - limit);
        Self { limit, edge_slope }
    }

    /// Sigmoidal contrast on [0, 1], continued with the same value and slope.
    fn forward(&self, q: f32) -> f32 {
        if q < 0.0 {
            q * self.edge_slope
        } else if q > 1.0 {
            1.0 + (q - 1.0) * self.edge_slope
        } else {
            0.5 + 0.5 * libm::tanhf(0.5 * LOHALO_CONTRAST * (q - 0.5)) / self.limit
        }
    }

    pub(super) fn inverse(&self, p: f32) -> f32 {
        if p < 0.0 {
            p / self.edge_slope
        } else if p > 1.0 {
            1.0 + (p - 1.0) / self.edge_slope
        } else {
            0.5 + (2.0 / LOHALO_CONTRAST) * libm::atanhf(self.limit * (2.0 * p - 1.0))
        }
    }
}

/// Mitchell-Netravali-family BC-spline kernel at distance `x` (support 2).
#[inline]
fn bc_cubic(b: f64, c: f64, x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b))
            / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

/// Mitchell-Netravali (B = C = 1/3) tensor interpolation at (x, y).
fn mitchell_tensor<T: F32x4Backend>(token: T, src: &Rows<'_>, x: f32, y: f32) -> [f32; 4] {
    const THIRD: f64 = 1.0 / 3.0;
    let x0 = libm::floorf(x);
    let y0 = libm::floorf(y);
    let (t, u) = ((x - x0) as f64, (y - y0) as f64);
    let (x0, y0) = (x0 as isize, y0 as isize);
    let wx: [f32; 4] =
        core::array::from_fn(|i| bc_cubic(THIRD, THIRD, t - (i as f64 - 1.0)) as f32);
    let wy: [f32; 4] =
        core::array::from_fn(|i| bc_cubic(THIRD, THIRD, u - (i as f64 - 1.0)) as f32);
    let mut acc = f32x4::zero_t(token);
    for (r, &wr) in wy.iter().enumerate() {
        for (c, &wc) in wx.iter().enumerate() {
            let p = px(src, x0 - 1 + c as isize, y0 - 1 + r as isize);
            let w = wr * wc;
            acc += f32x4::from_array_t(token, p) * f32x4::splat_t(token, w);
        }
    }
    acc.to_array()
}

// =============================================================================
// EWA for downscaling
// =============================================================================

/// Elliptical weighted average over the input footprint of one output pixel.
#[derive(Clone, Copy)]
pub(super) struct Ewa {
    /// Ellipse half-axes in input pixels (scale factors clamped up to 1).
    sx: f64,
    sy: f64,
    /// Kernel support in units of the clamped axes.
    radius: f64,
    /// Upsampler blend weight, `1 / (sx * sy)`.
    pub(super) theta: f32,
    sampler: NonSeparableFilter,
}

impl Ewa {
    /// `None` when neither axis shrinks: the upsampler is used alone.
    pub(super) fn new(scale_x: f64, scale_y: f64, sampler: NonSeparableFilter) -> Option<Self> {
        if scale_x <= 1.0 && scale_y <= 1.0 {
            return None;
        }
        let sx = scale_x.max(1.0);
        let sy = scale_y.max(1.0);
        let radius = match sampler {
            NonSeparableFilter::NoHalo => 1.0,
            NonSeparableFilter::LoHalo => 2.0,
        };
        Some(Self {
            sx,
            sy,
            radius,
            theta: (1.0 / (sx * sy)) as f32,
            sampler,
        })
    }

    /// Kernel weight at elliptical radius `r` (< `radius`).
    #[inline]
    fn weight(&self, r: f64) -> f64 {
        match self.sampler {
            // Radial tent ("teepee").
            NonSeparableFilter::NoHalo => 1.0 - r,
            // Radial Keys cubic (B + 2C = 1).
            NonSeparableFilter::LoHalo => {
                let b = 1656.0 / (1592.0 + 597.0 * core::f64::consts::SQRT_2);
                bc_cubic(b, 0.5 * (1.0 - b), r)
            }
        }
    }

    fn average<T: F64x4Backend>(
        &self,
        token: T,
        src: &Rows<'_>,
        x: f64,
        y: f64,
        stop: &dyn Stop,
    ) -> Result<[f32; 4], At<ConvertResizeError>> {
        let rx = self.radius * self.sx;
        let ry = self.radius * self.sy;
        let (x_lo, x_hi) = (libm::ceil(x - rx) as isize, libm::floor(x + rx) as isize);
        let (y_lo, y_hi) = (libm::ceil(y - ry) as isize, libm::floor(y + ry) as isize);
        let r2_max = self.radius * self.radius;
        let mut acc = f64x4::zero_t(token);
        let mut cells = 0;
        let mut total = 0.0f64;
        for j in y_lo..=y_hi {
            let dy = (j as f64 - y) / self.sy;
            for i in x_lo..=x_hi {
                cells += 1;
                if cells == 1024 {
                    check_stop(stop)?;
                    cells = 0;
                }
                let dx = (i as f64 - x) / self.sx;
                let r2 = dx * dx + dy * dy;
                if r2 >= r2_max {
                    continue;
                }
                let w = self.weight(libm::sqrt(r2));
                let p = px(src, i, j);
                total += w;
                acc += f64x4::from_array_t(token, p.map(f64::from)) * f64x4::splat_t(token, w);
            }
        }
        // The nearest pixel is within 1/√2 clamped units of (x, y), where
        // both kernels are positive, so `total` is positive.
        Ok(acc.to_array().map(|v| (v / total) as f32))
    }
}
