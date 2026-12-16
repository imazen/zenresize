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

pub(super) struct RowSources<'a> {
    pub(super) linear: Rows<'a>,
    pub(super) sigmoid: Rows<'a>,
}

pub(super) fn render(
    sampling: &Sampling,
    sources: RowSources<'_>,
    y: f64,
    output: &mut [[f32; 4]],
    phases: &mut EwaPhases,
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    attuned!(
        render_row(sampling, sources, y, output, phases, stop),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn render_row(
    token: Token,
    sampling: &Sampling,
    sources: RowSources<'_>,
    y: f64,
    output: &mut [[f32; 4]],
    phases: &mut EwaPhases,
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    let RowSources {
        linear: src,
        sigmoid,
    } = sources;
    let mut mitchell = matches!(sampling.filter, NonSeparableFilter::LoHalo)
        .then(|| MitchellRow::new(&sigmoid, y as f32));
    let nohalo = matches!(sampling.filter, NonSeparableFilter::NoHalo)
        .then(|| NoHaloRow::new(&src, y as f32));
    for (tile, dest) in output.chunks_mut(32).enumerate() {
        check_stop(stop)?;
        for (col, out) in dest.iter_mut().enumerate() {
            let ox = tile * 32 + col;
            let x = (ox as f64 + 0.5) * sampling.scale_x - 0.5;
            let up = match sampling.filter {
                NonSeparableFilter::NoHalo => {
                    nohalo
                        .as_ref()
                        .unwrap()
                        .sample(token, &src, x as f32, sampling.bounded_srgb)
                }
                NonSeparableFilter::LoHalo => {
                    let [r, g, b, a] = mitchell.as_mut().unwrap().sample(token, x as f32);
                    [
                        sampling.sigmoid.forward(r),
                        sampling.sigmoid.forward(g),
                        sampling.sigmoid.forward(b),
                        a,
                    ]
                }
            };
            *out = if let Some(ewa) = sampling.ewa {
                let avg = phases.average(token, &ewa, &src, x, y, stop)?;
                core::array::from_fn(|c| ewa.theta * up[c] + (1.0 - ewa.theta) * avg[c])
            } else {
                up
            };
        }
    }
    Ok(())
}

/// Edge-clamped pixel read.
#[inline(always)]
fn px(src: &Rows<'_>, x: isize, y: isize) -> [f32; 4] {
    let xi = x.clamp(0, src.width as isize - 1) as usize;
    let yi = y.clamp(0, src.height as isize - 1) as usize;
    src.pixels[(yi % src.capacity) * src.width + xi]
}

// =============================================================================
// NoHalo: one Nohalo subdivision, then LBB
// =============================================================================

/// The argument closest to zero if both have the same sign, else 0.
#[inline(always)]
fn minmod<T: F32x4Backend>(token: T, s: f32x4<T>, t: f32x4<T>) -> f32x4<T> {
    let zero = f32x4::zero_t(token);
    let nearest = f32x4::blend(s.abs().simd_le(t.abs()), s, t);
    f32x4::blend((s * t).simd_gt(zero), nearest, zero)
}

#[inline(always)]
fn pixel<T: F32x4Backend>(token: T, src: &Rows<'_>, i: isize, j: isize) -> f32x4<T> {
    f32x4::from_array_t(token, px(src, i, j))
}

#[inline(always)]
fn slope_x<T: F32x4Backend>(token: T, src: &Rows<'_>, i: isize, j: isize) -> f32x4<T> {
    let (l, c, r) = (
        pixel(token, src, i - 1, j),
        pixel(token, src, i, j),
        pixel(token, src, i + 1, j),
    );
    minmod(token, r - c, c - l)
}

#[inline(always)]
fn slope_y<T: F32x4Backend>(token: T, src: &Rows<'_>, i: isize, j: isize) -> f32x4<T> {
    let (u, c, d) = (
        pixel(token, src, i, j - 1),
        pixel(token, src, i, j),
        pixel(token, src, i, j + 1),
    );
    minmod(token, d - c, c - u)
}

/// Value of the once-subdivided grid at fine index (p, q); original pixel
/// (i, j) sits at fine index (2i, 2j). Racette 2012, eq. 4.6–4.8.
#[inline(always)]
fn nohalo_fine<T: F32x4Backend>(token: T, src: &Rows<'_>, p: isize, q: isize) -> f32x4<T> {
    let (i, j) = (p.div_euclid(2), q.div_euclid(2));
    let half = f32x4::splat_t(token, 0.5);
    let quarter = f32x4::splat_t(token, 0.25);
    match (p.rem_euclid(2), q.rem_euclid(2)) {
        (0, 0) => pixel(token, src, i, j),
        (1, 0) => {
            let (a, b) = (pixel(token, src, i, j), pixel(token, src, i + 1, j));
            let (ma, mb) = (slope_x(token, src, i, j), slope_x(token, src, i + 1, j));
            half * (a + b) + quarter * (ma - mb)
        }
        (0, 1) => {
            let (a, b) = (pixel(token, src, i, j), pixel(token, src, i, j + 1));
            let (ma, mb) = (slope_y(token, src, i, j), slope_y(token, src, i, j + 1));
            half * (a + b) + quarter * (ma - mb)
        }
        _ => {
            let [a, b, c, d] = [
                pixel(token, src, i, j),
                pixel(token, src, i + 1, j),
                pixel(token, src, i, j + 1),
                pixel(token, src, i + 1, j + 1),
            ];
            let [ax, bx, cx, dx] = [
                slope_x(token, src, i, j),
                slope_x(token, src, i + 1, j),
                slope_x(token, src, i, j + 1),
                slope_x(token, src, i + 1, j + 1),
            ];
            let [ay, by, cy, dy] = [
                slope_y(token, src, i, j),
                slope_y(token, src, i + 1, j),
                slope_y(token, src, i, j + 1),
                slope_y(token, src, i + 1, j + 1),
            ];
            let eighth = f32x4::splat_t(token, 0.125);
            quarter * (a + b + c + d) + eighth * (ax - bx + cx - dx) + eighth * (ay + by - cy - dy)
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
#[inline(always)]
fn lbb_corner<T: F32x4Backend>(token: T, n: [[f32x4<T>; 3]; 3]) -> [f32x4<T>; 4] {
    let z = n[1][1];
    let mut m = z;
    let mut big_m = z;
    for row in n {
        for v in row {
            m = m.min(v);
            big_m = big_m.max(v);
        }
    }
    let half = f32x4::splat_t(token, 0.5);
    let quarter = f32x4::splat_t(token, 0.25);
    let three = f32x4::splat_t(token, 3.0);
    let nine = f32x4::splat_t(token, 9.0);
    let lo = z - m;
    let hi = big_m - z;
    let d3 = three * lo.min(hi);
    let neg = f32x4::zero_t(token) - d3;
    let dx = (half * (n[1][2] - n[1][0])).max(neg).min(d3);
    let dy = (half * (n[2][1] - n[0][1])).max(neg).min(d3);
    let dxy = quarter * (n[2][2] - n[0][2] - n[2][0] + n[0][0]);
    let sum = three * (dx + dy).abs();
    let diff = three * (dx - dy).abs();
    let lower = (sum - nine * lo).max(diff - nine * hi);
    let upper = (nine * lo - diff).min(nine * hi - sum);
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

/// Clamped original rows covering the 4×4 fine-grid stencil and its slopes.
struct NoHaloRow<'a> {
    rows: [&'a [[f32; 4]]; 5],
    y0: isize,
    fraction: f32,
    vertical: [f32; 4],
}

impl<'a> NoHaloRow<'a> {
    fn new(src: &Rows<'a>, y: f32) -> Self {
        let fy = 2.0 * y;
        let y0 = libm::floorf(fy);
        let fraction = fy - y0;
        let y0 = y0 as isize;
        let top = (y0 - 1).div_euclid(2) - 1;
        Self {
            rows: core::array::from_fn(|i| clamped_row(src, top + i as isize)),
            y0,
            fraction,
            vertical: hermite(fraction),
        }
    }

    #[inline]
    fn sample<T: F32x4Backend>(
        &self,
        token: T,
        src: &Rows<'_>,
        x: f32,
        bounded_srgb: bool,
    ) -> [f32; 4] {
        let fx = 2.0 * x;
        let x0 = libm::floorf(fx);
        let t = fx - x0;
        let x0 = x0 as isize;
        if bounded_srgb && t == 0.0 && self.fraction == 0.0 {
            // Only the value at this vertex has nonzero Hermite weight.
            return (f32x4::zero_t(token) + nohalo_fine(token, src, x0, self.y0)).to_array();
        }

        let left = (x0 - 1).div_euclid(2) - 1;
        let width = self.rows[0].len() as isize;
        let columns: [usize; 5] =
            core::array::from_fn(|i| (left + i as isize).clamp(0, width - 1) as usize);
        let patch = self
            .rows
            .map(|row| columns.map(|col| f32x4::from_array_t(token, row[col])));
        let sx: [[f32x4<T>; 3]; 3] = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                let [a, b, d] = [patch[r + 1][c], patch[r + 1][c + 1], patch[r + 1][c + 2]];
                minmod(token, d - b, b - a)
            })
        });
        let sy: [[f32x4<T>; 3]; 3] = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                let [a, b, d] = [patch[r][c + 1], patch[r + 1][c + 1], patch[r + 2][c + 1]];
                minmod(token, d - b, b - a)
            })
        });
        let half = f32x4::splat_t(token, 0.5);
        let quarter = f32x4::splat_t(token, 0.25);
        let eighth = f32x4::splat_t(token, 0.125);
        let phase_x = (x0 - 1).rem_euclid(2) as usize;
        let phase_y = (self.y0 - 1).rem_euclid(2) as usize;
        let mut f = [[f32x4::zero_t(token); 4]; 4];
        for (r, row) in f.iter_mut().enumerate() {
            let ry = r + phase_y;
            let j = ry / 2;
            for (c, val) in row.iter_mut().enumerate() {
                let rx = c + phase_x;
                let i = rx / 2;
                let a = patch[j + 1][i + 1];
                *val = match (rx % 2, ry % 2) {
                    (0, 0) => a,
                    (1, 0) => {
                        half * (a + patch[j + 1][i + 2]) + quarter * (sx[j][i] - sx[j][i + 1])
                    }
                    (0, 1) => {
                        half * (a + patch[j + 2][i + 1]) + quarter * (sy[j][i] - sy[j + 1][i])
                    }
                    _ => {
                        let [b, c, d] = [
                            patch[j + 1][i + 2],
                            patch[j + 2][i + 1],
                            patch[j + 2][i + 2],
                        ];
                        quarter * (a + b + c + d)
                            + eighth * (sx[j][i] - sx[j][i + 1] + sx[j + 1][i] - sx[j + 1][i + 1])
                            + eighth * (sy[j][i] + sy[j][i + 1] - sy[j + 1][i] - sy[j + 1][i + 1])
                    }
                };
            }
        }
        lbb_evaluate(token, &f, hermite(t), self.vertical)
    }
}

#[inline]
fn lbb_evaluate<T: F32x4Backend>(
    token: T,
    f: &[[f32x4<T>; 4]; 4],
    hx: [f32; 4],
    hy: [f32; 4],
) -> [f32; 4] {
    let mut acc = f32x4::zero_t(token);
    for (cy, wy) in [(0usize, (hy[0], hy[1])), (1, (hy[2], hy[3]))] {
        for (cx, wx) in [(0usize, (hx[0], hx[1])), (1, (hx[2], hx[3]))] {
            let corners = core::array::from_fn(|r| core::array::from_fn(|c| f[cy + r][cx + c]));
            let [z, dx, dy, dxy] = lbb_corner(token, corners);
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

/// Direct-mapped cache keyed by the exact decoded f32 sample. Repeated
/// byte-derived levels avoid repeating the same inverse sigmoid.
pub(super) struct SigmoidMemo {
    keys: [u32; 1024],
    values: [f32; 1024],
}

impl SigmoidMemo {
    pub(super) fn new() -> Self {
        Self {
            keys: [u32::MAX; 1024],
            values: [0.0; 1024],
        }
    }

    #[inline]
    pub(super) fn inverse(&mut self, sigmoid: &Sigmoid, value: f32) -> f32 {
        let key = value.to_bits();
        let slot = ((key ^ (key >> 16)).wrapping_mul(0x9e37_79b1) >> 22) as usize;
        if self.keys[slot] != key {
            self.keys[slot] = key;
            self.values[slot] = sigmoid.inverse(value);
        }
        self.values[slot]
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

/// One row of Mitchell-Netravali tensor reconstruction. The y footprint
/// is invariant across the row, and rational scales repeat x phases.
struct MitchellRow<'a> {
    rows: [&'a [[f32; 4]]; 4],
    vertical: [f32; 4],
    coefficients: [Option<(u32, [[f32; 4]; 4])>; 4],
    replace: usize,
}

impl<'a> MitchellRow<'a> {
    fn weights(fraction: f64) -> [f32; 4] {
        const THIRD: f64 = 1.0 / 3.0;
        core::array::from_fn(|i| bc_cubic(THIRD, THIRD, fraction - (i as f64 - 1.0)) as f32)
    }

    fn new(src: &Rows<'a>, y: f32) -> Self {
        let y0 = libm::floorf(y);
        let vertical = Self::weights((y - y0) as f64);
        let rows = core::array::from_fn(|i| clamped_row(src, y0 as isize - 1 + i as isize));
        Self {
            rows,
            vertical,
            coefficients: [None; 4],
            replace: 0,
        }
    }

    #[inline]
    fn sample<T: F32x4Backend>(&mut self, token: T, x: f32) -> [f32; 4] {
        let x0 = libm::floorf(x);
        let fraction = x - x0;
        let key = fraction.to_bits();
        let xy = if let Some((_, weights)) = self.coefficients.iter().flatten().find(|p| p.0 == key)
        {
            *weights
        } else {
            let horizontal = Self::weights(fraction as f64);
            let weights = self.vertical.map(|v| horizontal.map(|h| v * h));
            self.coefficients[self.replace] = Some((key, weights));
            self.replace = (self.replace + 1) % self.coefficients.len();
            weights
        };

        let width = self.rows[0].len() as isize;
        let columns: [usize; 4] =
            core::array::from_fn(|i| (x0 as isize - 1 + i as isize).clamp(0, width - 1) as usize);
        let mut acc = f32x4::zero_t(token);
        for (row, weights) in self.rows.iter().zip(xy) {
            for (&col, weight) in columns.iter().zip(weights) {
                acc += f32x4::from_array_t(token, row[col]) * f32x4::splat_t(token, weight);
            }
        }
        acc.to_array()
    }
}

#[inline(always)]
fn clamped_row<'a>(src: &Rows<'a>, y: isize) -> &'a [[f32; 4]] {
    let y = y.clamp(0, src.height as isize - 1) as usize;
    let offset = y % src.capacity * src.width;
    &src.pixels[offset..offset + src.width]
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

const CACHED_TAPS: usize = 256;
const CACHED_ROWS: usize = 16;

/// A small cache keyed by the fractions and integer bounds of the ellipse.
/// At common rational scales, only a handful of phases occur in each row.
pub(super) struct EwaPhases {
    entries: [EwaPhase; 4],
    next: usize,
}

struct EwaPhase {
    key: Option<PhaseKey>,
    rows: [(i8, i8, u8); CACHED_ROWS],
    row_count: usize,
    weights: [f64; CACHED_TAPS],
    total: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PhaseKey {
    fraction: [u64; 2],
    x: [i8; 2],
    y: [i8; 2],
}

impl EwaPhases {
    pub(super) fn new() -> Self {
        Self {
            entries: core::array::from_fn(|_| EwaPhase {
                key: None,
                rows: [(0, 0, 0); CACHED_ROWS],
                row_count: 0,
                weights: [0.0; CACHED_TAPS],
                total: 0.0,
            }),
            next: 0,
        }
    }

    #[inline]
    fn average<T: F64x4Backend>(
        &mut self,
        token: T,
        ewa: &Ewa,
        src: &Rows<'_>,
        x: f64,
        y: f64,
        stop: &dyn Stop,
    ) -> Result<[f32; 4], At<ConvertResizeError>> {
        let rx = ewa.radius * ewa.sx;
        let ry = ewa.radius * ewa.sy;
        // The original scan handles deep footprints and samples centred
        // outside the image. A cached stencil visits at most 256 taps.
        if x < 0.0 || y < 0.0 || rx > 7.5 || ry > 7.5 {
            return ewa.average(token, src, x, y, stop);
        }
        let cx = x as isize;
        let cy = y as isize;
        let key = PhaseKey {
            fraction: [(x - cx as f64).to_bits(), (y - cy as f64).to_bits()],
            x: [
                (libm::ceil(x - rx) as isize - cx) as i8,
                (libm::floor(x + rx) as isize - cx) as i8,
            ],
            y: [
                (libm::ceil(y - ry) as isize - cy) as i8,
                (libm::floor(y + ry) as isize - cy) as i8,
            ],
        };
        let index = if let Some(hit) = self.entries.iter().position(|p| p.key == Some(key)) {
            hit
        } else {
            let index = self.next;
            self.next = (self.next + 1) % self.entries.len();
            self.entries[index].prepare(ewa, key, cx, cy, x, y);
            index
        };
        Ok(self.entries[index].sample(token, src, cx, cy))
    }
}

impl EwaPhase {
    #[cold]
    fn prepare(&mut self, ewa: &Ewa, key: PhaseKey, cx: isize, cy: isize, x: f64, y: f64) {
        self.key = Some(key);
        self.row_count = 0;
        self.total = 0.0;
        let mut tap = 0;
        let radius2 = ewa.radius * ewa.radius;
        for oy in key.y[0]..=key.y[1] {
            let dy = ((cy + isize::from(oy)) as f64 - y) / ewa.sy;
            let start = tap;
            let mut first = 0;
            for ox in key.x[0]..=key.x[1] {
                let dx = ((cx + isize::from(ox)) as f64 - x) / ewa.sx;
                let r2 = dx * dx + dy * dy;
                if r2 < radius2 {
                    let w = ewa.weight(libm::sqrt(r2));
                    if tap == start {
                        first = ox;
                    }
                    self.weights[tap] = w;
                    self.total += w;
                    tap += 1;
                }
            }
            // The accepted x coordinates are contiguous on each ellipse row.
            self.rows[self.row_count] = (oy, first, (tap - start) as u8);
            self.row_count += 1;
        }
    }

    #[inline]
    fn sample<T: F64x4Backend>(&self, token: T, src: &Rows<'_>, cx: isize, cy: isize) -> [f32; 4] {
        let mut acc = f64x4::zero_t(token);
        let mut tap = 0;
        for &(oy, first, count) in &self.rows[..self.row_count] {
            let row = clamped_row(src, cy + isize::from(oy));
            let start_x = cx + isize::from(first);
            let count = usize::from(count);
            let weights = &self.weights[tap..tap + count];
            if let Some(pixels) = row.get(start_x as usize..(start_x + count as isize) as usize) {
                for (pixel, &w) in pixels.iter().zip(weights) {
                    acc +=
                        f64x4::from_array_t(token, pixel.map(f64::from)) * f64x4::splat_t(token, w);
                }
            } else {
                for (i, &w) in weights.iter().enumerate() {
                    let x = (start_x + i as isize).clamp(0, src.width as isize - 1) as usize;
                    acc += f64x4::from_array_t(token, row[x].map(f64::from))
                        * f64x4::splat_t(token, w);
                }
            }
            tap += count;
        }
        (acc / f64x4::splat_t(token, self.total))
            .to_array()
            .map(|v| v as f32)
    }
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
