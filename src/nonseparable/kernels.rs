//! Nohalo subdivision and local bicubic reconstruction from Racette's thesis.
//! LoHalo uses sigmoidized Mitchell reconstruction. Both share the EWA sampler.

use alloc::vec::Vec;

use archmage::prelude::*;
use how_far::Stop;
use magetypes::simd::{
    backends::{F32x4Backend, F32x8Backend, F64x4Backend},
    generic::{F32x8FromHalves, f32x4, f32x8, f64x4},
};
use whereat::{At, at};

use super::{NonSeparableFilter, Rows, Sampling};
use crate::convert::{ConvertResizeError, check_stop};

pub(super) struct RowSources<'a> {
    pub(super) linear: Rows<'a>,
    pub(super) sigmoid: Rows<'a>,
}

pub(super) struct RowCaches<'a> {
    pub(super) phases: &'a mut EwaPhases,
    pub(super) nohalo: Option<&'a mut NoHaloGrid>,
}

pub(super) fn render(
    sampling: &Sampling,
    sources: RowSources<'_>,
    y: f64,
    output: &mut [[f32; 4]],
    caches: RowCaches<'_>,
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    if let Some(grid) = caches.nohalo {
        return attuned!(
            render_grid(grid, sources.linear, sampling, y as f32, output, stop),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
    }
    if sampling.filter == NonSeparableFilter::LoHalo {
        return attuned!(
            render_lohalo(sampling, sources, y, output, caches.phases, stop),
            [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
        );
    }
    attuned!(
        render_row(sampling, sources, y, output, caches.phases, stop),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    )
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn render_grid(
    token: Token,
    grid: &mut NoHaloGrid,
    src: Rows<'_>,
    sampling: &Sampling,
    y: f32,
    output: &mut [[f32; 4]],
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    grid.render(token, &src, sampling, y, output, stop)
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
    let src = sources.linear;
    let mut ellipse = RenderEllipse::new(sampling.ewa, phases, src, y);
    let mut nohalo = FineWindow::new(token);
    let reuse_fine = sampling.scale_x < 2.0;
    for (tile, dest) in output.chunks_mut(32).enumerate() {
        check_stop(stop)?;
        for (col, out) in dest.iter_mut().enumerate() {
            let ox = tile * 32 + col;
            let x = (ox as f64 + 0.5) * sampling.scale_x - 0.5;
            let up = nohalo_lbb(
                token,
                &src,
                x as f32,
                y as f32,
                sampling.bounded_srgb,
                reuse_fine.then_some(&mut nohalo),
            );
            *out = ellipse.mix(token, x, up, stop)?;
        }
    }
    Ok(())
}

#[attune(_*_t, +v4(cfg(avx512)))]
fn render_lohalo(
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
    let mut ellipse = RenderEllipse::new(sampling.ewa, phases, src, y);
    let mut mitchell = MitchellRow::new(&sigmoid, y as f32);
    let exact_double = sampling.scale_x == 0.5 && output.len() <= 1 << 23;
    let doubled_weights = exact_double.then(|| mitchell.double_weights(token));
    for (tile, dest) in output.chunks_mut(32).enumerate() {
        check_stop(stop)?;
        let x_at = |i| ((tile * 32 + i) as f64 + 0.5) * sampling.scale_x - 0.5;
        let (pairs, tail) = dest.as_chunks_mut::<2>();
        let width = pairs.len() * 2;
        for (i, pair) in pairs.iter_mut().enumerate() {
            let x = [x_at(2 * i), x_at(2 * i + 1)];
            let pixels = if let Some(weights) = &doubled_weights {
                mitchell.sample_double(token, tile * 16 + i, weights)
            } else {
                mitchell.sample_pair(token, x.map(|v| v as f32))
            };
            let [left, right] = sampling.sigmoid.forward_pair(token, pixels);
            pair[0] = ellipse.mix(token, x[0], left, stop)?;
            pair[1] = ellipse.mix(token, x[1], right, stop)?;
        }
        if let Some(pixel) = tail.first_mut() {
            let x = x_at(width);
            *pixel = ellipse.mix(
                token,
                x,
                sampling
                    .sigmoid
                    .forward_rgba(token, mitchell.sample(token, x as f32)),
                stop,
            )?;
        }
    }
    Ok(())
}

/// Sample coordinates are finite, lie within the validated image dimensions
/// and may be slightly negative before the first input pixel.
#[inline(always)]
fn floor_index(x: f32) -> isize {
    let truncated = x as isize;
    truncated - isize::from(x < truncated as f32)
}

#[inline(always)]
fn ellipse_axis(center: f64, radius: f64, base: isize) -> [i8; 2] {
    let low = center - radius;
    let truncated = low as isize;
    let ceil = truncated + isize::from(low > truncated as f64);
    // Cacheable footprint centres are nonnegative, so its upper bound
    // rounds down by truncation.
    [
        (ceil - base) as i8,
        ((center + radius) as isize - base) as i8,
    ]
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

/// Subdivide one complete fine row at the exact 2× geometry. Adjacent
/// source columns share their limited slopes and their clamped row loads.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn subdivide_row<T: F32x4Backend>(
    token: T,
    src: &Rows<'_>,
    q: isize,
    output: &mut [[f32; 4]],
    stop: &dyn Stop,
) -> Result<(), At<ConvertResizeError>> {
    let y = q.div_euclid(2);
    let half = f32x4::splat_t(token, 0.5);
    let quarter = f32x4::splat_t(token, 0.25);
    if q.rem_euclid(2) == 0 {
        let row = clamped_row(src, y);
        let read = |x: isize| {
            let i = x.clamp(0, row.len() as isize - 1) as usize;
            f32x4::from_array_t(token, row[i])
        };
        let (mut left, mut right) = (read(-1), read(0));
        let mut slope = f32x4::zero_t(token);
        for (tile, block) in output.chunks_mut(32).enumerate() {
            check_stop(stop)?;
            for (i, pair) in block.chunks_mut(2).enumerate() {
                let next = read((tile * 16 + i + 1) as isize);
                let right_slope = minmod(token, next - right, right - left);
                pair[0] = left.to_array();
                if let Some(midpoint) = pair.get_mut(1) {
                    *midpoint =
                        (half * (left + right) + quarter * (slope - right_slope)).to_array();
                }
                (left, right, slope) = (right, next, right_slope);
            }
        }
        return Ok(());
    }

    let rows: [&[[f32; 4]]; 4] = core::array::from_fn(|r| clamped_row(src, y - 1 + r as isize));
    let read = |x: isize| {
        let i = x.clamp(0, src.width as isize - 1) as usize;
        rows.map(|row| f32x4::from_array_t(token, row[i]))
    };
    let eighth = f32x4::splat_t(token, 0.125);
    let (mut left, mut right) = (read(-1), read(0));
    let mut slope = subdivision_slopes(token, left, left, right);
    for (tile, block) in output.chunks_mut(32).enumerate() {
        check_stop(stop)?;
        for (i, pair) in block.chunks_mut(2).enumerate() {
            let next = read((tile * 16 + i + 1) as isize);
            let right_slope = subdivision_slopes(token, left, right, next);
            let [_, a, c, _] = left;
            let [_, b, d, _] = right;
            let [ax, cx, ay, cy] = slope;
            let [bx, dx, by, dy] = right_slope;
            pair[0] = (half * (a + c) + quarter * (ay - cy)).to_array();
            if let Some(midpoint) = pair.get_mut(1) {
                *midpoint = (quarter * (a + b + c + d)
                    + eighth * (ax - bx + cx - dx)
                    + eighth * (ay + by - cy - dy))
                    .to_array();
            }
            (left, right, slope) = (right, next, right_slope);
        }
    }
    Ok(())
}

// Keep these SIMD operations inside the attuned stencil body. Inlining
// also keeps the three neighbouring columns in registers on AVX2.
#[inline(always)]
fn subdivision_slopes<T: F32x4Backend>(
    token: T,
    left: [f32x4<T>; 4],
    center: [f32x4<T>; 4],
    right: [f32x4<T>; 4],
) -> [f32x4<T>; 4] {
    [
        minmod(token, right[1] - center[1], center[1] - left[1]),
        minmod(token, right[2] - center[2], center[2] - left[2]),
        minmod(token, center[2] - center[1], center[1] - center[0]),
        minmod(token, center[3] - center[2], center[2] - center[1]),
    ]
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
macro_rules! lbb_corner {
    ($name:ident, $vec:ident, $backend:ident, $min:ident, $max:ident, $finite:literal) => {
        #[inline(always)]
        fn $name<T: $backend>(token: T, n: [[$vec<T>; 3]; 3]) -> [$vec<T>; 4] {
            let z = n[1][1];
            let mut m = z;
            let mut big_m = z;
            for row in n {
                for v in row {
                    m = m.$min(v);
                    big_m = big_m.$max(v);
                }
            }
            let half = $vec::splat_t(token, 0.5);
            let quarter = $vec::splat_t(token, 0.25);
            let three = $vec::splat_t(token, 3.0);
            let nine = $vec::splat_t(token, 9.0);
            let lo = z - m;
            let hi = big_m - z;
            let d3 = three * lo.$min(hi);
            let neg = -d3;
            let limit = |slope: $vec<T>| {
                if $finite {
                    slope.max_fast(neg).min_fast(d3)
                } else {
                    // Match f32::clamp, including unordered slopes after overflow.
                    let slope = $vec::blend(slope.simd_lt(neg), neg, slope);
                    $vec::blend(slope.simd_gt(d3), d3, slope)
                }
            };
            let dx = limit(half * (n[1][2] - n[1][0]));
            let dy = limit(half * (n[2][1] - n[0][1]));
            let dxy = quarter * (n[2][2] - n[0][2] - n[2][0] + n[0][0]);
            let sum = three * (dx + dy).abs();
            let diff = three * (dx - dy).abs();
            let lower = (sum - nine * lo).$max(diff - nine * hi);
            let upper = (nine * lo - diff).$min(nine * hi - sum);
            [z, dx, dy, dxy.$max(lower).$min(upper)]
        }
    };
}
lbb_corner!(lbb_corner, f32x4, F32x4Backend, min, max, false);
// The paired path receives bounded RGBA8 input and all stencil arithmetic
// stays finite. Use the native extrema there.
lbb_corner!(
    lbb_corner_pair,
    f32x8,
    F32x8Backend,
    min_fast,
    max_fast,
    true
);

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

/// Four fine-grid columns for a single output row. Neighbouring upsampled
/// pixels reuse most columns, including the already limited source slopes.
struct FineWindow<T: F32x4Backend> {
    columns: [[f32x4<T>; 4]; 4],
    end: isize,
}

impl<T: F32x4Backend> FineWindow<T> {
    fn new(token: T) -> Self {
        Self {
            columns: [[f32x4::zero_t(token); 4]; 4],
            end: isize::MIN,
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    fn block(&mut self, token: T, src: &Rows<'_>, x: isize, y: isize) -> [[f32x4<T>; 4]; 4] {
        for col in x.max(self.end)..x + 4 {
            self.columns[col.rem_euclid(4) as usize] =
                core::array::from_fn(|i| nohalo_fine(token, src, col, y + i as isize));
        }
        self.end = x + 4;
        core::array::from_fn(|r| {
            core::array::from_fn(|c| self.columns[(x + c as isize).rem_euclid(4) as usize][r])
        })
    }
}

/// A ring of fine-grid values and bounded Hermite corners for strong
/// upscales. Both grids depend on the input alone, so neighbouring output
/// rows and tiles share them even when their interpolation phases differ.
pub(super) struct NoHaloGrid {
    columns: usize,
    first: isize,
    fine: Vec<[f32; 4]>,
    corners: Vec<[[f32; 4]; 4]>,
    fine_tags: [Option<isize>; 4],
    corner_tags: [Option<isize>; 2],
}

impl NoHaloGrid {
    pub(super) fn span(scale_x: f64, out_width: u32) -> (isize, usize) {
        let first = floor_index(2.0 * ((0.5 * scale_x - 0.5) as f32));
        let last = floor_index(2.0 * (((f64::from(out_width) - 0.5) * scale_x - 0.5) as f32));
        (first, (last - first + 2) as usize)
    }

    pub(super) fn bytes(columns: usize) -> u128 {
        (columns as u128 + 2) * 4 * size_of::<[f32; 4]>() as u128
            + columns as u128 * 2 * size_of::<[[f32; 4]; 4]>() as u128
    }

    pub(super) fn new(first: isize, columns: usize) -> Result<Self, At<ConvertResizeError>> {
        Ok(Self {
            columns,
            first,
            fine: bytemuck::allocation::try_zeroed_vec((columns + 2) * 4)
                .map_err(|_| at!(ConvertResizeError::Allocation))?,
            corners: bytemuck::allocation::try_zeroed_vec(columns * 2)
                .map_err(|_| at!(ConvertResizeError::Allocation))?,
            fine_tags: [None; 4],
            corner_tags: [None; 2],
        })
    }

    pub(super) fn reset(&mut self) {
        self.fine_tags.fill(None);
        self.corner_tags.fill(None);
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn render<T: F32x8Backend + F32x8FromHalves>(
        &mut self,
        token: T,
        src: &Rows<'_>,
        sampling: &Sampling,
        y: f32,
        output: &mut [[f32; 4]],
        stop: &dyn Stop,
    ) -> Result<(), At<ConvertResizeError>> {
        let preweighted = sampling.doubled_xy && sampling.bounded_srgb;
        let fy = 2.0 * y;
        let y0 = floor_index(fy) as f32;
        let u = fy - y0;
        let y0 = y0 as isize;
        // Exact quarter-pixel coordinates give a fine row starting at -2
        // and the same horizontal Hermite phase for all output pixels.
        let doubled = sampling.scale_x == 0.5 && output.len() <= 1 << 23;
        let fine_width = self.columns + 2;
        for row in y0 - 1..=y0 + 2 {
            let slot = row.rem_euclid(4) as usize;
            if self.fine_tags[slot] == Some(row) {
                continue;
            }
            let line = &mut self.fine[slot * fine_width..][..fine_width];
            if doubled {
                subdivide_row(token, src, row, line, stop)?;
            } else {
                for (tile, block) in line.chunks_mut(32).enumerate() {
                    check_stop(stop)?;
                    let x = self.first - 1 + (tile * 32) as isize;
                    for (i, pixel) in block.iter_mut().enumerate() {
                        *pixel = nohalo_fine(token, src, x + i as isize, row).to_array();
                    }
                }
            }
            self.fine_tags[slot] = Some(row);
        }

        for row in y0..=y0 + 1 {
            let slot = row.rem_euclid(2) as usize;
            if self.corner_tags[slot] == Some(row) {
                continue;
            }
            let rows: [&[[f32; 4]]; 3] = core::array::from_fn(|r| {
                let start = (row - 1 + r as isize).rem_euclid(4) as usize * fine_width;
                &self.fine[start..start + fine_width]
            });
            let line = &mut self.corners[slot * self.columns..][..self.columns];
            for (tile, block) in line.chunks_mut(32).enumerate() {
                check_stop(stop)?;
                let x = tile * 32;
                if preweighted {
                    let rows = rows.map(bytemuck::cast_slice::<[f32; 4], f32>);
                    let (pairs, tail) = block.as_chunks_mut::<2>();
                    let width = pairs.len() * 2;
                    for (i, pair) in pairs.iter_mut().enumerate() {
                        let start = (x + 2 * i) * 4;
                        let stencil = rows.map(|row| {
                            core::array::from_fn(|c| {
                                f32x8::load_t(
                                    token,
                                    row[start + c * 4..].first_chunk::<8>().unwrap(),
                                )
                            })
                        });
                        let corners = half_phase_pair(token, lbb_corner_pair(token, stencil));
                        pair[0] = corners.map(|c| c.low().to_array());
                        pair[1] = corners.map(|c| c.high().to_array());
                    }
                    if let Some(corner) = tail.first_mut() {
                        let start = (x + width) * 4;
                        let stencil = rows.map(|row| {
                            core::array::from_fn(|c| {
                                f32x4::load_t(
                                    token,
                                    row[start + c * 4..].first_chunk::<4>().unwrap(),
                                )
                            })
                        });
                        *corner = half_phase_corners(token, lbb_corner(token, stencil))
                            .map(f32x4::to_array);
                    }
                } else {
                    for (i, corner) in block.iter_mut().enumerate() {
                        let stencil = rows.map(|p| {
                            let three = p[x + i..][..3].as_chunks::<3>().0[0];
                            three.map(|pixel| f32x4::from_array_t(token, pixel))
                        });
                        *corner = lbb_corner(token, stencil).map(f32x4::to_array);
                    }
                }
            }
            self.corner_tags[slot] = Some(row);
        }

        let top = (y0.rem_euclid(2) as usize) * self.columns;
        let bottom = self.columns - top;
        if preweighted {
            let upper = &self.corners[top..][..self.columns];
            let lower = &self.corners[bottom..][..self.columns];
            for (tile, dest) in output.chunks_mut(32).enumerate() {
                check_stop(stop)?;
                let x = tile * 32;
                for (i, pixel) in dest.iter_mut().enumerate() {
                    let col = x + i;
                    let tl = f32x4::from_array_t(token, upper[col][0]);
                    let tr = f32x4::from_array_t(token, upper[col + 1][1]);
                    let bl = f32x4::from_array_t(token, lower[col][2]);
                    let br = f32x4::from_array_t(token, lower[col + 1][3]);
                    *pixel = (((f32x4::zero_t(token) + tl) + tr) + bl + br).to_array();
                }
            }
            return Ok(());
        }

        let hy = hermite(u);
        let half = hermite(0.5);
        for (tile, dest) in output.chunks_mut(32).enumerate() {
            check_stop(stop)?;
            for (i, pixel) in dest.iter_mut().enumerate() {
                let ox = tile * 32 + i;
                if doubled {
                    *pixel = evaluate_hermite(token, half, hy, |cx, cy| {
                        self.corners[[top, bottom][cy] + ox + cx]
                            .map(|v| f32x4::from_array_t(token, v))
                    });
                    continue;
                }
                let x = (ox as f64 + 0.5) * sampling.scale_x - 0.5;
                let fx = 2.0 * x as f32;
                let x0 = floor_index(fx) as f32;
                let t = fx - x0;
                let col = (x0 as isize - self.first) as usize;
                if sampling.bounded_srgb && t == 0.0 && u == 0.0 {
                    *pixel = (f32x4::zero_t(token)
                        + f32x4::from_array_t(token, self.corners[top + col][0]))
                    .to_array();
                } else {
                    *pixel = evaluate_hermite(token, hermite(t), hy, |cx, cy| {
                        let start = [top, bottom][cy];
                        self.corners[start + col + cx].map(|v| f32x4::from_array_t(token, v))
                    });
                }
            }
        }
        Ok(())
    }
}

/// At (1/2, 1/2) the two value weights agree, and derivative weights
/// differ only in sign. Reuse those products without reassociating sums.
macro_rules! half_phase_corners {
    ($name:ident, $vec:ident, $backend:ident) => {
        #[inline(always)]
        fn $name<T: $backend>(token: T, [z, dx, dy, dxy]: [$vec<T>; 4]) -> [$vec<T>; 4] {
            let half = $vec::splat_t(token, 0.5);
            let eighth = $vec::splat_t(token, 0.125);
            let z = z * half * half;
            let dx = dx * eighth * half;
            let dy = dy * half * eighth;
            let dxy = dxy * eighth * eighth;
            [
                (z + dx) + dy + dxy,
                (z - dx) + dy - dxy,
                (z + dx) - dy - dxy,
                (z - dx) - dy + dxy,
            ]
        }
    };
}
half_phase_corners!(half_phase_corners, f32x4, F32x4Backend);
half_phase_corners!(half_phase_pair, f32x8, F32x8Backend);

#[inline(always)]
fn evaluate_hermite<T: F32x4Backend>(
    token: T,
    hx: [f32; 4],
    hy: [f32; 4],
    mut corner: impl FnMut(usize, usize) -> [f32x4<T>; 4],
) -> [f32; 4] {
    let mut acc = f32x4::zero_t(token);
    for (cy, wy) in [(0usize, (hy[0], hy[1])), (1, (hy[2], hy[3]))] {
        for (cx, wx) in [(0usize, (hx[0], hx[1])), (1, (hx[2], hx[3]))] {
            let [z, dx, dy, dxy] = corner(cx, cy);
            let [wx0, wx1, wy0, wy1] = [wx.0, wx.1, wy.0, wy.1].map(|v| f32x4::splat_t(token, v));
            acc += z * wx0 * wy0 + dx * wx1 * wy0 + dy * wx0 * wy1 + dxy * wx1 * wy1;
        }
    }
    acc.to_array()
}

/// Nohalo-LBB at input position (x, y), pixel centres at integers.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn nohalo_lbb<T: F32x4Backend>(
    token: T,
    src: &Rows<'_>,
    x: f32,
    y: f32,
    bounded_srgb: bool,
    window: Option<&mut FineWindow<T>>,
) -> [f32; 4] {
    // Fine grid coordinates: original pixel i is fine index 2i.
    let fx = 2.0 * x;
    let fy = 2.0 * y;
    let x0 = floor_index(fx) as f32;
    let y0 = floor_index(fy) as f32;
    let (t, u) = (fx - x0, fy - y0);
    let (x0, y0) = (x0 as isize, y0 as isize);

    if bounded_srgb && t == 0.0 && u == 0.0 {
        // At a grid vertex, the Hermite derivatives and other corners have
        // zero weight. This shortcut is safe for the bounded byte input.
        return (f32x4::zero_t(token) + nohalo_fine(token, src, x0, y0)).to_array();
    }

    // 4×4 fine block covering the 3×3 neighbourhoods of the 2×2 corners.
    let f = if let Some(window) = window {
        window.block(token, src, x0 - 1, y0 - 1)
    } else {
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                nohalo_fine(token, src, x0 - 1 + c as isize, y0 - 1 + r as isize)
            })
        })
    };

    evaluate_hermite(token, hermite(t), hermite(u), |cx, cy| {
        let corners = core::array::from_fn(|r| core::array::from_fn(|c| f[cy + r][cx + c]));
        lbb_corner(token, corners)
    })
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

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn forward_rgba<T: F32x4Backend>(&self, token: T, pixel: [f32; 4]) -> [f32; 4] {
        let v = |n| f32x4::splat_t(token, n);
        let [r, g, b, a] = pixel;
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            return [self.forward(r), self.forward(g), self.forward(b), a];
        }
        let q = f32x4::from_array_t(token, pixel);
        let bounded = q.max(v(0.0)).min(v(1.0));
        let tanh = super::sigmoid::tanh_small(token, v(0.5 * LOHALO_CONTRAST) * (bounded - v(0.5)));
        let result = v(0.5) + v(0.5) * tanh / v(self.limit);
        let result = f32x4::blend(q.simd_lt(v(0.0)), q * v(self.edge_slope), result);
        let result = f32x4::blend(
            q.simd_gt(v(1.0)),
            v(1.0) + (q - v(1.0)) * v(self.edge_slope),
            result,
        );
        let [r, g, b, _] = result.to_array();
        [r, g, b, a]
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn forward_pair<T: F32x8Backend + F32x8FromHalves>(
        &self,
        token: T,
        q: f32x8<T>,
    ) -> [[f32; 4]; 2] {
        let lanes = q.to_array();
        if lanes.iter().any(|v| !v.is_finite()) {
            return [
                self.forward_rgba(token, q.low().to_array()),
                self.forward_rgba(token, q.high().to_array()),
            ];
        }
        let v = |n| f32x8::splat_t(token, n);
        let bounded = q.max(v(0.0)).min(v(1.0));
        let tanh = super::sigmoid::tanh_pair(token, v(0.5 * LOHALO_CONTRAST) * (bounded - v(0.5)));
        let result = v(0.5) + v(0.5) * tanh / v(self.limit);
        let result = f32x8::blend(q.simd_lt(v(0.0)), q * v(self.edge_slope), result);
        let result = f32x8::blend(
            q.simd_gt(v(1.0)),
            v(1.0) + (q - v(1.0)) * v(self.edge_slope),
            result,
        );
        let [r, g, b, _, rr, gg, bb, _] = result.to_array();
        [[r, g, b, lanes[3]], [rr, gg, bb, lanes[7]]]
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
        let y0 = floor_index(y) as f32;
        let vertical = Self::weights((y - y0) as f64);
        let rows = core::array::from_fn(|i| clamped_row(src, y0 as isize - 1 + i as isize));
        Self {
            rows,
            vertical,
            coefficients: [None; 4],
            replace: 0,
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    fn stencil(&mut self, x: f32) -> ([usize; 4], [[f32; 4]; 4]) {
        let x0 = floor_index(x) as f32;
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
        (columns, xy)
    }

    #[inline]
    fn double_weights<T: F32x8Backend + F32x8FromHalves>(
        &mut self,
        token: T,
    ) -> [[f32x8<T>; 4]; 4] {
        let (_, left) = self.stencil(-0.25);
        let (_, right) = self.stencil(0.25);
        core::array::from_fn(|j| {
            core::array::from_fn(|i| {
                f32x8::from_halves_t(
                    token,
                    f32x4::splat_t(token, left[j][i]),
                    f32x4::splat_t(token, right[j][i]),
                )
            })
        })
    }

    /// At exactly 2× successive outputs share adjacent source pixels at
    /// every tap. Load the pair together and use the same two phase tables.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn sample_double<T: F32x8Backend + F32x8FromHalves>(
        &self,
        token: T,
        source_x: usize,
        weights: &[[f32x8<T>; 4]; 4],
    ) -> f32x8<T> {
        let mut acc = f32x8::zero_t(token);
        let width = self.rows[0].len();
        if source_x >= 2 && source_x + 2 < width {
            let first = (source_x - 2) * 4;
            for (&row, weight_row) in self.rows.iter().zip(weights) {
                let samples: &[f32] = bytemuck::cast_slice(row);
                let samples = &samples[first..first + 20];
                for (i, &weight) in weight_row.iter().enumerate() {
                    let pair = samples[i * 4..].first_chunk::<8>().unwrap();
                    acc += f32x8::load_t(token, pair) * weight;
                }
            }
        } else {
            let cols: [usize; 5] = core::array::from_fn(|i| {
                (source_x as isize - 2 + i as isize).clamp(0, width as isize - 1) as usize
            });
            for (&row, weight_row) in self.rows.iter().zip(weights) {
                for (i, &weight) in weight_row.iter().enumerate() {
                    let pair = f32x8::from_halves_t(
                        token,
                        f32x4::from_array_t(token, row[cols[i]]),
                        f32x4::from_array_t(token, row[cols[i + 1]]),
                    );
                    acc += pair * weight;
                }
            }
        }
        acc
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn sample_pair<T: F32x8Backend + F32x8FromHalves>(
        &mut self,
        token: T,
        x: [f32; 2],
    ) -> f32x8<T> {
        let [(left, lw), (right, rw)] = x.map(|v| self.stencil(v));
        let mut acc = f32x8::zero_t(token);
        for (j, row) in self.rows.iter().enumerate() {
            for i in 0..4 {
                let pixels = f32x8::from_halves_t(
                    token,
                    f32x4::from_array_t(token, row[left[i]]),
                    f32x4::from_array_t(token, row[right[i]]),
                );
                let weights = f32x8::from_halves_t(
                    token,
                    f32x4::splat_t(token, lw[j][i]),
                    f32x4::splat_t(token, rw[j][i]),
                );
                acc += pixels * weights;
            }
        }
        acc
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn sample<T: F32x4Backend>(&mut self, token: T, x: f32) -> [f32; 4] {
        let (columns, xy) = self.stencil(x);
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

struct RenderEllipse<'a, 'b> {
    filter: Option<Ewa>,
    cache: Option<EwaRow<'a>>,
    source: Rows<'a>,
    y: f64,
    phases: &'b mut EwaPhases,
}

impl<'a, 'b> RenderEllipse<'a, 'b> {
    #[inline]
    fn new(filter: Option<Ewa>, phases: &'b mut EwaPhases, source: Rows<'a>, y: f64) -> Self {
        let cache = filter.and_then(|ewa| EwaRow::new(&ewa, &source, y));
        Self {
            filter,
            cache,
            source,
            y,
            phases,
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn mix<T: F64x4Backend>(
        &mut self,
        token: T,
        x: f64,
        up: [f32; 4],
        stop: &dyn Stop,
    ) -> Result<[f32; 4], At<ConvertResizeError>> {
        let Some(ewa) = self.filter else {
            return Ok(up);
        };
        let avg = if let Some(row) = self.cache.as_ref().filter(|_| x >= 0.0) {
            self.phases.average(token, &ewa, row, x)
        } else {
            ewa.average(token, &self.source, x, self.y, stop)?
        };
        Ok(core::array::from_fn(|c| {
            ewa.theta * up[c] + (1.0 - ewa.theta) * avg[c]
        }))
    }
}

/// Fixed y coordinates, row addresses and phase for an output scanline.
struct EwaRow<'a> {
    center: f64,
    base: isize,
    bounds: [i8; 2],
    rows: [&'a [[f32; 4]]; CACHED_ROWS],
}

impl<'a> EwaRow<'a> {
    #[inline]
    fn new(ewa: &Ewa, src: &Rows<'a>, y: f64) -> Option<Self> {
        let rx = ewa.radius * ewa.sx;
        let ry = ewa.radius * ewa.sy;
        // Deep footprints and centres outside the image retain the scan.
        if y < 0.0 || rx > 7.5 || ry > 7.5 {
            return None;
        }
        let base = y as isize;
        let bounds = ellipse_axis(y, ry, base);
        let top = base + isize::from(bounds[0]);
        Some(Self {
            center: y,
            base,
            bounds,
            rows: core::array::from_fn(|i| clamped_row(src, top + i as isize)),
        })
    }
}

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

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    fn average<T: F64x4Backend>(
        &mut self,
        token: T,
        ewa: &Ewa,
        row: &EwaRow<'_>,
        x: f64,
    ) -> [f32; 4] {
        let cx = x as isize;
        let key = PhaseKey {
            fraction: [
                (x - cx as f64).to_bits(),
                (row.center - row.base as f64).to_bits(),
            ],
            x: ellipse_axis(x, ewa.radius * ewa.sx, cx),
            y: row.bounds,
        };
        let index = if let Some(hit) = self.entries.iter().position(|p| p.key == Some(key)) {
            hit
        } else {
            let index = self.next;
            self.next = (self.next + 1) % self.entries.len();
            self.entries[index].prepare(ewa, key, cx, row.base, x, row.center);
            index
        };
        self.entries[index].sample(token, row, cx)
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

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    fn sample<T: F64x4Backend>(&self, token: T, scan: &EwaRow<'_>, cx: isize) -> [f32; 4] {
        let mut acc = f64x4::zero_t(token);
        let mut tap = 0;
        for &(oy, first, count) in &self.rows[..self.row_count] {
            let row = scan.rows[(oy - scan.bounds[0]) as usize];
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
                    let x = (start_x + i as isize).clamp(0, row.len() as isize - 1) as usize;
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

#[cfg(test)]
mod tests {
    use super::lbb_corner;
    use archmage::ScalarToken;
    use magetypes::simd::generic::f32x4;

    #[test]
    fn nohalo_limit_preserves_unordered_slopes_after_overflow() {
        let token = ScalarToken::from_context();
        let zero = f32x4::zero_t(token);
        let infinity = f32x4::splat_t(token, f32::INFINITY);
        let [_, dx, dy, _] = lbb_corner(token, [[zero; 3], [infinity, zero, infinity], [zero; 3]]);
        assert!(dx.to_array().into_iter().all(f32::is_nan));
        assert_eq!(dy.to_array(), [0.0; 4]);
    }
}
