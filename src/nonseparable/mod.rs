//! Bounded color conversion and row caching for the non-separable samplers.

mod kernels;
mod sigmoid;

use alloc::vec::Vec;

use how_far::Stop;
use whereat::{At, at};
use zenpixels::{PixelView, PixelViewMut};
use zenpixels_convert::{Accelerators, RowPlan};

use crate::ResizeConfig;
use crate::convert::{
    ConvertResizeError, ConvertResizeLimits, check_stop, conversion_policy, convert_strips,
    working_format,
};

use kernels::{Ewa, EwaPhases, NoHaloGrid, Sigmoid, SigmoidMemo};

/// A halo-suppressing two-dimensional sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NonSeparableFilter {
    /// Nohalo subdivision with locally bounded bicubic reconstruction and tent EWA.
    NoHalo,
    /// Sigmoidized Mitchell reconstruction with Keys-cubic EWA.
    LoHalo,
}

struct Sampling {
    filter: NonSeparableFilter,
    scale_x: f64,
    scale_y: f64,
    radius_y: f64,
    ewa: Option<Ewa>,
    sigmoid: Sigmoid,
    bounded_srgb: bool,
    doubled_xy: bool,
}

#[derive(Clone, Copy)]
struct Rows<'a> {
    pixels: &'a [[f32; 4]],
    width: usize,
    height: usize,
    capacity: usize,
}

/// A reusable two-dimensional resizer with a bounded decoded-row cache.
///
/// Input and output use strided zenpixels views. The resizer decodes only rows
/// that enter the sampling footprint and immediately encodes each output row.
/// LoHalo maintains a second cache of the same height for sigmoidized values.
pub struct NonSeparableResize {
    config: ResizeConfig,
    sampling: Sampling,
    input: RowPlan,
    output: RowPlan,
    cache: Vec<[f32; 4]>,
    sigmoid: Option<Vec<[f32; 4]>>,
    row: Vec<[f32; 4]>,
    nohalo_grid: Option<NoHaloGrid>,
    capacity: usize,
    estimated_bytes: u64,
}

impl NonSeparableResize {
    /// Prepare the sampler before allocating with the supplied resource limits.
    ///
    /// Uses premultiplied RGBA with clamp-to-edge boundaries and the config's
    /// linear-light preference. The selected 2D sampler defines its own kernel.
    /// Crop, padding, separable kernel overrides and post-processing are unavailable.
    pub fn try_new(
        config: &ResizeConfig,
        filter: NonSeparableFilter,
        limits: ConvertResizeLimits,
    ) -> Result<Self, At<ConvertResizeError>> {
        let [iw, ih, ow, oh] = [
            config.in_width,
            config.in_height,
            config.out_width,
            config.out_height,
        ];
        if [iw, ih, ow, oh]
            .into_iter()
            .any(|n| n == 0 || u64::from(n) > isize::MAX as u64 / 4)
            || config.source_region.is_some()
            || config.padding.is_some()
            || config.up_filter.is_some()
            || config.kernel_width_scale.is_some()
            || !matches!(config.lobe_ratio, crate::LobeRatio::Natural)
            || config.post_sharpen != 0.0
            || config.post_blur_sigma != 0.0
        {
            return Err(at!(ConvertResizeError::Config));
        }
        let input_pixels = u64::from(iw) * u64::from(ih);
        let output_pixels = u64::from(ow) * u64::from(oh);
        if input_pixels.max(output_pixels) > limits.max_pixels
            || config
                .max_output_pixels
                .is_some_and(|max| output_pixels > max)
        {
            return Err(at!(ConvertResizeError::Limit));
        }
        let scale_x = f64::from(iw) / f64::from(ow);
        let scale_y = f64::from(ih) / f64::from(oh);
        let support = match filter {
            NonSeparableFilter::NoHalo => 1.0,
            NonSeparableFilter::LoHalo => 2.0,
        };
        let radius_y = (support * scale_y.max(1.0)).max(3.0);
        let capacity = ((libm::ceil(2.0 * radius_y) as u64 + 3).min(u64::from(ih))) as usize;
        let kernel_work = if scale_x > 1.0 || scale_y > 1.0 {
            (libm::ceil(2.0 * support * scale_x.max(1.0)) as u128 + 2)
                * (libm::ceil(2.0 * support * scale_y.max(1.0)) as u128 + 2)
        } else {
            0
        };
        // The 4×4 fine-grid stencil can read 180 source pixels while
        // subdividing. Reserve space for its corner computations as well.
        let stencil_work = match filter {
            NonSeparableFilter::NoHalo => 256,
            NonSeparableFilter::LoHalo => 16,
        };
        let work = u128::from(output_pixels) * (kernel_work + stencil_work) * 4;
        let cache_pixels = (iw as usize)
            .checked_mul(capacity)
            .ok_or(at!(ConvertResizeError::Limit))?;
        let cache_copies = if filter == NonSeparableFilter::LoHalo {
            2
        } else {
            1
        };
        let mut bytes = (cache_pixels as u128 * cache_copies + u128::from(ow)) * 16
            + 16 * 1024
            + core::mem::size_of::<EwaPhases>() as u128
            + core::mem::size_of::<SigmoidMemo>() as u128;
        if work > u128::from(limits.max_tap_samples)
            || bytes > u128::from(limits.max_working_bytes)
            || bytes > isize::MAX as u128
        {
            return Err(at!(ConvertResizeError::Limit));
        }

        let nohalo_grid =
            if filter == NonSeparableFilter::NoHalo && scale_x <= 0.5 && scale_y <= 0.5 {
                let (first, columns) = NoHaloGrid::span(scale_x, ow);
                let grid_bytes = NoHaloGrid::bytes(columns);
                let byte_limit = u128::from(limits.max_working_bytes).min(isize::MAX as u128);
                if bytes + grid_bytes <= byte_limit {
                    bytes += grid_bytes;
                    Some(NoHaloGrid::new(first, columns)?)
                } else {
                    None
                }
            } else {
                None
            };

        let working = working_format(&config.output, config.linear)?;
        let policy = conversion_policy().with_accelerators(
            Accelerators::LAYOUT
                .with_strip_simd()
                .with_srgb()
                .with_f16(),
        );
        let input = RowPlan::build(&config.input, &working, &policy, None)
            .map_err(|why| at!(ConvertResizeError::Conversion).at_data(|| why))?;
        let output = RowPlan::build(&working, &config.output, &policy, None)
            .map_err(|why| at!(ConvertResizeError::Conversion).at_data(|| why))?;
        let alloc = |pixels| {
            bytemuck::allocation::try_zeroed_vec(pixels)
                .map_err(|_| at!(ConvertResizeError::Allocation))
        };
        Ok(Self {
            config: config.clone(),
            sampling: Sampling {
                filter,
                scale_x,
                scale_y,
                radius_y,
                ewa: Ewa::new(scale_x, scale_y, filter),
                sigmoid: Sigmoid::new(),
                doubled_xy: scale_x == 0.5 && scale_y == 0.5 && ow.max(oh) <= 1 << 23,
                bounded_srgb: config.input == zenpixels::PixelFormat::RGBA8_SRGB
                    && config.output == zenpixels::PixelFormat::RGBA8_SRGB,
            },
            input,
            output,
            cache: alloc(cache_pixels)?,
            sigmoid: if cache_copies == 2 {
                Some(alloc(cache_pixels)?)
            } else {
                None
            },
            row: alloc(ow as usize)?,
            nohalo_grid,
            capacity,
            estimated_bytes: bytes as u64,
        })
    }

    /// Budgeted working bytes, excluding the caller's views.
    pub const fn estimated_working_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    /// Read and write the supplied views in storage order.
    ///
    /// Views must match the configured descriptors and carry the same
    /// orientation. Row padding is preserved. On error, discard partial output.
    pub fn resize_into(
        &mut self,
        source: PixelView<'_>,
        mut dest: PixelViewMut<'_>,
        stop: &dyn Stop,
    ) -> Result<(), At<ConvertResizeError>> {
        if source.size() != (self.config.in_width, self.config.in_height)
            || dest.size() != (self.config.out_width, self.config.out_height)
            || source.format() != &self.config.input
            || dest.format() != &self.config.output
            || source.orientation() != dest.orientation()
        {
            return Err(at!(ConvertResizeError::Views));
        }

        let mut next = 0;
        let mut phases = EwaPhases::new();
        if let Some(grid) = &mut self.nohalo_grid {
            grid.reset();
        }
        let mut sigmoid_memo = SigmoidMemo::new();
        for oy in 0..dest.height() {
            check_stop(stop)?;
            let y = (f64::from(oy) + 0.5) * self.sampling.scale_y - 0.5;
            let first = libm::floor(y - self.sampling.radius_y).max(0.0) as u32;
            let last = (libm::ceil(y + self.sampling.radius_y) as u32).min(source.height() - 1);
            for iy in next.max(first)..=last {
                self.read_row(&source, iy, &mut sigmoid_memo, stop)?;
            }
            next = last + 1;
            let rows = Rows {
                pixels: &self.cache,
                width: source.width() as usize,
                height: source.height() as usize,
                capacity: self.capacity,
            };
            let sigmoid = Rows {
                pixels: self.sigmoid.as_deref().unwrap_or(rows.pixels),
                ..rows
            };
            kernels::render(
                &self.sampling,
                kernels::RowSources {
                    linear: rows,
                    sigmoid,
                },
                y,
                &mut self.row,
                kernels::RowCaches {
                    phases: &mut phases,
                    nohalo: self.nohalo_grid.as_mut(),
                },
                stop,
            )?;
            convert_strips(
                &self.output,
                bytemuck::cast_slice(&self.row),
                dest.row_mut(oy),
                16,
                self.config.output.layout().bytes_per_pixel(),
                stop,
            )?;
        }
        Ok(())
    }

    fn read_row(
        &mut self,
        source: &PixelView<'_>,
        y: u32,
        memo: &mut SigmoidMemo,
        stop: &dyn Stop,
    ) -> Result<(), At<ConvertResizeError>> {
        let width = source.width() as usize;
        let offset = y as usize % self.capacity * width;
        let row = &mut self.cache[offset..offset + width];
        convert_strips(
            &self.input,
            source.row(y),
            bytemuck::cast_slice_mut(row),
            self.config.input.layout().bytes_per_pixel(),
            16,
            stop,
        )?;
        for chunk in row.chunks_mut(1024) {
            check_stop(stop)?;
            for pixel in chunk {
                for value in pixel {
                    if !value.is_finite() {
                        *value = 0.0;
                    }
                }
            }
        }
        if let Some(sigmoid) = &mut self.sigmoid {
            let output = &mut sigmoid[offset..offset + width];
            for (src, dest) in row.chunks(1024).zip(output.chunks_mut(1024)) {
                check_stop(stop)?;
                for (&[r, g, b, a], dest) in src.iter().zip(dest) {
                    *dest = [
                        memo.inverse(&self.sampling.sigmoid, r),
                        memo.inverse(&self.sampling.sigmoid, g),
                        memo.inverse(&self.sampling.sigmoid, b),
                        a,
                    ];
                }
            }
        }
        Ok(())
    }
}
