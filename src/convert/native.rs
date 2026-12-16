//! Typed streaming endpoints and layout-only output reordering.

use alloc::vec::Vec;

use how_far::Stop;
use whereat::{At, at};
use zenpixels::{AlphaMode, ChannelOrder, PixelFormat, SampleLayout, SampleType, Transfer};
use zenpixels_convert::{Accelerators, RowPlan};

use super::{ConvertResizeError, conversion_policy, convert_strips};
use crate::{ResizeConfig, StreamingResize, pixel, simd};

pub(super) struct NativeRows {
    input: SampleType,
    output: SampleType,
    output_plan: Option<RowPlan>,
    exact_u8: bool,
    scratch: Vec<u32>,
}

impl NativeRows {
    pub(super) fn configuration(config: &ResizeConfig) -> Option<(PixelFormat, PixelFormat)> {
        let input = config.input.layout();
        let output = config.output.layout();
        use ChannelOrder::{Bgr, Bgra, Bgrx, Rgb, Rgba, Rgbx};
        let same_channels = input.order() == output.order()
            || matches!(
                (input.order(), output.order()),
                (Rgb, Bgr) | (Bgr, Rgb) | (Rgba, Bgra) | (Bgra, Rgba) | (Rgbx, Bgrx) | (Bgrx, Rgbx)
            );
        let same_color = config.input.color() == config.output.color();
        let native_transfer_change = config.input.alpha() != AlphaMode::Premultiplied
            && matches!(
                config.input.transfer(),
                Some(Transfer::Linear | Transfer::Srgb)
            )
            && matches!(
                config.output.transfer(),
                Some(Transfer::Linear | Transfer::Srgb)
            )
            && config
                .input
                .clone()
                .with_transfer(config.output.transfer()?)
                .is_ok_and(|format| format.color() == config.output.color());
        if !same_channels
            || !input.packing().is_full()
            || !output.packing().is_full()
            || !(same_color || native_transfer_change)
            || (input.order() == ChannelOrder::GrayAlpha
                && [&config.input, &config.output].into_iter().any(|format| {
                    !matches!(format.transfer(), Some(Transfer::Linear | Transfer::Srgb))
                        || (format.transfer() == Some(Transfer::Srgb)
                            && format.alpha() == AlphaMode::Premultiplied)
                }))
        {
            return None;
        }
        let native_format = |format: &PixelFormat| {
            let layout = format.layout();
            match layout.sample() {
                SampleType::U8 | SampleType::U16 => Some(format.clone()),
                SampleType::F32 if pixel::format_transfer(format) == Transfer::Linear => {
                    Some(format.clone())
                }
                SampleType::F16 if pixel::format_transfer(format) == Transfer::Linear => format
                    .clone()
                    .with_layout(SampleLayout::new(SampleType::F32, layout.order()))
                    .ok(),
                _ => None,
            }
        };
        let source = native_format(&config.input)?;
        let dest = native_format(&config.output)?;
        let dest_layout = SampleLayout::new(dest.layout().sample(), input.order());
        Some((source, dest.with_layout(dest_layout).ok()?))
    }

    pub(super) fn new(config: &ResizeConfig) -> Result<Self, At<ConvertResizeError>> {
        let input = config.input.layout();
        let output = config.output.layout();
        let output_plan =
            if input.order() != output.order() || config.output.alpha() == AlphaMode::Opaque {
                let filtered_layout = SampleLayout::new(output.sample(), input.order());
                let filtered = config
                    .output
                    .clone()
                    .with_layout(filtered_layout)
                    .map_err(|why| at!(ConvertResizeError::Config).at_data(|| why))?;
                let policy = conversion_policy().with_accelerators(Accelerators::LAYOUT);
                let plan = RowPlan::build(&filtered, &config.output, &policy, None)
                    .map_err(|why| at!(ConvertResizeError::Conversion).at_data(|| why))?;
                Some(plan)
            } else {
                None
            };
        let scratch = if output.sample() != SampleType::U8 && output_plan.is_some() {
            let bytes = config.out_width as usize * output.bytes_per_pixel();
            bytemuck::allocation::try_zeroed_vec(bytes.div_ceil(4))
                .map_err(|_| at!(ConvertResizeError::Allocation))?
        } else {
            Vec::new()
        };
        Ok(Self {
            input: input.sample(),
            output: output.sample(),
            output_plan,
            exact_u8: input.order() == ChannelOrder::GrayAlpha
                || input.sample() != SampleType::U8
                || config.input.transfer() != config.output.transfer(),
            scratch,
        })
    }

    pub(super) fn push(
        &mut self,
        stream: &mut StreamingResize,
        row: &[u8],
    ) -> Result<(), At<ConvertResizeError>> {
        fn samples<T: bytemuck::Pod>(row: &[u8]) -> Result<&[T], At<ConvertResizeError>> {
            bytemuck::try_cast_slice(row).map_err(|_| at!(ConvertResizeError::Views))
        }

        match self.input {
            SampleType::U8 => stream.push_row(row),
            SampleType::U16 => stream.push_row_u16(samples(row)?),
            SampleType::F16 => stream.push_row_native_f16(samples(row)?),
            SampleType::F32 => stream.push_row_f32(samples(row)?),
            _ => unreachable!("native input sample was validated"),
        }
        .map_err(|why| at!(ConvertResizeError::Stream).at_data(|| why))
    }

    pub(super) fn drain(
        &mut self,
        stream: &mut StreamingResize,
        dst: &mut [u8],
        pixel_bytes: usize,
        stop: &dyn Stop,
    ) -> Result<bool, At<ConvertResizeError>> {
        if self.output == SampleType::U8 {
            if let Some(plan) = &self.output_plan {
                let Some(row) = self.next_u8(stream) else {
                    return Ok(false);
                };
                convert_strips(plan, row, dst, pixel_bytes, pixel_bytes, stop)?;
                return Ok(true);
            }
            if self.exact_u8 {
                let Some(row) = stream.next_native_u8() else {
                    return Ok(false);
                };
                dst.copy_from_slice(row);
                return Ok(true);
            }
            return Ok(stream.next_output_row_into(dst));
        }

        let tf = stream.native_output_transfer();
        let Some(row) = stream.next_native_float_row() else {
            return Ok(false);
        };
        let len = dst.len();
        let use_scratch = self.output_plan.is_some();
        let bytes = if use_scratch {
            &mut bytemuck::cast_slice_mut(&mut self.scratch)[..len]
        } else {
            &mut *dst
        };
        match self.output {
            SampleType::U16 => {
                let pixels = bytemuck::cast_slice_mut(bytes);
                stream.encode_native_u16(tf, pixels);
            }
            SampleType::F16 => simd::f32_to_f16_row(row, bytemuck::cast_slice_mut(bytes)),
            SampleType::F32 => bytes.copy_from_slice(bytemuck::cast_slice(row)),
            _ => unreachable!("native output sample was validated"),
        }
        if use_scratch {
            let bytes = &bytemuck::cast_slice(&self.scratch)[..len];
            if let Some(plan) = &self.output_plan {
                convert_strips(plan, bytes, dst, pixel_bytes, pixel_bytes, stop)?;
            } else {
                dst.copy_from_slice(bytes);
            }
        }
        Ok(true)
    }
    fn next_u8<'a>(&self, stream: &'a mut StreamingResize) -> Option<&'a [u8]> {
        if self.exact_u8 {
            stream.next_native_u8()
        } else {
            stream.next_output_row()
        }
    }
}
