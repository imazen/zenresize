use how_far::Unstoppable;
use zenbench::prelude::*;
use zenpixels::{PixelFormat, PixelView, PixelViewMut, SampleLayout, SampleType, Transfer};
use zenresize::{ConvertResizeLimits, ConvertedResize, Filter, ResizeConfig};

const LIMITS: ConvertResizeLimits = ConvertResizeLimits::new(4_000_000, 64 << 20, 1_000_000_000);

fn bench_gray_alpha(suite: &mut Suite) {
    let srgb = PixelFormat::GRAYA8_SRGB;
    let linear = srgb.clone().with_transfer(Transfer::Linear).unwrap();
    for (iw, ih, ow, oh) in [(1920, 1080, 960, 540), (960, 540, 1920, 1080)] {
        suite.group(format!("{iw}x{ih}_to_{ow}x{oh}"), |group| {
            for (label, format) in [
                ("gray_alpha8", srgb.clone()),
                (
                    "gray_alpha16",
                    srgb.clone().with_layout(SampleLayout::GRAYA16).unwrap(),
                ),
                (
                    "gray_alpha_f16",
                    linear.clone().with_layout(SampleLayout::GRAYAF16).unwrap(),
                ),
                (
                    "gray_alpha_f32",
                    linear.clone().with_layout(SampleLayout::GRAYAF32).unwrap(),
                ),
            ] {
                let mut config = ResizeConfig::builder(iw, ih, ow, oh)
                    .filter(Filter::Lanczos)
                    .build();
                config.input = format.clone();
                config.output = format;
                let sample = config.input.layout().sample();
                let bpp = config.input.layout().bytes_per_pixel();
                let in_len = (iw * ih) as usize * bpp;
                let out_len = (ow * oh) as usize * bpp;
                let mut input = vec![0u32; in_len.div_ceil(4)];
                let mut output = vec![0u32; out_len.div_ceil(4)];
                let mut state = 0x3120_281c_u32;
                for dst in bytemuck::cast_slice_mut::<_, u8>(&mut input)[..in_len]
                    .chunks_exact_mut(bpp / 2)
                {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    match sample {
                        SampleType::U8 => dst[0] = state as u8,
                        SampleType::U16 => dst.copy_from_slice(&(state as u16).to_ne_bytes()),
                        SampleType::F16 => {
                            dst.copy_from_slice(&(0x1000 + state as u16 % 0x2c01).to_ne_bytes())
                        }
                        SampleType::F32 => dst.copy_from_slice(
                            &((state & 65535) as f32 * (1.0 / 65535.0)).to_ne_bytes(),
                        ),
                        _ => unreachable!(),
                    }
                }
                let mut resizer = ConvertedResize::try_new(&config, LIMITS).unwrap();
                group.bench(label, move |bench| {
                    bench.iter(|| {
                        let source = PixelView::from_bytes(
                            &bytemuck::cast_slice(&input)[..in_len],
                            iw,
                            ih,
                            &config.input,
                        )
                        .unwrap();
                        let dest = PixelViewMut::from_bytes(
                            &mut bytemuck::cast_slice_mut(&mut output)[..out_len],
                            ow,
                            oh,
                            &config.output,
                        )
                        .unwrap();
                        resizer.resize_into(source, dest, &Unstoppable).unwrap();
                        std::hint::black_box(&output);
                    });
                });
            }
        });
    }
}

zenbench::main!(bench_gray_alpha);
