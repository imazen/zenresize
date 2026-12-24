use zenbench::prelude::*;
use zenresize::{Filter, PixelFormat, ResizeConfig, Resizer, StreamingResize};

fn bench_rgb(suite: &mut Suite) {
    for (in_w, in_h, out_w, out_h) in [
        (320, 240, 160, 120),
        (321, 241, 161, 121),
        (1920, 1080, 960, 540),
        (3840, 2160, 1024, 576),
        (3840, 2160, 960, 540),
        (3840, 2160, 1920, 1080),
        (960, 540, 1920, 1080),
        (1920, 1080, 3840, 2160),
    ] {
        suite.group(format!("{in_w}x{in_h}_to_{out_w}x{out_h}"), |group| {
            for (label, format, channels) in [
                ("rgb8", PixelFormat::RGB8_SRGB, 3),
                ("rgba8", PixelFormat::RGBA8_SRGB, 4),
            ] {
                let config = ResizeConfig::builder(in_w, in_h, out_w, out_h)
                    .format(format)
                    .filter(Filter::Lanczos)
                    .srgb()
                    .build();
                let stride = in_w as usize * channels;
                let input: Vec<u8> = (0..stride * in_h as usize)
                    .map(|i| {
                        if channels == 4 && i % 4 == 3 {
                            255
                        } else {
                            (i ^ (i >> 5)) as u8
                        }
                    })
                    .collect();

                let fullframe_input = input.clone();
                let mut resizer = Resizer::new(&config);
                let mut output = vec![0; out_w as usize * out_h as usize * channels];
                group.bench(format!("fullframe_{label}"), move |bench| {
                    bench.iter(|| {
                        resizer.resize_u8_into(std::hint::black_box(&fullframe_input), &mut output);
                        std::hint::black_box(&output);
                    })
                });

                let mut resizer = StreamingResize::new(&config);
                let mut output_row = vec![0; resizer.output_row_len()];
                group.bench(format!("stream_{label}"), move |bench| {
                    bench.iter(|| {
                        resizer.reset();
                        for row in std::hint::black_box(&input).chunks_exact(stride) {
                            resizer.push_row(row).unwrap();
                            while resizer.next_output_row_into(&mut output_row) {
                                std::hint::black_box(&output_row);
                            }
                        }
                        resizer.finish();
                        while resizer.next_output_row_into(&mut output_row) {
                            std::hint::black_box(&output_row);
                        }
                    })
                });
            }
        });
    }
}

zenbench::main!(bench_rgb);
