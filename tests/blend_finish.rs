//! Compare the row handoff to both the transfer curve and an owned background.
use zenblend::{BlendMode, BlendPlan};
use zenresize::transfer::{Srgb, TransferCurve};
use zenresize::{
    AlphaMode, Filter, PixelFormat, PixelView, PixelViewMut, ResizeConfig, SolidBackground,
    StreamingResize,
};

#[test]
fn finish_borrowed_premultiplied_row_over_blue() {
    let srgb = PixelFormat::RGBA8_SRGB;
    let linear = PixelFormat::RGBAF32_LINEAR
        .with_alpha(AlphaMode::Premultiplied)
        .unwrap();
    let config = ResizeConfig::builder(130, 1, 65, 1)
        .format(srgb.clone())
        .linear()
        .filter(Filter::Box)
        .build();
    let src = [255, 0, 0, 128].repeat(130);
    let blue = [0, 0, 255, 255].repeat(65);
    let mut stream = StreamingResize::try_new(&config).unwrap();
    stream.push_row(&src).unwrap();
    stream.finish();
    let row = stream.next_output_row_premul_linear_f32().unwrap();
    let mut result = [0u8; 65 * 4];
    BlendPlan::new(&linear, &srgb, 65)
        .unwrap()
        .blend_to(
            PixelView::from_samples(row, 65, 1, &linear).unwrap(),
            PixelView::from_bytes(&blue, 65, 1, &srgb).unwrap(),
            PixelViewMut::from_bytes(&mut result, 65, 1, &srgb).unwrap(),
            BlendMode::SrcOver,
            None,
        )
        .unwrap();

    // Uniform red and blue let us derive the expected sRGB codes directly.
    let code = |v| (Srgb.from_linear(v) * 255.0).round() as u8;
    let expected = [code(128.0 / 255.0), 0, code(127.0 / 255.0), 255];
    assert_eq!(expected, [188, 0, 187, 255]);
    assert_eq!(result.as_slice(), expected.repeat(65));

    let bg = SolidBackground::from_srgb_u8(0, 0, 255, 255, srgb);
    let mut owned = StreamingResize::with_background(&config, bg).unwrap();
    owned.push_row(&src).unwrap();
    owned.finish();
    assert_eq!(owned.next_output_row().unwrap(), result);
}
