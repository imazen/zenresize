use imgref::ImgRef;
use rgb::RGBA8;
use zenresize::{resize_rgba8, resize_rgba8_to_fit};

#[test]
fn one_shot_respects_input_stride_and_fit() {
    let packed: Vec<_> = (0..24).map(|i| RGBA8::new(i * 8, i, 19, 255)).collect();
    let strided: Vec<_> = packed
        .as_chunks::<6>()
        .0
        .iter()
        .flat_map(|row| row.iter().copied().chain([RGBA8::new(255, 0, 255, 0); 3]))
        .collect();
    let original = ImgRef::new(&packed, 6, 4);
    let padded = ImgRef::new_stride(&strided, 6, 4, 9);
    let expected = resize_rgba8(original, 3, 2).unwrap();
    assert_eq!(
        resize_rgba8_to_fit(padded, 3, 3).unwrap().buf(),
        expected.buf()
    );
    let retained = resize_rgba8_to_fit(padded, 12, 8).unwrap();
    assert_eq!((retained.width(), retained.height()), (6, 4));
    assert!(resize_rgba8(padded, 0, 4).is_err());
    assert!(resize_rgba8(padded, u32::MAX, 1).is_err());
}
