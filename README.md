# <img src="https://raw.githubusercontent.com/imazen/zenresize/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenresize

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/zenresize?style=flat-square)](https://crates.io/crates/zenresize)
[![lib.rs](https://img.shields.io/badge/lib.rs-zenresize-1d4ed8?style=flat-square)](https://lib.rs/crates/zenresize)
[![docs.rs](https://img.shields.io/docsrs/zenresize/latest/zenresize/?style=flat-square)](https://docs.rs/zenresize/latest/zenresize/)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b?style=flat-square)](https://github.com/imazen/zenresize/blob/main/Cargo.toml)
[![fuzzing](https://img.shields.io/badge/fuzzing-continuous-0f766e?style=flat-square)](#license--support)
[![crates.io downloads](https://img.shields.io/crates/d/zenresize?style=flat-square)](https://crates.io/crates/zenresize)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenresize-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenresize-light.svg">
    <img alt="Imazen-Supported zenresize spec plate" src="https://www.imazen.io/badges/zenresize.svg">
  </picture>
</a>

Pure safe-Rust image resampling with crop, resize, compositing, EXIF orientation, and canvas padding in full-frame [`zenpixels`](https://crates.io/crates/zenpixels) carrier mode or row-at-a-time streaming mode.

## Quick start

```toml
[dependencies]
zenresize = "0.5"
```

`zenresize` speaks [`zenpixels`](https://crates.io/crates/zenpixels) (`PixelBuf`, `PixelView`, `PixelViewMut`, `PixelFormat`, `Orientation`) directly — no raw byte-length math, no separate `imgref`/`rgb` glue, and `HdrMetadata`, `ColorOrigin`, and `Orientation` travel with the buffer automatically:

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};

let src = PixelBuf::new(1024, 768, PixelFormat::RGBA8_SRGB)?;

// One-shot aspect-preserving resize (FitMode::Within — never upscales):
let thumb: PixelBuf = zenresize::resize_to_fit(src.as_view(), 512, 512, Filter::Lanczos, None)?;
assert_eq!(thumb.size(), (512, 384));

// Reusable resizer (amortizes weight tables across images, supports crop/pad/orient/composite):
let config = ResizeConfig::from_view(&src.as_view(), 512, 384)
    .filter(Filter::Lanczos)
    .build();
let mut resizer = Resizer::try_new(&config)?;
let dst: PixelBuf = resizer.resize(src.as_view(), None)?;
assert_eq!(dst.size(), (512, 384));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Cooperative cancellation and progress

Pass `None` as the last argument to skip progress reporting. Pass `Some(&pulse)` to report work and check for cancellation through [how-far](https://crates.io/crates/how-far). The target check interval is 20 ms. Use `StopOnly::borrowed` to adapt an existing stop token.

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, StopOnly, Unstoppable};

let src = PixelBuf::new(512, 512, PixelFormat::RGBA8_SRGB)?;
let stop = StopOnly::borrowed(&Unstoppable);
let dst = zenresize::resize(src.as_view(), 256, 256, Filter::Lanczos, Some(&stop))?;
assert_eq!(dst.size(), (256, 256));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Optional pixel conversion (`convert` feature)

Enable `convert` to resize between supported `zenpixels` formats — including `f16` (`RGBAF16_LINEAR`, `GRAYAF16_LINEAR`), narrow-range video, channel swizzles (`BGRA8 -> RGBA16`), and cross-gamut routes (`DisplayP3 -> sRGB`) — with pre-allocation memory/pixel/tap budgets and the same `Option<&dyn Pulse>` cancellation/progress contract:

```toml
[dependencies]
zenresize = { version = "0.5", features = ["convert"] }
```

```rust
use zenresize::{
    ConvertResizeLimits, ConvertedResize, Filter, PixelBuf, PixelFormat, ResizeConfig,
};

let src = PixelBuf::new(1920, 1080, PixelFormat::RGBA8_DISPLAY_P3)?;
let config = ResizeConfig::from_view(&src.as_view(), 960, 540)
    .filter(Filter::Lanczos)
    .output(PixelFormat::RGBA8_SRGB)
    .build();

let limits = ConvertResizeLimits::new(120_000_000, 64 << 20, 1_000_000_000);
let mut plan = ConvertedResize::try_new(&config, limits)?;
let dst: PixelBuf = plan.resize(src.as_view(), None)?;
assert_eq!(dst.size(), (960, 540));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Compatible 1-, 2-, 3-, and 4-channel `u8`/`u16` and linear `f16`/`f32` layouts stay on the native streaming kernels (with output-only channel swizzling when red/blue order differs). Cross-gamut and other format conversions run through premultiplied linear RGBA `f32` in bounded strips of at most 1,024 pixels. Use `plan.resize_into(src.as_view(), dst.as_view_mut(), Some(&pulse))?` to write directly into a caller-owned strided or multi-band view, and `plan.estimated_working_bytes()` for per-request admission.


## Optional NoHalo and LoHalo resampling

Enable `nonseparable` and construct `NonSeparableResize` with a `ResizeConfig`, `NonSeparableFilter::NoHalo` or `NonSeparableFilter::LoHalo`, and `ConvertResizeLimits`. The same zenpixels view conversion supports 8-bit and 16-bit integer samples, binary16, and f32. The plan filters in premultiplied linear light by default. Use `.srgb()` to select an sRGB working transfer.

The source is read through its caller-owned view. The sampler caches only the rows that can enter the current 2D footprint, and LoHalo caches a second set of sigmoidized rows. Peak working storage depends on input width and vertical footprint rather than the output image area. The plan estimates bytes and bounds work before allocation. It polls cancellation during conversion, output sampling, and large elliptical footprints.

The edge policy is clamp. The API uses the selected 2D filter's footprint and accepts no separable kernel overrides, crop, padding, or post-processing. The pyramid-free elliptical footprint can differ from GEGL on large reductions. Checked reference cases use [GEGL scale-size](https://www.gegl.org/operations/gegl-scale-size.html).

## Errors

All carrier APIs are fallible and return `whereat::At<E>` (re-exported as `zenresize::At`) carrying the source location for structured server logs:

- `zenresize::resize`, `zenresize::resize_to_fit`, `Resizer::resize`, and `Resizer::resize_into` return `Result<_, At<ResizeError>>` (`Config`, `ViewMismatch`, `Buffer`, `Composite`, `Stream`, `Stopped`).
- `Resizer::try_new`, `StreamingResize::try_new`, and `StreamingResize::try_with_batch_hint` return `Result<Self, At<ConfigError>>`.
- `StreamingResize::push_row*` returns `Result<(), At<StreamingError>>` (`InputTooShort`, `RingBufferOverflow`, `AlreadyFinished`).
- `with_background` returns `Result<Self, At<CompositeError>>` (`PremultipliedInput`).
- `ConvertedResize` returns `Result<_, At<ConvertResizeError>>` (`Views`, `Config`, `Limit`, `Allocation`, `Conversion`, `Stream`, `Stopped`).

```rust
use zenresize::{ResizeConfig, StreamingError, StreamingResize};

let config = ResizeConfig::builder(2, 1, 1, 1).build();
let mut stream = StreamingResize::try_new(&config)?;
let row = &[0u8; 8];

match stream.push_row(row) {
    Ok(()) => {}
    Err(e) => {
        match e.error() {
            StreamingError::InputTooShort      => { /* row shorter than input_row_len() */ }
            StreamingError::RingBufferOverflow => { /* output drained out of order */ }
            StreamingError::AlreadyFinished    => { /* push_row after finish() */ }
            _ => {}
        }
        eprintln!("resize row failed: {e:?}");
    }
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

`ResizeConfig::validate` caps output at **120 MP** by default (`max_output_pixels`, `Some(120_000_000)` — large enough for 108 MP phone photos) and rejects zero/NaN/∞/out-of-range configs, before processing. Budget source dimensions and working memory separately. Lift or tighten the cap via `ResizeConfigBuilder::max_output_pixels`.

## Operations

All operations work in both `Resizer` and `StreamingResize`. Crop and padding also work without resizing by setting output dimensions equal to crop/content dimensions.

| Operation | What it does | Builder / method |
|-----------|-------------|------------------|
| **Resize** | Resample to new dimensions with a choice of 33 filters | `.filter(Filter::Lanczos)` |
| **Fit** | Aspect-preserving resize to a target box | `.fit(FitMode::Fit, max_w, max_h)` |
| **Crop** | Extract a rectangular region from the input | `.crop(x, y, w, h)` |
| **Pad** | Add solid-color border around the output | `.padding(4, 8, 4, 8)` |
| **Orient** | Apply EXIF orientation (rotate/flip) in 1×-RAM | `.with_orientation(src.orientation())` |
| **Composite** | Source-over or another of 32 modes onto a background | `with_background(&config, bg)` |
| **Mask** | Shape foreground alpha (rounded rect, gradients) | `.with_mask(mask)` |

The pipeline order is always: **crop** (input side) -> **resize** -> **mask** -> **composite** -> **pad** -> **orient** (output side).

Use the [resizing guide](https://github.com/imazen/zenresize/blob/main/docs/usage.md) for reusable buffers, filter selection, crop and fit, EXIF rotation, padding and supported pixel formats. The default Robidoux filter works in linear light.

## StreamingResize

Push input rows one at a time and pull output rows as they become available. The floating-point path filters vertically first. The integer paths filter horizontally before caching rows.

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, StreamingResize};

let src = PixelBuf::new(1000, 800, PixelFormat::RGBA8_SRGB)?;
let config = ResizeConfig::from_view(&src.as_view(), 500, 400)
    .filter(Filter::Lanczos)
    .build();

let mut stream = StreamingResize::try_new(&config)?;
let mut dst = PixelBuf::new(500, 400, PixelFormat::RGBA8_SRGB)?;
let mut out_y = 0u32;

for y in 0..src.height() {
    stream.push_row(src.row(y))?;
    while out_y < dst.height() && stream.next_output_row_into(dst.row_mut(out_y)) {
        out_y += 1;
    }
}
stream.finish();
while out_y < dst.height() && stream.next_output_row_into(dst.row_mut(out_y)) {
    out_y += 1;
}

assert!(stream.is_complete());
assert_eq!(out_y, 400);
# Ok::<(), Box<dyn std::error::Error>>(())
```

For `u16` and `f32` streaming, borrow typed sample slices straight off `PixelView` / `PixelBuf` with `src.row_samples::<u16>(y)?` / `src.row_samples::<f32>(y)?` and drain with `next_output_row_u16_into` / `next_output_row_f32_into` (or `push_row_f32_with` to fill the internal buffer directly without a copy).

## Compositing & Masking

Resize foreground images onto a background in a single pass. Compositing happens in premultiplied linear `f32` space between the vertical filter and unpremultiply — no extra buffer copy. Masks are applied between resize and compositing, so rounded corners over a white background produce clean white corners.

```rust
use zenresize::{
    BlendMode, Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer, RoundedRectMask,
    SolidBackground,
};

let src = PixelBuf::new(800, 600, PixelFormat::RGBA8_SRGB)?;
let config = ResizeConfig::from_view(&src.as_view(), 400, 300)
    .filter(Filter::Lanczos)
    .build();

let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
let mask = RoundedRectMask::uniform(400, 300, 20.0);

let mut resizer = Resizer::with_background(&config, bg)?
    .with_blend_mode(BlendMode::SrcOver) // default, 32 modes available
    .with_mask(mask);

let composited: PixelBuf = resizer.resize(src.as_view(), None)?;
assert_eq!(composited.size(), (400, 300));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Background types: `SolidBackground` (constant color), `SliceBackground` (borrow a buffer), `StreamedBackground` (push rows), or implement the `Background` trait yourself. `NoBackground` (the default) eliminates all composite code at compile time. Mask types re-exported from [zenblend](https://crates.io/crates/zenblend): `RoundedRectMask`, `LinearGradientMask`, `RadialGradientMask`, or implement `MaskSource`. Both `Resizer` and `StreamingResize` support `with_background`, `with_blend_mode`, and `with_mask`.

### Finish a borrowed resize row

For a separate overlay or background, add `zenblend = "0.2"`. The plan accepts a borrowed premultiplied row and writes sRGB bytes directly to the destination. Prepare it once for all rows.

```rust
use zenblend::{AlphaMode, BlendMode, BlendPlan, PixelView, PixelViewMut};
use zenresize::{Filter, PixelFormat, ResizeConfig, StreamingResize};

let linear = PixelFormat::RGBAF32_LINEAR.with_alpha(AlphaMode::Premultiplied)?;
let srgb = PixelFormat::RGBA8_SRGB;
let plan = BlendPlan::new(&linear, &srgb, 1)?;
let config = ResizeConfig::builder(2, 1, 1, 1)
    .format(srgb.clone()).linear().filter(Filter::Box).build();
let mut stream = StreamingResize::try_new(&config)?;
stream.push_row(&[255, 0, 0, 128, 255, 0, 0, 128])?;
stream.finish();
let row = stream.next_output_row_premul_linear_f32().unwrap();
let mut output = [0; 4];
plan.blend_to(
    PixelView::from_samples(row, 1, 1, &linear)?,
    PixelView::from_bytes(&[0, 0, 255, 255], 1, 1, &srgb)?,
    PixelViewMut::from_bytes(&mut output, 1, 1, &srgb)?,
    BlendMode::SrcOver, None,
)?;
assert_eq!(output, [188, 0, 187, 255]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `std` | yes | Enables the std library. Disable for `no_std` + `alloc`. |
| `convert` | no | Enables `ConvertedResize`, `ConvertResizeLimits`, and `ConvertResizeError` for bounded-strip `zenpixels` view conversion (including `f16` and cross-gamut routes) with pre-allocation budgets. |
| `avx512` | no | Native AVX-512 V-filter and RGB8 downscale kernels (x86-64 only). |
| `pretty-safe` | no | Replaces bounds-checked indexing with `get_unchecked` in SIMD kernels where bounds are proven by prior guards. Introduces `unsafe`; the default build forbids unsafe code. |
| `bench-simd-competitors` | no | Enables SIMD on pic-scale for the benchmark comparison (off by default, so pic-scale runs scalar-only). |

<!-- crates.io:skip-start -->
See the [benchmark guide](https://github.com/imazen/zenresize/blob/main/benchmarks/README.md) for reproducible paired comparisons.
<!-- crates.io:skip-end -->

## Threading

`zenresize` is single-threaded per call by design — it computes one resize on the calling
thread, leaving parallelism to the caller (resize N images across a thread pool, or run
the streaming API inside a pipeline stage).

## Limitations

- Native `Resizer` / `StreamingResize` accept `u8`, `u16`, and `f32` directly; enable `feature = "convert"` (`ConvertedResize`) for linear `f16` (`RGBAF16_LINEAR`, `GRAYAF16_LINEAR`) or cross-gamut / narrow-range / channel-swizzle routes
- Native resizer requires full signal range (narrow/video range requires `convert` or prior expansion)
- Premultiplied input is incompatible with compositing (unpremultiply first, or the pipeline returns `CompositeError::PremultipliedInput`)
- Oklab, external ICC CMS transforms, and display-referred HLG (`HlgMode::Display(_)`) are not supported directly (convert to a parametric working space first)

## License & Support

Dual-licensed: [AGPL-3.0](https://github.com/imazen/zenresize/blob/main/LICENSE-AGPL3) or [commercial](https://github.com/imazen/zenresize/blob/main/LICENSE-COMMERCIAL).

I've maintained and developed open-source image server software — and the 40+
library ecosystem it depends on — full-time since 2011. Fifteen years of
continual maintenance, backwards compatibility, support, and the (very rare)
security patch. That kind of stability requires sustainable funding, and
dual-licensing is how we make it work without venture capital or rug-pulls.
Support sustainable and secure software; swap patch tuesday for patch leap-year.

[Our open-source products](https://www.imazen.io/open-source)

**Your options:**

- **Startup license** — $1 if your company has under $1M revenue and fewer
  than 5 employees. [Get a key →](https://www.imazen.io/pricing)
- **Commercial subscription** — Governed by the Imazen Site-wide Subscription
  License v1.1 or later. Apache 2.0-like terms, no source-sharing requirement.
  Sliding scale by company size.
  [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL v3** — Free and open. Share your source if you distribute.

See [LICENSE-COMMERCIAL](https://github.com/imazen/zenresize/blob/main/LICENSE-COMMERCIAL) for details.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | **zenresize** · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ Pure safe-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zentiff
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
