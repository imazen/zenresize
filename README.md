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

All carrier entry points (`resize`, `resize_to_fit`, `Resizer::resize`, `Resizer::resize_into`, and `ConvertedResize::resize[_into]`) accept `pulse: Option<&dyn Pulse>` (`how-far` is re-exported at the crate root as `Pulse`, `NoPulse`, `Stop`, `StopOnly`, `StopReason`, `Unstoppable`, `AsStopReason`):

- Pass **`None`** when cancellation and progress are not needed (zero extra imports, zero runtime overhead).
- Pass **`Some(&pulse)`** for a [`how-far`](https://crates.io/crates/how-far) `Pulse` (`Stages`, `how-far-along`, `zencodec`, `zenfilters`) to get cooperative `<= 20 ms` cancellation and exact progress reporting.
- Pass **`Some(&StopOnly::borrowed(&stop))`** to adapt a bare `enough::Stop` / `almost_enough::Stopper` token.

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

`ResizeConfig::validate` caps output at **120 MP** by default (`max_output_pixels`, `Some(120_000_000)` — large enough for 108 MP phone photos) and rejects zero/NaN/∞/out-of-range configs, so untrusted target dimensions cannot trigger a runaway allocation. Lift or tighten the cap via `ResizeConfigBuilder::max_output_pixels`.

## Operations

All operations work in both `Resizer` and `StreamingResize`. Crop and padding also work without resizing by setting output dimensions equal to crop/content dimensions.

| Operation | What it does | Builder / method |
|-----------|-------------|------------------|
| **Resize** | Resample to new dimensions with a choice of 33 filters | `.filter(Filter::Lanczos)` |
| **Fit** | Aspect-preserving resize to a target box | `.fit(FitMode::Fit, max_w, max_h)` |
| **Crop** | Extract a rectangular region from the input | `.crop(x, y, w, h)` |
| **Pad** | Add solid-color border around the output | `.padding(4, 8, 4, 8)` |
| **Orient** | Apply EXIF orientation (rotate/flip) in 1×-RAM | `.with_orientation(src.orientation())` |
| **Composite** | Source-over (31 blend modes) onto a background | `with_background(&config, bg)` |
| **Mask** | Shape foreground alpha (rounded rect, gradients) | `.with_mask(mask)` |

The pipeline order is always: **crop** (input side) -> **resize** -> **mask** -> **composite** -> **pad** -> **orient** (output side).

## Features

- Native [`zenpixels`](https://crates.io/crates/zenpixels) 0.6 carrier API (`PixelBuf`, `PixelView`, `PixelViewMut`, strided and multi-band views, metadata preservation)
- **Crop, resize, mask, composite, pad, and orient** — independently or combined, full-frame or row-streaming
- 33 resampling filters (Lanczos, Mitchell, Robidoux, Ginseng, MagicKernelSharp, etc.)
- Linear-light processing across sRGB, BT.709, PQ (HDR10), HLG (scene), and linear transfer curves
- Alpha premultiply/unpremultiply built into the pipeline, with opaque-row bypass
- Channel-order-agnostic: RGBA, BGRA, RGB, BGR, RGBX, BGRX, Gray, and native 2-channel GrayAlpha
- `u8`, `u16`, and `f32` pixel I/O with seamless cross-depth conversion (`u8 <-> u16 <-> f32`), plus `f16` and cross-gamut conversion via `feature = "convert"`
- `no_std` + `alloc` compatible (`std` optional)
- SIMD-accelerated via [archmage](https://crates.io/crates/archmage): AVX2+FMA (and optional AVX-512) on x86-64, NEON on ARM, WASM SIMD128, scalar fallback
- Hardened against adversarial inputs: bounded weight tables, checked buffer arithmetic, and default 120 MP output cap

## Resizer

`Resizer` pre-computes weight tables once and reuses them across calls. `resize` allocates and returns a `PixelBuf`; `resize_into` writes into a caller-owned `PixelViewMut` (preserving destination row padding and supporting multi-band `PixelBuf`s).

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};

let src = PixelBuf::new(1024, 1024, PixelFormat::RGBA8_SRGB)?;
let config = ResizeConfig::from_view(&src.as_view(), 512, 512)
    .filter(Filter::Lanczos)
    .build();

let mut resizer = Resizer::try_new(&config)?;

// Allocating — returns a new PixelBuf (preserves hdr, origin, and orientation)
let output: PixelBuf = resizer.resize(src.as_view(), None)?;

// Non-allocating — writes into a caller-owned PixelBuf / PixelViewMut
let mut dst = PixelBuf::new(512, 512, PixelFormat::RGBA8_SRGB)?;
resizer.resize_into(src.as_view(), dst.as_view_mut(), None)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Cross-depth and cross-transfer resizing (`u8 <-> u16 <-> f32`) uses the exact same `resize` / `resize_into` methods — just set `.output(...)` on the builder:

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};

let src = PixelBuf::new(1024, 768, PixelFormat::RGBA8_SRGB)?;
let config = ResizeConfig::from_view(&src.as_view(), 512, 384)
    .filter(Filter::Lanczos)
    .output(PixelFormat::RGBAF32_LINEAR)
    .build();

let linear_f32: PixelBuf = Resizer::try_new(&config)?.resize(src.as_view(), None)?;
assert_eq!(linear_f32.format(), &PixelFormat::RGBAF32_LINEAR);
# Ok::<(), Box<dyn std::error::Error>>(())
```

For low-level single-plane or benchmark callers working directly on raw contiguous/strided slices of matching sample types, `Resizer` also provides `resize_u8` / `resize_u8_into`, `resize_u16` / `resize_u16_into`, and `resize_f32` / `resize_f32_into`.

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

## Source Region (Crop)

Extract a rectangular region from the input before resizing. Both `Resizer` and `StreamingResize` accept full-width input views/rows, skip rows outside the vertical crop range, and extract the horizontal region internally:

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};

let src = PixelBuf::new(1000, 800, PixelFormat::RGBA8_SRGB)?;
// Crop a 400x300 region starting at (100, 50), resize to 200x150
let config = ResizeConfig::from_view(&src.as_view(), 200, 150)
    .filter(Filter::Lanczos)
    .crop(100, 50, 400, 300)
    .build();

let cropped = Resizer::try_new(&config)?.resize(src.as_view(), None)?;
assert_eq!(cropped.size(), (200, 150));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Fit Modes (Aspect-Ratio Constraints)

Four ways to fit an input into a target box without reaching for a separate layout crate:

| Mode | Behavior | Typical use |
|------|----------|-------------|
| `FitMode::Fit` | Aspect-preserving, fit entirely inside bounds. Output `≤` bounds on both axes, `==` on one. May up- or down-scale. | Thumbnail letterbox |
| `FitMode::Within` | Like `Fit`, but never upscales past input size. | Thumbnails that stay sharp when source is small |
| `FitMode::Cover` | Aspect-preserving, fills the bounds exactly. Source is center-cropped to target aspect, then resized. Output is exactly `max_w × max_h`. | Hero images, cover art, imageflow `fit=crop` |
| `FitMode::Stretch` | Ignores aspect, stretches to exact bounds. | Non-photo UI assets |

```rust
use zenresize::{Filter, FitMode, PixelFormat, ResizeConfig};

// 1600×900 source, fit into 800×600 letterbox → 800×450, no crop.
let config = ResizeConfig::builder(1600, 900, 0, 0)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .fit(FitMode::Fit, 800, 600)
    .build();
assert_eq!((config.out_width, config.out_height), (800, 450));

// Same source, Cover: center-cropped to 4:3, output exactly 800×600.
let config = ResizeConfig::builder(1600, 900, 0, 0)
    .format(PixelFormat::RGBA8_SRGB)
    .fit(FitMode::Cover, 800, 600)
    .build();
assert_eq!((config.out_width, config.out_height), (800, 600));
```

For raw dimension math without the builder: `fit_dims(in_w, in_h, max_w, max_h, mode)` and `fit_cover_source_crop(in_w, in_h, target_w, target_h)` (byte-identical to [`zenlayout`](https://crates.io/crates/zenlayout)'s `fit_inside` / `crop_to_aspect`, verified across ~6M cases in `tests/vs_zenlayout.rs`).

## EXIF Orientation

`zenpixels::Orientation` (re-exported at the crate root) and `OrientOutput` represent the 8-element D4 dihedral group (EXIF orientations 1–8). Both `Resizer::with_orientation` and `StreamingResize::with_orientation` accept `Orientation` directly:

- **Default (preserve tag, zero buffering):** `Resizer::resize` resizes in storage coordinates and carries `src.orientation()` onto the returned `PixelBuf` untouched — ideal when downstream browsers or codecs honor EXIF orientation.
- **Bake orientation (1× output-frame RAM):** pass `.with_orientation(src.orientation())` to rotate/flip post-resize across `u8`, `u16`, and `f32` outputs (`FlipH` reverses rows in place; `FlipV` and `Rotate180` write in inverted row order; axis-swapping transforms flush 32-row SIMD tiles into a single oriented output buffer) and emit `Orientation::Identity`.

```rust
use zenresize::{Filter, FitMode, Orientation, PixelBuf, PixelFormat, ResizeConfig, Resizer};

// 1600×1200 stored pixels tagged Rotate90 (display size 1200×1600)
let src = PixelBuf::new(1600, 1200, PixelFormat::RGBA8_SRGB)?
    .with_orientation(Orientation::Rotate90);

// Fit into an upright 800×600 display box, then bake Rotate90 during resize:
let orient = src.orientation();
let (pre_w, pre_h) = orient.output_dimensions(800, 600);
let config = ResizeConfig::from_view(&src.as_view(), 0, 0)
    .filter(Filter::Lanczos)
    .fit(FitMode::Within, pre_w, pre_h)
    .build();

let upright = Resizer::try_new(&config)?
    .with_orientation(orient)
    .resize(src.as_view(), None)?;
assert_eq!(upright.size(), (450, 600));
assert_eq!(upright.orientation(), Orientation::Identity);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Output Padding

Add a solid-color border around the resized output. The total output becomes `(left + width + right)` by `(top + height + bottom)`. `padding_color` values are in `0.0..=1.0` in the output's color space and work across `u8`, `u16`, and `f32`:

```rust
use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};

let src = PixelBuf::new(2000, 1500, PixelFormat::RGBA8_SRGB)?;
// Crop 800x600 -> resize to 400x300 -> add 10px white border (420x320 total)
let config = ResizeConfig::from_view(&src.as_view(), 400, 300)
    .filter(Filter::Lanczos)
    .crop(200, 100, 800, 600)
    .padding_uniform(10)
    .padding_color([1.0, 1.0, 1.0, 1.0])
    .build();

let out = Resizer::try_new(&config)?.resize(src.as_view(), None)?;
assert_eq!(out.size(), (420, 320));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## ResizeConfig

All resize operations take a `ResizeConfig` built from `ResizeConfig::from_view(&view, out_w, out_h)` or `ResizeConfig::builder(in_w, in_h, out_w, out_h)`:

```rust
use zenresize::{Filter, PixelFormat, ResizeConfig};

let config = ResizeConfig::builder(800, 600, 200, 150)
    .filter(Filter::Lanczos)              // resampling filter (default: Robidoux)
    .format(PixelFormat::RGBA8_SRGB)      // sets both input and output format
    .input(PixelFormat::RGBA8_SRGB)       // or set them separately
    .output(PixelFormat::RGBA8_SRGB)
    .linear()                             // resize in linear light (default)
    .srgb()                               // resize in sRGB space (faster, slight quality loss)
    .resize_sharpen(15.0)                 // sharpen during resampling (% negative lobe, default: 0)
    .post_sharpen(0.0)                    // post-resize unsharp mask (default: 0.0)
    .post_blur(0.0)                       // post-resize Gaussian blur sigma (default: 0.0)
    .crop(0, 0, 400, 300)                     // source region (default: full input)
    .padding(4, 8, 4, 8)    // output padding (default: none)
    .padding_color([0.0, 0.0, 0.0, 1.0])  // padding fill color
    .max_output_pixels(Some(120_000_000)) // default 120 MP output cap
    .build();
```

### Defaults

- Filter: `Robidoux`
- Format: `RGBA8_SRGB` for both input and output (overridden automatically by `ResizeConfig::from_view`)
- Linear: `true` (sRGB u8 -> linear f32 -> resize -> sRGB u8)
- Resize sharpen / post sharpen / post blur: `0.0`
- Output pixel cap: `Some(120_000_000)`

## Pixel Formats

`PixelFormat` (from [zenpixels](https://crates.io/crates/zenpixels)) pairs a `SampleLayout` (`SampleType` + `ChannelOrder`) with a `ColorSpace` (primaries, transfer function, alpha mode, and signal range) in one value.

### Natively supported formats

| Format | Channels | Type | Transfer | Constant |
|--------|----------|------|----------|----------|
| RGBA sRGB | 4 (straight alpha) | u8 | sRGB | `RGBA8_SRGB` |
| RGBX sRGB | 4 (no alpha) | u8 | sRGB | `RGBX8_SRGB` |
| RGB sRGB | 3 | u8 | sRGB | `RGB8_SRGB` |
| Gray sRGB | 1 | u8 | sRGB | `GRAY8_SRGB` |
| GrayAlpha sRGB | 2 (straight alpha) | u8 | sRGB | `GRAYA8_SRGB` |
| BGRA sRGB | 4 (straight alpha) | u8 | sRGB | `BGRA8_SRGB` |
| RGBA linear | 4 (straight alpha) | f32 | Linear | `RGBAF32_LINEAR` |
| RGB linear | 3 | f32 | Linear | `RGBF32_LINEAR` |
| RGBA sRGB | 4 (straight alpha) | u16 | sRGB | `RGBA16_SRGB` |
| RGB sRGB | 3 | u16 | sRGB | `RGB16_SRGB` |

Cross-depth resize is supported natively across `u8`, `u16`, and `f32`, including 2-channel `GrayAlpha` (`GRAYA8`, `GRAYA16`, `GRAYAF32`, plus `GRAYAF16` via `convert`).

### Transfer functions

All five transfer curve families work natively with `u8`, `u16`, and `f32`:

| Transfer | Description |
|----------|-------------|
| `Transfer::Srgb` | Standard sRGB gamma (default) |
| `Transfer::Linear` | Linear light (identity) |
| `Transfer::Bt709` | BT.709 broadcast gamma (`Bt601` and `Smpte240` share the same curve) |
| `Transfer::Pq` | HDR10 Perceptual Quantizer |
| `Transfer::Hlg(HlgMode::Scene)` | Hybrid Log-Gamma (scene-referred HDR) |

### Color space (`.linear()` / `.srgb()`)

- **Linear** (default): sRGB u8 -> linear f32 -> resize -> sRGB u8. Correct on gradients, avoids darkening halos.
- **sRGB**: Resize directly in gamma space using an i16 integer pipeline with 14-bit fixed-point weights for 4-channel formats. Faster; slightly incorrect on gradients; good enough for thumbnails.

## Filters

33 filters covering a range of sharpness/smoothness tradeoffs:

| Filter | Category | Window | Notes |
|--------|----------|--------|-------|
| `Lanczos` | Sinc | 3.0 | Sharp, some ringing. Good for photos. |
| `Lanczos2` | Sinc | 2.0 | Less ringing than Lanczos-3. |
| `Robidoux` | Cubic | 2.0 | **Default.** Balanced sharpness/smoothness. |
| `RobidouxSharp` | Cubic | 2.0 | More detail, slight ringing. |
| `MagicKernelSharp` | Quadratic | 2.5 | 2013 formula; author-recommended general-purpose Magic variant. |
| `MagicKernelSharp2021` | Quadratic | 4.5 | Wider support; smaller identity-scale residual than 2013. |
| `Mitchell` | Cubic | 2.0 | Mitchell-Netravali (B=1/3, C=1/3). Balanced blur/ringing. |
| `CatmullRom` | Cubic | 2.0 | Catmull-Rom spline (B=0, C=0.5). |
| `Ginseng` | Jinc-sinc | 3.0 | Jinc-windowed sinc. Excellent for upscaling. |
| `Hermite` | Cubic | 1.0 | Smooth interpolation. |
| `CubicBSpline` | Cubic | 2.0 | Very smooth, blurs. B-spline (B=1, C=0). |
| `Triangle` | Linear | 1.0 | Bilinear interpolation. |
| `Box` | Nearest | 0.5 | Nearest neighbor. Fastest, blocky. |
| `Fastest` | Cubic | 0.74 | Minimal quality, maximum speed. |

Plus `LanczosSharp`, `Lanczos2Sharp`, `RobidouxFast`, `GinsengSharp`, `CubicFast`, `Cubic`, `CubicSharp`, `CatmullRomFast`, `CatmullRomFastSharp`, `MitchellFast`, `NCubic`, `NCubicSharp`, `RawLanczos2`, `RawLanczos2Sharp`, `RawLanczos3`, `RawLanczos3Sharp`, `Jinc`, `Linear`, `LegacyIDCTFilter`.

The Magic Kernel Sharp formula is independently derived from the [published mathematics](https://johncostella.com/magic/); it does not change the default. See [validation notes](docs/magic-kernel.md).

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `std` | yes | Enables the std library. Disable for `no_std` + `alloc`. |
| `convert` | no | Enables `ConvertedResize`, `ConvertResizeLimits`, and `ConvertResizeError` for bounded-strip `zenpixels` view conversion (including `f16` and cross-gamut routes) with pre-allocation budgets. |
| `avx512` | no | Native AVX-512 V-filter and RGB8 downscale kernels (x86-64 only). |
| `pretty-safe` | no | Replaces bounds-checked indexing with `get_unchecked` in SIMD kernels where bounds are proven by prior guards. ~17% fewer instructions on x86-64. Introduces `unsafe`; the default build forbids unsafe code. |
| `bench-simd-competitors` | no | Enables SIMD on pic-scale for the benchmark comparison (off by default, so pic-scale runs scalar-only). |

<!-- crates.io:skip-start -->
## Benchmarks

Cross-library comparison lives in [`benches/paired_bench.rs`](benches/paired_bench.rs).
It is built to be fair: measurements are **interleaved** (A,B,A,B…) so both libraries
see identical thermal/scheduler state, every contender runs **single-threaded**
(`ThreadingPolicy::Single`) on the **same in-memory** RGBA image — **no file I/O in the
timed region** — and it reports a paired 95% confidence interval on the *relative* speed.

For an apples-to-apples SIMD comparison, enable `bench-simd-competitors` (otherwise
pic-scale runs scalar-only, which would flatter zenresize):

```bash
git clone https://github.com/imazen/zenresize && cd zenresize
git checkout <commit>     # the exact commit you're measuring
cargo bench --bench paired_bench --features bench-simd-competitors
```

Full methodology, competitor versions, threading modes, and pinned-commit reproduction:
**[benchmarks/README.md](benchmarks/README.md)**. Build benchmarks **without** `-C target-cpu=native` — runtime SIMD dispatch is what ships.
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
