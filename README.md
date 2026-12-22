# <img src="https://raw.githubusercontent.com/imazen/zenresize/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenresize

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/zenresize?style=flat-square)](https://crates.io/crates/zenresize)
[![lib.rs](https://img.shields.io/badge/lib.rs-zenresize-1d4ed8?style=flat-square)](https://lib.rs/crates/zenresize)
[![docs.rs](https://img.shields.io/docsrs/zenresize/latest?style=flat-square)](https://docs.rs/zenresize/latest/zenresize/)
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

Pure safe-Rust image resampling with crop, resize, compositing, EXIF orientation, and canvas padding in streaming or full-frame modes.

## Quick start

```toml
[dependencies]
zenresize = "0.4"
```

```rust
use zenresize::{Resizer, ResizeConfig, Filter, PixelFormat};

let input = vec![128u8; 1024 * 768 * 4]; // RGBA pixels

let config = ResizeConfig::builder(1024, 768, 512, 384)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .build();

let output = Resizer::new(&config).resize(&input);
assert_eq!(output.len(), 512 * 384 * 4);
```


## Optional pixel conversion

Enable `convert` to resize between zenpixels descriptors with `ConvertedResize`. Compatible 1-, 2-, 3-, and 4-channel u8 and u16 layouts and linear f16 and f32 layouts use native streaming. Matching RGBA or BGRA views keep the original channel order throughout. A red/blue swap between compatible layouts uses the row converter at the output. Compatible integer depth changes also use the native input and output kernels.

Gamut and other format changes use premultiplied linear RGBA f32 in strips of at most 1,024 pixels. The converter enables bulk sRGB transfer, strip packing, and byte-layout kernels. The plan owns one decoded input row alongside the normal ring and coefficients and writes into the caller's output without a second full image.

`ConvertResizeLimits` caps image pixels, estimated working bytes, and channel-tap work before allocation. Build the plan from a `ResizeConfig` whose input and output formats match the views. The view descriptors supply byte strides independently of the config. Conversion supports the standard layout, alpha, gamut, range, and transfer routes provided by zenpixels-convert. Routes that require an external ICC engine return a conversion error. The plan reports its estimated owned working bytes for per-request admission.


## Errors

`Resizer::resize` returns the output `Vec` directly and is infallible from the caller's view — it **panics** on misuse (a pixel-format mismatch, or an `input` whose length isn't `input_row_len() × in_height`). Validate inputs up front, or use the streaming API for a fallible path.

`StreamingResize::push_row` returns `Result<(), whereat::At<StreamingError>>`, `try_new` / `try_with_batch_hint` return `Result<Self, whereat::At<ConfigError>>`, and `with_background` returns `Result<Self, whereat::At<CompositeError>>` (`with_mask` is infallible). Each error carries the source location it was raised at, which is what a server wants in structured logs. Pull both with the `whereat::At` accessors (re-exported as `zenresize::At`; `StreamingError` is `#[non_exhaustive]`, so keep a wildcard arm):

```rust
use zenresize::{StreamingResize, StreamingError};

match stream.push_row(row) {
    Ok(()) => {}
    Err(e) => {
        let loc = e.location();    // Option<&core::panic::Location> — file:line
        match e.error() {          // &StreamingError
            StreamingError::InputTooShort      => { /* row shorter than input_row_len() */ }
            StreamingError::RingBufferOverflow => { /* output drained out of order */ }
            StreamingError::AlreadyFinished    => { /* push_row after finish() */ }
            _ => {}
        }
        eprintln!("resize row failed at {loc:?}: {e}");
    }
}
```

`ResizeConfig::validate` caps output at **120 MP** by default (`max_output_pixels`, `Some(120_000_000)` — large enough for 108 MP phone photos) and rejects zero/NaN/∞/out-of-range configs, so untrusted *target* dimensions can't trigger a runaway allocation. Lift or tighten the cap via the `max_output_pixels` field. On the raw streaming API, cancel cooperatively at the `push_row` / `next_output_row` boundary; with `feature = "convert"`, `ConvertedResize::resize_into` also accepts a `&dyn how_far::Stop` token and checks it between rows and conversion strips.

## Operations

All operations work in the streaming API. Crop and padding also work independently (without resize) by setting output dimensions equal to crop/content dimensions.

| Operation | What it does | Builder method |
|-----------|-------------|----------------|
| **Resize** | Resample to new dimensions with a choice of 33 filters | `.filter(Filter::Lanczos)` |
| **Fit** | Aspect-preserving resize to a target box | `.fit(FitMode::Fit, max_w, max_h)` |
| **Crop** | Extract a rectangular region from the input | `.crop(x, y, w, h)` |
| **Pad** | Add solid-color border around the output | `.padding(top, right, bottom, left)` |
| **Orient** | Apply EXIF orientation (rotate/flip) post-resize | `stream.with_orientation(OrientOutput::Rotate90)` |
| **Crop + Resize** | Extract region, then resize it | `.crop(...)` on a config with different output dims |
| **Resize + Pad** | Resize, then add padding | `.padding(...)` on a config with different input/output dims |
| **Crop + Resize + Pad** | All three in sequence | `.crop(...)` + `.padding(...)` |

The pipeline order is always: **crop** (input side) -> **resize** -> **pad** (output side).

## Features

- **Crop, resize, and pad** -- independently or combined, streaming or fullframe
- 33 resampling filters (Lanczos, Mitchell, Robidoux, Ginseng, etc.)
- sRGB-aware linear-light processing for correct gamma handling
- Row-at-a-time streaming API for pipeline integration
- `Resizer` struct for amortizing weight computation across repeated resizes
- Alpha premultiply/unpremultiply built into the pipeline
- Channel-order-agnostic: RGBA, BGRA, ARGB, BGRX all work without swizzling
- u8, u16, and f32 pixel I/O; cross-format resize (e.g., u8 in, f32 out)
- `no_std` + `alloc` compatible (std optional)
- SIMD-accelerated via [archmage](https://crates.io/crates/archmage): AVX2+FMA on x86-64, NEON on ARM, WASM SIMD, scalar fallback
- Optional AVX-512 V-filter kernel (`avx512` feature)
- Hardened against adversarial inputs: weight-table allocation is bounded, NaN/∞/out-of-range config fields are rejected, and all buffer sizing uses checked arithmetic — a few-byte container header can't trigger a multi-GB allocation

## Resizer

`Resizer` pre-computes weight tables from the config. Reusing one across images with the same dimensions and filter saves the weight computation cost.

```rust
use zenresize::{Resizer, ResizeConfig, Filter, PixelFormat};

let config = ResizeConfig::builder(1024, 1024, 512, 512)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .build();

let mut resizer = Resizer::new(&config);

// Allocating -- returns a new Vec<u8>
let output: Vec<u8> = resizer.resize(&input);

// Non-allocating -- writes into your buffer
let mut buf = vec![0u8; 512 * 512 * 4];
resizer.resize_into(&input, &mut buf);
```

For pipelines that already work in linear f32:

```rust
let config = ResizeConfig::builder(1024, 1024, 512, 512)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBAF32_LINEAR)
    .build();

let mut resizer = Resizer::new(&config);
let output_f32: Vec<f32> = resizer.resize_f32(&input_f32);
```

Cross-format resizing (u8 sRGB input, f32 linear output, or any combination):

```rust
let mut resizer = Resizer::new(&ResizeConfig::builder(w, h, out_w, out_h)
    .filter(Filter::Lanczos)
    .input(PixelFormat::RGBA8_SRGB)
    .output(PixelFormat::RGBAF32_LINEAR)
    .build());

let output_f32: Vec<f32> = resizer.resize_u8_to_f32(&input_u8);
```

## StreamingResize

Push input rows one at a time, pull output rows as they become available. Uses a V-first pipeline internally: the H-filter runs only `out_height` times (once per output row) instead of `in_height` times.

```rust
use zenresize::{StreamingResize, ResizeConfig, Filter, PixelFormat};

let config = ResizeConfig::builder(1000, 800, 500, 400)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .build();

let mut stream = StreamingResize::new(&config);

for y in 0..800 {
    let row = &input_data[y * 4000..(y + 1) * 4000];
    stream.push_row(row).unwrap();

    // Drain output rows as they become available
    while let Some(out_row) = stream.next_output_row() {
        // out_row is &[u8], width * channels bytes
    }
}
stream.finish();

// Drain remaining output rows
while let Some(out_row) = stream.next_output_row() {
    // ...
}

assert!(stream.is_complete());
assert_eq!(stream.output_rows_produced(), 400);
```

### Zero-copy output

Write output directly into an encoder's buffer:

```rust
let row_len = stream.output_row_len();
let mut enc_buf = vec![0u8; row_len];
while stream.next_output_row_into(&mut enc_buf) {
    encoder.write_row(&enc_buf);
}
```

### f32 streaming

```rust
stream.push_row_f32(&f32_row).unwrap();

// Or write directly into the resizer's internal buffer (saves a memcpy):
stream.push_row_f32_with(|buf| {
    // fill buf with f32 pixel data
}).unwrap();

while let Some(out_row) = stream.next_output_row_f32() {
    // out_row is &[f32]
}
```

## Compositing

Resize foreground images onto a background in a single pass. Compositing happens in premultiplied linear f32 space between the vertical filter and unpremultiply -- no extra buffer copy.

```rust
use zenresize::{StreamingResize, ResizeConfig, Filter, PixelFormat, SolidBackground, BlendMode};

let config = ResizeConfig::builder(800, 600, 400, 300)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .build();

let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
let mut stream = StreamingResize::with_background(&config, bg)
    .expect("compositing config")
    .with_blend_mode(BlendMode::SrcOver); // default; 31 modes available

for y in 0..600 {
    stream.push_row(&input[y * 3200..(y + 1) * 3200]).unwrap();
    while let Some(out) = stream.next_output_row() {
        // composited output rows
    }
}
```

Background types: `SolidBackground` (constant color), `SliceBackground` (borrow a buffer), `StreamedBackground` (push rows), or implement the `Background` trait yourself. `NoBackground` (the default) eliminates all composite code at compile time.

### Masking

Apply per-pixel masks to control where the foreground is visible. Masks are applied between resize and compositing, so rounded corners over a white background produce white corners (not transparent-over-black).

```rust
use zenresize::{StreamingResize, ResizeConfig, PixelFormat, SolidBackground, RoundedRectMask};

let config = ResizeConfig::builder(800, 600, 400, 300)
    .format(PixelFormat::RGBA8_SRGB)
    .build();

let bg = SolidBackground::white(PixelFormat::RGBA8_SRGB);
let mask = RoundedRectMask::uniform(400, 300, 20.0);
let stream = StreamingResize::with_background(&config, bg)
    .expect("compositing config")
    .with_mask(mask);
```

Mask types re-exported from [zenblend](https://crates.io/crates/zenblend): `RoundedRectMask`, `LinearGradientMask`, `RadialGradientMask`, or implement `MaskSource`.

## Source Region (Crop)

Extract a rectangular region from the input before resizing. The streaming API accepts full-width input rows; the resizer skips rows outside the vertical range and extracts the horizontal region internally.

```rust
use zenresize::{StreamingResize, ResizeConfig, Filter, PixelFormat};

// Crop a 400x300 region starting at (100, 50), resize to 200x150
let config = ResizeConfig::builder(1000, 800, 200, 150)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .crop(100, 50, 400, 300)
    .build();

let mut stream = StreamingResize::new(&config);

// Push full-width rows -- rows outside [50..350) are skipped automatically
for y in 0..800 {
    stream.push_row(&source_rows[y]).unwrap();
    while let Some(out) = stream.next_output_row() {
        // 200 * 4 bytes per row
    }
}
```

Crop without resize (extract only):

```rust
// Extract 400x300 at (100, 50), no resize
let config = ResizeConfig::builder(1000, 800, 400, 300)
    .format(PixelFormat::RGBA8_SRGB)
    .crop(100, 50, 400, 300)
    .build();
```

## Fit Modes (Aspect-Ratio Constraints)

Four common ways to fit an input into a target box, preserving aspect ratio
where appropriate. One call sets `out_width`/`out_height` (and, for `Cover`,
a center-anchored source crop) without reaching for a separate layout crate.

| Mode | Behavior | Typical use |
|------|----------|-------------|
| `FitMode::Fit` | Aspect-preserving, fit entirely inside bounds. Output `≤` bounds on both axes, `==` on one. May up- or down-scale. | Thumbnail letterbox |
| `FitMode::Within` | Like `Fit`, but never upscales past input size. | Thumbnails that stay sharp when source is small |
| `FitMode::Cover` | Aspect-preserving, fills the bounds exactly. Source is center-cropped to target aspect, then resized. Output is exactly `max_w × max_h`. | Hero images, cover art, imageflow `fit=crop` |
| `FitMode::Stretch` | Ignores aspect, stretches to exact bounds. | Non-photo UI assets |

```rust
use zenresize::{FitMode, ResizeConfig, Filter, PixelFormat};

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
// `.fit(Cover, ...)` also sets `source_region` for the crop — no extra call.
```

For raw dimension math without the builder:

```rust
use zenresize::{FitMode, fit_dims, fit_cover_source_crop};

// What output dims would FitMode produce?
assert_eq!(fit_dims(1600, 900, 800, 600, FitMode::Fit),   (800, 450));
assert_eq!(fit_dims(1600, 900, 800, 600, FitMode::Cover), (800, 600));
assert_eq!(fit_dims(400, 300,  800, 600, FitMode::Within), (400, 300));

// What source crop does Cover apply?
// Target 4:3 from 16:9 source → crop to 1200×900 centered.
assert_eq!(fit_cover_source_crop(1600, 900, 800, 600), (200, 0, 1200, 900));
```

The math is a port of [`zenlayout`](https://crates.io/crates/zenlayout)'s
`fit_inside` / `crop_to_aspect` including snap-to-target rounding — verified
byte-identical across a ~6M-case brute-force sweep
(`tests/vs_zenlayout.rs`). Callers migrating from `zenlayout` for simple
fit/within/cover cases see no pixel-level drift.

## EXIF Orientation

`OrientOutput` is the 8-element D4 dihedral group (EXIF orientations 1–8),
applied post-resize by the streaming pipeline. If you already hold a
[`zenpixels::Orientation`](https://crates.io/crates/zenpixels) from metadata
parsing, it converts directly:

```rust
use zenresize::{OrientOutput, Orientation, StreamingResize};

let exif_tag: u8 = 6;  // Rotate 90° CW
let orient = Orientation::from_exif(exif_tag).unwrap_or_default();
let mut resizer = StreamingResize::new(&config).with_orientation(orient.into());
```

`Orientation` (re-exported from `zenpixels`) has the full group algebra —
`then`, `inverse`, `from_exif`, `to_exif`, `swaps_axes`, `keeps_row_index` — so you can
build up composed transforms (e.g. EXIF orient + explicit 180°) and hand
the result to zenresize with one `.into()`.

`with_orientation` works across `u8`, `u16`, and `f32` outputs in 1× output-frame RAM:
`FlipH` reverses rows in place with zero buffering, `FlipV` and `Rotate180` capture
directly in inverted row order, and axis-swapping transforms (`Transpose`, `Rotate90`,
`Transverse`, `Rotate270`) flush 32-row SIMD tiles (AVX2, NEON, WASM SIMD128, or
cache-tiled scalar fallback) directly into the single oriented output buffer.

## Output Padding

Add a solid-color border around the resized output. The total output becomes `(left + width + right)` by `(top + height + bottom)`.

```rust
use zenresize::{StreamingResize, ResizeConfig, Filter, PixelFormat};

// Resize 1000x800 -> 500x400, then add 20px black border
let config = ResizeConfig::builder(1000, 800, 500, 400)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .padding_uniform(20)
    .padding_color([0.0, 0.0, 0.0, 1.0])
    .build();

let mut stream = StreamingResize::new(&config);

// output_row_len() is (20 + 500 + 20) * 4 = 2160
// total_output_height() is 20 + 400 + 20 = 440
// Top padding rows are available before any input is pushed

for y in 0..800 {
    stream.push_row(&source_rows[y]).unwrap();
    while let Some(out) = stream.next_output_row() {
        // First 20 rows: solid black
        // Next 400 rows: 20px black + 500px content + 20px black
        // Last 20 rows: solid black
    }
}
```

Asymmetric letterboxing:

```rust
let config = ResizeConfig::builder(1000, 800, 500, 400)
    .format(PixelFormat::RGBA8_SRGB)
    .padding(40, 0, 40, 0)              // 40px top/bottom only
    .padding_color([0.0, 0.0, 0.0, 1.0])
    .build();
// Total output: 500 x 480
```

Padding without resize:

```rust
let config = ResizeConfig::builder(500, 400, 500, 400)
    .format(PixelFormat::RGBA8_SRGB)
    .padding_uniform(10)
    .padding_color([1.0, 1.0, 1.0, 1.0]) // white border
    .build();
// Total output: 520 x 420
```

### Padding color

The `padding_color` values are 0.0-1.0 in the output's color space. For sRGB u8 output, 0.5 maps to value 128. For linear f32, 0.5 maps to 0.5. Only the first N channels are used (N = channel count of the output format).

Works with all output types: u8 (`next_output_row`), f32 (`next_output_row_f32`), u16 (`next_output_row_u16`).

## Crop + Resize + Pad

All three operations compose naturally:

```rust
// Extract 800x600 region, resize to 400x300, add 10px white border
let config = ResizeConfig::builder(2000, 1500, 400, 300)
    .filter(Filter::Lanczos)
    .format(PixelFormat::RGBA8_SRGB)
    .crop(200, 100, 800, 600)
    .padding_uniform(10)
    .padding_color([1.0, 1.0, 1.0, 1.0])
    .build();

// Pipeline: crop 800x600 -> resize to 400x300 -> pad to 420x320
```

## ResizeConfig

All resize operations take a `ResizeConfig` built with the builder pattern.

```rust
use zenresize::{ResizeConfig, Filter, PixelFormat};

let config = ResizeConfig::builder(in_w, in_h, out_w, out_h)
    .filter(Filter::Lanczos)        // resampling filter (default: Robidoux)
    .format(PixelFormat::RGBA8_SRGB)  // sets both input and output format
    .input(PixelFormat::RGBA8_SRGB)   // or set them separately
    .output(PixelFormat::RGBA8_SRGB)
    .linear()                        // resize in linear light (default)
    .srgb()                          // resize in sRGB space (faster, slight quality loss)
    .resize_sharpen(15.0)            // sharpen during resampling (% negative lobe, default: 0)
    .post_sharpen(0.0)               // post-resize unsharp mask (default: 0.0)
    .crop(x, y, w, h)               // source region (default: full input)
    .padding(top, right, bottom, left)  // output padding (default: none)
    .padding_color([0.0, 0.0, 0.0, 1.0])  // padding fill color
    .in_stride(stride)               // input row stride in elements (default: tightly packed)
    .out_stride(stride)              // output row stride in elements (default: tightly packed)
    .build();
```

### Defaults

If you call `.build()` with no other methods:

- Filter: `Robidoux`
- Format: `RGBA8_SRGB` for both input and output
- Linear: `true` (sRGB u8 -> linear f32 -> resize -> sRGB u8)
- Resize sharpen: `0.0` (natural filter ratio)
- Post sharpen: `0.0`
- Stride: tightly packed (width * channels)

### Config fields

`ResizeConfig` fields are public (`#[non_exhaustive]`):

```rust
config.filter           // Filter
config.in_width         // u32 (full source width)
config.in_height        // u32 (full source height)
config.out_width        // u32 (content output width, before padding)
config.out_height       // u32 (content output height, before padding)
config.input            // PixelFormat
config.output           // PixelFormat
config.linear           // bool
config.post_sharpen     // f32
config.post_blur_sigma  // f32
config.kernel_width_scale // Option<f64>
config.lobe_ratio       // LobeRatio
config.in_stride        // usize (0 = tightly packed)
config.out_stride       // usize (0 = tightly packed)
config.source_region    // Option<SourceRegion> (crop rectangle)
config.padding          // Option<Padding> (output padding)
```

Helper methods:

```rust
config.resize_in_width()     // crop width if set, else in_width
config.resize_in_height()    // crop height if set, else in_height
config.total_output_width()  // out_width + left + right padding
config.total_output_height() // out_height + top + bottom padding
config.total_output_row_len() // total_output_width * channels
```

## Pixel Formats

`PixelFormat` (from [zenpixels](https://crates.io/crates/zenpixels)) pairs a `SampleLayout` (`SampleType` + `ChannelOrder`) with a `ColorSpace` (primaries, transfer function, alpha mode, and signal range) in one value. Builder methods also accept `Copy` `ParametricFormat` values directly.

### Supported formats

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

Cross-format resize is supported: any input type to any output type (u8 <-> u16 <-> f32), including 2-channel `GrayAlpha` (`GRAYA8`, `GRAYA16`, `GRAYAF32`, plus `GRAYAF16` via `convert`).

### Transfer functions

All five transfer curve families work with all sample types and channel orders:

| Transfer | Description |
|----------|-------------|
| `Transfer::Srgb` | Standard sRGB gamma (default) |
| `Transfer::Linear` | Linear light (identity) |
| `Transfer::Bt709` | BT.709 broadcast gamma (`Bt601` and `Smpte240` share the same curve) |
| `Transfer::Pq` | HDR10 Perceptual Quantizer |
| `Transfer::Hlg(HlgMode::Scene)` | Hybrid Log-Gamma (scene-referred HDR) |

### Channel order

**Channel order doesn't matter.** The sRGB transfer function is the same for R, G, and B, and the convolution kernels operate on N floats per pixel. Pass BGRA data as `RGBA8_SRGB` -- no swizzling needed. (Use `BGRA8_SRGB` if you want the format to be semantically accurate, but the resize output is identical either way.)

### Color space (`.linear()` / `.srgb()`)

- **Linear** (default): sRGB u8 -> linear f32 -> resize -> sRGB u8. Correct on gradients, avoids darkening halos. Uses f32 intermediate buffers.
- **sRGB**: Resize directly in gamma space. Uses an i16 integer pipeline with 14-bit fixed-point weights for 4-channel formats. Faster; slightly incorrect on gradients; good enough for thumbnails.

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

The new Magic Kernel Sharp formula is independently derived from the [published mathematics](https://johncostella.com/magic/); it does not change the default. See [validation notes](docs/magic-kernel.md).

Imageflow Sharp variants use a slightly reduced blur factor for tighter kernels. Fast variants use smaller windows.

```rust
use zenresize::Filter;

let f = Filter::default();      // Robidoux
let all = Filter::all();        // &[Filter] -- all 33 variants
```

## imgref Integration

Typed wrappers for the [imgref](https://crates.io/crates/imgref) + [rgb](https://crates.io/crates/rgb) crates. These accept any pixel type implementing `ComponentSlice` (RGBA, BGRA, etc. from the `rgb` crate).

```rust
use zenresize::{resize_4ch, resize_3ch, resize_gray8};
use zenresize::{ResizeConfig, Filter, PixelFormat};
use imgref::ImgVec;
use rgb::RGBA8;

let config = ResizeConfig::builder(0, 0, 0, 0) // dimensions overridden by imgref
    .filter(Filter::Lanczos)
    .build();

// 4-channel: pass a PixelFormat to control alpha handling
let output: ImgVec<RGBA8> = resize_4ch(
    img.as_ref(),                   // ImgRef<RGBA8>
    512, 384,                       // output dimensions
    PixelFormat::RGBA8_SRGB,
    &config,
);

// 3-channel
let output_rgb: ImgVec<RGB8> = resize_3ch(img_rgb.as_ref(), 512, 384, &config);

// Grayscale
let output_gray: ImgVec<u8> = resize_gray8(img_gray.as_ref(), 512, 384, &config);
```

The imgref functions override the config's dimensions, formats, and stride. Filter, linear mode, and sharpen are preserved.

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `std` | yes | Enables the std library. Disable for `no_std` + `alloc`. |
| `convert` | no | Enables `ConvertedResize`, `ConvertResizeLimits`, and `ConvertResizeError` for bounded-strip `zenpixels` view conversion (including `f16` and cross-gamut routes) with cooperative `how-far` cancellation. |
| `avx512` | no | Native AVX-512 V-filter and RGB8 downscale kernels (x86-64 only). |
| `pretty-safe` | no | Replaces bounds-checked indexing with `get_unchecked` in SIMD kernels where bounds are proven by prior guards. ~17% fewer instructions on x86-64. Introduces `unsafe`; the default build is `#![forbid(unsafe_code)]`. |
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
**[benchmarks/README.md](benchmarks/README.md)**. The `benches/` directory has 19
binaries covering throughput, precision, regression, and callgrind/perf profiling:

| Benchmark | What it measures |
|-----------|-----------------|
| `paired_bench` | Interleaved paired comparison vs pic-scale, fast_image_resize, resize. 95% CI. |
| `resize_bench` | Criterion throughput at 50%, 25%, 200% scale across sizes. |
| `tango_bench` | Self-regression detection across code changes. |
| `sweep_bench` | Sizes 64–7680 px × ratios 12.5%–300%. CSV output. |
| `precision` | f32/u8 accuracy vs f64 reference and cross-library. |
| `transfer_bench` | sRGB/BT.709/PQ/HLG transfer speed vs powf and colorutils-rs. |
| `planar_bench` | Interleaved vs planar strategies at 0.5–24 MP. |
| `profile_*` | Minimal binaries for callgrind/perf (sRGB, linear, f32, f16, streaming). |

Build benchmarks **without** `-C target-cpu=native` — runtime SIMD dispatch is what ships.
<!-- crates.io:skip-end -->

## Threading

zenresize is single-threaded per call by design — it computes one resize on the calling
thread, leaving parallelism to the caller (resize N images across a thread pool, or run
the streaming API inside a pipeline stage). Benchmarks therefore compare single-thread vs
single-thread; a library with internal threading would need its pool disabled for an
apples-to-apples per-call comparison (which `paired_bench` does).

## Limitations

- Native `Resizer` / `StreamingResize` accept `u8`, `u16`, and `f32` directly; use `ConvertedResize` (`feature = "convert"`) for linear `f16` (`RGBAF16_LINEAR`, `GRAYAF16_LINEAR`) or cross-gamut / narrow-range / channel-swizzle routes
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
