# Resizing with zenpixels

These examples use zenresize 0.5. Enable the `convert` feature for format conversion.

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

- The default `.linear()` filters in linear light, which avoids darkening gradients.
- With `.srgb()`, resize in encoded space. Eligible four-channel U8 images use 14-bit fixed-point weights. Encoded-space interpolation can darken gradients.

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
| `Box` | Nearest | 0.5 | Box average for reduction, nearest for enlargement. |
| `Fastest` | Cubic | 0.74 | Minimal quality, maximum speed. |

Plus `LanczosSharp`, `Lanczos2Sharp`, `RobidouxFast`, `GinsengSharp`, `CubicFast`, `Cubic`, `CubicSharp`, `CatmullRomFast`, `CatmullRomFastSharp`, `MitchellFast`, `NCubic`, `NCubicSharp`, `RawLanczos2`, `RawLanczos2Sharp`, `RawLanczos3`, `RawLanczos3Sharp`, `Jinc`, `Linear`, `LegacyIDCTFilter`.

For Magic Kernel Sharp, see [validation notes](magic-kernel.md).
