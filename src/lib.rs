//! Pure safe-Rust image resampling with 33 filters, streaming API, and SIMD acceleration.
//!
//! `zenresize` provides a standalone resize library extracted from the zenimage/imageflow
//! image processing pipeline. It speaks [`zenpixels`] (`PixelBuf`, `PixelView`, `PixelViewMut`,
//! `PixelFormat`, `Orientation`) natively and supports:
//!
//! - 33 resampling filters (Lanczos, Robidoux, Mitchell, MagicKernelSharp, etc.)
//! - Fallible `PixelView` -> `PixelBuf` and caller-owned `PixelViewMut` resizing (`resize`, `resize_to_fit`, `Resizer`)
//! - Row-at-a-time streaming API with separable filtering, crop, padding, masking, compositing, and 1×-RAM EXIF orientation
//! - Built-in sRGB/BT.709/PQ/HLG linear conversion and alpha premultiply/unpremultiply
//! - `u8`, `u16`, `i16`, and `f32` pixel format support (1-, 2-, 3-, and 4-channel including `GrayAlpha`), plus optional `f16` / cross-gamut conversion via the `convert` feature
//! - archmage-based SIMD (AVX2+FMA and optional AVX-512 on x86-64, NEON on AArch64, SIMD128 on WASM)
//!
//! # Quick Start
//!
//! ```
//! use zenresize::{Filter, PixelBuf, PixelFormat, ResizeConfig, Resizer};
//!
//! let src = PixelBuf::new(4, 4, PixelFormat::RGBA8_SRGB)?;
//!
//! // One-shot resize:
//! let dst = zenresize::resize(src.as_view(), 2, 2, Filter::Lanczos, None)?;
//! assert_eq!(dst.size(), (2, 2));
//!
//! // Reusable resizer (amortizes weight tables across images):
//! let config = ResizeConfig::from_view(&src.as_view(), 2, 2)
//!     .filter(Filter::Lanczos)
//!     .build();
//! let dst2 = Resizer::try_new(&config)?.resize(src.as_view(), None)?;
//! assert_eq!(dst2.size(), (2, 2));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(feature = "pretty-safe"), forbid(unsafe_code))]

extern crate alloc;

#[cfg(all(doctest, feature = "convert"))]
#[doc = include_str!("../README.crates.md")]
#[doc = include_str!("../docs/usage.md")]
struct Readme;

whereat::define_at_crate_info!();

#[cfg(feature = "convert")]
mod convert;
#[cfg(feature = "convert")]
pub use convert::{ConvertResizeError, ConvertResizeLimits, ConvertedResize};

#[cfg(feature = "nonseparable")]
mod nonseparable;
#[cfg(feature = "nonseparable")]
pub use nonseparable::{NonSeparableFilter, NonSeparableResize};

pub(crate) mod blur;
pub(crate) mod color;
pub mod composite;
#[doc(hidden)]
pub mod filter;
pub mod fit;
mod math;
mod orient;
pub(crate) mod pixel;
pub mod plane;
pub(crate) mod resize;
pub(crate) mod streaming;
#[doc(hidden)]
pub mod transfer;
#[doc(hidden)]
pub mod weights;

#[doc(hidden)]
pub mod fastmath;
mod proven;
#[doc(hidden)]
pub mod simd;

// Re-exports from zenpixels
pub use zenpixels::{
    AlphaMode, BufferError, ChannelOrder, ColorOrigin, ColorSpace, HdrMetadata, HlgMode,
    Orientation, PixelBuf, PixelFormat, PixelView, PixelViewMut, Primaries, SampleLayout,
    SampleType, SignalRange, Transfer,
};

// Re-exports: minimal public API
pub use filter::Filter;
pub use fit::{FitMode, fit_cover_source_crop, fit_dims};
pub use pixel::{ConfigError, LobeRatio, Padding, ResizeConfig, ResizeConfigBuilder, SourceRegion};
pub use plane::PlaneResizer;
pub use resize::{ResizeError, Resizer, resize, resize_to_fit};
pub use streaming::{OrientOutput, StreamingError, StreamingResize, WorkingFormat};

pub use composite::{
    Background, BlendMode, CompositeError, NoBackground, SliceBackground, SolidBackground,
    StreamedBackground, composite_over_premul, composite_over_solid_opaque_premul,
    composite_over_solid_premul, unpremultiply_f32_row,
};

pub use zenblend::mask::{
    LinearGradientMask, MaskFill, MaskSource, MaskSpan, MaskSpans, RadialGradientMask,
    RoundedRectMask, SpanKind, mask_pixel_align,
};

// zennode node definitions
// #[cfg(feature = "zennode")]
// pub mod zennode_defs;

// Re-export how-far cancellation & progress types for downstream consumers
pub use how_far::{AsStopReason, NoPulse, Pulse, Stop, StopOnly, StopReason, Unstoppable};

// Re-export whereat types for downstream consumers
pub use whereat::{At, ResultAtExt};
