//! Pure safe-Rust image resampling with 33 filters, streaming API, and SIMD acceleration.
//!
//! `zenresize` provides a standalone resize library extracted from the zenimage/imageflow
//! image processing pipeline. It supports:
//!
//! - 33 resampling filters (Lanczos, Robidoux, Mitchell, MagicKernelSharp, etc.)
//! - Row-at-a-time streaming API with V-first pipeline, crop, padding, masking, compositing, and 1×-RAM EXIF orientation
//! - Built-in sRGB/BT.709/PQ/HLG linear conversion and alpha premultiply/unpremultiply
//! - `u8`, `u16`, `i16`, and `f32` pixel format support (1-, 2-, 3-, and 4-channel including `GrayAlpha`), plus optional `f16` / cross-gamut conversion via the `convert` feature
//! - archmage-based SIMD (AVX2+FMA and optional AVX-512 on x86-64, NEON on AArch64, SIMD128 on WASM)
//!
//! # Quick Start
//!
//! ```
//! use zenresize::{Resizer, ResizeConfig, Filter, PixelFormat};
//!
//! // Create a 4×4 RGBA test image
//! let input_pixels = vec![128u8; 4 * 4 * 4];
//!
//! let config = ResizeConfig::builder(4, 4, 2, 2)
//!     .filter(Filter::Lanczos)
//!     .format(PixelFormat::RGBA8_SRGB)
//!     .build();
//!
//! let output = Resizer::new(&config).resize(&input_pixels);
//! assert_eq!(output.len(), 2 * 2 * 4);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(feature = "pretty-safe"), forbid(unsafe_code))]

#[cfg(any(not(feature = "std"), feature = "convert"))]
extern crate alloc;

whereat::define_at_crate_info!();

#[cfg(feature = "convert")]
mod convert;
#[cfg(feature = "convert")]
pub use convert::{ConvertResizeError, ConvertResizeLimits, ConvertedResize};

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
pub(crate) mod transfer;
#[doc(hidden)]
pub mod weights;
#[allow(dead_code)] // WIP: generic resize pipeline types
pub(crate) mod working;

#[doc(hidden)]
pub mod fastmath;
mod proven;
#[doc(hidden)]
pub mod simd;

// Re-exports from zenpixels
pub use zenpixels::{
    AlphaMode, ChannelOrder, ColorSpace, HlgMode, Orientation, PixelFormat, Primaries,
    SampleLayout, SampleType, SignalRange, Transfer,
};

// Re-exports: minimal public API
pub use filter::Filter;
pub use fit::{FitMode, fit_cover_source_crop, fit_dims};
#[allow(deprecated)]
pub use pixel::Element;
pub use pixel::{ConfigError, LobeRatio, Padding, ResizeConfig, ResizeConfigBuilder, SourceRegion};
pub use plane::PlaneResizer;
pub use resize::Resizer;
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

#[allow(deprecated)]
pub use resize::{
    resize_3ch, resize_4ch, resize_gray8, resize_hfirst_streaming, resize_hfirst_streaming_f32,
};

#[allow(deprecated)]
pub use transfer::{Bt709, Hlg, NoTransfer, Pq, Srgb, TransferCurve};

// zennode node definitions
// #[cfg(feature = "zennode")]
// pub mod zennode_defs;

// Re-export whereat types for downstream consumers
pub use whereat::{At, ResultAtExt};
