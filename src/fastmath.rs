//! Transfer function re-exports from `linear-srgb`.
//!
//! All implementations now live in `linear_srgb::default`. This module provides
//! the old names for backward compatibility within the crate.

// Scalar transfer functions
pub use linear_srgb::default::bt709_to_linear;
pub use linear_srgb::default::hlg_to_linear;
pub use linear_srgb::default::linear_to_bt709 as bt709_from_linear;
pub use linear_srgb::default::linear_to_hlg as hlg_from_linear;
pub use linear_srgb::default::linear_to_pq as pq_from_linear;
pub use linear_srgb::default::pq_to_linear;
pub use linear_srgb::precise::linear_to_srgb as srgb_from_linear;
pub use linear_srgb::precise::srgb_to_linear;
