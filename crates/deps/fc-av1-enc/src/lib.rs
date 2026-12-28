//! Pure-Rust, zero-dependency AV1 bitstream encoder (AGPL-3.0-only).
//!
//! `fc-av1-enc` replaces `rav1e` across fastconv's still AVIF, animated AVIF,
//! and CPU AV1 video encoding paths without requiring NASM or external crates.
//! It implements the AV1 Bitstream & Decoding Process Specification v1.0.0
//! (Errata 1) from scratch: OBU headers, `av1C` codec configuration,
//! multi-symbol range coding with CDF adaptation, separable integer butterfly
//! DCT/ADST/WHT transforms, intra prediction (`DC`/`V`/`H`/`SMOOTH`/`PAETH`),
//! single-reference (`LAST_FRAME`) inter prediction with diamond + half-pel
//! motion search, uniform tile parallelism, and frame-level rate control.

#![forbid(unsafe_code)]

mod bitwriter;
mod cdf;
mod coeffs;
mod ec;
mod encoder;
mod headers;
mod inter;
mod intra;
mod tables;
mod tx;
mod types;

#[cfg(test)]
mod tests;

pub use encoder::Context;
pub use types::color;
pub use types::{
    BlockSize, Config, EncoderConfig, EncoderStatus, Frame, FrameType, InvalidConfig, Packet,
    PartitionRange, PartitionSettings, Pixel, Plane, PlaneConfig, PredictionSettings, Rational,
    SceneDetectionSpeed, SegmentationLevel, SpeedSettings, TransformSettings, Tune,
};

/// Convenience re-exports matching the subset imported by fastconv callers.
pub mod prelude {
    pub use crate::color::ChromaSampling;
    pub use crate::encoder::Context;
    pub use crate::types::{
        BlockSize, Config, EncoderConfig, EncoderStatus, Frame, FrameType, InvalidConfig, Packet,
        PartitionRange, PartitionSettings, Pixel, Plane, PlaneConfig, PredictionSettings, Rational,
        SceneDetectionSpeed, SegmentationLevel, SpeedSettings, TransformSettings, Tune,
    };
}
