//! In-tree JPEG XL encoder (`fc-jxl-enc`).
//!
//! A from-scratch implementation of the ISO/IEC 18181-1 codestream encoder
//! written against the format specification and cross-checked against external
//! libjxl tools (`jxlinfo`, `djxl`, `cjxl`).
//!
//! Implementation lands in phased slices:
//! - Core (PR 1): fallible LSB-first bit writer, codestream/image/frame
//!   headers, TOC writer, entropy coding (hybrid uints, canonical Huffman with
//!   simple codes, ANS with alias inverse tables, context maps), sRGB/XYB
//!   colour transforms, and validated public API/config types.
//! - Modular (PR 2): lossless and closed-loop quantized Modular encoding across
//!   `Gray8`/`GrayAlpha8`/`Rgb8`/`Rgba8`, RCT, palette, squeeze, all 14
//!   predictors including the weighted predictor, MA trees, multi-group
//!   encoding with bounded parallelism, and speed presets.
//! - `VarDCT` lossy encoding, still-image pipeline wiring, and multi-frame
//!   animation follow in subsequent slices.

#![forbid(unsafe_code)]

pub mod api;
pub mod error;

pub mod bit_writer;
pub mod color;
pub mod entropy;
pub mod frame_header;
pub mod headers;
pub mod modular;
pub mod modular_transforms;
pub mod toc;

pub use api::{EncodeConfig, PixelFormat, Speed, distance_from_quality, validate_image_input};
pub use error::{EncodeError, Result};
pub use modular::{
    EntropyMode, ModularOptions, Predictor, RctChoice, encode_modular, encode_modular_with_options,
};
