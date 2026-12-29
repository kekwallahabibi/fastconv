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
//! - `VarDCT` (PR 3): lossy XYB encoding with 8x8 DCT-II, adaptive block
//!   quantization, chroma-from-luma (`cfL`), loop-filter metadata, multi-group
//!   (`256x256`) global coordinates, ANS/Huffman AC coding, and alpha extra
//!   channels.
//! - Still-image pipeline wiring (PR 4) and multi-frame animation encoding (PR 5):
//!   `AnimationParams`, `AnimationFrame`, and `encode_animation` emitting
//!   independent Modular or `VarDCT` frames.

#![forbid(unsafe_code)]

pub mod animation;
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
pub mod vardct;
pub mod vardct_math;

pub use animation::{
    AnimationFrame, AnimationParams, animation_min_working_bytes, encode_animation,
};
pub use api::{EncodeConfig, PixelFormat, Speed, distance_from_quality, validate_image_input};
pub use error::{EncodeError, Result};
pub use modular::{
    EntropyMode, ModularOptions, Predictor, RctChoice, encode_modular, encode_modular_with_options,
};
pub use vardct::{VardctOptions, encode_vardct, encode_vardct_with_options};
