//! In-tree JPEG XL decoder (`fc-jxl-dec`).
//!
//! A from-scratch implementation of the ISO/IEC 18181-1 codestream and
//! ISOBMFF container decoders, written against the format specification
//! and validated against encoder-produced oracle files (libjxl `cjxl` and
//! fastconv's own JXL encoders). It implements the subset of the upstream
//! `jxl` crate API that fastconv uses, under the same `img-jxl` feature.
//!
//! Covered: naked codestreams and ISOBMFF containers (`jxlc`/`jxlp`
//! boxes, auxiliary Exif/XML boxes on request); headers (size, bit depth,
//! extra channels, colour encoding with ICC compression, orientation,
//! animation, tone mapping, preview); frame headers with all frame
//! types; TOC with section permutation; entropy coding (hybrid uints,
//! canonical Huffman including simple tables, ANS with alias tables,
//! context maps, LZ77); modular decoding (MA trees, all predictors
//! including the weighted predictor, RCT/palette/squeeze transforms,
//! global and local trees/transforms, multi-group images and passes);
//! `VarDCT` decoding (LF/HF metadata, quantisation fields and library or
//! explicit quantisation tables, coefficient orders, dequantisation,
//! DCT/identity/AFV/small transforms, colour correlation, adaptive LF
//! smoothing); restoration filters (Gaborish, EPF passes 0-2); chroma
//! and frame upsampling; XYB and YCbCr colour conversion, ICC matrix
//! profiles, animation blending with reference slots, orientation and
//! alpha association modes.
//!
//! Explicitly unsupported (errors, never silent wrong pixels): patch
//! dictionaries, splines, noise synthesis, LF-frame (`USE_LF_FRAME`)
//! reconstruction, floating-point modular samples, LUT-based ICC
//! profiles, and non-8-bit output formats.

#![forbid(unsafe_code)]

pub mod api;

mod bit_reader;
mod color;
mod decoder;
mod entropy;
mod error;
mod frame;
mod frame_header;
mod headers;
mod modular;
mod quant_library;
mod tables;
mod transforms;
mod vardct;

pub use api::*;
pub use decoder::JxlDecoder;
pub use error::{Error, Result};
