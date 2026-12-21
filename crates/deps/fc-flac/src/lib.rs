//! Dependency-free FLAC encoder (RFC 9639) from scratch.
//!
//! `fc-flac` is fastconv's in-tree replacement for the external encoder
//! crate. It exposes the surface the pipeline uses: a pull-based
//! [`source::Source`] of interleaved PCM, [`config::Encoder`] settings
//! gated through [`error::Verify`], the streaming
//! [`encode_with_fixed_block_size`] entry point, the fixed-frame
//! [`encode_fixed_size_frame`] entry point, and the bit-representation
//! types in [`component`] serialized through [`bitsink::ByteSink`].
//!
//! Frames use exact-cost subframe selection (constant, fixed predictors,
//! optional LPC, verbatim), partitioned Rice coding with an escape path,
//! and stereo decorrelation. With the `par` feature enabled and
//! `config.multithread` set, blocks are encoded on a
//! `std::thread::scope` worker pool; the output bytes are identical to
//! the sequential path.
//!
//! The framing, CRC, MD5, LPC, Rice and predictor primitives live in
//! crate-private modules so a future decoder can reuse them.

#![forbid(unsafe_code)]

pub mod bitsink;
pub mod component;
pub mod config;
pub mod error;
pub mod source;

pub(crate) mod crc;
pub(crate) mod lpc;
pub(crate) mod md5;
pub(crate) mod predict;
pub(crate) mod rice;

mod encode;

pub use encode::{encode_fixed_size_frame, encode_with_fixed_block_size};
