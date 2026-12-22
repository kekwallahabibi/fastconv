//! In-tree Vorbis I encoder: pure-Rust ISO/Vorbis packet production over
//! Ogg framing from `fc-ogg`.
//!
//! `fc-vorbis` replaces the external Vorbis encoder crate. It exposes the
//! builder/encoder surface fastconv uses — planar `f32` PCM blocks in, an
//! Ogg Vorbis stream out — and writes spec-shaped packets: identification,
//! comment and setup headers, Floor1 spectral envelopes, two-pass Residue2
//! quantization, and MDCT blocks with short/long window switching.
//!
//! The reusable primitives (`mdct`, `coupling`) are public so a future
//! Vorbis decoder in the `fc-audio-demux` family can share the transforms
//! and window shapes instead of re-deriving them.

#![forbid(unsafe_code)]

mod bitpack;
mod codebook;
mod encoder;
mod floor1;
mod psy;
mod residue;
mod setup;

pub mod coupling;
pub mod mdct;

pub use encoder::{BitrateManagementStrategy, Encoder, EncoderBuilder, Error};
