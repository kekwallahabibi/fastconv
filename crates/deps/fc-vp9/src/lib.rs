//! In-tree VP9 decoder and encoder (profile 0/2, 4:2:0), implemented from
//! the VP9 bitstream specification. Zero external dependencies.
//!
//! The decoder is a push/pull codec (`push` a container packet, drain with
//! `next_frame`, `flush` at end of stream) mirroring the usual
//! send/receive convention. The encoder accepts tight 4:2:0 planes and
//! emits one packet per frame via `next_packet`.

#![forbid(unsafe_code)]

#[cfg(any(feature = "decoder", feature = "encoder"))]
mod bits;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod consts;
#[cfg(feature = "decoder")]
mod decode;
#[cfg(feature = "encoder")]
mod encode;
mod error;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod header;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod loopfilter;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod predict;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod probs;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod tables;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod transform;

#[cfg(feature = "decoder")]
pub use decode::Vp9Decoder;
#[cfg(feature = "encoder")]
pub use encode::{EncodedPacket, Vp9Encoder, Vp9EncoderConfig, encoder_workspace_bytes};
pub use error::{Error, Result};

/// One decoded 8-bit (or 10/12-bit little-endian u16) planar 4:2:0 frame.
#[cfg(feature = "decoder")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedFrame {
    /// Visible width in samples.
    pub width: u32,
    /// Visible height in samples.
    pub height: u32,
    /// Bits per sample: 8, 10, or 12. Above 8, plane samples are u16 LE.
    pub bit_depth: u32,
    /// Chroma subsampling in x (1 for 4:2:0).
    pub subsampling_x: u32,
    /// Chroma subsampling in y (1 for 4:2:0).
    pub subsampling_y: u32,
    /// Y, U, V planes, tightly packed rows.
    pub planes: Vec<Vec<u8>>,
    /// Bytes per row for each plane.
    pub strides: Vec<usize>,
    /// Presentation timestamp passed to `push`, carried through unchanged.
    pub pts: Option<i64>,
}
