//! In-tree `GIF87a`/`GIF89a` codec built on the [`fc_lzw`] foundation.
//!
//! The crate implements the GIF surface fastconv uses, from scratch: block
//! parsing, frame iteration, deinterlacing, one-bit transparency, disposal
//! metadata, palette quantization and encoding. `LZW` itself is not
//! reimplemented here; image data goes through [`fc_lzw`] with
//! [`fc_lzw::Flavor::Gif`].
//!
//! # Decoding
//!
//! [`DecodeOptions`] configures the output color space ([`ColorOutput`]) and a
//! [`MemoryLimit`]. Every allocation derived from file data is checked against
//! that limit with checked arithmetic, so a hostile image errors instead of
//! exhausting memory. Frame iteration follows the GIF block structure:
//! [`Decoder::next_frame_info`] walks extensions up to the next image
//! descriptor, [`Decoder::read_into_buffer`] decodes the pending frame into a
//! caller buffer, and [`Decoder::read_next_frame`] allocates and decodes one
//! frame at a time.
//!
//! # Encoding
//!
//! [`Encoder`] writes `GIF89a` with an optional global color table, repeat
//! extensions, and frames carrying their own local palette. The
//! `Frame::from_*_speed` constructors quantize true-color input with median cut
//! over a 15-bit histogram; indexed input is always encoded losslessly.

#![forbid(unsafe_code)]

mod decoder;
mod encoder;
mod frame;
mod quantize;
mod subblocks;

pub use decoder::{
    ColorOutput, DecodeOptions, Decoder, DisposalMethod, FrameInfo, MemoryLimit, Repeat,
};
pub use encoder::Encoder;
pub use frame::Frame;

use std::fmt;
use std::io;

/// Errors produced while parsing, decoding or encoding GIF streams.
#[derive(Debug)]
pub enum Error {
    /// The underlying reader or writer failed.
    Io(io::Error),
    /// The stream does not start with a `GIF87a` or `GIF89a` signature.
    InvalidHeader,
    /// The stream ended in the middle of a block.
    Truncated,
    /// A palette, frame or output buffer would exceed the configured [`MemoryLimit`].
    MemoryLimitExceeded,
    /// A color table is missing, malformed, or too small for the indices.
    InvalidPalette,
    /// A frame descriptor or option combination is invalid.
    InvalidFrame,
    /// The `LZW` code stream is malformed or ends before its end code.
    InvalidCode,
    /// Structured data that does not fit a more specific variant.
    InvalidData(&'static str),
    /// The [`fc_lzw`] codec reported a failure.
    Lzw(fc_lzw::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::InvalidHeader => f.write_str("not a GIF87a or GIF89a stream"),
            Self::Truncated => f.write_str("truncated GIF stream"),
            Self::MemoryLimitExceeded => {
                f.write_str("GIF data exceeds the configured memory limit")
            }
            Self::InvalidPalette => f.write_str("invalid or missing GIF color table"),
            Self::InvalidFrame => f.write_str("invalid GIF frame descriptor"),
            Self::InvalidCode => f.write_str("invalid GIF LZW code stream"),
            Self::InvalidData(reason) => write!(f, "invalid GIF data: {reason}"),
            Self::Lzw(error) => write!(f, "LZW error: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Lzw(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            Self::Truncated
        } else {
            Self::Io(error)
        }
    }
}

impl From<fc_lzw::Error> for Error {
    fn from(error: fc_lzw::Error) -> Self {
        Self::Lzw(error)
    }
}

/// Converts a byte count into `u64` for limit checks without panicking.
pub(crate) fn byte_count(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

/// Fails with [`Error::MemoryLimitExceeded`] when `bytes` exceeds `limit`.
pub(crate) fn check_memory_limit(limit: u64, bytes: usize) -> Result<(), Error> {
    if byte_count(bytes) > limit {
        Err(Error::MemoryLimitExceeded)
    } else {
        Ok(())
    }
}
