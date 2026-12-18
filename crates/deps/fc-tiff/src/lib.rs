//! In-tree `TIFF` 6.0 / `BigTIFF` codec built on [`fc_lzw`] and [`fc_deflate`].
//!
//! The crate implements the used surface from scratch: classic and `BigTIFF`
//! headers, the first image file directory ([`tags`]), strip and tile geometry
//! in chunky or planar configuration, the `None`, `LZW`, `Deflate` and
//! `PackBits` compressions, horizontal prediction, sub-byte packing, and a
//! classic-`TIFF` encoder that emits bounded strips.
//!
//! Decoding validates every offset and count against the file length with
//! checked arithmetic before allocating from untrusted values, and caps the
//! final decoded buffer at [`MAX_DECODED_BYTES`]. Malformed input is reported
//! as an [`Error`], never a panic.

#![forbid(unsafe_code)]

pub mod decoder;
pub mod encoder;
pub mod tags;

pub use decoder::{Decoder, DecodingResult, DecodingSampleType, ImageBufferLayout};
pub use tags::{ExtraSamples, Predictor, Tag};

mod compress;
mod ifd;

use std::fmt;
use std::io;

/// Cap on the final decoded sample buffer, in bytes.
pub const MAX_DECODED_BYTES: usize = 512 * 1024 * 1024;

/// Photometric interpretation of an image, combined with the sample depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorType {
    /// Grayscale (photometric 0 or 1, one sample per pixel).
    Gray(u8),
    /// Grayscale plus alpha (photometric 0 or 1, two samples per pixel).
    GrayA(u8),
    /// RGB (photometric 2, three samples per pixel).
    RGB(u8),
    /// RGB plus alpha (photometric 2, four samples per pixel).
    RGBA(u8),
    /// CMYK (photometric 5).
    CMYK(u8),
    /// Palette indices (photometric 3).
    Palette(u8),
    /// YCbCr (photometric 6).
    YCbCr(u8),
    /// CIELAB (photometric 8).
    Lab(u8),
}

/// Errors produced while parsing, decoding or encoding TIFF streams.
#[derive(Debug)]
pub enum Error {
    /// The underlying reader or writer failed.
    Io(io::Error),
    /// The stream is structurally invalid for the requested operation.
    InvalidData(String),
    /// The stream ended before a required field or block.
    Truncated,
    /// The `Compression` tag names a scheme this crate does not implement.
    UnsupportedCompression(u16),
    /// The `Predictor` tag names a scheme this crate does not implement.
    UnsupportedPredictor(u16),
    /// A required tag is absent from the image file directory.
    MissingTag(Tag),
    /// A decoded size would exceed [`MAX_DECODED_BYTES`] or another hard cap.
    LimitExceeded,
    /// The underlying LZW codec reported a failure.
    Lzw(fc_lzw::Error),
    /// The underlying DEFLATE codec reported a failure.
    Deflate(fc_deflate::Error),
}

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidData(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::InvalidData(reason) => write!(f, "invalid TIFF data: {reason}"),
            Self::Truncated => f.write_str("truncated TIFF stream"),
            Self::UnsupportedCompression(code) => {
                write!(f, "unsupported TIFF compression {code}")
            }
            Self::UnsupportedPredictor(code) => write!(f, "unsupported TIFF predictor {code}"),
            Self::MissingTag(tag) => write!(f, "missing required TIFF tag {}", tag.code()),
            Self::LimitExceeded => f.write_str("TIFF data exceeds the decoded-size limit"),
            Self::Lzw(error) => write!(f, "LZW error: {error}"),
            Self::Deflate(error) => write!(f, "DEFLATE error: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Lzw(error) => Some(error),
            Self::Deflate(error) => Some(error),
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

impl From<fc_deflate::Error> for Error {
    fn from(error: fc_deflate::Error) -> Self {
        Self::Deflate(error)
    }
}
