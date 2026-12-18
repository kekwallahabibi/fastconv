//! In-tree PNG (RFC 2083) and APNG codec built on the [`fc_deflate`] foundation.
//!
//! The crate implements the `png` surface fastconv uses, from scratch: chunk
//! parsing, the five scanline filters, Adam7 interlacing, the standard
//! bit-depth/colour-type matrix, palette and `tRNS` expansion, 16-to-8-bit
//! stripping, and animated-PNG (`acTL`/`fcTL`/`fdAT`) frame iteration. DEFLATE
//! itself is not reimplemented here; `IDAT`/`fdAT` payloads go through
//! [`fc_deflate::zlib_decompress`] and [`fc_deflate::zlib_compress`].
//!
//! # Decoding
//!
//! [`Decoder`] validates the signature and `IHDR`, then [`Decoder::read_info`]
//! pre-scans the header chunks up to the first `IDAT`, storing `PLTE`, `tRNS`,
//! `acTL` and any `fcTL` queue. [`Reader::next_frame`] inflates one frame and
//! writes the transformed pixels into a caller buffer, row by row; for APNG the
//! frame rectangle comes from the frame control and `Reader::next_frame_info`
//! advances over a frame's payload without inflating it.
//!
//! Every length is checked arithmetic before it becomes an allocation, and
//! [`Limits`] caps decompressed bytes and auxiliary allocations, so a hostile
//! file errors instead of exhausting memory.
//!
//! # Encoding
//!
//! [`Encoder`] writes `IHDR`, an optional `acTL` immediately after it (the
//! animation pipeline patches the frame count at a fixed offset later), and
//! [`Writer`] emits one zlib stream per image or APNG frame. Fast presets use
//! the Up filter for every row; Balanced/High pick the filter with the lowest
//! per-row byte entropy. [`Writer::stream_writer_with_size`] accepts unfiltered
//! rows in arbitrary splits and emits bounded `IDAT` chunks on finish.

#![forbid(unsafe_code)]

mod decoder;
mod encoder;
mod filter;

pub use decoder::{
    AnimationControl, BlendOp, DecodeOptions, Decoder, DisposeOp, FrameControl, FrameInfo, Info,
    Limits, Reader, Trns,
};
pub use encoder::{Encoder, StreamWriter, Writer};

use std::fmt;

/// Image colour types, matching the `IHDR` colour-type codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorType {
    /// Greyscale, colour type 0.
    Grayscale,
    /// Truecolour, colour type 2.
    Rgb,
    /// Indexed-colour, colour type 3.
    Indexed,
    /// Greyscale with alpha, colour type 4.
    GrayscaleAlpha,
    /// Truecolour with alpha, colour type 6.
    Rgba,
}

impl ColorType {
    /// Samples per pixel in the PNG colour model.
    pub(crate) const fn channels(self) -> usize {
        match self {
            Self::Grayscale | Self::Indexed => 1,
            Self::GrayscaleAlpha => 2,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    /// The `IHDR` colour-type code.
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Grayscale => 0,
            Self::Rgb => 2,
            Self::Indexed => 3,
            Self::GrayscaleAlpha => 4,
            Self::Rgba => 6,
        }
    }

    /// Parses an `IHDR` colour-type code.
    pub(crate) const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Grayscale),
            2 => Some(Self::Rgb),
            3 => Some(Self::Indexed),
            4 => Some(Self::GrayscaleAlpha),
            6 => Some(Self::Rgba),
            _ => None,
        }
    }
}

/// Sample bit depths, matching the `IHDR` bit-depth codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitDepth {
    /// 1 bit per sample.
    One,
    /// 2 bits per sample.
    Two,
    /// 4 bits per sample.
    Four,
    /// 8 bits per sample.
    Eight,
    /// 16 bits per sample.
    Sixteen,
}

impl BitDepth {
    /// Bits per sample.
    pub(crate) const fn bits(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
            Self::Sixteen => 16,
        }
    }

    /// Bytes per sample once unpacked (sub-byte samples occupy one byte).
    pub(crate) const fn sample_bytes(self) -> usize {
        match self {
            Self::Sixteen => 2,
            Self::One | Self::Two | Self::Four | Self::Eight => 1,
        }
    }

    /// The `IHDR` bit-depth code.
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
            Self::Sixteen => 16,
        }
    }

    /// Parses an `IHDR` bit-depth code.
    pub(crate) const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            4 => Some(Self::Four),
            8 => Some(Self::Eight),
            16 => Some(Self::Sixteen),
            _ => None,
        }
    }
}

/// Requested decoder output transformations (bit flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Transformations(u8);

impl Transformations {
    const EXPAND_BIT: u8 = 0b01;
    const STRIP_16_BIT: u8 = 0b10;

    /// Expand palettes to RGB(A), sub-byte greyscale to 8-bit, and `tRNS` to an
    /// alpha channel.
    pub const EXPAND: Self = Self(Self::EXPAND_BIT);
    /// Strip 16-bit samples to their high byte.
    pub const STRIP_16: Self = Self(Self::STRIP_16_BIT);

    /// `EXPAND | STRIP_16`: always produce 8-bit-per-sample output.
    #[must_use]
    pub const fn normalize_to_color8() -> Self {
        Self(Self::EXPAND_BIT | Self::STRIP_16_BIT)
    }

    pub(crate) const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for Transformations {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Encoder effort presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compression {
    /// Fastest: Up filter and the fastest DEFLATE strategy.
    Fastest,
    /// Fast: Up filter and the fastest DEFLATE strategy.
    Fast,
    /// Balanced: entropy-adaptive filtering and default DEFLATE effort.
    #[default]
    Balanced,
    /// High: entropy-adaptive filtering and exhaustive DEFLATE effort.
    High,
}

/// Errors produced while parsing or decoding PNG streams.
#[derive(Debug)]
pub enum DecodingError {
    /// The underlying reader failed.
    Io(std::io::Error),
    /// The chunk stream is structurally invalid.
    Format(&'static str),
    /// A caller-supplied parameter or the stream state is invalid.
    Parameter(String),
    /// The stream would exceed the configured [`Limits`].
    LimitsExceeded,
    /// A chunk checksum did not match its contents.
    CrcMismatch {
        /// The four-byte chunk type whose CRC failed.
        chunk: [u8; 4],
    },
    /// The compressed data is not a valid zlib stream.
    Deflate(fc_deflate::Error),
}

impl fmt::Display for DecodingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Format(reason) => write!(formatter, "invalid PNG: {reason}"),
            Self::Parameter(reason) => write!(formatter, "invalid PNG parameter: {reason}"),
            Self::LimitsExceeded => {
                formatter.write_str("PNG data exceeds the configured memory limit")
            }
            Self::CrcMismatch { chunk } => write!(
                formatter,
                "CRC mismatch in {} chunk",
                String::from_utf8_lossy(chunk)
            ),
            Self::Deflate(error) => write!(formatter, "DEFLATE error: {error}"),
        }
    }
}

impl std::error::Error for DecodingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Deflate(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for DecodingError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<fc_deflate::Error> for DecodingError {
    fn from(error: fc_deflate::Error) -> Self {
        Self::Deflate(error)
    }
}

/// Errors produced while encoding PNG streams.
#[derive(Debug)]
pub enum EncodingError {
    /// The underlying writer failed.
    Io(std::io::Error),
    /// A caller-supplied parameter or the encoder state is invalid.
    Parameter(String),
    /// The requested colour/depth combination or stream state is invalid.
    Format(&'static str),
    /// The DEFLATE compressor failed.
    Deflate(fc_deflate::Error),
}

impl fmt::Display for EncodingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Parameter(reason) => write!(formatter, "invalid PNG parameter: {reason}"),
            Self::Format(reason) => write!(formatter, "invalid PNG: {reason}"),
            Self::Deflate(error) => write!(formatter, "DEFLATE error: {error}"),
        }
    }
}

impl std::error::Error for EncodingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Deflate(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for EncodingError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<fc_deflate::Error> for EncodingError {
    fn from(error: fc_deflate::Error) -> Self {
        Self::Deflate(error)
    }
}

/// Whether `color`/`depth` is a legal `IHDR` combination (RFC 2083 table 11.1).
pub(crate) const fn valid_color_depth(color: ColorType, depth: BitDepth) -> bool {
    match color {
        ColorType::Grayscale => matches!(
            depth,
            BitDepth::One | BitDepth::Two | BitDepth::Four | BitDepth::Eight | BitDepth::Sixteen
        ),
        ColorType::Rgb | ColorType::GrayscaleAlpha | ColorType::Rgba => {
            matches!(depth, BitDepth::Eight | BitDepth::Sixteen)
        }
        ColorType::Indexed => matches!(
            depth,
            BitDepth::One | BitDepth::Two | BitDepth::Four | BitDepth::Eight
        ),
    }
}

/// Bytes per pixel used by the scanline filters.
pub(crate) fn filter_bpp(color: ColorType, depth: BitDepth) -> usize {
    let bits = color
        .channels()
        .saturating_mul(usize::try_from(depth.bits()).unwrap_or(1));
    bits.div_ceil(8).max(1)
}

/// Bytes of one packed source row for `width` pixels.
pub(crate) fn row_bytes(width: usize, channels: usize, depth: BitDepth) -> Option<usize> {
    width
        .checked_mul(channels)?
        .checked_mul(usize::try_from(depth.bits()).ok()?)?
        .checked_add(7)?
        .checked_div(8)
}
