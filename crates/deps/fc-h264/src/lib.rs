//! In-tree H.264/AVC codec (ITU-T H.264) with zero external dependencies,
//! implemented from the format specification.
//!
//! The decoder handles Baseline/Main/High profile streams (CAVLC and CABAC,
//! I/P/B slices, 4x4 and 8x8 transforms, weighted prediction, MMCO DPB
//! management) producing tightly packed 8-bit planar YUV 4:2:0 frames.
//! The encoder emits Constrained-Baseline-compatible CAVLC streams
//! (I slices plus inter P slices with integer-pel motion estimation).
//!
//! Every dimension and allocation derived from untrusted input is checked
//! before use; malformed streams yield errors, never panics.

#![forbid(unsafe_code)]

use std::fmt;

#[cfg(any(feature = "decoder", feature = "encoder"))]
mod bitstream;
#[cfg(feature = "decoder")]
mod cabac;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod cavlc_dec;
#[cfg(feature = "encoder")]
mod cavlc_enc;
#[cfg(feature = "decoder")]
mod decoder;
#[cfg(feature = "encoder")]
mod encoder;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod mb;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod params;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod pic;
#[cfg(any(feature = "decoder", feature = "encoder"))]
mod reconstruct;
#[cfg(any(feature = "decoder", feature = "encoder"))]
pub(crate) mod tables;

/// One decoded picture: tightly packed planar YUV 4:2:0 samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YuvFrame {
    /// Luma width in samples.
    pub width: usize,
    /// Luma height in samples.
    pub height: usize,
    /// Luma plane, `width * height` samples (cropped to signalled size).
    pub y: Vec<u8>,
    /// Cb plane, `(width/2) * (height/2)` samples.
    pub u: Vec<u8>,
    /// Cr plane, `(width/2) * (height/2)` samples.
    pub v: Vec<u8>,
}

impl YuvFrame {
    /// A solid mid-grey frame (16 luma, 128 chroma).
    #[must_use]
    pub fn black(width: usize, height: usize) -> Self {
        let cw = width / 2;
        let ch = height / 2;
        Self {
            width,
            height,
            y: vec![16; width.saturating_mul(height)],
            u: vec![128; cw.saturating_mul(ch)],
            v: vec![128; cw.saturating_mul(ch)],
        }
    }
}

/// Borrowed, strided YUV 4:2:0 planes accepted by the encoder.
#[derive(Debug, Clone, Copy)]
pub struct YuvPlanes<'a> {
    /// Luma width in samples.
    pub width: usize,
    /// Luma height in samples.
    pub height: usize,
    /// Luma samples.
    pub y: &'a [u8],
    /// Cb samples.
    pub u: &'a [u8],
    /// Cr samples.
    pub v: &'a [u8],
    /// Luma row stride in samples.
    pub stride_y: usize,
    /// Chroma row stride in samples.
    pub stride_c: usize,
}

impl<'a> YuvPlanes<'a> {
    /// Strided planes; `None` on zero/odd geometry, short strides or short
    /// buffers (checked without overflow).
    #[must_use]
    pub fn new(
        width: usize,
        height: usize,
        y: &'a [u8],
        u: &'a [u8],
        v: &'a [u8],
        stride_y: usize,
        stride_c: usize,
    ) -> Option<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return None;
        }
        let (cw, ch) = (width / 2, height / 2);
        if stride_y < width || stride_c < cw {
            return None;
        }
        let need_y = stride_y
            .checked_mul(height.saturating_sub(1))?
            .checked_add(width)?;
        let need_c = stride_c
            .checked_mul(ch.saturating_sub(1))?
            .checked_add(cw)?;
        if y.len() < need_y || u.len() < need_c || v.len() < need_c {
            return None;
        }
        Some(Self {
            width,
            height,
            y,
            u,
            v,
            stride_y,
            stride_c,
        })
    }

    /// Borrow three tightly packed planes (stride == width).
    #[must_use]
    pub fn tight(
        width: usize,
        height: usize,
        y: &'a [u8],
        u: &'a [u8],
        v: &'a [u8],
    ) -> Option<Self> {
        Self::new(width, height, y, u, v, width, width / 2)
    }

    /// Chroma plane width.
    #[must_use]
    pub const fn chroma_width(&self) -> usize {
        self.width / 2
    }

    /// Chroma plane height.
    #[must_use]
    pub const fn chroma_height(&self) -> usize {
        self.height / 2
    }
}

/// Decoder failure. Malformed input always maps to one of these; the
/// decoder never panics on attacker-controlled bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// Bitstream ended unexpectedly.
    Truncated,
    /// A required parameter set was missing before a slice.
    MissingParameterSet,
    /// A coding tool outside the implemented subset appeared in the stream.
    Unsupported(&'static str),
    /// A bitstream invariant was violated (bad ids, impossible values, ...).
    Invalid(&'static str),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("bitstream truncated"),
            Self::MissingParameterSet => f.write_str("missing SPS/PPS"),
            Self::Unsupported(what) => write!(f, "unsupported H.264 feature: {what}"),
            Self::Invalid(what) => write!(f, "invalid H.264 bitstream: {what}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Encoder failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    /// Zero or odd picture geometry.
    InvalidGeometry,
    /// QP outside `0..=51`.
    InvalidQp,
    /// Bitrate/framerate combination cannot produce a frame budget.
    InvalidRateControl,
    /// A fallible allocation failed.
    OutOfMemory,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => f.write_str("invalid picture geometry"),
            Self::InvalidQp => f.write_str("quantization parameter out of range"),
            Self::InvalidRateControl => f.write_str("invalid rate-control parameters"),
            Self::OutOfMemory => f.write_str("allocation failed"),
        }
    }
}

impl std::error::Error for EncodeError {}

#[cfg(feature = "decoder")]
pub use decoder::Decoder;
#[cfg(feature = "encoder")]
pub use encoder::{Encoder, EncoderConfig, MemoryEstimate, Preset};
