//! In-tree JPEG (ITU-T T.81) baseline and progressive decoder.
//!
//! Implemented from scratch against the specification: marker parsing
//! (SOI, `APPn` skipping, Adobe APP14, DQT, DHT, DRI, SOF0/SOF1/SOF2, SOS,
//! COM, restart markers, EOI), canonical Huffman entropy decoding with
//! restart-interval resynchronisation, successive-approximation spectral
//! selection and refinement for progressive scans, a separable fixed-point
//! IDCT, and nearest-neighbour upsampling of subsampled components.
//!
//! # Colour handling
//!
//! `input_colorspace` reports `Luma` for one component. For three
//! components, explicit `R,G,B` component ids (or an Adobe transform of
//! 0) mean raw RGB; everything else is JFIF YCbCr (BT.601 full range).
//! For four components, explicit `C,M,Y,K` ids mean CMYK, explicit
//! `Y,C,C,K` ids or an Adobe transform of 2 mean YCCK, an Adobe transform
//! of 0 means CMYK, and the fallback is YCCK (the libjpeg convention).
//! Explicit component-id sets take precedence over the Adobe transform
//! byte when both are present and disagree.
//!
//! Adobe CMYK/YCCK samples are stored inverted (`255 - value`); when an
//! APP14 marker with transform 0 or 2 is present the samples are inverted
//! back before conversion. CMYK converts multiplicatively
//! (`R = (255-C)(255-K)/255` and likewise for G/B); YCCK first inverts to
//! YCbCr + K and then applies the same K blending. Requesting CMYK or
//! YCCK as the *output* colour space is an explicit
//! [`Error::Unsupported`] error. Requesting `Luma` output from a colour
//! input yields the Y plane (computed from RGB for RGB/CMYK inputs).
//! Requesting `RGBA` output works for every input, including RGB.
//! When no output colour space is requested the default is `RGB` for
//! every input (luma replicated), matching the previous decoder.
//!
//! # Limits
//!
//! All sizes are checked before allocation. The frame is capped at
//! [`decoder::MAX_PIXELS`] pixels (128 Mi pixels, matching fastconv's
//! still-image cap), further narrowed by
//! [`DecoderOptions::set_max_width`] / [`DecoderOptions::set_max_height`]
//! when `decode_headers` parses the SOF segment. Buffered input is capped
//! at 512 MiB, the progressive coefficient buffer at 2^28 i16 elements,
//! and the scan count at 64 per component. Arithmetic (lossless),
//! differential, hierarchical, and arithmetic-coded JPEGs, 12-bit sample
//! precision, and 16-bit quantization tables are explicit errors, never
//! silently mis-decoded.
//!
//! In strict mode truncated entropy data, a missing restart marker, a
//! missing EOI, and invalid Huffman codes are errors. In lenient
//! (default) mode a truncated scan is padded with one-bits, mirroring
//! libjpeg's treatment of damaged streams; callers that need completeness
//! (MJPEG) check EOI themselves before decoding.

#![forbid(unsafe_code)]

mod decoder;
mod idct;

use std::fmt;
use std::io::Read;

/// JPEG colour spaces reported by the decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    /// Single-component luma.
    Luma,
    /// JFIF BT.601 full-range YCbCr.
    YCbCr,
    /// Raw RGB samples.
    RGB,
    /// Four-component CMYK.
    CMYK,
    /// YCbCr plus a K channel.
    YCCK,
    /// RGB with an opaque (`255`) alpha channel (output only).
    RGBA,
}

impl ColorSpace {
    const fn channels(self) -> usize {
        match self {
            Self::Luma => 1,
            Self::YCbCr | Self::RGB => 3,
            Self::CMYK | Self::YCCK | Self::RGBA => 4,
        }
    }
}

/// Decoder configuration (builder style, mirroring the previous `zune-jpeg`
/// option surface fastconv was written against).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecoderOptions {
    out_colorspace: Option<ColorSpace>,
    max_width: Option<usize>,
    max_height: Option<usize>,
    strict: bool,
}

impl DecoderOptions {
    /// Request an output colour space. `CMYK`/`YCCK` output is rejected
    /// with [`Error::Unsupported`] at decode time.
    #[must_use]
    pub const fn jpeg_set_out_colorspace(mut self, cs: ColorSpace) -> Self {
        self.out_colorspace = Some(cs);
        self
    }

    /// Reject frames wider than `width` pixels.
    #[must_use]
    pub const fn set_max_width(mut self, width: usize) -> Self {
        self.max_width = Some(width);
        self
    }

    /// Reject frames taller than `height` pixels.
    #[must_use]
    pub const fn set_max_height(mut self, height: usize) -> Self {
        self.max_height = Some(height);
        self
    }

    /// Enable strict mode: truncated data or a missing EOI is an error.
    #[must_use]
    pub const fn set_strict_mode(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }
}

/// Frame dimensions reported after [`JpegDecoder::decode_headers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegInfo {
    /// Frame width in pixels.
    pub width: u16,
    /// Frame height in pixels.
    pub height: u16,
}

/// Errors produced while parsing or decoding JPEG streams.
#[derive(Debug)]
pub enum Error {
    /// The underlying reader failed.
    Io(std::io::Error),
    /// The stream is structurally invalid JPEG.
    Format(&'static str),
    /// The stream exceeds a decoder resource limit.
    Limit(&'static str),
    /// The stream uses a JPEG feature this decoder does not implement.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Format(reason) => write!(formatter, "invalid JPEG: {reason}"),
            Self::Limit(reason) => write!(formatter, "JPEG exceeds decoder limit: {reason}"),
            Self::Unsupported(reason) => write!(formatter, "unsupported JPEG: {reason}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Format(_) | Self::Limit(_) | Self::Unsupported(_) => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// A JPEG decoder over any [`Read`] source. The stream is buffered (with a
/// cap) on first use so header probing and full decoding can share it and
/// scans can be re-read after `decode_headers`.
pub struct JpegDecoder<R: Read> {
    source: Option<R>,
    data: Vec<u8>,
    loaded: bool,
    options: DecoderOptions,
    header: Option<decoder::HeaderSnapshot>,
}

impl<R: Read> JpegDecoder<R> {
    /// Create a decoder with default options.
    pub fn new(source: R) -> Self {
        Self::new_with_options(source, DecoderOptions::default())
    }

    /// Create a decoder with explicit options.
    pub fn new_with_options(source: R, options: DecoderOptions) -> Self {
        Self {
            source: Some(source),
            data: Vec::new(),
            loaded: false,
            options,
            header: None,
        }
    }

    fn ensure_loaded(&mut self) -> Result<(), Error> {
        if self.loaded {
            return Ok(());
        }
        let source = self
            .source
            .take()
            .ok_or(Error::Format("decoder source already consumed"))?;
        let cap = u64::try_from(decoder::MAX_INPUT_BYTES).unwrap_or(u64::MAX);
        let mut taken = source.take(cap.saturating_add(1));
        let mut data = Vec::new();
        taken.read_to_end(&mut data)?;
        if data.len() > decoder::MAX_INPUT_BYTES {
            return Err(Error::Limit(
                "buffered JPEG input exceeds the decoder limit",
            ));
        }
        self.data = data;
        self.loaded = true;
        Ok(())
    }

    /// Parse markers up to the first scan, filling [`Self::info`]. Scan
    /// entropy data is not decoded.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the stream is not a supported JPEG, exceeds
    /// a decoder limit, or the source cannot be read.
    pub fn decode_headers(&mut self) -> Result<(), Error> {
        self.ensure_loaded()?;
        let snapshot = decoder::parse_headers(&self.data, &self.options)?;
        self.header = Some(snapshot);
        Ok(())
    }

    /// Frame dimensions, once headers have been parsed.
    pub fn info(&self) -> Option<JpegInfo> {
        self.header.map(|snapshot| snapshot.info)
    }

    /// Input colour space, once headers have been parsed.
    pub fn input_colorspace(&self) -> Option<ColorSpace> {
        self.header.map(|snapshot| snapshot.input_colorspace)
    }

    /// Bytes needed for [`Self::decode_into`] / the [`Self::decode`]
    /// result, or `None` before headers are parsed, on overflow, or when
    /// the requested output colour space is unsupported.
    pub fn output_buffer_size(&self) -> Option<usize> {
        let snapshot = self.header?;
        let output = decoder::effective_output(&self.options, snapshot.input_colorspace);
        if matches!(
            output,
            ColorSpace::CMYK | ColorSpace::YCCK | ColorSpace::YCbCr
        ) {
            return None;
        }
        usize::from(snapshot.info.width)
            .checked_mul(usize::from(snapshot.info.height))?
            .checked_mul(output.channels())
    }

    /// Decode the whole image into a fresh buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the stream is not a supported JPEG, exceeds
    /// a decoder limit, or the source cannot be read.
    pub fn decode(&mut self) -> Result<Vec<u8>, Error> {
        self.ensure_loaded()?;
        let (pixels, info, input) = decoder::decode_all(&self.data, &self.options, None)?;
        self.header = Some(decoder::HeaderSnapshot {
            info,
            input_colorspace: input,
        });
        Ok(pixels)
    }

    /// Decode the whole image into `dst`, which must hold at least
    /// [`Self::output_buffer_size`] bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the stream is not a supported JPEG, exceeds
    /// a decoder limit, the source cannot be read, or `dst` is too small.
    pub fn decode_into(&mut self, dst: &mut [u8]) -> Result<(), Error> {
        self.ensure_loaded()?;
        let (_, info, input) = decoder::decode_all(&self.data, &self.options, Some(dst))?;
        self.header = Some(decoder::HeaderSnapshot {
            info,
            input_colorspace: input,
        });
        Ok(())
    }
}
