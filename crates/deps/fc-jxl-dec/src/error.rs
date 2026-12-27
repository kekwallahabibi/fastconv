//! Error type for the JPEG XL decoder.

use std::fmt;

/// Errors reported by [`crate::JxlDecoder`] and the header parsers.
///
/// Every malformed-stream condition (truncation, invalid enum values,
/// out-of-range symbols, ANS checksum mismatch, unsupported optional
/// features) is an `Err` here; the decoder never silently fabricates pixels
/// for a stream it cannot fully decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The bitstream ended before the current structure was complete.
    /// The payload is the estimated number of additional bytes required.
    OutOfBounds(usize),
    /// The ISOBMFF container signature or box structure is invalid.
    InvalidContainer,
    /// The codestream signature is not `0xFF 0x0A`.
    InvalidSignature,
    /// A field value fell outside its permitted range.
    InvalidValue(&'static str),
    /// An enum field held an unrecognised discriminant.
    InvalidEnum(u32, &'static str),
    /// Huffman table construction failed (bad code lengths or symbols).
    InvalidHuffman,
    /// An ANS histogram is malformed.
    InvalidAnsHistogram,
    /// The final ANS state does not match the expected checksum.
    AnsChecksumMismatch,
    /// A context map references clusters with holes or out-of-range values.
    InvalidContextMap(u32),
    /// A hybrid-uint configuration is invalid.
    InvalidUintConfig,
    /// LZ77 parameters are present where the format disallows them, or an
    /// LZ77 repeat was not consumed by the caller.
    Lz77Error(&'static str),
    /// A modular tree is malformed (property, predictor or size limit).
    InvalidTree(&'static str),
    /// A modular transform id or parameter is invalid.
    InvalidTransform(&'static str),
    /// The format is valid but uses a feature this decoder does not implement
    /// (for example splines or LUT-based ICC profiles); decoding stops with
    /// this error instead of producing wrong pixels.
    Unsupported(&'static str),
    /// The decoder API was used out of order (for example a pixel format was
    /// configured before the basic info event).
    ApiUsage(&'static str),
    /// A dimension or sample-count limit was exceeded.
    LimitExceeded(&'static str),
    /// Generic arithmetic overflow while validating stream-declared sizes.
    SizeOverflow,
    /// I/O error from the caller's input source.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::OutOfBounds(n) => write!(f, "not enough input data ({n} more bytes needed)"),
            Error::InvalidContainer => write!(f, "invalid JPEG XL container"),
            Error::InvalidSignature => write!(f, "invalid JPEG XL signature"),
            Error::InvalidValue(what) => write!(f, "invalid {what}"),
            Error::InvalidEnum(v, what) => write!(f, "invalid {what} value {v}"),
            Error::InvalidHuffman => write!(f, "invalid Huffman code"),
            Error::InvalidAnsHistogram => write!(f, "invalid ANS histogram"),
            Error::AnsChecksumMismatch => write!(f, "ANS checksum mismatch"),
            Error::InvalidContextMap(v) => write!(f, "invalid context map entry {v}"),
            Error::InvalidUintConfig => write!(f, "invalid hybrid uint configuration"),
            Error::Lz77Error(what) => write!(f, "LZ77 error: {what}"),
            Error::InvalidTree(what) => write!(f, "invalid modular tree: {what}"),
            Error::InvalidTransform(what) => write!(f, "invalid modular transform: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported JPEG XL feature: {what}"),
            Error::ApiUsage(what) => write!(f, "decoder API misuse: {what}"),
            Error::LimitExceeded(what) => write!(f, "{what} limit exceeded"),
            Error::SizeOverflow => write!(f, "size overflow"),
            Error::Io(msg) => write!(f, "input I/O error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;
