//! Error types and fallible allocation helpers for `fc-jxl-enc`.

use std::fmt;

/// Errors returned by JPEG XL encoding and bitstream assembly routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    /// Image dimensions are zero or exceed the encoder limit.
    InvalidDimensions { width: usize, height: usize },
    /// Input pixel slice length does not match `width * height * format.channels()`.
    InvalidBufferLength { expected: usize, actual: usize },
    /// An encoder configuration value is invalid (for example non-finite or negative distance).
    InvalidConfig(&'static str),
    /// A syntax field value cannot be represented in its ISO/IEC 18181-1 encoding.
    UnrepresentableValue(&'static str),
    /// A configured output or working-memory limit would be exceeded.
    LimitExceeded(&'static str),
    /// Allocation failed during fallible `try_reserve`.
    OutOfMemory(&'static str),
    /// Checked integer arithmetic overflowed.
    SizeOverflow,
    /// Entropy coding invariants were violated (for example invalid histogram or context map).
    InvalidEntropy(&'static str),
    /// Requested encoding feature is not implemented yet.
    Unsupported(&'static str),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid JPEG XL image dimensions {width}x{height}")
            }
            Self::InvalidBufferLength { expected, actual } => {
                write!(
                    f,
                    "invalid pixel buffer length: expected {expected} bytes, got {actual}"
                )
            }
            Self::InvalidConfig(what) => write!(f, "invalid JPEG XL encoder config: {what}"),
            Self::UnrepresentableValue(what) => {
                write!(
                    f,
                    "value cannot be represented in JPEG XL bitstream: {what}"
                )
            }
            Self::LimitExceeded(what) => write!(f, "JPEG XL encoder limit exceeded: {what}"),
            Self::OutOfMemory(what) => write!(f, "out of memory while allocating {what}"),
            Self::SizeOverflow => write!(f, "arithmetic overflow while sizing JPEG XL buffers"),
            Self::InvalidEntropy(what) => write!(f, "invalid entropy state: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported JPEG XL encoder feature: {what}"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Result alias used throughout `fc-jxl-enc`.
pub type Result<T> = std::result::Result<T, EncodeError>;

/// Allocates a `Vec<T>` with fallible `try_reserve_exact` and fills it via `value`.
pub(crate) fn try_vec_filled<T: Clone>(
    len: usize,
    value: T,
    label: &'static str,
) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| EncodeError::OutOfMemory(label))?;
    vec.resize(len, value);
    Ok(vec)
}

/// Fallibly clones `slice` into a fresh `Vec` (reserved before filling).
pub(crate) fn try_clone_slice<T: Clone>(slice: &[T], label: &'static str) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(slice.len())
        .map_err(|_| EncodeError::OutOfMemory(label))?;
    vec.extend_from_slice(slice);
    Ok(vec)
}

/// Reserves `additional` elements in `vec` fallibly.
pub(crate) fn try_reserve_exact<T>(
    vec: &mut Vec<T>,
    additional: usize,
    label: &'static str,
) -> Result<()> {
    vec.try_reserve_exact(additional)
        .map_err(|_| EncodeError::OutOfMemory(label))
}
