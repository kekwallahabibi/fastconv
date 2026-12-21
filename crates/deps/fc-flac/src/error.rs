//! Verification, source and encoding errors.

use std::error::Error as StdError;
use std::fmt;
use std::io;
use std::ops::{Deref, DerefMut};

/// A validation failure naming the component that was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyError {
    /// Name of the rejected component, as shown in the `Display` output.
    pub components: &'static str,
    /// Human-readable reason the component was rejected.
    pub reason: String,
}

impl VerifyError {
    /// Creates a verification error for `components` with `reason`.
    pub(crate) fn new(components: &'static str, reason: String) -> Self {
        Self { components, reason }
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "verification error: `{}` is not valid. reason: {}",
            self.components, self.reason
        )
    }
}

impl StdError for VerifyError {}

/// A value that has passed [`Verify::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verified<T> {
    inner: T,
}

impl<T> Verified<T> {
    /// Creates a verified wrapper. Only `Verify` implementations should call
    /// this, after validation has succeeded.
    pub(crate) fn new(inner: T) -> Self {
        Self { inner }
    }

    /// Returns the wrapped value.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.inner
    }

    /// Borrows the wrapped value.
    #[must_use]
    pub fn get(&self) -> &T {
        &self.inner
    }
}

impl<T> Deref for Verified<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T> DerefMut for Verified<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// Validation gate for encoder configuration values.
///
/// Call [`Verify::into_verified`] to turn a configuration into a
/// [`Verified`] value the encoder entry points accept.
pub trait Verify: Sized {
    /// Checks this value, returning a [`VerifyError`] if it is invalid.
    ///
    /// # Errors
    ///
    /// Returns the verification failure describing the invalid component.
    fn verify(&self) -> Result<(), VerifyError>;

    /// Validates this value and wraps it in [`Verified`] on success.
    ///
    /// On failure the original value is returned alongside the error so the
    /// caller can inspect or adjust it.
    ///
    /// # Errors
    ///
    /// Returns the original value and the [`VerifyError`] when validation
    /// fails.
    fn into_verified(self) -> Result<Verified<Self>, (Self, VerifyError)> {
        match self.verify() {
            Ok(()) => Ok(Verified::new(self)),
            Err(error) => Err((self, error)),
        }
    }
}

/// Failure reported by a [`crate::source::Source`] while filling a block.
#[derive(Debug)]
pub enum SourceError {
    /// The underlying reader failed.
    Io(io::Error),
    /// The fill request itself was malformed (for example a byte width that
    /// is not a whole sample).
    InvalidData(&'static str),
}

impl SourceError {
    /// Wraps an I/O error reported by a source reader.
    #[must_use]
    pub fn from_io_error(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl fmt::Display for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "source I/O error: {error}"),
            Self::InvalidData(reason) => write!(formatter, "invalid source data: {reason}"),
        }
    }
}

impl StdError for SourceError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidData(_) => None,
        }
    }
}

impl From<io::Error> for SourceError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Failure while encoding a FLAC stream or frame.
#[derive(Debug)]
pub enum Error {
    /// The audio source failed while being read.
    Source(SourceError),
    /// A configuration or stream-info value failed verification.
    Verify(VerifyError),
    /// A sample does not fit the signed range of its bit depth.
    SampleOutOfRange {
        /// The offending sample value.
        value: i32,
        /// The signed bit depth it was checked against.
        bits_per_sample: usize,
    },
    /// A block size outside the range a frame header can express.
    InvalidBlockSize(usize),
    /// The frame buffer held no frames to encode.
    EmptyFrame,
    /// The frame buffer channel count disagrees with the stream info.
    ChannelMismatch {
        /// Channel count declared by the stream info.
        expected: usize,
        /// Channel count carried by the frame buffer.
        actual: usize,
    },
    /// The sample count is not a whole number of interleaved frames.
    InvalidFrameLength(usize),
    /// The frame number exceeds the UTF-8 coded number range.
    FrameNumberTooLarge(usize),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(error) => write!(formatter, "{error}"),
            Self::Verify(error) => write!(formatter, "{error}"),
            Self::SampleOutOfRange {
                value,
                bits_per_sample,
            } => write!(
                formatter,
                "sample {value} is outside the signed {bits_per_sample}-bit range"
            ),
            Self::InvalidBlockSize(size) => {
                write!(formatter, "block size {size} is outside 16..=65535")
            }
            Self::EmptyFrame => formatter.write_str("frame buffer holds no frames"),
            Self::ChannelMismatch { expected, actual } => write!(
                formatter,
                "frame buffer has {actual} channels, stream info declares {expected}"
            ),
            Self::InvalidFrameLength(count) => write!(
                formatter,
                "sample count {count} is not a whole number of interleaved frames"
            ),
            Self::FrameNumberTooLarge(number) => {
                write!(formatter, "frame number {number} exceeds the coded range")
            }
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            Self::Verify(error) => Some(error),
            Self::SampleOutOfRange { .. }
            | Self::InvalidBlockSize(_)
            | Self::EmptyFrame
            | Self::ChannelMismatch { .. }
            | Self::InvalidFrameLength(_)
            | Self::FrameNumberTooLarge(_) => None,
        }
    }
}

impl From<SourceError> for Error {
    fn from(error: SourceError) -> Self {
        Self::Source(error)
    }
}

impl From<VerifyError> for Error {
    fn from(error: VerifyError) -> Self {
        Self::Verify(error)
    }
}
