use std::error::Error as StdError;
use std::fmt;
use std::io;

/// Failure while reading or writing a WAV stream.
#[derive(Debug)]
pub enum Error {
    /// An underlying I/O operation failed.
    Io(io::Error),
    /// The stream is not a valid RIFF/WAVE container.
    InvalidHeader(&'static str),
    /// A chunk header or its declared size is inconsistent.
    InvalidChunk(&'static str),
    /// The WAVE format tag is neither PCM nor IEEE float.
    UnsupportedFormat(u16),
    /// The sample width is not supported for the declared format.
    UnsupportedBits(u16),
    /// The requested sample type does not match the stream's format.
    InvalidSampleFormat,
    /// The sample does not fit the stream's bit depth.
    TooWide,
    /// The written sample count is not a whole number of interleaved frames.
    UnfinishedSample,
    /// A size does not fit the 32-bit RIFF fields.
    TooLarge,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidHeader(reason) => write!(f, "invalid WAV header: {reason}"),
            Self::InvalidChunk(reason) => write!(f, "invalid WAV chunk: {reason}"),
            Self::UnsupportedFormat(tag) => write!(f, "unsupported WAVE format tag {tag}"),
            Self::UnsupportedBits(bits) => write!(f, "unsupported sample width {bits} bits"),
            Self::InvalidSampleFormat => f.write_str("sample type does not match the WAV format"),
            Self::TooWide => f.write_str("sample does not fit the WAV bit depth"),
            Self::UnfinishedSample => {
                f.write_str("sample count is not a multiple of the channel count")
            }
            Self::TooLarge => f.write_str("WAV stream exceeds the 32-bit RIFF size fields"),
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
