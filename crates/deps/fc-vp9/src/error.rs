//! Crate-wide error type. [`Error::Again`] and [`Error::Eof`] are control-flow
//! signals for the push/pull codec loop: they mean "feed more input"
//! and "stream drained", not failures.

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors produced by the VP9 decoder and encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// More input is required before output can be produced.
    Again,
    /// End of stream: input finished and all output drained.
    Eof,
    /// The bitstream is malformed or internally inconsistent.
    InvalidData(String),
    /// Valid spec syntax this implementation does not support (e.g. profiles
    /// 1/3), reported explicitly instead of decoding wrong pixels.
    Unsupported(String),
}

impl Error {
    /// Convenience constructor for malformed bitstreams.
    #[must_use]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::InvalidData(msg.into())
    }

    /// Convenience constructor for unsupported-but-valid syntax.
    #[must_use]
    pub fn unsupported(msg: impl Into<String>) -> Self {
        Error::Unsupported(msg.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Again => f.write_str("more input required"),
            Error::Eof => f.write_str("end of stream"),
            Error::InvalidData(msg) => write!(f, "invalid VP9 data: {msg}"),
            Error::Unsupported(msg) => write!(f, "unsupported VP9 syntax: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
