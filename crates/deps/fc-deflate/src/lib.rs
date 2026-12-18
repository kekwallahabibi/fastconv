//! Dependency-free DEFLATE (RFC 1951) compression and decompression with
//! zlib (RFC 1950) framing, CRC-32 and Adler-32.
//!
//! The crate is the in-tree foundation for the PNG and TIFF codecs. It
//! implements raw DEFLATE streams ([`inflate`], [`deflate`]) plus the zlib
//! wrapper ([`zlib_decompress`], [`zlib_compress`]) from scratch:
//!
//! - inflate decodes stored, fixed-Huffman and dynamic-Huffman blocks with a
//!   byte-refill bit reader and a 9-bit primary lookup table (secondary tables
//!   for longer codes).
//! - deflate uses an open-addressing 3-byte hash table with a previous-position
//!   chain, lazy matching for the higher levels, package-merge length-limited
//!   Huffman codes and an exact per-block cost choice between dynamic, fixed
//!   and stored blocks.
//!
//! # Slice API only
//!
//! There is deliberately no streaming `Read`/`Write` interface: no consumer
//! needs one yet (PNG `IDAT` and TIFF strips are slices), so one is not built
//! (the project's laziness rule forbids speculative layers). The consuming
//! codec entry can add streaming when a real need appears.
//!
//! # Strictness and limits
//!
//! Decompression is strict and bounded by the caller's `max_output`: output is
//! capped before every append or match copy, so a decompression bomb errors
//! with [`Error::OutputTooLarge`] instead of allocating from untrusted
//! lengths. Malformed streams never panic; every truncation and corruption
//! surfaces as an [`Error`].
//!
//! Raw [`inflate`] ignores bytes after the final block (RFC 1951 defines the
//! stream as ending there). [`zlib_decompress`] is strict about the framing:
//! it verifies the Adler-32 trailer and rejects extra bytes after it with
//! [`Error::InvalidCode`].
//!
//! # Example
//!
//! ```
//! use fc_deflate::{Compression, deflate, inflate};
//!
//! let data = b"hello hello hello hello";
//! let compressed = deflate(data, Compression::Default)?;
//! assert_eq!(inflate(&compressed, fc_deflate::DEFAULT_MAX_OUTPUT)?, data);
//! # Ok::<(), fc_deflate::Error>(())
//! ```

#![forbid(unsafe_code)]

mod bits;
mod checksum;
mod deflate;
mod huffman;
mod inflate;

pub use checksum::{adler32, adler32_update, crc32, crc32_update};
pub use deflate::{deflate, zlib_compress};
pub use inflate::{inflate, zlib_decompress};

use std::fmt;

/// Default output cap for decompression callers: 64 MiB.
pub const DEFAULT_MAX_OUTPUT: usize = 64 * 1024 * 1024;

/// Errors produced by compression and decompression.
#[derive(Debug)]
pub enum Error {
    /// Input ended before the final block, mid-symbol, or before the zlib
    /// trailer.
    Truncated,
    /// A block header used the reserved block type 3.
    InvalidBlockType,
    /// A stored block's `LEN`/`NLEN` pair was not one's complement.
    InvalidStoredLength,
    /// The zlib header was not `CM == 8`, `CINFO <= 7` or `FCHECK` valid.
    InvalidZlibHeader,
    /// The zlib header set `FDICT` (a preset dictionary is not supported).
    UnsupportedZlibHeader,
    /// Oversubscribed or invalid Huffman tree, invalid literal/length or
    /// distance symbol, or invalid code-length repeat.
    InvalidCode,
    /// A match distance exceeded the number of bytes produced so far.
    InvalidDistanceTooFar,
    /// The output would exceed the caller's `max_output`.
    OutputTooLarge,
    /// The zlib Adler-32 trailer did not match the uncompressed data.
    ChecksumMismatch,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Truncated => "truncated DEFLATE stream",
            Self::InvalidBlockType => "invalid DEFLATE block type",
            Self::InvalidStoredLength => "invalid stored block length",
            Self::InvalidZlibHeader => "invalid zlib header",
            Self::UnsupportedZlibHeader => "unsupported zlib header (preset dictionary)",
            Self::InvalidCode => "invalid Huffman code or symbol",
            Self::InvalidDistanceTooFar => "match distance beyond produced output",
            Self::OutputTooLarge => "output exceeds the caller's limit",
            Self::ChecksumMismatch => "Adler-32 checksum mismatch",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for Error {}

/// Compression effort for [`deflate`] and [`zlib_compress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compression {
    /// Stored (uncompressed) blocks only.
    Stored,
    /// Greedy matching with a short hash chain; per-block cheapest of stored,
    /// fixed or dynamic Huffman.
    Fast,
    /// Lazy matching with a moderate hash chain and dynamic Huffman blocks.
    #[default]
    Default,
    /// Lazy matching with an exhaustive hash chain and dynamic Huffman blocks.
    Best,
}
