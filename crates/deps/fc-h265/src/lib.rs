//! Dependency-free HEVC (ITU-T H.265) parameter-set and bitstream-framing
//! support: VPS/SPS/PPS parsing (§7.3.2, §7.3.3), Annex-B NAL splitting with
//! emulation-prevention removal, and `hvcC` parsing/generation
//! (ISO/IEC 14496-15).
//!
//! This crate covers only the parameter-set surface fastconv consumes —
//! profile/tier/level, picture dimensions and conformance-window cropping,
//! chroma format, bit depths, and the VUI colour description
//! (`video_full_range_flag` / `matrix_coeffs`). Enabling the `decoder`
//! feature adds the in-tree HEVC pixel decoder under [`dec`].
//!
//! All parsers are strict: every read is bounds-checked against the RBSP
//! length and truncated or out-of-range fields are errors, never zero-padded
//! guesses. Allocations derived from untrusted input use fallible reserves.

#![forbid(unsafe_code)]

use std::fmt;

#[cfg(feature = "decoder")]
pub mod dec;
pub mod hvcc;
pub mod nal;
pub mod ps;

mod bits;

/// Errors returned by the parameter-set and framing parsers. The `&'static
/// str` payload names the failing field so callers can map it onto their own
/// error enums without parsing display text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The RBSP ended before a required field was complete.
    Truncated(&'static str),
    /// A field carried a value outside its spec-defined range.
    Invalid(&'static str),
    /// A checked size computation overflowed.
    Overflow(&'static str),
    /// A fallible allocation failed.
    Allocation(&'static str),
}

impl Error {
    /// The static reason naming the failing field.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Truncated(reason)
            | Self::Invalid(reason)
            | Self::Overflow(reason)
            | Self::Allocation(reason) => reason,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason())
    }
}

impl std::error::Error for Error {}

/// Fallible result used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Copies `bytes` with a fallible reserve instead of the infallible
/// `to_vec` allocator path.
pub(crate) fn copy_bytes(bytes: &[u8], what: &'static str) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(bytes.len())
        .map_err(|_| Error::Allocation(what))?;
    out.extend_from_slice(bytes);
    Ok(out)
}
