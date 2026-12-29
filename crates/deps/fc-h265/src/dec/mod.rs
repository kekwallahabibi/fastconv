//! In-tree HEVC (ITU-T H.265) pixel decoder behind the `decoder` feature.
//!
//! Supports Main (8-bit 4:2:0) and Main 10 (10-bit 4:2:0) bitstreams with
//! strict bounds checking, checked arithmetic, fallible allocations
//! (`try_reserve`), and caller-configurable peak memory budgets.
//!
//! Built incrementally across slices:
//! - Slice 1: normative tables, CABAC engine, slice-segment header / POC /
//!   RPS / reference-list / tile-grid derivation, picture buffers and DPB.
//! - Slice 2: intra prediction, inverse quant/transform, residual decoding,
//!   I-slice CTU decode.
//! - Slice 3: inter prediction (merge/AMVP/TMVP/AMP, 8-tap luma & 4-tap chroma
//!   interpolation, weighted prediction), deblocking, SAO, full `Decoder`.

use std::fmt;

pub mod cabac;
pub mod ctu;
pub mod deblock;
pub mod dpb;
pub mod inter;
pub mod intra;
pub mod residual;
pub mod sao;
pub mod slice;
pub mod tables;
pub mod transform;

pub use ctu::Decoder;
pub use dpb::{Dpb, DpbSlot, Frame, Picture, Plane};
pub use slice::{
    NalUnitType, PredWeightTable, RefPicListEntry, RefPicLists, RefPicSet, SliceHeader, SliceType,
    TileGrid,
};

/// Errors produced by the HEVC pixel decoder.
///
/// Kept separate from [`crate::Error`] so existing exhaustive matches on
/// parameter-set / `hvcC` errors remain unaffected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// No complete picture is currently available for output; push more data.
    Again,
    /// End of stream reached after flushing; no further pictures remain.
    Eof,
    /// Bitstream ended before a required field or slice terminated.
    Truncated(&'static str),
    /// A slice referenced a VPS/SPS/PPS that has not been supplied yet.
    MissingParameterSet,
    /// A valid HEVC coding tool outside the implemented subset was encountered.
    Unsupported(&'static str),
    /// A bitstream syntax or semantic invariant was violated.
    Invalid(&'static str),
    /// A checked arithmetic computation overflowed.
    Overflow(&'static str),
    /// A fallible memory reservation failed.
    Allocation(&'static str),
    /// Coded picture / DPB peak working set exceeded the configured budget.
    MemoryLimitExceeded,
}

impl DecodeError {
    /// Short static reason when carried by the variant.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Again => "decoder needs more input",
            Self::Eof => "end of stream",
            Self::Truncated(reason)
            | Self::Unsupported(reason)
            | Self::Invalid(reason)
            | Self::Overflow(reason)
            | Self::Allocation(reason) => reason,
            Self::MissingParameterSet => "missing VPS/SPS/PPS",
            Self::MemoryLimitExceeded => "HEVC decoder memory budget exceeded",
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason())
    }
}

impl std::error::Error for DecodeError {}

/// Fallible result type used throughout the HEVC pixel decoder.
pub type DecodeResult<T> = std::result::Result<T, DecodeError>;

impl From<crate::Error> for DecodeError {
    fn from(err: crate::Error) -> Self {
        match err {
            crate::Error::Truncated(reason) => Self::Truncated(reason),
            crate::Error::Invalid(reason) => Self::Invalid(reason),
            crate::Error::Overflow(reason) => Self::Overflow(reason),
            crate::Error::Allocation(reason) => Self::Allocation(reason),
        }
    }
}
