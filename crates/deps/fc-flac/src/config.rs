//! Encoder configuration.

use std::num::NonZeroUsize;

use crate::error::{Verify, VerifyError};

/// Subframe coding switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubframeCoding {
    /// Enables LPC subframes in the candidate search. Disabling it keeps
    /// only constant, fixed-predictor and verbatim subframes.
    pub use_lpc: bool,
}

impl Default for SubframeCoding {
    fn default() -> Self {
        Self { use_lpc: true }
    }
}

/// FLAC encoder settings.
///
/// The defaults are a 4096-sample block size, multithreading on, no
/// explicit worker count and LPC enabled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoder {
    /// Samples per frame (32..=32767 when verified).
    pub block_size: usize,
    /// Allows the streaming entry point to encode blocks on a worker pool
    /// (with the `par` feature enabled).
    pub multithread: bool,
    /// Worker count for parallel encoding; `None` asks for the available
    /// parallelism.
    pub workers: Option<NonZeroUsize>,
    /// Subframe coding switches.
    pub subframe_coding: SubframeCoding,
}

impl Default for Encoder {
    fn default() -> Self {
        Self {
            block_size: 4096,
            multithread: true,
            workers: None,
            subframe_coding: SubframeCoding::default(),
        }
    }
}

impl Verify for Encoder {
    fn verify(&self) -> Result<(), VerifyError> {
        if !(32..=32_767).contains(&self.block_size) {
            return Err(VerifyError::new(
                "block_size",
                format!("must be in range 32..=32767, got {}", self.block_size),
            ));
        }
        Ok(())
    }
}
