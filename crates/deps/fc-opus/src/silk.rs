//! SILK / Hybrid layer stub (out of Phase 1-3 scope; returns `Error::Unsupported`).

use crate::{Error, Result};

/// Returns [`Error::Unsupported`] because SILK-only and Hybrid frames are not
/// implemented in this CELT-focused release.
///
/// # Errors
///
/// Always returns [`Error::Unsupported`].
pub(crate) fn unsupported_mode(mode_name: &'static str) -> Result<usize> {
    Err(Error::Unsupported(mode_name))
}
