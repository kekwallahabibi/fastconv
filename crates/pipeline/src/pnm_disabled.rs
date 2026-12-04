//! Compiled-out Netpbm codec: every entry point reports the missing feature.

use std::io::Write;
use std::path::Path;

use crate::PipelineError;
use crate::decode::{DecodedFrameMeta, DecodedPixelFormat};

fn disabled(path: &Path) -> PipelineError {
    PipelineError::FeatureDisabled {
        path: path.to_path_buf(),
        component: "Netpbm",
        feature: "img-pnm",
    }
}

pub(crate) fn decode_pnm_slice_into(
    source: &Path,
    _file_bytes: &[u8],
    _pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    Err(disabled(source))
}

pub(crate) fn encode_pnm_to_writer<W: Write>(
    target: &Path,
    _pixels: &[u8],
    _decoded: DecodedFrameMeta,
    _aux_buf: &mut Vec<u8>,
    _writer: &mut W,
) -> Result<u64, PipelineError> {
    Err(disabled(target))
}
