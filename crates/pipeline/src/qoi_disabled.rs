//! Compiled-out QOI codec: every entry point reports the missing feature.

use std::path::Path;

use crate::PipelineError;
use crate::decode::{DecodeTargetHint, DecodedFrameMeta, DecodedPixelFormat};

fn disabled(path: &Path) -> PipelineError {
    PipelineError::FeatureDisabled {
        path: path.to_path_buf(),
        component: "QOI",
        feature: "img-qoi",
    }
}

pub(crate) fn encode_qoi_into(
    target: &Path,
    _pixels: &[u8],
    _decoded: DecodedFrameMeta,
    _encoded_buf: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    Err(disabled(target))
}

pub(crate) fn decode_qoi_slice_into(
    source: &Path,
    _file_bytes: &[u8],
    _hint: DecodeTargetHint,
    _pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    Err(disabled(source))
}
