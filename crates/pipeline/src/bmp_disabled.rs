//! Compiled-out BMP codec: every entry point reports the missing feature.

use std::path::Path;

use crate::PipelineError;
use crate::decode::{DecodeTargetHint, DecodedFrameMeta, DecodedPixelFormat};

pub(crate) struct BmpFrameScratch;

impl BmpFrameScratch {
    pub(crate) const fn new() -> Self {
        Self
    }

    #[allow(clippy::unused_self, reason = "mirrors the enabled BMP scratch API")]
    pub(crate) fn bytes(&self) -> &[u8] {
        &[]
    }
}

pub(crate) struct BmpInPlaceHeader {
    pub(crate) bytes: [u8; 0],
    pub(crate) len: usize,
    pub(crate) total_bytes: u64,
}

fn disabled(path: &Path) -> PipelineError {
    PipelineError::FeatureDisabled {
        path: path.to_path_buf(),
        component: "BMP",
        feature: "img-bmp",
    }
}

pub(crate) fn encode_bmp_into_frame(
    target: &Path,
    _pixels: &[u8],
    _decoded: DecodedFrameMeta,
    _frame: &mut BmpFrameScratch,
) -> Result<u64, PipelineError> {
    Err(disabled(target))
}

pub(crate) fn prepare_bmp_in_place(
    target: &Path,
    _pixels: &mut [u8],
    _decoded: DecodedFrameMeta,
    _aux_row: &mut Vec<u8>,
) -> Result<Option<BmpInPlaceHeader>, PipelineError> {
    Err(disabled(target))
}

pub(crate) fn decode_bmp_slice_into(
    source: &Path,
    _file_bytes: &[u8],
    _hint: DecodeTargetHint,
    _pixel_buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    Err(disabled(source))
}
