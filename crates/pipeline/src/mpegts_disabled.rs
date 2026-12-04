//! Compiled-out MPEG-TS container: every entry point reports the missing feature.

use std::fs::File;
use std::path::Path;

use crate::PipelineError;
use crate::video_container::{ContainerMedia, DemuxedMedia};

fn disabled(path: &Path) -> PipelineError {
    PipelineError::FeatureDisabled {
        path: path.to_path_buf(),
        component: "MPEG-TS",
        feature: "container-mpegts",
    }
}

#[allow(dead_code, reason = "kept in sync with the enabled MPEG-TS API")]
pub(crate) fn crc32_mpeg2(_bytes: &[u8]) -> u32 {
    0
}

pub(crate) fn demux_ts(path: &Path) -> Result<DemuxedMedia, PipelineError> {
    Err(disabled(path))
}

pub(crate) fn mux_ts(
    _target: &File,
    target_path: &Path,
    _media: &ContainerMedia,
) -> Result<(), PipelineError> {
    Err(disabled(target_path))
}
