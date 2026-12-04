//! Compiled-out AVI container: every entry point reports the missing feature.

use std::fs::File;
use std::path::Path;

use crate::PipelineError;
use crate::video_container::{ContainerMedia, DemuxedMedia};

fn disabled(path: &Path) -> PipelineError {
    PipelineError::FeatureDisabled {
        path: path.to_path_buf(),
        component: "AVI",
        feature: "container-avi",
    }
}

pub(crate) fn demux_avi(path: &Path) -> Result<DemuxedMedia, PipelineError> {
    Err(disabled(path))
}

pub(crate) fn mux_avi(
    _target: &File,
    target_path: &Path,
    _media: &ContainerMedia,
) -> Result<(), PipelineError> {
    Err(disabled(target_path))
}
