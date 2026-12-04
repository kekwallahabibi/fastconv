//! Compiled-out AIFF codec: every entry point reports the missing feature.

use std::path::Path;

use fastconv_domain::AudioBitDepth;

use crate::PipelineError;

fn disabled(path: &Path) -> PipelineError {
    PipelineError::FeatureDisabled {
        path: path.to_path_buf(),
        component: "AIFF",
        feature: "audio-aiff",
    }
}

#[allow(dead_code, reason = "kept in sync with the enabled AIFF API")]
pub(crate) fn encode_ieee80_u32(_value: u32) -> [u8; 10] {
    [0; 10]
}

pub(crate) fn aiff_header(
    path: &Path,
    _rate: u32,
    _channels: usize,
    _depth: AudioBitDepth,
    _sample_count: usize,
) -> Result<(Vec<u8>, usize), PipelineError> {
    Err(disabled(path))
}

#[allow(
    clippy::too_many_arguments,
    reason = "matches the enabled AIFF encoder signature"
)]
pub(crate) fn encode_aiff(
    path: &Path,
    _rate: u32,
    _channels: usize,
    _depth: AudioBitDepth,
    _samples_i16: &[i16],
    _samples_i32: &[i32],
    _float_samples: &[f32],
) -> Result<(), PipelineError> {
    Err(disabled(path))
}
