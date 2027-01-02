#[cfg(feature = "nvenc")]
pub(crate) mod cuda_driver;
#[cfg(any(feature = "nvenc", all(target_os = "android", feature = "mediacodec")))]
pub(crate) mod dynlib;
pub mod heic;
pub mod mediacodec;
#[cfg(feature = "nvenc")]
pub(crate) mod nv_sdk;
#[cfg(feature = "nvenc")]
pub(crate) mod nvdec;
pub mod nvenc;

use fastconv_domain::{ExecutionPlan, GpuBackend, HardwareBackend};

use crate::PipelineError;

/// Concrete GPU zero-copy execution backend entry point for video plans.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] until video GPU pipelines are
/// integrated. Never silently falls back to CPU.
pub const fn execute(backend: GpuBackend, _plan: &ExecutionPlan) -> Result<(), PipelineError> {
    Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
        backend,
    )))
}
