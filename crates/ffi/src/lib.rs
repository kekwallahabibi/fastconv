//! `UniFFI` bridge for `fastconv`.
//!
//! The library deliberately exposes the same two-stage architecture as the
//! native crates: `probe` validates external inputs exactly once and the
//! `pipeline` executes the resulting validated plan. No backend silently
//! degrades to CPU, and no external process is spawned.

// UniFFI exported functions must accept owned, FFI-convertible arguments; a
// reference to a Rust-owned `String`/record cannot cross the generated ABI.
// Every fallible export documents its single `FfiError` type in prose below.
#![allow(
    clippy::needless_pass_by_value,
    reason = "UniFFI exported functions require owned FFI-convertible arguments"
)]
#![allow(
    clippy::missing_errors_doc,
    reason = "every exported fallible function returns the documented FfiError enum"
)]

uniffi::setup_scaffolding!();

use std::fs::{self, File, OpenOptions};
use std::num::{NonZeroU32, NonZeroU64};
use std::path::{Path, PathBuf};

use fastconv_domain::{
    AnimationLoop, AudioBitDepth, AudioOptionChannels, AudioOptionSampleRate, AudioOutputFormat,
    AudioQuality, AudioRateControl, AudioTargetCodec, DomainError, FrameRange, FrameSelection,
    GpuBackend, HardwareBackend, HardwareDecodeBackend, ImageBatchItem, ImageCompression,
    ImageExecutionMode, ImageOutputFormat, ImageQuality, ResourceBudget, StackBackendRequest,
    StackFps, TargetAudioCodec, TargetVideoCodec, VideoBitrate, VideoContainerFormat, VideoQuality,
    VideoRateControl,
};
use fastconv_pipeline::{
    ExecutionContext, ExecutionObserver, NoopAudioPcmFilter, NoopSpatialFilter, NoopTemporalFilter,
    PipelineError,
};
use fastconv_probe::{
    RequestedAudioCodec, RequestedVideoCodec, ValidatedInputFd, ValidatedOutputFd, validate_fd_pair,
};

#[cfg(unix)]
use std::os::fd::BorrowedFd;

/// Errors crossing the FFI boundary. Every variant carries a human-readable
/// reason so callers never have to guess which backend or codec was rejected.
#[derive(Debug, uniffi::Error)]
pub enum FfiError {
    InvalidArgument {
        reason: String,
    },
    Io {
        reason: String,
    },
    Probe {
        reason: String,
    },
    Pipeline {
        reason: String,
    },
    Unsupported {
        reason: String,
    },
    /// The caller's observer cancelled the operation at an item/frame boundary.
    Cancelled,
    /// A codec/format was compiled out of this build; `feature` names the Cargo
    /// feature that must be enabled. Never a silent fallback.
    FeatureDisabled {
        feature: String,
        reason: String,
    },
}

impl std::fmt::Display for FfiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument { reason }
            | Self::Io { reason }
            | Self::Probe { reason }
            | Self::Pipeline { reason }
            | Self::Unsupported { reason }
            | Self::FeatureDisabled { reason, .. } => f.write_str(reason),
            Self::Cancelled => f.write_str("conversion cancelled by the caller"),
        }
    }
}

impl std::error::Error for FfiError {}

impl From<DomainError> for FfiError {
    fn from(err: DomainError) -> Self {
        match &err {
            // A valid request that this build/backend cannot satisfy is not an
            // invalid argument: surface it as Unsupported for mobile callers.
            DomainError::UnsupportedBackend { .. }
            | DomainError::UnsupportedVideoPipeline { .. }
            | DomainError::UnsupportedImagePipeline { .. }
            | DomainError::UnsupportedAudioPipeline { .. }
            | DomainError::UnsupportedStackBackend { .. } => Self::Unsupported {
                reason: err.to_string(),
            },
            _ => Self::InvalidArgument {
                reason: err.to_string(),
            },
        }
    }
}

impl From<fastconv_probe::ProbeError> for FfiError {
    fn from(err: fastconv_probe::ProbeError) -> Self {
        match &err {
            fastconv_probe::ProbeError::FeatureDisabled { feature, .. } => Self::FeatureDisabled {
                feature: (*feature).to_owned(),
                reason: err.to_string(),
            },
            _ => Self::Probe {
                reason: err.to_string(),
            },
        }
    }
}

impl From<PipelineError> for FfiError {
    fn from(err: PipelineError) -> Self {
        match &err {
            PipelineError::Cancelled => Self::Cancelled,
            PipelineError::FeatureDisabled { feature, .. } => Self::FeatureDisabled {
                feature: (*feature).to_owned(),
                reason: err.to_string(),
            },
            PipelineError::BackendNotImplemented(_) => Self::Unsupported {
                reason: err.to_string(),
            },
            _ => Self::Pipeline {
                reason: err.to_string(),
            },
        }
    }
}

impl From<std::io::Error> for FfiError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            reason: err.to_string(),
        }
    }
}

/// Validated limits mirrored into an FFI-friendly record.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct FfiResourceBudget {
    pub max_heavy_image_workers: u64,
    pub max_animation_workers: u64,
    pub max_cpu_video_file_workers: u64,
    pub max_scratch_bytes: u64,
    pub max_decoded_video_frame_pool_bytes: u64,
    pub prefer_performance_cores: bool,
}

impl FfiResourceBudget {
    pub fn validate(self) -> Result<ResourceBudget, FfiError> {
        let workers = |value: u64, field: &'static str| {
            usize::try_from(value).map_err(|_| FfiError::InvalidArgument {
                reason: format!("{field} exceeds the host usize range ({value})"),
            })
        };
        ResourceBudget::new(
            workers(self.max_heavy_image_workers, "max_heavy_image_workers")?,
            workers(self.max_animation_workers, "max_animation_workers")?,
            workers(
                self.max_cpu_video_file_workers,
                "max_cpu_video_file_workers",
            )?,
            self.max_scratch_bytes,
            self.max_decoded_video_frame_pool_bytes,
            self.prefer_performance_cores,
        )
        .map_err(FfiError::from)
    }

    fn from_domain(budget: ResourceBudget) -> Self {
        Self {
            max_heavy_image_workers: u64::try_from(budget.max_heavy_image_workers().get())
                .unwrap_or(u64::MAX),
            max_animation_workers: u64::try_from(budget.max_animation_workers().get())
                .unwrap_or(u64::MAX),
            max_cpu_video_file_workers: u64::try_from(budget.max_cpu_video_file_workers().get())
                .unwrap_or(u64::MAX),
            max_scratch_bytes: budget.max_scratch_bytes().get(),
            max_decoded_video_frame_pool_bytes: budget.max_decoded_video_frame_pool_bytes().get(),
            prefer_performance_cores: budget.prefer_performance_cores(),
        }
    }
}

/// Desktop resource budget, exposed for callers that do not need a custom cap.
#[uniffi::export]
#[must_use]
pub fn default_resource_budget() -> FfiResourceBudget {
    FfiResourceBudget::from_domain(ResourceBudget::desktop_default())
}

/// Mobile resource budget derived from the device memory reported by the host.
#[uniffi::export]
#[must_use]
pub fn mobile_resource_budget(total_memory_bytes: Option<u64>) -> FfiResourceBudget {
    let memory = total_memory_bytes.and_then(NonZeroU64::new);
    FfiResourceBudget::from_domain(ResourceBudget::mobile_preset(memory, None))
}

/// Callback interface bridged to [`fastconv_pipeline::ExecutionObserver`].
#[uniffi::export(callback_interface)]
pub trait FfiExecutionObserver: Send + Sync {
    fn on_progress(&self, completed: u64, total: Option<u64>);
    fn is_cancelled(&self) -> bool;
}

struct ObserverBridge {
    inner: Option<Box<dyn FfiExecutionObserver>>,
}

impl ExecutionObserver for ObserverBridge {
    fn is_active(&self) -> bool {
        self.inner.is_some()
    }

    fn on_progress(&self, completed: u64, total: Option<u64>) {
        if let Some(observer) = &self.inner {
            observer.on_progress(completed, total);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|observer| observer.is_cancelled())
    }
}

/// A source or target, addressed either by filesystem path or by raw FD.
///
/// On Unix a supplied FD is validated (`fd >= 0`) and safely duplicated so the
/// caller keeps ownership; the duplicate is what the conversion consumes.
/// The caller must keep the descriptor live for the whole call and pass a
/// dedicated descriptor: duplication shares the open file description and
/// therefore its cursor, so concurrent use of the same description is unsafe
/// for both the caller and the conversion. Path targets keep the pipeline's
/// staged publication semantics; FD targets are owned by the caller.
#[derive(Debug, uniffi::Enum)]
pub enum FfiMediaEndpoint {
    Path { path: String },
    Fd { fd: i32, display_name: String },
}

fn endpoint_path(endpoint: &FfiMediaEndpoint) -> Result<PathBuf, FfiError> {
    match endpoint {
        FfiMediaEndpoint::Path { path } if !path.trim().is_empty() => Ok(PathBuf::from(path)),
        FfiMediaEndpoint::Path { .. } => Err(FfiError::InvalidArgument {
            reason: "media endpoint path must not be empty".to_owned(),
        }),
        FfiMediaEndpoint::Fd { .. } => Err(FfiError::Unsupported {
            reason: "this operation requires a filesystem path endpoint; use Path".to_owned(),
        }),
    }
}

#[cfg(unix)]
fn duplicate_fd(fd: i32, display_name: &str) -> Result<(File, PathBuf), FfiError> {
    if fd < 0 {
        return Err(FfiError::InvalidArgument {
            reason: "file descriptor must be non-negative".to_owned(),
        });
    }
    if display_name.trim().is_empty() {
        return Err(FfiError::InvalidArgument {
            reason: "FD display name must not be empty".to_owned(),
        });
    }
    // SAFETY: the caller guarantees `fd` is open for the duration of this call.
    // `borrow_raw` does not take ownership; `try_clone_to_owned` duplicates it so
    // the caller keeps their descriptor and this crate owns the duplicate.
    #[allow(
        unsafe_code,
        reason = "BorrowedFd::borrow_raw wraps a caller-owned descriptor that is immediately duplicated, so the borrow cannot outlive this call"
    )]
    let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
    let owned = borrowed.try_clone_to_owned()?;
    Ok((File::from(owned), PathBuf::from(display_name)))
}

#[cfg(unix)]
struct FdPair {
    input: ValidatedInputFd,
    output: ValidatedOutputFd,
}

#[cfg(unix)]
fn resolve_fd_pair(
    source: &FfiMediaEndpoint,
    target: &FfiMediaEndpoint,
) -> Result<FdPair, FfiError> {
    let (input_file, input_label) = match source {
        FfiMediaEndpoint::Path { path } => {
            let path = PathBuf::from(path);
            (File::open(&path)?, path)
        }
        FfiMediaEndpoint::Fd { fd, display_name } => duplicate_fd(*fd, display_name)?,
    };
    let (output_file, output_label) = match target {
        FfiMediaEndpoint::Path { path } => {
            let path = PathBuf::from(path);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            // `truncate(false)` is intentional: an aliased source file must
            // never be clobbered before `validate_fd_pair` runs below. The
            // pipeline's fd staging truncates only after alias validation.
            (
                OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(&path)?,
                path,
            )
        }
        FfiMediaEndpoint::Fd { fd, display_name } => duplicate_fd(*fd, display_name)?,
    };
    let input = ValidatedInputFd::from_file(input_file, input_label)?;
    let output = ValidatedOutputFd::from_file(output_file, output_label)?;
    // Rejects a source and target that alias the same underlying file.
    validate_fd_pair(&input, &output)?;
    Ok(FdPair { input, output })
}

#[cfg(not(unix))]
fn resolve_fd_pair(_source: &FfiMediaEndpoint, _target: &FfiMediaEndpoint) -> Result<(), FfiError> {
    Err(FfiError::Unsupported {
        reason: "raw FD endpoints are only available on Unix".to_owned(),
    })
}

fn image_format(raw: Option<&str>) -> Result<Option<ImageOutputFormat>, FfiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let format = match raw.to_ascii_lowercase().as_str() {
        "webp" => ImageOutputFormat::Webp,
        "heic" | "heif" => ImageOutputFormat::Heic,
        "jpeg" | "jpg" => ImageOutputFormat::Jpeg,
        "png" => ImageOutputFormat::Png,
        "bmp" => ImageOutputFormat::Bmp,
        "qoi" => ImageOutputFormat::Qoi,
        "tiff" | "tif" => ImageOutputFormat::Tiff,
        "jxl" => ImageOutputFormat::Jxl,
        "avif" => ImageOutputFormat::Avif,
        "gif" => ImageOutputFormat::Gif,
        "ico" => ImageOutputFormat::Ico,
        "pnm" => ImageOutputFormat::Pnm,
        other => {
            return Err(FfiError::InvalidArgument {
                reason: format!("unknown image format '{other}'"),
            });
        }
    };
    Ok(Some(format))
}

fn audio_format(raw: Option<&str>) -> Result<Option<AudioOutputFormat>, FfiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let format = match raw.to_ascii_lowercase().as_str() {
        "wav" => AudioOutputFormat::Wav,
        "flac" => AudioOutputFormat::Flac,
        "opus" => AudioOutputFormat::Opus,
        "ogg" => AudioOutputFormat::Ogg,
        "mp3" => AudioOutputFormat::Mp3,
        "aac" => AudioOutputFormat::Aac,
        "m4a" => AudioOutputFormat::M4a,
        "alac" => AudioOutputFormat::Alac,
        "aiff" => AudioOutputFormat::Aiff,
        other => {
            return Err(FfiError::InvalidArgument {
                reason: format!("unknown audio format '{other}'"),
            });
        }
    };
    Ok(Some(format))
}

/// Infers an output format from an FD target's display name when the caller did
/// not specify one. Path targets get this from `probe`; FD targets must not
/// silently write WebP/WAV bytes under a misleading `.png`/`.mp3` name.
fn infer_fd_format<T>(
    label: &Path,
    parse: impl FnOnce(Option<&str>) -> Result<Option<T>, FfiError>,
) -> Result<T, FfiError> {
    let extension = label
        .extension()
        .and_then(|ext| ext.to_str())
        .ok_or_else(|| FfiError::InvalidArgument {
            reason: format!(
                "FD target '{}' has no extension; pass an explicit format",
                label.display()
            ),
        })?;
    parse(Some(extension))?.ok_or_else(|| FfiError::InvalidArgument {
        reason: format!("unknown FD target extension '{extension}'"),
    })
}

fn video_container(raw: Option<&str>) -> Result<Option<VideoContainerFormat>, FfiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    VideoContainerFormat::from_extension(raw)
        .ok_or_else(|| FfiError::InvalidArgument {
            reason: format!("unknown video container '{raw}'"),
        })
        .map(Some)
}

fn backend(raw: &str, for_stack: bool) -> Result<HardwareBackend, FfiError> {
    match raw.to_ascii_lowercase().as_str() {
        "cpu" => Ok(HardwareBackend::Cpu),
        "nvenc" => Ok(HardwareBackend::Gpu(GpuBackend::Nvenc)),
        "vaapi" => Ok(HardwareBackend::Gpu(GpuBackend::Vaapi)),
        "qsv" => Ok(HardwareBackend::Gpu(GpuBackend::Qsv)),
        "amf" => Ok(HardwareBackend::Gpu(GpuBackend::Amf)),
        "videotoolbox" => Ok(HardwareBackend::Gpu(GpuBackend::VideoToolbox)),
        "vulkan" => Ok(HardwareBackend::Gpu(GpuBackend::Vulkan)),
        "mediacodec" => Ok(HardwareBackend::Gpu(GpuBackend::MediaCodec)),
        "v4l2" => Ok(HardwareBackend::Gpu(GpuBackend::V4l2)),
        "auto" if for_stack => Ok(HardwareBackend::Cpu),
        other => Err(FfiError::InvalidArgument {
            reason: format!("unknown backend '{other}'"),
        }),
    }
}

fn decode_backend(raw: &str) -> Result<HardwareDecodeBackend, FfiError> {
    HardwareDecodeBackend::from_name(raw).ok_or_else(|| FfiError::InvalidArgument {
        reason: format!("unknown decode backend '{raw}'"),
    })
}

fn video_rate_control(
    quality: Option<u8>,
    vbitrate: Option<u32>,
) -> Result<VideoRateControl, FfiError> {
    match vbitrate {
        Some(bps) => Ok(VideoRateControl::Bitrate(VideoBitrate::new(bps)?)),
        None => Ok(VideoRateControl::Quality(VideoQuality::new(
            quality.unwrap_or(VideoQuality::DEFAULT.get()),
        )?)),
    }
}

fn compression(quality: Option<u8>, lossless: bool) -> Result<Option<ImageCompression>, FfiError> {
    if lossless {
        return Ok(Some(ImageCompression::Lossless));
    }
    match quality {
        Some(value) => Ok(Some(ImageCompression::Lossy {
            quality: ImageQuality::new(value)?,
        })),
        None => Ok(None),
    }
}

fn audio_target(codec: TargetAudioCodec) -> AudioTargetCodec {
    match codec {
        TargetAudioCodec::Aac => AudioTargetCodec::Aac,
        TargetAudioCodec::Opus => AudioTargetCodec::Opus,
        TargetAudioCodec::Mp3 => AudioTargetCodec::Mp3,
        TargetAudioCodec::Vorbis => AudioTargetCodec::Vorbis,
        TargetAudioCodec::Flac => AudioTargetCodec::Flac,
        TargetAudioCodec::Pcm => AudioTargetCodec::Pcm,
    }
}

fn audio_quality(value: Option<u8>) -> Result<AudioRateControl, FfiError> {
    match value {
        Some(value) => Ok(AudioRateControl::Quality(AudioQuality::new(value)?)),
        None => Ok(AudioRateControl::Default),
    }
}

/// Detected GPU backends and CPU summary of the current host.
#[derive(Debug, uniffi::Record)]
pub struct FfiHardwareInfo {
    pub cpu_model: String,
    pub architecture: String,
    pub backends: Vec<FfiDetectedBackend>,
}

#[derive(Debug, uniffi::Record)]
pub struct FfiDetectedBackend {
    pub name: String,
    pub capability: String,
    pub device_name: String,
    pub evidence: String,
}

#[uniffi::export]
pub fn probe_hardware() -> Result<FfiHardwareInfo, FfiError> {
    let hardware = fastconv_probe::detect_host_hardware()?;
    Ok(FfiHardwareInfo {
        cpu_model: hardware.cpu().model_name().to_owned(),
        architecture: hardware.cpu().architecture().to_owned(),
        backends: hardware
            .gpu_backends()
            .iter()
            .map(|backend| FfiDetectedBackend {
                name: backend.backend().to_string(),
                capability: backend.capability().to_string(),
                device_name: backend.device_name().to_owned(),
                evidence: backend.evidence().to_owned(),
            })
            .collect(),
    })
}

/// Compact description of a probed media file.
#[derive(Debug, uniffi::Record)]
pub struct FfiMediaInfo {
    pub kind: String,
    pub format: String,
    pub streams: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaFamily {
    Image,
    Audio,
    Video,
}

fn media_family(label: &str) -> MediaFamily {
    let extension = Path::new(label)
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "qoi" | "tif" | "tiff" | "jxl" | "avif"
        | "heic" | "heif" | "gif" | "ico" | "pnm" | "ppm" | "pgm" | "pbm" | "pam" => {
            MediaFamily::Image
        }
        "wav" | "flac" | "mp3" | "ogg" | "opus" | "aac" | "m4a" | "alac" | "aiff" => {
            MediaFamily::Audio
        }
        _ => MediaFamily::Video,
    }
}

#[uniffi::export]
pub fn probe_media(endpoint: FfiMediaEndpoint) -> Result<FfiMediaInfo, FfiError> {
    let label = match &endpoint {
        FfiMediaEndpoint::Path { path } => path.clone(),
        FfiMediaEndpoint::Fd { display_name, .. } => display_name.clone(),
    };
    let family = media_family(&label);

    #[cfg(unix)]
    if let FfiMediaEndpoint::Fd { fd, .. } = endpoint {
        let mut input =
            ValidatedInputFd::from_file(duplicate_fd(fd, &label)?.0, PathBuf::from(&label))?;
        return match family {
            MediaFamily::Image => {
                let probed = fastconv_probe::probe_image_with_alpha_fd(&mut input)?;
                Ok(FfiMediaInfo {
                    kind: "image".to_owned(),
                    format: probed.format.to_string(),
                    streams: 1,
                    width: probed.dimensions.width().get(),
                    height: probed.dimensions.height().get(),
                })
            }
            MediaFamily::Audio => {
                let probed = fastconv_probe::probe_audio_fd(&mut input)?;
                Ok(FfiMediaInfo {
                    kind: "audio".to_owned(),
                    format: format!("{:?}", probed.format),
                    streams: 1,
                    width: 0,
                    height: 0,
                })
            }
            MediaFamily::Video => {
                let probed = fastconv_probe::probe_video_fd(&mut input)?;
                Ok(FfiMediaInfo {
                    kind: "video".to_owned(),
                    format: probed.format.to_string(),
                    streams: u32::try_from(probed.streams.len()).unwrap_or(u32::MAX),
                    width: 0,
                    height: 0,
                })
            }
        };
    }

    match family {
        MediaFamily::Image => {
            let probed = fastconv_probe::probe_image_with_alpha(Path::new(&label))?;
            Ok(FfiMediaInfo {
                kind: "image".to_owned(),
                format: probed.format.to_string(),
                streams: 1,
                width: probed.dimensions.width().get(),
                height: probed.dimensions.height().get(),
            })
        }
        MediaFamily::Audio => {
            let probed = fastconv_probe::probe_audio(Path::new(&label))?;
            Ok(FfiMediaInfo {
                kind: "audio".to_owned(),
                format: format!("{:?}", probed.format),
                streams: 1,
                width: 0,
                height: 0,
            })
        }
        MediaFamily::Video => {
            let probed = fastconv_probe::probe_video(Path::new(&label))?;
            Ok(FfiMediaInfo {
                kind: "video".to_owned(),
                format: probed.format.to_string(),
                streams: u32::try_from(probed.streams.len()).unwrap_or(u32::MAX),
                width: 0,
                height: 0,
            })
        }
    }
}

/// Converts one image, by path or by FD, under an explicit resource budget.
#[allow(clippy::too_many_arguments)]
#[uniffi::export]
pub fn convert_image(
    source: FfiMediaEndpoint,
    target: FfiMediaEndpoint,
    format: Option<String>,
    quality: Option<u8>,
    lossless: bool,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let output = image_format(format.as_deref())?;
    let compression = compression(quality, lossless)?;
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    #[cfg(unix)]
    if matches!(source, FfiMediaEndpoint::Fd { .. })
        || matches!(target, FfiMediaEndpoint::Fd { .. })
    {
        let mut pair = resolve_fd_pair(&source, &target)?;
        let probed = fastconv_probe::probe_image_with_alpha_fd(&mut pair.input)?;
        let output_format = match output {
            Some(format) => format,
            None => infer_fd_format(pair.output.label(), image_format)?,
        };
        let mode = ImageExecutionMode::resolve_cpu(output_format, compression)?;
        let item = ImageBatchItem::new(
            pair.input.label().to_path_buf(),
            pair.output.label().to_path_buf(),
            probed.format,
            probed.dimensions,
        )?;
        let request = fastconv_pipeline::ImageFdRequest { item, mode };
        fastconv_pipeline::execute_image_fd(
            pair.input.file_mut(),
            pair.output.file(),
            &request,
            &ctx,
        )?;
        return Ok(format!("image fd -> {}", pair.output.label().display()));
    }

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    let plan = fastconv_probe::prepare_image_batch(
        &source_path,
        &target_path,
        compression,
        output,
        None,
        HardwareBackend::Cpu,
    )?;
    let report =
        fastconv_pipeline::execute_image_batch_with_context(&plan, &NoopSpatialFilter, &ctx)?;
    Ok(format!("{report:?}"))
}

/// Converts one audio file, by path or by FD.
#[allow(clippy::too_many_arguments)]
#[uniffi::export]
pub fn convert_audio(
    source: FfiMediaEndpoint,
    target: FfiMediaEndpoint,
    format: Option<String>,
    codec: Option<String>,
    quality: Option<u8>,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let output = audio_format(format.as_deref())?;
    let target_codec = match codec.as_deref() {
        Some(raw) => match fastconv_probe::parse_requested_audio_codec(raw)? {
            RequestedAudioCodec::Encode(codec) => Some(audio_target(codec)),
            RequestedAudioCodec::Copy | RequestedAudioCodec::Drop => {
                return Err(FfiError::InvalidArgument {
                    reason: "audio codec must name an encoder, not copy or none".to_owned(),
                });
            }
        },
        None => None,
    };
    let rate_control = audio_quality(quality)?;
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    #[cfg(unix)]
    if matches!(source, FfiMediaEndpoint::Fd { .. })
        || matches!(target, FfiMediaEndpoint::Fd { .. })
    {
        let mut pair = resolve_fd_pair(&source, &target)?;
        let probed = fastconv_probe::probe_audio_fd(&mut pair.input)?;
        let output_format = match output {
            Some(format) => format,
            None => infer_fd_format(pair.output.label(), audio_format)?,
        };
        let mode = fastconv_domain::AudioExecutionMode::resolve_with_codec(
            output_format,
            target_codec,
            HardwareBackend::Cpu,
        )?;
        let options = fastconv_domain::AudioEncodingOptions::for_codec(
            output_format,
            mode.codec(),
            rate_control,
            None::<AudioOptionSampleRate>,
            None::<AudioOptionChannels>,
            None::<AudioBitDepth>,
        )?;
        let item = fastconv_domain::AudioBatchItem::new(
            pair.input.label().to_path_buf(),
            pair.output.label().to_path_buf(),
            probed.format,
            probed.stream,
        )?;
        let request = fastconv_pipeline::AudioFdRequest {
            item,
            mode,
            options,
        };
        fastconv_pipeline::execute_audio_fd(
            pair.input.file_mut(),
            pair.output.file(),
            &request,
            &ctx,
        )?;
        return Ok(format!("audio fd -> {}", pair.output.label().display()));
    }

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    let request = fastconv_probe::AudioEncodingRequest {
        codec: target_codec,
        rate_control,
        sample_rate: None,
        channels: None,
        bit_depth: None,
        track: None,
    };
    let plan = fastconv_probe::prepare_audio_batch(
        &source_path,
        &target_path,
        output,
        None,
        HardwareBackend::Cpu,
        request,
    )?;
    let report =
        fastconv_pipeline::execute_audio_batch_with_context(&plan, &NoopAudioPcmFilter, &ctx)?;
    Ok(format!("{report:?}"))
}

/// Stream-copies one video container, by path or by FD.
#[uniffi::export]
pub fn remux_video(
    source: FfiMediaEndpoint,
    target: FfiMediaEndpoint,
    format: Option<String>,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let output = video_container(format.as_deref())?;
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    #[cfg(unix)]
    if matches!(source, FfiMediaEndpoint::Fd { .. })
        || matches!(target, FfiMediaEndpoint::Fd { .. })
    {
        let mut pair = resolve_fd_pair(&source, &target)?;
        let probed = fastconv_probe::probe_video_fd(&mut pair.input)?;
        let output_format = output.unwrap_or(probed.format);
        if !probed.format.supports_remux() || !output_format.supports_remux() {
            return Err(FfiError::Unsupported {
                reason: "animation containers cannot be stream-copied".to_owned(),
            });
        }
        let item = fastconv_domain::VideoRemuxItem::new(
            pair.input.label().to_path_buf(),
            pair.output.label().to_path_buf(),
            probed.format,
            output_format,
            probed.streams,
        );
        let request = fastconv_pipeline::VideoRemuxFdRequest { item };
        fastconv_pipeline::execute_video_remux_fd(
            pair.input.file_mut(),
            pair.output.file(),
            &request,
            &ctx,
        )?;
        return Ok(format!("video fd -> {}", pair.output.label().display()));
    }

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    let plan = fastconv_probe::prepare_video_batch(&source_path, &target_path, output, None)?;
    let report = fastconv_pipeline::execute_video_batch_with_context(&plan, &ctx)?;
    Ok(format!("{report:?}"))
}

/// Transcodes video/audio tracks between containers.
#[allow(clippy::too_many_arguments)]
#[uniffi::export]
pub fn transcode_video(
    source: FfiMediaEndpoint,
    target: FfiMediaEndpoint,
    format: Option<String>,
    vcodec: Option<String>,
    acodec: Option<String>,
    quality: Option<u8>,
    vbitrate: Option<u32>,
    backend_name: String,
    hwdecode: String,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let output = video_container(format.as_deref())?;
    let video_codec = match vcodec.as_deref() {
        None => None,
        Some("copy") => Some(RequestedVideoCodec::Copy),
        Some(raw) => Some(RequestedVideoCodec::Encode(
            TargetVideoCodec::from_name(raw).ok_or_else(|| FfiError::InvalidArgument {
                reason: format!("unknown video codec '{raw}'"),
            })?,
        )),
    };
    let audio_codec = match acodec.as_deref() {
        None => None,
        Some(raw) => Some(fastconv_probe::parse_requested_audio_codec(raw)?),
    };
    // A stream copy must not carry encoder rate control: the domain rejects
    // quality/bitrate on copy requests. `None` means the caller omitted both,
    // which is the only way to make `vcodec = "copy"` executable.
    let rate_control = match video_codec {
        Some(RequestedVideoCodec::Copy) if quality.is_none() && vbitrate.is_none() => None,
        _ => Some(video_rate_control(quality, vbitrate)?),
    };
    let backend = backend(&backend_name, false)?;
    let decode_backend = decode_backend(&hwdecode)?;
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    let options = fastconv_probe::VideoTranscodeOptions::new(
        rate_control,
        fastconv_domain::AudioEncodeOptions::default(),
    );
    let plan = fastconv_probe::prepare_video_transcode_batch_with_options(
        &source_path,
        &target_path,
        output,
        video_codec,
        audio_codec,
        options,
        backend,
        decode_backend,
        None,
    )?;
    let report = fastconv_pipeline::execute_video_transcode_batch_with_all_filters_and_context(
        &plan,
        &NoopSpatialFilter,
        &NoopTemporalFilter,
        &NoopAudioPcmFilter,
        &ctx,
    )?;
    Ok(format!("{report:?}"))
}

/// Extracts still frames from a video or animated image.
#[allow(clippy::too_many_arguments)]
#[uniffi::export]
pub fn extract_frames(
    source: FfiMediaEndpoint,
    output_dir: String,
    format: Option<String>,
    quality: Option<u8>,
    every: Option<u32>,
    start: u64,
    end: Option<u64>,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let output = image_format(format.as_deref())?.unwrap_or(ImageOutputFormat::Png);
    let compression = compression(quality, false)?;
    let selection = match every {
        Some(value) => FrameSelection::Every(NonZeroU32::new(value).ok_or_else(|| {
            FfiError::InvalidArgument {
                reason: "--every must be greater than zero".to_owned(),
            }
        })?),
        None => FrameSelection::All,
    };
    let range = FrameRange::new(start, end)?;
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    let source_path = endpoint_path(&source)?;
    let output_dir = PathBuf::from(output_dir);
    let plan = fastconv_probe::prepare_frame_extraction(
        &source_path,
        &output_dir,
        output,
        compression,
        selection,
        range,
        None,
        HardwareBackend::Cpu,
    )?;
    let report =
        fastconv_pipeline::execute_frame_extraction_with_context(&plan, &NoopSpatialFilter, &ctx)?;
    Ok(format!("{report:?}"))
}

/// Stacks still images into an animation or video container.
#[allow(clippy::too_many_arguments)]
#[uniffi::export]
pub fn stack_images(
    sources: Vec<String>,
    target: String,
    fps: f64,
    format: Option<String>,
    vcodec: Option<String>,
    quality: Option<u8>,
    backend_name: String,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let fps = StackFps::new(fps)?;
    let target_format = video_container(format.as_deref())?;
    let requested_codec = match vcodec.as_deref() {
        None => None,
        Some(raw) => {
            Some(
                TargetVideoCodec::from_name(raw).ok_or_else(|| FfiError::InvalidArgument {
                    reason: format!("unknown video codec '{raw}'"),
                })?,
            )
        }
    };
    let rate_control = video_rate_control(quality, None)?;
    let backend_raw = backend_name.to_ascii_lowercase();
    let stack_backend = if backend_raw == "auto" {
        StackBackendRequest::Auto
    } else {
        StackBackendRequest::Explicit(backend(&backend_raw, true)?)
    };
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    let paths: Vec<PathBuf> = sources.iter().map(PathBuf::from).collect();
    if paths.is_empty() {
        return Err(FfiError::InvalidArgument {
            reason: "stack_images requires at least one source".to_owned(),
        });
    }
    let hardware = fastconv_probe::detect_host_hardware()?;
    let plan = fastconv_probe::prepare_frame_sequence_with_hardware(
        &paths,
        Path::new(&target),
        fps,
        target_format,
        rate_control,
        requested_codec,
        None::<AnimationLoop>,
        None,
        stack_backend,
        false,
        Some(&hardware),
    )?;
    let report =
        fastconv_pipeline::execute_frame_sequence_with_context(&plan, &NoopSpatialFilter, &ctx)?;
    Ok(format!("{report:?}"))
}

#[cfg(test)]
mod tests {
    use super::{
        FfiError, FfiExecutionObserver, FfiMediaEndpoint, FfiResourceBudget, audio_format, backend,
        compression, decode_backend, default_resource_budget, duplicate_fd, endpoint_path,
        image_format, infer_fd_format, mobile_resource_budget, video_container, video_rate_control,
    };
    use fastconv_domain::{
        AudioOutputFormat, GpuBackend, HardwareBackend, ImageCompression, ImageOutputFormat,
    };
    #[cfg(unix)]
    use std::fs::{File, OpenOptions};
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct TestObserver {
        progress: Mutex<Vec<(u64, Option<u64>)>>,
        cancelled: Mutex<bool>,
    }

    impl FfiExecutionObserver for TestObserver {
        fn on_progress(&self, completed: u64, total: Option<u64>) {
            if let Ok(mut values) = self.progress.lock() {
                values.push((completed, total));
            }
        }

        fn is_cancelled(&self) -> bool {
            self.cancelled.lock().is_ok_and(|value| *value)
        }
    }

    #[test]
    fn unsupported_domain_errors_map_to_the_unsupported_variant() {
        use fastconv_domain::{DomainError, MediaKind};
        let err = FfiError::from(DomainError::UnsupportedBackend {
            media_kind: MediaKind::Video,
            backend: HardwareBackend::Gpu(GpuBackend::MediaCodec),
        });
        assert!(matches!(err, FfiError::Unsupported { .. }));
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn oversized_worker_counts_are_rejected_not_saturated() {
        let budget = FfiResourceBudget {
            max_heavy_image_workers: u64::MAX,
            ..default_resource_budget()
        };
        assert!(matches!(
            budget.validate(),
            Err(FfiError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn resource_budgets_validate_and_mobile_scales() {
        let desktop = default_resource_budget();
        assert!(desktop.validate().is_ok());
        let mobile = mobile_resource_budget(Some(2 * 1024 * 1024 * 1024));
        assert!(mobile.validate().is_ok());
        let invalid = FfiResourceBudget {
            max_heavy_image_workers: 0,
            ..desktop
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn endpoint_and_format_parsers_reject_unknown_values() {
        assert!(matches!(
            endpoint_path(&FfiMediaEndpoint::Path {
                path: String::new()
            }),
            Err(super::FfiError::InvalidArgument { .. })
        ));
        assert!(matches!(
            endpoint_path(&FfiMediaEndpoint::Fd {
                fd: 3,
                display_name: "in.png".to_owned()
            }),
            Err(super::FfiError::Unsupported { .. })
        ));
        assert_eq!(
            image_format(Some("heif")).ok().flatten(),
            Some(fastconv_domain::ImageOutputFormat::Heic)
        );
        assert!(image_format(Some("psd")).is_err());
        assert_eq!(
            audio_format(Some("wav")).ok().flatten(),
            Some(AudioOutputFormat::Wav)
        );
        assert_eq!(
            video_container(Some("mkv")).ok().flatten(),
            Some(fastconv_domain::VideoContainerFormat::Mkv)
        );
        assert!(matches!(
            backend("mediacodec", false),
            Ok(HardwareBackend::Gpu(GpuBackend::MediaCodec))
        ));
        assert!(matches!(
            backend("v4l2", false),
            Ok(HardwareBackend::Gpu(GpuBackend::V4l2))
        ));
        assert!(backend("magic", false).is_err());
        assert!(decode_backend("v4l2m2m").is_ok());
        assert!(decode_backend("vt").is_ok());
        assert!(matches!(
            compression(None, true).ok().flatten(),
            Some(ImageCompression::Lossless)
        ));
        assert!(video_rate_control(Some(101), None).is_err());
    }

    #[test]
    fn fd_targets_infer_output_format_from_their_display_name() {
        assert!(matches!(
            infer_fd_format(Path::new("out.png"), image_format),
            Ok(ImageOutputFormat::Png)
        ));
        assert!(matches!(
            infer_fd_format(Path::new("out.mp3"), audio_format),
            Ok(AudioOutputFormat::Mp3)
        ));
        assert!(matches!(
            infer_fd_format(Path::new("out"), image_format),
            Err(FfiError::InvalidArgument { .. })
        ));
        assert!(matches!(
            infer_fd_format(Path::new("out.psd"), image_format),
            Err(FfiError::InvalidArgument { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn duplicate_fd_rejects_negative_and_preserves_caller_ownership() -> Result<(), super::FfiError>
    {
        assert!(matches!(
            duplicate_fd(-1, "in.png"),
            Err(super::FfiError::InvalidArgument { .. })
        ));
        let file = tempfile()?;
        let (duplicate, label) = duplicate_fd(std::os::fd::AsRawFd::as_raw_fd(&file), "in.bin")?;
        assert_eq!(label, std::path::PathBuf::from("in.bin"));
        assert!(std::os::fd::AsRawFd::as_raw_fd(&duplicate) >= 0);
        // The original descriptor is still usable by the caller.
        assert!(file.metadata().is_ok());
        drop(duplicate);
        Ok(())
    }

    #[cfg(unix)]
    fn tempfile() -> Result<File, super::FfiError> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fastconv-ffi-fd-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, b"probe")?;
        let file = OpenOptions::new().read(true).open(&path)?;
        std::fs::remove_file(&path)?;
        Ok(file)
    }

    #[test]
    fn observer_bridge_forwards_progress_and_cancellation() -> Result<(), super::FfiError> {
        use super::ExecutionObserver;
        fn locked<T>(_: std::sync::PoisonError<T>) -> FfiError {
            FfiError::InvalidArgument {
                reason: "observer lock poisoned".to_owned(),
            }
        }
        let progress = Arc::new(TestObserver::default());
        let bridge = super::ObserverBridge {
            inner: Some(Box::new(ObserverClone(progress.clone()))),
        };
        bridge.on_progress(3, Some(10));
        assert_eq!(progress.progress.lock().map_err(locked)?[0], (3, Some(10)));
        assert!(!bridge.is_cancelled());
        *progress.cancelled.lock().map_err(locked)? = true;
        assert!(bridge.is_cancelled());
        Ok(())
    }

    struct ObserverClone(Arc<TestObserver>);

    impl FfiExecutionObserver for ObserverClone {
        fn on_progress(&self, completed: u64, total: Option<u64>) {
            self.0.on_progress(completed, total);
        }

        fn is_cancelled(&self) -> bool {
            self.0.is_cancelled()
        }
    }
}
