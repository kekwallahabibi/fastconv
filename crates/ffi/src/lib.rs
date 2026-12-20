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
use std::num::{NonZeroU16, NonZeroU32, NonZeroU64};
use std::path::{Path, PathBuf};

use fastconv_domain::{
    AnimationLoop, AudioOutputFormat, AudioQuality, AudioRateControl, AudioSpeedMode,
    AudioTargetCodec, DomainError, FrameRange, FrameSelection, GpuBackend, HardwareBackend,
    HardwareDecodeBackend, ImageBatchItem, ImageBatchPlan, ImageCompression, ImageExecutionMode,
    ImageFilterChain, ImageOutputFormat, ImageQuality, ResourceBudget, ScaleSpec,
    StackBackendRequest, StackFps, TargetVideoCodec, VideoBitrate, VideoContainerFormat,
    VideoFilterChain, VideoQuality, VideoRateControl, VideoTrackAction,
};
use fastconv_pipeline::{ExecutionContext, ExecutionObserver, PipelineError};
use fastconv_probe::{RequestedVideoCodec, ValidatedInputFd, ValidatedOutputFd, validate_fd_pair};

mod fx;

pub use fx::{
    FfiAudioBitDepth, FfiAudioFilter, FfiAudioOptions, FfiChromaSubsampling, FfiCompressionLevel,
    FfiCrop, FfiImageOptions, FfiPad, FfiRgbColor, FfiScale, FfiScaleFit, FfiSpatialFilter,
    FfiTemporalFilter, FfiTiffCompression, FfiVideoOptions,
};

use fx::{AudioFilterAdapter, AudioRequest, SpatialFilterAdapter, TemporalFilterAdapter};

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

/// Marker that starts Cargo's "rebuild with the '...' feature" hint.
const FEATURE_HINT: &str = "; rebuild with the '";
/// Marker that ends the Cargo feature name inside [`FEATURE_HINT`].
const FEATURE_HINT_END: char = '\'';
/// Suffix Cargo appends after the quoted feature name.
const FEATURE_HINT_SUFFIX: &str = " feature";

/// Rewrites build- and storage-internal details out of a reason string before
/// it reaches a mobile caller.
///
/// Two transformations are applied in one linear pass each (no regex):
/// Cargo's `rebuild with the '<feature>' feature` hint becomes a plain "cannot
/// process" sentence, and staging/cache paths collapse to the file name the
/// user actually chose. The structured `FfiError::FeatureDisabled::feature`
/// field is populated from the source enum and stays intact.
fn sanitize_reason(reason: &str) -> String {
    collapse_internal_paths(&strip_feature_hint(reason))
}

/// Removes Cargo's rebuild hint while keeping the human-readable prefix and
/// the file the operation was trying to process.
fn strip_feature_hint(reason: &str) -> String {
    let Some(hint_start) = reason.find(FEATURE_HINT) else {
        return reason.to_owned();
    };
    let after_hint = hint_start.saturating_add(FEATURE_HINT.len());
    let Some(hint_body) = reason.get(after_hint..) else {
        return reason.to_owned();
    };
    let Some(name_end) = hint_body.find(FEATURE_HINT_END) else {
        return reason.to_owned();
    };
    let mut remainder = hint_body.get(name_end.saturating_add(1)..).unwrap_or("");
    if let Some(stripped) = remainder.strip_prefix(FEATURE_HINT_SUFFIX) {
        remainder = stripped;
    }
    let remainder = remainder.trim_start();
    let mut out = String::with_capacity(reason.len());
    out.push_str(reason.get(..hint_start).unwrap_or(""));
    if let Some(target) = remainder.strip_prefix("to process ") {
        out.push_str("; cannot process ");
        out.push_str(target);
    } else if !remainder.is_empty() {
        out.push_str("; ");
        out.push_str(remainder);
    }
    out
}

/// Character set that ends a path token inside a human-readable reason.
const PATH_DELIMITERS: [char; 10] = ['\'', '"', ' ', '\t', '\n', '\r', ',', ';', '(', ')'];

/// Replaces internal staging/cache paths with their final path component.
fn collapse_internal_paths(reason: &str) -> String {
    let mut out = String::with_capacity(reason.len());
    let mut token_start: Option<usize> = None;
    for (index, ch) in reason.char_indices() {
        if PATH_DELIMITERS.contains(&ch) {
            if let Some(start) = token_start.take() {
                push_sanitized_token(&mut out, reason.get(start..index).unwrap_or(""));
            }
            out.push(ch);
        } else if token_start.is_none() {
            token_start = Some(index);
        }
    }
    if let Some(start) = token_start {
        push_sanitized_token(&mut out, reason.get(start..).unwrap_or(""));
    }
    out
}

fn push_sanitized_token(out: &mut String, token: &str) {
    match internal_path_name(token) {
        Some(name) => out.push_str(name),
        None => out.push_str(token),
    }
}

/// Returns the user-visible name when `token` is an internal staging or
/// Android-private path, and `None` for ordinary words.
///
/// Only paths the app itself created are redacted: the staging directory and
/// Android's private `/data/user/` or `/data/data/` app storage. A user-chosen
/// path that merely contains a `cache` component stays fully visible.
fn internal_path_name(token: &str) -> Option<&str> {
    if let Some(tail) = staging_tail(token) {
        let name = tail
            .rsplit('/')
            .find(|part| !part.is_empty())
            .unwrap_or(tail);
        // Staging files are named `input-<user name>` / `output-<user name>`;
        // show the name the user actually chose.
        let display = name
            .strip_prefix("input-")
            .or_else(|| name.strip_prefix("output-"))
            .unwrap_or(name);
        return (!display.is_empty()).then_some(display);
    }
    if token.starts_with("/data/user/") || token.starts_with("/data/data/") {
        return last_path_segment(token);
    }
    None
}

/// Returns the path after a complete `fastconv-staging` directory component.
///
/// A filename such as `my-fastconv-staging-notes.png` merely contains the
/// text, so it must not be treated as an internal staging path.
fn staging_tail(token: &str) -> Option<&str> {
    const COMPONENT: &str = "fastconv-staging";
    token.match_indices(COMPONENT).find_map(|(index, _)| {
        let starts_component = index == 0 || token.get(..index)?.ends_with('/');
        let end = index.checked_add(COMPONENT.len())?;
        let tail = token.get(end..)?;
        let ends_component = tail.is_empty() || tail.starts_with('/');
        (starts_component && ends_component).then_some(tail)
    })
}

fn last_path_segment(token: &str) -> Option<&str> {
    let segment = token.trim_end_matches('/').rsplit('/').next()?;
    (!segment.is_empty()).then_some(segment)
}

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
                reason: sanitize_reason(&err.to_string()),
            },
            _ => Self::InvalidArgument {
                reason: sanitize_reason(&err.to_string()),
            },
        }
    }
}

impl From<fastconv_domain::FilterError> for FfiError {
    fn from(err: fastconv_domain::FilterError) -> Self {
        Self::InvalidArgument {
            reason: sanitize_reason(&err.to_string()),
        }
    }
}

impl From<fastconv_filters::FilterValidationError> for FfiError {
    fn from(err: fastconv_filters::FilterValidationError) -> Self {
        Self::InvalidArgument {
            reason: sanitize_reason(&err.to_string()),
        }
    }
}

impl From<fastconv_probe::ProbeError> for FfiError {
    fn from(err: fastconv_probe::ProbeError) -> Self {
        match &err {
            fastconv_probe::ProbeError::FeatureDisabled { feature, .. } => Self::FeatureDisabled {
                feature: (*feature).to_owned(),
                reason: sanitize_reason(&err.to_string()),
            },
            // Keep the domain classification: an unsupported pipeline is not a
            // malformed argument just because probe wrapped it.
            fastconv_probe::ProbeError::InvalidDomain(domain) => Self::from(domain.clone()),
            _ => Self::Probe {
                reason: sanitize_reason(&err.to_string()),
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
                reason: sanitize_reason(&err.to_string()),
            },
            PipelineError::BackendNotImplemented(_) => Self::Unsupported {
                reason: sanitize_reason(&err.to_string()),
            },
            _ => Self::Pipeline {
                reason: sanitize_reason(&err.to_string()),
            },
        }
    }
}

impl From<std::io::Error> for FfiError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            reason: sanitize_reason(&err.to_string()),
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

/// Codecs, containers and hardware backends compiled into this build.
///
/// The snapshot comes from `fastconv_pipeline`, which derives every entry from
/// the same `cfg!(feature = ...)` predicates that gate the codec modules, so a
/// caller can never be told a format is available when it was compiled out.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiCompiledCapabilities {
    /// `all-codecs`, `mobile-99-jxl`, `mobile-99`, `mobile-99-hw` or `custom`.
    pub profile_name: String,
    pub image_inputs: Vec<String>,
    pub image_outputs: Vec<String>,
    pub audio_inputs: Vec<String>,
    pub audio_outputs: Vec<String>,
    pub video_containers: Vec<String>,
    pub video_decode_codecs: Vec<String>,
    pub video_encode_codecs: Vec<String>,
    pub animated_outputs: Vec<String>,
    pub mediacodec_compiled: bool,
    pub mediacodec_video_output_supported: bool,
    pub nvenc_compiled: bool,
}

/// Reports every codec/container/backend compiled into this build.
#[uniffi::export]
#[must_use]
pub fn compiled_capabilities() -> FfiCompiledCapabilities {
    let capabilities = fastconv_pipeline::compiled_capabilities();
    let owned = |values: Vec<&'static str>| values.into_iter().map(str::to_owned).collect();
    FfiCompiledCapabilities {
        profile_name: capabilities.profile_name.to_owned(),
        image_inputs: owned(capabilities.image_inputs),
        image_outputs: owned(capabilities.image_outputs),
        audio_inputs: owned(capabilities.audio_inputs),
        audio_outputs: owned(capabilities.audio_outputs),
        video_containers: owned(capabilities.video_containers),
        video_decode_codecs: owned(capabilities.video_decode_codecs),
        video_encode_codecs: owned(capabilities.video_encode_codecs),
        animated_outputs: owned(capabilities.animated_outputs),
        mediacodec_compiled: capabilities.mediacodec_compiled,
        mediacodec_video_output_supported: capabilities.mediacodec_video_output_supported,
        nvenc_compiled: capabilities.nvenc_compiled,
    }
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

/// Folds the alignment and max-dimension constraints of every encoded video
/// track in a plan into one `(alignment, max_dim)` pair, mirroring `fastconv-fx`.
fn video_geometry(plan: &fastconv_domain::VideoTranscodePlan) -> (u32, u32) {
    let mut encoded = plan
        .items()
        .iter()
        .filter_map(|item| match item.video_action() {
            VideoTrackAction::Encode(mode) => Some(mode.codec().as_video_codec()),
            VideoTrackAction::Copy => None,
        });
    let Some(first) = encoded.next() else {
        return codec_geometry(fastconv_domain::VideoCodec::Unknown);
    };
    encoded.fold(codec_geometry(first), |(alignment, max_dim), codec| {
        let (codec_alignment, codec_max_dim) = codec_geometry(codec);
        (alignment.max(codec_alignment), max_dim.min(codec_max_dim))
    })
}

fn codec_geometry(codec: fastconv_domain::VideoCodec) -> (u32, u32) {
    match codec {
        fastconv_domain::VideoCodec::Mjpeg => (1, 8192),
        fastconv_domain::VideoCodec::Webp => (1, 16_383),
        fastconv_domain::VideoCodec::Gif => (1, 65_535),
        fastconv_domain::VideoCodec::Heic => (1, 131_072),
        fastconv_domain::VideoCodec::Apng
        | fastconv_domain::VideoCodec::Jxl
        | fastconv_domain::VideoCodec::Avif => (1, u32::MAX),
        _ => (2, 65_535),
    }
}

fn video_rate_control(
    quality: Option<u8>,
    vbitrate: Option<u32>,
) -> Result<VideoRateControl, FfiError> {
    if quality.is_some() && vbitrate.is_some() {
        return Err(FfiError::InvalidArgument {
            reason: "cannot specify both video quality and vbitrate".to_owned(),
        });
    }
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

/// Parses a standalone `convert_audio` codec name into an encoder codec.
///
/// `copy`/`none` are stream-selection words, not encoders, and are rejected
/// with the historical exact reason (case-insensitive, trimmed). Every other
/// value delegates to the single boundary parser
/// [`fastconv_probe::parse_audio_codec`], so encoder-only codecs the
/// video-oriented `parse_requested_audio_codec` rejects — notably `alac` —
/// work here for AIFF/ALAC/M4A targets on both branches.
fn parse_standalone_audio_codec(raw: &str) -> Result<AudioTargetCodec, FfiError> {
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized == "copy" || normalized == "none" {
        return Err(FfiError::InvalidArgument {
            reason: "audio codec must name an encoder, not copy or none".to_owned(),
        });
    }
    Ok(fastconv_probe::parse_audio_codec(raw)?)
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
    /// Verified `MediaCodec` hardware encoder codecs (`h264`/`hevc`/`av1`);
    /// empty on non-Android hosts and when no hardware encoder is present.
    pub mediacodec_encode_codecs: Vec<String>,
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
        mediacodec_encode_codecs: fastconv_pipeline::gpu::mediacodec::probe_hardware_encode_codecs()
            .into_iter()
            .map(str::to_owned)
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
    /// First video stream's codec label, when the container has one.
    pub video_codec: Option<String>,
    /// Audio format/codec label, when the file carries audio.
    pub audio_codec: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaFamily {
    Image,
    Audio,
    Video,
}

/// Geometry and codec labels of the first video and audio streams.
fn stream_summary(
    streams: &[fastconv_domain::VideoStreamInfo],
) -> (u32, u32, Option<String>, Option<String>) {
    let mut width = 0;
    let mut height = 0;
    let mut video_codec = None;
    let mut audio_codec = None;
    for stream in streams {
        match stream.kind() {
            fastconv_domain::VideoStreamKind::Video => {
                video_codec.get_or_insert_with(|| stream.codec().to_string());
                if width == 0
                    && height == 0
                    && let (Some(w), Some(h)) = (stream.width(), stream.height())
                {
                    width = w.get();
                    height = h.get();
                }
            }
            fastconv_domain::VideoStreamKind::Audio => {
                audio_codec.get_or_insert_with(|| stream.codec().to_string());
            }
            _ => {}
        }
    }
    (width, height, video_codec, audio_codec)
}

/// Codec label for a probed audio track. PCM containers describe the exact
/// sample layout; compressed formats use their container/codec label.
fn audio_codec_label(
    format: fastconv_domain::AudioInputFormat,
    stream: fastconv_domain::AudioStreamInfo,
) -> String {
    let bits = stream.bits_per_sample().map_or(16, NonZeroU16::get);
    match format {
        fastconv_domain::AudioInputFormat::Wav => match stream.sample_format() {
            fastconv_domain::AudioSampleFormat::Float => format!("pcm_f{bits}le"),
            // WAV stores 8-bit PCM unsigned; wider integer PCM is signed.
            fastconv_domain::AudioSampleFormat::Int if bits == 8 => "pcm_u8".to_owned(),
            fastconv_domain::AudioSampleFormat::Int => format!("pcm_s{bits}le"),
        },
        // AIFF is big-endian by default but AIFF-C can signal little-endian
        // PCM, and the stream metadata carries no byte order: use a
        // non-specific label instead of claiming one.
        fastconv_domain::AudioInputFormat::Aiff => match stream.sample_format() {
            fastconv_domain::AudioSampleFormat::Float => format!("pcm_f{bits}"),
            fastconv_domain::AudioSampleFormat::Int => format!("pcm_s{bits}"),
        },
        other => other.to_string(),
    }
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
                    video_codec: None,
                    audio_codec: None,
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
                    video_codec: None,
                    audio_codec: Some(audio_codec_label(probed.format, probed.stream)),
                })
            }
            MediaFamily::Video => {
                let probed = fastconv_probe::probe_video_fd(&mut input)?;
                let (width, height, video_codec, audio_codec) = stream_summary(&probed.streams);
                Ok(FfiMediaInfo {
                    kind: "video".to_owned(),
                    format: probed.format.to_string(),
                    streams: u32::try_from(probed.streams.len()).unwrap_or(u32::MAX),
                    width,
                    height,
                    video_codec,
                    audio_codec,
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
                video_codec: None,
                audio_codec: None,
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
                video_codec: None,
                audio_codec: Some(audio_codec_label(probed.format, probed.stream)),
            })
        }
        MediaFamily::Video => {
            let probed = fastconv_probe::probe_video(Path::new(&label))?;
            let (width, height, video_codec, audio_codec) = stream_summary(&probed.streams);
            Ok(FfiMediaInfo {
                kind: "video".to_owned(),
                format: probed.format.to_string(),
                streams: u32::try_from(probed.streams.len()).unwrap_or(u32::MAX),
                width,
                height,
                video_codec,
                audio_codec,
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
    image_options: Option<FfiImageOptions>,
    spatial_filter: Option<FfiSpatialFilter>,
    budget: FfiResourceBudget,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let budget = budget.validate()?;
    let output = image_format(format.as_deref())?;
    let compression = compression(quality, lossless)?;
    let encode_options = image_options.map_or_else(
        fastconv_domain::ImageEncodeOptions::default,
        FfiImageOptions::to_domain,
    );
    let chain = spatial_filter
        .as_ref()
        .map(FfiSpatialFilter::validate)
        .transpose()?
        .unwrap_or_default();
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
        let mode = ImageExecutionMode::resolve_cpu_with_options(
            output_format,
            compression,
            encode_options,
        )?;
        let item = ImageBatchItem::new(
            pair.input.label().to_path_buf(),
            pair.output.label().to_path_buf(),
            probed.format,
            probed.dimensions,
        )?;
        // Apply the same post-filter dimension limits as the path API before
        // the pipeline truncates the caller's output.
        let plan = ImageBatchPlan::new(vec![item.clone()], mode, budget.max_heavy_image_workers())?;
        fastconv_filters::validate_image_batch_plan(&plan, &chain)?;
        let filter = SpatialFilterAdapter::new(chain, 1);
        let request = fastconv_pipeline::ImageFdRequest { item, mode };
        fastconv_pipeline::execute_image_fd_with_filter(
            pair.input.file_mut(),
            pair.output.file(),
            &request,
            &filter,
            &ctx,
        )?;
        return Ok(format!("image fd -> {}", pair.output.label().display()));
    }

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    let plan = fastconv_probe::prepare_image_batch_with_options(
        &source_path,
        &target_path,
        compression,
        encode_options,
        output,
        // Automatic plan sizing: the encoder-specific caps (including the
        // mobile 4K heavy-worker cap) are applied downstream in the pipeline.
        // Pre-capping here would also limit lightweight desktop formats.
        None,
        HardwareBackend::Cpu,
    )?;
    fastconv_filters::validate_image_batch_plan(&plan, &chain)?;
    let filter = SpatialFilterAdapter::new(chain, 1);
    let report = fastconv_pipeline::execute_image_batch_with_context(&plan, &filter, &ctx)?;
    Ok(format!("{report:?}"))
}

/// Bundled [`convert_audio`] arguments.
///
/// All parameters travel in one record so the `JNA`/`libffi` call carries a
/// single `RustBuffer` argument instead of one `ByValue` struct per
/// parameter: `libffi` on ARM64 undercounts the spilled stack slots of
/// many-argument calls, which corrupted trailing arguments and crashed
/// `transcode_video` on Android. The observer stays a separate parameter
/// because callback interfaces cannot be record fields.
#[derive(Debug, uniffi::Record)]
pub struct FfiConvertAudioRequest {
    pub source: FfiMediaEndpoint,
    pub target: FfiMediaEndpoint,
    pub format: Option<String>,
    pub codec: Option<String>,
    pub quality: Option<u8>,
    pub options: Option<FfiAudioOptions>,
    pub audio_filter: Option<FfiAudioFilter>,
    pub budget: FfiResourceBudget,
}

/// Converts one audio file, by path or by FD.
#[allow(
    clippy::too_many_lines,
    reason = "one exported entry point owns option validation plus the path and FD execution branches"
)]
#[uniffi::export]
pub fn convert_audio(
    request: FfiConvertAudioRequest,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let FfiConvertAudioRequest {
        source,
        target,
        format,
        codec,
        quality,
        options,
        audio_filter,
        budget,
    } = request;
    let budget = budget.validate()?;
    let output = audio_format(format.as_deref())?;
    let target_codec = match codec.as_deref() {
        Some(raw) => Some(parse_standalone_audio_codec(raw)?),
        None => None,
    };
    let options = options
        .map(FfiAudioOptions::validate)
        .transpose()?
        .unwrap_or_default();
    if options.bitrate.is_some() && quality.is_some() {
        return Err(FfiError::InvalidArgument {
            reason: "quality and bitrate_kbps are mutually exclusive".to_owned(),
        });
    }
    let rate_control = match options.bitrate {
        Some(bitrate) => AudioRateControl::Bitrate(bitrate),
        None => audio_quality(quality)?,
    };
    let audio_request = audio_filter
        .map(FfiAudioFilter::validate)
        .transpose()?
        .unwrap_or(AudioRequest {
            trim: None,
            speed: None,
            volume: fastconv_domain::VolumeGain::UNITY,
        });
    let audio_chain = audio_filter
        .map(FfiAudioFilter::audio_chain)
        .transpose()?
        .unwrap_or_default();
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    #[cfg(unix)]
    if matches!(source, FfiMediaEndpoint::Fd { .. })
        || matches!(target, FfiMediaEndpoint::Fd { .. })
    {
        // The FD probe always reads the first audio track, so any other
        // selection would be silently ignored.
        if options.track.is_some_and(|track| track != 0) {
            return Err(FfiError::Unsupported {
                reason: "the FD path always reads the first audio track; multi-track selection requires path endpoints"
                    .to_owned(),
            });
        }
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
        let encoding = fastconv_domain::AudioEncodingOptions::for_codec(
            output_format,
            mode.codec(),
            rate_control,
            options.sample_rate,
            options.channels,
            options.bit_depth,
        )?;
        let item = fastconv_domain::AudioBatchItem::new(
            pair.input.label().to_path_buf(),
            pair.output.label().to_path_buf(),
            probed.format,
            probed.stream,
        )?;
        // Validate the filter chain against the plan before the pipeline
        // truncates the caller's output.
        let plan = fastconv_domain::AudioBatchPlan::with_options(
            vec![item.clone()],
            mode,
            budget.max_heavy_image_workers(),
            encoding,
        )?;
        fastconv_filters::validate_audio_batch_plan(&plan, &audio_chain)?;
        let filter = AudioFilterAdapter::new(audio_request);
        let request = fastconv_pipeline::AudioFdRequest {
            item,
            mode,
            options: encoding,
        };
        fastconv_pipeline::execute_audio_fd_with_filter(
            pair.input.file_mut(),
            pair.output.file(),
            &request,
            &filter,
            &ctx,
        )?;
        return Ok(format!("audio fd -> {}", pair.output.label().display()));
    }

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    let request = fastconv_probe::AudioEncodingRequest {
        codec: target_codec,
        rate_control,
        sample_rate: options.sample_rate,
        channels: options.channels,
        bit_depth: options.bit_depth,
        track: options.track,
    };
    let plan = fastconv_probe::prepare_audio_batch(
        &source_path,
        &target_path,
        output,
        None,
        HardwareBackend::Cpu,
        request,
    )?;
    fastconv_filters::validate_audio_batch_plan(&plan, &audio_chain)?;
    let filter = AudioFilterAdapter::new(audio_request);
    let report = fastconv_pipeline::execute_audio_batch_with_context(&plan, &filter, &ctx)?;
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

/// Bundled [`transcode_video`] arguments; see [`FfiConvertAudioRequest`] for
/// why every parameter travels in one record instead of as separate
/// `ByValue` arguments at the `JNA`/`libffi` boundary.
#[derive(Debug, uniffi::Record)]
pub struct FfiTranscodeVideoRequest {
    pub source: FfiMediaEndpoint,
    pub target: FfiMediaEndpoint,
    pub format: Option<String>,
    pub vcodec: Option<String>,
    pub acodec: Option<String>,
    pub quality: Option<u8>,
    pub vbitrate: Option<u32>,
    pub backend_name: String,
    pub hwdecode: String,
    pub video_options: Option<FfiVideoOptions>,
    pub spatial_filter: Option<FfiSpatialFilter>,
    pub temporal_filter: Option<FfiTemporalFilter>,
    pub audio_filter: Option<FfiAudioFilter>,
    pub budget: FfiResourceBudget,
}

/// Transcodes video/audio tracks between containers.
#[allow(
    clippy::too_many_lines,
    reason = "one exported entry point reconciles every filter/option record before planning and execution"
)]
#[uniffi::export]
pub fn transcode_video(
    request: FfiTranscodeVideoRequest,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let FfiTranscodeVideoRequest {
        source,
        target,
        format,
        vcodec,
        acodec,
        quality,
        vbitrate,
        backend_name,
        hwdecode,
        video_options,
        spatial_filter,
        temporal_filter,
        audio_filter,
        budget,
    } = request;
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
    let video_options = video_options
        .map(FfiVideoOptions::validate)
        .transpose()?
        .unwrap_or_default();
    let chain = spatial_filter
        .as_ref()
        .map(FfiSpatialFilter::validate)
        .transpose()?
        .unwrap_or_default();
    let mut temporal_request = temporal_filter
        .map(FfiTemporalFilter::validate)
        .transpose()?
        .unwrap_or_default();
    let mut audio_request = audio_filter
        .map(FfiAudioFilter::validate)
        .transpose()?
        .unwrap_or(AudioRequest {
            trim: None,
            speed: None,
            volume: fastconv_domain::VolumeGain::UNITY,
        });
    // An explicit unity factor is the same as no request. Normalizing first
    // keeps it from looking like an independent tempo change (which the plan
    // validator rejects when audio is encoded) while a separate FPS resample
    // on the temporal request is preserved.
    if audio_request
        .speed
        .is_some_and(fastconv_domain::SpeedFactor::is_unity_value)
    {
        audio_request.speed = None;
    }
    if let Some(fastconv_domain::TemporalFilter::Speed { speed, output_fps }) =
        temporal_request.filter
        && speed.is_unity()
    {
        temporal_request.filter =
            output_fps.map(|fps| fastconv_domain::TemporalFilter::ResampleFps { fps });
    }

    // Whether the caller actually asked for audio processing. Captured before
    // the shared trim is folded in: a video-only trim is not an audio filter.
    let audio_filter_requested = audio_request.trim.is_some()
        || audio_request.speed.is_some()
        || !audio_request.volume.is_unity();
    // One trim drives both tracks: the pipeline derives the audio window from
    // the video timeline, so two different ranges would desynchronise them.
    let trim = match (temporal_request.trim, audio_request.trim) {
        (Some(video), Some(audio)) if video != audio => {
            return Err(FfiError::InvalidArgument {
                reason: format!(
                    "temporal trim {video} and audio trim {audio} must match: one trim drives both tracks"
                ),
            });
        }
        (video, audio) => video.or(audio),
    };
    temporal_request.trim = trim;
    audio_request.trim = trim;
    // The temporal clock supplies the audio speed, so an independent audio
    // speed would be silently overridden.
    if let Some(audio_speed) = audio_request.speed {
        match temporal_request.filter {
            Some(fastconv_domain::TemporalFilter::Speed { speed, .. })
                if (speed.get() - audio_speed).abs() <= f64::EPSILON => {}
            Some(fastconv_domain::TemporalFilter::Speed { speed, .. }) => {
                return Err(FfiError::InvalidArgument {
                    reason: format!(
                        "audio speed {audio_speed} conflicts with the video speed {}",
                        speed.get()
                    ),
                });
            }
            _ => {
                return Err(FfiError::InvalidArgument {
                    reason: "audio speed requires a matching temporal speed: the video clock drives audio timing"
                        .to_owned(),
                });
            }
        }
    }

    let mut video_chain = VideoFilterChain::new(
        None,
        fastconv_domain::ResizeAlgorithm::Lanczos3,
        temporal_request.filter,
        AudioSpeedMode::PreservePitch,
    )
    .with_image_filters(chain);
    if let Some(trim) = temporal_request.trim {
        video_chain = video_chain.with_trim(trim);
    }
    // Audio gain belongs to the audio chain and adapter only: putting it on the
    // video chain makes a pure `vcodec = "copy"` request look like it needs
    // video filtering.
    let audio_chain = audio_filter
        .map(FfiAudioFilter::audio_chain)
        .transpose()?
        .unwrap_or_default();
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    let source_path = endpoint_path(&source)?;
    let target_path = endpoint_path(&target)?;
    // Reject a forced NVDEC + pixel-filter combination before any hardware is
    // probed, so a host without NVDEC fails with the same deterministic error.
    fastconv_filters::validate_forced_nvdec(decode_backend, &video_chain, &target_path)?;
    let mut options = fastconv_probe::VideoTranscodeOptions::new(rate_control, video_options.audio);
    if let Some(loop_count) = video_options.loop_count {
        options = options.with_loop_count(loop_count);
    }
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
    fastconv_filters::validate_video_transcode_plan(&plan, &video_chain, &audio_chain)?;
    // An active audio filter with no audio output would be silently discarded.
    if audio_filter_requested
        && plan
            .items()
            .iter()
            .any(|item| item.audio_action() == fastconv_domain::AudioTrackAction::Drop)
    {
        return Err(FfiError::InvalidArgument {
            reason: "audio filters cannot be applied when the plan drops the audio track; remove the filter or keep the audio".to_owned(),
        });
    }
    // A video-only item records an audio encode action, but execution creates
    // no audio job, so a requested filter would never run. Every item must have
    // audio the pipeline can actually retain and process (the demuxers skip
    // unsupported source codecs like AC-3, which probe maps to Unknown).
    let all_items_have_audio = plan.items().iter().all(|item| {
        item.external_audio().is_some()
            || item.streams().iter().any(|stream| {
                stream.kind() == fastconv_domain::VideoStreamKind::Audio
                    && stream.codec().is_audio()
            })
    });
    if audio_filter_requested && !all_items_have_audio {
        return Err(FfiError::InvalidArgument {
            reason: "audio filters were requested but a source item has no audio track to filter"
                .to_owned(),
        });
    }
    let (alignment, _max_dim) = video_geometry(&plan);
    let spatial = SpatialFilterAdapter::new(chain, alignment);
    let temporal = TemporalFilterAdapter::new(temporal_request);
    // Match `fastconv-fx`: install the audio adapter only when something is
    // actually requested, so an untouched audio track keeps the historical
    // decode/resample/encode path instead of a clamp-only filter pass.
    let audio_filter_active = temporal_request.is_active()
        || audio_request.trim.is_some()
        || audio_request.speed.is_some()
        || !audio_request.volume.is_unity();
    let audio = if audio_filter_active {
        // Bound scratch admission by the speed the temporal clock can emit;
        // an FPS-only request never creates a speed processor.
        let audio_speed_bound = match temporal_request.filter {
            Some(fastconv_domain::TemporalFilter::Speed { speed, .. }) => speed.get(),
            // A conform changes tempo by the unknown source/target fps ratio.
            Some(fastconv_domain::TemporalFilter::ConformFps { .. }) => {
                fastconv_domain::SpeedFactor::MAX
            }
            _ => 1.0,
        };
        AudioFilterAdapter::for_video(audio_request, audio_speed_bound)
    } else {
        AudioFilterAdapter::new(AudioRequest {
            trim: None,
            speed: None,
            volume: fastconv_domain::VolumeGain::UNITY,
        })
    };
    let report = fastconv_pipeline::execute_video_transcode_batch_with_all_filters_and_context(
        &plan, &spatial, &temporal, &audio, &ctx,
    )?;
    Ok(format!("{report:?}"))
}

/// Bundled [`extract_frames`] arguments; see [`FfiConvertAudioRequest`] for
/// why every parameter travels in one record instead of as separate
/// `ByValue` arguments at the `JNA`/`libffi` boundary.
#[derive(Debug, uniffi::Record)]
pub struct FfiExtractFramesRequest {
    pub source: FfiMediaEndpoint,
    pub output_dir: String,
    pub format: Option<String>,
    pub quality: Option<u8>,
    pub every: Option<u32>,
    pub fps: Option<f64>,
    pub start: u64,
    pub end: Option<u64>,
    pub spatial_filter: Option<FfiSpatialFilter>,
    pub budget: FfiResourceBudget,
}

/// Extracts still frames from a video or animated image.
#[uniffi::export]
pub fn extract_frames(
    request: FfiExtractFramesRequest,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let FfiExtractFramesRequest {
        source,
        output_dir,
        format,
        quality,
        every,
        fps,
        start,
        end,
        spatial_filter,
        budget,
    } = request;
    let budget = budget.validate()?;
    let output = image_format(format.as_deref())?.unwrap_or(ImageOutputFormat::Png);
    let compression = compression(quality, false)?;
    let selection = match (every, fps) {
        (Some(_), Some(_)) => {
            return Err(FfiError::InvalidArgument {
                reason: "every and fps are mutually exclusive".to_owned(),
            });
        }
        (Some(value), None) => FrameSelection::Every(NonZeroU32::new(value).ok_or_else(|| {
            FfiError::InvalidArgument {
                reason: "every must be greater than zero".to_owned(),
            }
        })?),
        (None, Some(fps)) => FrameSelection::target_fps(fps)?,
        (None, None) => FrameSelection::All,
    };
    let range = FrameRange::new(start, end)?;
    let chain = spatial_filter
        .as_ref()
        .map(FfiSpatialFilter::validate)
        .transpose()?
        .unwrap_or_default();
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    let source_path = endpoint_path(&source)?;
    let output_dir = PathBuf::from(output_dir);
    // Resolve the full spatial chain (crop/rotate/scale/pad) against the native
    // geometry so the planner checks the encoder limit on the *output* size,
    // not on a native size the filter would shrink below the limit.
    let resolved_scale = if chain.is_empty() {
        None
    } else {
        match fastconv_probe::probe_video(&source_path)
            .ok()
            .and_then(|probed| {
                probed
                    .streams
                    .iter()
                    .find_map(|stream| Some((stream.width()?.get(), stream.height()?.get())))
            }) {
            Some((width, height)) => {
                let (out_width, out_height) = chain.resolve_dimensions(width, height, 1)?;
                Some(ScaleSpec::Exact {
                    width: NonZeroU32::new(out_width).ok_or_else(|| FfiError::InvalidArgument {
                        reason: "resolved frame width must be non-zero".to_owned(),
                    })?,
                    height: NonZeroU32::new(out_height).ok_or_else(|| {
                        FfiError::InvalidArgument {
                            reason: "resolved frame height must be non-zero".to_owned(),
                        }
                    })?,
                })
            }
            None => chain.scale(),
        }
    };
    let plan = fastconv_probe::prepare_frame_extraction_with_scale(
        &source_path,
        &output_dir,
        output,
        compression,
        selection,
        range,
        None,
        HardwareBackend::Cpu,
        resolved_scale,
    )?;
    fastconv_filters::validate_frame_extraction_plan(&plan, &chain)?;
    let filter = SpatialFilterAdapter::new(chain, 1);
    let report = fastconv_pipeline::execute_frame_extraction_with_context(&plan, &filter, &ctx)?;
    Ok(format!("{report:?}"))
}

/// Bundled [`stack_images`] arguments; see [`FfiConvertAudioRequest`] for
/// why every parameter travels in one record instead of as separate
/// `ByValue` arguments at the `JNA`/`libffi` boundary.
#[derive(Debug, uniffi::Record)]
pub struct FfiStackImagesRequest {
    pub sources: Vec<String>,
    pub target: String,
    pub fps: f64,
    pub format: Option<String>,
    pub vcodec: Option<String>,
    pub quality: Option<u8>,
    pub loop_count: Option<u16>,
    pub spatial_filter: Option<FfiSpatialFilter>,
    pub backend_name: String,
    pub budget: FfiResourceBudget,
}

/// Stacks still images into an animation or video container.
#[allow(
    clippy::too_many_lines,
    reason = "one exported entry point resolves the stack scale twice and builds the fixed normalization filter"
)]
#[uniffi::export]
pub fn stack_images(
    request: FfiStackImagesRequest,
    observer: Option<Box<dyn FfiExecutionObserver>>,
) -> Result<String, FfiError> {
    let FfiStackImagesRequest {
        sources,
        target,
        fps,
        format,
        vcodec,
        quality,
        loop_count,
        spatial_filter,
        backend_name,
        budget,
    } = request;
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
    // `0` loops forever; `NonZeroU16` is the only representable repeat count.
    let loop_count = loop_count.map(|count| match count {
        0 => AnimationLoop::Infinite,
        count => AnimationLoop::Times(NonZeroU16::new(count).unwrap_or(NonZeroU16::MIN)),
    });
    let chain = spatial_filter
        .as_ref()
        .map(FfiSpatialFilter::validate)
        .transpose()?
        .unwrap_or_default();
    let bridge = ObserverBridge { inner: observer };
    let ctx = ExecutionContext::new(budget, &bridge);

    let paths: Vec<PathBuf> = sources.iter().map(PathBuf::from).collect();
    if paths.is_empty() {
        return Err(FfiError::InvalidArgument {
            reason: "stack_images requires at least one source".to_owned(),
        });
    }
    let hardware = fastconv_probe::detect_host_hardware()?;
    // Resolve the complete spatial geometry before the limit-checked plan:
    // probe the first frame's native size, run the whole chain (crop -> rotate
    // -> scale -> pad) once, and hand the planner the final canvas. This is
    // what lets a crop or rotation shrink an image before its scale is checked.
    let exact_scale = |width: u32, height: u32| -> Result<ScaleSpec, FfiError> {
        Ok(ScaleSpec::Exact {
            width: NonZeroU32::new(width).ok_or_else(|| FfiError::InvalidArgument {
                reason: "stack canvas width must be non-zero".to_owned(),
            })?,
            height: NonZeroU32::new(height).ok_or_else(|| FfiError::InvalidArgument {
                reason: "stack canvas height must be non-zero".to_owned(),
            })?,
        })
    };
    // Animation containers accept odd canvases; video containers need even axes.
    let target_animation = target_format
        .or_else(|| {
            Path::new(&target)
                .extension()
                .and_then(|ext| ext.to_str())
                .and_then(fastconv_domain::VideoContainerFormat::from_extension)
        })
        .is_some_and(fastconv_domain::VideoContainerFormat::is_animation);
    let alignment = if target_animation { 1 } else { 2 };
    let pre_scale = if chain.is_empty() {
        None
    } else {
        let native = fastconv_probe::probe_stack_source_dimensions(&paths)?;
        let (width, height) =
            chain.resolve_dimensions(native.width().get(), native.height().get(), alignment)?;
        Some(exact_scale(width, height)?)
    };
    let plan = fastconv_probe::prepare_frame_sequence_with_hardware_and_scale(
        &paths,
        Path::new(&target),
        fps,
        target_format,
        rate_control,
        requested_codec,
        loop_count,
        None,
        stack_backend,
        fastconv_pipeline::nvenc_compiled_in(),
        Some(&hardware),
        pre_scale,
    )?;
    // The planner stores each frame's native size when a canvas was supplied,
    // so every frame can still be checked against the crop/pad bounds before
    // execution instead of failing after decoding.
    if !chain.is_empty() {
        for frame in plan.frames() {
            if let Some(dimensions) = frame.source_dimensions() {
                chain.resolve_dimensions(
                    dimensions.width().get(),
                    dimensions.height().get(),
                    alignment,
                )?;
            }
        }
    }
    fastconv_filters::validate_frame_sequence_plan(&plan, &chain)?;
    let animation = plan.animation_format().is_some();
    let fixed = match spatial_filter {
        Some(filter) if filter.is_active() => filter.validate_for_stack(plan.dimensions())?,
        _ => ImageFilterChain::default(),
    };
    let filter = SpatialFilterAdapter::new(fixed, if animation { 1 } else { 2 });
    let report = fastconv_pipeline::execute_frame_sequence_with_context(&plan, &filter, &ctx)?;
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

    #[test]
    fn staging_redaction_matches_a_complete_directory_component() {
        use super::{collapse_internal_paths, internal_path_name};
        assert_eq!(
            internal_path_name("/cache/fastconv-staging/input-holiday.mp4"),
            Some("holiday.mp4")
        );
        assert_eq!(internal_path_name("my-fastconv-staging-notes.png"), None);
        assert_eq!(
            collapse_internal_paths("open '/tmp/fastconv-staging/output-clip.mkv' failed"),
            "open 'clip.mkv' failed"
        );
    }

    #[test]
    fn codec_geometry_matches_storage_limits() {
        use fastconv_domain::VideoCodec;
        assert_eq!(super::codec_geometry(VideoCodec::H264), (2, 65_535));
        assert_eq!(super::codec_geometry(VideoCodec::Mjpeg), (1, 8192));
        assert_eq!(super::codec_geometry(VideoCodec::Webp), (1, 16_383));
        assert_eq!(super::codec_geometry(VideoCodec::Avif), (1, u32::MAX));
        assert_eq!(super::codec_geometry(VideoCodec::Unknown), (2, 65_535));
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
    fn video_rate_control_rejects_quality_and_vbitrate_together() {
        assert!(matches!(
            video_rate_control(Some(25), Some(1_000_000)),
            Err(super::FfiError::InvalidArgument { .. })
        ));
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

    #[test]
    fn reasons_drop_cargo_feature_hints_but_keep_the_target_path() {
        let reason = super::sanitize_reason(
            "H.264 support is not compiled into this build of fastconv; \
             rebuild with the 'video-cpu-h264-dec' feature to process '/tmp/clip.mp4'",
        );
        assert_eq!(
            reason,
            "H.264 support is not compiled into this build of fastconv; \
             cannot process '/tmp/clip.mp4'"
        );
        assert!(!reason.contains("video-cpu-h264-dec"));
        // Unrelated reasons pass through byte-for-byte.
        assert_eq!(super::sanitize_reason("plain reason"), "plain reason");
    }

    #[test]
    fn reasons_collapse_staging_and_cache_paths_to_the_file_name() {
        assert_eq!(
            super::sanitize_reason(
                "failed to open '/data/user/0/com.fastconv/cache/fastconv-staging/job-42/input-clip.mp4'"
            ),
            "failed to open 'clip.mp4'"
        );
        assert_eq!(
            super::sanitize_reason("io error: /data/user/0/com.fastconv/cache/out.png missing"),
            "io error: out.png missing"
        );
        assert_eq!(
            super::sanitize_reason("io error: /data/data/com.fastconv/files/out.png missing"),
            "io error: out.png missing"
        );
        // An ordinary absolute path is user-chosen and must stay visible, even
        // when it happens to contain a `cache` directory.
        assert_eq!(
            super::sanitize_reason("cannot read /home/user/movie.mp4"),
            "cannot read /home/user/movie.mp4"
        );
        assert_eq!(
            super::sanitize_reason("cannot read /home/user/cache/movie.mp4"),
            "cannot read /home/user/cache/movie.mp4"
        );
    }

    #[test]
    fn feature_disabled_errors_keep_the_machine_readable_feature() -> Result<(), FfiError> {
        let err = FfiError::from(fastconv_pipeline::PipelineError::FeatureDisabled {
            path: Path::new("/tmp/clip.mp4").to_path_buf(),
            component: "H.264 decoding",
            feature: "video-cpu-h264-dec",
        });
        let (feature, reason) = match err {
            FfiError::FeatureDisabled { feature, reason } => (feature, reason),
            other => {
                return Err(FfiError::InvalidArgument {
                    reason: format!("expected FeatureDisabled, got {other:?}"),
                });
            }
        };
        assert_eq!(feature, "video-cpu-h264-dec");
        assert!(!reason.contains("video-cpu-h264-dec"));
        assert!(
            reason.contains("cannot process '/tmp/clip.mp4'"),
            "{reason}"
        );
        Ok(())
    }

    #[test]
    fn standalone_audio_codec_accepts_encoders_including_alac() {
        use fastconv_domain::AudioTargetCodec;
        for (raw, expected) in [
            ("alac", AudioTargetCodec::Alac),
            ("ALAC", AudioTargetCodec::Alac),
            (" alac ", AudioTargetCodec::Alac),
            ("vorbis", AudioTargetCodec::Vorbis),
            ("opus", AudioTargetCodec::Opus),
            ("flac", AudioTargetCodec::Flac),
            ("aac", AudioTargetCodec::Aac),
            ("pcm", AudioTargetCodec::Pcm),
            ("mp3", AudioTargetCodec::Mp3),
        ] {
            assert_eq!(
                super::parse_standalone_audio_codec(raw).ok(),
                Some(expected),
                "{raw:?}"
            );
        }
    }

    #[test]
    fn standalone_audio_codec_rejects_copy_and_none_with_exact_reason() {
        for raw in ["copy", "Copy", " COPY ", "none", "None", " NONE "] {
            let result = super::parse_standalone_audio_codec(raw);
            assert!(
                matches!(result, Err(FfiError::InvalidArgument { ref reason }) if reason == "audio codec must name an encoder, not copy or none"),
                "{raw:?} -> {result:?}"
            );
        }
        // Unknown names still fail through the boundary parser, not silently.
        assert!(super::parse_standalone_audio_codec("bogus-codec").is_err());
        assert!(super::parse_standalone_audio_codec("").is_err());
    }

    #[test]
    fn convert_audio_rejects_copy_codec_before_touching_files() {
        // Codec parsing precedes any file access in convert_audio, so the
        // rejection is observable without fixtures on both endpoint kinds.
        for codec in ["copy", "none", " Copy "] {
            let result = super::convert_audio(
                super::FfiConvertAudioRequest {
                    source: super::FfiMediaEndpoint::Path {
                        path: "/nonexistent/in.wav".to_owned(),
                    },
                    target: super::FfiMediaEndpoint::Path {
                        path: "/nonexistent/out.wav".to_owned(),
                    },
                    format: Some("wav".to_owned()),
                    codec: Some(codec.to_owned()),
                    quality: None,
                    options: None,
                    audio_filter: None,
                    budget: default_resource_budget(),
                },
                None,
            );
            assert!(
                matches!(result, Err(FfiError::InvalidArgument { ref reason }) if reason == "audio codec must name an encoder, not copy or none"),
                "{codec:?} -> {result:?}"
            );
        }
        // `alac` passes codec parsing and only fails later at the missing
        // source file — never with the copy rejection.
        let result = super::convert_audio(
            super::FfiConvertAudioRequest {
                source: super::FfiMediaEndpoint::Path {
                    path: "/nonexistent/in.wav".to_owned(),
                },
                target: super::FfiMediaEndpoint::Path {
                    path: "/nonexistent/out.alac".to_owned(),
                },
                format: Some("alac".to_owned()),
                codec: Some("alac".to_owned()),
                quality: None,
                options: None,
                audio_filter: None,
                budget: default_resource_budget(),
            },
            None,
        );
        assert!(
            !matches!(result, Err(FfiError::InvalidArgument { .. })),
            "alac must pass codec parsing, got {result:?}"
        );
    }

    #[test]
    fn compiled_capabilities_match_all_codecs_when_enabled() {
        let caps = super::compiled_capabilities();
        assert_eq!(
            caps.mediacodec_compiled,
            cfg!(all(target_os = "android", feature = "mediacodec"))
        );
        assert_eq!(
            caps.mediacodec_video_output_supported,
            cfg!(all(target_os = "android", feature = "mediacodec"))
        );
        assert_eq!(caps.nvenc_compiled, cfg!(feature = "nvenc"));
        if cfg!(feature = "all-codecs") {
            assert_eq!(caps.profile_name, "all-codecs");
            assert_eq!(caps.image_outputs.len(), 12);
            assert_eq!(caps.image_inputs.len(), 12);
            assert_eq!(caps.animated_outputs.len(), 6);
            assert_eq!(caps.audio_outputs.len(), 9);
            assert_eq!(caps.audio_inputs.len(), 9);
            assert_eq!(caps.video_containers.len(), 6);
            for expected in ["aiff", "alac"] {
                assert!(caps.audio_outputs.contains(&expected.to_owned()));
            }
        }
    }

    #[test]
    fn compiled_capabilities_mirror_the_pipeline_snapshot() {
        let ffi = super::compiled_capabilities();
        let pipeline = fastconv_pipeline::compiled_capabilities();
        let owned =
            |values: Vec<&'static str>| values.into_iter().map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(ffi.profile_name, pipeline.profile_name.to_owned());
        assert_eq!(ffi.image_inputs, owned(pipeline.image_inputs));
        assert_eq!(ffi.image_outputs, owned(pipeline.image_outputs));
        assert_eq!(ffi.audio_inputs, owned(pipeline.audio_inputs));
        assert_eq!(ffi.audio_outputs, owned(pipeline.audio_outputs));
        assert_eq!(ffi.video_containers, owned(pipeline.video_containers));
        assert_eq!(ffi.video_decode_codecs, owned(pipeline.video_decode_codecs));
        assert_eq!(ffi.video_encode_codecs, owned(pipeline.video_encode_codecs));
        assert_eq!(ffi.animated_outputs, owned(pipeline.animated_outputs));
        assert_eq!(ffi.mediacodec_compiled, pipeline.mediacodec_compiled);
        assert_eq!(
            ffi.mediacodec_video_output_supported,
            pipeline.mediacodec_video_output_supported
        );
        assert_eq!(ffi.nvenc_compiled, pipeline.nvenc_compiled);
        let hardware_result = super::probe_hardware();
        assert!(hardware_result.is_ok(), "hardware probe must succeed");
        if let Ok(hardware) = hardware_result {
            assert_eq!(
                hardware.mediacodec_encode_codecs,
                fastconv_pipeline::gpu::mediacodec::probe_hardware_encode_codecs()
                    .into_iter()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            );
        }
    }
}
