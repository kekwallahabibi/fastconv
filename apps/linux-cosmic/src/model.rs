//! Narrow, domain-first view models for the COSMIC shell.
//!
//! These types contain no I/O. External input is validated once in
//! [`crate::probe_bridge`] / [`crate::fx_bridge`] before it reaches this module.

use std::fmt;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};

use fastconv_domain::{
    AudioOutputFormat, GpuBackend, HardwareBackend, HostHardware, ImageOutputFormat,
    VideoContainerFormat,
};

/// Which subset of the job table the sidebar is showing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidebarFilter {
    All,
    Video,
    Image,
    Audio,
}

impl SidebarFilter {
    /// Human-readable label shown next to the rail icon.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All jobs",
            Self::Video => "Video",
            Self::Image => "Images",
            Self::Audio => "Audio",
        }
    }

    /// Whether a media kind belongs to this view.
    #[must_use]
    pub const fn matches(self, kind: JobMediaKind) -> bool {
        match self {
            Self::All => true,
            Self::Video => matches!(kind, JobMediaKind::Video),
            Self::Image => matches!(kind, JobMediaKind::Image),
            Self::Audio => matches!(kind, JobMediaKind::Audio),
        }
    }

    /// All rail entries in display order.
    pub const ALL: [Self; 4] = [Self::All, Self::Video, Self::Image, Self::Audio];
}

/// Which workspace the sidebar rail has selected. `Convert` keeps the existing
/// queue/filter semantics; Frames and Stack are dedicated workspaces with their
/// own inputs, options and execution state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkspaceTab {
    #[default]
    Convert,
    Frames,
    Stack,
}

impl WorkspaceTab {
    /// Rail label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Convert => "Convert",
            Self::Frames => "Frames",
            Self::Stack => "Stack",
        }
    }

    /// All rail workspaces in display order.
    pub const ALL: [Self; 3] = [Self::Convert, Self::Frames, Self::Stack];
}

/// Backend requested by the user. `Auto` is resolved by probing, never by
/// silently falling back after a failed GPU setup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    #[default]
    Auto,
    Cpu,
    Nvenc,
    Vaapi,
    Qsv,
    Amf,
    VideoToolbox,
    Vulkan,
    MediaCodec,
    V4l2,
}

impl BackendChoice {
    /// Short label for the backend pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Nvenc => "NVENC",
            Self::Vaapi => "VA-API",
            Self::Qsv => "QSV",
            Self::Amf => "AMF",
            Self::VideoToolbox => "VideoToolbox",
            Self::Vulkan => "Vulkan",
            Self::MediaCodec => "MediaCodec",
            Self::V4l2 => "V4L2",
        }
    }

    /// All selectable backends in display order.
    pub const ALL: [Self; 10] = [
        Self::Auto,
        Self::Cpu,
        Self::Nvenc,
        Self::Vaapi,
        Self::Qsv,
        Self::Amf,
        Self::VideoToolbox,
        Self::Vulkan,
        Self::MediaCodec,
        Self::V4l2,
    ];

    /// The concrete GPU backend for an explicit choice.
    #[must_use]
    pub const fn to_gpu_backend(self) -> Option<GpuBackend> {
        match self {
            Self::Nvenc => Some(GpuBackend::Nvenc),
            Self::Vaapi => Some(GpuBackend::Vaapi),
            Self::Qsv => Some(GpuBackend::Qsv),
            Self::Amf => Some(GpuBackend::Amf),
            Self::VideoToolbox => Some(GpuBackend::VideoToolbox),
            Self::Vulkan => Some(GpuBackend::Vulkan),
            Self::MediaCodec => Some(GpuBackend::MediaCodec),
            Self::V4l2 => Some(GpuBackend::V4l2),
            Self::Auto | Self::Cpu => None,
        }
    }

    /// Whether this is an explicit request for hardware acceleration.
    #[must_use]
    pub const fn is_explicit_gpu(self) -> bool {
        self.to_gpu_backend().is_some()
    }
}

impl fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Honest hardware badge state, derived from host probing + compile-time
/// NVENC support. The label must never claim NVENC unless both are true.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HardwareBadgeState {
    /// Encoding-capable GPU detected and NVENC compiled in.
    NvencReady { gpu: String },
    /// GPU detected but this binary has no NVENC support compiled in.
    HardwareNotCompiled { gpu: String },
    /// No usable encoding GPU; `reason` explains why honestly.
    CpuOnly { reason: String },
}

impl HardwareBadgeState {
    /// The badge text shown in the top bar.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::NvencReady { .. } => "NVENC",
            Self::HardwareNotCompiled { .. } | Self::CpuOnly { .. } => "CPU",
        }
    }

    /// A tooltip / sidebar explanatory line (never overclaims acceleration).
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::NvencReady { gpu } => {
                format!("Hardware NVENC available on {gpu} (compiled in)")
            }
            Self::HardwareNotCompiled { gpu } => {
                format!("GPU detected ({gpu}) but NVENC is not compiled into this build")
            }
            Self::CpuOnly { reason } => format!("CPU path: {reason}"),
        }
    }

    /// True only for a genuinely usable NVENC path.
    #[must_use]
    pub const fn is_nvenc_ready(&self) -> bool {
        matches!(self, Self::NvencReady { .. })
    }
}

/// One detected GPU adapter as shown in the hardware inspector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterReport {
    pub name: String,
    pub vendor: String,
    pub device_id: u32,
    pub driver: String,
    pub driver_info: String,
}

/// One detected GPU media backend and its honest capability flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuBackendReport {
    pub backend: String,
    pub capability: String,
    pub supports_encode: bool,
    pub supports_decode: bool,
    pub device_name: String,
    pub evidence: String,
    pub compiled_in: bool,
}

/// Complete, headless view of the host probe used by the details inspector.
///
/// Built from `detect_host_hardware()` plus `nvenc_compiled_in()`. A failed
/// probe is an explicit `error`, never an empty "CPU only" claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareProbeReport {
    pub cpu_model: String,
    pub architecture: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub performance_cores: Option<usize>,
    pub simd: String,
    pub total_memory: String,
    pub adapters: Vec<GpuAdapterReport>,
    pub backends: Vec<GpuBackendReport>,
    pub nvenc_compiled: bool,
    pub error: Option<String>,
}

/// Encoder build support for `backend`. Detection is a separate fact: a host
/// may report QSV, but this build has no encoder for it
/// (`VideoEncodeMode::resolve` rejects every backend except CPU and NVENC on
/// Linux). CPU is always available; NVENC follows its compile-time feature.
#[must_use]
fn encoder_compiled_in(backend: HardwareBackend, nvenc_compiled: bool) -> bool {
    match backend {
        HardwareBackend::Cpu => true,
        HardwareBackend::Gpu(GpuBackend::Nvenc) => nvenc_compiled,
        HardwareBackend::Gpu(_) => false,
    }
}

impl HardwareProbeReport {
    /// Build a report from already-probed domain data. No I/O happens here.
    #[must_use]
    pub fn from_hardware(hardware: &HostHardware, nvenc_compiled: bool) -> Self {
        let cpu = hardware.cpu();
        Self {
            cpu_model: cpu.model_name().to_owned(),
            architecture: cpu.architecture().to_owned(),
            physical_cores: cpu.physical_cores().get(),
            logical_threads: cpu.logical_threads().get(),
            performance_cores: cpu.performance_cores().map(NonZeroUsize::get),
            simd: cpu.simd_level().to_string(),
            total_memory: cpu
                .total_memory_bytes()
                .map_or_else(|| "unknown".to_owned(), format_memory),
            adapters: hardware
                .gpu_adapters()
                .iter()
                .map(|adapter| GpuAdapterReport {
                    name: adapter.name().to_owned(),
                    vendor: adapter.vendor().to_string(),
                    device_id: adapter.device_id(),
                    driver: adapter.driver().to_owned(),
                    driver_info: adapter.driver_info().to_owned(),
                })
                .collect(),
            backends: hardware
                .gpu_backends()
                .iter()
                .map(|backend| GpuBackendReport {
                    backend: backend.backend().to_string(),
                    capability: backend.capability().to_string(),
                    supports_encode: backend.capability().supports_video_encode(),
                    supports_decode: backend.capability().supports_video_decode(),
                    device_name: backend.device_name().to_owned(),
                    evidence: backend.evidence().to_owned(),
                    compiled_in: encoder_compiled_in(
                        HardwareBackend::Gpu(backend.backend()),
                        nvenc_compiled,
                    ),
                })
                .collect(),
            nvenc_compiled,
            error: None,
        }
    }

    /// Report used when the hardware probe itself failed.
    #[must_use]
    pub fn failed(reason: impl Into<String>, nvenc_compiled: bool) -> Self {
        Self {
            cpu_model: "unknown".to_owned(),
            architecture: "unknown".to_owned(),
            physical_cores: 0,
            logical_threads: 0,
            performance_cores: None,
            simd: "unknown".to_owned(),
            total_memory: "unknown".to_owned(),
            adapters: Vec::new(),
            backends: Vec::new(),
            nvenc_compiled,
            error: Some(reason.into()),
        }
    }

    /// One-line summary for the clickable sidebar hardware card.
    #[must_use]
    pub fn summary(&self) -> String {
        if let Some(error) = &self.error {
            return format!("Hardware probe failed: {error}");
        }
        format!(
            "{} · {} cores / {} threads · {} · {} GPU adapter(s)",
            self.cpu_model,
            self.physical_cores,
            self.logical_threads,
            self.simd,
            self.adapters.len()
        )
    }
}

/// Human-readable byte count using binary units, with no floating point.
#[must_use]
fn format_memory(bytes: NonZeroU64) -> String {
    let value = bytes.get();
    if value < 1024 {
        return format!("{value} B");
    }
    if value < 1024 * 1024 {
        return format!("{} KiB", value / 1024);
    }
    if value < 1024 * 1024 * 1024 {
        return format!("{} MiB", value / (1024 * 1024));
    }
    format!("{} GiB", value / (1024 * 1024 * 1024))
}

/// Media classification of a queued job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobMediaKind {
    Image,
    Video,
    Audio,
}

impl JobMediaKind {
    /// Table label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Video => "Video",
            Self::Audio => "Audio",
        }
    }
}

/// One of the output formats exposed by the CLI and the GUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetFormat {
    Png,
    Webp,
    Jpeg,
    Avif,
    Jxl,
    Tiff,
    Bmp,
    Qoi,
    Gif,
    Ico,
    Heic,
    Pnm,
    Wav,
    Flac,
    Opus,
    Ogg,
    Mp3,
    Aac,
    M4a,
    Alac,
    Aiff,
    Mp4,
    Mkv,
    Webm,
    Mov,
    Avi,
    Ts,
    AnimatedGif,
    AnimatedWebp,
    Apng,
    AnimatedJxl,
    AnimatedAvif,
    AnimatedHeic,
}

impl TargetFormat {
    /// All 33 supported outputs, in category and UI display order.
    pub const ALL: &'static [Self] = &[
        Self::Png,
        Self::Webp,
        Self::Jpeg,
        Self::Avif,
        Self::Jxl,
        Self::Tiff,
        Self::Bmp,
        Self::Qoi,
        Self::Gif,
        Self::Ico,
        Self::Heic,
        Self::Pnm,
        Self::Wav,
        Self::Flac,
        Self::Opus,
        Self::Ogg,
        Self::Mp3,
        Self::Aac,
        Self::M4a,
        Self::Alac,
        Self::Aiff,
        Self::Mp4,
        Self::Mkv,
        Self::Webm,
        Self::Mov,
        Self::Avi,
        Self::Ts,
        Self::AnimatedGif,
        Self::AnimatedWebp,
        Self::Apng,
        Self::AnimatedJxl,
        Self::AnimatedAvif,
        Self::AnimatedHeic,
    ];

    pub const IMAGE_FORMATS: &'static [Self] = &[
        Self::Png,
        Self::Webp,
        Self::Jpeg,
        Self::Avif,
        Self::Jxl,
        Self::Tiff,
        Self::Bmp,
        Self::Qoi,
        Self::Gif,
        Self::Ico,
        Self::Heic,
        Self::Pnm,
    ];

    pub const AUDIO_FORMATS: &'static [Self] = &[
        Self::Wav,
        Self::Flac,
        Self::Opus,
        Self::Ogg,
        Self::Mp3,
        Self::Aac,
        Self::M4a,
        Self::Alac,
        Self::Aiff,
    ];

    /// Video containers, animations and video-to-audio extraction targets.
    pub const VIDEO_TARGETS: &'static [Self] = &[
        Self::Mp4,
        Self::Mkv,
        Self::Webm,
        Self::Mov,
        Self::Avi,
        Self::Ts,
        Self::AnimatedGif,
        Self::AnimatedWebp,
        Self::Apng,
        Self::AnimatedJxl,
        Self::AnimatedAvif,
        Self::AnimatedHeic,
        Self::Wav,
        Self::Flac,
        Self::Opus,
        Self::Ogg,
        Self::Mp3,
        Self::Aac,
        Self::M4a,
        Self::Alac,
        Self::Aiff,
    ];

    #[must_use]
    pub const fn for_source_kind(kind: JobMediaKind) -> &'static [Self] {
        match kind {
            JobMediaKind::Image => Self::IMAGE_FORMATS,
            JobMediaKind::Audio => Self::AUDIO_FORMATS,
            JobMediaKind::Video => Self::VIDEO_TARGETS,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Webp => "WebP",
            Self::Jpeg => "JPEG",
            Self::Avif => "AVIF",
            Self::AnimatedAvif => "Animated AVIF",
            Self::Jxl => "JXL",
            Self::Tiff => "TIFF",
            Self::Bmp => "BMP",
            Self::Qoi => "QOI",
            Self::Gif => "GIF",
            Self::Ico => "ICO",
            Self::Heic => "HEIC",
            Self::Pnm => "PNM",
            Self::Wav => "WAV",
            Self::Flac => "FLAC",
            Self::Opus => "Opus",
            Self::Ogg => "Ogg Vorbis",
            Self::Mp3 => "MP3",
            Self::Aac => "AAC",
            Self::M4a => "M4A (AAC)",
            Self::Alac => "ALAC (M4A)",
            Self::Aiff => "AIFF",
            Self::Mp4 => "MP4",
            Self::Mkv => "MKV",
            Self::Webm => "WebM",
            Self::AnimatedWebp => "Animated WebP",
            Self::Mov => "MOV",
            Self::Avi => "AVI",
            Self::Ts => "TS",
            Self::AnimatedGif => "Animated GIF",
            Self::AnimatedJxl => "Animated JXL",
            Self::Apng => "APNG",
            Self::AnimatedHeic => "Animated HEIC",
        }
    }

    /// Label adjusted for extraction targets in the Video tab and video rows.
    #[must_use]
    pub fn label_for(self, source_kind: JobMediaKind) -> String {
        if source_kind == JobMediaKind::Video && self.audio().is_some() {
            format!("{} (Extract audio)", self.label())
        } else {
            self.label().to_owned()
        }
    }

    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => ImageOutputFormat::Png.extension(),
            Self::Webp => ImageOutputFormat::Webp.extension(),
            Self::Jpeg => ImageOutputFormat::Jpeg.extension(),
            Self::Avif => ImageOutputFormat::Avif.extension(),
            Self::Jxl => ImageOutputFormat::Jxl.extension(),
            Self::Tiff => ImageOutputFormat::Tiff.extension(),
            Self::Bmp => ImageOutputFormat::Bmp.extension(),
            Self::Qoi => ImageOutputFormat::Qoi.extension(),
            Self::Gif => ImageOutputFormat::Gif.extension(),
            Self::Ico => ImageOutputFormat::Ico.extension(),
            Self::Heic => ImageOutputFormat::Heic.extension(),
            Self::Pnm => ImageOutputFormat::Pnm.extension(),
            Self::Wav => AudioOutputFormat::Wav.extension(),
            Self::Flac => AudioOutputFormat::Flac.extension(),
            Self::Opus => AudioOutputFormat::Opus.extension(),
            Self::Ogg => AudioOutputFormat::Ogg.extension(),
            Self::Mp3 => AudioOutputFormat::Mp3.extension(),
            Self::Aac => AudioOutputFormat::Aac.extension(),
            Self::M4a => AudioOutputFormat::M4a.extension(),
            Self::Alac => AudioOutputFormat::Alac.extension(),
            Self::Aiff => AudioOutputFormat::Aiff.extension(),
            Self::Mp4 => VideoContainerFormat::Mp4.extension(),
            Self::Mkv => VideoContainerFormat::Mkv.extension(),
            Self::Webm => VideoContainerFormat::Webm.extension(),
            Self::Mov => VideoContainerFormat::Mov.extension(),
            Self::Avi => VideoContainerFormat::Avi.extension(),
            Self::Ts => VideoContainerFormat::Ts.extension(),
            Self::AnimatedGif => VideoContainerFormat::Gif.extension(),
            Self::AnimatedWebp => VideoContainerFormat::Webp.extension(),
            Self::Apng => VideoContainerFormat::Apng.extension(),
            Self::AnimatedJxl => VideoContainerFormat::Jxl.extension(),
            Self::AnimatedAvif => VideoContainerFormat::Avif.extension(),
            Self::AnimatedHeic => VideoContainerFormat::Heic.extension(),
        }
    }

    #[must_use]
    pub const fn image(self) -> Option<ImageOutputFormat> {
        match self {
            Self::Png => Some(ImageOutputFormat::Png),
            Self::Webp => Some(ImageOutputFormat::Webp),
            Self::Jpeg => Some(ImageOutputFormat::Jpeg),
            Self::Avif => Some(ImageOutputFormat::Avif),
            Self::Jxl => Some(ImageOutputFormat::Jxl),
            Self::Tiff => Some(ImageOutputFormat::Tiff),
            Self::Bmp => Some(ImageOutputFormat::Bmp),
            Self::Qoi => Some(ImageOutputFormat::Qoi),
            Self::Gif => Some(ImageOutputFormat::Gif),
            Self::Ico => Some(ImageOutputFormat::Ico),
            Self::Heic => Some(ImageOutputFormat::Heic),
            Self::Pnm => Some(ImageOutputFormat::Pnm),
            _ => None,
        }
    }

    #[must_use]
    pub const fn audio(self) -> Option<AudioOutputFormat> {
        match self {
            Self::Wav => Some(AudioOutputFormat::Wav),
            Self::Flac => Some(AudioOutputFormat::Flac),
            Self::Opus => Some(AudioOutputFormat::Opus),
            Self::Ogg => Some(AudioOutputFormat::Ogg),
            Self::Mp3 => Some(AudioOutputFormat::Mp3),
            Self::Aac => Some(AudioOutputFormat::Aac),
            Self::M4a => Some(AudioOutputFormat::M4a),
            Self::Alac => Some(AudioOutputFormat::Alac),
            Self::Aiff => Some(AudioOutputFormat::Aiff),
            _ => None,
        }
    }

    #[must_use]
    pub const fn video(self) -> Option<VideoContainerFormat> {
        match self {
            Self::Mp4 => Some(VideoContainerFormat::Mp4),
            Self::Mkv => Some(VideoContainerFormat::Mkv),
            Self::Webm => Some(VideoContainerFormat::Webm),
            Self::Mov => Some(VideoContainerFormat::Mov),
            Self::Avi => Some(VideoContainerFormat::Avi),
            Self::Ts => Some(VideoContainerFormat::Ts),
            Self::AnimatedGif => Some(VideoContainerFormat::Gif),
            Self::AnimatedWebp => Some(VideoContainerFormat::Webp),
            Self::Apng => Some(VideoContainerFormat::Apng),
            Self::AnimatedJxl => Some(VideoContainerFormat::Jxl),
            Self::AnimatedAvif => Some(VideoContainerFormat::Avif),
            Self::AnimatedHeic => Some(VideoContainerFormat::Heic),
            _ => None,
        }
    }

    #[must_use]
    pub const fn output_kind(self) -> JobMediaKind {
        match self {
            Self::Png
            | Self::Webp
            | Self::Jpeg
            | Self::Avif
            | Self::Jxl
            | Self::Tiff
            | Self::Bmp
            | Self::Qoi
            | Self::Gif
            | Self::Ico
            | Self::Heic
            | Self::Pnm => JobMediaKind::Image,
            Self::Wav
            | Self::Flac
            | Self::Opus
            | Self::Ogg
            | Self::Mp3
            | Self::Aac
            | Self::M4a
            | Self::Alac
            | Self::Aiff => JobMediaKind::Audio,
            Self::Mp4
            | Self::Mkv
            | Self::Webm
            | Self::Mov
            | Self::Avi
            | Self::Ts
            | Self::AnimatedGif
            | Self::AnimatedWebp
            | Self::Apng
            | Self::AnimatedJxl
            | Self::AnimatedAvif
            | Self::AnimatedHeic => JobMediaKind::Video,
        }
    }

    /// Validate the complete source/output compatibility matrix.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error when the output category is incompatible.
    pub fn validate_for_source(self, source_kind: JobMediaKind) -> Result<(), String> {
        let valid = match source_kind {
            JobMediaKind::Image => self.image().is_some(),
            JobMediaKind::Audio => self.audio().is_some(),
            JobMediaKind::Video => self.video().is_some() || self.audio().is_some(),
        };
        if valid {
            return Ok(());
        }
        Err(format!(
            "Cannot convert {} to {} ({})",
            source_kind.label().to_ascii_lowercase(),
            self.label_for(source_kind),
            self.output_kind().label().to_ascii_lowercase()
        ))
    }

    /// Path-aware compatibility check used immediately before execution.
    ///
    /// A recognised source extension yields a specific format label; otherwise
    /// the plain [`Self::validate_for_source`] message is returned.
    ///
    /// # Errors
    ///
    /// Returns a descriptive compatibility error.
    pub fn validate_for_source_path(
        self,
        source_kind: JobMediaKind,
        source: &Path,
    ) -> Result<(), String> {
        if self.validate_for_source(source_kind).is_ok() {
            return Ok(());
        }
        let source_label = source
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase)
            .and_then(|extension| match source_kind {
                JobMediaKind::Image => image_input_label(&extension),
                JobMediaKind::Audio => {
                    AudioOutputFormat::from_extension(&extension).map(AudioOutputFormat::label)
                }
                JobMediaKind::Video => VideoContainerFormat::from_extension(&extension)
                    .map(VideoContainerFormat::label),
            });
        let Some(source_label) = source_label else {
            return self.validate_for_source(source_kind);
        };
        Err(format!(
            "Cannot convert {source_label} ({}) to {} ({})",
            source_kind.label().to_ascii_lowercase(),
            self.label_for(source_kind),
            self.output_kind().label().to_ascii_lowercase()
        ))
    }
}

fn image_input_label(extension: &str) -> Option<&'static str> {
    match extension {
        "png" => Some("PNG"),
        "jpg" | "jpeg" | "jfif" => Some("JPEG"),
        "webp" => Some("WebP"),
        "bmp" => Some("BMP"),
        "qoi" => Some("QOI"),
        "tif" | "tiff" => Some("TIFF"),
        "jxl" => Some("JXL"),
        "avif" => Some("AVIF"),
        "heic" | "heif" | "heics" | "heifs" => Some("HEIC"),
        "gif" => Some("GIF"),
        "ico" => Some("ICO"),
        "pnm" | "pam" | "ppm" | "pgm" | "pbm" => Some("PNM"),
        _ => None,
    }
}

impl fmt::Display for TargetFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Lifecycle of one job. Failures keep their message for the status column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed(String),
    Cancelled,
}

impl JobStatus {
    /// Table label.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Queued => "Queued",
            Self::Running => "Running",
            Self::Completed => "Done",
            Self::Failed(message) => message,
            Self::Cancelled => "Cancelled",
        }
    }

    /// Whether no further progress is expected.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed(_) | Self::Cancelled)
    }
}

/// One row in the structured job table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobEntry {
    pub id: u64,
    pub name: String,
    pub source: PathBuf,
    pub target: PathBuf,
    pub kind: JobMediaKind,
    pub format: TargetFormat,
    pub backend: BackendChoice,
    pub status: JobStatus,
    /// Integer percent in `0..=100` (avoids float equality in tests).
    pub progress: u8,
}

impl JobEntry {
    /// Build a queued job from validated source/target paths.
    #[must_use]
    pub fn new(
        id: u64,
        source: PathBuf,
        target: PathBuf,
        kind: JobMediaKind,
        format: TargetFormat,
        backend: BackendChoice,
    ) -> Self {
        let name = source.file_name().map_or_else(
            || source.to_string_lossy().into_owned(),
            |n| n.to_string_lossy().into_owned(),
        );
        Self {
            id,
            name,
            source,
            target,
            kind,
            format,
            backend,
            status: JobStatus::Queued,
            progress: 0,
        }
    }

    /// Short display path for the `Source` / `Target` columns.
    #[must_use]
    pub fn display_path(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    /// Clamp reported progress into `0..=100`.
    #[must_use]
    pub fn clamped_progress(value: u8) -> u8 {
        value.min(100)
    }
}

/// Raw, unvalidated FX inputs typed by the user. Parsing happens exactly once
/// in [`crate::fx_bridge`]; from there only validated specs exist.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FxDraft {
    pub scale: String,
    pub crop: String,
    pub pad: String,
    pub trim: String,
    pub fps: String,
    pub speed: String,
    pub volume: String,
    pub algorithm: String,
    /// Raw rotation choice: empty, `90`, `180` or `270`.
    pub rotate: String,
    /// Raw flip choice: empty, `h`/`horizontal` or `v`/`vertical`.
    pub flip: String,
    /// Raw FPS mode: empty, `resample` or `conform`.
    pub fps_mode: String,
    /// Raw audio-speed mode: empty, `preserve-pitch` or `resample`.
    pub audio_speed_mode: String,
}

impl FxDraft {
    /// Whether any FX field has content.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        [
            &self.scale,
            &self.crop,
            &self.pad,
            &self.trim,
            &self.fps,
            &self.speed,
            &self.volume,
            &self.algorithm,
            &self.rotate,
            &self.flip,
            &self.fps_mode,
            &self.audio_speed_mode,
        ]
        .iter()
        .all(|value| value.trim().is_empty())
    }
}

/// Result of validating an [`FxDraft`] against the domain + filter crates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FxValidationState {
    /// Nothing typed yet.
    Idle,
    /// All typed fields parse and satisfy filter-plan invariants.
    Valid { summary: String },
    /// The first offending field, with a concrete error message.
    Invalid {
        field: &'static str,
        message: String,
    },
}

impl FxValidationState {
    /// Short status line for the FX drawer.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Idle => "No filters".to_owned(),
            Self::Valid { summary } => format!("Valid: {summary}"),
            Self::Invalid { field, message } => format!("{field}: {message}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn sidebar_filter_matches_media_kinds() {
        assert!(SidebarFilter::All.matches(JobMediaKind::Image));
        assert!(SidebarFilter::Video.matches(JobMediaKind::Video));
        assert!(!SidebarFilter::Video.matches(JobMediaKind::Audio));
        assert_eq!(SidebarFilter::ALL.len(), 4);
    }

    #[test]
    fn badge_label_never_overclaims() {
        let ready = HardwareBadgeState::NvencReady {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(ready.label(), "NVENC");
        assert!(ready.is_nvenc_ready());
        let not_compiled = HardwareBadgeState::HardwareNotCompiled {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(not_compiled.label(), "CPU");
        assert!(!not_compiled.is_nvenc_ready());
        let cpu = HardwareBadgeState::CpuOnly {
            reason: "no encode capable GPU".to_owned(),
        };
        assert_eq!(cpu.label(), "CPU");
        assert!(!cpu.is_nvenc_ready());
    }

    #[test]
    fn compiled_in_flag_reports_encoder_support_not_detection() -> TestResult {
        let cores = NonZeroUsize::new(4).ok_or("nonzero cores")?;
        let cpu = fastconv_domain::CpuInfo::new(
            "Test CPU",
            "x86_64",
            cores,
            cores,
            fastconv_domain::SimdLevel::X86Avx2,
            None,
        )?;
        let qsv = fastconv_domain::DetectedGpuBackend::new(
            GpuBackend::Qsv,
            fastconv_domain::GpuCapability::VideoEncodeAndDecode,
            "Test iGPU",
            "test evidence",
        )?;
        let nvenc = fastconv_domain::DetectedGpuBackend::new(
            GpuBackend::Nvenc,
            fastconv_domain::GpuCapability::VideoEncodeOnly,
            "Test dGPU",
            "test evidence",
        )?;
        let hardware = HostHardware::new(cpu, Vec::new(), vec![qsv, nvenc]);

        assert!(encoder_compiled_in(HardwareBackend::Cpu, false));
        assert!(encoder_compiled_in(HardwareBackend::Cpu, true));
        assert!(!encoder_compiled_in(
            HardwareBackend::Gpu(GpuBackend::Qsv),
            true
        ));

        let compiled = HardwareProbeReport::from_hardware(&hardware, true);
        assert_eq!(compiled.backends.len(), 2);
        assert_eq!(compiled.backends[0].backend, GpuBackend::Qsv.to_string());
        assert!(
            !compiled.backends[0].compiled_in,
            "detected QSV must not claim build support"
        );
        assert_eq!(compiled.backends[1].backend, GpuBackend::Nvenc.to_string());
        assert!(compiled.backends[1].compiled_in);

        let uncompiled = HardwareProbeReport::from_hardware(&hardware, false);
        assert!(!uncompiled.backends[1].compiled_in);
        Ok(())
    }

    #[test]
    fn job_entry_defaults_and_progress_clamp() {
        let entry = JobEntry::new(
            1,
            PathBuf::from("/tmp/clip.png"),
            PathBuf::from("/tmp/out/clip.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Auto,
        );
        assert_eq!(entry.name, "clip.png");
        assert_eq!(entry.status, JobStatus::Queued);
        assert_eq!(entry.progress, 0);
        assert_eq!(JobEntry::clamped_progress(250), 100);
        assert_eq!(entry.status.label(), "Queued");
        assert_eq!(entry.format, TargetFormat::Webp);
    }

    #[test]
    fn target_catalog_is_complete_and_category_safe() {
        assert_eq!(TargetFormat::ALL.len(), 33);
        assert_eq!(TargetFormat::IMAGE_FORMATS.len(), 12);
        assert_eq!(TargetFormat::AUDIO_FORMATS.len(), 9);
        assert_eq!(TargetFormat::VIDEO_TARGETS.len(), 21);
        assert_eq!(
            TargetFormat::for_source_kind(JobMediaKind::Image),
            TargetFormat::IMAGE_FORMATS
        );
        assert_eq!(
            TargetFormat::for_source_kind(JobMediaKind::Audio),
            TargetFormat::AUDIO_FORMATS
        );
        assert_eq!(
            TargetFormat::for_source_kind(JobMediaKind::Video),
            TargetFormat::VIDEO_TARGETS
        );

        assert!(
            TargetFormat::IMAGE_FORMATS
                .iter()
                .all(|format| format.validate_for_source(JobMediaKind::Image).is_ok())
        );
        assert!(
            TargetFormat::AUDIO_FORMATS
                .iter()
                .all(|format| format.validate_for_source(JobMediaKind::Audio).is_ok())
        );
        assert!(
            TargetFormat::VIDEO_TARGETS
                .iter()
                .all(|format| format.validate_for_source(JobMediaKind::Video).is_ok())
        );
        assert!(
            TargetFormat::AUDIO_FORMATS
                .iter()
                .all(|format| format.validate_for_source(JobMediaKind::Image).is_err())
        );
        assert!(
            TargetFormat::VIDEO_TARGETS
                .iter()
                .filter(|format| format.video().is_some())
                .all(|format| format.validate_for_source(JobMediaKind::Audio).is_err())
        );
    }

    #[test]
    fn target_extensions_and_labels_come_from_domain_formats() {
        assert_eq!(TargetFormat::Jpeg.extension(), "jpg");
        assert_eq!(TargetFormat::Tiff.extension(), "tiff");
        assert_eq!(TargetFormat::Alac.extension(), "m4a");
        assert_eq!(TargetFormat::Apng.extension(), "apng");
        assert_eq!(TargetFormat::AnimatedGif.label(), "Animated GIF");
        assert_eq!(TargetFormat::AnimatedWebp.label(), "Animated WebP");
        assert_eq!(TargetFormat::Apng.label(), "APNG");
        assert_eq!(TargetFormat::AnimatedJxl.label(), "Animated JXL");
        assert_eq!(TargetFormat::AnimatedAvif.label(), "Animated AVIF");
        assert_eq!(TargetFormat::AnimatedHeic.label(), "Animated HEIC");
        assert_eq!(
            TargetFormat::Wav.label_for(JobMediaKind::Video),
            "WAV (Extract audio)"
        );
        assert_eq!(TargetFormat::Wav.label_for(JobMediaKind::Audio), "WAV");
    }

    #[test]
    fn path_aware_compatibility_errors_name_both_formats() {
        let error = match TargetFormat::Wav
            .validate_for_source_path(JobMediaKind::Image, Path::new("source.webp"))
        {
            Ok(()) => "compatibility validation unexpectedly succeeded".to_owned(),
            Err(error) => error,
        };
        assert_eq!(error, "Cannot convert WebP (image) to WAV (audio)");

        let generic = match TargetFormat::Wav.validate_for_source(JobMediaKind::Image) {
            Ok(()) => "compatibility validation unexpectedly succeeded".to_owned(),
            Err(error) => error,
        };
        assert_eq!(generic, "Cannot convert image to WAV (audio)");
        let unknown_extension = match TargetFormat::Wav
            .validate_for_source_path(JobMediaKind::Image, Path::new("source.unknown"))
        {
            Ok(()) => "compatibility validation unexpectedly succeeded".to_owned(),
            Err(error) => error,
        };
        assert_eq!(unknown_extension, generic);
    }

    #[test]
    fn fx_draft_empty_detection() {
        assert!(FxDraft::default().is_empty());
        let draft = FxDraft {
            scale: "  ".to_owned(),
            ..FxDraft::default()
        };
        assert!(draft.is_empty());
        let draft = FxDraft {
            scale: "128x128".to_owned(),
            ..FxDraft::default()
        };
        assert!(!draft.is_empty());
    }
}
