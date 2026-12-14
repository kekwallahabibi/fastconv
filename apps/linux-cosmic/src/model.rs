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
/// NVENC support. The badge identifies the NVENC path; its detail and tooltip
/// state whether that path is usable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HardwareBadgeState {
    /// Encoding-capable GPU detected and NVENC compiled in.
    NvencReady { gpu: String },
    /// GPU detected but this binary has no NVENC support compiled in.
    HardwareNotCompiled { gpu: String },
    /// NVENC *is* compiled in, but this host cannot use it — or the probe
    /// could not confirm that it can; `reason` explains which, honestly.
    CompiledWithoutHardware { reason: String },
    /// Neither supported by the hardware nor compiled in: nothing to show.
    Unavailable,
}

impl HardwareBadgeState {
    /// The badge text shown next to the hardware card.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::NvencReady { .. }
            | Self::HardwareNotCompiled { .. }
            | Self::CompiledWithoutHardware { .. } => "NVENC",
            Self::Unavailable => "",
        }
    }

    /// A sidebar explanatory line (never overclaims acceleration).
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::NvencReady { gpu } => {
                format!("Hardware NVENC available on {gpu} (compiled in)")
            }
            Self::HardwareNotCompiled { gpu } => {
                format!("GPU detected ({gpu}) but NVENC is not compiled into this build")
            }
            Self::CompiledWithoutHardware { reason } => format!("NVENC unavailable: {reason}"),
            Self::Unavailable => {
                "NVENC is neither supported by this hardware nor compiled in".to_owned()
            }
        }
    }

    /// Hover tooltip for the compact badge. `None` when the badge is hidden.
    #[must_use]
    pub fn tooltip(&self) -> Option<String> {
        match self {
            Self::NvencReady { gpu } => Some(format!(
                "Hardware NVENC available on {gpu} (compiled in). Video jobs can use the NVENC backend."
            )),
            Self::HardwareNotCompiled { gpu } => Some(format!(
                "GPU detected ({gpu}), but this build was compiled without NVENC support. Rebuild with the nvenc feature to enable it."
            )),
            Self::CompiledWithoutHardware { reason } => Some(format!(
                "NVENC is compiled in, but could not be confirmed on this host: {reason}"
            )),
            Self::Unavailable => None,
        }
    }

    /// Whether the badge should be rendered at all.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        !matches!(self, Self::Unavailable)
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

/// Human-readable byte count using binary units with one decimal place, so a
/// 15.6 GiB machine never rounds to a misleading "16 GiB".
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "memory readout only; byte counts are far below the f64 exact-integer limit in practice and the display keeps one decimal"
)]
pub fn format_memory(bytes: NonZeroU64) -> String {
    let value = bytes.get();
    if value < 1024 {
        return format!("{value} B");
    }
    let kib = value as f64 / 1024.0;
    if kib < 1024.0 {
        return format!("{kib:.1} KiB");
    }
    let mib = kib / 1024.0;
    if mib < 1024.0 {
        return format!("{mib:.1} MiB");
    }
    format!("{:.1} GiB", mib / 1024.0)
}

/// GUI label for a resolved hardware backend: consistent `CPU` / `NVENC` /
/// `VA-API` casing in every completion message instead of the domain's
/// lowercase `cpu` / `gpu:nvenc` debug form.
#[must_use]
pub fn backend_display(backend: HardwareBackend) -> String {
    match backend {
        HardwareBackend::Cpu => BackendChoice::Cpu.label().to_owned(),
        HardwareBackend::Gpu(gpu) => match gpu {
            GpuBackend::Nvenc => BackendChoice::Nvenc.label().to_owned(),
            GpuBackend::Vaapi => BackendChoice::Vaapi.label().to_owned(),
            GpuBackend::Qsv => BackendChoice::Qsv.label().to_owned(),
            GpuBackend::Amf => BackendChoice::Amf.label().to_owned(),
            GpuBackend::VideoToolbox => BackendChoice::VideoToolbox.label().to_owned(),
            GpuBackend::Vulkan => BackendChoice::Vulkan.label().to_owned(),
            GpuBackend::MediaCodec => BackendChoice::MediaCodec.label().to_owned(),
            GpuBackend::V4l2 => BackendChoice::V4l2.label().to_owned(),
        },
    }
}

/// Human-readable boolean for option pickers and summaries.
#[must_use]
pub const fn yes_no(value: bool) -> &'static str {
    if value { "Yes" } else { "No" }
}

/// Pick-list entry for a boolean option: displays `Yes` / `No` instead of the
/// lowercase Rust literals `true` / `false`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoolChoice(pub bool);

impl BoolChoice {
    pub const ALL: [Self; 2] = [Self(false), Self(true)];

    #[must_use]
    pub const fn value(self) -> bool {
        self.0
    }
}

impl fmt::Display for BoolChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(yes_no(self.0))
    }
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

    /// Plural label for the queue-composition note.
    #[must_use]
    pub const fn plural_label(self) -> &'static str {
        match self {
            Self::Image => "Images",
            Self::Video => "Video",
            Self::Audio => "Audio",
        }
    }
}

/// Capabilities of one probed source that the chosen target must respect.
///
/// `has_audio` is the authoritative audio-track fact from the container probe:
/// an animated image or a silent video must never be queued for audio
/// extraction. `is_animated_image` separates animated still-image formats
/// (GIF/WebP/APNG/AVIF/JXL/HEIC) from real video containers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaFacts {
    pub has_audio: bool,
    pub is_animated_image: bool,
}

impl MediaFacts {
    /// Whether an audio-only extraction target is guaranteed to fail for this
    /// source: there is no audio track, or the source is an animated image.
    #[must_use]
    pub const fn cannot_extract_audio(self) -> bool {
        !self.has_audio || self.is_animated_image
    }
}

/// One validation message attached to the form field that produced it.
///
/// The GUI styles the matching input with the error border; the message stays
/// human-readable and never contains a CLI flag or a raw parser error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldError<F> {
    pub field: F,
    pub message: String,
}

impl<F> FieldError<F> {
    #[must_use]
    pub fn new(field: F, message: impl Into<String>) -> Self {
        Self {
            field,
            message: message.into(),
        }
    }
}

impl<F> fmt::Display for FieldError<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// Target-format preferences captured when an intake starts, so files probed
/// off-thread are queued for the format that was active at drop/pick time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatPreferences {
    pub image: TargetFormat,
    pub audio: TargetFormat,
    pub video: TargetFormat,
}

impl FormatPreferences {
    #[must_use]
    pub const fn for_kind(self, kind: JobMediaKind) -> TargetFormat {
        match kind {
            JobMediaKind::Image => self.image,
            JobMediaKind::Audio => self.audio,
            JobMediaKind::Video => self.video,
        }
    }
}

/// Translate boundary error text into GUI wording.
///
/// The domain, probe and pipeline crates are CLI-first libraries: their
/// diagnostics name flags (`--quality`, `--features nvenc`) and sometimes embed
/// raw `ParseIntError` text. The GUI must never show those, so every string that
/// crosses into the UI passes through this one documented translation. It is a
/// boundary adapter, not error classification: the typed error is already
/// known, only its phrasing is rewritten.
#[must_use]
pub fn gui_error_text(raw: &str) -> String {
    // Longest flag first so a shorter flag never rewrites part of a longer one.
    const FLAG_REPLACEMENTS: &[(&str, &str)] = &[
        ("--features nvenc", "NVENC support"),
        ("--tiff-compression", "TIFF compression"),
        ("--compression-level", "Compression level"),
        ("--asample-rate", "Audio sample rate"),
        ("--sample-rate", "Sample rate"),
        ("--replace-audio", "Replace audio"),
        ("--bit-depth", "Bit depth"),
        ("--hwdecode", "Hardware decode"),
        ("--abitrate", "Audio bitrate"),
        ("--achannels", "Audio channels"),
        ("--channels", "Channels"),
        ("--add-audio", "Add audio"),
        ("--backend", "Backend"),
        ("--vbitrate", "Bitrate"),
        ("--vcodec", "Video codec"),
        ("--acodec", "Audio codec"),
        ("--quality", "Quality"),
        ("--lossless", "Lossless"),
        ("--bitrate", "Bitrate"),
        ("--threads", "Worker count"),
        ("--fps-mode", "FPS mode"),
        ("--chroma", "Chroma"),
        ("--speed", "Speed"),
        ("--scale", "Scale"),
        ("--loop", "Loop"),
        ("--fps", "FPS"),
        ("--to", "Target format"),
    ];
    // Raw std parser text. The GUI parsers build their own messages; these only
    // appear when a library forwarded a `ParseIntError`/`ParseFloatError`.
    const PARSER_REPLACEMENTS: &[(&str, &str)] = &[
        ("number too large to fit in target type", "is too large"),
        ("number too small to fit in target type", "is too small"),
        ("invalid digit found in string", "is not a whole number"),
        ("cannot parse integer from empty string", "is empty"),
        ("invalid float literal", "is not a number"),
        ("cannot parse float from empty string", "is empty"),
    ];
    let mut text = raw.to_owned();
    // The smart-convert hint is the CLI's escape hatch for a subcommand router
    // the GUI does not have; drop the whole suffix instead of showing it.
    if let Some(index) = text.find("use an explicit subcommand") {
        text.truncate(index);
        while text.ends_with([';', ' ', '\t']) {
            text.pop();
        }
    }
    for (from, to) in FLAG_REPLACEMENTS {
        text = text.replace(from, to);
    }
    for (from, to) in PARSER_REPLACEMENTS {
        text = text.replace(from, to);
    }
    text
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

    /// Whether this target extracts the audio track from a video source.
    ///
    /// Only video sources can be stripped to audio: an audio source keeps its
    /// audio and an image source has none.
    #[must_use]
    pub const fn is_audio_extraction(self, source_kind: JobMediaKind) -> bool {
        matches!(source_kind, JobMediaKind::Video) && self.audio().is_some()
    }

    /// Safe target for a video/animated source that cannot be audio-extracted
    /// (no audio track or an animated image). Keeps an animation container
    /// matching the source extension and falls back to MKV.
    #[must_use]
    pub fn safe_video_target(source: &std::path::Path) -> Self {
        let extension = source
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase);
        match extension.as_deref() {
            Some("gif") => Self::AnimatedGif,
            Some("webp") => Self::AnimatedWebp,
            Some("apng" | "png") => Self::Apng,
            Some("jxl") => Self::AnimatedJxl,
            Some("avif") => Self::AnimatedAvif,
            Some("heic" | "heif" | "heics" | "heifs") => Self::AnimatedHeic,
            _ => Self::Mkv,
        }
    }

    /// Label adjusted for extraction targets in the Video tab and video rows.
    #[must_use]
    pub fn label_for(self, source_kind: JobMediaKind) -> String {
        if self.is_audio_extraction(source_kind) {
            format!("♪ {}", self.label())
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

/// Why a Frames or Stack worker stopped early.
///
/// Classified at the execution boundary from the pipeline's own cancellation
/// error variant, never from a GUI-side flag: a probe or encoding error raised
/// after Cancel still reaches the user as a failure with its diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceRunError {
    Cancelled,
    Failed(String),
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
    /// Probed capabilities of the source, so target validation can reject a
    /// guaranteed-failing audio extraction instead of queueing it.
    pub facts: MediaFacts,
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
            facts: MediaFacts::default(),
        }
    }

    /// Attach the probed media facts to this row.
    #[must_use]
    pub fn with_facts(mut self, facts: MediaFacts) -> Self {
        self.facts = facts;
        self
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

/// Average rendered width of one glyph, as a fraction of the font size.
/// Proportional sans fonts average just over half an em for mixed text; a
/// slightly conservative 0.55 keeps the estimate from truncating early.
const AVG_GLYPH_WIDTH: f32 = 0.55;

/// Single-character ellipsis used by every truncation, so no cell mixes ASCII
/// `...` with the Unicode marker.
pub const ELLIPSIS: char = '…';

/// Replace line breaks so a table cell stays strictly single-line.
fn sanitize_newlines(input: &str) -> String {
    input
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect()
}

/// Truncate to at most `max_chars` characters, keeping both a readable prefix
/// and suffix around a `…` marker (e.g. `k3b_aud…_04.wav`).
///
/// UTF-8 safe (operates on chars, not bytes) and single-line (newlines become
/// spaces). An empty string is returned for a zero budget.
#[must_use]
pub fn truncate_middle(input: &str, max_chars: usize) -> String {
    let input = sanitize_newlines(input);
    if max_chars == 0 {
        return String::new();
    }
    if input.chars().count() <= max_chars {
        return input;
    }
    let keep = max_chars.saturating_sub(1);
    if keep == 0 {
        return ELLIPSIS.to_string();
    }
    let head = keep.div_ceil(2);
    let tail = keep - head;
    let prefix: String = input.chars().take(head).collect();
    let suffix: String = input
        .chars()
        .skip(input.chars().count().saturating_sub(tail))
        .collect();
    format!("{prefix}{ELLIPSIS}{suffix}")
}

/// Truncate to at most `max_chars` characters by cutting the end.
///
/// UTF-8 safe (operates on chars, not bytes) and single-line (newlines become
/// spaces). An empty string is returned for a zero budget.
#[must_use]
pub fn truncate_end(input: &str, max_chars: usize) -> String {
    let input = sanitize_newlines(input);
    if max_chars == 0 {
        return String::new();
    }
    if input.chars().count() <= max_chars {
        return input;
    }
    if max_chars <= 1 {
        return ELLIPSIS.to_string();
    }
    let head: String = input.chars().take(max_chars - 1).collect();
    format!("{head}{ELLIPSIS}")
}

/// Character budget for a fixed pixel width, based on the average glyph width.
/// Non-finite or degenerate inputs collapse to a one-character minimum.
#[must_use]
pub fn max_chars_for_width(pixel_width: f32, font_size: f32, reserved_px: f32) -> usize {
    if !pixel_width.is_finite() || !font_size.is_finite() || font_size <= 0.0 {
        return 1;
    }
    let usable = if reserved_px.is_finite() {
        pixel_width - reserved_px
    } else {
        pixel_width
    };
    if !usable.is_finite() || usable <= 0.0 {
        return 1;
    }
    let estimate = usable / (font_size * AVG_GLYPH_WIDTH);
    if !estimate.is_finite() {
        return 1;
    }
    let clamped = estimate.max(1.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is finite and >= 1.0, so the cast only drops the fractional character"
    )]
    {
        clamped as usize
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
            Self::Invalid { field, message } => {
                format!("{}: {message}", fx_field_label(field))
            }
        }
    }
}

/// Human label for the machine field name carried by [`FxValidationState`].
#[must_use]
pub fn fx_field_label(field: &str) -> &str {
    match field {
        "scale" => "Scale",
        "crop" => "Crop",
        "pad" => "Pad",
        "trim" => "Trim",
        "fps" => "FPS",
        "speed" => "Speed",
        "volume" => "Volume",
        "algorithm" => "Algorithm",
        "rotate" => "Rotate",
        "flip" => "Flip",
        "fps_mode" => "FPS mode",
        "audio_speed_mode" => "Speed mode",
        "plan" => "Filter plan",
        other => other,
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
    fn badge_labels_cover_all_four_states() {
        let ready = HardwareBadgeState::NvencReady {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(ready.label(), "NVENC");
        assert!(ready.is_nvenc_ready());
        let not_compiled = HardwareBadgeState::HardwareNotCompiled {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(not_compiled.label(), "NVENC");
        assert!(!not_compiled.is_nvenc_ready());
        let no_hardware = HardwareBadgeState::CompiledWithoutHardware {
            reason: "no encode capable GPU".to_owned(),
        };
        assert_eq!(no_hardware.label(), "NVENC");
        assert!(!no_hardware.is_nvenc_ready());
        let unavailable = HardwareBadgeState::Unavailable;
        assert_eq!(unavailable.label(), "");
    }

    #[test]
    fn badge_visibility_and_tooltips_cover_all_four_states() {
        let ready = HardwareBadgeState::NvencReady {
            gpu: "RTX Test".to_owned(),
        };
        assert!(ready.is_visible());
        let ready_tooltip = ready.tooltip().unwrap_or_default();
        assert!(ready_tooltip.contains("RTX Test"));
        assert!(ready_tooltip.contains("compiled in"));

        let not_compiled = HardwareBadgeState::HardwareNotCompiled {
            gpu: "RTX Test".to_owned(),
        };
        assert!(not_compiled.is_visible());
        let hint = not_compiled.tooltip().unwrap_or_default();
        assert!(hint.contains("RTX Test"));
        assert!(hint.contains("without NVENC"), "actionable rebuild hint");

        let no_hardware = HardwareBadgeState::CompiledWithoutHardware {
            reason: "no encode capable GPU".to_owned(),
        };
        assert!(no_hardware.is_visible());
        let hint = no_hardware.tooltip().unwrap_or_default();
        assert!(hint.contains("no encode capable GPU"));
        // The badge must not claim a CPU fallback: an explicit NVENC request is
        // rejected, never downgraded.
        assert!(no_hardware.detail().starts_with("NVENC unavailable:"));
        assert!(!no_hardware.detail().contains("CPU path"));
        assert!(hint.contains("could not be confirmed"));

        let unavailable = HardwareBadgeState::Unavailable;
        assert_eq!(unavailable.label(), "");
        assert!(!unavailable.is_visible());
        assert_eq!(unavailable.tooltip(), None);
    }

    #[test]
    fn truncate_middle_keeps_prefix_and_suffix() {
        assert_eq!(
            truncate_middle("k3b_audio_track_04.wav", 17),
            "k3b_audi…k_04.wav"
        );
        assert_eq!(truncate_middle("short.png", 17), "short.png");
        assert_eq!(truncate_middle("short.png", 9), "short.png");
    }

    #[test]
    fn truncation_is_utf8_safe_and_single_line() {
        let unicode = "日本語のファイル名.mp4";
        let middle = truncate_middle(unicode, 8);
        assert_eq!(middle.chars().count(), 8);
        assert_eq!(middle, "日本語の…mp4");
        let end = truncate_end(unicode, 6);
        assert_eq!(end.chars().count(), 6);
        assert!(end.ends_with('…'));

        assert_eq!(truncate_middle("a\nb\rc", 10), "a b c");
        assert_eq!(truncate_end("a\nb", 10), "a b");
    }

    #[test]
    fn truncation_handles_tiny_and_zero_budgets() {
        assert_eq!(truncate_middle("anything", 0), "");
        assert_eq!(truncate_end("anything", 0), "");
        assert_eq!(truncate_middle("anything", 2), "a…");
        assert_eq!(truncate_end("anything", 2), "a…");
        assert_eq!(truncate_end("anything", 3), "an…");
        assert_eq!(truncate_middle("anything", 4), "an…g");
    }

    #[test]
    fn truncation_uses_the_unicode_ellipsis_only() {
        for text in [
            truncate_middle("some very long filename.png", 10),
            truncate_end("some very long filename.png", 10),
        ] {
            assert!(text.contains('…'), "expected the Unicode ellipsis: {text}");
            assert!(!text.contains("..."), "ASCII dots must not remain: {text}");
        }
    }

    #[test]
    fn character_budget_is_width_aware_and_nan_safe() {
        // 12 px font, 0.55 em glyph width -> 6.6 px per char.
        assert_eq!(max_chars_for_width(100.0, 12.0, 16.0), 12);
        assert_eq!(max_chars_for_width(0.0, 12.0, 16.0), 1);
        assert_eq!(max_chars_for_width(100.0, 0.0, 0.0), 1);
        assert_eq!(max_chars_for_width(f32::NAN, 12.0, 0.0), 1);
        assert_eq!(max_chars_for_width(f32::INFINITY, 12.0, 0.0), 1);
        assert_eq!(max_chars_for_width(100.0, f32::NAN, 0.0), 1);
        assert_eq!(max_chars_for_width(100.0, 12.0, f32::NAN), 15);
    }

    #[test]
    fn memory_readout_keeps_one_decimal_and_binary_units() {
        assert_eq!(format_memory(NonZeroU64::MIN), "1 B");
        assert_eq!(
            format_memory(NonZeroU64::new(1536).unwrap_or(NonZeroU64::MIN)),
            "1.5 KiB"
        );
        let gib = 16 * 1024 * 1024 * 1024_u64 - 400 * 1024 * 1024;
        assert_eq!(
            format_memory(NonZeroU64::new(gib).unwrap_or(NonZeroU64::MIN)),
            "15.6 GiB"
        );
    }

    #[test]
    fn backend_display_unifies_casing() {
        assert_eq!(backend_display(HardwareBackend::Cpu), "CPU");
        assert_eq!(
            backend_display(HardwareBackend::Gpu(GpuBackend::Nvenc)),
            "NVENC"
        );
        assert_eq!(
            backend_display(HardwareBackend::Gpu(GpuBackend::Vaapi)),
            "VA-API"
        );
        assert_eq!(
            backend_display(HardwareBackend::Gpu(GpuBackend::Qsv)),
            "QSV"
        );
        assert_eq!(
            backend_display(HardwareBackend::Gpu(GpuBackend::Vulkan)),
            "Vulkan"
        );
        assert!(!backend_display(HardwareBackend::Gpu(GpuBackend::Nvenc)).contains("gpu:"));
    }

    #[test]
    fn bool_choice_displays_yes_and_no() {
        assert_eq!(BoolChoice::ALL.len(), 2);
        assert_eq!(BoolChoice(false).to_string(), "No");
        assert_eq!(BoolChoice(true).to_string(), "Yes");
        assert_eq!(yes_no(false), "No");
        assert_eq!(yes_no(true), "Yes");
        // No lowercase Rust literal survives.
        for choice in BoolChoice::ALL {
            let text = choice.to_string();
            assert_ne!(text, "true");
            assert_ne!(text, "false");
        }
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
        assert_eq!(TargetFormat::Wav.label_for(JobMediaKind::Video), "♪ WAV");
        assert_eq!(TargetFormat::Wav.label_for(JobMediaKind::Audio), "WAV");
    }

    #[test]
    fn video_target_labels_mark_exactly_the_audio_extraction_targets() {
        let mut longest = 0;
        for &format in TargetFormat::VIDEO_TARGETS {
            let label = format.label_for(JobMediaKind::Video);
            if format.audio().is_some() {
                assert!(format.is_audio_extraction(JobMediaKind::Video));
                assert_eq!(label, format!("♪ {}", format.label()));
            } else {
                assert!(!format.is_audio_extraction(JobMediaKind::Video));
                assert_eq!(label, format.label());
            }
            longest = longest.max(label.chars().count());
        }
        assert!(
            longest <= 14,
            "longest Video target label grew to {longest} chars; the toolbar picker is sized for 14"
        );

        // The marker is exclusive to video sources.
        for &format in TargetFormat::ALL {
            assert!(!format.is_audio_extraction(JobMediaKind::Image));
            assert!(!format.is_audio_extraction(JobMediaKind::Audio));
            assert_eq!(format.label_for(JobMediaKind::Image), format.label());
            assert_eq!(format.label_for(JobMediaKind::Audio), format.label());
        }
        assert!(TargetFormat::Wav.is_audio_extraction(JobMediaKind::Video));
        assert!(!TargetFormat::Mp4.is_audio_extraction(JobMediaKind::Video));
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

    #[test]
    fn max_chars_for_width_clamps_sub_unit_estimate_to_one() {
        // 1px usable width with 12px font yields estimate < 1.0; must clamp to 1, not 0.
        assert_eq!(max_chars_for_width(9.0, 12.0, 8.0), 1);
    }

    #[test]
    fn gui_error_text_rewrites_cli_flags_and_raw_parser_text() {
        let text = gui_error_text(
            "cannot combine --bitrate with --quality: invalid digit found in string",
        );
        assert_eq!(
            text,
            "cannot combine Bitrate with Quality: is not a whole number"
        );
        assert!(!text.contains("--"));

        // Longest flag wins: TIFF compression is not rewritten into "Target format".
        assert_eq!(
            gui_error_text("--tiff-compression is only supported for .tiff"),
            "TIFF compression is only supported for .tiff"
        );
        assert_eq!(
            gui_error_text("rebuild with --features nvenc"),
            "rebuild with NVENC support"
        );

        let routed =
            gui_error_text("cannot route 'x.bin': unknown; use an explicit subcommand: `image`");
        assert_eq!(routed, "cannot route 'x.bin': unknown");
        assert!(!routed.contains("subcommand"));

        assert_eq!(gui_error_text("plain message"), "plain message");
    }

    #[test]
    fn media_facts_gate_audio_extraction() {
        assert!(MediaFacts::default().cannot_extract_audio());
        assert!(
            !MediaFacts {
                has_audio: true,
                is_animated_image: false,
            }
            .cannot_extract_audio()
        );
        // An animated image has no extractable audio track even if a stale
        // stream flag claims one.
        assert!(
            MediaFacts {
                has_audio: true,
                is_animated_image: true,
            }
            .cannot_extract_audio()
        );
    }

    #[test]
    fn format_preferences_route_each_media_kind() {
        let formats = FormatPreferences {
            image: TargetFormat::Png,
            audio: TargetFormat::Flac,
            video: TargetFormat::Mp4,
        };
        assert_eq!(formats.for_kind(JobMediaKind::Image), TargetFormat::Png);
        assert_eq!(formats.for_kind(JobMediaKind::Audio), TargetFormat::Flac);
        assert_eq!(formats.for_kind(JobMediaKind::Video), TargetFormat::Mp4);
    }

    #[test]
    fn fx_field_labels_are_human_readable() {
        assert_eq!(fx_field_label("fps_mode"), "FPS mode");
        assert_eq!(fx_field_label("audio_speed_mode"), "Speed mode");
        assert_eq!(fx_field_label("scale"), "Scale");
        // Unknown machine fields stay visible instead of disappearing.
        assert_eq!(fx_field_label("future_field"), "future_field");
    }

    #[test]
    fn field_errors_display_only_the_human_message() {
        let error = FieldError::new("fps", "FPS must be a positive number");
        assert_eq!(error.to_string(), "FPS must be a positive number");
        assert_eq!(error.field, "fps");
    }

    #[test]
    fn job_facts_start_unknown_and_are_attached_explicitly() {
        let entry = JobEntry::new(
            1,
            PathBuf::from("/tmp/clip.gif"),
            PathBuf::from("/tmp/clip.webp"),
            JobMediaKind::Video,
            TargetFormat::AnimatedWebp,
            BackendChoice::Auto,
        );
        assert_eq!(entry.facts, MediaFacts::default());
        let facts = MediaFacts {
            has_audio: false,
            is_animated_image: true,
        };
        assert_eq!(entry.with_facts(facts).facts, facts);
    }
}
