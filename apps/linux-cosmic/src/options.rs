//! Strict, headless encoding-option drafts and the single boundary parsers.
//!
//! The GUI collects raw text and narrow choices here. Every parser produces a
//! validated domain type or an explicit error; no layer downstream re-parses
//! user input. This mirrors `fastconv-cli` flag handling and always delegates
//! audio validation to [`fastconv_probe::parse_audio_encoding_request`].

use std::fmt;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use fastconv_domain::{
    AudioBitDepth, AudioBitrate, AudioChannels, AudioEncodeOptions, AudioEncodingOptions,
    AudioOutputFormat, AudioSampleRate, AudioTargetCodec, ChromaSubsampling, CompressionLevel,
    ExternalAudioMode, GpuBackend, HardwareBackend, HardwareDecodeBackend, HostHardware,
    ImageCompression, ImageEncodeOptions, ImageOutputFormat, ImageQuality, TargetAudioCodec,
    TargetVideoCodec, TiffCompressionKind, VideoBitrate, VideoContainerFormat, VideoQuality,
    VideoRateControl,
};
use fastconv_probe::{
    AudioEncodingRequest, ExternalAudioRequest, RequestedAudioCodec, RequestedVideoCodec,
    VideoTranscodeOptions, parse_audio_encoding_request, parse_audio_track,
};

use crate::model::BackendChoice;

// ---------------------------------------------------------------------------
// Narrow choice enums. Every `ALL` slice is the exact pick-list content.
// ---------------------------------------------------------------------------

/// Effort/speed choice for encoders exposing multiple compression levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompressionChoice {
    #[default]
    Auto,
    Fast,
    Balanced,
    Best,
}

impl CompressionChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 4] = [Self::Auto, Self::Fast, Self::Balanced, Self::Best];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Fast => "Fast",
            Self::Balanced => "Balanced",
            Self::Best => "Best",
        }
    }

    /// Resolved domain level, or `None` when the encoder keeps its default.
    #[must_use]
    pub const fn level(self) -> Option<CompressionLevel> {
        match self {
            Self::Auto => None,
            Self::Fast => Some(CompressionLevel::Fast),
            Self::Balanced => Some(CompressionLevel::Balanced),
            Self::Best => Some(CompressionLevel::Best),
        }
    }
}

impl fmt::Display for CompressionChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// TIFF compression family shown only for TIFF targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TiffCompressionChoice {
    #[default]
    Auto,
    Deflate,
    Lzw,
    Packbits,
    None,
}

impl TiffCompressionChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Deflate,
        Self::Lzw,
        Self::Packbits,
        Self::None,
    ];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Deflate => "Deflate",
            Self::Lzw => "LZW",
            Self::Packbits => "PackBits",
            Self::None => "None",
        }
    }

    /// Resolved domain compression kind, or `None` for the encoder default.
    #[must_use]
    pub const fn kind(self) -> Option<TiffCompressionKind> {
        match self {
            Self::Auto => None,
            Self::Deflate => Some(TiffCompressionKind::Deflate),
            Self::Lzw => Some(TiffCompressionKind::Lzw),
            Self::Packbits => Some(TiffCompressionKind::Packbits),
            Self::None => Some(TiffCompressionKind::None),
        }
    }
}

impl fmt::Display for TiffCompressionChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Chroma subsampling choice shown only for JPEG and AVIF targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChromaChoice {
    #[default]
    Auto,
    Yuv420,
    Yuv444,
}

impl ChromaChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 3] = [Self::Auto, Self::Yuv420, Self::Yuv444];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Yuv420 => "4:2:0",
            Self::Yuv444 => "4:4:4",
        }
    }

    /// Resolved domain subsampling, or `None` for the encoder default.
    #[must_use]
    pub const fn chroma(self) -> Option<ChromaSubsampling> {
        match self {
            Self::Auto => None,
            Self::Yuv420 => Some(ChromaSubsampling::Yuv420),
            Self::Yuv444 => Some(ChromaSubsampling::Yuv444),
        }
    }
}

impl fmt::Display for ChromaChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Audio codec choice, filtered by `AudioOutputFormat::supported_codecs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioCodecChoice {
    #[default]
    Auto,
    Pcm,
    Flac,
    Opus,
    Vorbis,
    Mp3,
    Aac,
    Alac,
}

impl AudioCodecChoice {
    /// All selectable values in CLI help order.
    pub const ALL: [Self; 8] = [
        Self::Auto,
        Self::Pcm,
        Self::Flac,
        Self::Opus,
        Self::Vorbis,
        Self::Mp3,
        Self::Aac,
        Self::Alac,
    ];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Pcm => "PCM",
            Self::Flac => "FLAC",
            Self::Opus => "Opus",
            Self::Vorbis => "Vorbis",
            Self::Mp3 => "MP3",
            Self::Aac => "AAC",
            Self::Alac => "ALAC",
        }
    }

    /// Domain codec, or `None` when the container's default applies.
    #[must_use]
    pub const fn codec(self) -> Option<AudioTargetCodec> {
        match self {
            Self::Auto => None,
            Self::Pcm => Some(AudioTargetCodec::Pcm),
            Self::Flac => Some(AudioTargetCodec::Flac),
            Self::Opus => Some(AudioTargetCodec::Opus),
            Self::Vorbis => Some(AudioTargetCodec::Vorbis),
            Self::Mp3 => Some(AudioTargetCodec::Mp3),
            Self::Aac => Some(AudioTargetCodec::Aac),
            Self::Alac => Some(AudioTargetCodec::Alac),
        }
    }

    /// CLI-facing name passed to the canonical probe parser.
    #[must_use]
    pub const fn cli_name(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Pcm => Some("pcm"),
            Self::Flac => Some("flac"),
            Self::Opus => Some("opus"),
            Self::Vorbis => Some("vorbis"),
            Self::Mp3 => Some("mp3"),
            Self::Aac => Some("aac"),
            Self::Alac => Some("alac"),
        }
    }

    /// Whether this codec can be stored in `format`.
    #[must_use]
    pub fn supported_for(self, format: AudioOutputFormat) -> bool {
        self.codec()
            .is_none_or(|codec| format.supported_codecs().contains(&codec))
    }

    /// All choices selectable for `format`, in display order.
    #[must_use]
    pub fn supported_choices(format: AudioOutputFormat) -> Vec<Self> {
        Self::ALL
            .into_iter()
            .filter(|choice| choice.supported_for(format))
            .collect()
    }
}

impl fmt::Display for AudioCodecChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Mutually exclusive audio rate-control mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioRateMode {
    #[default]
    Default,
    Bitrate,
    Quality,
}

impl AudioRateMode {
    /// All selectable values in display order.
    pub const ALL: [Self; 3] = [Self::Default, Self::Bitrate, Self::Quality];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Bitrate => "Bitrate (kbps)",
            Self::Quality => "Quality (0-100)",
        }
    }
}

impl fmt::Display for AudioRateMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// PCM depth choice for lossless audio targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioBitDepthChoice {
    #[default]
    Auto,
    Bits8,
    Bits16,
    Bits24,
    Bits32,
    Float32,
}

impl AudioBitDepthChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Bits8,
        Self::Bits16,
        Self::Bits24,
        Self::Bits32,
        Self::Float32,
    ];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Bits8 => "8",
            Self::Bits16 => "16",
            Self::Bits24 => "24",
            Self::Bits32 => "32",
            Self::Float32 => "Float32",
        }
    }

    /// Value understood by `fastconv_probe::parse_audio_bit_depth`.
    #[must_use]
    pub const fn probe_value(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Bits8 => Some("8"),
            Self::Bits16 => Some("16"),
            Self::Bits24 => Some("24"),
            Self::Bits32 => Some("32"),
            Self::Float32 => Some("float32"),
        }
    }

    /// Resolved domain depth.
    #[must_use]
    pub const fn depth(self) -> Option<AudioBitDepth> {
        match self {
            Self::Auto => None,
            Self::Bits8 => Some(AudioBitDepth::Int8),
            Self::Bits16 => Some(AudioBitDepth::Int16),
            Self::Bits24 => Some(AudioBitDepth::Int24),
            Self::Bits32 => Some(AudioBitDepth::Int32),
            Self::Float32 => Some(AudioBitDepth::Float32),
        }
    }
}

impl fmt::Display for AudioBitDepthChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Video codec choice, including stream copy and animation codecs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoCodecChoice {
    #[default]
    Auto,
    Copy,
    H264,
    Hevc,
    Av1,
    Vp9,
    Mjpeg,
    Gif,
    Webp,
    Apng,
    Jxl,
    Avif,
    Heic,
}

impl VideoCodecChoice {
    /// All selectable values in CLI help order.
    pub const ALL: [Self; 13] = [
        Self::Auto,
        Self::Copy,
        Self::H264,
        Self::Hevc,
        Self::Av1,
        Self::Vp9,
        Self::Mjpeg,
        Self::Gif,
        Self::Webp,
        Self::Apng,
        Self::Jxl,
        Self::Avif,
        Self::Heic,
    ];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Copy => "Copy (stream)",
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
            Self::Vp9 => "VP9",
            Self::Mjpeg => "MJPEG",
            Self::Gif => "GIF",
            Self::Webp => "WebP",
            Self::Apng => "APNG",
            Self::Jxl => "JXL",
            Self::Avif => "AVIF",
            Self::Heic => "HEIC",
        }
    }

    /// Domain codec, or `None` for Auto/Copy.
    #[must_use]
    pub const fn target(self) -> Option<TargetVideoCodec> {
        match self {
            Self::Auto | Self::Copy => None,
            Self::H264 => Some(TargetVideoCodec::H264),
            Self::Hevc => Some(TargetVideoCodec::Hevc),
            Self::Av1 => Some(TargetVideoCodec::Av1),
            Self::Vp9 => Some(TargetVideoCodec::Vp9),
            Self::Mjpeg => Some(TargetVideoCodec::Mjpeg),
            Self::Gif => Some(TargetVideoCodec::Gif),
            Self::Webp => Some(TargetVideoCodec::Webp),
            Self::Apng => Some(TargetVideoCodec::Apng),
            Self::Jxl => Some(TargetVideoCodec::Jxl),
            Self::Avif => Some(TargetVideoCodec::Avif),
            Self::Heic => Some(TargetVideoCodec::Heic),
        }
    }

    /// Whether this choice is legal for `container`.
    #[must_use]
    pub fn supported_for(self, container: VideoContainerFormat) -> bool {
        match self {
            Self::Auto => true,
            Self::Copy => container.supports_remux(),
            codec => codec
                .target()
                .is_some_and(|codec| codec.supported_containers().contains(&container)),
        }
    }

    /// All choices selectable for `container`, in display order. `Copy` is only
    /// offered for containers that support stream copy.
    #[must_use]
    pub fn supported_choices(container: VideoContainerFormat) -> Vec<Self> {
        Self::ALL
            .into_iter()
            .filter(|choice| choice.supported_for(container))
            .collect()
    }
}

impl fmt::Display for VideoCodecChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// In-container audio codec choice, hidden entirely for animation containers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoAudioCodecChoice {
    #[default]
    Auto,
    Copy,
    None,
    Aac,
    Opus,
    Mp3,
    Vorbis,
    Flac,
    Pcm,
}

impl VideoAudioCodecChoice {
    /// All selectable values in CLI help order.
    pub const ALL: [Self; 9] = [
        Self::Auto,
        Self::Copy,
        Self::None,
        Self::Aac,
        Self::Opus,
        Self::Mp3,
        Self::Vorbis,
        Self::Flac,
        Self::Pcm,
    ];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Copy => "Copy (stream)",
            Self::None => "None (drop)",
            Self::Aac => "AAC",
            Self::Opus => "Opus",
            Self::Mp3 => "MP3",
            Self::Vorbis => "Vorbis",
            Self::Flac => "FLAC",
            Self::Pcm => "PCM",
        }
    }

    /// Domain codec, or `None` for Auto/Copy/None.
    #[must_use]
    pub const fn target(self) -> Option<TargetAudioCodec> {
        match self {
            Self::Auto | Self::Copy | Self::None => None,
            Self::Aac => Some(TargetAudioCodec::Aac),
            Self::Opus => Some(TargetAudioCodec::Opus),
            Self::Mp3 => Some(TargetAudioCodec::Mp3),
            Self::Vorbis => Some(TargetAudioCodec::Vorbis),
            Self::Flac => Some(TargetAudioCodec::Flac),
            Self::Pcm => Some(TargetAudioCodec::Pcm),
        }
    }

    /// Whether this choice is legal for `container`.
    #[must_use]
    pub fn supported_for(self, container: VideoContainerFormat) -> bool {
        self.target()
            .is_none_or(|codec| codec.supported_containers().contains(&container))
            && (!container.is_animation() || matches!(self, Self::Auto | Self::Copy | Self::None))
    }

    /// All choices selectable for `container`. Animation containers have no
    /// audio track at all, so their pick list is empty (the control is hidden).
    #[must_use]
    pub fn supported_choices(container: VideoContainerFormat) -> Vec<Self> {
        if container.is_animation() {
            return Vec::new();
        }
        Self::ALL
            .into_iter()
            .filter(|choice| choice.supported_for(container))
            .collect()
    }
}

impl fmt::Display for VideoAudioCodecChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Video rate-control mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoRateMode {
    #[default]
    Default,
    Quality,
    Bitrate,
}

impl VideoRateMode {
    /// All selectable values in display order.
    pub const ALL: [Self; 3] = [Self::Default, Self::Quality, Self::Bitrate];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Quality => "Quality (0-100)",
            Self::Bitrate => "Bitrate (e.g. 500k)",
        }
    }
}

impl fmt::Display for VideoRateMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Explicit hardware-decode request. `Auto` is the only mode allowed to
/// resolve to CPU decode; forced modes go straight to plan validation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HwDecodeChoice {
    #[default]
    Auto,
    Cpu,
    Nvdec,
    MediaCodec,
    V4l2,
    VideoToolbox,
}

impl HwDecodeChoice {
    /// All selectable values in CLI help order.
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Cpu,
        Self::Nvdec,
        Self::MediaCodec,
        Self::V4l2,
        Self::VideoToolbox,
    ];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Nvdec => "NVDEC",
            Self::MediaCodec => "MediaCodec",
            Self::V4l2 => "V4L2",
            Self::VideoToolbox => "VideoToolbox",
        }
    }

    /// Resolved domain decode backend.
    #[must_use]
    pub const fn backend(self) -> HardwareDecodeBackend {
        match self {
            Self::Auto => HardwareDecodeBackend::Auto,
            Self::Cpu => HardwareDecodeBackend::Cpu,
            Self::Nvdec => HardwareDecodeBackend::Nvdec,
            Self::MediaCodec => HardwareDecodeBackend::MediaCodec,
            Self::V4l2 => HardwareDecodeBackend::V4l2,
            Self::VideoToolbox => HardwareDecodeBackend::VideoToolbox,
        }
    }

    /// Whether this is an explicit (non-`Auto`) request.
    #[must_use]
    pub const fn is_forced(self) -> bool {
        !matches!(self, Self::Auto)
    }
}

impl fmt::Display for HwDecodeChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Worker-count choice: automatic or an explicit validated count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThreadChoice {
    #[default]
    Auto,
    Explicit,
}

impl ThreadChoice {
    /// Both selectable values.
    pub const ALL: [Self; 2] = [Self::Auto, Self::Explicit];

    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Explicit => "Fixed",
        }
    }
}

impl fmt::Display for ThreadChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

// ---------------------------------------------------------------------------
// Drafts: raw text and choices, owned by the GUI. Parsing is explicit.
// ---------------------------------------------------------------------------

/// Draft of all image-specific encoding options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageOptionsDraft {
    /// Raw `0..=100` quality; empty means the encoder default.
    pub quality: String,
    /// Lossless toggle (mutually exclusive with a quality value).
    pub lossless: bool,
    pub compression: CompressionChoice,
    pub tiff: TiffCompressionChoice,
    pub chroma: ChromaChoice,
}

/// Draft of all audio-specific encoding options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AudioOptionsDraft {
    pub codec: AudioCodecChoice,
    pub rate: AudioRateMode,
    pub rate_value: String,
    pub sample_rate: String,
    pub channels: String,
    pub bit_depth: AudioBitDepthChoice,
    pub track: String,
}

/// Draft of all video/remux-specific encoding options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoOptionsDraft {
    /// Stream-copy mode: no decode, no filters and no re-encode.
    pub remux: bool,
    pub vcodec: VideoCodecChoice,
    pub acodec: VideoAudioCodecChoice,
    pub rate: VideoRateMode,
    pub rate_value: String,
    /// Audio-in-video bitrate in kbps (formatted into canonical probe syntax).
    pub abitrate: String,
    pub asample_rate: String,
    pub achannels: String,
    /// Mutually exclusive with `replace_audio`.
    pub add_audio: Option<PathBuf>,
    /// Mutually exclusive with `add_audio`.
    pub replace_audio: Option<PathBuf>,
    pub hwdecode: HwDecodeChoice,
}

/// Draft of options shared by every category.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SharedOptionsDraft {
    pub threads: ThreadChoice,
    pub threads_value: String,
    pub backend: BackendChoice,
}

/// Complete editable option state. Cheap to clone into an execution request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodingOptions {
    pub image: ImageOptionsDraft,
    pub audio: AudioOptionsDraft,
    pub video: VideoOptionsDraft,
    pub shared: SharedOptionsDraft,
}

/// Numeric/text field of the encoding options drawer that produced a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionField {
    Threads,
    ImageQuality,
    AudioRateValue,
    AudioSampleRate,
    AudioChannels,
    AudioTrack,
    VideoRateValue,
    AudioInBitrate,
    AudioInSampleRate,
    AudioInChannels,
}

impl OptionField {
    /// Human label of the input this field identifies.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Threads => "Workers",
            Self::ImageQuality => "Quality",
            Self::AudioRateValue => "Bitrate / quality",
            Self::AudioSampleRate => "Sample rate",
            Self::AudioChannels => "Channels",
            Self::AudioTrack => "Audio track",
            Self::VideoRateValue => "Quality / bitrate",
            Self::AudioInBitrate => "Audio bitrate",
            Self::AudioInSampleRate => "Audio sample rate",
            Self::AudioInChannels => "Audio channels",
        }
    }
}

/// One validation failure of the encoding options, carrying the field whose
/// input must render with the error border.
///
/// `field` is `None` for picker-level conflicts (an unsupported codec for the
/// target, mutually exclusive modes) that no text input owns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptionValidationError {
    pub field: Option<OptionField>,
    pub message: String,
}

impl OptionValidationError {
    /// Error owned by one text input.
    #[must_use]
    pub fn field(field: OptionField, message: impl Into<String>) -> Self {
        Self {
            field: Some(field),
            message: message.into(),
        }
    }

    /// Error not owned by a single text input.
    #[must_use]
    pub fn general(message: impl Into<String>) -> Self {
        Self {
            field: None,
            message: message.into(),
        }
    }
}

impl fmt::Display for OptionValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for OptionValidationError {}

/// Validated image compression + encoder options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedImageOptions {
    pub compression: Option<ImageCompression>,
    pub encode: ImageEncodeOptions,
}

/// Validated audio encoding request and optional extraction track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedAudioOptions {
    pub request: AudioEncodingRequest,
    pub track: Option<usize>,
}

/// Validated video/remux options ready for the probe boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedVideoOptions {
    pub remux: bool,
    pub video_codec: Option<RequestedVideoCodec>,
    pub audio_codec: Option<RequestedAudioCodec>,
    pub transcode: VideoTranscodeOptions,
    pub decode: HardwareDecodeBackend,
}

// ---------------------------------------------------------------------------
// Strict parsers. Each returns a human-readable error suitable for the UI.
// ---------------------------------------------------------------------------

/// Parse an explicit worker count. `Auto` yields `None` so the probe boundary
/// uses its own default, which honours `ResourceBudget::desktop_default()`.
///
/// # Errors
///
/// Returns an error for a fixed choice with empty, non-numeric, zero or
/// overflowing input.
pub fn parse_threads(
    choice: ThreadChoice,
    raw: &str,
) -> Result<Option<NonZeroUsize>, OptionValidationError> {
    match choice {
        ThreadChoice::Auto => Ok(None),
        ThreadChoice::Explicit => {
            let trimmed = raw.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(OptionValidationError::field(
                    OptionField::Threads,
                    "Worker count must be a positive whole number",
                ));
            }
            match trimmed.parse::<usize>() {
                Ok(0) => Err(OptionValidationError::field(
                    OptionField::Threads,
                    "Worker count must be at least 1",
                )),
                Ok(value) => NonZeroUsize::new(value).map(Some).ok_or_else(|| {
                    OptionValidationError::field(
                        OptionField::Threads,
                        "Worker count must be a positive whole number",
                    )
                }),
                Err(_) => Err(OptionValidationError::field(
                    OptionField::Threads,
                    "Worker count is too large",
                )),
            }
        }
    }
}

/// Formats a kbps text field into the canonical syntax accepted by
/// `fastconv_probe::parse_audio_bitrate`.
///
/// A bare `"192"` becomes `"192k"` so it means 192 kbps (192000 bps), never
/// 192 bps. Values already carrying a `k`/`kbps` suffix pass through unchanged.
///
/// # Errors
///
/// Returns an error for empty, non-numeric or zero input.
pub fn format_audio_bitrate_kbps(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.ends_with("kbps") || lowered.ends_with('k') {
        let digits = trimmed
            .get(..trimmed.len() - if lowered.ends_with("kbps") { 4 } else { 1 })
            .unwrap_or("");
        if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Ok(trimmed.to_owned());
        }
        return Err("Bitrate must be a whole number in kbps (e.g. 192)".to_owned());
    }
    if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("Bitrate must be a whole number in kbps (e.g. 192)".to_owned());
    }
    if trimmed == "0" {
        return Err("Bitrate must be greater than zero".to_owned());
    }
    Ok(format!("{trimmed}k"))
}

/// Parse image options for a concrete output format.
///
/// # Errors
///
/// Returns an error when a control is not supported by `format`, when quality
/// and lossless are combined, or when raw numeric input is malformed.
pub fn parse_image(
    format: ImageOutputFormat,
    draft: &ImageOptionsDraft,
) -> Result<PreparedImageOptions, OptionValidationError> {
    use OptionValidationError as Error;

    let lossy_capable = matches!(
        format,
        ImageOutputFormat::Webp
            | ImageOutputFormat::Jpeg
            | ImageOutputFormat::Jxl
            | ImageOutputFormat::Avif
            | ImageOutputFormat::Heic
    );
    let lossless_toggle = matches!(format, ImageOutputFormat::Webp | ImageOutputFormat::Jxl);

    let quality_raw = draft.quality.trim();
    if !quality_raw.is_empty() && draft.lossless {
        return Err(Error::general(
            "Lossless output cannot be combined with a quality value",
        ));
    }
    let quality = if quality_raw.is_empty() {
        None
    } else {
        if !lossy_capable {
            return Err(Error::general(format!(
                "{format} is a lossless format; remove the quality value"
            )));
        }
        let value = parse_quality(OptionField::ImageQuality, quality_raw)?;
        Some(ImageQuality::new(value).map_err(|_| {
            Error::field(
                OptionField::ImageQuality,
                "Quality must be a whole number from 0 to 100",
            )
        })?)
    };
    if draft.lossless
        && !lossless_toggle
        && format != ImageOutputFormat::Png
        && format != ImageOutputFormat::Bmp
        && format != ImageOutputFormat::Qoi
        && format != ImageOutputFormat::Tiff
        && format != ImageOutputFormat::Ico
        && format != ImageOutputFormat::Pnm
    {
        return Err(Error::general(format!(
            "{format} does not support lossless output; use a lossy quality instead"
        )));
    }

    let level = draft.compression.level();
    if level.is_some() {
        let allowed = matches!(
            format,
            ImageOutputFormat::Png
                | ImageOutputFormat::Webp
                | ImageOutputFormat::Jxl
                | ImageOutputFormat::Avif
                | ImageOutputFormat::Tiff
        );
        if !allowed {
            return Err(Error::general(format!(
                "Compression level is not available for {format}"
            )));
        }
    }
    let tiff = draft.tiff.kind();
    if tiff.is_some() && format != ImageOutputFormat::Tiff {
        return Err(Error::general(
            "TIFF compression is only available for TIFF targets",
        ));
    }
    if tiff.is_some_and(|kind| kind != TiffCompressionKind::Deflate)
        && level.is_some()
        && format == ImageOutputFormat::Tiff
    {
        return Err(Error::general(
            "TIFF compression with a non-Deflate mode does not use a compression level; choose Deflate or Auto",
        ));
    }
    let chroma = draft.chroma.chroma();
    if chroma.is_some() && !matches!(format, ImageOutputFormat::Jpeg | ImageOutputFormat::Avif) {
        return Err(Error::general(
            "Chroma subsampling is only available for JPEG and AVIF",
        ));
    }

    let compression = if draft.lossless {
        Some(ImageCompression::Lossless)
    } else {
        quality.map(|quality| ImageCompression::Lossy { quality })
    };
    Ok(PreparedImageOptions {
        compression,
        encode: ImageEncodeOptions {
            compression_level: level,
            tiff_compression: tiff,
            chroma,
        },
    })
}

/// Parse a `0..=100` quality value with a GUI message, never a raw
/// `ParseIntError`.
fn parse_quality(field: OptionField, raw: &str) -> Result<u8, OptionValidationError> {
    let message = "Quality must be a whole number from 0 to 100";
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(OptionValidationError::field(field, message));
    }
    let value = raw
        .parse::<u8>()
        .map_err(|_| OptionValidationError::field(field, message))?;
    if value > 100 {
        return Err(OptionValidationError::field(field, message));
    }
    Ok(value)
}

/// Validate that an explicit backend is available for this build/host.
/// `Auto` and CPU are always accepted; GPU choices require a detected adapter
/// and NVENC additionally requires the compile-time feature.
///
/// # Errors
///
/// Returns an explicit error for an unavailable or uncompiled backend; never
/// falls back to CPU.
pub fn validate_backend_available(
    choice: BackendChoice,
    nvenc_compiled: bool,
    hardware: Option<&HostHardware>,
) -> Result<(), String> {
    let Some(gpu) = choice.to_gpu_backend() else {
        return Ok(());
    };
    if gpu == GpuBackend::Nvenc && !nvenc_compiled {
        return Err("NVENC is not enabled in this build".to_owned());
    }
    let Some(hardware) = hardware else {
        return Err(format!(
            "hardware probe unavailable; cannot confirm {gpu} support"
        ));
    };
    if hardware.find_gpu_backend(gpu).is_none() {
        return Err(format!("backend {gpu} is not available on this host"));
    }
    Ok(())
}

/// Parse audio options for a concrete output format, delegating every value
/// check to the canonical probe boundary.
///
/// # Errors
///
/// Returns an error for an unsupported codec, malformed rate/sample/channel
/// input, or an invalid audio track index.
pub fn parse_audio(
    format: AudioOutputFormat,
    draft: &AudioOptionsDraft,
) -> Result<PreparedAudioOptions, OptionValidationError> {
    use OptionValidationError as Error;

    if !draft.codec.supported_for(format) {
        return Err(Error::general(format!(
            "{} cannot carry the {} codec",
            format.container_label(),
            draft.codec
        )));
    }
    // A Default rate choice means "no rate control": stray text must not be
    // silently discarded, or a typo would produce a wrong-quality encode.
    if matches!(draft.rate, AudioRateMode::Default) && !draft.rate_value.trim().is_empty() {
        return Err(Error::field(
            OptionField::AudioRateValue,
            "Default rate control ignores rate text; clear the field or choose Bitrate/Quality",
        ));
    }
    let codec = draft.codec.cli_name();
    let (bitrate, quality) = match draft.rate {
        AudioRateMode::Default => (None, None),
        AudioRateMode::Bitrate => (
            Some(
                format_audio_bitrate_kbps(&draft.rate_value)
                    .map_err(|message| Error::field(OptionField::AudioRateValue, message))?,
            ),
            None,
        ),
        AudioRateMode::Quality => {
            let raw = draft.rate_value.trim();
            if raw.is_empty() {
                return Err(Error::field(
                    OptionField::AudioRateValue,
                    "Quality must be a whole number from 0 to 100",
                ));
            }
            parse_quality(OptionField::AudioRateValue, raw)?;
            (None, Some(raw.to_owned()))
        }
    };
    let sample_rate = non_empty(&draft.sample_rate);
    if let Some(raw) = sample_rate
        && raw.parse::<u32>().is_err()
    {
        return Err(Error::field(
            OptionField::AudioSampleRate,
            "Sample rate must be a whole number in Hz (e.g. 48000)",
        ));
    }
    let channels = non_empty(&draft.channels);
    if let Some(raw) = channels
        && raw.parse::<u16>().is_err()
    {
        return Err(Error::field(
            OptionField::AudioChannels,
            "Channels must be a whole number from 1 to 8",
        ));
    }
    let bit_depth = draft.bit_depth.probe_value();
    let request = parse_audio_encoding_request(
        codec,
        bitrate.as_deref(),
        quality.as_deref(),
        sample_rate,
        channels,
        bit_depth,
    )
    .map_err(|error| Error::general(crate::model::gui_error_text(&error)))?;
    // The probe parser checks each field in isolation; compatibility with the
    // output format's resolved codec is otherwise checked only once planning
    // starts. Surface it here so live validation catches e.g. WAV + Auto +
    // bitrate before the job is queued, with the planner's own diagnostic.
    let resolved = format
        .resolve_codec(request.codec)
        .map_err(|err| Error::general(crate::model::gui_error_text(&err.to_string())))?;
    AudioEncodingOptions::for_codec(
        format,
        resolved,
        request.rate_control,
        request.sample_rate,
        request.channels,
        request.bit_depth,
    )
    .map_err(|err| Error::general(crate::model::gui_error_text(&err.to_string())))?;
    let track = non_empty(&draft.track)
        .map(parse_audio_track)
        .transpose()
        .map_err(|err| {
            Error::field(
                OptionField::AudioTrack,
                crate::model::gui_error_text(&err.to_string()),
            )
        })?;
    let request = AudioEncodingRequest { track, ..request };
    Ok(PreparedAudioOptions { request, track })
}

fn non_empty(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

/// Context used to reject remux mode when a transcode-only setting is active.
// Four independent flags are intentional: each maps to a distinct CLI flag
// family and the validator reports which family conflicted.
#[allow(
    clippy::struct_excessive_bools,
    reason = "four independent CLI-flag families"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemuxContext {
    /// Any spatial, temporal or audio FX stage is active.
    pub has_fx: bool,
    /// The target is a video-to-audio extraction (`format.audio().is_some()`).
    pub video_to_audio: bool,
    /// Explicit backend other than Auto/CPU.
    pub explicit_gpu_backend: bool,
    /// Transcode-only flags/choices: vcodec, acodec, rate control, audio-in-video,
    /// add/replace audio and forced hardware decode.
    pub transcode_flags: bool,
}

/// Validate an explicit Remux (Stream Copy) request before any planning.
///
/// # Errors
///
/// Returns an error for animation targets, audio-extraction targets, active FX,
/// GPU backends or any transcode-only flag.
pub fn validate_remux(
    container: VideoContainerFormat,
    context: &RemuxContext,
) -> Result<(), String> {
    if !container.supports_remux() {
        return Err(format!(
            "{} animation targets cannot be stream-copied",
            container.label()
        ));
    }
    if context.video_to_audio {
        return Err("remux cannot extract audio; choose an audio target instead".to_owned());
    }
    if context.has_fx {
        return Err("remux (stream copy) cannot apply FX filters".to_owned());
    }
    if context.explicit_gpu_backend {
        return Err("remux (stream copy) is CPU-only; choose backend Auto or CPU".to_owned());
    }
    if context.transcode_flags {
        return Err(
            "remux (stream copy) cannot be combined with transcode-only options".to_owned(),
        );
    }
    Ok(())
}

/// Parse video/remux options for a concrete container.
///
/// # Errors
///
/// Returns an error for an invalid codec/container pair, illegal rate control
/// with stream copy, malformed numeric input, conflicting external audio
/// choices, or options on a container that has no audio track.
pub fn parse_video(
    container: VideoContainerFormat,
    draft: &VideoOptionsDraft,
) -> Result<PreparedVideoOptions, OptionValidationError> {
    use OptionValidationError as Error;

    if !draft.vcodec.supported_for(container) {
        return Err(Error::general(format!(
            "{} cannot carry the {} video codec",
            container.label(),
            draft.vcodec
        )));
    }
    if !draft.acodec.supported_for(container) {
        return Err(Error::general(format!(
            "{} cannot carry the {} audio codec",
            container.label(),
            draft.acodec
        )));
    }

    let vcodec = match draft.vcodec {
        VideoCodecChoice::Auto => None,
        VideoCodecChoice::Copy => Some(RequestedVideoCodec::Copy),
        other => other.target().map(RequestedVideoCodec::Encode),
    };
    let acodec = match draft.acodec {
        VideoAudioCodecChoice::Auto => None,
        VideoAudioCodecChoice::Copy => Some(RequestedAudioCodec::Copy),
        VideoAudioCodecChoice::None => Some(RequestedAudioCodec::Drop),
        other => other.target().map(RequestedAudioCodec::Encode),
    };

    let copy = vcodec == Some(RequestedVideoCodec::Copy);
    if copy && draft.rate != VideoRateMode::Default {
        return Err(Error::general(
            "Rate control cannot be combined with stream copy",
        ));
    }
    let rate_control = parse_video_rate_control(container, draft)?;

    let audio_options = AudioEncodeOptions::new(
        parse_optional_bitrate(&draft.abitrate)?,
        parse_optional_sample_rate(&draft.asample_rate)?,
        parse_optional_channels(&draft.achannels)?,
    );
    if !audio_options.is_empty() && !container.supports_audio() {
        return Err(Error::general(format!(
            "{} containers have no audio track",
            container.label()
        )));
    }
    let copy_or_drop = matches!(
        acodec,
        Some(RequestedAudioCodec::Copy | RequestedAudioCodec::Drop)
    );
    if copy_or_drop && !audio_options.is_empty() {
        return Err(Error::general(
            "Audio-in-video options require audio re-encoding",
        ));
    }

    let external_audio = parse_external_audio(container, draft, copy_or_drop)?;

    let mut transcode = VideoTranscodeOptions::new(rate_control, audio_options);
    if let Some(request) = external_audio {
        transcode = transcode.with_external_audio(request.path, request.mode);
    }
    Ok(PreparedVideoOptions {
        remux: draft.remux,
        video_codec: vcodec,
        audio_codec: acodec,
        transcode,
        decode: draft.hwdecode.backend(),
    })
}

fn parse_video_rate_control(
    container: VideoContainerFormat,
    draft: &VideoOptionsDraft,
) -> Result<Option<VideoRateControl>, OptionValidationError> {
    use OptionValidationError as Error;

    match draft.rate {
        VideoRateMode::Default => {
            // Default means "no explicit rate control": reject stray text
            // instead of silently dropping a value the user typed.
            let stray = draft.rate_value.trim();
            if !stray.is_empty() {
                return Err(Error::field(
                    OptionField::VideoRateValue,
                    "Default rate control ignores rate text; clear the field or choose Quality/Bitrate",
                ));
            }
            Ok(None)
        }
        VideoRateMode::Quality => {
            let raw = draft.rate_value.trim();
            let value = parse_quality(OptionField::VideoRateValue, raw)?;
            Ok(Some(VideoRateControl::Quality(
                VideoQuality::new(value).map_err(|_| {
                    Error::field(
                        OptionField::VideoRateValue,
                        "Quality must be a whole number from 0 to 100",
                    )
                })?,
            )))
        }
        VideoRateMode::Bitrate => {
            let raw = draft.rate_value.trim();
            if container.is_animation() {
                return Err(Error::general(format!(
                    "{} animation encoding accepts only quality, not bitrate",
                    container.label()
                )));
            }
            if draft.vcodec.target() == Some(TargetVideoCodec::Mjpeg) {
                return Err(Error::general(
                    "MJPEG encoding accepts only quality, not bitrate",
                ));
            }
            Ok(Some(VideoRateControl::Bitrate(
                VideoBitrate::parse(raw).map_err(|err| {
                    Error::field(
                        OptionField::VideoRateValue,
                        crate::model::gui_error_text(&err.to_string()),
                    )
                })?,
            )))
        }
    }
}

fn parse_external_audio(
    container: VideoContainerFormat,
    draft: &VideoOptionsDraft,
    copy_or_drop: bool,
) -> Result<Option<ExternalAudioRequest>, OptionValidationError> {
    use OptionValidationError as Error;

    if draft.add_audio.is_some() && draft.replace_audio.is_some() {
        return Err(Error::general(
            "Add audio and Replace audio are mutually exclusive",
        ));
    }
    let external = match (&draft.add_audio, &draft.replace_audio) {
        (Some(path), _) => Some(ExternalAudioRequest {
            path: path.clone(),
            mode: ExternalAudioMode::Append,
        }),
        (None, Some(path)) => Some(ExternalAudioRequest {
            path: path.clone(),
            mode: ExternalAudioMode::Replace,
        }),
        (None, None) => None,
    };
    if external.is_some() {
        if !container.supports_audio() {
            return Err(Error::general(format!(
                "{} containers have no audio track",
                container.label()
            )));
        }
        if copy_or_drop {
            return Err(Error::general("External audio requires audio re-encoding"));
        }
    }
    Ok(external)
}

fn parse_optional_bitrate(raw: &str) -> Result<Option<AudioBitrate>, OptionValidationError> {
    non_empty(raw)
        .map(|raw| {
            let formatted = format_audio_bitrate_kbps(raw).map_err(|message| {
                OptionValidationError::field(OptionField::AudioInBitrate, message)
            })?;
            let bps = fastconv_probe::parse_audio_bitrate(&formatted).map_err(|err| {
                OptionValidationError::field(
                    OptionField::AudioInBitrate,
                    crate::model::gui_error_text(&err.to_string()),
                )
            })?;
            AudioBitrate::new(bps.bps()).map_err(|err| {
                OptionValidationError::field(
                    OptionField::AudioInBitrate,
                    crate::model::gui_error_text(&err.to_string()),
                )
            })
        })
        .transpose()
}

fn parse_optional_sample_rate(raw: &str) -> Result<Option<AudioSampleRate>, OptionValidationError> {
    non_empty(raw)
        .map(|raw| {
            let hz = raw.parse::<u32>().map_err(|_| {
                OptionValidationError::field(
                    OptionField::AudioInSampleRate,
                    "Sample rate must be a whole number in Hz (e.g. 48000)",
                )
            })?;
            AudioSampleRate::new(hz).map_err(|err| {
                OptionValidationError::field(
                    OptionField::AudioInSampleRate,
                    crate::model::gui_error_text(&err.to_string()),
                )
            })
        })
        .transpose()
}

fn parse_optional_channels(raw: &str) -> Result<Option<AudioChannels>, OptionValidationError> {
    non_empty(raw)
        .map(|raw| {
            let count = raw.parse::<u16>().map_err(|_| {
                OptionValidationError::field(
                    OptionField::AudioInChannels,
                    "Channels must be a whole number from 1 to 8",
                )
            })?;
            AudioChannels::new(count).map_err(|err| {
                OptionValidationError::field(
                    OptionField::AudioInChannels,
                    crate::model::gui_error_text(&err.to_string()),
                )
            })
        })
        .transpose()
}

/// Resolved backend for an explicit choice; `Auto`/CPU both mean CPU here.
///
/// Auto may pick NVENC only at the job level, where the media kind, remux
/// state and resolved codec are known (`runner::backend_for`). This mapping
/// is exhaustive and never invents a GPU or silently substitutes NVENC.
#[must_use]
pub fn hardware_backend(choice: BackendChoice) -> HardwareBackend {
    match choice {
        BackendChoice::Nvenc => HardwareBackend::Gpu(GpuBackend::Nvenc),
        BackendChoice::Vaapi => HardwareBackend::Gpu(GpuBackend::Vaapi),
        BackendChoice::Qsv => HardwareBackend::Gpu(GpuBackend::Qsv),
        BackendChoice::Amf => HardwareBackend::Gpu(GpuBackend::Amf),
        BackendChoice::VideoToolbox => HardwareBackend::Gpu(GpuBackend::VideoToolbox),
        BackendChoice::Vulkan => HardwareBackend::Gpu(GpuBackend::Vulkan),
        BackendChoice::MediaCodec => HardwareBackend::Gpu(GpuBackend::MediaCodec),
        BackendChoice::V4l2 => HardwareBackend::Gpu(GpuBackend::V4l2),
        BackendChoice::Auto | BackendChoice::Cpu => HardwareBackend::Cpu,
    }
}

// ---------------------------------------------------------------------------
// Tests: parsers, filters, remux rules and mutual exclusion.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use fastconv_domain::{
        AudioChannels, AudioOptionChannels, AudioOptionSampleRate, AudioRateControl,
        AudioSampleRate,
    };
    use std::num::NonZeroU64;
    use std::num::NonZeroUsize;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn threads_are_strictly_validated() {
        assert_eq!(parse_threads(ThreadChoice::Auto, "garbage"), Ok(None));
        assert_eq!(
            parse_threads(ThreadChoice::Explicit, "4"),
            Ok(NonZeroUsize::new(4))
        );
        for raw in [
            "",
            "  ",
            "abc",
            "0",
            "-1",
            "1.5",
            "999999999999999999999999999999",
        ] {
            assert!(
                parse_threads(ThreadChoice::Explicit, raw).is_err(),
                "'{raw}' must be rejected"
            );
        }
    }

    #[test]
    fn kbps_formatting_keeps_bare_values_in_kbps() -> TestResult {
        assert_eq!(format_audio_bitrate_kbps("192"), Ok("192k".to_owned()));
        assert_eq!(format_audio_bitrate_kbps(" 192 "), Ok("192k".to_owned()));
        assert_eq!(format_audio_bitrate_kbps("192k"), Ok("192k".to_owned()));
        assert_eq!(
            format_audio_bitrate_kbps("192Kbps"),
            Ok("192Kbps".to_owned())
        );
        for raw in ["", "0", "abc", "-1", "1.5"] {
            assert!(format_audio_bitrate_kbps(raw).is_err(), "'{raw}'");
        }
        let parsed = fastconv_probe::parse_audio_bitrate("192k")?;
        assert_eq!(parsed.bps(), 192_000);
        assert_eq!(fastconv_probe::parse_audio_bitrate("192")?.bps(), 192_000);
        Ok(())
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive image capability matrix"
    )]
    fn image_options_respect_format_capabilities() -> TestResult {
        let webp = parse_image(
            ImageOutputFormat::Webp,
            &ImageOptionsDraft {
                quality: "90".to_owned(),
                compression: CompressionChoice::Best,
                ..ImageOptionsDraft::default()
            },
        )?;
        assert_eq!(
            webp.compression,
            Some(ImageCompression::Lossy {
                quality: ImageQuality::new(90)?
            })
        );
        assert_eq!(webp.encode.compression_level, Some(CompressionLevel::Best));

        let lossless = parse_image(
            ImageOutputFormat::Webp,
            &ImageOptionsDraft {
                lossless: true,
                ..ImageOptionsDraft::default()
            },
        )?;
        assert_eq!(lossless.compression, Some(ImageCompression::Lossless));

        let jpeg = parse_image(
            ImageOutputFormat::Jpeg,
            &ImageOptionsDraft {
                quality: "85".to_owned(),
                chroma: ChromaChoice::Yuv444,
                ..ImageOptionsDraft::default()
            },
        )?;
        assert_eq!(jpeg.encode.chroma, Some(ChromaSubsampling::Yuv444));

        let tiff = parse_image(
            ImageOutputFormat::Tiff,
            &ImageOptionsDraft {
                tiff: TiffCompressionChoice::Lzw,
                ..ImageOptionsDraft::default()
            },
        )?;
        assert_eq!(tiff.encode.tiff_compression, Some(TiffCompressionKind::Lzw));

        assert!(
            parse_image(
                ImageOutputFormat::Jpeg,
                &ImageOptionsDraft {
                    lossless: true,
                    ..ImageOptionsDraft::default()
                },
            )
            .is_err(),
            "JPEG rejects lossless"
        );
        assert!(
            parse_image(
                ImageOutputFormat::Png,
                &ImageOptionsDraft {
                    quality: "80".to_owned(),
                    ..ImageOptionsDraft::default()
                },
            )
            .is_err(),
            "PNG rejects quality"
        );
        assert!(
            parse_image(
                ImageOutputFormat::Webp,
                &ImageOptionsDraft {
                    quality: "101".to_owned(),
                    ..ImageOptionsDraft::default()
                },
            )
            .is_err(),
            "quality > 100"
        );
        assert!(
            parse_image(
                ImageOutputFormat::Webp,
                &ImageOptionsDraft {
                    quality: "80".to_owned(),
                    lossless: true,
                    ..ImageOptionsDraft::default()
                },
            )
            .is_err(),
            "quality and lossless conflict"
        );
        assert!(
            parse_image(
                ImageOutputFormat::Png,
                &ImageOptionsDraft {
                    chroma: ChromaChoice::Yuv420,
                    ..ImageOptionsDraft::default()
                },
            )
            .is_err(),
            "PNG rejects chroma"
        );
        assert!(
            parse_image(
                ImageOutputFormat::Tiff,
                &ImageOptionsDraft {
                    compression: CompressionChoice::Fast,
                    tiff: TiffCompressionChoice::Packbits,
                    ..ImageOptionsDraft::default()
                },
            )
            .is_err(),
            "non-deflate TIFF rejects compression-level"
        );
        Ok(())
    }

    #[test]
    fn audio_options_use_the_canonical_probe_parser() -> TestResult {
        let opus = parse_audio(
            AudioOutputFormat::Opus,
            &AudioOptionsDraft {
                codec: AudioCodecChoice::Opus,
                rate: AudioRateMode::Bitrate,
                rate_value: "96".to_owned(),
                sample_rate: "48000".to_owned(),
                channels: "2".to_owned(),
                ..AudioOptionsDraft::default()
            },
        )?;
        assert_eq!(opus.request.codec, Some(AudioTargetCodec::Opus));
        assert_eq!(
            opus.request.rate_control,
            AudioRateControl::Bitrate(fastconv_probe::parse_audio_bitrate("96k")?)
        );
        assert_eq!(
            opus.request.sample_rate.map(AudioOptionSampleRate::hz),
            Some(48_000)
        );
        assert_eq!(opus.request.channels.map(AudioOptionChannels::get), Some(2));

        let wav = parse_audio(
            AudioOutputFormat::Wav,
            &AudioOptionsDraft {
                codec: AudioCodecChoice::Pcm,
                bit_depth: AudioBitDepthChoice::Bits24,
                track: "0".to_owned(),
                ..AudioOptionsDraft::default()
            },
        )?;
        assert_eq!(wav.request.bit_depth, Some(AudioBitDepth::Int24));
        assert_eq!(wav.track, Some(0));

        let extract = parse_audio(
            AudioOutputFormat::Flac,
            &AudioOptionsDraft {
                track: "2".to_owned(),
                ..AudioOptionsDraft::default()
            },
        )?;
        assert_eq!(extract.track, Some(2));

        for bad_track in ["-1", "abc", "1.5"] {
            assert!(
                parse_audio(
                    AudioOutputFormat::Flac,
                    &AudioOptionsDraft {
                        track: bad_track.to_owned(),
                        ..AudioOptionsDraft::default()
                    },
                )
                .is_err(),
                "track '{bad_track}'"
            );
        }
        assert!(
            parse_audio(
                AudioOutputFormat::Wav,
                &AudioOptionsDraft {
                    codec: AudioCodecChoice::Flac,
                    ..AudioOptionsDraft::default()
                },
            )
            .is_err(),
            "WAV cannot carry FLAC"
        );
        Ok(())
    }

    #[test]
    fn parse_audio_rejects_bitrate_for_lossless_targets_before_planning() {
        let with_bitrate = AudioOptionsDraft {
            rate: AudioRateMode::Bitrate,
            rate_value: "192".to_owned(),
            ..AudioOptionsDraft::default()
        };
        let error = match parse_audio(AudioOutputFormat::Wav, &with_bitrate) {
            Ok(_) => "WAV + Auto + bitrate must be rejected".to_owned(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("Bitrate"), "{error}");
        assert!(error.contains("lossless"), "{error}");
        assert!(!error.contains("--"), "no CLI flag may leak: {error}");

        let explicit_pcm = AudioOptionsDraft {
            codec: AudioCodecChoice::Pcm,
            ..with_bitrate.clone()
        };
        assert!(parse_audio(AudioOutputFormat::Wav, &explicit_pcm).is_err());
        assert!(parse_audio(AudioOutputFormat::Flac, &with_bitrate).is_err());
        assert!(parse_audio(AudioOutputFormat::Aiff, &with_bitrate).is_err());

        assert!(
            parse_audio(AudioOutputFormat::Wav, &AudioOptionsDraft::default()).is_ok(),
            "WAV without a bitrate is valid"
        );
        assert!(
            parse_audio(AudioOutputFormat::Mp3, &with_bitrate).is_ok(),
            "lossy targets still accept a bitrate"
        );
        assert!(
            parse_audio(AudioOutputFormat::Opus, &with_bitrate).is_ok(),
            "lossy targets still accept a bitrate"
        );
    }

    #[test]
    fn audio_codec_filtering_matches_supported_codecs() -> TestResult {
        for format in AudioOutputFormat::ALL {
            let choices = AudioCodecChoice::supported_choices(format);
            assert!(choices.contains(&AudioCodecChoice::Auto), "{format:?}");
            for choice in &choices {
                assert!(choice.supported_for(format), "{format:?} / {choice:?}");
            }
            for codec in format.supported_codecs() {
                let choice = AudioCodecChoice::ALL
                    .into_iter()
                    .find(|choice| choice.codec() == Some(*codec))
                    .ok_or("every domain codec has a GUI choice")?;
                assert!(choices.contains(&choice), "{format:?} / {codec:?}");
            }
        }
        assert_eq!(
            AudioCodecChoice::supported_choices(AudioOutputFormat::Wav),
            vec![AudioCodecChoice::Auto, AudioCodecChoice::Pcm]
        );
        assert!(
            !AudioCodecChoice::supported_choices(AudioOutputFormat::Ogg)
                .contains(&AudioCodecChoice::Mp3)
        );
        Ok(())
    }

    #[test]
    fn video_codec_filtering_covers_all_video_and_animation_containers() {
        for container in [
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Mov,
            VideoContainerFormat::Avi,
            VideoContainerFormat::Ts,
            VideoContainerFormat::Gif,
            VideoContainerFormat::Webp,
            VideoContainerFormat::Apng,
            VideoContainerFormat::Jxl,
            VideoContainerFormat::Avif,
            VideoContainerFormat::Heic,
        ] {
            let codecs = VideoCodecChoice::supported_choices(container);
            assert!(codecs.contains(&VideoCodecChoice::Auto), "{container:?}");
            for codec in &codecs {
                assert!(codec.supported_for(container), "{container:?} / {codec:?}");
            }
            assert_eq!(
                codecs.contains(&VideoCodecChoice::Copy),
                container.supports_remux()
            );
            let animation_codec = match container {
                VideoContainerFormat::Gif => VideoCodecChoice::Gif,
                VideoContainerFormat::Webp => VideoCodecChoice::Webp,
                VideoContainerFormat::Apng => VideoCodecChoice::Apng,
                VideoContainerFormat::Jxl => VideoCodecChoice::Jxl,
                VideoContainerFormat::Avif => VideoCodecChoice::Avif,
                VideoContainerFormat::Heic => VideoCodecChoice::Heic,
                _ => continue,
            };
            assert!(codecs.contains(&animation_codec), "{container:?}");
            assert!(
                VideoAudioCodecChoice::supported_choices(container).is_empty(),
                "animation containers hide the audio codec control"
            );
        }
    }

    #[test]
    fn audio_in_video_filtering_matches_supported_containers() -> TestResult {
        for container in VideoContainerFormat::ALL {
            let choices = VideoAudioCodecChoice::supported_choices(container);
            for choice in &choices {
                assert!(
                    choice.supported_for(container),
                    "{container:?} / {choice:?}"
                );
            }
            for codec in container.supported_audio_codecs() {
                let choice = VideoAudioCodecChoice::ALL
                    .into_iter()
                    .find(|choice| choice.target() == Some(*codec))
                    .ok_or("every container codec has a GUI choice")?;
                assert!(choices.contains(&choice), "{container:?} / {codec:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn remux_validation_rejects_every_illegal_context() {
        let allowed = [
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Mov,
            VideoContainerFormat::Avi,
            VideoContainerFormat::Ts,
        ];
        for container in allowed {
            assert!(validate_remux(container, &RemuxContext::default()).is_ok());
        }
        for container in [
            VideoContainerFormat::Gif,
            VideoContainerFormat::Webp,
            VideoContainerFormat::Apng,
            VideoContainerFormat::Jxl,
            VideoContainerFormat::Avif,
            VideoContainerFormat::Heic,
        ] {
            assert!(validate_remux(container, &RemuxContext::default()).is_err());
        }
        let base = RemuxContext::default();
        assert!(
            validate_remux(
                VideoContainerFormat::Mp4,
                &RemuxContext {
                    video_to_audio: true,
                    ..base
                },
            )
            .is_err()
        );
        assert!(
            validate_remux(
                VideoContainerFormat::Mp4,
                &RemuxContext {
                    has_fx: true,
                    ..base
                },
            )
            .is_err()
        );
        assert!(
            validate_remux(
                VideoContainerFormat::Mp4,
                &RemuxContext {
                    explicit_gpu_backend: true,
                    ..base
                },
            )
            .is_err()
        );
        assert!(
            validate_remux(
                VideoContainerFormat::Mp4,
                &RemuxContext {
                    transcode_flags: true,
                    ..base
                },
            )
            .is_err()
        );
    }

    #[test]
    fn video_options_enforce_copy_and_external_audio_rules() -> TestResult {
        let copy = parse_video(
            VideoContainerFormat::Mp4,
            &VideoOptionsDraft {
                vcodec: VideoCodecChoice::Copy,
                ..VideoOptionsDraft::default()
            },
        )?;
        assert_eq!(copy.video_codec, Some(RequestedVideoCodec::Copy));

        assert!(
            parse_video(
                VideoContainerFormat::Mp4,
                &VideoOptionsDraft {
                    vcodec: VideoCodecChoice::Copy,
                    rate: VideoRateMode::Quality,
                    rate_value: "80".to_owned(),
                    ..VideoOptionsDraft::default()
                },
            )
            .is_err(),
            "copy rejects quality"
        );
        assert!(
            parse_video(
                VideoContainerFormat::Webm,
                &VideoOptionsDraft {
                    vcodec: VideoCodecChoice::Vp9,
                    rate: VideoRateMode::Bitrate,
                    rate_value: "500k".to_owned(),
                    ..VideoOptionsDraft::default()
                },
            )
            .is_ok(),
            "WebM VP9 accepts bitrate"
        );
        assert!(
            parse_video(
                VideoContainerFormat::Gif,
                &VideoOptionsDraft {
                    vcodec: VideoCodecChoice::Gif,
                    rate: VideoRateMode::Bitrate,
                    rate_value: "500k".to_owned(),
                    ..VideoOptionsDraft::default()
                },
            )
            .is_err(),
            "animation rejects bitrate"
        );

        let path = PathBuf::from("extra.flac");
        let both = parse_video(
            VideoContainerFormat::Mp4,
            &VideoOptionsDraft {
                add_audio: Some(path.clone()),
                replace_audio: Some(path),
                ..VideoOptionsDraft::default()
            },
        );
        assert!(both.is_err(), "add + replace must be mutually exclusive");

        let appended = parse_video(
            VideoContainerFormat::Mp4,
            &VideoOptionsDraft {
                add_audio: Some(PathBuf::from("extra.flac")),
                ..VideoOptionsDraft::default()
            },
        )?;
        assert_eq!(
            appended.transcode.external_audio().map(|req| req.mode),
            Some(ExternalAudioMode::Append)
        );
        let replaced = parse_video(
            VideoContainerFormat::Mp4,
            &VideoOptionsDraft {
                replace_audio: Some(PathBuf::from("extra.flac")),
                ..VideoOptionsDraft::default()
            },
        )?;
        assert_eq!(
            replaced.transcode.external_audio().map(|req| req.mode),
            Some(ExternalAudioMode::Replace)
        );
        assert!(
            parse_video(
                VideoContainerFormat::Gif,
                &VideoOptionsDraft {
                    replace_audio: Some(PathBuf::from("extra.flac")),
                    ..VideoOptionsDraft::default()
                },
            )
            .is_err(),
            "animation rejects external audio"
        );
        Ok(())
    }

    #[test]
    fn video_audio_options_are_validated() -> TestResult {
        let options = parse_video(
            VideoContainerFormat::Mp4,
            &VideoOptionsDraft {
                abitrate: "128".to_owned(),
                asample_rate: "48000".to_owned(),
                achannels: "2".to_owned(),
                ..VideoOptionsDraft::default()
            },
        )?;
        let audio = options.transcode.audio_options();
        assert_eq!(audio.bitrate().map(AudioBitrate::bps), Some(128_000));
        assert_eq!(audio.sample_rate().map(AudioSampleRate::hz), Some(48_000));
        assert_eq!(audio.channels().map(AudioChannels::count), Some(2));

        assert!(
            parse_video(
                VideoContainerFormat::Mp4,
                &VideoOptionsDraft {
                    acodec: VideoAudioCodecChoice::Copy,
                    abitrate: "128".to_owned(),
                    ..VideoOptionsDraft::default()
                },
            )
            .is_err(),
            "copy audio rejects audio options"
        );
        Ok(())
    }

    #[test]
    fn backend_availability_never_silently_falls_back() -> TestResult {
        let cores = NonZeroUsize::new(4).ok_or("nonzero cores")?;
        let memory = NonZeroU64::new(1024).ok_or("nonzero memory")?;
        let cpu = fastconv_domain::CpuInfo::new(
            "Test CPU",
            "x86_64",
            cores,
            cores,
            fastconv_domain::SimdLevel::X86Avx2,
            Some(memory),
        )?;
        let nvenc = fastconv_domain::DetectedGpuBackend::new(
            GpuBackend::Nvenc,
            fastconv_domain::GpuCapability::VideoEncodeAndDecode,
            "Test GPU",
            "test evidence",
        )?;
        let host = HostHardware::new(cpu, Vec::new(), vec![nvenc]);

        assert!(validate_backend_available(BackendChoice::Auto, false, Some(&host)).is_ok());
        assert!(validate_backend_available(BackendChoice::Cpu, false, Some(&host)).is_ok());
        assert!(validate_backend_available(BackendChoice::Nvenc, true, Some(&host)).is_ok());
        assert!(validate_backend_available(BackendChoice::Nvenc, false, Some(&host)).is_err());
        assert!(validate_backend_available(BackendChoice::Vulkan, true, Some(&host)).is_err());
        assert!(validate_backend_available(BackendChoice::Nvenc, true, None).is_err());
        assert_eq!(
            hardware_backend(BackendChoice::Nvenc),
            HardwareBackend::Gpu(GpuBackend::Nvenc)
        );
        assert_eq!(hardware_backend(BackendChoice::Auto), HardwareBackend::Cpu);
        Ok(())
    }

    #[test]
    fn validation_errors_name_their_field_and_never_a_cli_flag() {
        let quality = parse_image(
            ImageOutputFormat::Webp,
            &ImageOptionsDraft {
                quality: "abc".to_owned(),
                ..ImageOptionsDraft::default()
            },
        )
        .err()
        .unwrap_or_else(|| OptionValidationError::general("expected an error"));
        assert_eq!(quality.field, Some(OptionField::ImageQuality));
        assert_eq!(
            quality.message,
            "Quality must be a whole number from 0 to 100"
        );
        assert!(!quality.message.contains("--"));
        assert!(!quality.message.contains("invalid digit"));

        let threads = parse_threads(ThreadChoice::Explicit, "0")
            .err()
            .unwrap_or_else(|| OptionValidationError::general("expected an error"));
        assert_eq!(threads.field, Some(OptionField::Threads));
        assert_eq!(threads.message, "Worker count must be at least 1");

        let sample_rate = parse_audio(
            AudioOutputFormat::Opus,
            &AudioOptionsDraft {
                sample_rate: "not-a-number".to_owned(),
                ..AudioOptionsDraft::default()
            },
        )
        .err()
        .unwrap_or_else(|| OptionValidationError::general("expected an error"));
        assert_eq!(sample_rate.field, Some(OptionField::AudioSampleRate));
        assert!(!sample_rate.message.contains("invalid digit"));

        let video_quality = parse_video(
            VideoContainerFormat::Mp4,
            &VideoOptionsDraft {
                rate: VideoRateMode::Quality,
                rate_value: "101".to_owned(),
                ..VideoOptionsDraft::default()
            },
        )
        .err()
        .unwrap_or_else(|| OptionValidationError::general("expected an error"));
        assert_eq!(video_quality.field, Some(OptionField::VideoRateValue));
        assert!(!video_quality.message.contains("--"));

        // Picker-level conflicts carry no field: no text input owns them.
        let codec = parse_audio(
            AudioOutputFormat::Wav,
            &AudioOptionsDraft {
                codec: AudioCodecChoice::Flac,
                ..AudioOptionsDraft::default()
            },
        )
        .err()
        .unwrap_or_else(|| OptionValidationError::general("expected an error"));
        assert_eq!(codec.field, None);
    }

    #[test]
    fn every_option_error_message_is_cli_and_parser_free() {
        let image_drafts = [
            ImageOptionsDraft {
                quality: "abc".to_owned(),
                ..ImageOptionsDraft::default()
            },
            ImageOptionsDraft {
                quality: "80".to_owned(),
                lossless: true,
                ..ImageOptionsDraft::default()
            },
            ImageOptionsDraft {
                tiff: TiffCompressionChoice::Lzw,
                ..ImageOptionsDraft::default()
            },
        ];
        for draft in image_drafts {
            if let Err(error) = parse_image(ImageOutputFormat::Webp, &draft) {
                assert_no_cli_text(&error.message);
            }
        }
        let audio_drafts = [
            AudioOptionsDraft {
                rate: AudioRateMode::Bitrate,
                rate_value: "abc".to_owned(),
                ..AudioOptionsDraft::default()
            },
            AudioOptionsDraft {
                channels: "999".to_owned(),
                ..AudioOptionsDraft::default()
            },
            AudioOptionsDraft {
                track: "abc".to_owned(),
                ..AudioOptionsDraft::default()
            },
        ];
        for draft in audio_drafts {
            if let Err(error) = parse_audio(AudioOutputFormat::Opus, &draft) {
                assert_no_cli_text(&error.message);
            }
        }
    }

    /// CLI flags and raw std parser text must never reach the GUI.
    fn assert_no_cli_text(message: &str) {
        assert!(!message.contains("--"), "{message}");
        for leak in [
            "invalid digit found in string",
            "number too large to fit in target type",
            "invalid float literal",
            "explicit subcommand",
        ] {
            assert!(!message.contains(leak), "'{leak}' leaked in: {message}");
        }
    }

    #[test]
    fn default_rate_modes_reject_stray_rate_text() {
        assert!(
            parse_video(
                VideoContainerFormat::Mp4,
                &VideoOptionsDraft {
                    rate: VideoRateMode::Default,
                    rate_value: "999".to_owned(),
                    ..VideoOptionsDraft::default()
                },
            )
            .is_err(),
            "Default video rate mode must not silently drop stray text"
        );
        assert!(
            parse_audio(
                AudioOutputFormat::Opus,
                &AudioOptionsDraft {
                    codec: AudioCodecChoice::Opus,
                    rate: AudioRateMode::Default,
                    rate_value: "999".to_owned(),
                    ..AudioOptionsDraft::default()
                },
            )
            .is_err(),
            "Default audio rate mode must not silently drop stray text"
        );
    }
}
