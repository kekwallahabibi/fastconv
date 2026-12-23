//! Matroska/WebM track-level facts (`TrackEntry` children) shared by the
//! demuxer (parsed facts) and the muxer (track specifications).

/// How a video track's display size is expressed (Matroska `DisplayUnit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayUnit {
    /// Display width/height are absolute pixel counts (Matroska value 0,
    /// the element default).
    #[default]
    Pixels,
    /// Display width/height are in centimeters.
    Centimeters,
    /// Display width/height are in inches.
    Inches,
    /// Display size is a display aspect ratio.
    AspectRatio,
}

impl DisplayUnit {
    pub(crate) const fn from_u64(value: u64) -> Self {
        match value {
            1 => Self::Centimeters,
            2 => Self::Inches,
            3 => Self::AspectRatio,
            _ => Self::Pixels,
        }
    }

    pub(crate) const fn to_u64(self) -> u64 {
        match self {
            Self::Pixels => 0,
            Self::Centimeters => 1,
            Self::Inches => 2,
            Self::AspectRatio => 3,
        }
    }
}

/// Video facts from a Matroska `Video` element.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MatroskaVideo {
    /// Coded pixel width (`PixelWidth`).
    pub pixel_width: u64,
    /// Coded pixel height (`PixelHeight`).
    pub pixel_height: u64,
    /// Display width when explicitly stored.
    pub display_width: Option<u64>,
    /// Display height when explicitly stored.
    pub display_height: Option<u64>,
    /// Display unit for the display size.
    pub display_unit: DisplayUnit,
    /// Cropping in pixels as `[left, top, right, bottom]`.
    pub crop: [u64; 4],
    /// Interlaced flag value (0 = unknown, 1 = interlaced, 2 = progressive).
    pub interlaced: u64,
    /// Projection description when present.
    pub projection: Option<MatroskaProjection>,
    /// Colour description when present.
    pub colour: Option<MatroskaColour>,
    /// Unknown child elements preserved verbatim as `(element ID, body)` for
    /// stream-copy round trips.
    pub extra: Vec<(u32, Vec<u8>)>,
}

/// Audio facts from a Matroska `Audio` element. Missing children carry the
/// Matroska spec defaults (1 channel, 8000 Hz) when produced by the demuxer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MatroskaAudio {
    /// Sampling frequency in Hz (`SamplingFrequency`, stored as float).
    pub sampling_frequency: f64,
    /// Output sampling frequency when it differs from the stored rate.
    pub output_sampling_frequency: Option<f64>,
    /// Channel count (`Channels`).
    pub channels: u64,
    /// Bit depth (`BitDepth`) when stored.
    pub bit_depth: Option<u64>,
    /// Unknown child elements preserved verbatim as `(element ID, body)`.
    pub extra: Vec<(u32, Vec<u8>)>,
}

/// Colour description from a Matroska `Colour` element.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MatroskaColour {
    /// Matrix coefficients when stored.
    pub matrix: Option<u64>,
    /// Colour range (0 = unspecified, 1 = limited, 2 = full) when stored.
    pub range: Option<u64>,
    /// Transfer characteristics when stored.
    pub transfer: Option<u64>,
    /// Colour primaries when stored.
    pub primaries: Option<u64>,
    /// Chroma subsampling in the horizontal direction when stored.
    pub chroma_subsampling_x: Option<u64>,
    /// Chroma subsampling in the vertical direction when stored.
    pub chroma_subsampling_y: Option<u64>,
    /// Bits per channel when stored.
    pub bits_per_channel: Option<u64>,
}

/// Projection description from a Matroska `Projection` element.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MatroskaProjection {
    /// Projection type when stored.
    pub projection_type: Option<u64>,
    /// Opaque projection-private data.
    pub private: Vec<u8>,
    /// Pose pitch in degrees.
    pub pitch: f64,
    /// Pose yaw in degrees.
    pub yaw: f64,
    /// Pose roll in degrees.
    pub roll: f64,
}

/// Matroska `TrackEntry` facts (demuxed) / specification (muxing).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MatroskaTrack {
    /// Track number (`TrackNumber`); assigned by the muxer when zero.
    pub track_number: u64,
    /// Track UID (`TrackUID`); assigned by the muxer when zero.
    pub uid: u64,
    /// Codec ID such as `V_MPEG4/ISO/AVC` or `A_AAC`.
    pub codec_id: String,
    /// `CodecPrivate` payload when stored.
    pub codec_private: Option<Vec<u8>>,
    /// Track language string (`Language`); `"und"` when unknown.
    pub language: String,
    /// Optional track name (`Name`).
    pub name: Option<String>,
    /// Video facts for video tracks.
    pub video: Option<MatroskaVideo>,
    /// Audio facts for audio tracks.
    pub audio: Option<MatroskaAudio>,
    /// Default packet duration in nanoseconds (`DefaultDuration`).
    pub default_duration: Option<u64>,
    /// Codec delay in nanoseconds (`CodecDelay`), e.g. Opus pre-skip or AAC
    /// priming expressed outside the packet timestamps.
    pub codec_delay: u64,
    /// Seek pre-roll in nanoseconds (`SeekPreRoll`).
    pub seek_pre_roll: u64,
    /// Unknown child elements preserved verbatim as `(element ID, body)` for
    /// stream-copy round trips.
    pub extra: Vec<(u32, Vec<u8>)>,
}

impl MatroskaTrack {
    /// Creates a track specification skeleton for `codec_id` with the
    /// Matroska default language (`und`).
    #[must_use]
    pub fn new(codec_id: &str) -> Self {
        Self {
            codec_id: codec_id.to_owned(),
            language: "und".to_owned(),
            ..Self::default()
        }
    }
}
