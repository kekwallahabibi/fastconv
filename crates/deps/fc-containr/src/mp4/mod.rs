//! ISO-BMFF (MP4/MOV/M4A) demuxing and muxing.

pub(crate) mod boxes;
mod copy;
mod demux;
mod mux;

pub use copy::StreamCopy;
pub use demux::{Demuxer, PacketsIter, TrackPacketsIter};
pub use mux::Muxer;

use crate::{EditList, TrackKind};

/// ISO-BMFF major brand for `ftyp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Brand {
    /// `isom` (ISO base media, AVC-oriented).
    #[default]
    Isom,
    /// `iso2`.
    Iso2,
    /// `mp41`.
    Mp41,
    /// `mp42`.
    Mp42,
    /// `qt  ` (`QuickTime`).
    QuickTime,
    /// `avc1`.
    Avc1,
}

impl Brand {
    /// Major-brand fourcc.
    #[must_use]
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Isom => *b"isom",
            Self::Iso2 => *b"iso2",
            Self::Mp41 => *b"mp41",
            Self::Mp42 => *b"mp42",
            Self::QuickTime => *b"qt  ",
            Self::Avc1 => *b"avc1",
        }
    }

    pub(crate) fn compatible_brands(self) -> Vec<[u8; 4]> {
        match self {
            Self::QuickTime => vec![*b"qt  "],
            Self::Avc1 => vec![*b"avc1", *b"isom", *b"iso2"],
            Self::Mp41 => vec![*b"mp41", *b"isom", *b"iso2"],
            Self::Mp42 => vec![*b"mp42", *b"isom", *b"iso2", *b"mp41"],
            Self::Iso2 => vec![*b"iso2", *b"isom", *b"mp41"],
            Self::Isom => vec![*b"isom", *b"iso2", *b"mp41"],
        }
    }

    pub(crate) const fn is_quicktime(self) -> bool {
        matches!(self, Self::QuickTime)
    }
}

/// MP4 muxing options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuxOptions {
    /// Major brand written to `ftyp`.
    pub brand: Brand,
    /// Place `moov` before `mdat` (faststart) when true.
    pub faststart: bool,
    /// Movie timescale (`mvhd`) in ticks per second.
    pub movie_timescale: u32,
}

impl Default for MuxOptions {
    fn default() -> Self {
        Self {
            brand: Brand::Isom,
            faststart: false,
            movie_timescale: 1000,
        }
    }
}

/// Audio codec of a built audio sample entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioCodec {
    /// AAC in `mp4a` with an `esds` config.
    Aac,
    /// MPEG audio (MP3) in `mp4a` with an `esds` config.
    Mp3,
    /// Opus in an `Opus` entry with a `dOps` config.
    Opus,
    /// FLAC in an `fLaC` entry.
    Flac,
    /// ALAC in an `alac` entry.
    Alac,
}

/// Visual codec of a built visual sample entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualCodec {
    /// H.264 (`avc1` + `avcC`).
    Avc,
    /// HEVC (`hvc1` + `hvcC`).
    Hevc,
    /// AV1 (`av01` + `av1C`).
    Av1,
    /// VP9 (`vp09` + `vpcC`).
    Vp9,
}

/// How the muxer builds a track's single sample entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleEntrySpec {
    /// Build a visual sample entry around a codec configuration record.
    Visual {
        /// Visual codec (selects the entry fourcc and config box type).
        codec: VisualCodec,
        /// Codec configuration body (`avcC`/`hvcC`/`av1C`/`vpcC` contents).
        config: Vec<u8>,
        /// Coded width in pixels.
        width: u16,
        /// Coded height in pixels.
        height: u16,
    },
    /// Build an audio sample entry around a codec configuration record.
    Audio {
        /// Audio codec (selects the entry fourcc and config box type).
        codec: AudioCodec,
        /// Codec configuration bytes (`esds` body for AAC/MP3, `dOps` body
        /// for Opus).
        config: Vec<u8>,
        /// Channel count.
        channels: u16,
        /// Sample rate in Hz.
        sample_rate: u32,
    },
    /// Use a complete, prebuilt sample-entry box (size/type header
    /// included) verbatim, e.g. `QuickTime` PCM/FLAC entries.
    Raw(Vec<u8>),
}

/// One track to mux.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackSpec {
    /// Track kind (drives the handler type).
    pub kind: TrackKind,
    /// Media timescale in ticks per second (`mdhd`).
    pub timescale: u32,
    /// Sample entry to write in `stsd`.
    pub sample_entry: SampleEntrySpec,
    /// Default duration for the final sample when packets carry none, in
    /// track-timescale ticks.
    pub default_duration: Option<u32>,
    /// Display width in 16.16 fixed point (`tkhd`); video tracks only.
    pub display_width: u32,
    /// Display height in 16.16 fixed point (`tkhd`); video tracks only.
    pub display_height: u32,
    /// Edit list written to the track (also settable via
    /// [`Muxer::set_edit_list`]).
    pub edit_list: EditList,
    /// Track language.
    pub language: crate::Language,
}

impl TrackSpec {
    /// Creates a track specification with no edit list and no display-size
    /// override.
    #[must_use]
    pub fn new(kind: TrackKind, timescale: u32, sample_entry: SampleEntrySpec) -> Self {
        Self {
            kind,
            timescale,
            sample_entry,
            default_duration: None,
            display_width: 0,
            display_height: 0,
            edit_list: EditList::default(),
            language: crate::Language::Undetermined,
        }
    }
}

/// Muxer-assigned track identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrackId(u32);

impl TrackId {
    pub(crate) const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the numeric track ID written to `tkhd`.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// One packet handed to the MP4 muxer. `pts`/`dts`/`duration` are in the
/// track's media-timescale ticks; the first packet of a track must have
/// `dts == 0` and decode timestamps must strictly increase.
#[derive(Debug, Clone, Copy)]
pub struct PacketIn<'a> {
    /// Coded sample bytes (one MP4 sample).
    pub data: &'a [u8],
    /// Presentation timestamp in track ticks.
    pub pts: i64,
    /// Decode timestamp in track ticks.
    pub dts: i64,
    /// Sample duration in track ticks; `None` derives it from the next
    /// packet's DTS delta (or the track default for the final sample).
    pub duration: Option<u64>,
    /// True for sync samples.
    pub sync: bool,
}
