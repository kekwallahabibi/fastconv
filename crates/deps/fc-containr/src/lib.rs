//! Pure-Rust ISO-BMFF (MP4/MOV/M4A) and Matroska/WebM container support.
//!
//! This crate implements the demux/mux surface fastconv uses: validated
//! track/sample-entry metadata, exact integer packet timestamps in a track
//! timebase, edit lists, chapters, tags and Matroska attachments. It is a
//! leaf foundation crate: zero external dependencies and no unsafe code.
//! Parsing is defensive: every declared size/count is range-checked before
//! allocation and packet payloads are read on demand through fallible
//! buffers.

#![doc = include_str!("../README.md")]

pub mod matroska;
#[cfg(feature = "mkv")]
pub mod mkv;
#[cfg(feature = "mp4")]
pub mod mp4;
pub(crate) mod util;

use std::fmt;
use std::io;

/// Errors returned by demuxers and muxers.
#[derive(Debug)]
pub enum Error {
    /// Underlying reader/writer failure.
    Io(io::Error),
    /// Malformed or unsupported container data.
    Invalid(String),
}

impl Error {
    pub(crate) fn invalid(reason: impl Into<String>) -> Self {
        Self::Invalid(reason.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "container I/O error: {err}"),
            Self::Invalid(reason) => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Invalid(_) => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// A four-character code stored as raw bytes (ISO-BMFF box/sample types).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FourCc(pub [u8; 4]);

impl FourCc {
    /// Creates a four-character code from raw bytes.
    #[must_use]
    pub const fn new(bytes: [u8; 4]) -> Self {
        Self(bytes)
    }

    /// Returns the raw bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 4] {
        &self.0
    }
}

impl fmt::Display for FourCc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", String::from_utf8_lossy(&self.0))
    }
}

/// Rational seconds-per-tick timebase: one tick lasts `num / den` seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Timebase {
    /// Numerator of seconds per tick.
    pub num: u32,
    /// Denominator of seconds per tick.
    pub den: u32,
}

impl Timebase {
    /// One tick is `1 / timescale` seconds (a media timescale).
    #[must_use]
    pub const fn from_timescale(timescale: u32) -> Self {
        Self {
            num: 1,
            den: if timescale == 0 { 1 } else { timescale },
        }
    }

    /// One tick lasts `nanoseconds` nanoseconds, reduced by GCD.
    #[must_use]
    pub fn from_nanoseconds(nanoseconds: u32) -> Self {
        if nanoseconds == 0 {
            return Self { num: 0, den: 1 };
        }
        let divisor = util::gcd_u64(u64::from(nanoseconds), 1_000_000_000);
        Self {
            num: u32::try_from(u64::from(nanoseconds) / divisor).unwrap_or(u32::MAX),
            den: u32::try_from(1_000_000_000_u64 / divisor).unwrap_or(u32::MAX),
        }
    }

    /// Returns true when seconds-per-tick is well defined and positive.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.num > 0 && self.den > 0
    }
}

/// Track language.
///
/// MP4 `mdhd`/`QuickTime` headers carry either a packed ISO 639-2 code or a
/// legacy Macintosh language code; Matroska carries a string. The enum keeps
/// those representations distinct instead of collapsing them into lossy text
/// at parse time.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Language {
    /// ISO 639-2 code as three ASCII bytes (e.g. `eng`).
    Iso639([u8; 3]),
    /// Legacy Macintosh language code (`QuickTime` `mdhd`).
    Macintosh(u16),
    /// BCP 47 language tag (Matroska `LanguageBCP47` or long `Language`).
    Bcp47(String),
    /// No language information was present.
    #[default]
    Undetermined,
}

impl Language {
    /// Maps this language to an ISO 639 code string when one is known.
    #[must_use]
    pub fn iso639_mapped(&self) -> Option<&str> {
        match self {
            Self::Iso639(bytes) => std::str::from_utf8(bytes).ok(),
            Self::Macintosh(code) => mac_to_iso639(*code),
            Self::Bcp47(_) | Self::Undetermined => None,
        }
    }

    /// Creates a language from a Matroska language string.
    #[must_use]
    pub fn from_matroska(value: &str) -> Self {
        let bytes = value.as_bytes();
        if bytes.len() == 3 && bytes.iter().all(u8::is_ascii_alphabetic) {
            let mut code = [0_u8; 3];
            code.copy_from_slice(bytes);
            Self::Iso639(code)
        } else if value.is_empty() || value == "und" {
            Self::Undetermined
        } else {
            Self::Bcp47(value.to_owned())
        }
    }

    /// Decodes a QuickTime/Macintosh `mdhd` language field.
    #[must_use]
    pub const fn from_macintosh(code: u16) -> Self {
        Self::Macintosh(code)
    }

    /// Decodes a packed ISO 639-2 `mdhd` language field (three 5-bit
    /// characters, each biased by `0x60`).
    #[must_use]
    pub fn from_packed_iso639(packed: u16) -> Self {
        if packed == 0 {
            return Self::Undetermined;
        }
        let first = ((packed >> 10) & 0x1F) as u8;
        let second = ((packed >> 5) & 0x1F) as u8;
        let third = (packed & 0x1F) as u8;
        if first == 0 || second == 0 || third == 0 {
            return Self::Undetermined;
        }
        Self::Iso639([
            first.wrapping_add(0x60),
            second.wrapping_add(0x60),
            third.wrapping_add(0x60),
        ])
    }

    /// Encodes this language as a packed ISO 639-2 `mdhd` field; falls back
    /// to `und` when no three-letter code is known.
    #[must_use]
    pub fn to_packed_iso639(&self) -> u16 {
        let code = match self {
            Self::Iso639(bytes) => Some(&bytes[..]),
            Self::Macintosh(code) => mac_to_iso639(*code).map(str::as_bytes),
            Self::Bcp47(_) | Self::Undetermined => None,
        };
        let Some(code) = code.filter(|bytes| bytes.len() == 3) else {
            return pack_iso639(*b"und");
        };
        let mut packed = 0_u16;
        for byte in code {
            packed = (packed << 5) | u16::from(byte.wrapping_sub(0x60) & 0x1F);
        }
        packed
    }
}

fn pack_iso639(code: [u8; 3]) -> u16 {
    let mut packed = 0_u16;
    for byte in code {
        packed = (packed << 5) | u16::from(byte.wrapping_sub(0x60) & 0x1F);
    }
    packed
}

/// Maps common Macintosh language codes to ISO 639-2 bibliographic codes.
/// Only the codes the `QuickTime` header path can realistically carry are
/// listed; unknown codes stay unmapped instead of guessing.
///
/// The numbering follows the `QuickTime` language code values
/// (<https://developer.apple.com/documentation/quicktime-file-format/language_code_values>),
/// cross-checked against `FFmpeg`'s `mov_mdhd_language_map`.
fn mac_to_iso639(code: u16) -> Option<&'static str> {
    Some(match code {
        0 => "eng",
        1 => "fre",
        2 => "ger",
        3 => "ita",
        4 | 34 => "dut",
        5 => "swe",
        6 => "spa",
        7 => "dan",
        8 => "por",
        9 => "nor",
        10 => "heb",
        11 => "jpn",
        12 => "ara",
        13 => "fin",
        14 => "gre",
        15 => "ice",
        16 => "mlt",
        17 => "tur",
        18 => "hrv",
        19 | 33 => "chi",
        20 => "urd",
        21 => "hin",
        22 => "tha",
        23 => "kor",
        24 => "lit",
        25 => "pol",
        26 => "hun",
        27 => "est",
        28 => "lav",
        29 => "smi",
        30 => "fao",
        31 => "per",
        32 => "rus",
        35 => "gle",
        36 => "alb",
        37 | 53 => "rum",
        38 => "cze",
        39 => "slo",
        40 => "slv",
        41 => "yid",
        42 => "srp",
        43 => "mac",
        44 => "bul",
        45 => "ukr",
        46 => "bel",
        47 => "uzb",
        48 => "kaz",
        49 | 50 => "aze",
        51 => "arm",
        52 => "geo",
        54 => "kir",
        55 => "tgk",
        56 => "tuk",
        57 | 58 => "mon",
        59 => "pus",
        _ => return None,
    })
}

/// Kind of a media track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrackKind {
    /// Video picture track.
    Video,
    /// Audio track.
    Audio,
    /// Timed text / subtitle track.
    Subtitle,
    /// Data track.
    Data,
    /// Any other track kind.
    Other,
}

/// Visual sample-entry facts parsed from an ISO-BMFF visual sample entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoInfo {
    /// Coded width in pixels.
    pub width: u16,
    /// Coded height in pixels.
    pub height: u16,
}

/// Audio sample-entry facts parsed from an ISO-BMFF audio sample entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInfo {
    /// Channel count from the sample entry.
    pub channels: u16,
    /// Bits per sample from the sample entry.
    pub sample_size: u16,
    /// Sample rate in Hz from the sample entry (16.16 fixed point, upper
    /// half; zero when the integer part overflowed the field).
    pub sample_rate: u32,
}

/// Codec-specific configuration record carried by a sample entry or a
/// Matroska `CodecPrivate` evolved into the canonical ISO-BMFF form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecConfig {
    /// `avcC` body (without the box header).
    AvcC(Vec<u8>),
    /// `hvcC` body.
    HvcC(Vec<u8>),
    /// `av1C` body.
    Av1C(Vec<u8>),
    /// `vpcC` body.
    VpcC(Vec<u8>),
    /// `esds` body including its version/flags word.
    Esds(Vec<u8>),
    /// `dOps` body.
    Dops(Vec<u8>),
    /// ALAC specific config extracted from an `alac` sample entry.
    Alac(Vec<u8>),
}

impl CodecConfig {
    /// Returns the configuration record bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::AvcC(bytes)
            | Self::HvcC(bytes)
            | Self::Av1C(bytes)
            | Self::VpcC(bytes)
            | Self::Esds(bytes)
            | Self::Dops(bytes)
            | Self::Alac(bytes) => bytes,
        }
    }
}

/// One ISO-BMFF sample entry (`stsd` child) with its raw box bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleEntry {
    /// Sample-entry type (first sample entry's codec).
    pub fourcc: FourCc,
    /// Complete raw box bytes including the size/type header.
    pub raw: Vec<u8>,
    /// Data-reference index from the sample entry header.
    pub data_reference_index: u16,
    /// Parsed codec configuration, when the entry carries a known config
    /// box. Entries without a modelled config (FLAC `dfLa`, PCM, JPEG)
    /// leave this `None`; callers validate their raw bytes at the boundary.
    pub codec_config: Option<CodecConfig>,
    /// Visual facts when the entry is a visual sample entry.
    pub video: Option<VideoInfo>,
    /// Audio facts when the entry is an audio sample entry.
    pub audio: Option<AudioInfo>,
}

/// One ISO-BMFF edit-list entry (`elst`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditEntry {
    /// Segment duration in movie-timescale ticks.
    pub segment_duration: u64,
    /// Media start time in track-timescale ticks; negative marks an empty
    /// edit (pre/post roll delay).
    pub media_time: i64,
    /// Media rate as a 16.16 fixed-point value.
    pub media_rate: i32,
}

impl EditEntry {
    /// `media_time` value of an empty edit.
    pub const EMPTY_MEDIA_TIME: i64 = -1;
    /// Normal playback rate (1.0 in 16.16 fixed point).
    pub const NORMAL_RATE: i32 = 0x0001_0000;

    /// Returns true for an empty edit (track delayed, nothing shown).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.media_time < 0
    }
}

/// A track edit list.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EditList {
    /// Movie timescale the segment durations are expressed in.
    pub movie_timescale: u32,
    /// Edit entries in presentation order.
    pub entries: Vec<EditEntry>,
}

/// Source representation a chapter was demuxed from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChapterSource {
    /// Nero-style `chpl` chapter list.
    Chpl,
    /// An ISO-BMFF text chapter track.
    TextTrack,
    /// Matroska `ChapterAtom`.
    Matroska {
        /// Edition UID the chapter belongs to, when known.
        edition_uid: Option<u64>,
        /// Chapter UID.
        chapter_uid: u64,
        /// Nesting depth (0 = top-level chapter).
        depth: u32,
    },
}

/// One chapter with exact integer start/duration in its own timescale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    /// Chapter start in `timescale` ticks.
    pub start: u64,
    /// Chapter duration in `timescale` ticks, when the source stores an end
    /// or an explicit duration.
    pub duration: Option<u64>,
    /// Ticks per second for `start`/`duration`.
    pub timescale: u32,
    /// Chapter title.
    pub title: String,
    /// Where this chapter was demuxed from.
    pub source: ChapterSource,
}

/// What a metadata tag applies to (Matroska `Targets`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagTarget {
    /// The whole segment/file.
    Segment,
    /// A track UID.
    Track(u64),
    /// An edition UID.
    Edition(u64),
    /// A chapter UID.
    Chapter(u64),
    /// An attachment UID.
    Attachment(u64),
}

/// Tag targeting scope (Matroska `Targets` element).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TagScope {
    /// `TargetTypeValue` (50 = segment, 60 = chapter, 70 = track in the
    /// Matroska defaults).
    pub target_type_value: u64,
    /// Concrete target resolved from the target UID elements.
    pub target: TagTarget,
    /// True when the payload is binary (`TagBinary`/`data`) rather than a
    /// UTF-8 string (`value`).
    pub binary: bool,
}

/// Scope of a metadata item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataScope {
    /// A Matroska-style tag (also used for ISO-BMFF `meta`/`udta` items).
    Tag(TagScope),
}

/// Key of a metadata item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataKey {
    /// Free-form named key bytes (Matroska tag name, ISO-BMFF fourcc or
    /// freeform name).
    Named(Vec<u8>),
}

/// One metadata item (tag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataItem {
    /// What the item applies to.
    pub scope: MetadataScope,
    /// Tag key.
    pub key: MetadataKey,
    /// Text payload bytes (UTF-8) for non-binary tags.
    pub value: Vec<u8>,
    /// Binary payload bytes for binary tags.
    pub data: Vec<u8>,
}

/// One coded packet descriptor. Payload bytes are read on demand with
/// `read_packet_into` on the owning demuxer; `pts`/`dts`/`duration` are in
/// the owning track's [`Timebase`] ticks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packet {
    /// Owning track ID (MP4 `tkhd` ID or Matroska track number).
    pub track_id: u32,
    /// Presentation timestamp in track ticks.
    pub pts: i64,
    /// Decode timestamp in track ticks (`None` = same as `pts`, Matroska).
    pub dts: Option<i64>,
    /// Packet duration in track ticks.
    pub duration: Option<u64>,
    /// True for sync/key frames.
    pub sync: bool,
    /// Trailing samples to discard, in track ticks (Matroska
    /// `DiscardPadding`); positive values trim the packet end.
    pub discard_padding: Option<i64>,
    /// True when the source block flagged this packet discardable
    /// (Matroska `SimpleBlock` flag); always false for ISO-BMFF.
    pub(crate) discardable: bool,
    /// Absolute payload offset used by the owning demuxer's reader.
    pub(crate) data_offset: u64,
    /// Payload length in bytes.
    pub(crate) data_len: u64,
}

impl Packet {
    /// Payload length in bytes.
    #[must_use]
    pub const fn data_len(&self) -> u64 {
        self.data_len
    }

    /// Absolute payload offset used by the owning demuxer's reader.
    #[must_use]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }
}

/// One demuxed track with validated container facts.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    /// Track ID (MP4 `tkhd` ID or Matroska track number).
    pub id: u32,
    /// Track kind from the container header.
    pub kind: TrackKind,
    /// ISO-BMFF handler type (`vide`, `soun`, ...); `None` for Matroska.
    pub handler: Option<FourCc>,
    /// Seconds per tick for packet timestamps/durations of this track.
    pub timebase: Timebase,
    /// Track duration in `timebase` ticks, when the header stores one.
    pub duration: Option<u64>,
    /// Track language.
    pub language: Language,
    /// ISO-BMFF display matrix (9 x 16.16 fixed point); identity-ish
    /// defaults for Matroska tracks.
    pub matrix: [i32; 9],
    /// Display width in 16.16 fixed point (ISO-BMFF `tkhd`).
    pub display_width: u32,
    /// Display height in 16.16 fixed point (ISO-BMFF `tkhd`).
    pub display_height: u32,
    /// Sample entries (`stsd`); empty for Matroska tracks.
    pub sample_entries: Vec<SampleEntry>,
    /// Track edit list (empty for Matroska tracks).
    pub edit_list: EditList,
    /// Track references as `(reference type, track ID)` pairs.
    pub references: Vec<(FourCc, u32)>,
    /// True for ISO-BMFF text tracks that only carry chapters.
    pub chapter_track: bool,
    /// Per-track metadata items.
    pub metadata: Vec<MetadataItem>,
    /// Number of samples/packets declared for this track.
    pub sample_count: usize,
    /// Matroska-specific track facts; `None` for ISO-BMFF tracks.
    pub matroska: Option<matroska::MatroskaTrack>,
}

impl Track {
    /// Returns the first sample entry's fourcc (ISO-BMFF codec identifier).
    #[must_use]
    pub fn codec(&self) -> Option<FourCc> {
        self.sample_entries.first().map(|entry| entry.fourcc)
    }

    /// Returns the Matroska `CodecID` string, when this is a Matroska track.
    #[must_use]
    pub fn codec_id(&self) -> Option<&str> {
        self.matroska
            .as_ref()
            .map(|track| track.codec_id.as_str())
            .filter(|id| !id.is_empty())
    }

    /// Returns the first sample entry, when present.
    #[must_use]
    pub fn sample_entry(&self) -> Option<&SampleEntry> {
        self.sample_entries.first()
    }

    /// Returns the first sample entry's codec configuration, when modelled.
    #[must_use]
    pub fn codec_config(&self) -> Option<&CodecConfig> {
        self.sample_entry()
            .and_then(|entry| entry.codec_config.as_ref())
    }

    /// Returns visual facts from the first sample entry, when present.
    #[must_use]
    pub fn video(&self) -> Option<&VideoInfo> {
        self.sample_entry().and_then(|entry| entry.video.as_ref())
    }

    /// Returns audio facts from the first sample entry, when present.
    #[must_use]
    pub fn audio(&self) -> Option<&AudioInfo> {
        self.sample_entry().and_then(|entry| entry.audio.as_ref())
    }
}
