//! EBML/Matroska/WebM demuxing and muxing.

mod copy;
mod demux;
mod ebml;
mod mux;

pub use copy::StreamCopy;
pub use demux::{Demuxer, PacketsIter, TrackPacketsIter};
pub use mux::Muxer;

use crate::{MetadataItem, Timebase, TrackKind};

/// Matroska document type (`DocType` in the EBML header).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DocType {
    /// `matroska`.
    #[default]
    Matroska,
    /// `webm`.
    WebM,
}

impl DocType {
    /// `DocType` string written to the EBML header.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Matroska => "matroska",
            Self::WebM => "webm",
        }
    }

    pub(crate) const fn version(self) -> u64 {
        match self {
            Self::Matroska => 4,
            Self::WebM => 2,
        }
    }
}

/// Matroska muxing options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MkvOptions {
    /// Document type for the EBML header.
    pub doc_type: DocType,
    /// Segment timestamp scale in nanoseconds per tick.
    pub timestamp_scale: u64,
}

impl Default for MkvOptions {
    fn default() -> Self {
        Self {
            doc_type: DocType::Matroska,
            timestamp_scale: 1_000_000,
        }
    }
}

/// One Matroska track specification. The `matroska` field carries the full
/// `TrackEntry` specification (codec private data, audio/video children,
/// language, delays, preserved unknown elements).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackSpec {
    /// Track kind.
    pub kind: TrackKind,
    /// Codec ID string (e.g. `V_MPEG4/ISO/AVC`).
    pub codec_id: String,
    /// Packet timestamp timebase (seconds per tick); usually derived from
    /// the segment timestamp scale via [`Timebase::from_nanoseconds`].
    pub timebase: Timebase,
    /// Full Matroska track specification.
    pub matroska: crate::matroska::MatroskaTrack,
}

impl TrackSpec {
    /// Creates a specification for `codec_id` with default Matroska fields.
    #[must_use]
    pub fn new(kind: TrackKind, codec_id: &str, timebase: Timebase) -> Self {
        Self {
            kind,
            codec_id: codec_id.to_owned(),
            timebase,
            matroska: crate::matroska::MatroskaTrack::new(codec_id),
        }
    }
}

/// Muxer-assigned Matroska track number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrackId(u64);

impl TrackId {
    pub(crate) const fn new(number: u64) -> Self {
        Self(number)
    }

    /// Returns the numeric track number written to the file.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One packet handed to the Matroska muxer. `pts`/`duration`/
/// `discard_padding` are in the owning track's [`Timebase`] ticks.
#[derive(Debug, Clone, Copy)]
pub struct PacketIn<'a> {
    /// Coded payload bytes.
    pub data: &'a [u8],
    /// Presentation timestamp in track ticks.
    pub pts: i64,
    /// Packet duration in track ticks.
    pub duration: Option<u64>,
    /// True when the frame is a keyframe.
    pub sync: bool,
    /// True when the packet may be discarded by the player.
    pub discardable: bool,
    /// Trailing discard amount in track ticks (positive trims the end).
    pub discard_padding: Option<i64>,
}

/// One Matroska attachment handed to the muxer.
#[derive(Debug, Clone)]
pub struct AttachmentIn<'a> {
    /// File name (`FileDesc`).
    pub name: &'a str,
    /// MIME type (`FileMimeType`).
    pub mime: &'a str,
    /// Optional description (`FileDescription`).
    pub description: Option<&'a str>,
    /// Attachment UID to preserve (`FileUID`); assigned when `None`.
    pub uid: Option<u64>,
    /// File payload (`FileData`).
    pub data: &'a [u8],
}

/// One demuxed Matroska attachment. Payload bytes are read on demand via
/// `Demuxer::read_attachment`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attachment {
    /// File name (`FileDesc`).
    pub name: String,
    /// MIME type (`FileMimeType`).
    pub mime: String,
    /// Optional description (`FileDescription`).
    pub description: Option<String>,
    /// Attachment UID (`FileUID`).
    pub uid: u64,
    pub(crate) data_offset: u64,
    pub(crate) data_len: u64,
}

/// Converts ISO-BMFF metadata items to Matroska tags: known `©` fourcc keys
/// become canonical tag names (`TITLE`, `ARTIST`, ...), other keys pass
/// through unchanged.
///
/// # Errors
/// Currently always succeeds; kept fallible for API symmetry with the
/// demuxer error type.
pub fn tags_from_mp4(items: &[MetadataItem]) -> Result<Vec<MetadataItem>, crate::Error> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let mut converted = item.clone();
        if let crate::MetadataKey::Named(key) = &item.key
            && key.len() == 4
            && let Some(name) = mp4_fourcc_tag_name(key)
        {
            converted.key = crate::MetadataKey::Named(name.to_vec());
        }
        out.push(converted);
    }
    Ok(out)
}

fn mp4_fourcc_tag_name(fourcc: &[u8]) -> Option<&'static [u8]> {
    Some(match fourcc {
        b"\xa9nam" => b"TITLE",
        b"\xa9too" | b"\xa9enc" => b"ENCODER",
        b"\xa9ART" => b"ARTIST",
        b"\xa9alb" => b"ALBUM",
        b"\xa9day" => b"DATE",
        b"\xa9cmt" => b"COMMENT",
        b"\xa9gen" => b"GENRE",
        b"\xa9wrt" => b"COMPOSER",
        b"cprt" => b"COPYRIGHT",
        b"desc" => b"DESCRIPTION",
        b"\xa9lyr" => b"LYRICS",
        b"\xa9grp" => b"GROUPING",
        b"\xa9con" => b"CONDUCTOR",
        _ => return None,
    })
}
