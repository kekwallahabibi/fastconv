//! Matroska/WebM demuxer: indexes tracks, chapters, tags, attachments and
//! every block's packet locations at open, then reads payloads on demand.
//! A declared-but-truncated segment marks the demuxer `truncated()` instead
//! of erroring, so callers can reject partial files with their own message.

use std::io::{Read, Seek, SeekFrom};

use crate::matroska::{
    DisplayUnit, MatroskaAudio, MatroskaColour, MatroskaProjection, MatroskaTrack, MatroskaVideo,
};
use crate::mkv::Attachment;
use crate::mkv::ebml::{
    SliceCursor, body_float, body_sint, body_uint, decode_id, decode_size, decode_vint_signed,
    decode_vint_value,
};
use crate::{
    Chapter, ChapterSource, Error, Language, MetadataItem, MetadataKey, MetadataScope, Packet,
    TagScope, TagTarget, Timebase, Track, TrackKind,
};

const MAX_METADATA_ELEMENT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TRACKS: usize = 1024;
const MAX_ATTACHMENT_BYTES: u64 = 1024 * 1024 * 1024;
/// Cap on indexed attachments (each retains name/mime/description strings).
const MAX_ATTACHMENTS: usize = 1024;
/// Total retained attachment metadata (name + mime + description) bytes.
const MAX_ATTACHMENT_METADATA_BYTES: u64 = 64 * 1024 * 1024;
/// Cap on indexed packets (matches the previous `containr` frame limit).
const MAX_FRAMES: usize = 16_777_216;
/// Cap on `ChapterAtom` nesting depth (matches the previous `containr` limit).
const MAX_CHAPTER_DEPTH: u32 = 32;
/// Cap on total indexed chapters across all `Chapters` elements.
const MAX_CHAPTERS: usize = 100_000;
/// Cap on block header bytes read to decode lacing (2 + 255*8 worst case).
const MAX_BLOCK_HEADER_BYTES: usize = 4096;

struct RawTrack {
    number: u64,
    track_type: u64,
    matroska: MatroskaTrack,
    language_element: Option<String>,
    bcp47: Option<String>,
}

/// Matroska/WebM demuxer over a seekable reader.
pub struct Demuxer<R: Read + Seek> {
    reader: R,
    tracks: Vec<Track>,
    packets: Vec<Packet>,
    chapters: Vec<Chapter>,
    metadata: Vec<MetadataItem>,
    attachments: Vec<Attachment>,
    truncated: bool,
}

/// Owned packet iterator: snapshots descriptors so callers can read
/// payloads through `&mut Demuxer` while iterating.
pub struct PacketsIter {
    packets: Vec<Packet>,
    next_index: usize,
}

impl Iterator for PacketsIter {
    type Item = Result<Packet, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let packet = self.packets.get(self.next_index)?;
        self.next_index += 1;
        Some(Ok(packet.clone()))
    }
}

/// Owned per-track packet iterator (see [`PacketsIter`]).
pub struct TrackPacketsIter {
    packets: Vec<Packet>,
    next_index: usize,
}

impl Iterator for TrackPacketsIter {
    type Item = Result<Packet, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let packet = self.packets.get(self.next_index)?;
        self.next_index += 1;
        Some(Ok(packet.clone()))
    }
}

impl<R: Read + Seek> Demuxer<R> {
    /// Opens a demuxer and indexes the segment.
    ///
    /// # Errors
    /// Returns an error when the EBML header/segment is missing or the
    /// track table is malformed. Truncated media data does not error here;
    /// see [`Demuxer::truncated`].
    #[allow(
        clippy::too_many_lines,
        reason = "one segment walk indexes header elements and cluster ranges in a single pass"
    )]
    pub fn open(mut reader: R) -> Result<Self, Error> {
        let file_len = crate::util::reader_len(&mut reader)?;
        let mut truncated = false;
        let mut timestamp_scale: u64 = 1_000_000;
        let mut raw_tracks: Vec<RawTrack> = Vec::new();
        let mut chapters: Vec<Chapter> = Vec::new();
        let mut metadata: Vec<MetadataItem> = Vec::new();
        let mut attachments: Vec<Attachment> = Vec::new();
        let mut cluster_ranges: Vec<(u64, u64)> = Vec::new();
        let mut chapter_ranges: Vec<(u64, u64)> = Vec::new();

        // EBML header element.
        let header = read_header(&mut reader, 0, file_len)?
            .ok_or_else(|| Error::invalid("missing EBML header"))?;
        if header.id != 0x1A45_DFA3 {
            return Err(Error::invalid("input does not start with an EBML header"));
        }
        let mut pos = header.end;
        if pos >= file_len {
            return Err(Error::invalid("no Matroska segment found"));
        }
        let segment = read_header(&mut reader, pos, file_len)?
            .ok_or_else(|| Error::invalid("missing Matroska segment"))?;
        if segment.id != 0x1853_8067 {
            return Err(Error::invalid("input has no Matroska segment"));
        }
        let segment_end_declared = segment.size.map(|size| segment.body_start + size);
        if let Some(end) = segment_end_declared
            && end > file_len
        {
            truncated = true;
        }
        let segment_end = segment_end_declared.unwrap_or(file_len).min(file_len);
        pos = segment.body_start;

        while pos < segment_end {
            let Some(element) = read_header(&mut reader, pos, segment_end)? else {
                truncated = true;
                break;
            };
            let body_end = element
                .size
                .map_or(segment_end, |size| element.body_start.saturating_add(size));
            let effective_end = body_end.min(segment_end);
            if body_end > file_len {
                truncated = true;
            }
            if element.size.is_some() && body_end <= pos {
                truncated = true;
                break;
            }
            match element.id {
                0x1549_A966 => {
                    // Info
                    if let Ok(body) = read_body(
                        &mut reader,
                        element.body_start,
                        effective_end - element.body_start,
                        MAX_METADATA_ELEMENT_BYTES,
                    ) {
                        for (cid, cbody) in SliceCursor::new(&body) {
                            if cid == 0x002A_D7B1
                                && let Some(value) = body_uint(cbody)
                                && value > 0
                            {
                                timestamp_scale = value;
                            }
                        }
                    } else {
                        truncated = true;
                    }
                }
                0x1654_AE6B => {
                    // Tracks
                    let body = read_body(
                        &mut reader,
                        element.body_start,
                        effective_end - element.body_start,
                        MAX_METADATA_ELEMENT_BYTES,
                    )?;
                    raw_tracks = parse_tracks(&body)?;
                }
                0x1043_A770 => {
                    // Chapters (parsed after the loop, when the final
                    // TimestampScale is known regardless of element order).
                    chapter_ranges.push((element.body_start, effective_end));
                }
                0x1254_C367 => {
                    // Tags
                    if element.size.is_some() {
                        let body = read_body(
                            &mut reader,
                            element.body_start,
                            effective_end.saturating_sub(element.body_start),
                            MAX_METADATA_ELEMENT_BYTES,
                        )?;
                        metadata = parse_tags(&body);
                    }
                }
                0x1941_A469 => {
                    // Attachments (streamed: FileData is indexed, not read)
                    let (found, hit_truncation) =
                        parse_attachments(&mut reader, element.body_start, effective_end)?;
                    attachments = found;
                    truncated |= hit_truncation;
                    pos = effective_end.max(element.body_start);
                    continue;
                }
                0x1F43_B675 => {
                    // Cluster
                    if element.size.is_some() {
                        cluster_ranges.push((element.body_start, effective_end));
                        pos = body_end;
                    } else {
                        // Unknown-size cluster: scan child headers to
                        // find where the next segment-level element or
                        // the segment end begins.
                        let (range_end, next_pos, hit_truncation) =
                            scan_cluster_end(&mut reader, element.body_start, segment_end)?;
                        truncated |= hit_truncation;
                        cluster_ranges.push((element.body_start, range_end));
                        pos = next_pos;
                    }
                    continue;
                }
                _ => {
                    // SeekHead, Cues, Void, CRC, unknown: skip by size
                    // (the shared advance below moves past this element).
                    if element.size.is_none() {
                        break;
                    }
                }
            }
            if element.size.is_none() {
                break;
            }
            pos = body_end;
        }

        let mut chapter_budget = MAX_CHAPTERS;
        for &(start, end) in &chapter_ranges {
            let body = read_body(
                &mut reader,
                start,
                end.saturating_sub(start),
                MAX_METADATA_ELEMENT_BYTES,
            )?;
            chapters.extend(parse_chapters(&body, &mut chapter_budget)?);
        }
        let mut packets: Vec<Packet> = Vec::new();
        for &(start, end) in &cluster_ranges {
            let budget = MAX_FRAMES.saturating_sub(packets.len());
            let (mut found, hit_truncation) = parse_cluster(
                &mut reader,
                start,
                end,
                &raw_tracks,
                timestamp_scale,
                budget,
            )?;
            truncated |= hit_truncation;
            packets.append(&mut found);
        }
        fill_packet_durations(&mut packets, &raw_tracks, timestamp_scale);

        let tracks: Vec<Track> = raw_tracks
            .iter()
            .map(|raw| finalize_track(raw, timestamp_scale, &packets))
            .collect();

        Ok(Self {
            reader,
            tracks,
            packets,
            chapters,
            metadata,
            attachments,
            truncated,
        })
    }

    /// Returns all demuxed tracks.
    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Returns an owned iterator over all packets in file (decode) order.
    #[must_use]
    pub fn packets(&self) -> PacketsIter {
        // Owned snapshot: callers read payloads through `&mut self` while
        // iterating (see `read_packet_into`), so a borrowing iterator would
        // not compile for them. The snapshot is bounded by `MAX_FRAMES`.
        PacketsIter {
            packets: self.packets.clone(),
            next_index: 0,
        }
    }

    /// Returns packets of one track in file order.
    ///
    /// # Errors
    /// Returns an error when `track_id` is not a demuxed track.
    pub fn track_packets(&self, track_id: u32) -> Result<TrackPacketsIter, Error> {
        if !self.tracks.iter().any(|track| track.id == track_id) {
            return Err(Error::invalid(format!("unknown track {track_id}")));
        }
        let owned: Vec<Packet> = self
            .packets
            .iter()
            .filter(|packet| packet.track_id == track_id)
            .cloned()
            .collect();
        Ok(TrackPacketsIter {
            packets: owned,
            next_index: 0,
        })
    }

    /// Reads `packet`'s payload into `buf`, replacing its contents.
    ///
    /// # Errors
    /// Returns an I/O error or a cap violation error.
    pub fn read_packet_into(&mut self, packet: &Packet, buf: &mut Vec<u8>) -> Result<(), Error> {
        crate::util::read_at_into(&mut self.reader, packet.data_offset, packet.data_len, buf)
    }

    /// Reads one attachment's payload.
    ///
    /// # Errors
    /// Returns an I/O error or a cap violation error.
    pub fn read_attachment(&mut self, attachment: &Attachment) -> Result<Vec<u8>, Error> {
        crate::util::read_at_vec(
            &mut self.reader,
            attachment.data_offset,
            attachment.data_len,
            MAX_ATTACHMENT_BYTES,
        )
    }

    /// Returns demuxed attachments.
    #[must_use]
    pub fn attachments(&self) -> &[Attachment] {
        &self.attachments
    }

    /// Returns demuxed chapters.
    #[must_use]
    pub fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }

    /// Returns demuxed tags as metadata items.
    #[must_use]
    pub fn metadata(&self) -> &[MetadataItem] {
        &self.metadata
    }

    /// Returns true when the segment or a block extending past the
    /// available data was observed while indexing.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }
}

struct ElementHeader {
    id: u32,
    size: Option<u64>,
    body_start: u64,
    end: u64,
}

fn read_header_at(
    reader: &mut (impl Read + Seek),
    offset: u64,
    limit: u64,
) -> Result<Option<(u32, Option<u64>, u64)>, Error> {
    if offset >= limit {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut buf = [0_u8; 12];
    let want = usize::try_from((limit - offset).min(12)).unwrap_or(0);
    let mut filled = 0_usize;
    while filled < want {
        match reader.read(&mut buf[filled..want]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            // A real I/O failure is not truncation: propagate it.
            Err(err) => return Err(Error::Io(err)),
        }
    }
    // A short/undecodable header is clean truncation, not an I/O error.
    let Some((id, id_len)) = decode_id(&buf[..filled]) else {
        return Ok(None);
    };
    let Some((size, size_len)) = decode_size(buf.get(id_len..filled).unwrap_or(&[])) else {
        return Ok(None);
    };
    let Some(header_len) = id_len
        .checked_add(size_len)
        .and_then(|len| u64::try_from(len).ok())
    else {
        return Ok(None);
    };
    if offset.saturating_add(header_len) > limit && size.is_some() {
        // Header itself runs past the limit: truncated.
        // (Still report what decoded when the bytes were available.)
        if filled < id_len.saturating_add(size_len) {
            return Ok(None);
        }
    }
    Ok(Some((id, size, header_len)))
}

fn read_header(
    reader: &mut (impl Read + Seek),
    offset: u64,
    limit: u64,
) -> Result<Option<ElementHeader>, Error> {
    let Some((id, size, header_len)) = read_header_at(reader, offset, limit)? else {
        return Ok(None);
    };
    let Some(body_start) = offset.checked_add(header_len) else {
        return Ok(None);
    };
    let end = size.map_or(limit, |value| body_start.saturating_add(value));
    Ok(Some(ElementHeader {
        id,
        size,
        body_start,
        end,
    }))
}

fn read_body(
    reader: &mut (impl Read + Seek),
    offset: u64,
    len: u64,
    cap: u64,
) -> Result<Vec<u8>, Error> {
    crate::util::read_at_vec(reader, offset, len, cap)
}

fn scan_cluster_end(
    reader: &mut (impl Read + Seek),
    start: u64,
    segment_end: u64,
) -> Result<(u64, u64, bool), Error> {
    let mut pos = start;
    let mut truncated = false;
    while pos < segment_end {
        let Some(element) = read_header(reader, pos, segment_end)? else {
            return Ok((pos, pos, true));
        };
        if is_segment_level(element.id) {
            return Ok((pos, pos, truncated));
        }
        if let Some(size) = element.size {
            let next = element.body_start.saturating_add(size);
            if next <= pos {
                return Ok((pos, pos, true));
            }
            if next > segment_end {
                truncated = true;
                return Ok((segment_end, segment_end, truncated));
            }
            pos = next;
        } else {
            // Unknown-size cluster child (BlockGroup): scan inside it
            // for its end by walking its children.
            let mut inner = element.body_start;
            loop {
                if inner >= segment_end {
                    return Ok((segment_end, segment_end, truncated));
                }
                let Some(child) = read_header(reader, inner, segment_end)? else {
                    return Ok((inner, inner, true));
                };
                if is_segment_level(child.id) {
                    return Ok((inner, inner, truncated));
                }
                match child.size {
                    Some(size) => {
                        let next = child.body_start.saturating_add(size);
                        if next <= inner {
                            return Ok((inner, inner, true));
                        }
                        inner = next;
                        if inner >= segment_end {
                            return Ok((segment_end, segment_end, truncated));
                        }
                    }
                    None => return Ok((inner, inner, true)),
                }
            }
        }
    }
    Ok((segment_end, segment_end, truncated))
}

const fn is_segment_level(id: u32) -> bool {
    matches!(
        id,
        0x114D_9B74
            | 0x1549_A966
            | 0x1654_AE6B
            | 0x1F43_B675
            | 0x1043_A770
            | 0x1941_A469
            | 0x1C53_BB6B
            | 0x1254_C367
    )
}

fn parse_tracks(body: &[u8]) -> Result<Vec<RawTrack>, Error> {
    let mut tracks = Vec::new();
    for (id, entry_body) in SliceCursor::new(body) {
        if id != 0xAE {
            continue;
        }
        if tracks.len() >= MAX_TRACKS {
            return Err(Error::invalid("Matroska track count exceeds the cap"));
        }
        tracks.push(parse_track_entry(entry_body)?);
    }
    Ok(tracks)
}

fn parse_track_entry(body: &[u8]) -> Result<RawTrack, Error> {
    let mut number: u64 = 0;
    let mut uid: u64 = 0;
    let mut track_type: u64 = 0;
    let mut matroska = MatroskaTrack {
        language: "und".to_owned(),
        ..MatroskaTrack::default()
    };
    let mut language_element: Option<String> = None;
    let mut bcp47: Option<String> = None;
    for (id, child) in SliceCursor::new(body) {
        match id {
            0xD7 => number = body_uint(child).unwrap_or(0),
            0x73C5 => uid = body_uint(child).unwrap_or(0),
            0x83 => track_type = body_uint(child).unwrap_or(0),
            0x86 => matroska.codec_id = String::from_utf8_lossy(child).into_owned(),
            0x63A2 => {
                if child.len() > 16 * 1024 * 1024 {
                    return Err(Error::invalid("CodecPrivate exceeds the cap"));
                }
                matroska.codec_private = Some(child.to_vec());
            }
            0x23E_383 => matroska.default_duration = body_uint(child).filter(|value| *value > 0),
            0x56AA => matroska.codec_delay = body_uint(child).unwrap_or(0),
            0x56BB => matroska.seek_pre_roll = body_uint(child).unwrap_or(0),
            0x22B_59C => {
                let value = String::from_utf8_lossy(child).into_owned();
                matroska.language.clone_from(&value);
                language_element = Some(value);
            }
            0x22B_59D => {
                // There is no dedicated model field, so keep the element in
                // `extra`: the muxer forwards `extra` verbatim and a stream
                // copy would otherwise drop the BCP 47 tag.
                matroska.extra.push((id, child.to_vec()));
                bcp47 = Some(String::from_utf8_lossy(child).into_owned());
            }
            0x536E => matroska.name = Some(String::from_utf8_lossy(child).into_owned()),
            0xE0 => matroska.video = Some(parse_video(child)),
            0xE1 => matroska.audio = Some(parse_audio(child)),
            _ => matroska.extra.push((id, child.to_vec())),
        }
    }
    matroska.track_number = number;
    matroska.uid = uid;
    // Matroska spec defaults for a missing Audio element's children are
    // applied at finalize time for audio track types.
    Ok(RawTrack {
        number,
        track_type,
        matroska,
        language_element,
        bcp47,
    })
}

fn parse_video(body: &[u8]) -> MatroskaVideo {
    let mut video = MatroskaVideo::default();
    for (id, child) in SliceCursor::new(body) {
        match id {
            0xB0 => video.pixel_width = body_uint(child).unwrap_or(0),
            0xBA => video.pixel_height = body_uint(child).unwrap_or(0),
            0x54B0 => video.display_width = body_uint(child),
            0x54BA => video.display_height = body_uint(child),
            0x54B2 => {
                video.display_unit = DisplayUnit::from_u64(body_uint(child).unwrap_or(0));
            }
            0x54AA => video.crop[0] = body_uint(child).unwrap_or(0),
            0x54AB => video.crop[1] = body_uint(child).unwrap_or(0),
            0x54CC => video.crop[2] = body_uint(child).unwrap_or(0),
            0x54BB => video.crop[3] = body_uint(child).unwrap_or(0),
            0x9A => video.interlaced = body_uint(child).unwrap_or(0),
            0x55B0 => video.colour = Some(parse_colour(child)),
            0x7670 => video.projection = Some(parse_projection(child)),
            _ => video.extra.push((id, child.to_vec())),
        }
    }
    video
}

fn parse_audio(body: &[u8]) -> MatroskaAudio {
    let mut audio = MatroskaAudio {
        sampling_frequency: 8000.0,
        channels: 1,
        ..MatroskaAudio::default()
    };
    for (id, child) in SliceCursor::new(body) {
        match id {
            0xB5 => {
                if let Some(value) = body_float(child) {
                    audio.sampling_frequency = value;
                }
            }
            0x78B5 => audio.output_sampling_frequency = body_float(child),
            0x9F => audio.channels = body_uint(child).unwrap_or(1),
            0x6264 => audio.bit_depth = body_uint(child),
            _ => audio.extra.push((id, child.to_vec())),
        }
    }
    audio
}

fn parse_colour(body: &[u8]) -> MatroskaColour {
    let mut colour = MatroskaColour::default();
    for (id, child) in SliceCursor::new(body) {
        match id {
            0x55B1 => colour.matrix = body_uint(child),
            0x55B9 => colour.range = body_uint(child),
            0x55BC => colour.transfer = body_uint(child),
            0x55BB => colour.primaries = body_uint(child),
            0x55B3 => colour.chroma_subsampling_x = body_uint(child),
            0x55B4 => colour.chroma_subsampling_y = body_uint(child),
            0x55B2 => colour.bits_per_channel = body_uint(child),
            _ => {}
        }
    }
    colour
}

fn parse_projection(body: &[u8]) -> MatroskaProjection {
    let mut projection = MatroskaProjection::default();
    for (id, child) in SliceCursor::new(body) {
        match id {
            0x7671 => projection.projection_type = body_uint(child),
            0x7672 => projection.private = child.to_vec(),
            // Matroska: 0x7673 = ProjectionPoseYaw, 0x7674 = ProjectionPosePitch.
            0x7673 => projection.yaw = body_float(child).unwrap_or(0.0),
            0x7674 => projection.pitch = body_float(child).unwrap_or(0.0),
            0x7675 => projection.roll = body_float(child).unwrap_or(0.0),
            _ => {}
        }
    }
    projection
}

fn finalize_track(raw: &RawTrack, timestamp_scale: u64, packets: &[Packet]) -> Track {
    let mut matroska = raw.matroska.clone();
    // Default-filled media children for audio/video track types.
    if raw.track_type == 2 && matroska.audio.is_none() {
        matroska.audio = Some(MatroskaAudio {
            sampling_frequency: 8000.0,
            channels: 1,
            ..MatroskaAudio::default()
        });
    }
    if raw.track_type == 1 && matroska.video.is_none() {
        matroska.video = Some(MatroskaVideo::default());
    }
    let kind = match raw.track_type {
        1 => TrackKind::Video,
        2 => TrackKind::Audio,
        17 | 18 => TrackKind::Subtitle,
        32 => TrackKind::Data,
        _ => TrackKind::Other,
    };
    let language = match &raw.bcp47 {
        Some(tag) => Language::Bcp47(tag.clone()),
        None => match &raw.language_element {
            Some(value) => Language::from_matroska(value),
            None => Language::Undetermined,
        },
    };
    if language == Language::Undetermined {
        matroska.language.replace_range(.., "und");
    }
    let track_id = u32::try_from(raw.number).unwrap_or(u32::MAX);
    let timebase = timebase_from_scale(timestamp_scale);
    // Duration = furthest packet end in track ticks.
    let mut duration: Option<u64> = None;
    for packet in packets.iter().filter(|packet| packet.track_id == track_id) {
        let end = packet
            .pts
            .saturating_add(i64::try_from(packet.duration.unwrap_or(0)).unwrap_or(0));
        if end >= 0
            && let Ok(end) = u64::try_from(end)
        {
            duration = Some(duration.map_or(end, |current| current.max(end)));
        }
    }
    let sample_count = packets
        .iter()
        .filter(|packet| packet.track_id == track_id)
        .count();
    Track {
        id: track_id,
        kind,
        handler: None,
        timebase,
        duration,
        language,
        matrix: [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000],
        display_width: 0,
        display_height: 0,
        sample_entries: Vec::new(),
        edit_list: crate::EditList::default(),
        references: Vec::new(),
        chapter_track: false,
        metadata: Vec::new(),
        sample_count,
        matroska: Some(matroska),
    }
}

/// Converts a signed nanosecond amount to track ticks (rounding to nearest,
/// ties away from zero, like ffmpeg's `av_rescale_q`).
fn nanoseconds_to_ticks(nanoseconds: i64, timestamp_scale: u64) -> i64 {
    let scale = i128::from(timestamp_scale.max(1));
    let value = i128::from(nanoseconds);
    let magnitude = if value < 0 {
        ((-value).saturating_add(scale / 2)) / scale
    } else {
        value.saturating_add(scale / 2) / scale
    };
    let ticks = if value < 0 { -magnitude } else { magnitude };
    i64::try_from(ticks).unwrap_or(if ticks < 0 { i64::MIN } else { i64::MAX })
}

fn timebase_from_scale(timestamp_scale: u64) -> Timebase {
    // Reduce scale/1e9 into the u32 pair; ordinary scales (<= u32::MAX ns)
    // reduce exactly.
    let divisor = crate::util::gcd_u64(timestamp_scale, 1_000_000_000);
    let num = timestamp_scale / divisor.max(1);
    let den = 1_000_000_000_u64 / divisor.max(1);
    Timebase {
        num: u32::try_from(num).unwrap_or(u32::MAX),
        den: u32::try_from(den).unwrap_or(u32::MAX),
    }
}

/// Converts a track's Matroska `DefaultDuration` (nanoseconds) to ticks of
/// the segment timestamp scale; `None` when absent, zero or rounds to zero.
fn default_duration_ticks(
    raw_tracks: &[RawTrack],
    track_number: u64,
    timestamp_scale: u64,
) -> Option<u64> {
    if timestamp_scale == 0 {
        return None;
    }
    raw_tracks
        .iter()
        .find(|raw| raw.number == track_number)
        .and_then(|raw| raw.matroska.default_duration)
        .map(|ns| {
            ns.saturating_add(timestamp_scale / 2)
                .checked_div(timestamp_scale)
                .unwrap_or(0)
        })
        .filter(|ticks| *ticks > 0)
}

fn fill_packet_durations(packets: &mut [Packet], raw_tracks: &[RawTrack], timestamp_scale: u64) {
    // Packets without a stored BlockDuration take the track DefaultDuration
    // when present; otherwise the delta to the next distinct presentation
    // timestamp on the same track is split across a lace group (packets that
    // share one pts), so laced frames get positive, non-overlapping durations.
    // Presentation order avoids negative or inflated durations under B-frame
    // reorder.
    let mut indices_by_track: Vec<(u32, Vec<usize>)> = Vec::new();
    for (index, packet) in packets.iter().enumerate() {
        match indices_by_track
            .iter_mut()
            .find(|(id, _)| *id == packet.track_id)
        {
            Some((_, indices)) => indices.push(index),
            None => indices_by_track.push((packet.track_id, vec![index])),
        }
    }
    for (track_id, indices) in &indices_by_track {
        if let Some(default_ticks) =
            default_duration_ticks(raw_tracks, u64::from(*track_id), timestamp_scale)
        {
            for &index in indices {
                if packets[index].duration.is_none() {
                    packets[index].duration = Some(default_ticks);
                }
            }
            continue;
        }
        let mut by_pts: Vec<usize> = indices.clone();
        by_pts.sort_by_key(|&index| packets[index].pts);
        let mut previous_delta: Option<u64> = None;
        let mut group_start = 0_usize;
        while group_start < by_pts.len() {
            let mut group_end = group_start.saturating_add(1);
            while group_end < by_pts.len()
                && packets[by_pts[group_end]].pts == packets[by_pts[group_start]].pts
            {
                group_end = group_end.saturating_add(1);
            }
            let count = u64::try_from(group_end.saturating_sub(group_start)).unwrap_or(u64::MAX);
            let next_delta = by_pts.get(group_end).and_then(|&next| {
                let delta = packets[next]
                    .pts
                    .saturating_sub(packets[by_pts[group_start]].pts);
                u64::try_from(delta).ok().filter(|value| *value > 0)
            });
            if let Some(delta) = next_delta.or(previous_delta) {
                let share = delta.checked_div(count).unwrap_or(0);
                let remainder = delta.checked_rem(count).unwrap_or(0);
                let last = group_end.saturating_sub(1);
                for (offset, &packet_index) in by_pts[group_start..group_end].iter().enumerate() {
                    if packets[packet_index].duration.is_some() {
                        continue;
                    }
                    let position = group_start.saturating_add(offset);
                    let duration = if share > 0 {
                        // Even split; the remainder goes to the group's last frame.
                        if position == last {
                            share.saturating_add(remainder)
                        } else {
                            share
                        }
                    } else if position == last {
                        // Delta smaller than the group: keep the whole positive
                        // delta on the last frame instead of storing zero.
                        delta
                    } else {
                        continue;
                    };
                    packets[packet_index].duration = Some(duration);
                }
            }
            if let Some(delta) = next_delta {
                previous_delta = Some(delta);
            }
            group_start = group_end;
        }
    }
}

/// Appends `found` to `packets`, rejecting the append when it would push the
/// running packet count past `budget` (checked before the move).
fn push_frames(
    packets: &mut Vec<Packet>,
    found: &mut Vec<Packet>,
    budget: usize,
) -> Result<(), Error> {
    if packets.len().saturating_add(found.len()) > budget {
        return Err(Error::invalid("Matroska packet count exceeds the cap"));
    }
    packets.append(found);
    Ok(())
}

fn parse_cluster(
    reader: &mut (impl Read + Seek),
    start: u64,
    end: u64,
    raw_tracks: &[RawTrack],
    timestamp_scale: u64,
    frame_budget: usize,
) -> Result<(Vec<Packet>, bool), Error> {
    let mut packets = Vec::new();
    let mut truncated = false;
    let mut pos = start;
    let mut cluster_timestamp: i64 = 0;
    while pos < end {
        let Some(element) = read_header(reader, pos, end)? else {
            truncated = true;
            break;
        };
        let body_end = element
            .size
            .map_or(end, |size| element.body_start.saturating_add(size));
        if body_end > end {
            truncated = true;
            break;
        }
        match element.id {
            0xE7 => {
                let body_len = end.min(body_end).saturating_sub(element.body_start);
                if body_len <= 8 {
                    let body = read_body(reader, element.body_start, body_len, 8)?;
                    if let Some(value) = body_uint(&body) {
                        cluster_timestamp = i64::try_from(value).unwrap_or(i64::MAX);
                    }
                }
            }
            0xA3 => {
                let (mut found, hit) = parse_block(
                    reader,
                    element.body_start,
                    body_end.saturating_sub(element.body_start),
                    cluster_timestamp,
                    raw_tracks,
                    timestamp_scale,
                    None,
                )?;
                truncated |= hit;
                push_frames(&mut packets, &mut found, frame_budget)?;
            }
            0xA0 => {
                let remaining = frame_budget.saturating_sub(packets.len());
                let (mut found, hit) = parse_block_group(
                    reader,
                    element.body_start,
                    body_end,
                    cluster_timestamp,
                    raw_tracks,
                    timestamp_scale,
                    remaining,
                )?;
                truncated |= hit;
                push_frames(&mut packets, &mut found, frame_budget)?;
            }
            _ => {}
        }
        if body_end <= pos {
            truncated = true;
            break;
        }
        pos = body_end;
        if element.size.is_none() {
            break;
        }
    }
    Ok((packets, truncated))
}

fn parse_block_group(
    reader: &mut (impl Read + Seek),
    start: u64,
    end: u64,
    cluster_timestamp: i64,
    raw_tracks: &[RawTrack],
    timestamp_scale: u64,
    frame_budget: usize,
) -> Result<(Vec<Packet>, bool), Error> {
    let mut packets: Vec<Packet> = Vec::new();
    let mut truncated = false;
    let mut duration_ticks: Option<u64> = None;
    let mut discard_ticks: Option<i64> = None;
    // A `BlockGroup` is a keyframe exactly when it carries no `ReferenceBlock`;
    // the block flags byte has no keyframe bit outside `SimpleBlock`.
    let mut has_reference = false;
    let mut pos = start;
    while pos < end {
        let Some(element) = read_header(reader, pos, end)? else {
            truncated = true;
            break;
        };
        let body_end = element
            .size
            .map_or(end, |size| element.body_start.saturating_add(size));
        if body_end > end {
            truncated = true;
            break;
        }
        match element.id {
            0xFB => has_reference = true,
            0xA1 => {
                let (mut found, hit) = parse_block(
                    reader,
                    element.body_start,
                    body_end.saturating_sub(element.body_start),
                    cluster_timestamp,
                    raw_tracks,
                    timestamp_scale,
                    Some(!has_reference),
                )?;
                truncated |= hit;
                push_frames(&mut packets, &mut found, frame_budget)?;
            }
            0x9B => {
                let body_len = body_end.saturating_sub(element.body_start);
                if body_len <= 8 {
                    let body = read_body(reader, element.body_start, body_len, 8)?;
                    duration_ticks = body_uint(&body);
                }
            }
            0x75A2 => {
                let body_len = body_end.saturating_sub(element.body_start);
                if body_len <= 8 {
                    let body = read_body(reader, element.body_start, body_len, 8)?;
                    // DiscardPadding is stored in nanoseconds; the packet API
                    // expresses it in track ticks.
                    discard_ticks = body_sint(&body)
                        .map(|nanoseconds| nanoseconds_to_ticks(nanoseconds, timestamp_scale));
                }
            }
            _ => {}
        }
        if body_end <= pos {
            truncated = true;
            break;
        }
        pos = body_end;
    }
    if has_reference {
        // `ReferenceBlock` may follow the `Block`, so clear keyframe status
        // only after the whole group has been read.
        for packet in &mut packets {
            packet.sync = false;
        }
    }
    if let Some(duration) = duration_ticks {
        // `BlockDuration` covers the whole block, so a laced block's frames
        // share it: split it instead of giving every frame the full value.
        // The remainder stays on the last frame so the total is preserved.
        let count = u64::try_from(packets.len()).unwrap_or(0);
        if let (Some(share), Some(remainder)) =
            (duration.checked_div(count), duration.checked_rem(count))
        {
            let last = packets.len().saturating_sub(1);
            let mut elapsed: u64 = 0;
            for (index, packet) in packets.iter_mut().enumerate() {
                let frame_duration = if index == last {
                    share.saturating_add(remainder)
                } else {
                    share
                };
                if packet.duration.is_none() {
                    // No DefaultDuration: place the frame after its
                    // predecessors. Laced frames with a default are already
                    // spaced by `parse_block`, so only adjust here.
                    let offset = i64::try_from(elapsed).unwrap_or(i64::MAX);
                    packet.pts = packet.pts.saturating_add(offset);
                }
                // An explicit `BlockDuration` wins over a DefaultDuration.
                packet.duration = Some(frame_duration);
                elapsed = elapsed.saturating_add(frame_duration);
            }
        }
    }
    if let Some(discard) = discard_ticks
        && let Some(last) = packets.last_mut()
    {
        last.discard_padding = Some(discard);
    }
    Ok((packets, truncated))
}

fn parse_block(
    reader: &mut (impl Read + Seek),
    offset: u64,
    len: u64,
    cluster_timestamp: i64,
    raw_tracks: &[RawTrack],
    timestamp_scale: u64,
    group_keyframe: Option<bool>,
) -> Result<(Vec<Packet>, bool), Error> {
    let read_len = len.min(u64::try_from(MAX_BLOCK_HEADER_BYTES).unwrap_or(u64::MAX));
    let Ok(header_bytes) = crate::util::read_at_vec(reader, offset, read_len, u64::MAX) else {
        return Ok((Vec::new(), true));
    };
    let Some((track_number, used)) = decode_vint_value(&header_bytes) else {
        return Ok((Vec::new(), true));
    };
    let Some(timecode_bytes) = header_bytes.get(used..used.saturating_add(2)) else {
        return Ok((Vec::new(), true));
    };
    // Reject blocks that name no declared track (or a number the u32 track
    // id cannot represent): otherwise a crafted file can flood the packet
    // index with unbounded distinct ids.
    let Some(raw) = raw_tracks.iter().find(|raw| raw.number == track_number) else {
        return Err(Error::invalid(
            "Matroska block references an undeclared track",
        ));
    };
    let Ok(track_id) = u32::try_from(track_number) else {
        return Err(Error::invalid(
            "Matroska block track number exceeds the u32 track id range",
        ));
    };
    let timecode = i16::from_be_bytes([timecode_bytes[0], timecode_bytes[1]]);
    let flags = header_bytes.get(used + 2).copied().unwrap_or(0);
    let keyframe = group_keyframe.unwrap_or(flags & 0x80 != 0);
    let discardable = flags & 0x01 != 0;
    let lacing = (flags >> 1) & 0x03;
    let cursor = used + 3;
    let is_audio = raw.track_type == 2;
    let (frames, truncated) = match lacing {
        0 => {
            let start = u64::try_from(cursor).unwrap_or(0);
            (vec![(start, len.saturating_sub(start))], false)
        }
        2 => fixed_lace_frames(&header_bytes, cursor, len),
        1 => xiph_lace_frames(&header_bytes, cursor, len),
        _ => ebml_lace_frames(&header_bytes, cursor, len),
    };
    let base_pts = cluster_timestamp.saturating_add(i64::from(timecode));
    let default_ticks = default_duration_ticks(raw_tracks, track_number, timestamp_scale);
    let mut packets = Vec::with_capacity(frames.len());
    for (frame_index, &(relative_start, size)) in frames.iter().enumerate() {
        let (pts, duration) = default_ticks.map_or((base_pts, None), |ticks| {
            // Laced frames are contiguous in time: each starts one
            // DefaultDuration after the previous one.
            let advance = u64::try_from(frame_index)
                .unwrap_or(u64::MAX)
                .saturating_mul(ticks);
            let advance = i64::try_from(advance).unwrap_or(i64::MAX);
            (base_pts.saturating_add(advance), Some(ticks))
        });
        let sync = keyframe && (frame_index == 0 || is_audio);
        packets.push(Packet {
            track_id,
            pts,
            dts: None,
            duration,
            sync,
            discard_padding: None,
            discardable: discardable && frame_index == 0,
            data_offset: offset.saturating_add(relative_start),
            data_len: size,
        });
    }
    Ok((packets, truncated))
}

fn fixed_lace_frames(header_bytes: &[u8], mut cursor: usize, len: u64) -> (Vec<(u64, u64)>, bool) {
    let Some(&count_byte) = header_bytes.get(cursor) else {
        return (Vec::new(), true);
    };
    cursor += 1;
    let frame_count = usize::from(count_byte) + 1;
    let start = u64::try_from(cursor).unwrap_or(0);
    let remaining = len.saturating_sub(start);
    if remaining % frame_count as u64 != 0 {
        return (Vec::new(), true);
    }
    let each = remaining / frame_count as u64;
    let frames = (0..frame_count)
        .map(|index| {
            (
                start.saturating_add(each.saturating_mul(index as u64)),
                each,
            )
        })
        .collect();
    (frames, false)
}

fn xiph_lace_frames(header_bytes: &[u8], mut cursor: usize, len: u64) -> (Vec<(u64, u64)>, bool) {
    let Some(&count_byte) = header_bytes.get(cursor) else {
        return (Vec::new(), true);
    };
    cursor += 1;
    let frame_count = usize::from(count_byte) + 1;
    let mut sizes: Vec<u64> = Vec::new();
    for _ in 0..frame_count.saturating_sub(1) {
        let mut size: u64 = 0;
        loop {
            let Some(&byte) = header_bytes.get(cursor) else {
                return (Vec::new(), true);
            };
            cursor += 1;
            size = size.saturating_add(u64::from(byte));
            if byte != 0xFF {
                break;
            }
        }
        sizes.push(size);
    }
    let start = u64::try_from(cursor).unwrap_or(0);
    let used_bytes: u64 = sizes.iter().sum();
    let remaining = len.saturating_sub(start);
    if used_bytes > remaining {
        return (Vec::new(), true);
    }
    sizes.push(remaining - used_bytes);
    let mut frames = Vec::with_capacity(sizes.len());
    let mut at = start;
    for size in sizes {
        frames.push((at, size));
        at = at.saturating_add(size);
    }
    (frames, false)
}

fn ebml_lace_frames(header_bytes: &[u8], mut cursor: usize, len: u64) -> (Vec<(u64, u64)>, bool) {
    let Some(&count_byte) = header_bytes.get(cursor) else {
        return (Vec::new(), true);
    };
    cursor += 1;
    let frame_count = usize::from(count_byte) + 1;
    let Some((first_size, used_first)) =
        decode_vint_value(header_bytes.get(cursor..).unwrap_or(&[]))
    else {
        return (Vec::new(), true);
    };
    cursor += used_first;
    let mut sizes: Vec<i128> = vec![i128::from(first_size)];
    let mut cumulative = sizes[0];
    for _ in 1..frame_count.saturating_sub(1) {
        let Some((delta, used_delta)) =
            decode_vint_signed(header_bytes.get(cursor..).unwrap_or(&[]))
        else {
            return (Vec::new(), true);
        };
        cursor += used_delta;
        cumulative = cumulative.saturating_add(i128::from(delta));
        sizes.push(cumulative);
    }
    let start = u64::try_from(cursor).unwrap_or(0);
    let remaining = len.saturating_sub(start);
    let used_bytes: i128 = sizes.iter().sum();
    if sizes.iter().any(|size| *size < 0) || used_bytes > i128::from(remaining) {
        return (Vec::new(), true);
    }
    sizes.push(i128::from(remaining) - used_bytes);
    let mut frames = Vec::with_capacity(sizes.len());
    let mut at = start;
    for size in sizes {
        let size_u64 = u64::try_from(size).unwrap_or(0);
        frames.push((at, size_u64));
        at = at.saturating_add(size_u64);
    }
    (frames, false)
}

fn parse_attachments(
    reader: &mut (impl Read + Seek),
    start: u64,
    end: u64,
) -> Result<(Vec<Attachment>, bool), Error> {
    let mut attachments = Vec::new();
    let mut metadata_bytes: u64 = 0;
    let mut truncated = false;
    let mut pos = start;
    while pos < end {
        let Some(element) = read_header(reader, pos, end)? else {
            truncated = true;
            break;
        };
        let body_end = element
            .size
            .map_or(end, |size| element.body_start.saturating_add(size));
        if body_end > end {
            truncated = true;
            break;
        }
        if element.id == 0x61A7 {
            let mut attachment = Attachment {
                name: String::new(),
                mime: String::new(),
                description: None,
                uid: 0,
                data_offset: 0,
                data_len: 0,
            };
            let mut inner = element.body_start;
            while inner < body_end {
                let Some(child) = read_header(reader, inner, body_end)? else {
                    truncated = true;
                    break;
                };
                let child_end = child
                    .size
                    .map_or(body_end, |size| child.body_start.saturating_add(size));
                if child_end > body_end {
                    truncated = true;
                    break;
                }
                match child.id {
                    0x466E => {
                        attachment.name = read_string(reader, child.body_start, child_end)?;
                    }
                    0x4660 => {
                        attachment.mime = read_string(reader, child.body_start, child_end)?;
                    }
                    0x467E => {
                        attachment.description =
                            Some(read_string(reader, child.body_start, child_end)?);
                    }
                    0x46AE => {
                        let len = child_end.saturating_sub(child.body_start);
                        if len <= 8 {
                            let body = read_body(reader, child.body_start, len, 8)?;
                            attachment.uid = body_uint(&body).unwrap_or(0);
                        }
                    }
                    0x465C => {
                        attachment.data_offset = child.body_start;
                        attachment.data_len = child_end.saturating_sub(child.body_start);
                    }
                    _ => {}
                }
                if child_end <= inner {
                    truncated = true;
                    break;
                }
                inner = child_end;
            }
            if attachments.len() >= MAX_ATTACHMENTS {
                return Err(Error::invalid("Matroska attachment count exceeds the cap"));
            }
            let retained = u64::try_from(attachment.name.len())
                .unwrap_or(u64::MAX)
                .saturating_add(u64::try_from(attachment.mime.len()).unwrap_or(u64::MAX))
                .saturating_add(
                    u64::try_from(attachment.description.as_ref().map_or(0, String::len))
                        .unwrap_or(u64::MAX),
                );
            metadata_bytes = metadata_bytes.saturating_add(retained);
            if metadata_bytes > MAX_ATTACHMENT_METADATA_BYTES {
                return Err(Error::invalid(
                    "Matroska attachment metadata exceeds the cap",
                ));
            }
            attachments.push(attachment);
        }
        if body_end <= pos {
            truncated = true;
            break;
        }
        pos = body_end;
    }
    Ok((attachments, truncated))
}

fn read_string(reader: &mut (impl Read + Seek), start: u64, end: u64) -> Result<String, Error> {
    let len = end.saturating_sub(start);
    let bytes = read_body(reader, start, len, MAX_METADATA_ELEMENT_BYTES)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_chapters(body: &[u8], budget: &mut usize) -> Result<Vec<Chapter>, Error> {
    let mut chapters = Vec::new();
    for (id, edition_body) in SliceCursor::new(body) {
        if id != 0x45B9 {
            continue;
        }
        let mut edition_uid: Option<u64> = None;
        for (eid, ebody) in SliceCursor::new(edition_body) {
            if eid == 0x45BC {
                edition_uid = body_uint(ebody);
            } else if eid == 0xB6 {
                collect_chapter_atom(ebody, edition_uid, 0, &mut chapters, budget)?;
            }
        }
    }
    Ok(chapters)
}

fn collect_chapter_atom(
    body: &[u8],
    edition_uid: Option<u64>,
    depth: u32,
    out: &mut Vec<Chapter>,
    budget: &mut usize,
) -> Result<(), Error> {
    let mut start_ticks: u64 = 0;
    let mut end_ticks: Option<u64> = None;
    let mut uid: u64 = 0;
    let mut title = String::new();
    let mut nested: Vec<&[u8]> = Vec::new();
    for (id, child) in SliceCursor::new(body) {
        match id {
            0x73C4 => uid = body_uint(child).unwrap_or(0),
            0x91 => start_ticks = body_uint(child).unwrap_or(0),
            0x92 => end_ticks = body_uint(child),
            0x80 => {
                for (did, dbody) in SliceCursor::new(child) {
                    if did == 0x85 {
                        title = String::from_utf8_lossy(dbody).into_owned();
                    }
                }
            }
            0xB6 => {
                // Each nested atom will need a slot: refuse to buffer more
                // than the remaining budget so the pending list stays bounded.
                if nested.len() >= *budget {
                    return Err(Error::invalid("Matroska chapter count exceeds the cap"));
                }
                nested.push(child);
            }
            _ => {}
        }
    }
    // ChapterTimeStart/End are stored in nanoseconds, independent of the
    // segment TimestampScale.
    let start_ns = start_ticks;
    let duration = end_ticks.map(|end| end.saturating_sub(start_ticks));
    if *budget == 0 {
        return Err(Error::invalid("Matroska chapter count exceeds the cap"));
    }
    *budget -= 1;
    out.try_reserve(1)
        .map_err(|_| Error::invalid("Matroska chapter allocation failed"))?;
    out.push(Chapter {
        start: start_ns,
        duration,
        timescale: 1_000_000_000,
        title,
        source: ChapterSource::Matroska {
            edition_uid,
            chapter_uid: uid,
            depth,
        },
    });
    // Cap nesting so a crafted file cannot drive unbounded recursion; the
    // chapter above is already collected and deeper atoms are ignored.
    if depth < MAX_CHAPTER_DEPTH {
        for child in nested {
            collect_chapter_atom(child, edition_uid, depth.saturating_add(1), out, budget)?;
        }
    }
    Ok(())
}

fn parse_tags(body: &[u8]) -> Vec<MetadataItem> {
    let mut items = Vec::new();
    for (id, tag_body) in SliceCursor::new(body) {
        if id != 0x7373 {
            continue;
        }
        let mut target_type_value: u64 = 50;
        let mut target = TagTarget::Segment;
        let mut simple_tags: Vec<MetadataItem> = Vec::new();
        for (cid, cbody) in SliceCursor::new(tag_body) {
            match cid {
                0x63C0 => {
                    // Targets
                    let mut track_uid: Option<u64> = None;
                    let mut edition_uid: Option<u64> = None;
                    let mut chapter_uid: Option<u64> = None;
                    let mut attachment_uid: Option<u64> = None;
                    for (tid, tbody) in SliceCursor::new(cbody) {
                        match tid {
                            0x63C5 => track_uid = body_uint(tbody),
                            0x63C9 => edition_uid = body_uint(tbody),
                            0x63C6 => chapter_uid = body_uint(tbody),
                            0x63C4 => attachment_uid = body_uint(tbody),
                            0x68CA => {
                                if let Some(value) = body_uint(tbody) {
                                    target_type_value = value;
                                }
                            }
                            _ => {}
                        }
                    }
                    target = if let Some(uid) = track_uid {
                        TagTarget::Track(uid)
                    } else if let Some(uid) = edition_uid {
                        TagTarget::Edition(uid)
                    } else if let Some(uid) = chapter_uid {
                        TagTarget::Chapter(uid)
                    } else if let Some(uid) = attachment_uid {
                        TagTarget::Attachment(uid)
                    } else {
                        TagTarget::Segment
                    };
                }
                0x67C8 => {
                    let mut name: Option<Vec<u8>> = None;
                    let mut value: Vec<u8> = Vec::new();
                    let mut data: Vec<u8> = Vec::new();
                    let mut binary = false;
                    for (sid, sbody) in SliceCursor::new(cbody) {
                        match sid {
                            0x45A3 => name = Some(sbody.to_vec()),
                            0x4487 => value = sbody.to_vec(),
                            0x4485 => {
                                binary = true;
                                data = sbody.to_vec();
                            }
                            _ => {}
                        }
                    }
                    if let Some(name) = name {
                        simple_tags.push(MetadataItem {
                            scope: MetadataScope::Tag(TagScope {
                                target_type_value,
                                target,
                                binary,
                            }),
                            key: MetadataKey::Named(name),
                            value,
                            data,
                        });
                    }
                }
                _ => {}
            }
        }
        items.extend(simple_tags);
    }
    items
}

#[cfg(test)]
mod tests {
    use super::nanoseconds_to_ticks;

    #[test]
    fn discard_padding_converts_nanoseconds_to_ticks() {
        assert_eq!(nanoseconds_to_ticks(5_000_000, 1_000_000), 5);
        assert_eq!(nanoseconds_to_ticks(-5_000_000, 1_000_000), -5);
        // Nearest tick, ties away from zero.
        assert_eq!(nanoseconds_to_ticks(1_500_000, 1_000_000), 2);
        assert_eq!(nanoseconds_to_ticks(-1_500_000, 1_000_000), -2);
        // Sub-tick padding rounds to zero instead of a whole tick.
        assert_eq!(nanoseconds_to_ticks(400_000, 1_000_000), 0);
    }
}
