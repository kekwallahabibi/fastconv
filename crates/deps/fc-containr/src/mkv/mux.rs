//! Matroska/WebM muxer: streaming EBML writer. Header-level elements
//! (Info/Tracks) are emitted before the first cluster; tags, chapters and
//! attachments set before the first packet join them, while late setters
//! emit those elements after the clusters at finish (both orders are valid
//! segment layouts).

use std::collections::{HashMap, HashSet};
use std::io::Write;

use crate::mkv::ebml::{
    element_bytes, push_binary, push_element, push_float64, push_string, push_uint, uint_body,
    write_id, write_unknown_size, write_vint_value,
};
use crate::mkv::{AttachmentIn, DocType, MkvOptions, PacketIn, TrackId, TrackSpec};
use crate::util::Seconds;
use crate::{Chapter, ChapterSource, Error, MetadataItem, MetadataKey, MetadataScope, TrackKind};

struct OwnedAttachment {
    name: String,
    mime: String,
    description: Option<String>,
    uid: Option<u64>,
    data: Vec<u8>,
}

struct TrackState {
    spec: TrackSpec,
    number: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Header written; tracks may still be added.
    New,
    /// Info/Tracks and the first cluster are being written.
    Streaming,
    /// `finish` ran.
    Finished,
}

/// Streaming Matroska/WebM muxer.
pub struct Muxer<W: Write> {
    writer: W,
    options: MkvOptions,
    tracks: Vec<TrackState>,
    metadata: Vec<MetadataItem>,
    chapters: Vec<Chapter>,
    attachments: Vec<OwnedAttachment>,
    phase: Phase,
    duration_ns: Option<u64>,
    metadata_emitted: bool,
    cluster_open: bool,
    cluster_timestamp: i128,
}

impl<W: Write> Muxer<W> {
    /// Creates a muxer and writes the EBML header plus segment opener.
    ///
    /// # Errors
    /// Returns an I/O error when the header cannot be written, or an
    /// invalid-data error for a zero timestamp scale.
    pub fn new(mut writer: W, options: MkvOptions) -> Result<Self, Error> {
        if options.timestamp_scale == 0 {
            return Err(Error::invalid("Matroska timestamp scale must be non-zero"));
        }
        let header = build_ebml_header(options.doc_type);
        writer.write_all(&header)?;
        let mut segment = Vec::with_capacity(12);
        write_id(&mut segment, 0x1853_8067);
        write_unknown_size(&mut segment);
        writer.write_all(&segment)?;
        Ok(Self {
            writer,
            options,
            tracks: Vec::new(),
            metadata: Vec::new(),
            chapters: Vec::new(),
            attachments: Vec::new(),
            phase: Phase::New,
            duration_ns: None,
            metadata_emitted: false,
            cluster_open: false,
            cluster_timestamp: 0,
        })
    }

    /// Adds a track; must be called before its first packet.
    ///
    /// # Errors
    /// Returns an error after packets/finish.
    pub fn add_track(&mut self, spec: TrackSpec) -> Result<TrackId, Error> {
        if self.phase != Phase::New {
            return Err(Error::invalid("tracks must be added before packets"));
        }
        let number =
            u64::try_from(self.tracks.len() + 1).map_err(|_| Error::invalid("too many tracks"))?;
        self.tracks.push(TrackState { spec, number });
        Ok(TrackId::new(number))
    }

    /// Sets the segment `Info/Duration` (`0x4489`) in nanoseconds. Must be
    /// called before the first packet or [`Muxer::finish`], since streaming
    /// outputs cannot seek back to patch `Info`. A zero value clears it.
    ///
    /// # Errors
    /// Returns an error once `Info` has already been written.
    pub fn set_duration_ns(&mut self, duration_ns: u64) -> Result<(), Error> {
        if self.phase != Phase::New {
            return Err(Error::invalid("duration must be set before packets"));
        }
        self.duration_ns = (duration_ns > 0).then_some(duration_ns);
        Ok(())
    }

    /// Sets segment tags (serialized before clusters when set early,
    /// otherwise after them).
    ///
    /// # Errors
    /// Currently always succeeds.
    pub fn set_metadata(&mut self, items: Vec<MetadataItem>) -> Result<(), Error> {
        self.metadata = items;
        self.metadata_emitted = false;
        Ok(())
    }

    /// Sets chapters (serialized like [`Muxer::set_metadata`]).
    ///
    /// # Errors
    /// Currently always succeeds.
    pub fn set_chapters(&mut self, chapters: Vec<Chapter>) -> Result<(), Error> {
        self.chapters = chapters;
        self.metadata_emitted = false;
        Ok(())
    }

    /// Adds an attachment copied into the muxed output.
    ///
    /// # Errors
    /// Currently always succeeds.
    pub fn attach(&mut self, attachment: &AttachmentIn<'_>) -> Result<(), Error> {
        self.metadata_emitted = false;
        self.attachments.push(OwnedAttachment {
            name: attachment.name.to_owned(),
            mime: attachment.mime.to_owned(),
            description: attachment.description.map(str::to_owned),
            uid: attachment.uid,
            data: attachment.data.to_vec(),
        });
        Ok(())
    }

    /// Writes one packet as a `SimpleBlock`, or a `BlockGroup` when a
    /// duration or discard padding must be stored.
    ///
    /// # Errors
    /// Returns an error for an unknown track, a timestamp that does not
    /// convert exactly into segment ticks, a negative segment timestamp,
    /// or an I/O failure.
    pub fn write_packet(&mut self, track_id: TrackId, packet: &PacketIn<'_>) -> Result<(), Error> {
        if self.phase == Phase::Finished {
            return Err(Error::invalid("cannot write a packet after finish"));
        }
        let number = track_id.get();
        let Some(track_index) = self.tracks.iter().position(|track| track.number == number) else {
            return Err(Error::invalid(format!("unknown track number {number}")));
        };
        let timebase = self.tracks[track_index].spec.timebase;
        let scale = i128::from(self.options.timestamp_scale);
        let pts_seconds = Seconds::from_ticks(
            packet.pts,
            i128::from(timebase.num.max(1)),
            i128::from(timebase.den.max(1)),
        );
        let pts_segment = seconds_to_segment_ticks(pts_seconds, scale, true)?;
        if pts_segment < 0 {
            return Err(Error::invalid("negative Matroska segment timestamp"));
        }
        let duration_segment = match packet.duration {
            Some(duration) => Some(seconds_to_segment_ticks(
                Seconds::from_unsigned_ticks(
                    duration,
                    i128::from(timebase.num.max(1)),
                    i128::from(timebase.den.max(1)),
                ),
                scale,
                true,
            )?),
            None => None,
        };
        let discard_padding_ns = packet
            .discard_padding
            .map(|value| {
                let seconds = Seconds::from_ticks(
                    value,
                    i128::from(timebase.num.max(1)),
                    i128::from(timebase.den.max(1)),
                );
                i64::try_from(seconds.to_nanoseconds_rounded())
                    .map_err(|_| Error::invalid("discard padding overflow"))
            })
            .transpose()?;
        self.ensure_pre_cluster()?;
        let relative = pts_segment - self.cluster_timestamp;
        if !self.cluster_open || !(-32768..=32767).contains(&relative) {
            self.start_cluster(pts_segment)?;
        }
        let timecode = i16::try_from(pts_segment - self.cluster_timestamp)
            .map_err(|_| Error::invalid("block timecode out of range"))?;
        let use_group = duration_segment.is_some() || discard_padding_ns.is_some();
        let mut header = Vec::with_capacity(16);
        write_vint_value(&mut header, number);
        header.extend_from_slice(&timecode.to_be_bytes());
        // The keyframe and discardable bits are only defined in a
        // SimpleBlock flags byte; a Block inside a BlockGroup marks a
        // keyframe by the absence of ReferenceBlock instead.
        let mut flags: u8 = 0;
        if !use_group {
            if packet.sync {
                flags |= 0x80;
            }
            if packet.discardable {
                flags |= 0x01;
            }
        }
        header.push(flags);
        let mut block_body = header;
        block_body.extend_from_slice(packet.data);
        if use_group {
            let block_element = element_bytes(0xA1, &block_body);
            let mut group_body = Vec::with_capacity(block_element.len() + 24);
            group_body.extend_from_slice(&block_element);
            if let Some(duration) = duration_segment {
                push_element(
                    &mut group_body,
                    0x9B,
                    &uint_body(u64::try_from(duration).unwrap_or(u64::MAX)),
                );
            }
            if !packet.sync {
                // Reference the preceding frame: its duration when known,
                // otherwise one tick. Never zero, which would self-reference.
                let reference = duration_segment
                    .filter(|duration| *duration > 0)
                    .and_then(|duration| i64::try_from(duration).ok())
                    .unwrap_or(1);
                push_element(&mut group_body, 0xFB, &sint_body(-i128::from(reference)));
            }
            if let Some(discard) = discard_padding_ns {
                let encoded = sint_body(i128::from(discard));
                push_element(&mut group_body, 0x75A2, &encoded);
            }
            let group = element_bytes(0xA0, &group_body);
            self.writer.write_all(&group)?;
        } else {
            let simple = element_bytes(0xA3, &block_body);
            self.writer.write_all(&simple)?;
        }
        Ok(())
    }

    /// Finalizes the segment (late tags/chapters/attachments trail the
    /// clusters) and returns the writer.
    ///
    /// # Errors
    /// Returns an I/O error on failure.
    pub fn finish(mut self) -> Result<W, Error> {
        self.ensure_pre_cluster()?;
        if !self.metadata_emitted {
            self.write_metadata_elements()?;
            self.metadata_emitted = true;
        }
        self.phase = Phase::Finished;
        self.writer.flush()?;
        Ok(self.writer)
    }

    fn ensure_pre_cluster(&mut self) -> Result<(), Error> {
        if self.phase != Phase::New {
            return Ok(());
        }
        let info = build_info(self.options.timestamp_scale, self.duration_ns);
        self.writer.write_all(&info)?;
        let tracks_element = build_tracks(&self.tracks)?;
        self.writer.write_all(&tracks_element)?;
        self.phase = Phase::Streaming;
        self.write_metadata_elements()?;
        self.metadata_emitted = true;
        Ok(())
    }

    fn write_metadata_elements(&mut self) -> Result<(), Error> {
        if !self.metadata.is_empty() {
            let tags = build_tags(&self.metadata);
            self.writer.write_all(&tags)?;
        }
        if !self.chapters.is_empty() {
            let chapters = build_chapters(&self.chapters);
            self.writer.write_all(&chapters)?;
        }
        if !self.attachments.is_empty() {
            let attachments = build_attachments(&self.attachments);
            self.writer.write_all(&attachments)?;
        }
        Ok(())
    }

    fn start_cluster(&mut self, timestamp: i128) -> Result<(), Error> {
        let timestamp_u64 = u64::try_from(timestamp)
            .map_err(|_| Error::invalid("negative Matroska segment timestamp"))?;
        let mut out = Vec::with_capacity(24);
        write_id(&mut out, 0x1F43_B675);
        write_unknown_size(&mut out);
        push_element(&mut out, 0xE7, &uint_body(timestamp_u64));
        self.writer.write_all(&out)?;
        self.cluster_open = true;
        self.cluster_timestamp = timestamp;
        Ok(())
    }
}

fn seconds_to_segment_ticks(seconds: Seconds, scale_ns: i128, exact: bool) -> Result<i128, Error> {
    let Some(ns) = seconds.to_nanoseconds_exact() else {
        if exact {
            return Err(Error::invalid(
                "timestamp is not a whole number of nanoseconds",
            ));
        }
        let ns = seconds.to_nanoseconds_rounded();
        return Ok(div_round_nearest(ns, scale_ns));
    };
    if ns % scale_ns == 0 {
        Ok(ns / scale_ns)
    } else if exact {
        Err(Error::invalid(
            "timestamp does not convert exactly into segment ticks",
        ))
    } else {
        Ok(div_round_nearest(ns, scale_ns))
    }
}

fn div_round_nearest(value: i128, divisor: i128) -> i128 {
    let quotient = value / divisor;
    let remainder = (value % divisor).unsigned_abs();
    let adjust = if remainder.saturating_mul(2) >= divisor.unsigned_abs() {
        if value >= 0 { 1 } else { -1 }
    } else {
        0
    };
    quotient.saturating_add(adjust)
}

fn sint_body(value: i128) -> Vec<u8> {
    if value == 0 {
        return vec![0];
    }
    // Minimal big-endian two's-complement encoding.
    for len in 1..=8_usize {
        let bits = 8 * len;
        let min = -(1_i128 << (bits - 1));
        let max = (1_i128 << (bits - 1)) - 1;
        if value >= min && value <= max {
            let raw = i64::try_from(value).unwrap_or(i64::MAX);
            let bytes = raw.to_be_bytes();
            return bytes[8 - len..].to_vec();
        }
    }
    i64::MAX.to_be_bytes().to_vec()
}

fn build_ebml_header(doc_type: DocType) -> Vec<u8> {
    let mut body = Vec::new();
    // RFC 8794 EBML header: EBMLVersion, EBMLReadVersion, EBMLMaxIDLength,
    // EBMLMaxSizeLength. This writer emits 4-byte element IDs and 8-byte
    // size VINTs (unknown-size Segment), so the declared maxima must match.
    push_uint(&mut body, 0x4286, 1);
    push_uint(&mut body, 0x42F7, 1);
    push_uint(&mut body, 0x42F2, 4);
    push_uint(&mut body, 0x42F3, 8);
    push_string(&mut body, 0x4282, doc_type.as_str());
    push_uint(&mut body, 0x4287, doc_type.version());
    push_uint(&mut body, 0x4285, 2);
    element_bytes(0x1A45_DFA3, &body)
}

fn build_info(timestamp_scale: u64, duration_ns: Option<u64>) -> Vec<u8> {
    let mut body = Vec::new();
    push_uint(&mut body, 0x002A_D7B1, timestamp_scale);
    push_string(&mut body, 0x4D80, "fastconv");
    push_string(&mut body, 0x5741, "fastconv");
    if let Some(duration_ns) = duration_ns {
        // Matroska Info/Duration (0x4489) is an IEEE-754 float in TimestampScale ticks.
        #[allow(
            clippy::cast_precision_loss,
            reason = "Matroska Info/Duration (0x4489) is encoded as IEEE-754 float in TimestampScale ticks"
        )]
        let ticks = duration_ns as f64 / timestamp_scale as f64;
        push_float64(&mut body, 0x4489, ticks);
    }
    element_bytes(0x1549_A966, &body)
}

fn track_type_value(kind: TrackKind) -> u64 {
    match kind {
        TrackKind::Video => 1,
        TrackKind::Audio => 2,
        TrackKind::Subtitle => 17,
        TrackKind::Data => 32,
        TrackKind::Other => 3,
    }
}

fn build_tracks(tracks: &[TrackState]) -> Result<Vec<u8>, Error> {
    // Assign UIDs: preserve explicit ones, fill gaps deterministically.
    let mut assigned: HashSet<u64> = HashSet::with_capacity(tracks.len());
    let mut uids: Vec<u64> = Vec::with_capacity(tracks.len());
    for track in tracks {
        let preferred = if track.spec.matroska.uid != 0 {
            track.spec.matroska.uid
        } else {
            track.number
        };
        let uid = if assigned.contains(&preferred) {
            let mut candidate = preferred
                .checked_add(1)
                .ok_or_else(|| Error::invalid("track UID space exhausted"))?;
            while assigned.contains(&candidate) {
                candidate = candidate
                    .checked_add(1)
                    .ok_or_else(|| Error::invalid("track UID space exhausted"))?;
            }
            candidate
        } else {
            preferred
        };
        assigned.insert(uid);
        uids.push(uid);
    }
    let mut body = Vec::new();
    for (track, uid) in tracks.iter().zip(&uids) {
        let entry = build_track_entry(&track.spec, track.number, *uid);
        body.extend_from_slice(&entry);
    }
    Ok(element_bytes(0x1654_AE6B, &body))
}

fn build_track_entry(spec: &TrackSpec, number: u64, uid: u64) -> Vec<u8> {
    let mut body = Vec::new();
    push_uint(&mut body, 0xD7, number);
    push_uint(&mut body, 0x73C5, uid);
    push_uint(&mut body, 0x83, track_type_value(spec.kind));
    let codec_id = if spec.codec_id.is_empty() {
        spec.matroska.codec_id.as_str()
    } else {
        spec.codec_id.as_str()
    };
    push_string(&mut body, 0x86, codec_id);
    if let Some(private) = &spec.matroska.codec_private
        && !private.is_empty()
    {
        push_binary(&mut body, 0x63A2, private);
    }
    if let Some(duration) = spec.matroska.default_duration
        && duration > 0
    {
        push_uint(&mut body, 0x23E_383, duration);
    }
    if spec.matroska.codec_delay > 0 {
        push_uint(&mut body, 0x56AA, spec.matroska.codec_delay);
    }
    if spec.matroska.seek_pre_roll > 0 {
        push_uint(&mut body, 0x56BB, spec.matroska.seek_pre_roll);
    }
    if !spec.matroska.language.is_empty() && spec.matroska.language != "und" {
        push_string(&mut body, 0x22B_59C, &spec.matroska.language);
    }
    if let Some(name) = &spec.matroska.name
        && !name.is_empty()
    {
        push_string(&mut body, 0x536E, name);
    }
    if let Some(video) = &spec.matroska.video
        && let Some(element) = build_video_element(video)
    {
        body.extend_from_slice(&element);
    }
    if let Some(audio) = &spec.matroska.audio {
        let element = build_audio_element(audio);
        body.extend_from_slice(&element);
    }
    for (id, extra_body) in &spec.matroska.extra {
        push_element(&mut body, *id, extra_body);
    }
    element_bytes(0xAE, &body)
}

fn build_video_element(video: &crate::matroska::MatroskaVideo) -> Option<Vec<u8>> {
    if video.pixel_width == 0
        && video.pixel_height == 0
        && video.display_width.is_none()
        && video.display_height.is_none()
        && video.extra.is_empty()
        && video.colour.is_none()
        && video.projection.is_none()
    {
        return None;
    }
    let mut body = Vec::new();
    if video.pixel_width > 0 {
        push_uint(&mut body, 0xB0, video.pixel_width);
    }
    if video.pixel_height > 0 {
        push_uint(&mut body, 0xBA, video.pixel_height);
    }
    if let Some(value) = video.display_width {
        push_uint(&mut body, 0x54B0, value);
    }
    if let Some(value) = video.display_height {
        push_uint(&mut body, 0x54BA, value);
    }
    if video.display_unit.to_u64() != 0 {
        push_uint(&mut body, 0x54B2, video.display_unit.to_u64());
    }
    if video.crop[0] > 0 {
        push_uint(&mut body, 0x54AA, video.crop[0]);
    }
    if video.crop[1] > 0 {
        push_uint(&mut body, 0x54AB, video.crop[1]);
    }
    if video.crop[2] > 0 {
        push_uint(&mut body, 0x54CC, video.crop[2]);
    }
    if video.crop[3] > 0 {
        push_uint(&mut body, 0x54BB, video.crop[3]);
    }
    if video.interlaced != 0 {
        push_uint(&mut body, 0x9A, video.interlaced);
    }
    if let Some(colour) = &video.colour {
        let mut colour_body = Vec::new();
        if let Some(value) = colour.matrix {
            push_uint(&mut colour_body, 0x55B1, value);
        }
        if let Some(value) = colour.bits_per_channel {
            push_uint(&mut colour_body, 0x55B2, value);
        }
        if let Some(value) = colour.chroma_subsampling_x {
            push_uint(&mut colour_body, 0x55B3, value);
        }
        if let Some(value) = colour.chroma_subsampling_y {
            push_uint(&mut colour_body, 0x55B4, value);
        }
        if let Some(value) = colour.range {
            push_uint(&mut colour_body, 0x55B9, value);
        }
        if let Some(value) = colour.primaries {
            push_uint(&mut colour_body, 0x55BB, value);
        }
        if let Some(value) = colour.transfer {
            push_uint(&mut colour_body, 0x55BC, value);
        }
        body.extend_from_slice(&element_bytes(0x55B0, &colour_body));
    }
    if let Some(projection) = &video.projection {
        let mut proj_body = Vec::new();
        if let Some(value) = projection.projection_type {
            push_uint(&mut proj_body, 0x7671, value);
        }
        if !projection.private.is_empty() {
            push_binary(&mut proj_body, 0x7672, &projection.private);
        }
        if projection.yaw != 0.0 {
            push_float64(&mut proj_body, 0x7673, projection.yaw);
        }
        if projection.pitch != 0.0 {
            push_float64(&mut proj_body, 0x7674, projection.pitch);
        }
        if projection.roll != 0.0 {
            push_float64(&mut proj_body, 0x7675, projection.roll);
        }
        body.extend_from_slice(&element_bytes(0x7670, &proj_body));
    }
    for (id, extra_body) in &video.extra {
        push_element(&mut body, *id, extra_body);
    }
    Some(element_bytes(0xE0, &body))
}

fn build_audio_element(audio: &crate::matroska::MatroskaAudio) -> Vec<u8> {
    let mut body = Vec::new();
    if audio.sampling_frequency.is_finite() && audio.sampling_frequency > 0.0 {
        push_float64(&mut body, 0xB5, audio.sampling_frequency);
    }
    if let Some(value) = audio.output_sampling_frequency {
        push_float64(&mut body, 0x78B5, value);
    }
    if audio.channels > 0 {
        push_uint(&mut body, 0x9F, audio.channels);
    }
    if let Some(value) = audio.bit_depth {
        push_uint(&mut body, 0x6264, value);
    }
    for (id, extra_body) in &audio.extra {
        push_element(&mut body, *id, extra_body);
    }
    element_bytes(0xE1, &body)
}

fn build_tags(items: &[MetadataItem]) -> Vec<u8> {
    let mut body = Vec::new();
    for item in items {
        let MetadataScope::Tag(scope) = item.scope;
        let mut tag_body = Vec::new();
        let mut targets_body = Vec::new();
        push_uint(&mut targets_body, 0x68CA, scope.target_type_value);
        match scope.target {
            crate::TagTarget::Segment => {}
            crate::TagTarget::Track(uid) => push_uint(&mut targets_body, 0x63C5, uid),
            crate::TagTarget::Edition(uid) => push_uint(&mut targets_body, 0x63C9, uid),
            crate::TagTarget::Chapter(uid) => push_uint(&mut targets_body, 0x63C6, uid),
            crate::TagTarget::Attachment(uid) => push_uint(&mut targets_body, 0x63C4, uid),
        }
        tag_body.extend_from_slice(&element_bytes(0x63C0, &targets_body));
        let key_bytes = match &item.key {
            MetadataKey::Named(bytes) => bytes.clone(),
        };
        let mut simple_body = Vec::new();
        push_element(
            &mut simple_body,
            0x45A3,
            &String::from_utf8_lossy(&key_bytes)
                .into_owned()
                .into_bytes(),
        );
        if scope.binary {
            let payload: &[u8] = if item.data.is_empty() {
                &item.value
            } else {
                &item.data
            };
            push_binary(&mut simple_body, 0x4485, payload);
        } else {
            let payload: &[u8] = if item.value.is_empty() && !item.data.is_empty() {
                &item.data
            } else {
                &item.value
            };
            push_element(
                &mut simple_body,
                0x4487,
                &String::from_utf8_lossy(payload).into_owned().into_bytes(),
            );
        }
        tag_body.extend_from_slice(&element_bytes(0x67C8, &simple_body));
        body.extend_from_slice(&element_bytes(0x7373, &tag_body));
    }
    element_bytes(0x1254_C367, &body)
}

fn build_chapters(chapters: &[Chapter]) -> Vec<u8> {
    /// Chapters of one edition, with their index in the input list.
    struct Edition<'a> {
        uid: Option<u64>,
        chapters: Vec<(usize, &'a Chapter)>,
    }
    // Group chapters by edition, keeping first-appearance order, then rebuild
    // each edition's `ChapterAtom` tree from the recorded nesting depth.
    let mut editions: Vec<Edition<'_>> = Vec::new();
    let mut edition_index: HashMap<Option<u64>, usize> = HashMap::new();
    for (index, chapter) in chapters.iter().enumerate() {
        let uid = match &chapter.source {
            ChapterSource::Matroska { edition_uid, .. } => *edition_uid,
            _ => None,
        };
        if let Some(&edition) = edition_index.get(&uid) {
            editions[edition].chapters.push((index, chapter));
        } else {
            edition_index.insert(uid, editions.len());
            editions.push(Edition {
                uid,
                chapters: vec![(index, chapter)],
            });
        }
    }
    let mut body = Vec::new();
    for edition in editions {
        let mut edition_body = Vec::new();
        if let Some(uid) = edition.uid {
            push_uint(&mut edition_body, 0x45BC, uid);
        }
        // Open `ChapterAtom` bodies, outermost first, with their depth.
        let mut open: Vec<(u32, Vec<u8>)> = Vec::new();
        for (index, chapter) in edition.chapters {
            let depth = match &chapter.source {
                ChapterSource::Matroska { depth, .. } => *depth,
                _ => 0,
            };
            while open
                .last()
                .is_some_and(|(open_depth, _)| *open_depth >= depth)
            {
                flush_chapter(&mut open, &mut edition_body);
            }
            open.push((depth, chapter_atom(chapter, index)));
        }
        while !open.is_empty() {
            flush_chapter(&mut open, &mut edition_body);
        }
        body.extend_from_slice(&element_bytes(0x45B9, &edition_body));
    }
    element_bytes(0x1043_A770, &body)
}

/// Closes the innermost open `ChapterAtom`, nesting it under the next one out
/// or appending it to the edition body.
fn flush_chapter(open: &mut Vec<(u32, Vec<u8>)>, edition_body: &mut Vec<u8>) {
    let Some((_, atom)) = open.pop() else {
        return;
    };
    let element = element_bytes(0xB6, &atom);
    match open.last_mut() {
        Some((_, parent)) => parent.extend_from_slice(&element),
        None => edition_body.extend_from_slice(&element),
    }
}

fn chapter_atom(chapter: &Chapter, index: usize) -> Vec<u8> {
    let chapter_uid = match &chapter.source {
        ChapterSource::Matroska { chapter_uid, .. } => *chapter_uid,
        _ => u64::try_from(index + 1).unwrap_or(u64::MAX),
    };
    let start_ns = chapter_time_ns(chapter.start, chapter.timescale);
    let mut atom_body = Vec::new();
    push_uint(&mut atom_body, 0x73C4, chapter_uid);
    push_uint(&mut atom_body, 0x91, start_ns);
    if let Some(duration) = chapter.duration {
        let end_ns = start_ns.saturating_add(chapter_time_ns(duration, chapter.timescale));
        push_uint(&mut atom_body, 0x92, end_ns);
    }
    if !chapter.title.is_empty() {
        let mut display_body = Vec::new();
        push_string(&mut display_body, 0x85, &chapter.title);
        push_string(&mut display_body, 0x437C, "eng");
        atom_body.extend_from_slice(&element_bytes(0x80, &display_body));
    }
    atom_body
}

fn chapter_time_ns(value: u64, timescale: u32) -> u64 {
    let seconds = Seconds::from_unsigned_ticks(value, 1, i128::from(i64::from(timescale.max(1))));
    let ns = seconds.to_nanoseconds_rounded();
    u64::try_from(ns).unwrap_or(u64::MAX)
}

fn build_attachments(attachments: &[OwnedAttachment]) -> Vec<u8> {
    let mut body = Vec::new();
    for (index, attachment) in attachments.iter().enumerate() {
        let mut file_body = Vec::new();
        push_string(&mut file_body, 0x466E, &attachment.name);
        push_string(&mut file_body, 0x4660, &attachment.mime);
        if let Some(description) = &attachment.description {
            push_string(&mut file_body, 0x467E, description);
        }
        push_binary(&mut file_body, 0x465C, &attachment.data);
        let uid = attachment
            .uid
            .unwrap_or_else(|| u64::try_from(index + 1).unwrap_or(1));
        push_uint(&mut file_body, 0x46AE, uid);
        body.extend_from_slice(&element_bytes(0x61A7, &file_body));
    }
    element_bytes(0x1941_A469, &body)
}
