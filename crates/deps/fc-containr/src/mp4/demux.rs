//! ISO-BMFF demuxer: walks `moov` sample tables once at open and serves
//! packet descriptors lazily, reading payloads on demand.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use crate::mp4::boxes::{BoxIter, be_u16, be_u32, be_u64, find_child};
use crate::{
    AudioInfo, Chapter, ChapterSource, CodecConfig, EditEntry, EditList, Error, FourCc, Language,
    MetadataItem, MetadataKey, MetadataScope, Packet, SampleEntry, TagScope, TagTarget, Timebase,
    Track, TrackKind, VideoInfo,
};

/// Maximum `moov` size read into memory at open (64-bit files with huge
/// sample tables stay well below this in practice).
const MAX_MOOV_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum samples per track accepted from the sample tables.
const MAX_SAMPLES_PER_TRACK: u64 = 64_000_000;
/// Maximum `trak` boxes accepted in one `moov`.
const MAX_TRACKS: usize = 1024;
/// Maximum sample-table entries kept across all tracks of one file, so many
/// small tracks cannot multiply allocations.
const MAX_TABLE_ENTRIES: u64 = 64_000_000;
/// Maximum total chapter-text payload read at open.
const MAX_CHAPTER_TEXT_BYTES: u64 = 16 * 1024 * 1024;

/// Sample sizes from `stsz` (uniform or per-sample list).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SizeTable {
    Uniform(u32),
    List(Vec<u32>),
}

impl SizeTable {
    fn size_at(&self, index: u32) -> u32 {
        match self {
            Self::Uniform(size) => *size,
            Self::List(sizes) => sizes.get(index as usize).copied().unwrap_or(0),
        }
    }
}

/// Compact per-track sample tables plus chunk geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrackSamples {
    pub sizes: SizeTable,
    pub duration_runs: Vec<(u32, u32)>,
    pub ctts_version: u8,
    pub ctts_runs: Vec<(u32, i64)>,
    /// Sync sample numbers (1-based), or `None` when every sample is sync
    /// (no `stss` box).
    pub sync_samples: Option<Vec<u32>>,
    pub chunk_offsets: Vec<u64>,
    pub chunk_sample_counts: Vec<u32>,
    pub sample_count: u32,
}

impl TrackSamples {
    fn empty() -> Self {
        Self {
            sizes: SizeTable::Uniform(0),
            duration_runs: Vec::new(),
            ctts_version: 0,
            ctts_runs: Vec::new(),
            sync_samples: None,
            chunk_offsets: Vec::new(),
            chunk_sample_counts: Vec::new(),
            sample_count: 0,
        }
    }

    fn is_sync(&self, sample_index: u32) -> bool {
        match &self.sync_samples {
            None => true,
            Some(list) => list.binary_search(&(sample_index + 1)).is_ok(),
        }
    }
}

/// Per-track decode-order cursor over one track's sample tables.
#[derive(Debug, Clone)]
pub(crate) struct TrackCursor {
    track_id: u32,
    /// Immutable tables shared with the demuxer; cloning the `Arc` never
    /// duplicates the media-derived vectors.
    samples: Arc<TrackSamples>,
    /// Seconds per tick as an exact fraction `(numerator, denominator)` so
    /// packets from tracks with different timebases can be ordered by real
    /// decode time.
    timebase: (i128, i128),
    /// Index of the next sample to emit (0-based).
    next_index: u32,
    /// Current chunk index (0-based).
    chunk_index: usize,
    /// Samples remaining in the current chunk (including the next one).
    chunk_remaining: u32,
    /// File offset of the next sample.
    next_offset: u64,
    /// DTS of the next sample in track ticks.
    next_dts: i64,
    duration_run: usize,
    duration_remaining: u32,
    current_duration: u64,
    ctts_run: usize,
    ctts_remaining: u32,
    current_ctts: i64,
}

impl TrackCursor {
    fn new(track_id: u32, samples: Arc<TrackSamples>, timebase: Timebase) -> Self {
        let mut cursor = Self {
            track_id,
            samples,
            timebase: (
                i128::from(timebase.num.max(1)),
                i128::from(timebase.den.max(1)),
            ),
            next_index: 0,
            chunk_index: 0,
            chunk_remaining: 0,
            next_offset: 0,
            next_dts: 0,
            duration_run: 0,
            duration_remaining: 0,
            current_duration: 0,
            ctts_run: 0,
            ctts_remaining: 0,
            current_ctts: 0,
        };
        cursor.enter_chunk(0);
        cursor
    }

    fn enter_chunk(&mut self, chunk_index: usize) {
        self.chunk_index = chunk_index;
        self.chunk_remaining = self
            .samples
            .chunk_sample_counts
            .get(chunk_index)
            .copied()
            .unwrap_or(0);
        self.next_offset = self
            .samples
            .chunk_offsets
            .get(chunk_index)
            .copied()
            .unwrap_or(0);
    }

    fn advance_duration_run(&mut self) {
        if self.duration_remaining == 0
            && let Some(&(_, delta)) = self.samples.duration_runs.get(self.duration_run)
        {
            self.current_duration = u64::from(delta);
            self.duration_remaining = self.samples.duration_runs[self.duration_run].0;
            self.duration_run += 1;
        }
    }

    fn advance_ctts_run(&mut self) {
        if self.ctts_remaining == 0
            && let Some(&(_, offset)) = self.samples.ctts_runs.get(self.ctts_run)
        {
            self.current_ctts = offset;
            self.ctts_remaining = self.samples.ctts_runs[self.ctts_run].0;
            self.ctts_run += 1;
        } else if self.samples.ctts_runs.is_empty() {
            self.current_ctts = 0;
        }
    }

    fn next_packet(&mut self) -> Option<Packet> {
        if self.next_index >= self.samples.sample_count {
            return None;
        }
        if self.chunk_remaining == 0 {
            self.enter_chunk(self.chunk_index + 1);
            if self.chunk_remaining == 0 {
                return None;
            }
        }
        self.advance_duration_run();
        self.advance_ctts_run();
        let index = self.next_index;
        let size = self.samples.sizes.size_at(index);
        let duration = self.current_duration;
        let packet = Packet {
            track_id: self.track_id,
            pts: self.next_dts.saturating_add(self.current_ctts),
            dts: Some(self.next_dts),
            duration: (duration > 0).then_some(duration),
            sync: self.samples.is_sync(index),
            discard_padding: None,
            discardable: false,
            data_offset: self.next_offset,
            data_len: u64::from(size),
        };
        self.next_index += 1;
        self.next_offset = self.next_offset.saturating_add(u64::from(size));
        self.next_dts = self
            .next_dts
            .saturating_add(i64::try_from(duration).unwrap_or(0));
        self.chunk_remaining -= 1;
        if self.duration_remaining > 0 {
            self.duration_remaining -= 1;
        }
        if self.ctts_remaining > 0 {
            self.ctts_remaining -= 1;
        }
        Some(packet)
    }
}

/// Heap key of a track's pending packet: the timestamp as an exact rational
/// number of seconds, then file offset, then track slot so equal timestamps
/// keep emission order stable.
#[derive(Debug, Clone, Copy)]
struct MergeKey {
    /// Timestamp numerator in seconds (`dts * timebase.num`).
    ticks: i128,
    /// Timestamp denominator (`timebase.den`, always positive).
    scale: i128,
    offset: u64,
    index: usize,
}

impl MergeKey {
    fn new(packet: &Packet, index: usize, timebase: (i128, i128)) -> Self {
        let timestamp = i128::from(packet.dts.unwrap_or(packet.pts));
        Self {
            // MP4 timebases are `1/timescale`, so `ticks * other.scale` stays
            // far below `i128::MAX` (i64 timestamps times a u32 timescale).
            ticks: timestamp.saturating_mul(timebase.0),
            scale: timebase.1,
            offset: packet.data_offset,
            index,
        }
    }
}

impl Ord for MergeKey {
    fn cmp(&self, other: &Self) -> Ordering {
        // Compare `ticks / scale` without dividing by cross-multiplying;
        // both scales are positive.
        (self.ticks * other.scale)
            .cmp(&(other.ticks * self.scale))
            .then(self.offset.cmp(&other.offset))
            .then(self.index.cmp(&other.index))
    }
}

impl PartialOrd for MergeKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for MergeKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for MergeKey {}

/// Lazy merged packet iterator over all tracks in decode order.
pub struct PacketsIter {
    cursors: Vec<TrackCursor>,
    peeked: Vec<Option<Packet>>,
    /// Min-heap (`Reverse`) holding one key per track that still has samples.
    /// Track count is capped by `MAX_TRACKS`, so this stays small.
    pending: BinaryHeap<Reverse<MergeKey>>,
}

impl Iterator for PacketsIter {
    type Item = Result<Packet, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let Reverse(key) = self.pending.pop()?;
        let index = key.index;
        let packet = self.peeked[index].take()?;
        self.peeked[index] = self.cursors[index].next_packet();
        if let Some(next) = self.peeked[index].as_ref() {
            let timebase = self.cursors[index].timebase;
            self.pending
                .push(Reverse(MergeKey::new(next, index, timebase)));
        }
        Some(Ok(packet))
    }
}

/// Per-track packet iterator in decode order.
pub struct TrackPacketsIter {
    cursor: Option<TrackCursor>,
}

impl Iterator for TrackPacketsIter {
    type Item = Result<Packet, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.cursor.as_mut()?.next_packet().map(Ok)
    }
}

/// ISO-BMFF demuxer over a seekable reader.
pub struct Demuxer<R: Read + Seek> {
    reader: R,
    tracks: Vec<Track>,
    samples: Vec<Arc<TrackSamples>>,
    chapters: Vec<Chapter>,
    metadata: Vec<MetadataItem>,
    movie_timescale: u32,
}

impl<R: Read + Seek> Demuxer<R> {
    /// Opens a demuxer, parsing `ftyp`/`moov` header and sample tables.
    ///
    /// # Errors
    /// Returns an error when the file has no readable `moov`, the sample
    /// tables are inconsistent, or reading the header fails.
    pub fn open(mut reader: R) -> Result<Self, Error> {
        let file_len = crate::util::reader_len(&mut reader)?;
        let (moov_offset, moov_size) = scan_top_level(&mut reader, file_len)?;
        let moov = crate::util::read_at_vec(&mut reader, moov_offset, moov_size, MAX_MOOV_BYTES)
            .map_err(|err| match err {
                Error::Io(io) => Error::Io(io),
                Error::Invalid(reason) => Error::Invalid(reason),
            })?;
        // `read_at_vec` read from the box body start (after its header);
        // `moov_size` here is the body length returned by the scanner.
        let mut demuxer = Self {
            reader,
            tracks: Vec::new(),
            samples: Vec::new(),
            chapters: Vec::new(),
            metadata: Vec::new(),
            movie_timescale: 0,
        };
        demuxer.parse_moov(&moov)?;
        Ok(demuxer)
    }

    /// Returns all demuxed tracks (chapter text tracks included, flagged
    /// with `chapter_track`).
    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Returns file-level chapters (chapter tracks and `chpl`, merged).
    #[must_use]
    pub fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }

    /// Returns file-level metadata items (`meta`/`udta`).
    #[must_use]
    pub fn metadata(&self) -> &[MetadataItem] {
        &self.metadata
    }

    /// Returns the movie timescale from `mvhd` (0 when absent).
    #[must_use]
    pub const fn movie_timescale(&self) -> u32 {
        self.movie_timescale
    }

    /// Returns a lazy iterator over every packet in decode order
    /// (interleaved across tracks by DTS, then file offset).
    #[must_use]
    pub fn packets(&self) -> PacketsIter {
        // The cursors share the parsed tables through `Arc`, so creating the
        // iterator never duplicates media-derived vectors.
        let mut cursors: Vec<TrackCursor> = self
            .tracks
            .iter()
            .zip(&self.samples)
            .map(|(track, samples)| TrackCursor::new(track.id, Arc::clone(samples), track.timebase))
            .collect();
        let mut peeked = Vec::with_capacity(cursors.len());
        for cursor in &mut cursors {
            peeked.push(cursor.next_packet());
        }
        let mut pending = BinaryHeap::with_capacity(cursors.len());
        for (index, packet) in peeked.iter().enumerate() {
            if let Some(packet) = packet {
                pending.push(Reverse(MergeKey::new(
                    packet,
                    index,
                    cursors[index].timebase,
                )));
            }
        }
        PacketsIter {
            cursors,
            peeked,
            pending,
        }
    }

    /// Returns packets of one track in decode order.
    ///
    /// # Errors
    /// Returns an error when `track_id` is not a demuxed track.
    pub fn track_packets(&self, track_id: u32) -> Result<TrackPacketsIter, Error> {
        let position = self
            .tracks
            .iter()
            .position(|track| track.id == track_id)
            .ok_or_else(|| Error::invalid(format!("unknown track {track_id}")))?;
        Ok(TrackPacketsIter {
            cursor: Some(TrackCursor::new(
                track_id,
                Arc::clone(&self.samples[position]),
                self.tracks[position].timebase,
            )),
        })
    }

    /// Reads `packet`'s payload into `buf`, replacing its previous contents.
    ///
    /// # Errors
    /// Returns an I/O error when the payload cannot be read, or an
    /// invalid-data error when it exceeds the packet cap.
    pub fn read_packet_into(&mut self, packet: &Packet, buf: &mut Vec<u8>) -> Result<(), Error> {
        crate::util::read_at_into(&mut self.reader, packet.data_offset, packet.data_len, buf)
    }

    fn parse_moov(&mut self, moov_body: &[u8]) -> Result<(), Error> {
        let mut pending_chpl: Vec<ChplEntry> = Vec::new();
        let mut table_budget = MAX_TABLE_ENTRIES;
        for entry in BoxIter::new(moov_body) {
            match &entry.kind {
                b"mvhd" => {
                    self.movie_timescale = parse_mvhd_timescale(entry.body);
                }
                b"trak" => {
                    if self.tracks.len() >= MAX_TRACKS {
                        return Err(Error::invalid("track count exceeds the cap"));
                    }
                    let (track, samples) = parse_trak(entry.body, &mut table_budget)?;
                    self.tracks.push(track);
                    self.samples.push(Arc::new(samples));
                }
                b"meta" => {
                    self.metadata.extend(parse_meta(entry.body));
                }
                b"udta" => {
                    let (mut items, chpl) = parse_udta(entry.body);
                    self.metadata.append(&mut items);
                    pending_chpl.extend(chpl);
                }
                _ => {}
            }
        }
        if self.movie_timescale == 0 {
            self.movie_timescale = 1000;
        }
        for track in &mut self.tracks {
            if !track.edit_list.entries.is_empty() {
                track.edit_list.movie_timescale = self.movie_timescale;
            }
        }
        for (start, duration, title, timescale) in pending_chpl {
            self.chapters.push(Chapter {
                start,
                duration,
                timescale: if timescale == 0 {
                    self.movie_timescale
                } else {
                    timescale
                },
                title,
                source: ChapterSource::Chpl,
            });
        }
        // A chapter track is the target of another track's `tref/chap`
        // reference (QuickTime/ISO-BMFF), not merely any text subtitle track.
        // Sort + dedup once and binary-search instead of rescanning the
        // reference list for every track.
        let mut chapter_ids: Vec<u32> = self
            .tracks
            .iter()
            .flat_map(|track| {
                track
                    .references
                    .iter()
                    .filter(|(kind, _)| *kind == FourCc(*b"chap"))
                    .map(|(_, id)| *id)
            })
            .collect();
        chapter_ids.sort_unstable();
        chapter_ids.dedup();
        for track in &mut self.tracks {
            track.chapter_track =
                track.kind == TrackKind::Subtitle && chapter_ids.binary_search(&track.id).is_ok();
        }
        self.collect_chapter_track_titles()?;
        Ok(())
    }

    fn collect_chapter_track_titles(&mut self) -> Result<(), Error> {
        let mut total_text: u64 = 0;
        let mut new_chapters: Vec<Chapter> = Vec::new();
        for (index, track) in self.tracks.iter().enumerate() {
            if !track.chapter_track {
                continue;
            }
            let mut cursor =
                TrackCursor::new(track.id, Arc::clone(&self.samples[index]), track.timebase);
            while let Some(packet) = cursor.next_packet() {
                total_text = total_text.saturating_add(packet.data_len);
                if total_text > MAX_CHAPTER_TEXT_BYTES {
                    return Err(Error::invalid("chapter text exceeds the size cap"));
                }
                let mut buf = Vec::new();
                crate::util::read_at_into(
                    &mut self.reader,
                    packet.data_offset,
                    packet.data_len,
                    &mut buf,
                )?;
                if let Some(title) = chapter_text_title(&buf) {
                    new_chapters.push(Chapter {
                        start: u64::try_from(packet.pts).unwrap_or(0),
                        duration: packet.duration,
                        timescale: track.timebase.den.max(1),
                        title,
                        source: ChapterSource::TextTrack,
                    });
                }
            }
        }
        self.chapters.extend(new_chapters);
        Ok(())
    }
}

/// Scans top-level boxes for `moov`, returning its body offset and length.
fn scan_top_level<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<(u64, u64), Error> {
    let mut offset = 0_u64;
    while offset.checked_add(8).is_some_and(|end| end <= file_len) {
        let mut header = [0_u8; 16];
        reader.seek(SeekFrom::Start(offset))?;
        let first = read_up_to(reader, &mut header[..8])?;
        if first < 8 {
            break;
        }
        let size32 = u32::from_be_bytes(header[..4].try_into().unwrap_or([0; 4]));
        let kind: [u8; 4] = header[4..8].try_into().unwrap_or([0; 4]);
        let (total, header_len) = if size32 == 1 {
            let rest = read_up_to(reader, &mut header[8..16])?;
            if rest < 8 {
                return Err(Error::invalid("truncated 64-bit box header"));
            }
            (
                u64::from_be_bytes(header[8..16].try_into().unwrap_or([0; 8])),
                16_u64,
            )
        } else if size32 == 0 {
            (file_len - offset, 8_u64)
        } else {
            (u64::from(size32), 8_u64)
        };
        if total < header_len {
            return Err(Error::invalid("box size smaller than its header"));
        }
        if kind == *b"moov" {
            let body_offset = offset
                .checked_add(header_len)
                .ok_or_else(|| Error::invalid("moov box offset overflow"))?;
            let body_len = total
                .checked_sub(header_len)
                .ok_or_else(|| Error::invalid("moov box size underflow"))?;
            // Reject an impossible declared extent before `open()` allocates
            // the body buffer from untrusted size fields.
            let end = body_offset
                .checked_add(body_len)
                .ok_or_else(|| Error::invalid("moov box end overflow"))?;
            if end > file_len {
                return Err(Error::invalid("moov box extends past the end of the file"));
            }
            return Ok((body_offset, body_len));
        }
        let next = offset
            .checked_add(total)
            .ok_or_else(|| Error::invalid("top-level box offset overflow"))?;
        if next <= offset {
            return Err(Error::invalid("top-level box does not advance"));
        }
        offset = next;
    }
    Err(Error::invalid("no moov box found"))
}

fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, Error> {
    let mut filled = 0_usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(Error::Io(err)),
        }
    }
    Ok(filled)
}

fn parse_mvhd_timescale(body: &[u8]) -> u32 {
    let version = body.first().copied().unwrap_or(0);
    let offset = if version == 1 { 20 } else { 12 };
    be_u32(body, offset).unwrap_or(0)
}

#[allow(
    clippy::too_many_lines,
    reason = "one trak walk collects header, edit, sample-entry and table facts in a single pass"
)]
fn parse_trak(body: &[u8], table_budget: &mut u64) -> Result<(Track, TrackSamples), Error> {
    let mut track_id = 0_u32;
    let mut display_width = 0_u32;
    let mut display_height = 0_u32;
    let mut matrix = [0_i32; 9];
    let mut edit_list = EditList::default();
    let mut references: Vec<(FourCc, u32)> = Vec::new();
    let mut metadata: Vec<MetadataItem> = Vec::new();
    let mut timescale = 0_u32;
    let mut duration: Option<u64> = None;
    let mut language = Language::Undetermined;
    let mut handler: Option<FourCc> = None;
    let mut samples = TrackSamples::empty();

    for entry in BoxIter::new(body) {
        match &entry.kind {
            b"tkhd" => {
                parse_tkhd(
                    entry.body,
                    &mut track_id,
                    &mut matrix,
                    &mut display_width,
                    &mut display_height,
                );
            }
            b"edts" => {
                if let Some(elst) = find_child(entry.body, *b"elst") {
                    edit_list = parse_elst(elst, table_budget)?;
                }
            }
            b"tref" => {
                for reference in BoxIter::new(entry.body) {
                    let mut offset = 0_usize;
                    while offset + 4 <= reference.body.len() {
                        if let Some(id) = be_u32(reference.body, offset) {
                            charge_table_budget(table_budget, 1)?;
                            references
                                .try_reserve(1)
                                .map_err(|_| Error::invalid("track reference allocation failed"))?;
                            references.push((FourCc(reference.kind), id));
                        }
                        offset += 4;
                    }
                }
            }
            b"udta" => {
                let (mut items, _chpl) = parse_udta(entry.body);
                metadata.append(&mut items);
            }
            b"mdia" => {
                for mdia_entry in BoxIter::new(entry.body) {
                    match &mdia_entry.kind {
                        b"mdhd" => {
                            let (scale, dur, lang) = parse_mdhd(mdia_entry.body);
                            timescale = scale;
                            duration = Some(dur).filter(|&value| value > 0).or(duration);
                            language = lang;
                        }
                        b"hdlr" => {
                            if let Some(raw) = mdia_entry.body.get(8..12) {
                                handler = Some(FourCc(raw.try_into().unwrap_or([0; 4])));
                            }
                        }
                        b"minf" => {
                            if let Some(stbl) = find_child(mdia_entry.body, *b"stbl") {
                                samples = parse_stbl(stbl, table_budget)?;
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if timescale == 0 {
        timescale = 1;
    }
    if track_id == 0 {
        track_id = 1;
    }
    let (kind, sample_entries) = parse_sample_entries_and_kind(body, handler, &samples)?;
    // Per-track metadata targets this track by ID.
    for item in &mut metadata {
        if let MetadataScope::Tag(scope) = &mut item.scope
            && scope.target == TagTarget::Segment
        {
            scope.target = TagTarget::Track(u64::from(track_id));
        }
    }
    let sample_count = usize::try_from(samples.sample_count).unwrap_or(usize::MAX);
    Ok((
        Track {
            id: track_id,
            kind,
            handler,
            timebase: Timebase::from_timescale(timescale),
            duration,
            language,
            matrix,
            display_width,
            display_height,
            sample_entries,
            edit_list,
            references,
            chapter_track: false,
            metadata,
            sample_count,
            matroska: None,
        },
        samples,
    ))
}

#[allow(clippy::too_many_arguments)]
fn parse_tkhd(
    body: &[u8],
    track_id: &mut u32,
    matrix: &mut [i32; 9],
    display_width: &mut u32,
    display_height: &mut u32,
) {
    let version = body.first().copied().unwrap_or(0);
    let (id_offset, _duration_offset, matrix_offset) = if version == 1 {
        (20_usize, 28_usize, 52_usize)
    } else {
        (12_usize, 20_usize, 40_usize)
    };
    if let Some(value) = be_u32(body, id_offset) {
        *track_id = value;
    }
    for (index, slot) in matrix.iter_mut().enumerate() {
        if let Some(value) = be_u32(body, matrix_offset + index * 4) {
            *slot = value.cast_signed();
        }
    }
    let after_matrix = matrix_offset + 36;
    if let Some(value) = be_u32(body, after_matrix) {
        *display_width = value;
    }
    if let Some(value) = be_u32(body, after_matrix + 4) {
        *display_height = value;
    }
}

fn parse_elst(body: &[u8], table_budget: &mut u64) -> Result<EditList, Error> {
    let version = body.first().copied().unwrap_or(0);
    let count = be_u32(body, 4).unwrap_or(0);
    let entry_size = if version == 1 { 20 } else { 12 };
    if u64::from(count) > 1_000_000 {
        return Err(Error::invalid("edit list entry count exceeds the cap"));
    }
    if !table_fits(body, 8, count, entry_size) {
        return Err(Error::invalid("edit list entries exceed the box payload"));
    }
    charge_table_budget(table_budget, count)?;
    let count = count as usize;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| Error::invalid("edit list allocation failed"))?;
    let mut offset = 8_usize;
    for _ in 0..count {
        let (segment_duration, media_time, rate_int, rate_frac, advance) = if version == 1 {
            (
                be_u64(body, offset).unwrap_or(0),
                be_u64(body, offset + 8).unwrap_or(0).cast_signed(),
                be_u16(body, offset + 16).unwrap_or(0),
                be_u16(body, offset + 18).unwrap_or(0),
                20_usize,
            )
        } else {
            (
                u64::from(be_u32(body, offset).unwrap_or(0)),
                i64::from(be_u32(body, offset + 4).unwrap_or(0).cast_signed()),
                be_u16(body, offset + 8).unwrap_or(0),
                be_u16(body, offset + 10).unwrap_or(0),
                12_usize,
            )
        };
        let Some(next) = offset.checked_add(advance) else {
            break;
        };
        if next > body.len() {
            break;
        }
        entries.push(EditEntry {
            segment_duration,
            media_time,
            // `media_rate` is 16.16 fixed point: the integer half is signed,
            // the fractional half is an unsigned fraction of 2^16.
            media_rate: (i32::from(rate_int.cast_signed()) << 16) | i32::from(rate_frac),
        });
        offset = next;
    }
    Ok(EditList {
        movie_timescale: 0,
        entries,
    })
}

fn parse_mdhd(body: &[u8]) -> (u32, u64, Language) {
    let version = body.first().copied().unwrap_or(0);
    let (timescale, duration, language) = if version == 1 {
        (
            be_u32(body, 20).unwrap_or(0),
            be_u64(body, 24).unwrap_or(0),
            be_u16(body, 32).unwrap_or(0),
        )
    } else {
        (
            be_u32(body, 12).unwrap_or(0),
            u64::from(be_u32(body, 16).unwrap_or(0)),
            be_u16(body, 20).unwrap_or(0),
        )
    };
    (timescale, duration, decode_language(language))
}

/// Decodes an `mdhd` language field by value: `>= 0x400` (except the
/// `0x7fff` unset marker) is a packed ISO 639-2 code, smaller values are
/// legacy Macintosh language codes (0 = English).
fn decode_language(code: u16) -> Language {
    if code >= 0x400 && code != 0x7fff {
        Language::from_packed_iso639(code)
    } else {
        Language::from_macintosh(code)
    }
}

fn kind_from_handler(handler: Option<FourCc>) -> TrackKind {
    let Some(fourcc) = handler.map(|fourcc| fourcc.0) else {
        return TrackKind::Other;
    };
    if fourcc == *b"vide" || fourcc == *b"pict" {
        TrackKind::Video
    } else if fourcc == *b"soun" {
        TrackKind::Audio
    } else if fourcc == *b"text" || fourcc == *b"sbtl" {
        TrackKind::Subtitle
    } else if fourcc == *b"hint" || fourcc == *b"meta" || fourcc == *b"data" {
        TrackKind::Data
    } else {
        TrackKind::Other
    }
}

fn parse_sample_entries_and_kind(
    trak_body: &[u8],
    handler: Option<FourCc>,
    _samples: &TrackSamples,
) -> Result<(TrackKind, Vec<SampleEntry>), Error> {
    let mdia =
        find_child(trak_body, *b"mdia").ok_or_else(|| Error::invalid("track has no mdia box"))?;
    let minf = find_child(mdia, *b"minf").ok_or_else(|| Error::invalid("track has no minf box"))?;
    let stbl = find_child(minf, *b"stbl").ok_or_else(|| Error::invalid("track has no stbl box"))?;
    let stsd = find_child(stbl, *b"stsd")
        .ok_or_else(|| Error::invalid("track sample table has no stsd"))?;
    let count = be_u32(stsd, 4).unwrap_or(0);
    if count > 1024 {
        return Err(Error::invalid("sample entry count exceeds the cap"));
    }
    let header = 8_usize;
    let mut entries = Vec::new();
    let mut rest = stsd.get(header..).unwrap_or(&[]);
    for _ in 0..count {
        let Some(box_ref) = BoxIter::new(rest).next() else {
            break;
        };
        let consumed = usize::try_from(box_ref.total_size).unwrap_or(0);
        entries.push(parse_sample_entry(box_ref.kind, box_ref.body, handler));
        rest = rest.get(consumed..).unwrap_or(&[]);
        if consumed == 0 {
            break;
        }
    }
    let kind = kind_from_handler(handler);
    Ok((kind, entries))
}

/// Parses one `stsd` child. `body` excludes the size/type header; the raw
/// entry stored on [`SampleEntry`] re-adds a canonical header.
fn parse_sample_entry(kind: [u8; 4], body: &[u8], handler: Option<FourCc>) -> SampleEntry {
    // Rebuild raw bytes: 32-bit size + type + body (large entries keep a
    // 64-bit form via the boxes helper).
    let raw = crate::mp4::boxes::box_bytes(&kind, body);
    let data_reference_index = be_u16(body, 6).unwrap_or(1);
    let fourcc = FourCc(kind);
    let handler_kind = kind_from_handler(handler);
    let visual_fourccs: &[&[u8; 4]] = &[
        b"avc1", b"avc3", b"hvc1", b"hev1", b"av01", b"vp09", b"jpeg", b"png ", b"mp4v",
    ];
    let audio_fourccs: &[&[u8; 4]] = &[
        b"mp4a", b"Opus", b"fLaC", b"alac", b"sowt", b"twos", b"lpcm", b"fl32", b".mp3", b"enca",
    ];
    let is_visual = visual_fourccs.contains(&&kind) || handler_kind == TrackKind::Video;
    let is_audio = audio_fourccs.contains(&&kind) || handler_kind == TrackKind::Audio;
    let video = if is_visual && body.len() >= 28 {
        Some(VideoInfo {
            width: be_u16(body, 24).unwrap_or(0),
            height: be_u16(body, 26).unwrap_or(0),
        })
    } else {
        None
    };
    let audio = if is_audio {
        parse_audio_info(&raw)
    } else {
        None
    };
    let codec_config = parse_codec_config(&raw, kind, is_visual, is_audio);
    SampleEntry {
        fourcc,
        raw,
        data_reference_index,
        codec_config,
        video,
        audio,
    }
}

/// Audio facts from a raw audio sample entry (offsets include the 8-byte
/// box header). Handles `QuickTime` v2 (`lpcm`) and v0/v1 layouts.
fn parse_audio_info(raw: &[u8]) -> Option<AudioInfo> {
    let version = be_u16(raw, 16)?;
    if version == 2 && raw.len() >= 72 {
        let channels = be_u32(raw, 48).and_then(|value| u16::try_from(value).ok())?;
        let rate_bits = be_u64(raw, 40)?;
        let sample_rate = f64::from_bits(rate_bits);
        let sample_rate = if sample_rate.is_finite()
            && sample_rate.to_bits() == sample_rate.trunc().to_bits()
            && sample_rate >= 0.0
            && sample_rate <= f64::from(u32::MAX)
        {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let rate = sample_rate as u32;
            rate
        } else {
            0
        };
        let sample_size = be_u32(raw, 56).and_then(|value| u16::try_from(value).ok())?;
        return Some(AudioInfo {
            channels,
            sample_size,
            sample_rate,
        });
    }
    if raw.len() < 36 {
        return None;
    }
    Some(AudioInfo {
        channels: be_u16(raw, 24)?,
        sample_size: be_u16(raw, 26)?,
        sample_rate: be_u32(raw, 32)? >> 16,
    })
}

fn child_body_in_raw(raw: &[u8], start: usize, kind: [u8; 4]) -> Option<&[u8]> {
    find_child(raw.get(start..)?, kind)
}

fn parse_codec_config(
    raw: &[u8],
    kind: [u8; 4],
    is_visual: bool,
    is_audio: bool,
) -> Option<CodecConfig> {
    if is_visual {
        let start = 86_usize.min(raw.len());
        return match &kind {
            b"avc1" | b"avc3" => {
                child_body_in_raw(raw, start, *b"avcC").map(|body| CodecConfig::AvcC(body.to_vec()))
            }
            b"hvc1" | b"hev1" => {
                child_body_in_raw(raw, start, *b"hvcC").map(|body| CodecConfig::HvcC(body.to_vec()))
            }
            b"av01" => {
                child_body_in_raw(raw, start, *b"av1C").map(|body| CodecConfig::Av1C(body.to_vec()))
            }
            b"vp09" => {
                child_body_in_raw(raw, start, *b"vpcC").map(|body| CodecConfig::VpcC(body.to_vec()))
            }
            _ => None,
        };
    }
    if !is_audio {
        return None;
    }
    let version = be_u16(raw, 16).unwrap_or(0);
    let start = 8_usize
        + match version {
            1 => 44_usize,
            2 => 64_usize,
            _ => 28_usize,
        };
    let search = |needle: [u8; 4]| -> Option<&[u8]> {
        child_body_in_raw(raw, start, needle).or_else(|| {
            let wave = child_body_in_raw(raw, start, *b"wave")?;
            find_child(wave, needle)
        })
    };
    match &kind {
        b"mp4a" => search(*b"esds").map(|body| CodecConfig::Esds(body.to_vec())),
        b"Opus" => search(*b"dOps").map(|body| CodecConfig::Dops(body.to_vec())),
        b"alac" => {
            let body = search(*b"alac")?;
            let take = body.len().min(24 + 36);
            Some(CodecConfig::Alac(body[..take].to_vec()))
        }
        _ => None,
    }
}

/// Returns true when `count` entries of `entry_size` bytes each fit after the
/// `header`-byte fixed prefix of a box body (checked arithmetic).
fn table_fits(body: &[u8], header: usize, count: u32, entry_size: usize) -> bool {
    usize::try_from(count)
        .ok()
        .and_then(|count| count.checked_mul(entry_size))
        .and_then(|bytes| bytes.checked_add(header))
        .is_some_and(|end| end <= body.len())
}

/// Charges `entries` against the file-wide sample-table budget.
fn charge_table_budget(budget: &mut u64, entries: u32) -> Result<(), Error> {
    *budget = budget
        .checked_sub(u64::from(entries))
        .ok_or_else(|| Error::invalid("sample table entry budget exceeded"))?;
    Ok(())
}

fn parse_stbl(body: &[u8], table_budget: &mut u64) -> Result<TrackSamples, Error> {
    let mut samples = TrackSamples::empty();
    let mut stsc_runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut saw_ctts = false;
    for entry in BoxIter::new(body) {
        match &entry.kind {
            b"stsz" => parse_stsz(entry.body, &mut samples, table_budget)?,
            b"stts" => samples.duration_runs = parse_runs_u32(entry.body, table_budget)?,
            b"ctts" => {
                saw_ctts = true;
                samples.ctts_version = entry.body.first().copied().unwrap_or(0);
                samples.ctts_runs =
                    parse_ctts_runs(entry.body, samples.ctts_version, table_budget)?;
            }
            b"stss" => parse_stss(entry.body, &mut samples, table_budget)?,
            b"stsc" => parse_stsc(entry.body, &mut stsc_runs, table_budget)?,
            b"stco" => {
                samples.chunk_offsets = parse_chunk_offsets(entry.body, false, table_budget)?;
            }
            b"co64" => {
                samples.chunk_offsets = parse_chunk_offsets(entry.body, true, table_budget)?;
            }
            _ => {}
        }
    }
    samples.chunk_sample_counts = chunk_counts(&samples, &stsc_runs)?;
    // A short timing table would make the cursor repeat its last run and
    // fabricate sample durations/offsets, so require full coverage.
    let declared = u64::from(samples.sample_count);
    let duration_samples = samples
        .duration_runs
        .iter()
        .fold(0_u64, |total, &(count, _)| {
            total.saturating_add(u64::from(count))
        });
    // An empty `stts` for a non-empty track is just as wrong as a short one.
    if duration_samples != declared {
        return Err(Error::invalid(
            "sample duration runs do not cover every sample",
        ));
    }
    let composition_samples = samples.ctts_runs.iter().fold(0_u64, |total, &(count, _)| {
        total.saturating_add(u64::from(count))
    });
    // Distinguish an absent `ctts` from a present-but-empty one.
    if saw_ctts && composition_samples != declared {
        return Err(Error::invalid(
            "composition offset runs do not cover every sample",
        ));
    }
    Ok(samples)
}

/// Parses a `stsz` sample-size table into `samples`.
fn parse_stsz(
    body: &[u8],
    samples: &mut TrackSamples,
    table_budget: &mut u64,
) -> Result<(), Error> {
    let sample_size = be_u32(body, 4).unwrap_or(0);
    let count = be_u32(body, 8).unwrap_or(0);
    if u64::from(count) > MAX_SAMPLES_PER_TRACK {
        return Err(Error::invalid("sample count exceeds the cap"));
    }
    // 12-byte header (version/flags, sample_size, count), then either a
    // per-sample size list or no entry bytes at all.
    let entry_size = if sample_size == 0 { 4 } else { 0 };
    if !table_fits(body, 12, count, entry_size) {
        return Err(Error::invalid("sample size table exceeds the box payload"));
    }
    charge_table_budget(table_budget, count)?;
    samples.sample_count = count;
    if sample_size != 0 {
        samples.sizes = SizeTable::Uniform(sample_size);
        return Ok(());
    }
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(usize::try_from(count).unwrap_or(0))
        .map_err(|_| Error::invalid("sample size table allocation failed"))?;
    let mut offset = 12_usize;
    for _ in 0..count {
        sizes.push(be_u32(body, offset).unwrap_or(0));
        offset += 4;
    }
    samples.sizes = SizeTable::List(sizes);
    Ok(())
}

/// Parses a `stss` sync-sample table into `samples`.
fn parse_stss(
    body: &[u8],
    samples: &mut TrackSamples,
    table_budget: &mut u64,
) -> Result<(), Error> {
    let count = be_u32(body, 4).unwrap_or(0);
    if u64::from(count) > 1_000_000 {
        return Err(Error::invalid("sync sample count exceeds the cap"));
    }
    if !table_fits(body, 8, count, 4) {
        return Err(Error::invalid("sync sample table exceeds the box payload"));
    }
    charge_table_budget(table_budget, count)?;
    let count = count as usize;
    let mut list = Vec::new();
    list.try_reserve_exact(count)
        .map_err(|_| Error::invalid("sync sample table allocation failed"))?;
    let mut offset = 8_usize;
    for _ in 0..count {
        list.push(be_u32(body, offset).unwrap_or(0));
        offset += 4;
    }
    samples.sync_samples = Some(list);
    Ok(())
}

/// Parses a `stsc` sample-to-chunk table into `runs`.
fn parse_stsc(
    body: &[u8],
    runs: &mut Vec<(u32, u32, u32)>,
    table_budget: &mut u64,
) -> Result<(), Error> {
    let count = be_u32(body, 4).unwrap_or(0);
    if u64::from(count) > 4_000_000 {
        return Err(Error::invalid("sample-to-chunk run count exceeds the cap"));
    }
    if !table_fits(body, 8, count, 12) {
        return Err(Error::invalid(
            "sample-to-chunk table exceeds the box payload",
        ));
    }
    charge_table_budget(table_budget, count)?;
    runs.try_reserve_exact(count as usize)
        .map_err(|_| Error::invalid("sample-to-chunk table allocation failed"))?;
    let mut offset = 8_usize;
    for _ in 0..count {
        let Some(end) = offset.checked_add(12) else {
            break;
        };
        if end > body.len() {
            break;
        }
        let first = be_u32(body, offset).unwrap_or(0);
        let per_chunk = be_u32(body, offset + 4).unwrap_or(0);
        let desc = be_u32(body, offset + 8).unwrap_or(0);
        runs.push((first, per_chunk, desc));
        offset = end;
    }
    Ok(())
}

/// Parses a `stco` (32-bit) or `co64` (64-bit) chunk-offset table.
fn parse_chunk_offsets(body: &[u8], wide: bool, table_budget: &mut u64) -> Result<Vec<u64>, Error> {
    let count = be_u32(body, 4).unwrap_or(0);
    if u64::from(count) > 10_000_000 {
        return Err(Error::invalid("chunk count exceeds the cap"));
    }
    let entry_size = if wide { 8 } else { 4 };
    if !table_fits(body, 8, count, entry_size) {
        return Err(Error::invalid("chunk offset table exceeds the box payload"));
    }
    charge_table_budget(table_budget, count)?;
    let count = count as usize;
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(count)
        .map_err(|_| Error::invalid("chunk offset table allocation failed"))?;
    let mut offset = 8_usize;
    for _ in 0..count {
        let value = if wide {
            be_u64(body, offset).unwrap_or(0)
        } else {
            u64::from(be_u32(body, offset).unwrap_or(0))
        };
        offsets.push(value);
        offset = offset.saturating_add(entry_size);
    }
    Ok(offsets)
}

fn parse_runs_u32(body: &[u8], table_budget: &mut u64) -> Result<Vec<(u32, u32)>, Error> {
    let count = be_u32(body, 4).unwrap_or(0);
    if u64::from(count) > 4_000_000 {
        return Err(Error::invalid("sample table run count exceeds the cap"));
    }
    if !table_fits(body, 8, count, 8) {
        return Err(Error::invalid("sample table runs exceed the box payload"));
    }
    charge_table_budget(table_budget, count)?;
    let count = count as usize;
    let mut runs = Vec::new();
    runs.try_reserve_exact(count)
        .map_err(|_| Error::invalid("sample table allocation failed"))?;
    let mut offset = 8_usize;
    for _ in 0..count {
        let run_count = be_u32(body, offset).unwrap_or(0);
        if run_count == 0 {
            // A zero-count run would still be applied once by the cursor.
            return Err(Error::invalid("sample duration run has zero samples"));
        }
        runs.push((run_count, be_u32(body, offset + 4).unwrap_or(0)));
        offset += 8;
    }
    Ok(runs)
}

fn parse_ctts_runs(
    body: &[u8],
    version: u8,
    table_budget: &mut u64,
) -> Result<Vec<(u32, i64)>, Error> {
    let count = be_u32(body, 4).unwrap_or(0);
    if u64::from(count) > 4_000_000 {
        return Err(Error::invalid(
            "composition offset run count exceeds the cap",
        ));
    }
    if !table_fits(body, 8, count, 8) {
        return Err(Error::invalid(
            "composition offset runs exceed the box payload",
        ));
    }
    charge_table_budget(table_budget, count)?;
    let count = count as usize;
    let mut runs = Vec::new();
    runs.try_reserve_exact(count)
        .map_err(|_| Error::invalid("composition offset table allocation failed"))?;
    let mut offset = 8_usize;
    for _ in 0..count {
        let run_count = be_u32(body, offset).unwrap_or(0);
        if run_count == 0 {
            // A zero-count run would still be applied once by the cursor.
            return Err(Error::invalid("composition offset run has zero samples"));
        }
        let raw = be_u32(body, offset + 4).unwrap_or(0);
        let value = if version == 1 {
            i64::from(raw.cast_signed())
        } else {
            i64::from(raw)
        };
        runs.push((run_count, value));
        offset += 8;
    }
    Ok(runs)
}

/// Computes samples per chunk from `stsc` runs, validating the tables
/// against the declared sample/chunk counts.
fn chunk_counts(samples: &TrackSamples, stsc_runs: &[(u32, u32, u32)]) -> Result<Vec<u32>, Error> {
    let mut counts = Vec::new();
    if samples.sample_count == 0 {
        return Ok(counts);
    }
    if samples.chunk_offsets.is_empty() {
        return Err(Error::invalid(
            "sample table declares samples but no chunks",
        ));
    }
    counts
        .try_reserve_exact(samples.chunk_offsets.len())
        .map_err(|_| Error::invalid("chunk table allocation failed"))?;
    let mut remaining = u64::from(samples.sample_count);
    let mut run_index = 0_usize;
    for (chunk_index, _offset) in samples.chunk_offsets.iter().enumerate() {
        if remaining == 0 {
            break;
        }
        let chunk_number = u32::try_from(chunk_index + 1).unwrap_or(u32::MAX);
        while run_index + 1 < stsc_runs.len()
            && stsc_runs
                .get(run_index + 1)
                .is_some_and(|run| run.0 <= chunk_number)
        {
            run_index += 1;
        }
        let (per_chunk, description_index) = stsc_runs
            .get(run_index)
            .map_or((0, 1), |run| (run.1, run.2));
        let take = u64::from(per_chunk).min(remaining);
        // The packet API cannot carry a sample-description index, so a chunk
        // selecting any entry but the first would silently decode with the
        // wrong codec configuration. Reject it instead.
        if take > 0 && description_index != 1 {
            return Err(Error::invalid(
                "sample-to-chunk selects a sample description other than the first",
            ));
        }
        counts.push(u32::try_from(take).unwrap_or(u32::MAX));
        remaining -= take;
        if per_chunk == 0 {
            return Err(Error::invalid(
                "sample-to-chunk table declares zero samples per chunk",
            ));
        }
    }
    if remaining > 0 {
        return Err(Error::invalid(
            "chunk table ends before the declared samples",
        ));
    }
    Ok(counts)
}

/// One `chpl` chapter: start, optional duration, title and start timescale.
type ChplEntry = (u64, Option<u64>, String, u32);

fn parse_udta(body: &[u8]) -> (Vec<MetadataItem>, Vec<ChplEntry>) {
    let mut items = Vec::new();
    let mut chpl = Vec::new();
    for entry in BoxIter::new(body) {
        match &entry.kind {
            b"meta" => items.extend(parse_meta(entry.body)),
            b"chpl" => chpl.extend(parse_chpl(entry.body)),
            b"name" => {}
            kind if kind[0] == 0xA9 || is_known_text_box(*kind) => {
                let value = trim_trailing_zeros(entry.body).to_vec();
                if !value.is_empty() {
                    items.push(segment_item(
                        MetadataKey::Named(kind.to_vec()),
                        value,
                        Vec::new(),
                        false,
                    ));
                }
            }
            _ => {}
        }
    }
    (items, chpl)
}

fn is_known_text_box(kind: [u8; 4]) -> bool {
    matches!(
        &kind,
        b"desc" | b"ldes" | b"titl" | b"auth" | b"perf" | b"albm" | b"gnre" | b"year" | b"cprt"
    )
}

fn segment_item(key: MetadataKey, value: Vec<u8>, data: Vec<u8>, binary: bool) -> MetadataItem {
    MetadataItem {
        scope: MetadataScope::Tag(TagScope {
            target_type_value: 50,
            target: TagTarget::Segment,
            binary,
        }),
        key,
        value,
        data,
    }
}

fn trim_trailing_zeros(mut bytes: &[u8]) -> &[u8] {
    while let Some((last, rest)) = bytes.split_last() {
        if *last != 0 {
            break;
        }
        bytes = rest;
    }
    bytes
}

fn parse_meta(body: &[u8]) -> Vec<MetadataItem> {
    let inner = body.get(4..).unwrap_or(&[]);
    let mut items = Vec::new();
    let Some(ilst) = find_child(inner, *b"ilst") else {
        return items;
    };
    for entry in BoxIter::new(ilst) {
        if entry.kind == *b"----" {
            let mut name: Option<Vec<u8>> = None;
            let mut payload: Option<(bool, Vec<u8>, Vec<u8>)> = None;
            for child in BoxIter::new(entry.body) {
                match &child.kind {
                    b"name" => {
                        name = Some(child.body.get(4..).unwrap_or(&[]).to_vec());
                    }
                    b"data" => payload = Some(parse_ilst_data(child.body)),
                    _ => {}
                }
            }
            if let (Some(name), Some((binary, value, data))) = (name, payload) {
                items.push(segment_item(MetadataKey::Named(name), value, data, binary));
            }
            continue;
        }
        if let Some(data_box) = find_child(entry.body, *b"data") {
            let (binary, value, data) = parse_ilst_data(data_box);
            items.push(segment_item(
                MetadataKey::Named(entry.kind.to_vec()),
                value,
                data,
                binary,
            ));
        }
    }
    items
}

/// Parses an `ilst` `data` body: type indicator, locale, payload.
fn parse_ilst_data(body: &[u8]) -> (bool, Vec<u8>, Vec<u8>) {
    let indicator = be_u32(body, 0).unwrap_or(0);
    let payload = body.get(8..).unwrap_or(&[]);
    match indicator {
        1 => (false, payload.to_vec(), Vec::new()),
        2 => {
            // UTF-16BE text.
            let units: Vec<u16> = payload
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
                .collect();
            let text = String::from_utf16_lossy(&units);
            (false, text.into_bytes(), Vec::new())
        }
        _ => (true, Vec::new(), payload.to_vec()),
    }
}

fn parse_chpl(body: &[u8]) -> Vec<ChplEntry> {
    // Nero `chpl`: version 1 adds a reserved word after version/flags, then a
    // u8 entry count. Each entry is a start in 100 ns units (u64), a u8 title
    // length and the title; no duration is stored. The entry layout is shared
    // by both versions.
    const HUNDRED_NS_TIMESCALE: u32 = 10_000_000;
    let version = body.first().copied().unwrap_or(0);
    let mut offset = 4_usize;
    if version != 0 {
        offset += 4; // reserved
    }
    let count = usize::from(body.get(offset).copied().unwrap_or(0));
    offset += 1;
    let mut chapters = Vec::new();
    if count > 100_000 {
        return chapters;
    }
    for _ in 0..count {
        let start = be_u64(body, offset).unwrap_or(0);
        let title_len = body.get(offset + 8).copied().unwrap_or(0) as usize;
        let title_start = offset + 9;
        let title_end = title_start.saturating_add(title_len);
        let title = body
            .get(title_start..title_end)
            .map_or_default(|bytes| String::from_utf8_lossy(bytes).into_owned());
        if title_end > body.len() {
            break;
        }
        chapters.push((start, None, title, HUNDRED_NS_TIMESCALE));
        offset = title_end;
    }
    chapters
}

fn chapter_text_title(data: &[u8]) -> Option<String> {
    let len = usize::from(be_u16(data, 0)?);
    let end = len.checked_add(2)?;
    let raw = data.get(2..end.min(data.len()))?;
    // Chapter samples are UTF-8 unless a UTF-16 byte-order mark says
    // otherwise (QuickTime text tracks use both).
    let text = match raw {
        [0xFE, 0xFF, rest @ ..] => decode_utf16(rest, u16::from_be_bytes),
        [0xFF, 0xFE, rest @ ..] => decode_utf16(rest, u16::from_le_bytes),
        _ => String::from_utf8_lossy(raw).into_owned(),
    };
    let text = text.trim_end_matches(['\0', '\r', '\n']);
    let text = text.lines().next().unwrap_or("");
    (!text.is_empty()).then(|| text.to_owned())
}

/// Decodes UTF-16 code units (big- or little-endian) into a `String`,
/// replacing unpaired surrogates instead of failing.
fn decode_utf16(bytes: &[u8], decode: fn([u8; 2]) -> u16) -> String {
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| decode(*pair))
        .collect();
    String::from_utf16_lossy(&units)
}
