//! ISO-BMFF muxer: streams samples into `mdat` while recording sample
//! tables, then writes `moov` (before `mdat` for faststart, shifting the
//! media data in place when the reserved header space is exceeded).

use std::io::{Read, Seek, SeekFrom, Write};

use crate::mp4::boxes::{box_bytes, full_box, push_box, push_full_box};
use crate::mp4::{
    AudioCodec, Brand, MuxOptions, PacketIn, SampleEntrySpec, TrackId, TrackSpec, VisualCodec,
};
use crate::util::Seconds;
use crate::{EditList, Error, Language, MetadataItem, MetadataKey, MetadataScope, TrackKind};

/// Bytes at which a track's sample chunk is flushed to `mdat`.
const CHUNK_FLUSH_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone)]
struct SampleRec {
    size: u32,
    dts: i64,
    pts: i64,
    duration: Option<u64>,
    sync: bool,
}

#[derive(Debug, Clone)]
struct TrackState {
    spec: TrackSpec,
    entry_bytes: Vec<u8>,
    edit_list: EditList,
    samples: Vec<SampleRec>,
    /// Chunk file offsets relative to the final `mdat` data start.
    chunks: Vec<u64>,
    chunk_counts: Vec<u32>,
    current_chunk: Vec<u8>,
    current_chunk_samples: u32,
    current_chunk_first_dts: i64,
    last_dts: Option<i64>,
}

/// Streaming ISO-BMFF muxer over a seekable writer.
pub struct Muxer<W: Read + Write + Seek> {
    writer: W,
    options: MuxOptions,
    tracks: Vec<TrackState>,
    metadata: Vec<MetadataItem>,
    chapters: Vec<crate::Chapter>,
    base: u64,
    ftyp_len: u64,
    mdat_header_offset: u64,
    data_start: u64,
    data_len: u64,
    finished: bool,
    /// Set when a sink write fails; every later write/finish must fail so a
    /// truncated `mdat` is never reported as a successful file.
    poisoned: bool,
}

impl<W: Read + Write + Seek> Muxer<W> {
    /// Creates a muxer and writes the `ftyp` plus a placeholder `mdat`
    /// header at the writer's current position.
    ///
    /// # Errors
    /// Returns an error when the movie timescale is zero or the header
    /// cannot be written.
    pub fn new(mut writer: W, options: MuxOptions) -> Result<Self, Error> {
        if options.movie_timescale == 0 {
            return Err(Error::invalid("movie timescale must be non-zero"));
        }
        let base = writer.stream_position()?;
        let ftyp = build_ftyp(options.brand);
        writer.write_all(&ftyp)?;
        let ftyp_len = ftyp.len() as u64;
        let mdat_header_offset = base + ftyp_len;
        // 16-byte large-size `mdat` header placeholder, patched at finish.
        let mut placeholder = Vec::with_capacity(16);
        placeholder.extend_from_slice(&1_u32.to_be_bytes());
        placeholder.extend_from_slice(b"mdat");
        placeholder.extend_from_slice(&0_u64.to_be_bytes());
        writer.write_all(&placeholder)?;
        Ok(Self {
            writer,
            options,
            tracks: Vec::new(),
            metadata: Vec::new(),
            chapters: Vec::new(),
            base,
            ftyp_len,
            mdat_header_offset,
            data_start: mdat_header_offset + 16,
            data_len: 0,
            finished: false,
            poisoned: false,
        })
    }

    /// Adds a track and returns its ID for packet/edit calls.
    ///
    /// # Errors
    /// Returns an error when the sample entry cannot be built or the
    /// timescale is zero.
    pub fn add_track(&mut self, spec: TrackSpec) -> Result<TrackId, Error> {
        if self.finished {
            return Err(Error::invalid("cannot add a track after finish"));
        }
        if spec.timescale == 0 {
            return Err(Error::invalid("track timescale must be non-zero"));
        }
        let entry_bytes = build_sample_entry(&spec.sample_entry)?;
        let id =
            u32::try_from(self.tracks.len() + 1).map_err(|_| Error::invalid("too many tracks"))?;
        let edit_list = spec.edit_list.clone();
        self.tracks.push(TrackState {
            spec,
            entry_bytes,
            edit_list,
            samples: Vec::new(),
            chunks: Vec::new(),
            chunk_counts: Vec::new(),
            current_chunk: Vec::new(),
            current_chunk_samples: 0,
            current_chunk_first_dts: 0,
            last_dts: None,
        });
        Ok(TrackId::new(id))
    }

    /// Sets (replaces) a track's edit list. May be called any time before
    /// [`Muxer::finish`], including after its packets were written.
    ///
    /// # Errors
    /// Returns an error for an unknown track ID.
    pub fn set_edit_list(&mut self, track_id: TrackId, list: &EditList) -> Result<(), Error> {
        let track = self.track_mut(track_id)?;
        track.edit_list = list.clone();
        Ok(())
    }

    /// Sets file-level metadata written to `moov/meta`.
    ///
    /// # Errors
    /// Currently always succeeds; kept fallible for API symmetry with the
    /// demuxer error type.
    pub fn set_metadata(&mut self, items: Vec<MetadataItem>) -> Result<(), Error> {
        self.metadata = items;
        Ok(())
    }

    /// Sets file-level chapters written as a Nero `chpl` list in `moov/udta`.
    ///
    /// # Errors
    /// Currently always succeeds; kept fallible for API symmetry.
    pub fn set_chapters(&mut self, chapters: Vec<crate::Chapter>) -> Result<(), Error> {
        self.chapters = chapters;
        Ok(())
    }

    /// Writes one sample. The track's first DTS must be 0 and DTS values
    /// must strictly increase per track.
    ///
    /// # Errors
    /// Returns an error for an unknown track, a non-zero first DTS, a
    /// non-increasing DTS, or an I/O failure while flushing a chunk.
    pub fn write_packet(&mut self, track_id: TrackId, packet: &PacketIn<'_>) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::invalid(
                "muxer is unusable after an earlier write failure",
            ));
        }
        if self.finished {
            return Err(Error::invalid("cannot write a packet after finish"));
        }
        let index = self.track_index(track_id)?;
        let size = u32::try_from(packet.data.len())
            .map_err(|_| Error::invalid("packet exceeds the 32-bit sample size"))?;
        {
            let track = &mut self.tracks[index];
            match track.last_dts {
                None if packet.dts != 0 => {
                    return Err(Error::invalid("first packet DTS for a track must be zero"));
                }
                Some(previous) if packet.dts <= previous => {
                    return Err(Error::invalid(
                        "packet DTS must strictly increase per track",
                    ));
                }
                _ => {}
            }
            if track.current_chunk_samples == 0 {
                track.current_chunk_first_dts = packet.dts;
            }
            track
                .current_chunk
                .try_reserve_exact(packet.data.len())
                .map_err(|_| Error::invalid("chunk buffer allocation failed"))?;
            track.current_chunk.extend_from_slice(packet.data);
            track.samples.push(SampleRec {
                size,
                dts: packet.dts,
                pts: packet.pts,
                duration: packet.duration.filter(|&value| value > 0),
                sync: packet.sync,
            });
            track.last_dts = Some(packet.dts);
            track.current_chunk_samples += 1;
        }
        let should_flush = {
            let track = &self.tracks[index];
            let span = packet.dts - track.current_chunk_first_dts;
            let span = span
                .saturating_add(i64::try_from(packet.duration.unwrap_or(1)).unwrap_or(i64::MAX));
            track.current_chunk.len() >= CHUNK_FLUSH_BYTES
                || span >= i64::from(track.spec.timescale)
        };
        if should_flush {
            self.flush_chunk(index)?;
        }
        Ok(())
    }

    /// Finalizes the file (`moov` placement per `faststart`) and returns
    /// the writer.
    ///
    /// # Errors
    /// Returns an error when no tracks were added, sample tables overflow
    /// their fields, or the writer fails.
    pub fn finish(mut self) -> Result<W, Error> {
        if self.poisoned {
            return Err(Error::invalid(
                "muxer is unusable after an earlier write failure",
            ));
        }
        if self.tracks.is_empty() {
            return Err(Error::invalid("cannot finish an MP4 with no tracks"));
        }
        for index in 0..self.tracks.len() {
            self.flush_chunk(index)?;
        }
        self.finished = true;
        if self.options.faststart {
            self.finish_faststart()?;
        } else {
            self.finish_mdat_first()?;
        }
        self.writer.seek(SeekFrom::End(0))?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    fn finish_mdat_first(&mut self) -> Result<(), Error> {
        let moov = self.build_moov(self.data_start)?;
        self.writer
            .seek(SeekFrom::Start(self.data_start + self.data_len))?;
        self.writer.write_all(&moov)?;
        self.write_mdat_header()?;
        Ok(())
    }

    fn finish_faststart(&mut self) -> Result<(), Error> {
        let ftyp_end = self.base + self.ftyp_len;
        let probe = self.build_moov(self.data_start)?;
        let moov_len = probe.len() as u64;
        let new_data_start = ftyp_end + moov_len + 16;
        if new_data_start != self.data_start && self.data_len > 0 {
            self.shift_data(new_data_start)?;
        }
        let final_data_start = new_data_start;
        let moov = self.build_moov(final_data_start)?;
        if moov.len() as u64 != moov_len {
            return Err(Error::invalid("moov size changed while placing it"));
        }
        self.data_start = final_data_start;
        self.writer.seek(SeekFrom::Start(ftyp_end))?;
        self.writer.write_all(&moov)?;
        self.writer.seek(SeekFrom::Start(ftyp_end + moov_len))?;
        self.write_mdat_header_at(ftyp_end + moov_len)?;
        Ok(())
    }

    fn shift_data(&mut self, new_start: u64) -> Result<(), Error> {
        // Copy backwards in bounded chunks so the in-place move never
        // overwrites not-yet-copied source bytes.
        const STEP: u64 = 1024 * 1024;
        let mut buf = vec![0_u8; usize::try_from(STEP).unwrap_or(0)];
        let mut remaining = self.data_len;
        while remaining > 0 {
            let take = remaining.min(STEP);
            let source_offset = self.data_start + remaining - take;
            let dest_offset = new_start + remaining - take;
            self.writer.seek(SeekFrom::Start(source_offset))?;
            self.writer
                .read_exact(&mut buf[..usize::try_from(take).unwrap_or(0)])?;
            self.writer.seek(SeekFrom::Start(dest_offset))?;
            self.writer
                .write_all(&buf[..usize::try_from(take).unwrap_or(0)])?;
            remaining -= take;
        }
        Ok(())
    }

    fn write_mdat_header(&mut self) -> Result<(), Error> {
        self.write_mdat_header_at(self.mdat_header_offset)
    }

    fn write_mdat_header_at(&mut self, offset: u64) -> Result<(), Error> {
        let total = self
            .data_len
            .checked_add(16)
            .ok_or_else(|| Error::invalid("mdat size overflow"))?;
        let mut header = Vec::with_capacity(16);
        header.extend_from_slice(&1_u32.to_be_bytes());
        header.extend_from_slice(b"mdat");
        header.extend_from_slice(&total.to_be_bytes());
        self.writer.seek(SeekFrom::Start(offset))?;
        self.writer.write_all(&header)?;
        Ok(())
    }

    fn flush_chunk(&mut self, index: usize) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::invalid(
                "muxer is unusable after an earlier write failure",
            ));
        }
        let (bytes, relative, count) = {
            let track = &mut self.tracks[index];
            if track.current_chunk_samples == 0 {
                return Ok(());
            }
            (
                std::mem::take(&mut track.current_chunk),
                self.data_len,
                track.current_chunk_samples,
            )
        };
        let Some(offset) = self.data_start.checked_add(self.data_len) else {
            self.poisoned = true;
            return Err(Error::invalid("mdat offset overflow"));
        };
        let written = self
            .writer
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.writer.write_all(&bytes));
        if let Err(err) = written {
            self.poisoned = true;
            // Keep the unflushed bytes so the track state stays consistent even
            // though the muxer can no longer produce a valid file.
            self.tracks[index].current_chunk = bytes;
            return Err(err.into());
        }
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let Some(data_len) = self.data_len.checked_add(len) else {
            self.poisoned = true;
            return Err(Error::invalid("mdat size overflow"));
        };
        self.data_len = data_len;
        // Commit the chunk table only after the bytes reached the sink.
        let track = &mut self.tracks[index];
        track.chunks.push(relative);
        track.chunk_counts.push(count);
        track.current_chunk_samples = 0;
        Ok(())
    }

    fn track_index(&self, track_id: TrackId) -> Result<usize, Error> {
        let raw = track_id.get();
        if raw == 0 || raw as usize > self.tracks.len() {
            return Err(Error::invalid(format!("unknown track ID {raw}")));
        }
        Ok((raw - 1) as usize)
    }

    fn track_mut(&mut self, track_id: TrackId) -> Result<&mut TrackState, Error> {
        let index = self.track_index(track_id)?;
        Ok(&mut self.tracks[index])
    }

    fn build_moov(&self, final_data_start: u64) -> Result<Vec<u8>, Error> {
        let movie_timescale = self.options.movie_timescale;
        let mut movie_duration: u64 = 0;
        for track in &self.tracks {
            movie_duration = movie_duration.max(track_movie_duration(track, movie_timescale)?);
        }
        let next_track_id = u32::try_from(self.tracks.len())
            .ok()
            .and_then(|count| count.checked_add(1))
            .ok_or_else(|| Error::invalid("too many tracks"))?;
        let mut moov_body = Vec::new();
        push_box(
            &mut moov_body,
            b"mvhd",
            &mvhd_body(
                movie_timescale,
                movie_duration,
                movie_duration > u64::from(u32::MAX),
                next_track_id,
            ),
        );
        for (index, track) in self.tracks.iter().enumerate() {
            let track_id = u32::try_from(index + 1).unwrap_or(u32::MAX);
            let trak = build_trak(
                track,
                track_id,
                movie_timescale,
                final_data_start,
                self.options.brand.is_quicktime(),
            )?;
            push_box(&mut moov_body, b"trak", &trak);
        }
        if !self.metadata.is_empty() {
            let meta = build_meta(&self.metadata);
            push_box(&mut moov_body, b"meta", &meta);
        }
        if !self.chapters.is_empty() {
            let chpl = build_chpl(&self.chapters)?;
            let mut udta_body = Vec::new();
            push_box(&mut udta_body, b"chpl", &chpl);
            push_box(&mut moov_body, b"udta", &udta_body);
        }
        Ok(box_bytes(b"moov", &moov_body))
    }
}

fn build_ftyp(brand: Brand) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&brand.fourcc());
    body.extend_from_slice(&512_u32.to_be_bytes());
    for compatible in brand.compatible_brands() {
        body.extend_from_slice(&compatible);
    }
    box_bytes(b"ftyp", &body)
}

fn track_media_end_ticks(track: &TrackState) -> Result<u64, Error> {
    let Some(last) = track.samples.last() else {
        return Ok(0);
    };
    let duration = match last.duration {
        Some(value) => value,
        None => u64::from(track.spec.default_duration.unwrap_or(1)).max(1),
    };
    let end = last
        .dts
        .checked_add(i64::try_from(duration).unwrap_or(i64::MAX))
        .ok_or_else(|| Error::invalid("track end timestamp overflow"))?;
    u64::try_from(end).map_err(|_| Error::invalid("track end timestamp is negative"))
}

/// Presentation duration of a track in movie-timescale ticks. With an edit
/// list the presentation length is the sum of its segment durations (empty
/// edits included); otherwise it is the media duration rescaled.
fn track_movie_duration(track: &TrackState, movie_timescale: u32) -> Result<u64, Error> {
    let movie = i128::from(movie_timescale);
    if !track.edit_list.entries.is_empty() {
        let edit_timescale = i128::from(track.edit_list.movie_timescale.max(1));
        let mut total: u64 = 0;
        for entry in &track.edit_list.entries {
            let ticks = Seconds::from_unsigned_ticks(entry.segment_duration, 1, edit_timescale)
                .to_ticks_rounded(movie);
            let ticks = u64::try_from(ticks)
                .map_err(|_| Error::invalid("edit list duration exceeds the movie range"))?;
            total = total
                .checked_add(ticks)
                .ok_or_else(|| Error::invalid("edit list duration overflow"))?;
        }
        return Ok(total);
    }
    let media_end = track_media_end_ticks(track)?;
    let seconds =
        Seconds::from_unsigned_ticks(media_end, 1, i128::from(track.spec.timescale.max(1)));
    u64::try_from(seconds.to_ticks_rounded(movie))
        .map_err(|_| Error::invalid("track duration exceeds the movie range"))
}

fn mvhd_body(timescale: u32, duration: u64, version1: bool, next_track_id: u32) -> Vec<u8> {
    let mut body = Vec::new();
    if version1 {
        body.push(1);
    } else {
        body.push(0);
    }
    body.extend_from_slice(&[0; 3]);
    if version1 {
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&duration.to_be_bytes());
    } else {
        body.extend_from_slice(&0_u32.to_be_bytes());
        body.extend_from_slice(&0_u32.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&u32::try_from(duration).unwrap_or(u32::MAX).to_be_bytes());
    }
    body.extend_from_slice(&0x0001_0000_u32.to_be_bytes()); // rate 1.0
    body.extend_from_slice(&0x0100_u16.to_be_bytes()); // volume
    body.extend_from_slice(&[0; 2]);
    body.extend_from_slice(&[0; 8]);
    for value in [0x0001_0000_i32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        body.extend_from_slice(&value.to_be_bytes());
    }
    body.extend_from_slice(&[0; 24]);
    body.extend_from_slice(&next_track_id.to_be_bytes()); // next track ID
    body
}

#[allow(clippy::too_many_lines)]
fn build_trak(
    track: &TrackState,
    track_id: u32,
    movie_timescale: u32,
    final_data_start: u64,
    quicktime: bool,
) -> Result<Vec<u8>, Error> {
    let spec = &track.spec;
    let media_end = track_media_end_ticks(track)?;
    let duration_movie = track_movie_duration(track, movie_timescale)?;
    let version1 = duration_movie > u64::from(u32::MAX);
    let mut body = Vec::new();
    // tkhd
    let mut tkhd = Vec::new();
    tkhd.push(u8::from(version1));
    tkhd.extend_from_slice(&[0, 0, 7]); // flags: enabled/in movie/in preview
    if version1 {
        tkhd.extend_from_slice(&0_u64.to_be_bytes());
        tkhd.extend_from_slice(&0_u64.to_be_bytes());
        tkhd.extend_from_slice(&track_id.to_be_bytes());
        tkhd.extend_from_slice(&0_u32.to_be_bytes());
        tkhd.extend_from_slice(&duration_movie.to_be_bytes());
    } else {
        tkhd.extend_from_slice(&0_u32.to_be_bytes());
        tkhd.extend_from_slice(&0_u32.to_be_bytes());
        tkhd.extend_from_slice(&track_id.to_be_bytes());
        tkhd.extend_from_slice(&0_u32.to_be_bytes());
        tkhd.extend_from_slice(
            &u32::try_from(duration_movie)
                .unwrap_or(u32::MAX)
                .to_be_bytes(),
        );
    }
    tkhd.extend_from_slice(&[0; 8]); // reserved
    tkhd.extend_from_slice(&0_u16.to_be_bytes()); // layer
    tkhd.extend_from_slice(&0_u16.to_be_bytes()); // alternate group
    let volume: u16 = if spec.kind == TrackKind::Audio {
        0x0100
    } else {
        0
    };
    tkhd.extend_from_slice(&volume.to_be_bytes());
    tkhd.extend_from_slice(&0_u16.to_be_bytes());
    for value in [0x0001_0000_i32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        tkhd.extend_from_slice(&value.to_be_bytes());
    }
    tkhd.extend_from_slice(&spec.display_width.to_be_bytes());
    tkhd.extend_from_slice(&spec.display_height.to_be_bytes());
    {
        let version_flags = u32::from(tkhd[0]) << 24 | 7;
        push_full_box(&mut body, b"tkhd", version_flags, &tkhd[4..]);
    }
    // edts/elst
    if !track.edit_list.entries.is_empty() {
        let elst = build_elst(&track.edit_list, movie_timescale)?;
        let mut edts_body = Vec::new();
        push_box(&mut edts_body, b"elst", &elst);
        push_box(&mut body, b"edts", &edts_body);
    }
    // mdia
    let mut mdia_body = Vec::new();
    push_box(
        &mut mdia_body,
        b"mdhd",
        &mdhd_body(spec.timescale, media_end, &spec.language, quicktime),
    );
    push_box(
        &mut mdia_body,
        b"hdlr",
        &hdlr_body(handler_fourcc(spec.kind)),
    );
    let minf = build_minf(track, final_data_start)?;
    push_box(&mut mdia_body, b"minf", &minf);
    push_box(&mut body, b"mdia", &mdia_body);
    Ok(body)
}

fn language_mdhd_value(language: &Language, quicktime: bool) -> u16 {
    if quicktime && let Language::Macintosh(code) = language {
        return *code;
    }
    language.to_packed_iso639()
}

fn mdhd_body(timescale: u32, duration: u64, language: &Language, quicktime: bool) -> Vec<u8> {
    let version1 = duration > u64::from(u32::MAX);
    let mut body = Vec::new();
    body.push(u8::from(version1));
    body.extend_from_slice(&[0; 3]);
    if version1 {
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&duration.to_be_bytes());
    } else {
        body.extend_from_slice(&0_u32.to_be_bytes());
        body.extend_from_slice(&0_u32.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&u32::try_from(duration).unwrap_or(u32::MAX).to_be_bytes());
    }
    body.extend_from_slice(&language_mdhd_value(language, quicktime).to_be_bytes());
    body.extend_from_slice(&0_u16.to_be_bytes());
    body
}

const fn handler_fourcc(kind: TrackKind) -> [u8; 4] {
    match kind {
        TrackKind::Video => *b"vide",
        TrackKind::Audio => *b"soun",
        TrackKind::Subtitle => *b"text",
        TrackKind::Data => *b"data",
        TrackKind::Other => *b"hint",
    }
}

fn hdlr_body(handler: [u8; 4]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + 4 + 4 + 12 + 10);
    body.extend_from_slice(&0_u32.to_be_bytes()); // version/flags
    body.extend_from_slice(&0_u32.to_be_bytes()); // pre_defined
    body.extend_from_slice(&handler);
    body.extend_from_slice(&[0; 12]); // reserved
    body.extend_from_slice(b"fastconv\0");
    body
}

/// Rescales one edit segment duration from the list's timescale to the
/// movie timescale the `elst` field is defined in.
fn elst_segment_ticks(
    segment_duration: u64,
    edit_timescale: i128,
    movie: i128,
) -> Result<u64, Error> {
    let ticks =
        Seconds::from_unsigned_ticks(segment_duration, 1, edit_timescale).to_ticks_rounded(movie);
    u64::try_from(ticks).map_err(|_| Error::invalid("edit list duration exceeds the movie range"))
}

fn build_elst(list: &EditList, movie_timescale: u32) -> Result<Vec<u8>, Error> {
    let edit_timescale = i128::from(list.movie_timescale.max(1));
    let movie = i128::from(movie_timescale);
    let mut durations = Vec::new();
    durations
        .try_reserve_exact(list.entries.len())
        .map_err(|_| Error::invalid("edit list allocation failed"))?;
    for entry in &list.entries {
        durations.push(elst_segment_ticks(
            entry.segment_duration,
            edit_timescale,
            movie,
        )?);
    }
    let version1 = durations
        .iter()
        .any(|duration| *duration > u64::from(u32::MAX))
        || list.entries.iter().any(|entry| {
            entry.media_time < i64::from(i32::MIN) || entry.media_time > i64::from(i32::MAX)
        });
    let mut body = Vec::new();
    body.push(u8::from(version1));
    body.extend_from_slice(&[0; 3]);
    body.extend_from_slice(
        &u32::try_from(list.entries.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    for (entry, duration) in list.entries.iter().zip(durations) {
        if version1 {
            body.extend_from_slice(&duration.to_be_bytes());
            body.extend_from_slice(&entry.media_time.to_be_bytes());
        } else {
            body.extend_from_slice(&u32::try_from(duration).unwrap_or(u32::MAX).to_be_bytes());
            body.extend_from_slice(
                &i32::try_from(entry.media_time)
                    .unwrap_or(i32::MAX)
                    .to_be_bytes(),
            );
        }
        let rate_int = (entry.media_rate >> 16) as i16;
        let rate_frac = (entry.media_rate & 0xFFFF) as i16;
        body.extend_from_slice(&rate_int.to_be_bytes());
        body.extend_from_slice(&rate_frac.to_be_bytes());
    }
    Ok(body)
}

fn build_minf(track: &TrackState, final_data_start: u64) -> Result<Vec<u8>, Error> {
    let mut body = Vec::new();
    match track.spec.kind {
        TrackKind::Video => {
            // FullBox(flags=1) + graphicsmode(2) + opcolor[3](6).
            push_full_box(&mut body, b"vmhd", 1, &[0; 8]);
        }
        TrackKind::Audio => {
            // FullBox + balance(2) + reserved(2).
            push_full_box(&mut body, b"smhd", 0, &[0; 4]);
        }
        _ => {
            push_full_box(&mut body, b"nmhd", 0, &[]);
        }
    }
    // dinf/dref: one flag-self-contained `url ` entry.
    let mut dref_body = Vec::new();
    dref_body.extend_from_slice(&1_u32.to_be_bytes());
    let mut url_body = Vec::new();
    url_body.extend_from_slice(&1_u32.to_be_bytes());
    push_box(&mut dref_body, b"url ", &url_body);
    let mut dinf_body = Vec::new();
    push_full_box(&mut dinf_body, b"dref", 0, &dref_body);
    push_box(&mut body, b"dinf", &dinf_body);
    let stbl = build_stbl(track, final_data_start)?;
    push_box(&mut body, b"stbl", &stbl);
    Ok(body)
}

/// `stts` delta for sample `index`.
///
/// Non-final samples use the adjacent DTS delta: `stts` *is* the decode
/// timeline, so an explicit duration that disagrees with the supplied DTS
/// would silently shift every later sample (and the `ctts` offsets that are
/// relative to the supplied DTS). The final sample keeps its explicit
/// duration, or the track default when none was supplied.
fn stts_sample_duration(track: &TrackState, index: usize) -> Result<u64, Error> {
    let sample = &track.samples[index];
    if let Some(next) = track.samples.get(index + 1) {
        let delta = next
            .dts
            .checked_sub(sample.dts)
            .ok_or_else(|| Error::invalid("sample DTS overflow"))?;
        return u64::try_from(delta)
            .map_err(|_| Error::invalid("sample duration is negative"))
            .map(|value| value.max(1));
    }
    if let Some(duration) = sample.duration {
        return Ok(duration.max(1));
    }
    Ok(u64::from(track.spec.default_duration.unwrap_or(1)).max(1))
}

fn delta_u32(value: u64) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::invalid("sample duration exceeds the 32-bit field"))
}

fn build_stbl(track: &TrackState, final_data_start: u64) -> Result<Vec<u8>, Error> {
    let mut body = Vec::new();
    // stsd: one entry.
    {
        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1_u32.to_be_bytes());
        stsd_body.extend_from_slice(&track.entry_bytes);
        push_full_box(&mut body, b"stsd", 0, &stsd_body);
    }
    body.extend_from_slice(&stts_box(track)?);
    if let Some(ctts) = ctts_box(track)? {
        body.extend_from_slice(&ctts);
    }
    if let Some(stss) = stss_box(track) {
        body.extend_from_slice(&stss);
    }
    body.extend_from_slice(&stsc_box(track));
    body.extend_from_slice(&stsz_box(track));
    body.extend_from_slice(&co64_box(track, final_data_start));
    Ok(body)
}

fn stts_box(track: &TrackState) -> Result<Vec<u8>, Error> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for index in 0..track.samples.len() {
        let delta = delta_u32(stts_sample_duration(track, index)?)?;
        match runs.last_mut() {
            Some(last) if last.1 == delta && last.0 < u32::MAX => last.0 += 1,
            _ => runs.push((1, delta)),
        }
    }
    let mut body = Vec::new();
    body.extend_from_slice(&u32::try_from(runs.len()).unwrap_or(u32::MAX).to_be_bytes());
    for (count, delta) in runs {
        body.extend_from_slice(&count.to_be_bytes());
        body.extend_from_slice(&delta.to_be_bytes());
    }
    let mut out = Vec::new();
    push_full_box(&mut out, b"stts", 0, &body);
    Ok(out)
}

fn ctts_box(track: &TrackState) -> Result<Option<Vec<u8>>, Error> {
    if !track.samples.iter().any(|sample| sample.pts != sample.dts) {
        return Ok(None);
    }
    let signed = track.samples.iter().any(|sample| sample.pts < sample.dts);
    let version_flags = if signed { 0x0100_0000 } else { 0 };
    let mut runs: Vec<(u32, i64)> = Vec::new();
    for sample in &track.samples {
        let offset = sample
            .pts
            .checked_sub(sample.dts)
            .ok_or_else(|| Error::invalid("composition offset overflow"))?;
        match runs.last_mut() {
            Some(last) if last.1 == offset && last.0 < u32::MAX => last.0 += 1,
            _ => runs.push((1, offset)),
        }
    }
    let mut body = Vec::new();
    body.extend_from_slice(&u32::try_from(runs.len()).unwrap_or(u32::MAX).to_be_bytes());
    for (count, offset) in runs {
        body.extend_from_slice(&count.to_be_bytes());
        if signed {
            body.extend_from_slice(
                &i32::try_from(offset)
                    .map_err(|_| Error::invalid("composition offset overflow"))?
                    .to_be_bytes(),
            );
        } else {
            body.extend_from_slice(
                &u32::try_from(offset)
                    .map_err(|_| Error::invalid("negative composition offset"))?
                    .to_be_bytes(),
            );
        }
    }
    let mut out = Vec::new();
    push_full_box(&mut out, b"ctts", version_flags, &body);
    Ok(Some(out))
}

fn stss_box(track: &TrackState) -> Option<Vec<u8>> {
    if track.samples.iter().all(|sample| sample.sync) {
        return None;
    }
    let mut body = Vec::new();
    let sync_indices: Vec<u32> = track
        .samples
        .iter()
        .enumerate()
        .filter(|(_, sample)| sample.sync)
        .map(|(index, _)| u32::try_from(index + 1).unwrap_or(u32::MAX))
        .collect();
    body.extend_from_slice(
        &u32::try_from(sync_indices.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    for number in sync_indices {
        body.extend_from_slice(&number.to_be_bytes());
    }
    let mut out = Vec::new();
    push_full_box(&mut out, b"stss", 0, &body);
    Some(out)
}

fn stsc_box(track: &TrackState) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (index, count) in track.chunk_counts.iter().enumerate() {
        let first_chunk = u32::try_from(index + 1).unwrap_or(u32::MAX);
        match runs.last_mut() {
            Some(last) if last.1 == *count => {}
            _ => runs.push((first_chunk, *count)),
        }
    }
    if runs.is_empty() {
        runs.push((1, 0));
    }
    let mut body = Vec::new();
    body.extend_from_slice(&u32::try_from(runs.len()).unwrap_or(u32::MAX).to_be_bytes());
    for (first_chunk, per_chunk) in runs {
        body.extend_from_slice(&first_chunk.to_be_bytes());
        body.extend_from_slice(&per_chunk.to_be_bytes());
        body.extend_from_slice(&1_u32.to_be_bytes());
    }
    let mut out = Vec::new();
    push_full_box(&mut out, b"stsc", 0, &body);
    out
}

fn stsz_box(track: &TrackState) -> Vec<u8> {
    // The uniform form stores one size for every sample; a zero first size
    // would make the table claim zero-byte samples, so fall back to the
    // per-sample list in that case.
    let uniform = track.samples.first().is_some_and(|first| {
        first.size != 0 && track.samples.iter().all(|sample| sample.size == first.size)
    });
    let mut body = Vec::new();
    if uniform {
        let size = track.samples.first().map_or(0, |sample| sample.size);
        body.extend_from_slice(&size.to_be_bytes());
    } else {
        body.extend_from_slice(&0_u32.to_be_bytes());
    }
    body.extend_from_slice(
        &u32::try_from(track.samples.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    if !uniform {
        for sample in &track.samples {
            body.extend_from_slice(&sample.size.to_be_bytes());
        }
    }
    let mut out = Vec::new();
    push_full_box(&mut out, b"stsz", 0, &body);
    out
}

fn co64_box(track: &TrackState, final_data_start: u64) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        &u32::try_from(track.chunks.len())
            .unwrap_or(u32::MAX)
            .to_be_bytes(),
    );
    for relative in &track.chunks {
        body.extend_from_slice(&final_data_start.saturating_add(*relative).to_be_bytes());
    }
    let mut out = Vec::new();
    push_full_box(&mut out, b"co64", 0, &body);
    out
}

/// Builds the single sample-entry box for a track specification.
pub(crate) fn build_sample_entry(spec: &SampleEntrySpec) -> Result<Vec<u8>, Error> {
    match spec {
        SampleEntrySpec::Raw(raw) => {
            if raw.len() < 8 {
                return Err(Error::invalid("raw sample entry is too short"));
            }
            let mut entry = raw.clone();
            let size = u32::try_from(entry.len())
                .map_err(|_| Error::invalid("sample entry exceeds the 32-bit box size"))?;
            entry[..4].copy_from_slice(&size.to_be_bytes());
            Ok(entry)
        }
        SampleEntrySpec::Visual {
            codec,
            config,
            width,
            height,
        } => {
            let (fourcc, config_box) = match codec {
                VisualCodec::Avc => (*b"avc1", *b"avcC"),
                VisualCodec::Hevc => (*b"hvc1", *b"hvcC"),
                VisualCodec::Av1 => (*b"av01", *b"av1C"),
                VisualCodec::Vp9 => (*b"vp09", *b"vpcC"),
            };
            let mut body = Vec::with_capacity(78 + config.len() + 8);
            body.extend_from_slice(&[0; 6]);
            body.extend_from_slice(&1_u16.to_be_bytes());
            body.extend_from_slice(&[0; 16]); // pre_defined/reserved/vendor/quality
            body.extend_from_slice(&width.to_be_bytes());
            body.extend_from_slice(&height.to_be_bytes());
            body.extend_from_slice(&0x0048_0000_u32.to_be_bytes());
            body.extend_from_slice(&0x0048_0000_u32.to_be_bytes());
            body.extend_from_slice(&[0; 4]);
            body.extend_from_slice(&1_u16.to_be_bytes());
            body.extend_from_slice(&[0; 32]); // compressor name
            body.extend_from_slice(&0x0018_u16.to_be_bytes());
            body.extend_from_slice(&0xFFFF_u16.to_be_bytes());
            push_box(&mut body, &config_box, config);
            Ok(box_bytes(&fourcc, &body))
        }
        SampleEntrySpec::Audio {
            codec,
            config,
            channels,
            sample_rate,
        } => {
            let fourcc: [u8; 4] = match codec {
                AudioCodec::Aac | AudioCodec::Mp3 => *b"mp4a",
                AudioCodec::Opus => *b"Opus",
                AudioCodec::Flac => *b"fLaC",
                AudioCodec::Alac => *b"alac",
            };
            let mut body = Vec::with_capacity(28 + config.len() + 8);
            body.extend_from_slice(&[0; 6]);
            body.extend_from_slice(&1_u16.to_be_bytes());
            body.extend_from_slice(&[0; 8]); // version/revision/vendor
            body.extend_from_slice(&channels.to_be_bytes());
            body.extend_from_slice(&16_u16.to_be_bytes());
            body.extend_from_slice(&0_u16.to_be_bytes());
            body.extend_from_slice(&0_u16.to_be_bytes());
            let rate_field = if *sample_rate <= 0xFFFF {
                sample_rate << 16
            } else {
                0
            };
            body.extend_from_slice(&rate_field.to_be_bytes());
            match codec {
                AudioCodec::Aac | AudioCodec::Mp3 => push_box(&mut body, b"esds", config),
                AudioCodec::Opus => push_box(&mut body, b"dOps", config),
                AudioCodec::Flac => push_box(&mut body, b"dfLa", config),
                AudioCodec::Alac => body.extend_from_slice(config),
            }
            Ok(box_bytes(&fourcc, &body))
        }
    }
}

fn build_meta(items: &[MetadataItem]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0_u32.to_be_bytes()); // version/flags
    push_box(&mut body, b"hdlr", &hdlr_body(*b"mdir"));
    let mut ilst_body = Vec::new();
    for item in items {
        if let Some(entry) = build_ilst_item(item) {
            ilst_body.extend_from_slice(&entry);
        }
    }
    if !ilst_body.is_empty() {
        push_box(&mut body, b"ilst", &ilst_body);
    }
    body
}

fn known_meta_fourcc(name: &[u8]) -> Option<[u8; 4]> {
    let upper: Vec<u8> = name.iter().map(u8::to_ascii_uppercase).collect();
    Some(match upper.as_slice() {
        b"TITLE" => *b"\xa9nam",
        b"ARTIST" => *b"\xa9ART",
        b"ALBUM" => *b"\xa9alb",
        b"DATE" => *b"\xa9day",
        b"COMMENT" => *b"\xa9cmt",
        b"GENRE" => *b"\xa9gen",
        b"COMPOSER" => *b"\xa9wrt",
        b"ENCODER" | b"ENCODED BY" => *b"\xa9enc",
        b"COPYRIGHT" => *b"cprt",
        b"DESCRIPTION" => *b"desc",
        b"LYRICS" => *b"\xa9lyr",
        b"GROUPING" => *b"\xa9grp",
        b"CONDUCTOR" => *b"\xa9con",
        _ => return None,
    })
}

fn build_ilst_item(item: &MetadataItem) -> Option<Vec<u8>> {
    let MetadataKey::Named(key) = &item.key;
    let binary = matches!(item.scope, MetadataScope::Tag(scope) if scope.binary);
    let (indicator, payload): (u32, &[u8]) = if binary {
        (0, &item.data)
    } else if !item.value.is_empty() {
        (1, &item.value)
    } else if !item.data.is_empty() {
        (0, &item.data)
    } else {
        (1, &item.value)
    };
    let mut data_body = Vec::with_capacity(payload.len() + 8);
    data_body.extend_from_slice(&indicator.to_be_bytes());
    data_body.extend_from_slice(&0_u32.to_be_bytes());
    data_body.extend_from_slice(payload);
    let data_box = box_bytes(b"data", &data_body);
    // Recognized names win over the raw-fourcc shortcut so a four-byte name
    // such as `DATE` still resolves to `©day`; unmapped four-byte keys are
    // written verbatim.
    if let Some(fourcc) = known_meta_fourcc(key) {
        return Some(box_bytes(&fourcc, &data_box));
    }
    if key.len() == 4 {
        let fourcc: [u8; 4] = key.as_slice().try_into().ok()?;
        return Some(box_bytes(&fourcc, &data_box));
    }
    let mut body = Vec::new();
    let mean = full_box(b"mean", 0, b"com.apple.iTunes");
    body.extend_from_slice(&mean);
    body.extend_from_slice(&full_box(b"name", 0, key));
    body.extend_from_slice(&data_box);
    Some(box_bytes(b"----", &body))
}

fn build_chpl(chapters: &[crate::Chapter]) -> Result<Vec<u8>, Error> {
    // Nero `chpl`: version 1, 4 reserved bytes, a u8 entry count, then each
    // entry as start in 100 ns units (u64) + title length (u8) + title.
    const HUNDRED_NS_PER_SECOND: i128 = 10_000_000;
    let count = chapters.len().min(usize::from(u8::MAX));
    let mut body = Vec::new();
    body.push(1); // version
    body.extend_from_slice(&[0; 3]);
    body.extend_from_slice(&0_u32.to_be_bytes()); // reserved
    body.push(u8::try_from(count).unwrap_or(u8::MAX));
    for chapter in chapters.iter().take(count) {
        let start =
            Seconds::from_unsigned_ticks(chapter.start, 1, i128::from(chapter.timescale.max(1)))
                .to_ticks_rounded(HUNDRED_NS_PER_SECOND);
        let start = u64::try_from(start)
            .map_err(|_| Error::invalid("chapter start exceeds the chpl range"))?;
        body.extend_from_slice(&start.to_be_bytes());
        let title = chapter.title.as_bytes();
        let mut take = title.len().min(usize::from(u8::MAX));
        // Never split a multi-byte UTF-8 title.
        while take > 0 && !chapter.title.is_char_boundary(take) {
            take -= 1;
        }
        body.push(u8::try_from(take).unwrap_or(0));
        body.extend_from_slice(&title[..take]);
    }
    Ok(body)
}
