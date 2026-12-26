//! MPEG Layer III (MP3) demuxer and decoder wrapper built on `fc-mp3`.

use std::io::{Read, Seek, SeekFrom};

use fc_mp3::{Header, Mp3Decoder, parse_header};

use crate::error::{Error, Result};
use crate::model::{
    AudioBuffer, AudioCodec, AudioParams, Packet, Track, alloc_bytes, id3v2_tag_len,
    read_some_retry,
};

const MAX_SYNC_SCAN: usize = 256 * 1024;
const MAX_MP3_FRAME_BYTES: usize = 8192;

/// Streaming MPEG Layer III demuxer (skips ID3v2/ID3v1 tags and extracts
/// Xing/Info/VBRI frame counts when present).
pub struct Mp3Demuxer<R> {
    reader: R,
    tracks: [Track; 1],
    buf: Vec<u8>,
    buf_pos: usize,
    data_end: u64,
    file_pos: u64,
    eof: bool,
    pts: u64,
}

impl<R: Read + Seek> Mp3Demuxer<R> {
    /// Opens an MP3 stream positioned at byte 0.
    ///
    /// # Errors
    /// Returns [`Error`] if no valid MPEG Layer III frame header is found.
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        // Trim trailing 128-byte ID3v1 tag if present.
        let mut data_end = file_len;
        if file_len >= 128 {
            reader.seek(SeekFrom::Start(file_len - 128))?;
            let mut tag = [0_u8; 3];
            if read_some_retry(&mut reader, &mut tag)? == 3 && &tag == b"TAG" {
                data_end = file_len - 128;
            }
        }

        // Skip one or more leading ID3v2 tags without buffering their payload.
        let mut start = 0_u64;
        for _ in 0..8 {
            if start.saturating_add(10) > data_end {
                break;
            }
            reader.seek(SeekFrom::Start(start))?;
            let mut hdr = [0_u8; 10];
            if read_some_retry(&mut reader, &mut hdr)? < 10 {
                break;
            }
            if let Some(tag_len) = id3v2_tag_len(&hdr) {
                let next = start
                    .checked_add(tag_len)
                    .ok_or_else(|| Error::invalid("ID3v2 tag offset overflow"))?;
                if next > data_end {
                    return Err(Error::invalid("ID3v2 tag extends past EOF"));
                }
                start = next;
            } else {
                break;
            }
        }

        reader.seek(SeekFrom::Start(start))?;
        let scan_len = usize::try_from(data_end.saturating_sub(start))
            .unwrap_or(MAX_SYNC_SCAN)
            .min(MAX_SYNC_SCAN);
        let mut buf = alloc_bytes(scan_len, MAX_SYNC_SCAN, "MP3 sync scan")?;
        let n = read_some_retry(&mut reader, &mut buf)?;
        buf.truncate(n);
        let file_pos = start.saturating_add(n as u64);

        let (sync_off, first_hdr) = find_first_frame(&buf)
            .ok_or_else(|| Error::invalid("no valid MPEG Layer III frame found"))?;
        let frame_end = sync_off.saturating_add(first_hdr.frame_length());
        let first_frame = buf.get(sync_off..frame_end).unwrap_or(&[]);
        let num_frames = parse_vbr_frame_count(first_frame, first_hdr);

        let params = AudioParams {
            codec: AudioCodec::Mp3,
            sample_rate: Some(first_hdr.sample_rate()),
            channels: Some(first_hdr.channels()),
            bits_per_sample: None,
            sample_format: None,
            extra_data: Vec::new(),
            frames_per_packet: Some(u32::try_from(first_hdr.samples_per_frame()).unwrap_or(1152)),
        };
        Ok(Self {
            reader,
            tracks: [Track {
                id: 0,
                params,
                num_frames,
            }],
            buf,
            buf_pos: sync_off,
            data_end,
            file_pos,
            eof: file_pos >= data_end,
            pts: 0,
        })
    }

    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn refill(&mut self) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        if self.buf_pos > 0 {
            let rem = self.buf.len().saturating_sub(self.buf_pos);
            if rem == 0 {
                self.buf.clear();
            } else {
                self.buf.copy_within(self.buf_pos.., 0);
                self.buf.truncate(rem);
            }
            self.buf_pos = 0;
        }
        let rem = self.data_end.saturating_sub(self.file_pos);
        if rem == 0 {
            self.eof = true;
            return Ok(());
        }
        let want = usize::try_from(rem).unwrap_or(65_536).min(65_536);
        let old_len = self.buf.len();
        self.buf
            .try_reserve(want)
            .map_err(|_| Error::limit("failed to grow MP3 read buffer"))?;
        self.buf.resize(old_len + want, 0);
        let got = read_some_retry(&mut self.reader, &mut self.buf[old_len..])?;
        self.buf.truncate(old_len + got);
        self.file_pos = self.file_pos.saturating_add(got as u64);
        if got == 0 || self.file_pos >= self.data_end {
            self.eof = true;
        }
        Ok(())
    }

    /// Reads the next raw MPEG Layer III frame packet.
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::LimitExceeded`] on read/alloc errors.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        loop {
            if self.buf.len().saturating_sub(self.buf_pos) < MAX_MP3_FRAME_BYTES && !self.eof {
                self.refill()?;
            }
            let avail = &self.buf[self.buf_pos..];
            if avail.len() < 4 {
                return Ok(None);
            }
            if let Some(hdr) = parse_header(avail) {
                let flen = hdr.frame_length();
                if flen >= 4 && flen <= avail.len() {
                    let mut data = Vec::new();
                    data.try_reserve_exact(flen)
                        .map_err(|_| Error::limit("failed to allocate MP3 frame packet"))?;
                    data.extend_from_slice(&avail[..flen]);
                    self.buf_pos += flen;
                    let duration = hdr.samples_per_frame() as u64;
                    let pts = self.pts;
                    self.pts = self.pts.saturating_add(duration);
                    return Ok(Some(Packet {
                        track_id: 0,
                        pts,
                        duration,
                        data,
                    }));
                }
                if self.eof {
                    return Ok(None);
                }
                self.refill()?;
                continue;
            }
            self.buf_pos += 1;
        }
    }
}

fn find_first_frame(buf: &[u8]) -> Option<(usize, Header)> {
    let mut i = 0_usize;
    while i + 4 <= buf.len() {
        if let Some(hdr) = parse_header(&buf[i..]) {
            let next = i.saturating_add(hdr.frame_length());
            if next + 4 <= buf.len() {
                if let Some(hdr2) = parse_header(&buf[next..])
                    && hdr2.sample_rate() == hdr.sample_rate()
                {
                    return Some((i, hdr));
                }
            } else if next <= buf.len() {
                return Some((i, hdr));
            }
        }
        i += 1;
    }
    None
}

/// Extracts total decoded PCM frames from a Xing/Info or VBRI header frame.
fn parse_vbr_frame_count(frame: &[u8], hdr: Header) -> Option<u64> {
    let side_info = if hdr.is_mpeg1() {
        if hdr.channels() == 1 {
            17_usize
        } else {
            32_usize
        }
    } else if hdr.channels() == 1 {
        9_usize
    } else {
        17_usize
    };
    let xing_off = 4 + usize::from(hdr.protected()) * 2 + side_info;
    if let Some(tag) = frame.get(xing_off..xing_off + 4)
        && (tag == b"Xing" || tag == b"Info")
    {
        let flags = u32::from_be_bytes(frame.get(xing_off + 4..xing_off + 8)?.try_into().ok()?);
        if flags & 0x01 != 0 {
            let frames =
                u32::from_be_bytes(frame.get(xing_off + 8..xing_off + 12)?.try_into().ok()?);
            let total = u64::from(frames).saturating_mul(hdr.samples_per_frame() as u64);
            // Match `fc-mp3` decoding output (no LAME delay trimming yet).
            return (total > 0).then_some(total);
        }
    }
    let vbri_off = 4 + 32;
    if frame.get(vbri_off..vbri_off + 4) == Some(b"VBRI") {
        let frames = u32::from_be_bytes(frame.get(vbri_off + 14..vbri_off + 18)?.try_into().ok()?);
        let total = u64::from(frames).saturating_mul(hdr.samples_per_frame() as u64);
        return (total > 0).then_some(total);
    }
    None
}

/// Packet-oriented MP3 decoder wrapping `fc_mp3::Mp3Decoder`.
pub struct Mp3PacketDecoder {
    inner: Mp3Decoder,
    sample_rate: u32,
    channels: u16,
}

impl Mp3PacketDecoder {
    #[must_use]
    pub fn new(params: &AudioParams) -> Self {
        Self {
            inner: Mp3Decoder::new(),
            sample_rate: params.sample_rate.unwrap_or(0),
            channels: params.channels.unwrap_or(0),
        }
    }

    /// Feeds one MP3 packet and decodes all ready frames into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if `fc-mp3` reports a malformed frame.
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        self.inner
            .feed(data)
            .map_err(|err| Error::invalid(format!("MP3 feed error: {err}")))?;
        self.drain_ready(out)
    }

    /// Drains any remaining frames buffered inside `fc-mp3`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if a buffered frame is malformed.
    pub fn flush(&mut self, out: &mut AudioBuffer) -> Result<()> {
        self.drain_ready(out)
    }

    fn drain_ready(&mut self, out: &mut AudioBuffer) -> Result<()> {
        let mut collected: Vec<f32> = Vec::new();
        while let Some(frame) = self
            .inner
            .next_frame()
            .map_err(|err| Error::invalid(format!("MP3 decode error: {err}")))?
        {
            self.sample_rate = frame.sample_rate;
            self.channels = frame.channels;
            if collected.len() + frame.samples.len() > crate::model::MAX_FRAME_SAMPLES {
                return Err(Error::limit("decoded MP3 PCM exceeds sample cap"));
            }
            collected
                .try_reserve(frame.samples.len())
                .map_err(|_| Error::limit("failed to reserve decoded MP3 PCM buffer"))?;
            collected.extend_from_slice(&frame.samples);
        }
        if collected.is_empty() {
            out.clear(self.sample_rate, self.channels);
        } else {
            out.sample_rate = self.sample_rate;
            out.channels = self.channels;
            out.samples = crate::model::PcmSamples::F32(collected);
        }
        Ok(())
    }
}
