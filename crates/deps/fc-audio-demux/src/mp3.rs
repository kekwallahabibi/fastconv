//! MPEG Layer III (MP3) demuxer and decoder wrapper built on `fc-mp3`.

use std::io::{Read, Seek, SeekFrom};

use fc_mp3::{Header, Mp3Decoder, parse_header};

use crate::error::{Error, Result};
use crate::model::{
    AudioBuffer, AudioCodec, AudioParams, Packet, Track, alloc_bytes, id3v2_tag_len,
    read_some_retry, read_some_retry_partial,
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
        let (got, read_err) = read_some_retry_partial(&mut self.reader, &mut self.buf[old_len..]);
        self.buf.truncate(old_len + got);
        if let Some(err) = read_err {
            return Err(Error::Io(err));
        }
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
                    let duration = if is_xing_frame(&data, hdr) {
                        0
                    } else {
                        hdr.samples_per_frame() as u64
                    };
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

fn xing_tag_offset(hdr: Header) -> usize {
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
    4 + usize::from(hdr.protected()) * 2 + side_info
}

fn is_xing_frame(frame: &[u8], hdr: Header) -> bool {
    let off = xing_tag_offset(hdr);
    frame
        .get(off..off + 4)
        .is_some_and(|tag| tag == b"Xing" || tag == b"Info")
}

/// Layer III decoder delay (528 + 1) every decoder adds on top of the
/// encoder delay stored in a LAME tag: the stored delay/padding exclude
/// it, so trimming raw decoded PCM must skip `delay + 529` leading frames
/// and drop only `padding - 529` trailing frames (`FFmpeg` mp3dec
/// convention). Well-formed LAME tags always carry `padding >= 529`.
const LAME_DECODER_DELAY: u64 = 529;

/// Parses LAME/Lavf encoder delay+padding (per-channel samples) from a
/// `Xing`/`Info` frame following `FFmpeg`'s mp3dec layout: after the `Xing` fields,
/// a 9-byte encoder version and 12 bytes of extension fields precede the
/// packed 12-bit delay / 12-bit padding pair.
fn parse_lame_pads(frame: &[u8], hdr: Header) -> Option<(u64, u64)> {
    let off = xing_tag_offset(hdr);
    if !is_xing_frame(frame, hdr) {
        return None;
    }
    let flags = u32::from_be_bytes(frame.get(off + 4..off + 8)?.try_into().ok()?);
    let mut pos = off + 8;
    if flags & 0x01 != 0 {
        pos += 4;
    }
    if flags & 0x02 != 0 {
        pos += 4;
    }
    if flags & 0x04 != 0 {
        pos += 100;
    }
    if flags & 0x08 != 0 {
        pos += 4;
    }
    let version = frame.get(pos..pos + 9)?;
    if !version.starts_with(b"LAME")
        && !version.starts_with(b"Lavf")
        && !version.starts_with(b"Lavc")
    {
        return None;
    }
    pos += 9 + 12;
    let b0 = *frame.get(pos)?;
    let b1 = *frame.get(pos + 1)?;
    let b2 = *frame.get(pos + 2)?;
    let v = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
    Some((u64::from(v >> 12), u64::from(v & 4095)))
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
            let (delay, padding) = parse_lame_pads(frame, hdr).unwrap_or((0, 0));
            // Count only: the decoder-delay 529 cancels between the
            // `delay + 529` lead trim and the `padding - 529` tail trim.
            let trimmed = total.saturating_sub(delay).saturating_sub(padding);
            return (trimmed > 0).then_some(trimmed);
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
    trim_start: u64,
    trim_end: u64,
    lame_parsed: bool,
    held: Vec<f32>,
}

impl Mp3PacketDecoder {
    #[must_use]
    pub fn new(params: &AudioParams) -> Self {
        Self {
            inner: Mp3Decoder::new(),
            sample_rate: params.sample_rate.unwrap_or(0),
            channels: params.channels.unwrap_or(0),
            trim_start: 0,
            trim_end: 0,
            lame_parsed: false,
            held: Vec::new(),
        }
    }

    /// Feeds one MP3 packet and decodes all ready frames into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if `fc-mp3` reports a malformed frame.
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        if !self.lame_parsed
            && let Some(hdr) = parse_header(data)
            && let Some((delay, padding)) = parse_lame_pads(data, hdr)
        {
            // Stored LAME pads exclude the decoder's inherent 529-frame
            // delay, which the raw decoder output still contains.
            self.trim_start = delay.saturating_add(LAME_DECODER_DELAY);
            self.trim_end = padding.saturating_sub(LAME_DECODER_DELAY);
            self.lame_parsed = true;
        }
        self.inner
            .feed(data)
            .map_err(|err| Error::invalid(format!("MP3 feed error: {err}")))?;
        self.drain_ready(out, false)
    }

    /// Drains any remaining frames buffered inside `fc-mp3`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if a buffered frame is malformed.
    pub fn flush(&mut self, out: &mut AudioBuffer) -> Result<()> {
        self.drain_ready(out, true)
    }

    fn drain_ready(&mut self, out: &mut AudioBuffer, flushing: bool) -> Result<()> {
        let mut collected: Vec<f32> = std::mem::take(&mut self.held);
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
        // LAME gapless trimming: drop encoder-delay samples from the front
        // and hold back (then on flush drop) encoder-padding samples.
        let channels = usize::from(self.channels.max(1));
        if self.trim_start > 0 && collected.len() >= channels {
            let have_frames = collected.len() / channels;
            let drop = have_frames.min(usize::try_from(self.trim_start).unwrap_or(usize::MAX));
            if drop > 0 {
                collected.drain(..drop * channels);
                self.trim_start -= drop as u64;
            }
        }
        if !flushing && self.trim_end > 0 && collected.len() >= channels {
            let have_frames = collected.len() / channels;
            let hold = have_frames.min(usize::try_from(self.trim_end).unwrap_or(usize::MAX));
            if hold > 0 {
                let split = collected.len() - hold * channels;
                self.held = collected.split_off(split);
            }
        } else if flushing && self.trim_end > 0 && collected.len() >= channels {
            let have_frames = collected.len() / channels;
            let drop = have_frames.min(usize::try_from(self.trim_end).unwrap_or(usize::MAX));
            if drop > 0 {
                let new_len = collected.len() - drop * channels;
                collected.truncate(new_len);
                self.trim_end -= drop as u64;
            }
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
