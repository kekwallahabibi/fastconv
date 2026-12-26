//! RFC 9639 FLAC decoder and native `.flac` stream demuxer.

use std::io::{Read, Seek, SeekFrom};

use crate::bits::BitReaderMsb;
use crate::error::{Error, Result};
use crate::model::{
    AudioBuffer, AudioCodec, AudioParams, AudioSampleFormat, Packet, Track, alloc_bytes,
    id3v2_tag_len, read_some_retry, read_some_retry_partial,
};

const MAX_BLOCK_SIZE: usize = 65_535;
const MAX_CHANNELS: usize = 8;
const MAX_METADATA_SKIP: u64 = 64 * 1024 * 1024;
const STREAM_BUF_INIT: usize = 65_536;
const STREAM_BUF_CAP: usize = 16 * 1024 * 1024;

/// Parsed 34-byte FLAC `STREAMINFO` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamInfo {
    pub min_block_size: u16,
    pub max_block_size: u16,
    pub min_frame_size: u32,
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub total_samples: u64,
    pub md5: [u8; 16],
}

/// Parses a raw 34-byte FLAC `STREAMINFO` metadata block body.
///
/// # Errors
/// Returns [`Error::InvalidData`] if length is not 34 or fields are invalid.
pub fn parse_streaminfo(data: &[u8]) -> Result<StreamInfo> {
    if data.len() != 34 {
        return Err(Error::invalid(format!(
            "FLAC STREAMINFO must be 34 bytes, got {}",
            data.len()
        )));
    }
    let min_block_size = u16::from_be_bytes([data[0], data[1]]);
    let max_block_size = u16::from_be_bytes([data[2], data[3]]);
    let min_frame_size =
        (u32::from(data[4]) << 16) | (u32::from(data[5]) << 8) | u32::from(data[6]);
    let max_frame_size =
        (u32::from(data[7]) << 16) | (u32::from(data[8]) << 8) | u32::from(data[9]);
    let packed = u64::from_be_bytes([
        data[10], data[11], data[12], data[13], data[14], data[15], data[16], data[17],
    ]);
    let sample_rate = u32::try_from(packed >> 44).unwrap_or(0);
    let channels = u16::try_from(((packed >> 41) & 0x07) + 1).unwrap_or(0);
    let bits_per_sample = u16::try_from(((packed >> 36) & 0x1F) + 1).unwrap_or(0);
    let total_samples = packed & 0x0F_FFFF_FFFF;
    if sample_rate == 0 || channels == 0 || usize::from(channels) > MAX_CHANNELS {
        return Err(Error::invalid("invalid FLAC STREAMINFO rate or channels"));
    }
    if !(4..=32).contains(&bits_per_sample) {
        return Err(Error::invalid("invalid FLAC STREAMINFO bit depth"));
    }
    let mut md5 = [0_u8; 16];
    md5.copy_from_slice(&data[18..34]);
    Ok(StreamInfo {
        min_block_size,
        max_block_size,
        min_frame_size,
        max_frame_size,
        sample_rate,
        channels,
        bits_per_sample,
        total_samples,
        md5,
    })
}

/// Native `.flac` stream demuxer.
pub struct FlacDemuxer<R> {
    reader: R,
    tracks: [Track; 1],
    decoder: FlacDecoder,
    scratch_buf: AudioBuffer,
    buf: Vec<u8>,
    buf_pos: usize,
    eof: bool,
    pts: u64,
}

impl<R: Read + Seek> FlacDemuxer<R> {
    /// Opens a native FLAC stream positioned at byte 0.
    ///
    /// # Errors
    /// Returns [`Error`] for missing `fLaC` marker, invalid metadata blocks, or
    /// missing `STREAMINFO`.
    #[allow(
        clippy::too_many_lines,
        reason = "linear ID3v2 skip + fLaC magic + metadata block walk"
    )]
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        let mut start = 0_u64;
        for _ in 0..8 {
            if start.saturating_add(10) > file_len {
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
                if next > file_len {
                    return Err(Error::invalid("ID3v2 tag extends past EOF"));
                }
                start = next;
            } else {
                break;
            }
        }
        reader.seek(SeekFrom::Start(start))?;
        let mut magic = [0_u8; 4];
        if read_some_retry(&mut reader, &mut magic)? < 4 || &magic != b"fLaC" {
            return Err(Error::invalid("not a native FLAC stream"));
        }

        let mut streaminfo_bytes: Option<[u8; 34]> = None;
        let mut pos = start + 4;
        let mut skipped = 0_u64;
        loop {
            if pos.saturating_add(4) > file_len {
                return Err(Error::invalid("truncated FLAC metadata block header"));
            }
            let mut bh = [0_u8; 4];
            if read_some_retry(&mut reader, &mut bh)? < 4 {
                return Err(Error::invalid(
                    "unexpected EOF reading FLAC metadata header",
                ));
            }
            let is_last = (bh[0] & 0x80) != 0;
            let block_type = bh[0] & 0x7F;
            let block_len = (u64::from(bh[1]) << 16) | (u64::from(bh[2]) << 8) | u64::from(bh[3]);
            pos = pos.saturating_add(4);
            if pos.saturating_add(block_len) > file_len {
                return Err(Error::invalid("FLAC metadata block extends past EOF"));
            }
            if block_type == 0 {
                if block_len != 34 {
                    return Err(Error::invalid("FLAC STREAMINFO block length is not 34"));
                }
                let mut si = [0_u8; 34];
                if read_some_retry(&mut reader, &mut si)? < 34 {
                    return Err(Error::invalid("truncated FLAC STREAMINFO block"));
                }
                streaminfo_bytes = Some(si);
            } else {
                skipped = skipped.saturating_add(block_len);
                if skipped > MAX_METADATA_SKIP {
                    return Err(Error::limit("FLAC metadata exceeds cap"));
                }
                reader.seek(SeekFrom::Start(pos.saturating_add(block_len)))?;
            }
            pos = pos.saturating_add(block_len);
            if is_last {
                break;
            }
        }

        let si_bytes =
            streaminfo_bytes.ok_or_else(|| Error::invalid("FLAC missing STREAMINFO block"))?;
        let info = parse_streaminfo(&si_bytes)?;
        let decoder = FlacDecoder::new(&si_bytes)?;
        let sample_format = if info.bits_per_sample <= 16 {
            AudioSampleFormat::S16
        } else if info.bits_per_sample <= 24 {
            AudioSampleFormat::S24
        } else {
            AudioSampleFormat::S32
        };
        let params = AudioParams {
            codec: AudioCodec::Flac,
            sample_rate: Some(info.sample_rate),
            channels: Some(info.channels),
            bits_per_sample: Some(info.bits_per_sample),
            sample_format: Some(sample_format),
            extra_data: si_bytes.to_vec(),
            frames_per_packet: (info.max_block_size > 0).then_some(u32::from(info.max_block_size)),
        };
        Ok(Self {
            reader,
            tracks: [Track {
                id: 0,
                params,
                num_frames: (info.total_samples > 0).then_some(info.total_samples),
            }],
            decoder,
            scratch_buf: AudioBuffer::new(),
            buf: Vec::new(),
            buf_pos: 0,
            eof: false,
            pts: 0,
        })
    }

    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn compact(&mut self) {
        if self.buf_pos == 0 {
            return;
        }
        let rem = self.buf.len().saturating_sub(self.buf_pos);
        if rem == 0 {
            self.buf.clear();
        } else {
            self.buf.copy_within(self.buf_pos.., 0);
            self.buf.truncate(rem);
        }
        self.buf_pos = 0;
    }

    fn refill(&mut self) -> Result<usize> {
        if self.eof {
            return Ok(0);
        }
        self.compact();
        if self.buf.len() >= STREAM_BUF_CAP {
            return Err(Error::limit("FLAC frame exceeds streaming buffer cap"));
        }
        let room = STREAM_BUF_CAP - self.buf.len();
        let want = STREAM_BUF_INIT.min(room);
        let old_len = self.buf.len();
        self.buf
            .try_reserve(want)
            .map_err(|_| Error::limit("failed to grow FLAC stream buffer"))?;
        self.buf.resize(old_len + want, 0);
        let (got, read_err) = read_some_retry_partial(&mut self.reader, &mut self.buf[old_len..]);
        self.buf.truncate(old_len + got);
        if let Some(err) = read_err {
            return Err(Error::Io(err));
        }
        if got == 0 {
            self.eof = true;
        }
        Ok(got)
    }

    /// Reads the next validated FLAC frame as a `Packet`.
    ///
    /// # Errors
    /// Returns [`Error`] on malformed frames, CRC mismatch, or I/O failures.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.buf.len().saturating_sub(self.buf_pos) < 16 && !self.eof {
            self.refill()?;
        }
        loop {
            let avail = &self.buf[self.buf_pos..];
            if avail.is_empty() {
                if self.eof {
                    if self.decoder.info.total_samples > 0
                        && self.pts < self.decoder.info.total_samples
                    {
                        return Err(Error::invalid("premature EOF in FLAC stream"));
                    }
                    return Ok(None);
                }
                if self.refill()? == 0 {
                    return Ok(None);
                }
                continue;
            }
            match self
                .decoder
                .decode_frame_from_slice(avail, &mut self.scratch_buf)
            {
                Ok((consumed, frames)) => {
                    let data = alloc_bytes(consumed, crate::model::MAX_PACKET_BYTES, "FLAC frame")?;
                    let mut out = data;
                    out.copy_from_slice(&avail[..consumed]);
                    self.buf_pos += consumed;
                    if self.buf_pos >= 65_536 || self.buf_pos == self.buf.len() {
                        self.compact();
                    }
                    let pts = self.pts;
                    self.pts = self.pts.saturating_add(frames as u64);
                    return Ok(Some(Packet {
                        track_id: 0,
                        pts,
                        duration: frames as u64,
                        data: out,
                    }));
                }
                Err(FlacFrameErr::Truncated) => {
                    if self.eof || self.refill()? == 0 {
                        return Err(Error::invalid("truncated FLAC frame at EOF"));
                    }
                }
                Err(FlacFrameErr::Fatal(err)) => return Err(err),
            }
        }
    }
}

fn truncated_or_fatal(err: Error) -> FlacFrameErr {
    match &err {
        Error::InvalidData(msg) if msg.contains("EOF") => FlacFrameErr::Truncated,
        _ => FlacFrameErr::Fatal(err),
    }
}

enum FlacFrameErr {
    Truncated,
    Fatal(Error),
}

/// RFC 9639 FLAC frame decoder for native streams, Ogg FLAC, and MKV/MP4 raw frames.
#[derive(Debug, Clone)]
pub struct FlacDecoder {
    info: StreamInfo,
    subframes: [Vec<i64>; MAX_CHANNELS],
}

impl FlacDecoder {
    /// Constructs a FLAC decoder from a raw 34-byte `STREAMINFO` block.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] if `streaminfo` is malformed.
    pub fn new(streaminfo: &[u8]) -> Result<Self> {
        let info = parse_streaminfo(streaminfo)?;
        Ok(Self {
            info,
            subframes: std::array::from_fn(|_| Vec::new()),
        })
    }

    #[must_use]
    pub const fn stream_info(&self) -> StreamInfo {
        self.info
    }

    /// Decodes one complete FLAC frame packet into `out`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid syntax, bad CRC-8/CRC-16, or allocation limits.
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        if data.is_empty() {
            out.clear(self.info.sample_rate, self.info.channels);
            return Ok(());
        }
        match self.decode_frame_from_slice(data, out) {
            Ok((_consumed, _frames)) => Ok(()),
            Err(FlacFrameErr::Truncated) => Err(Error::invalid("truncated FLAC frame packet")),
            Err(FlacFrameErr::Fatal(err)) => Err(err),
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single RFC 9639 frame header, subframe loop, CRC-16, decorrelation, and scaling path"
    )]
    fn decode_frame_from_slice(
        &mut self,
        data: &[u8],
        out: &mut AudioBuffer,
    ) -> std::result::Result<(usize, usize), FlacFrameErr> {
        if data.len() < 6 {
            return Err(FlacFrameErr::Truncated);
        }
        let mut br = BitReaderMsb::new(data);
        let sync = br.read_u32(14).map_err(|_| FlacFrameErr::Truncated)?;
        if sync != 0b11_1111_1111_1110 {
            return Err(FlacFrameErr::Fatal(Error::invalid("bad FLAC frame sync")));
        }
        let reserved0 = br.read_u32(1).map_err(|_| FlacFrameErr::Truncated)?;
        if reserved0 != 0 {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC frame header reserved bit is non-zero",
            )));
        }
        let _blocking_strategy = br.read_bit().map_err(|_| FlacFrameErr::Truncated)?;
        let bs_code = br.read_u32(4).map_err(|_| FlacFrameErr::Truncated)?;
        let sr_code = br.read_u32(4).map_err(|_| FlacFrameErr::Truncated)?;
        let ch_assign = br.read_u32(4).map_err(|_| FlacFrameErr::Truncated)?;
        let sample_bits_code = br.read_u32(3).map_err(|_| FlacFrameErr::Truncated)?;
        let reserved1 = br.read_u32(1).map_err(|_| FlacFrameErr::Truncated)?;
        if reserved1 != 0 {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC frame header trailing reserved bit is non-zero",
            )));
        }

        // UTF-8 coded frame or sample number (1..=7 bytes).
        read_utf8_uint(&mut br)?;

        let block_size = match bs_code {
            0 => {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "reserved FLAC block size code",
                )));
            }
            1 => 192_usize,
            2..=5 => 576_usize << (bs_code - 2),
            6 => br.read_u32(8).map_err(|_| FlacFrameErr::Truncated)? as usize + 1,
            7 => br.read_u32(16).map_err(|_| FlacFrameErr::Truncated)? as usize + 1,
            8..=15 => 256_usize << (bs_code - 8),
            _ => unreachable!(),
        };
        if block_size == 0 || block_size > MAX_BLOCK_SIZE {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC block size out of range",
            )));
        }

        let sample_rate = match sr_code {
            0 => self.info.sample_rate,
            1 => 88_200,
            2 => 176_400,
            3 => 192_000,
            4 => 8_000,
            5 => 16_000,
            6 => 22_050,
            7 => 24_000,
            8 => 32_000,
            9 => 44_100,
            10 => 48_000,
            11 => 96_000,
            12 => br.read_u32(8).map_err(|_| FlacFrameErr::Truncated)? * 1_000,
            13 => br.read_u32(16).map_err(|_| FlacFrameErr::Truncated)?,
            14 => br.read_u32(16).map_err(|_| FlacFrameErr::Truncated)? * 10,
            _ => {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "invalid FLAC sample rate code",
                )));
            }
        };
        if sample_rate == 0 {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC frame sample rate is zero",
            )));
        }

        let channels = match ch_assign {
            0..=7 => (ch_assign + 1) as usize,
            8..=10 => 2,
            _ => {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "reserved FLAC channel assignment",
                )));
            }
        };

        let bps: u16 = match sample_bits_code {
            0 => self.info.bits_per_sample,
            1 => 8,
            2 => 12,
            4 => 16,
            5 => 20,
            6 => 24,
            7 => 32,
            _ => {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "reserved FLAC sample size code",
                )));
            }
        };

        if channels != usize::from(self.info.channels)
            || sample_rate != self.info.sample_rate
            || usize::from(bps) != usize::from(self.info.bits_per_sample)
        {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC frame header differs from STREAMINFO",
            )));
        }

        let hdr_end = br.byte_pos();
        let stored_crc8 =
            u8::try_from(br.read_u32(8).map_err(|_| FlacFrameErr::Truncated)?).unwrap_or(0);
        if crc8(&data[..hdr_end]) != stored_crc8 {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC frame header CRC-8 mismatch",
            )));
        }

        // Decode each subframe into `self.subframes[ch]`.
        for (ch, buf) in self.subframes.iter_mut().enumerate().take(channels) {
            let side_extra = matches!((ch_assign, ch), (8 | 10, 1) | (9, 0));
            let sub_bps = u32::from(bps) + u32::from(side_extra);
            buf.clear();
            buf.try_reserve(block_size).map_err(|_| {
                FlacFrameErr::Fatal(Error::limit("failed to reserve FLAC subframe buffer"))
            })?;
            decode_subframe(&mut br, block_size, sub_bps, buf)?;
        }

        // Zero-padded byte alignment before the CRC-16 footer.
        br.align_to_byte_zero().map_err(truncated_or_fatal)?;
        let crc16_pos = br.byte_pos();
        let stored_crc16 =
            u16::try_from(br.read_u32(16).map_err(|_| FlacFrameErr::Truncated)?).unwrap_or(0);
        if crc16(&data[..crc16_pos]) != stored_crc16 {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "FLAC frame footer CRC-16 mismatch",
            )));
        }
        let consumed = br.byte_pos();

        // Undo stereo decorrelation (RFC 9639 §4.2).
        if channels == 2 {
            let (left_slice, right_slice) = self.subframes.split_at_mut(1);
            let c0 = &mut left_slice[0];
            let c1 = &mut right_slice[0];
            match ch_assign {
                8 => {
                    // Left / Side: right = left - side
                    for (l, s) in c0.iter().zip(c1.iter_mut()) {
                        *s = l.wrapping_sub(*s);
                    }
                }
                9 => {
                    // Side / Right: left = side + right (subframe 0 is side!)
                    for (s, r) in c0.iter_mut().zip(c1.iter()) {
                        *s = s.wrapping_add(*r);
                    }
                }
                10 => {
                    // Mid / Side: mid = (mid << 1) | (side & 1)
                    for (m, s) in c0.iter_mut().zip(c1.iter_mut()) {
                        let mid = (*m << 1) | (*s & 1);
                        let side = *s;
                        *m = mid.wrapping_add(side) >> 1;
                        *s = mid.wrapping_sub(side) >> 1;
                    }
                }
                _ => {}
            }
        }

        let ch_u16 = u16::try_from(channels).unwrap_or(0);
        let total = block_size
            .checked_mul(channels)
            .ok_or_else(|| FlacFrameErr::Fatal(Error::invalid("FLAC output size overflow")))?;
        if bps <= 16 {
            let shift = 16_u32.saturating_sub(u32::from(bps));
            let dst = out
                .reset_i16(sample_rate, ch_u16, total)
                .map_err(FlacFrameErr::Fatal)?;
            for i in 0..block_size {
                for ch in 0..channels {
                    let s = self.subframes[ch][i] << shift;
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        dst[i * channels + ch] =
                            s.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
                    }
                }
            }
        } else {
            let shift = 32_u32.saturating_sub(u32::from(bps));
            let dst = out
                .reset_i32(sample_rate, ch_u16, total)
                .map_err(FlacFrameErr::Fatal)?;
            for i in 0..block_size {
                for ch in 0..channels {
                    let s = self.subframes[ch][i] << shift;
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        dst[i * channels + ch] =
                            s.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                    }
                }
            }
        }
        Ok((consumed, block_size))
    }
}

fn read_utf8_uint(br: &mut BitReaderMsb<'_>) -> std::result::Result<u64, FlacFrameErr> {
    let first = u8::try_from(br.read_u32(8).map_err(|_| FlacFrameErr::Truncated)?).unwrap_or(0);
    if first & 0x80 == 0 {
        return Ok(u64::from(first));
    }
    let lead = first.leading_ones() as usize;
    if !(2..=7).contains(&lead) {
        return Err(FlacFrameErr::Fatal(Error::invalid(
            "invalid FLAC UTF-8 frame number prefix",
        )));
    }
    let mask = if lead == 7 { 0_u8 } else { 0xFF_u8 >> lead };
    let mut value = u64::from(first & mask);
    for _ in 1..lead {
        let next = u8::try_from(br.read_u32(8).map_err(|_| FlacFrameErr::Truncated)?).unwrap_or(0);
        if (next & 0xC0) != 0x80 {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "invalid FLAC UTF-8 continuation byte",
            )));
        }
        value = (value << 6) | u64::from(next & 0x3F);
    }
    Ok(value)
}

#[allow(
    clippy::too_many_lines,
    reason = "constant/verbatim/fixed/LPC subframe decoding in one flat match"
)]
fn decode_subframe(
    br: &mut BitReaderMsb<'_>,
    block_size: usize,
    sub_bps: u32,
    out: &mut Vec<i64>,
) -> std::result::Result<(), FlacFrameErr> {
    let zero_pad = br.read_u32(1).map_err(|_| FlacFrameErr::Truncated)?;
    if zero_pad != 0 {
        return Err(FlacFrameErr::Fatal(Error::invalid(
            "FLAC subframe zero-padding bit is non-zero",
        )));
    }
    let kind = br.read_u32(6).map_err(|_| FlacFrameErr::Truncated)?;
    let has_wasted = br.read_bit().map_err(|_| FlacFrameErr::Truncated)?;
    let wasted_bits = if has_wasted {
        br.read_unary_zeros(sub_bps).map_err(truncated_or_fatal)? + 1
    } else {
        0
    };
    if wasted_bits >= sub_bps || sub_bps - wasted_bits > 33 {
        return Err(FlacFrameErr::Fatal(Error::invalid(
            "invalid FLAC wasted-bits count",
        )));
    }
    let bps = sub_bps - wasted_bits;

    match kind {
        0 => {
            // CONSTANT
            let sample = br.read_i64(bps).map_err(|_| FlacFrameErr::Truncated)?;
            out.resize(block_size, sample);
        }
        1 => {
            // VERBATIM
            for _ in 0..block_size {
                let sample = br.read_i64(bps).map_err(|_| FlacFrameErr::Truncated)?;
                out.push(sample);
            }
        }
        8..=12 => {
            // FIXED predictor, order 0..=4
            let order = (kind & 0x07) as usize;
            if order > block_size {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "FLAC FIXED order exceeds block size",
                )));
            }
            for _ in 0..order {
                out.push(br.read_i64(bps).map_err(|_| FlacFrameErr::Truncated)?);
            }
            decode_residuals(br, block_size, order, out)?;
            for i in order..block_size {
                let pred = match order {
                    0 => 0_i64,
                    1 => out[i - 1],
                    2 => 2_i64.wrapping_mul(out[i - 1]).wrapping_sub(out[i - 2]),
                    3 => 3_i64
                        .wrapping_mul(out[i - 1])
                        .wrapping_sub(3_i64.wrapping_mul(out[i - 2]))
                        .wrapping_add(out[i - 3]),
                    4 => 4_i64
                        .wrapping_mul(out[i - 1])
                        .wrapping_sub(6_i64.wrapping_mul(out[i - 2]))
                        .wrapping_add(4_i64.wrapping_mul(out[i - 3]))
                        .wrapping_sub(out[i - 4]),
                    _ => unreachable!(),
                };
                out[i] = out[i].wrapping_add(pred);
            }
        }
        32..=63 => {
            // LPC predictor, order 1..=32
            let order = (kind & 0x1F) as usize + 1;
            if order > block_size {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "FLAC LPC order exceeds block size",
                )));
            }
            for _ in 0..order {
                out.push(br.read_i64(bps).map_err(|_| FlacFrameErr::Truncated)?);
            }
            let prec_raw = br.read_u32(4).map_err(|_| FlacFrameErr::Truncated)?;
            if prec_raw == 15 {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "invalid FLAC LPC coefficient precision",
                )));
            }
            let precision = prec_raw + 1;
            let shift = br.read_i32(5).map_err(|_| FlacFrameErr::Truncated)?;
            if shift < 0 {
                return Err(FlacFrameErr::Fatal(Error::invalid(
                    "negative FLAC LPC shift is invalid",
                )));
            }
            let mut coeffs = [0_i64; 32];
            for coeff in &mut coeffs[..order] {
                *coeff = br
                    .read_i64(precision)
                    .map_err(|_| FlacFrameErr::Truncated)?;
            }
            decode_residuals(br, block_size, order, out)?;
            let shift_u = shift.cast_unsigned();
            for i in order..block_size {
                let mut sum = 0_i64;
                for (j, &c) in coeffs[..order].iter().enumerate() {
                    sum = sum.wrapping_add(c.wrapping_mul(out[i - 1 - j]));
                }
                // Exact arithmetic right shift per RFC 9639 (never round-to-nearest).
                out[i] = out[i].wrapping_add(sum >> shift_u);
            }
        }
        _ => {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "reserved FLAC subframe type",
            )));
        }
    }

    if wasted_bits > 0 {
        for s in out.iter_mut() {
            *s <<= wasted_bits;
        }
    }
    Ok(())
}

fn decode_residuals(
    br: &mut BitReaderMsb<'_>,
    block_size: usize,
    predictor_order: usize,
    out: &mut Vec<i64>,
) -> std::result::Result<(), FlacFrameErr> {
    let method = br.read_u32(2).map_err(|_| FlacFrameErr::Truncated)?;
    let (param_bits, escape_val) = match method {
        0 => (4_u32, 0x0F_u32),
        1 => (5_u32, 0x1F_u32),
        _ => {
            return Err(FlacFrameErr::Fatal(Error::invalid(
                "reserved FLAC residual coding method",
            )));
        }
    };
    let partition_order = br.read_u32(4).map_err(|_| FlacFrameErr::Truncated)?;
    let partitions = 1_usize << partition_order;
    if !block_size.is_multiple_of(partitions) {
        return Err(FlacFrameErr::Fatal(Error::invalid(
            "FLAC block size not divisible by partition count",
        )));
    }
    let part_samples = block_size >> partition_order;
    if part_samples < predictor_order {
        return Err(FlacFrameErr::Fatal(Error::invalid(
            "FLAC residual partition smaller than predictor order",
        )));
    }
    for p in 0..partitions {
        let count = if p == 0 {
            part_samples - predictor_order
        } else {
            part_samples
        };
        let rice_param = br
            .read_u32(param_bits)
            .map_err(|_| FlacFrameErr::Truncated)?;
        if rice_param == escape_val {
            let raw_bps = br.read_u32(5).map_err(|_| FlacFrameErr::Truncated)?;
            if raw_bps == 0 {
                out.resize(out.len() + count, 0);
            } else {
                for _ in 0..count {
                    out.push(br.read_i64(raw_bps).map_err(|_| FlacFrameErr::Truncated)?);
                }
            }
        } else {
            for _ in 0..count {
                let msbs = br.read_unary_zeros(1_000_000).map_err(truncated_or_fatal)?;
                let lsbs = if rice_param > 0 {
                    u64::from(
                        br.read_u32(rice_param)
                            .map_err(|_| FlacFrameErr::Truncated)?,
                    )
                } else {
                    0
                };
                let folded = (u64::from(msbs) << rice_param) | lsbs;
                let signed = (folded >> 1).cast_signed() ^ -((folded & 1).cast_signed());
                out.push(signed);
            }
        }
    }
    Ok(())
}

const CRC8_TABLE: [u8; 256] = {
    let mut table = [0_u8; 256];
    let mut i = 0;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let mut crc = i as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

const CRC16_TABLE: [u16; 256] = {
    let mut table = [0_u16; 256];
    let mut i = 0;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0_u8;
    for &b in data {
        crc = CRC8_TABLE[usize::from(crc ^ b)];
    }
    crc
}

fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0_u16;
    for &b in data {
        let idx = usize::from(((crc >> 8) as u8) ^ b);
        crc = (crc << 8) ^ CRC16_TABLE[idx];
    }
    crc
}
