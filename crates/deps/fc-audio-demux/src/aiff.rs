//! AIFF and AIFF-C demuxer (gated behind the `aiff` Cargo feature).

use std::io::{Read, Seek, SeekFrom};

use crate::error::{Error, Result};
use crate::model::{
    AudioCodec, AudioParams, AudioSampleFormat, Packet, Track, alloc_bytes, read_exact_retry,
    read_some_retry,
};

const MAX_COMM_BYTES: usize = 4096;
const MAX_CHUNKS: usize = 100_000;
const FRAMES_PER_PACKET: u64 = 4096;

/// Streaming AIFF / AIFF-C demuxer.
pub struct AiffDemuxer<R> {
    reader: R,
    tracks: [Track; 1],
    frame_bytes: u64,
    data_remaining: u64,
    pts: u64,
    short_eof: bool,
}

impl<R: Read + Seek> AiffDemuxer<R> {
    /// Opens an AIFF/AIFF-C stream positioned at byte 0.
    ///
    /// # Errors
    /// Returns [`Error`] for malformed headers, missing `COMM`/`SSND`, or
    /// unsupported compression types.
    #[allow(
        clippy::too_many_lines,
        reason = "sequential FORM header + COMM/SSND chunk walk"
    )]
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut form = [0_u8; 12];
        read_exact_retry(&mut reader, &mut form)?;
        if &form[..4] != b"FORM" {
            return Err(Error::invalid("not an AIFF FORM stream"));
        }
        let is_aifc = match &form[8..12] {
            b"AIFF" => false,
            b"AIFC" => true,
            _ => return Err(Error::invalid("FORM type is neither AIFF nor AIFC")),
        };
        let form_end = u64::from(u32::from_be_bytes([form[4], form[5], form[6], form[7]]))
            .checked_add(8)
            .ok_or_else(|| Error::invalid("AIFF FORM size overflow"))?
            .min(file_len);

        let mut comm: Option<ParsedComm> = None;
        let mut ssnd: Option<(u64, u64)> = None;
        let mut pos = 12_u64;
        for _ in 0..MAX_CHUNKS {
            if pos.saturating_add(8) > form_end {
                break;
            }
            reader.seek(SeekFrom::Start(pos))?;
            let mut chdr = [0_u8; 8];
            if read_some_retry(&mut reader, &mut chdr)? < 8 {
                break;
            }
            let id = [chdr[0], chdr[1], chdr[2], chdr[3]];
            let size = u64::from(u32::from_be_bytes([chdr[4], chdr[5], chdr[6], chdr[7]]));
            let payload_start = pos
                .checked_add(8)
                .ok_or_else(|| Error::invalid("AIFF chunk offset overflow"))?;
            let available = file_len.saturating_sub(payload_start);
            if &id == b"COMM" {
                let len = usize::try_from(size)
                    .map_err(|_| Error::limit("AIFF COMM chunk size overflow"))?;
                let mut buf = alloc_bytes(len, MAX_COMM_BYTES, "AIFF COMM chunk")?;
                read_exact_retry(&mut reader, &mut buf)?;
                comm = Some(parse_comm(&buf, is_aifc)?);
            } else if &id == b"SSND" {
                if size < 8 || available < 8 {
                    return Err(Error::invalid("AIFF SSND chunk shorter than 8 bytes"));
                }
                let mut ssnd_hdr = [0_u8; 8];
                read_exact_retry(&mut reader, &mut ssnd_hdr)?;
                let offset = u64::from(u32::from_be_bytes([
                    ssnd_hdr[0],
                    ssnd_hdr[1],
                    ssnd_hdr[2],
                    ssnd_hdr[3],
                ]));
                let data_start = payload_start
                    .checked_add(8)
                    .and_then(|base| base.checked_add(offset))
                    .ok_or_else(|| Error::invalid("AIFF SSND offset overflow"))?;
                let declared_pcm = size.saturating_sub(8).saturating_sub(offset);
                let avail_pcm = file_len.saturating_sub(data_start);
                ssnd = Some((data_start, declared_pcm.min(avail_pcm)));
                if comm.is_some() {
                    break;
                }
            }
            let padded = size.saturating_add(size & 1);
            pos = payload_start
                .checked_add(padded)
                .ok_or_else(|| Error::invalid("AIFF chunk traversal overflow"))?;
            if pos > file_len {
                break;
            }
        }

        let comm = comm.ok_or_else(|| Error::invalid("AIFF stream missing COMM chunk"))?;
        let bps = comm
            .codec
            .pcm_bytes_per_sample()
            .ok_or_else(|| Error::unsupported("AIFF non-PCM codec"))?;
        let frame_bytes = u64::from(comm.channels)
            .checked_mul(bps as u64)
            .ok_or_else(|| Error::invalid("AIFF frame size overflow"))?;
        let (data_start, data_bytes) = if comm.num_frames == 0 {
            ssnd.unwrap_or((0, 0))
        } else {
            ssnd.ok_or_else(|| Error::invalid("AIFF stream missing SSND chunk"))?
        };
        if comm.num_frames > 0 {
            let want = comm
                .num_frames
                .checked_mul(frame_bytes)
                .ok_or_else(|| Error::invalid("AIFF frame size overflow"))?;
            if data_bytes < want {
                return Err(Error::invalid("AIFF SSND chunk extends past EOF"));
            }
        }
        let avail_frames = data_bytes.checked_div(frame_bytes).unwrap_or(0);
        let num_frames = if comm.num_frames == 0 {
            avail_frames
        } else {
            comm.num_frames.min(avail_frames)
        };
        let data_remaining = num_frames.saturating_mul(frame_bytes);
        if data_remaining > 0 {
            reader.seek(SeekFrom::Start(data_start))?;
        }
        let params = AudioParams {
            codec: comm.codec,
            sample_rate: Some(comm.sample_rate),
            channels: Some(comm.channels),
            bits_per_sample: Some(comm.bits_per_sample),
            sample_format: Some(comm.sample_format),
            extra_data: Vec::new(),
            frames_per_packet: None,
        };
        Ok(Self {
            reader,
            tracks: [Track {
                id: 0,
                params,
                num_frames: Some(num_frames),
            }],
            frame_bytes,
            data_remaining,
            pts: 0,
            short_eof: false,
        })
    }

    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Reads the next chunk of raw PCM frames.
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::LimitExceeded`] on read/alloc failure.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.data_remaining == 0 || self.frame_bytes == 0 {
            return Ok(None);
        }
        if self.short_eof {
            return Err(Error::invalid("truncated AIFF SSND chunk at EOF"));
        }
        let frames_by_cap = (crate::model::MAX_PACKET_BYTES as u64 / self.frame_bytes).max(1);
        let chunk_target = FRAMES_PER_PACKET
            .min(frames_by_cap)
            .checked_mul(self.frame_bytes)
            .ok_or_else(|| Error::invalid("AIFF packet size overflow"))?;
        let to_read = self.data_remaining.min(chunk_target);
        let len =
            usize::try_from(to_read).map_err(|_| Error::limit("AIFF packet size overflow"))?;
        let mut data = alloc_bytes(len, crate::model::MAX_PACKET_BYTES, "AIFF packet")?;
        let got = read_some_retry(&mut self.reader, &mut data)?;
        if got < len {
            self.short_eof = true;
        }
        let whole_frames = (got as u64) / self.frame_bytes;
        if whole_frames == 0 {
            return Err(Error::invalid("truncated AIFF SSND chunk at EOF"));
        }
        let used = usize::try_from(whole_frames.saturating_mul(self.frame_bytes)).unwrap_or(0);
        data.truncate(used);
        self.data_remaining = self.data_remaining.saturating_sub(used as u64);
        let pts = self.pts;
        self.pts = self.pts.saturating_add(whole_frames);
        Ok(Some(Packet {
            track_id: 0,
            pts,
            duration: whole_frames,
            data,
        }))
    }
}

struct ParsedComm {
    codec: AudioCodec,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    sample_format: AudioSampleFormat,
    num_frames: u64,
}

fn parse_comm(bytes: &[u8], is_aifc: bool) -> Result<ParsedComm> {
    if bytes.len() < 18 {
        return Err(Error::invalid("AIFF COMM chunk shorter than 18 bytes"));
    }
    let channels = u16::from_be_bytes([bytes[0], bytes[1]]);
    let num_frames = u64::from(u32::from_be_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]));
    let sample_size = u16::from_be_bytes([bytes[6], bytes[7]]);
    let rate_bytes: [u8; 10] = bytes[8..18]
        .try_into()
        .map_err(|_| Error::invalid("invalid AIFF sample rate bytes"))?;
    let sample_rate = decode_ieee80_u32(rate_bytes)?;
    if channels == 0 || sample_rate == 0 {
        return Err(Error::invalid("AIFF has zero channels or sample rate"));
    }

    let compression: [u8; 4] = if is_aifc {
        if bytes.len() < 22 {
            return Err(Error::invalid("AIFF-C COMM chunk shorter than 22 bytes"));
        }
        [bytes[18], bytes[19], bytes[20], bytes[21]]
    } else {
        *b"NONE"
    };

    let (codec, sample_format, bits_per_sample) = match (&compression, sample_size) {
        (b"NONE", 8) => (AudioCodec::PcmS8, AudioSampleFormat::S16, 8),
        (b"NONE", 16) => (AudioCodec::PcmS16Be, AudioSampleFormat::S16, 16),
        (b"NONE", 24) => (AudioCodec::PcmS24Be, AudioSampleFormat::S24, 24),
        (b"NONE", 32) => (AudioCodec::PcmS32Be, AudioSampleFormat::S32, 32),
        (b"sowt", 16) => (AudioCodec::PcmS16Le, AudioSampleFormat::S16, 16),
        (b"sowt", 24) => (AudioCodec::PcmS24Le, AudioSampleFormat::S24, 24),
        (b"sowt", 32) => (AudioCodec::PcmS32Le, AudioSampleFormat::S32, 32),
        (b"fl32" | b"FL32", _) => (AudioCodec::PcmF32Be, AudioSampleFormat::F32, 32),
        (b"fl64" | b"FL64", _) => (AudioCodec::PcmF64Be, AudioSampleFormat::F64, 64),
        (b"alaw" | b"ALAW", _) => (AudioCodec::PcmALaw, AudioSampleFormat::S16, 8),
        (b"ulaw" | b"ULAW", _) => (AudioCodec::PcmMuLaw, AudioSampleFormat::S16, 8),
        _ => {
            return Err(Error::unsupported(format!(
                "unsupported AIFF compression {:?} with {sample_size} bits/sample",
                String::from_utf8_lossy(&compression)
            )));
        }
    };

    Ok(ParsedComm {
        codec,
        sample_rate,
        channels,
        bits_per_sample,
        sample_format,
        num_frames,
    })
}

/// Decodes an unsigned positive IEEE 754 binary80 extended-precision sample rate.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "IEEE 754 binary80 mantissa conversion rounded into validated u32 Hz range"
)]
fn decode_ieee80_u32(bytes: [u8; 10]) -> Result<u32> {
    let exp_raw = u16::from_be_bytes([bytes[0], bytes[1]]);
    if exp_raw & 0x8000 != 0 {
        return Err(Error::invalid("AIFF sample rate is negative"));
    }
    let mantissa = u64::from_be_bytes([
        bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
    ]);
    if exp_raw == 0 || mantissa == 0 {
        return Err(Error::invalid("AIFF sample rate is zero"));
    }
    let exp = i32::from(exp_raw) - 16_383 - 63;
    if exp >= 64 {
        return Err(Error::invalid("AIFF sample rate overflows u32"));
    }
    let value = (mantissa as f64) * 2_f64.powi(exp);
    if !value.is_finite() || value < 1.0 || value > f64::from(u32::MAX) {
        return Err(Error::invalid("AIFF sample rate out of range"));
    }
    Ok(value.round() as u32)
}
