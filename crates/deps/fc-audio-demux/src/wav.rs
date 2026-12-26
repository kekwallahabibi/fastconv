//! RIFF/WAVE demuxer (PCM int 8/16/24/32, IEEE float 32/64, A-law, mu-law,
//! and `WAVE_FORMAT_EXTENSIBLE`).

use std::io::{Read, Seek, SeekFrom};

use crate::error::{Error, Result};
use crate::model::{
    AudioCodec, AudioParams, AudioSampleFormat, Packet, Track, alloc_bytes, read_exact_retry,
    read_some_retry,
};

const MAX_FMT_BYTES: usize = 64 * 1024;
const MAX_CHUNKS: usize = 100_000;
/// Target frames per emitted PCM packet (small enough for low memory, large
/// enough to amortize dispatch overhead).
const FRAMES_PER_PACKET: u64 = 4096;

const FORMAT_PCM: u16 = 0x0001;
const FORMAT_IEEE_FLOAT: u16 = 0x0003;
const FORMAT_ALAW: u16 = 0x0006;
const FORMAT_MULAW: u16 = 0x0007;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_ALAW: [u8; 16] = [
    0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_MULAW: [u8; 16] = [
    0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Streaming RIFF/WAVE demuxer.
pub struct WavDemuxer<R> {
    reader: R,
    tracks: [Track; 1],
    frame_bytes: u64,
    data_remaining: u64,
    pts: u64,
    short_eof: bool,
}

impl<R: Read + Seek> WavDemuxer<R> {
    /// Opens a RIFF/WAVE stream positioned at byte 0.
    ///
    /// # Errors
    /// Returns [`Error`] for malformed headers, missing `fmt `/`data`, or
    /// unsupported format tags.
    #[allow(
        clippy::too_many_lines,
        reason = "sequential RIFF/RF64 chunk walk with ds64 size resolution"
    )]
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut riff = [0_u8; 12];
        read_exact_retry(&mut reader, &mut riff)?;
        if (&riff[..4] != b"RIFF" && &riff[..4] != b"RF64") || &riff[8..12] != b"WAVE" {
            return Err(Error::invalid("not a RIFF/WAVE stream"));
        }
        let riff_size32 = u32::from_le_bytes([riff[4], riff[5], riff[6], riff[7]]);
        let mut riff_end = u64::from(riff_size32)
            .checked_add(8)
            .ok_or_else(|| Error::invalid("RIFF chunk size overflow"))?
            .min(file_len);

        let mut fmt: Option<ParsedFmt> = None;
        let mut data_span: Option<(u64, u64)> = None;
        let mut ds64: Option<(u64, u64)> = None;
        let mut pos = 12_u64;
        for _ in 0..MAX_CHUNKS {
            if pos.saturating_add(8) > riff_end {
                break;
            }
            reader.seek(SeekFrom::Start(pos))?;
            let mut chdr = [0_u8; 8];
            if read_some_retry(&mut reader, &mut chdr)? < 8 {
                break;
            }
            let id = [chdr[0], chdr[1], chdr[2], chdr[3]];
            let size = u64::from(u32::from_le_bytes([chdr[4], chdr[5], chdr[6], chdr[7]]));
            let payload_start = pos
                .checked_add(8)
                .ok_or_else(|| Error::invalid("WAV chunk offset overflow"))?;
            let available = file_len.saturating_sub(payload_start);
            if &id == b"ds64" {
                if size >= 16 && available >= 16 {
                    let mut ds = [0_u8; 16];
                    if read_some_retry(&mut reader, &mut ds)? == 16 {
                        let riff64 = u64::from_le_bytes(ds[0..8].try_into().unwrap_or([0; 8]));
                        let data64 = u64::from_le_bytes(ds[8..16].try_into().unwrap_or([0; 8]));
                        ds64 = Some((riff64, data64));
                        if riff_size32 == 0xFFFF_FFFF {
                            // A zeroed ds64 (non-seekable RF64 capture) means
                            // unknown length: keep the EOF bound.
                            riff_end = if riff64 == 0 {
                                file_len
                            } else {
                                riff64.saturating_add(8).min(file_len)
                            };
                        }
                    }
                }
            } else if &id == b"fmt " {
                let len = usize::try_from(size)
                    .map_err(|_| Error::limit("WAV fmt chunk size overflow"))?;
                let bytes = alloc_bytes(len, MAX_FMT_BYTES, "WAV fmt chunk")?;
                let mut buf = bytes;
                read_exact_retry(&mut reader, &mut buf)?;
                fmt = Some(parse_fmt(&buf)?);
            } else if &id == b"data" {
                let effective = if size == 0xFFFF_FFFF {
                    match ds64 {
                        Some((_, data64)) if data64 > 0 => {
                            if data64 > available {
                                return Err(Error::invalid("RF64 data chunk extends past EOF"));
                            }
                            data64
                        }
                        // Finalized ds64 (nonzero riffSize) with dataSize 0
                        // is an explicit empty data chunk; only the fully
                        // zeroed capture placeholder falls back to EOF.
                        Some((riff64, 0)) if riff64 > 0 => 0,
                        _ => available,
                    }
                } else if size > available {
                    return Err(Error::invalid("WAV data chunk extends past EOF"));
                } else {
                    size
                };
                data_span = Some((payload_start, effective));
                if fmt.is_some() {
                    break;
                }
            }
            let step_size = if &id == b"data" && size == 0xFFFF_FFFF {
                match ds64 {
                    Some((_, data64)) if data64 > 0 => data64,
                    Some((riff64, 0)) if riff64 > 0 => 0,
                    _ => available,
                }
            } else {
                size
            };
            let padded = step_size.saturating_add(step_size & 1);
            pos = payload_start
                .checked_add(padded)
                .ok_or_else(|| Error::invalid("WAV chunk traversal overflow"))?;
            if pos > file_len {
                break;
            }
        }

        let fmt = fmt.ok_or_else(|| Error::invalid("WAV stream missing fmt chunk"))?;
        let (data_offset, data_bytes) =
            data_span.ok_or_else(|| Error::invalid("WAV stream missing data chunk"))?;
        let frame_bytes = u64::from(fmt.block_align);
        let num_frames = data_bytes.checked_div(frame_bytes);
        let aligned_bytes = num_frames.unwrap_or(0).saturating_mul(frame_bytes);
        reader.seek(SeekFrom::Start(data_offset))?;

        let params = AudioParams {
            codec: fmt.codec,
            sample_rate: Some(fmt.sample_rate),
            channels: Some(fmt.channels),
            bits_per_sample: Some(fmt.bits_per_sample),
            sample_format: Some(fmt.sample_format),
            extra_data: Vec::new(),
            frames_per_packet: None,
        };
        Ok(Self {
            reader,
            tracks: [Track {
                id: 0,
                params,
                num_frames,
            }],
            frame_bytes,
            data_remaining: aligned_bytes,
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
            return Err(Error::invalid("truncated WAV data chunk at EOF"));
        }
        let frames_by_cap = (crate::model::MAX_PACKET_BYTES as u64 / self.frame_bytes).max(1);
        let chunk_target = FRAMES_PER_PACKET
            .min(frames_by_cap)
            .checked_mul(self.frame_bytes)
            .ok_or_else(|| Error::invalid("WAV packet size overflow"))?;
        let to_read = self.data_remaining.min(chunk_target);
        let len = usize::try_from(to_read).map_err(|_| Error::limit("WAV packet size overflow"))?;
        let mut data = alloc_bytes(len, crate::model::MAX_PACKET_BYTES, "WAV packet")?;
        let got = read_some_retry(&mut self.reader, &mut data)?;
        if got < len {
            self.short_eof = true;
        }
        let whole_frames = (got as u64) / self.frame_bytes;
        if whole_frames == 0 {
            return Err(Error::invalid("truncated WAV data chunk at EOF"));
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

struct ParsedFmt {
    codec: AudioCodec,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    sample_format: AudioSampleFormat,
    block_align: u16,
}

fn parse_fmt(bytes: &[u8]) -> Result<ParsedFmt> {
    if bytes.len() < 16 {
        return Err(Error::invalid("WAV fmt chunk shorter than 16 bytes"));
    }
    let tag = u16::from_le_bytes([bytes[0], bytes[1]]);
    let channels = u16::from_le_bytes([bytes[2], bytes[3]]);
    let sample_rate = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let block_align = u16::from_le_bytes([bytes[12], bytes[13]]);
    let bits = u16::from_le_bytes([bytes[14], bytes[15]]);
    if channels == 0 || sample_rate == 0 {
        return Err(Error::invalid("WAV has zero channels or sample rate"));
    }

    let (eff_tag, valid_bits) = if tag == FORMAT_EXTENSIBLE {
        if bytes.len() < 40 {
            return Err(Error::invalid("WAVE_FORMAT_EXTENSIBLE fmt chunk truncated"));
        }
        let cb_size = u16::from_le_bytes([bytes[16], bytes[17]]);
        if cb_size < 22 {
            return Err(Error::invalid("WAVE_FORMAT_EXTENSIBLE cbSize < 22"));
        }
        let valid = u16::from_le_bytes([bytes[18], bytes[19]]);
        let guid: [u8; 16] = bytes[24..40]
            .try_into()
            .map_err(|_| Error::invalid("invalid extensible GUID slice"))?;
        let mapped = if guid == KSDATAFORMAT_SUBTYPE_PCM {
            FORMAT_PCM
        } else if guid == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
            FORMAT_IEEE_FLOAT
        } else if guid == KSDATAFORMAT_SUBTYPE_ALAW {
            FORMAT_ALAW
        } else if guid == KSDATAFORMAT_SUBTYPE_MULAW {
            FORMAT_MULAW
        } else {
            return Err(Error::unsupported(
                "unsupported WAVE_FORMAT_EXTENSIBLE sub-format GUID",
            ));
        };
        if valid > bits {
            return Err(Error::invalid(
                "WAVE_FORMAT_EXTENSIBLE valid bits exceed container bits",
            ));
        }
        let eff_bits = if valid > 0 { valid } else { bits };
        (mapped, eff_bits)
    } else {
        (tag, bits)
    };

    let (codec, sample_format, expected_bytes) = match (eff_tag, bits) {
        (FORMAT_PCM, 8) => (AudioCodec::PcmU8, AudioSampleFormat::U8, 1_u16),
        (FORMAT_PCM, 16) => (AudioCodec::PcmS16Le, AudioSampleFormat::S16, 2_u16),
        (FORMAT_PCM, 24) => (AudioCodec::PcmS24Le, AudioSampleFormat::S24, 3_u16),
        (FORMAT_PCM, 32) => (AudioCodec::PcmS32Le, AudioSampleFormat::S32, 4_u16),
        (FORMAT_IEEE_FLOAT, 32) => (AudioCodec::PcmF32Le, AudioSampleFormat::F32, 4_u16),
        (FORMAT_IEEE_FLOAT, 64) => (AudioCodec::PcmF64Le, AudioSampleFormat::F64, 8_u16),
        (FORMAT_ALAW, 8) => (AudioCodec::PcmALaw, AudioSampleFormat::S16, 1_u16),
        (FORMAT_MULAW, 8) => (AudioCodec::PcmMuLaw, AudioSampleFormat::S16, 1_u16),
        _ => {
            return Err(Error::unsupported(format!(
                "unsupported WAV format tag 0x{eff_tag:04x} with {bits} bits/sample"
            )));
        }
    };

    let min_block_align = channels
        .checked_mul(expected_bytes)
        .ok_or_else(|| Error::invalid("WAV block_align overflow"))?;
    if block_align != min_block_align {
        return Err(Error::invalid(format!(
            "WAV block_align {block_align} does not match expected {min_block_align}"
        )));
    }
    Ok(ParsedFmt {
        codec,
        sample_rate,
        channels,
        bits_per_sample: valid_bits,
        sample_format,
        block_align,
    })
}
