//! ADTS AAC demuxer and `fc-aac` decoder wrapper.

use std::io::{Read, Seek, SeekFrom};

use fc_aac::{AacDecoder, parse_adts};

use crate::error::{Error, Result};
use crate::model::{
    AudioBuffer, AudioCodec, AudioParams, Packet, PcmSamples, Track, alloc_bytes, id3v2_tag_len,
    read_some_retry, read_some_retry_partial,
};

const MAX_ADTS_FRAME_BYTES: usize = 8192;

/// Streaming ADTS AAC demuxer (skips optional leading `ID3v2` tag).
pub struct AdtsDemuxer<R> {
    reader: R,
    tracks: [Track; 1],
    buf: Vec<u8>,
    buf_pos: usize,
    eof: bool,
    pts: u64,
}

impl<R: Read + Seek> AdtsDemuxer<R> {
    /// Opens an ADTS AAC stream positioned at byte 0.
    ///
    /// # Errors
    /// Returns [`Error`] if no valid ADTS header follows an optional `ID3v2` tag.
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
        let mut buf = alloc_bytes(65_536, 65_536, "ADTS initial read")?;
        let n = read_some_retry(&mut reader, &mut buf)?;
        buf.truncate(n);
        if buf.len() < 7 {
            return Err(Error::invalid("ADTS AAC stream truncated"));
        }
        let hdr = parse_adts(&buf).map_err(|err| Error::invalid(format!("{err}")))?;
        if hdr.channels > 7 {
            return Err(Error::unsupported("reserved AAC channel configuration"));
        }
        let params = AudioParams {
            codec: AudioCodec::Aac,
            sample_rate: Some(hdr.sample_rate),
            channels: crate::model::aac_channel_count(hdr.channels),
            bits_per_sample: None,
            sample_format: None,
            extra_data: Vec::new(),
            frames_per_packet: None,
        };
        Ok(Self {
            reader,
            tracks: [Track {
                id: 0,
                params,
                num_frames: None,
            }],
            buf,
            buf_pos: 0,
            eof: n == 0,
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
        let old_len = self.buf.len();
        let want = 65_536_usize;
        self.buf
            .try_reserve(want)
            .map_err(|_| Error::limit("failed to grow ADTS read buffer"))?;
        self.buf.resize(old_len + want, 0);
        let (got, read_err) = read_some_retry_partial(&mut self.reader, &mut self.buf[old_len..]);
        self.buf.truncate(old_len + got);
        if let Some(err) = read_err {
            return Err(Error::Io(err));
        }
        if got == 0 {
            self.eof = true;
        }
        Ok(())
    }

    /// Reads the next complete ADTS frame.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] on malformed headers or trailing truncation.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        loop {
            if self.buf.len().saturating_sub(self.buf_pos) < MAX_ADTS_FRAME_BYTES && !self.eof {
                self.refill()?;
            }
            let avail = &self.buf[self.buf_pos..];
            if avail.is_empty() {
                return Ok(None);
            }
            if avail.len() < 7 {
                return Err(Error::invalid("truncated ADTS frame at EOF"));
            }
            let hdr = parse_adts(avail).map_err(|err| Error::invalid(format!("{err}")))?;
            if hdr.frame_length > avail.len() {
                if self.eof {
                    return Err(Error::invalid("truncated ADTS frame payload at EOF"));
                }
                self.refill()?;
                continue;
            }
            let mut data = Vec::new();
            data.try_reserve_exact(hdr.frame_length)
                .map_err(|_| Error::limit("failed to allocate ADTS packet"))?;
            data.extend_from_slice(&avail[..hdr.frame_length]);
            self.buf_pos += hdr.frame_length;
            let raw_blocks = u64::from(avail[6] & 0x03);
            let duration = 1024_u64.saturating_mul(raw_blocks.saturating_add(1));
            let pts = self.pts;
            self.pts = self.pts.saturating_add(duration);
            return Ok(Some(Packet {
                track_id: 0,
                pts,
                duration,
                data,
            }));
        }
    }
}

/// AAC-LC packet decoder wrapping `fc_aac::AacDecoder`.
pub struct AacPacketDecoder {
    inner: AacDecoder,
    sample_rate: u32,
    channels: u16,
}

impl AacPacketDecoder {
    /// Builds an AAC decoder from track parameters. Raw MP4/M4A tracks carry an
    /// `AudioSpecificConfig` in `extra_data`; ADTS tracks leave it empty.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] or [`Error::Unsupported`] for bad configs.
    pub fn new(params: &AudioParams) -> Result<Self> {
        let inner = if params.extra_data.is_empty() {
            AacDecoder::new()
        } else {
            AacDecoder::with_config_bytes(&params.extra_data).map_err(|err| match err {
                fc_aac::Error::Unsupported(m) => Error::unsupported(m),
                other => Error::invalid(format!("{other}")),
            })?
        };
        Ok(Self {
            inner,
            sample_rate: params.sample_rate.unwrap_or(0),
            channels: params.channels.unwrap_or(0),
        })
    }

    /// Decodes one ADTS frame or raw AAC access unit into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] or [`Error::Unsupported`] on decode errors.
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        match self.inner.decode(data, None) {
            Ok(decoded) => {
                self.sample_rate = decoded.sample_rate;
                self.channels = decoded.channels;
                out.sample_rate = decoded.sample_rate;
                out.channels = decoded.channels;
                out.samples = PcmSamples::F32(decoded.samples);
                Ok(())
            }
            Err(fc_aac::Error::Again) => {
                out.clear(self.sample_rate, self.channels);
                Ok(())
            }
            Err(fc_aac::Error::Unsupported(m)) => Err(Error::unsupported(m)),
            Err(other) => Err(Error::invalid(format!("AAC decode error: {other}"))),
        }
    }
}
