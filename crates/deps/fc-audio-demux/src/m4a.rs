//! ISO-BMFF (M4A/MP4/MOV) audio demuxer reusing `fc-containr`.

use std::io::{Read, Seek};

use fc_containr::{
    CodecConfig, TrackKind,
    mp4::{Demuxer, TrackPacketsIter},
};

use crate::error::{Error, Result};
use crate::flac::parse_streaminfo;
use crate::model::{
    AudioCodec, AudioParams, AudioSampleFormat, MAX_EXTRA_DATA_BYTES, Packet, Track,
};

/// ISO-BMFF audio demuxer backed by `fc_containr::mp4::Demuxer`.
pub struct M4aDemuxer<R: Read + Seek> {
    inner: Demuxer<R>,
    tracks: Vec<Track>,
    packet_iter: TrackPacketsIter,
    selected_id: u32,
}

impl<R: Read + Seek> M4aDemuxer<R> {
    /// Opens an ISO-BMFF file and exposes its audio tracks.
    ///
    /// # Errors
    /// Returns [`Error`] when the container has no `moov`, no audio track, or
    /// malformed codec configuration.
    pub fn open(reader: R) -> Result<Self> {
        let inner = Demuxer::open(reader).map_err(|err| Error::invalid(format!("{err}")))?;
        let mut tracks = Vec::new();
        let mut first_error: Option<Error> = None;
        for track in inner.tracks() {
            if track.kind != TrackKind::Audio {
                continue;
            }
            match track_audio_params(track) {
                Ok(params) => {
                    let num_frames = total_frames_from_track(track, &params);
                    tracks.push(Track {
                        id: track.id,
                        params,
                        num_frames,
                    });
                }
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
            }
        }
        let first = tracks.first().ok_or_else(|| {
            first_error.unwrap_or_else(|| {
                Error::invalid("ISO-BMFF container has no supported audio track")
            })
        })?;
        let selected_id = first.id;
        let packet_iter = inner
            .track_packets(selected_id)
            .map_err(|err| Error::invalid(format!("{err}")))?;
        Ok(Self {
            inner,
            tracks,
            packet_iter,
            selected_id,
        })
    }

    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Reads the next packet from the default audio track.
    ///
    /// # Errors
    /// Returns [`Error`] if payload reading fails.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        let Some(pkt_res) = self.packet_iter.next() else {
            return Ok(None);
        };
        let pkt = pkt_res.map_err(|err| Error::invalid(format!("{err}")))?;
        if pkt.data_len() > crate::model::MAX_PACKET_BYTES as u64 {
            return Err(Error::limit("MP4 audio packet exceeds cap"));
        }
        let mut data = Vec::new();
        self.inner
            .read_packet_into(&pkt, &mut data)
            .map_err(|err| Error::invalid(format!("{err}")))?;
        let pts = u64::try_from(pkt.pts.max(0)).unwrap_or(0);
        let duration = pkt.duration.unwrap_or(0);
        Ok(Some(Packet {
            track_id: self.selected_id,
            pts,
            duration,
            data,
        }))
    }
}

fn total_frames_from_track(track: &fc_containr::Track, params: &AudioParams) -> Option<u64> {
    let dur = track.duration?;
    let tb = track.timebase;
    if tb.num == 0 || tb.den == 0 {
        return None;
    }
    let rate = params.sample_rate?;
    let num = u128::from(dur)
        .checked_mul(u128::from(tb.num))?
        .checked_mul(u128::from(rate))?;
    let frames = num / u128::from(tb.den);
    u64::try_from(frames).ok()
}

#[allow(
    clippy::too_many_lines,
    reason = "flat sample-entry fourcc dispatch across mp4a/.mp3/alac/fLaC/PCM"
)]
fn track_audio_params(track: &fc_containr::Track) -> Result<AudioParams> {
    let entry = track
        .sample_entry()
        .ok_or_else(|| Error::invalid("MP4 audio track missing sample entry"))?;
    let audio = entry.audio.as_ref();
    let mut sample_rate = audio.map(|a| a.sample_rate).filter(|&r| r > 0);
    let mut channels = audio.map(|a| a.channels).filter(|&c| c > 0);
    let sample_size = audio.map(|a| a.sample_size).filter(|&b| b > 0);
    match entry.fourcc.as_bytes() {
        b"mp4a" => {
            let esds_bytes = match entry.codec_config.as_ref() {
                Some(CodecConfig::Esds(bytes)) => bytes.as_slice(),
                _ => return Err(Error::invalid("MP4 mp4a entry missing esds")),
            };
            let esds = parse_esds(esds_bytes)?;
            match esds.object_type_indication {
                0x40 => {
                    let asc = fc_aac::parse_audio_specific_config(&esds.decoder_specific_info)
                        .map_err(|err| Error::invalid(format!("invalid AAC ASC in esds: {err}")))?;
                    if asc.channels > 7 {
                        return Err(Error::unsupported("reserved AAC channel configuration"));
                    }
                    Ok(AudioParams {
                        codec: AudioCodec::Aac,
                        sample_rate: Some(asc.sample_rate),
                        channels: crate::model::aac_channel_count(asc.channels).or(channels),
                        bits_per_sample: None,
                        sample_format: None,
                        extra_data: esds.decoder_specific_info,
                        frames_per_packet: Some(1024),
                    })
                }
                0x69 | 0x6B => Ok(AudioParams {
                    codec: AudioCodec::Mp3,
                    sample_rate,
                    channels,
                    bits_per_sample: None,
                    sample_format: None,
                    extra_data: Vec::new(),
                    frames_per_packet: None,
                }),
                other => Err(Error::unsupported(format!(
                    "unsupported mp4a objectTypeIndication 0x{other:02x}"
                ))),
            }
        }
        b".mp3" => Ok(AudioParams {
            codec: AudioCodec::Mp3,
            sample_rate,
            channels,
            bits_per_sample: None,
            sample_format: None,
            extra_data: Vec::new(),
            frames_per_packet: None,
        }),
        b"alac" => {
            let raw = match entry.codec_config.as_ref() {
                Some(CodecConfig::Alac(bytes)) => bytes.as_slice(),
                _ => return Err(Error::invalid("MP4 alac entry missing magic cookie")),
            };
            // The `alac` child inside `stsd` is a FullBox: 4 bytes version/flags
            // followed by the 24-byte ALACSpecificConfig.
            let cookie = if raw.len() >= 28 {
                &raw[4..28]
            } else if raw.len() == 24 {
                &raw[..24]
            } else {
                return Err(Error::invalid("MP4 alac magic cookie truncated"));
            };
            let frame_len = u32::from_be_bytes([cookie[0], cookie[1], cookie[2], cookie[3]]);
            let bit_depth = u16::from(cookie[5]);
            let cookie_channels = u16::from(cookie[9]);
            let cookie_rate = u32::from_be_bytes([cookie[20], cookie[21], cookie[22], cookie[23]]);
            if cookie_rate > 0 {
                sample_rate = Some(cookie_rate);
            }
            if cookie_channels > 0 {
                channels = Some(cookie_channels);
            }
            let sample_format = if bit_depth <= 16 {
                AudioSampleFormat::S16
            } else if bit_depth <= 24 {
                AudioSampleFormat::S24
            } else {
                AudioSampleFormat::S32
            };
            Ok(AudioParams {
                codec: AudioCodec::Alac,
                sample_rate,
                channels,
                bits_per_sample: (bit_depth > 0).then_some(bit_depth),
                sample_format: Some(sample_format),
                extra_data: cookie.to_vec(),
                frames_per_packet: (frame_len > 0).then_some(frame_len),
            })
        }
        b"fLaC" => {
            let streaminfo = find_dfla_streaminfo(&entry.raw)
                .ok_or_else(|| Error::invalid("MP4 fLaC entry missing dfLa STREAMINFO"))?;
            let info = parse_streaminfo(&streaminfo)?;
            let sample_format = if info.bits_per_sample <= 16 {
                AudioSampleFormat::S16
            } else if info.bits_per_sample <= 24 {
                AudioSampleFormat::S24
            } else {
                AudioSampleFormat::S32
            };
            Ok(AudioParams {
                codec: AudioCodec::Flac,
                sample_rate: Some(info.sample_rate),
                channels: Some(info.channels),
                bits_per_sample: Some(info.bits_per_sample),
                sample_format: Some(sample_format),
                extra_data: streaminfo.to_vec(),
                frames_per_packet: None,
            })
        }
        b"sowt" => pcm_params(
            AudioCodec::PcmS16Le,
            AudioCodec::PcmS24Le,
            AudioCodec::PcmS32Le,
            sample_rate,
            channels,
            sample_size.unwrap_or(16),
        ),
        b"twos" => pcm_params(
            AudioCodec::PcmS16Be,
            AudioCodec::PcmS24Be,
            AudioCodec::PcmS32Be,
            sample_rate,
            channels,
            sample_size.unwrap_or(16),
        ),
        b"fl32" => Ok(AudioParams {
            codec: AudioCodec::PcmF32Be,
            sample_rate,
            channels,
            bits_per_sample: Some(32),
            sample_format: Some(AudioSampleFormat::F32),
            extra_data: Vec::new(),
            frames_per_packet: None,
        }),
        other => Err(Error::unsupported(format!(
            "unsupported MP4 audio sample entry {:?}",
            String::from_utf8_lossy(other)
        ))),
    }
}

fn pcm_params(
    c16: AudioCodec,
    c24: AudioCodec,
    c32: AudioCodec,
    sample_rate: Option<u32>,
    channels: Option<u16>,
    bits: u16,
) -> Result<AudioParams> {
    let (codec, sample_format) = match bits {
        16 => (c16, AudioSampleFormat::S16),
        24 => (c24, AudioSampleFormat::S24),
        32 => (c32, AudioSampleFormat::S32),
        _ => {
            return Err(Error::unsupported(format!(
                "unsupported MP4 PCM depth {bits}"
            )));
        }
    };
    Ok(AudioParams {
        codec,
        sample_rate,
        channels,
        bits_per_sample: Some(bits),
        sample_format: Some(sample_format),
        extra_data: Vec::new(),
        frames_per_packet: None,
    })
}

struct ParsedEsds {
    object_type_indication: u8,
    decoder_specific_info: Vec<u8>,
}

/// Parses an ISO 14496-1 `esds` `FullBox` body (starts with version+flags).
fn parse_esds(body: &[u8]) -> Result<ParsedEsds> {
    let mut rest = body
        .get(4..)
        .ok_or_else(|| Error::invalid("esds box shorter than FullBox header"))?;
    // Tag 0x03: ES_Descriptor
    let (tag, es_body, _) = read_descriptor(rest)?;
    if tag != 0x03 || es_body.len() < 3 {
        return Err(Error::invalid("esds missing ES_Descriptor"));
    }
    let flags = es_body[2];
    let mut pos = 3_usize;
    if flags & 0x80 != 0 {
        pos = pos.saturating_add(2);
    }
    if flags & 0x40 != 0 {
        let len = usize::from(
            *es_body
                .get(pos)
                .ok_or_else(|| Error::invalid("esds URL len EOF"))?,
        );
        pos = pos.saturating_add(1 + len);
    }
    if flags & 0x20 != 0 {
        pos = pos.saturating_add(2);
    }
    rest = es_body
        .get(pos..)
        .ok_or_else(|| Error::invalid("esds ES_Descriptor truncated"))?;

    // Tag 0x04: DecoderConfigDescriptor
    let (tag, dcd_body, _) = read_descriptor(rest)?;
    if tag != 0x04 || dcd_body.len() < 13 {
        return Err(Error::invalid("esds missing DecoderConfigDescriptor"));
    }
    let object_type_indication = dcd_body[0];
    let mut sub = &dcd_body[13..];
    let mut decoder_specific_info = Vec::new();
    while !sub.is_empty() {
        let (sub_tag, sub_body, tail) = read_descriptor(sub)?;
        if sub_tag == 0x05 {
            if sub_body.len() > MAX_EXTRA_DATA_BYTES {
                return Err(Error::limit("esds DecoderSpecificInfo exceeds cap"));
            }
            decoder_specific_info
                .try_reserve_exact(sub_body.len())
                .map_err(|_| Error::limit("failed to allocate esds DecoderSpecificInfo"))?;
            decoder_specific_info.extend_from_slice(sub_body);
            break;
        }
        sub = tail;
    }
    Ok(ParsedEsds {
        object_type_indication,
        decoder_specific_info,
    })
}

fn read_descriptor(data: &[u8]) -> Result<(u8, &[u8], &[u8])> {
    let (&tag, mut rest) = data
        .split_first()
        .ok_or_else(|| Error::invalid("truncated esds descriptor tag"))?;
    let mut len = 0_usize;
    let mut count = 0_usize;
    loop {
        let (&b, next) = rest
            .split_first()
            .ok_or_else(|| Error::invalid("truncated esds descriptor length"))?;
        rest = next;
        count += 1;
        len = len
            .checked_shl(7)
            .and_then(|v| v.checked_add(usize::from(b & 0x7F)))
            .ok_or_else(|| Error::invalid("esds descriptor length overflow"))?;
        if b & 0x80 == 0 {
            break;
        }
        if count >= 4 {
            return Err(Error::invalid("esds descriptor length exceeds 4 bytes"));
        }
    }
    if len > rest.len() {
        return Err(Error::invalid("esds descriptor extends past parent box"));
    }
    Ok((tag, &rest[..len], &rest[len..]))
}

/// Walks an `fLaC` sample entry's child boxes for `dfLa` and returns STREAMINFO.
fn find_dfla_streaminfo(raw: &[u8]) -> Option<[u8; 34]> {
    let version = u16::from_be_bytes(raw.get(16..18)?.try_into().ok()?);
    let mut pos = 8_usize
        + match version {
            1 => 44_usize,
            2 => 64_usize,
            _ => 28_usize,
        };
    while pos + 8 <= raw.len() {
        let size = usize::try_from(u32::from_be_bytes(raw[pos..pos + 4].try_into().ok()?)).ok()?;
        let kind = &raw[pos + 4..pos + 8];
        let end = pos.checked_add(size)?;
        if size < 8 || end > raw.len() {
            break;
        }
        let body = &raw[pos + 8..end];
        if kind == b"dfLa" && body.len() >= 4 + 4 + 34 && body[4].trailing_zeros() >= 7 {
            let len = (u32::from(body[5]) << 16) | (u32::from(body[6]) << 8) | u32::from(body[7]);
            if len == 34 {
                return body[8..42].try_into().ok();
            }
        }
        pos += size;
    }
    None
}
