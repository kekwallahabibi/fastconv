//! Ogg audio demuxer (Vorbis and Ogg FLAC) built on `fc-ogg`.

use std::io::{Read, Seek, SeekFrom};

use fc_ogg::reading::PacketReader;

use crate::error::{Error, Result};
use crate::flac::parse_streaminfo;
use crate::model::{
    AudioCodec, AudioParams, AudioSampleFormat, MAX_EXTRA_DATA_BYTES, Packet, Track,
    read_some_retry,
};

const OGG_TAIL_SCAN_BYTES: u64 = 65_536;
const OGG_HEADER_FIXED: usize = 27;
const MAX_HEADER_PACKETS: usize = 16;

/// Ogg container demuxer supporting Vorbis and Ogg FLAC logical streams.
pub struct OggDemuxer<R: Read + Seek> {
    reader: PacketReader<R>,
    tracks: [Track; 1],
    serial: u32,
    pending_first_audio: Option<Packet>,
    eos: bool,
}

impl<R: Read + Seek> OggDemuxer<R> {
    /// Opens an Ogg stream positioned at byte 0.
    ///
    /// # Errors
    /// Returns [`Error`] for malformed headers, missing codec setup packets,
    /// or unsupported Ogg payloads (such as Opus, which uses `opus-pure`).
    #[allow(
        clippy::too_many_lines,
        reason = "sequential Ogg BOS inspection for Vorbis and Ogg FLAC streams"
    )]
    pub fn open(mut reader: R) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        let num_frames_tail = tail_granule(&mut reader, file_len);
        reader.seek(SeekFrom::Start(0))?;

        let mut pkt_reader = PacketReader::new(reader);
        let (serial, bos_data) = loop {
            let Some(pkt) = pkt_reader.read_packet()? else {
                return Err(Error::invalid("Ogg stream contains no audio packets"));
            };
            if pkt.data.starts_with(b"fishead") || pkt.data.starts_with(b"fisbone") {
                continue;
            }
            break (pkt.stream_serial(), pkt.data);
        };

        if bos_data.starts_with(b"\x01vorbis") {
            let (channels, sample_rate) = parse_vorbis_ident(&bos_data)?;
            let mut comment: Option<Vec<u8>> = None;
            let mut setup: Option<Vec<u8>> = None;
            let mut pending_first_audio: Option<Packet> = None;
            for _ in 0..MAX_HEADER_PACKETS {
                let Some(pkt) = pkt_reader.read_packet()? else {
                    break;
                };
                if pkt.stream_serial() != serial {
                    continue;
                }
                if comment.is_none() {
                    if !pkt.data.starts_with(b"\x03vorbis") {
                        return Err(Error::invalid("expected Vorbis comment header packet"));
                    }
                    comment = Some(pkt.data);
                } else if setup.is_none() {
                    if !pkt.data.starts_with(b"\x05vorbis") {
                        return Err(Error::invalid("expected Vorbis setup header packet"));
                    }
                    setup = Some(pkt.data);
                    break;
                } else {
                    pending_first_audio = Some(Packet {
                        track_id: 0,
                        pts: pkt.absgp_page(),
                        duration: 0,
                        data: pkt.data,
                    });
                    break;
                }
            }
            let comment =
                comment.ok_or_else(|| Error::invalid("Ogg Vorbis missing comment header"))?;
            let setup = setup.ok_or_else(|| Error::invalid("Ogg Vorbis missing setup header"))?;
            let extra_data = pack_xiph_laced(&bos_data, &comment, &setup)?;
            let num_frames = num_frames_tail.and_then(|(s, g)| (s == serial).then_some(g));
            let params = AudioParams {
                codec: AudioCodec::Vorbis,
                sample_rate: Some(sample_rate),
                channels: Some(channels),
                bits_per_sample: None,
                sample_format: None,
                extra_data,
                frames_per_packet: None,
            };
            return Ok(Self {
                reader: pkt_reader,
                tracks: [Track {
                    id: 0,
                    params,
                    num_frames,
                }],
                serial,
                pending_first_audio,
                eos: false,
            });
        }

        if bos_data.starts_with(b"\x7fFLAC") {
            let streaminfo = parse_ogg_flac_bos(&bos_data)?;
            let info = parse_streaminfo(&streaminfo)?;
            let sample_format = if info.bits_per_sample <= 16 {
                AudioSampleFormat::S16
            } else if info.bits_per_sample <= 24 {
                AudioSampleFormat::S24
            } else {
                AudioSampleFormat::S32
            };
            // Skip remaining Ogg FLAC metadata header packets (MSB of byte 0 == 0
            // until the last metadata block has MSB 1).
            let mut pending_first_audio: Option<Packet> = None;
            let mut saw_last = (bos_data.get(13).copied().unwrap_or(0) & 0x80) != 0;
            while !saw_last {
                let Some(pkt) = pkt_reader.read_packet()? else {
                    break;
                };
                if pkt.stream_serial() != serial {
                    continue;
                }
                if pkt.data.len() >= 2 && pkt.data[0] == 0xFF && (pkt.data[1] & 0xFE) == 0xF8 {
                    pending_first_audio = Some(Packet {
                        track_id: 0,
                        pts: pkt.absgp_page(),
                        duration: 0,
                        data: pkt.data,
                    });
                    break;
                }
                if let Some(&first) = pkt.data.first()
                    && (first & 0x80) != 0
                {
                    saw_last = true;
                }
            }
            let num_frames = if info.total_samples > 0 {
                Some(info.total_samples)
            } else {
                num_frames_tail.and_then(|(s, g)| (s == serial).then_some(g))
            };
            let params = AudioParams {
                codec: AudioCodec::Flac,
                sample_rate: Some(info.sample_rate),
                channels: Some(info.channels),
                bits_per_sample: Some(info.bits_per_sample),
                sample_format: Some(sample_format),
                extra_data: streaminfo.to_vec(),
                frames_per_packet: None,
            };
            return Ok(Self {
                reader: pkt_reader,
                tracks: [Track {
                    id: 0,
                    params,
                    num_frames,
                }],
                serial,
                pending_first_audio,
                eos: false,
            });
        }

        if bos_data.starts_with(b"OpusHead") {
            return Err(Error::unsupported(
                "Ogg Opus is handled by the dedicated Opus path",
            ));
        }

        Err(Error::unsupported("unsupported Ogg logical stream codec"))
    }

    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Reads the next audio packet from the selected logical stream.
    ///
    /// # Errors
    /// Returns [`Error::Io`] on malformed pages or underlying read errors.
    pub fn next_packet(&mut self) -> Result<Option<Packet>> {
        if let Some(pkt) = self.pending_first_audio.take() {
            return Ok(Some(pkt));
        }
        if self.eos {
            return Ok(None);
        }
        loop {
            let Some(pkt) = self.reader.read_packet()? else {
                self.eos = true;
                return Ok(None);
            };
            if pkt.stream_serial() != self.serial {
                continue;
            }
            if pkt.last_in_stream() {
                self.eos = true;
            }
            if pkt.data.is_empty() {
                continue;
            }
            return Ok(Some(Packet {
                track_id: 0,
                pts: pkt.absgp_page(),
                duration: 0,
                data: pkt.data,
            }));
        }
    }
}

fn parse_vorbis_ident(ident: &[u8]) -> Result<(u16, u32)> {
    if ident.len() < 30 || &ident[..7] != b"\x01vorbis" {
        return Err(Error::invalid("invalid Vorbis identification header"));
    }
    let version = u32::from_le_bytes([ident[7], ident[8], ident[9], ident[10]]);
    if version != 0 {
        return Err(Error::unsupported(format!(
            "unsupported Vorbis version {version}"
        )));
    }
    let channels = u16::from(ident[11]);
    let sample_rate = u32::from_le_bytes([ident[12], ident[13], ident[14], ident[15]]);
    if channels == 0 || sample_rate == 0 {
        return Err(Error::invalid("Vorbis header has zero channels or rate"));
    }
    Ok((channels, sample_rate))
}

fn parse_ogg_flac_bos(bos: &[u8]) -> Result<[u8; 34]> {
    // Ogg FLAC mapping: 0x7F "FLAC" (5) + major (1) + minor (1) + num_headers (2)
    // + "fLaC" (4) + block_header (4) + STREAMINFO (34) = 51 bytes.
    if bos.len() < 51 || &bos[..5] != b"\x7fFLAC" || &bos[9..13] != b"fLaC" {
        return Err(Error::invalid("invalid Ogg FLAC BOS header"));
    }
    if bos[5] != 1 {
        return Err(Error::unsupported("unsupported Ogg FLAC mapping version"));
    }
    if (bos[13] & 0x7F) != 0 {
        return Err(Error::invalid(
            "Ogg FLAC first metadata block is not STREAMINFO",
        ));
    }
    let block_len = (u32::from(bos[14]) << 16) | (u32::from(bos[15]) << 8) | u32::from(bos[16]);
    if block_len != 34 {
        return Err(Error::invalid("Ogg FLAC STREAMINFO length is not 34"));
    }
    let streaminfo: [u8; 34] = bos[17..51]
        .try_into()
        .map_err(|_| Error::invalid("truncated Ogg FLAC STREAMINFO"))?;
    Ok(streaminfo)
}

/// Packs the three Vorbis header packets using Xiph lacing (as used by Matroska
/// `CodecPrivate` and `VorbisDecoder`).
pub(crate) fn pack_xiph_laced(ident: &[u8], comment: &[u8], setup: &[u8]) -> Result<Vec<u8>> {
    let total = 1_usize
        .saturating_add(ident.len() / 255 + 1)
        .saturating_add(comment.len() / 255 + 1)
        .saturating_add(ident.len())
        .saturating_add(comment.len())
        .saturating_add(setup.len());
    if total > MAX_EXTRA_DATA_BYTES {
        return Err(Error::limit("Vorbis header bundle exceeds cap"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::limit("failed to allocate Vorbis header bundle"))?;
    out.push(2);
    for len in [ident.len(), comment.len()] {
        let mut rem = len;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(u8::try_from(rem).unwrap_or(0));
    }
    out.extend_from_slice(ident);
    out.extend_from_slice(comment);
    out.extend_from_slice(setup);
    Ok(out)
}

/// Unpacks a Xiph-laced bundle of three Vorbis header packets (`ident`, `comment`, `setup`).
///
/// # Errors
/// Returns [`Error::InvalidData`] if the lacing is truncated or malformed.
pub fn unpack_xiph_laced(data: &[u8]) -> Result<(&[u8], &[u8], &[u8])> {
    let (&count, rest) = data
        .split_first()
        .ok_or_else(|| Error::invalid("empty Vorbis header bundle"))?;
    if count != 2 {
        return Err(Error::invalid("Vorbis Xiph header must contain 3 packets"));
    }
    let mut pos = 0_usize;
    let mut lengths = [0_usize; 2];
    for len_slot in &mut lengths {
        let mut acc = 0_usize;
        loop {
            let &lace = rest
                .get(pos)
                .ok_or_else(|| Error::invalid("truncated Vorbis Xiph lacing"))?;
            pos += 1;
            acc = acc
                .checked_add(usize::from(lace))
                .ok_or_else(|| Error::invalid("Vorbis Xiph length overflow"))?;
            if lace < 255 {
                break;
            }
        }
        *len_slot = acc;
    }
    let payloads = rest
        .get(pos..)
        .ok_or_else(|| Error::invalid("truncated Vorbis Xiph payload"))?;
    let end0 = lengths[0];
    let end1 = end0
        .checked_add(lengths[1])
        .ok_or_else(|| Error::invalid("Vorbis Xiph offset overflow"))?;
    if end1 > payloads.len() {
        return Err(Error::invalid("Vorbis Xiph packet exceeds buffer"));
    }
    Ok((&payloads[..end0], &payloads[end0..end1], &payloads[end1..]))
}

/// Scans the last 64 KiB of an Ogg file for the final CRC-validated page and
/// returns `(serial, granule)` when valid and non-negative.
fn tail_granule<R: Read + Seek>(reader: &mut R, file_len: u64) -> Option<(u32, u64)> {
    let start = file_len.saturating_sub(OGG_TAIL_SCAN_BYTES);
    reader.seek(SeekFrom::Start(start)).ok()?;
    let to_read = usize::try_from(file_len.saturating_sub(start)).ok()?;
    let mut tail = Vec::new();
    tail.try_reserve_exact(to_read).ok()?;
    tail.resize(to_read, 0);
    let n = read_some_retry(reader, &mut tail).ok()?;
    tail.truncate(n);
    if tail.len() < OGG_HEADER_FIXED + 1 {
        return None;
    }
    for at in (0..=tail.len() - OGG_HEADER_FIXED).rev() {
        if &tail[at..at + 4] != b"OggS" || tail[at + 4] != 0 {
            continue;
        }
        let segs = usize::from(tail[at + 26]);
        if segs == 0 {
            continue;
        }
        let table_end = at.checked_add(OGG_HEADER_FIXED)?.checked_add(segs)?;
        let table = tail.get(at + OGG_HEADER_FIXED..table_end)?;
        let body_len = table
            .iter()
            .try_fold(0_usize, |acc, &l| acc.checked_add(usize::from(l)))?;
        let end = table_end.checked_add(body_len)?;
        if end != tail.len() {
            continue;
        }
        let granule_i64 = i64::from_le_bytes(tail.get(at + 6..at + 14)?.try_into().ok()?);
        let granule = u64::try_from(granule_i64).ok()?;
        let serial = u32::from_le_bytes(tail.get(at + 14..at + 18)?.try_into().ok()?);
        let stored_crc = u32::from_le_bytes(tail.get(at + 22..at + 26)?.try_into().ok()?);
        let mut crc = ogg_crc_update(0, &tail[at..at + 22]);
        crc = ogg_crc_update(crc, &[0_u8; 4]);
        crc = ogg_crc_update(crc, &tail[at + 26..end]);
        if crc == stored_crc {
            return Some((serial, granule));
        }
    }
    None
}

const OGG_CRC_TABLE: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let mut val = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            val = if val & 0x8000_0000 != 0 {
                (val << 1) ^ 0x04c1_1db7
            } else {
                val << 1
            };
            bit += 1;
        }
        table[i] = val;
        i += 1;
    }
    table
};

fn ogg_crc_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        #[allow(clippy::cast_possible_truncation)]
        let idx = ((crc >> 24) as u8 ^ b) as usize;
        crc = (crc << 8) ^ OGG_CRC_TABLE[idx];
    }
    crc
}
