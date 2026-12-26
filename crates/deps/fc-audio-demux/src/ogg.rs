//! Ogg audio demuxer (Vorbis and Ogg FLAC) built on `fc-ogg`.

use std::io::{Read, Seek, SeekFrom};

use fc_ogg::StreamRead;
use fc_ogg::reading::PacketReader;

use crate::error::{Error, Result};
use crate::flac::parse_streaminfo;
use crate::model::{
    AudioCodec, AudioParams, AudioSampleFormat, MAX_EXTRA_DATA_BYTES, Packet, Track,
    read_some_retry,
};

const OGG_HEADER_FIXED: usize = 27;
const MAX_HEADER_PACKETS: usize = 16;

/// Ogg container demuxer supporting Vorbis and Ogg FLAC logical streams.
pub struct OggDemuxer<R: Read + Seek> {
    reader: PacketReader<R>,
    tracks: [Track; 1],
    serial: u32,
    pending_first_audio: Option<Packet>,
    pending_eos: bool,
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
        let link_granules = scan_link_granules(&mut reader, file_len)?;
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
            let mut pending_eos = false;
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
                    pending_eos = pkt.last_in_stream();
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
            let num_frames = link_granules
                .iter()
                .find(|(s, _)| *s == serial)
                .and_then(|(_, g)| *g);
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
                pending_eos,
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
            let mut pending_eos = false;
            let mut saw_last = (bos_data.get(13).copied().unwrap_or(0) & 0x80) != 0;
            while !saw_last {
                let Some(pkt) = pkt_reader.read_packet()? else {
                    break;
                };
                if pkt.stream_serial() != serial {
                    continue;
                }
                if pkt.data.len() >= 2 && pkt.data[0] == 0xFF && (pkt.data[1] & 0xFE) == 0xF8 {
                    pending_eos = pkt.last_in_stream();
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
                link_granules
                    .iter()
                    .find(|(s, _)| *s == serial)
                    .and_then(|(_, g)| *g)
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
                pending_eos,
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
            if self.pending_eos {
                self.eos = true;
            }
            return Ok(Some(pkt));
        }
        if self.eos {
            return Ok(None);
        }
        loop {
            match self.reader.read_stream_packet(self.serial)? {
                StreamRead::Packet(pkt) => {
                    if pkt.last_in_stream() {
                        self.eos = true;
                    }
                    if pkt.data.is_empty() {
                        if self.eos {
                            return Ok(None);
                        }
                        continue;
                    }
                    return Ok(Some(Packet {
                        track_id: 0,
                        pts: pkt.absgp_page(),
                        duration: 0,
                        data: pkt.data,
                    }));
                }
                StreamRead::EndOfStream => {
                    self.eos = true;
                    return Ok(None);
                }
                StreamRead::UnexpectedEof => {
                    self.eos = true;
                    return Err(Error::invalid("truncated Ogg stream: EOF before EOS page"));
                }
            }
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

/// Walks Ogg page headers (seeking over bodies) and returns, per logical
/// link instance in file order, `(serial, granule)` where granule is the
/// CRC-validated ending granule of that instance's EOS page. Serials may be
/// reused by later chained links, so instances are tracked separately: a
/// new BOS for a serial starts a new instance. Zero-segment EOS pages are
/// accepted (their granule is validated by CRC like any other page).
fn scan_link_granules<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
) -> Result<Vec<(u32, Option<u64>)>> {
    // Charge each retained BOS instance against an explicit byte budget
    // before inserting (entry + index map slot, rounded up).
    const INSTANCE_BYTES: u64 = 64;
    const MAX_INDEX_BYTES: u64 = 1_048_576;
    let mut instances: Vec<(u32, Option<u64>)> = Vec::new();
    let mut open: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut pos: u64 = 0;
    let mut pages = 0_usize;
    while pos.saturating_add(OGG_HEADER_FIXED as u64) <= file_len && pages < 10_000_000 {
        pages += 1;
        if reader.seek(SeekFrom::Start(pos)).is_err() {
            break;
        }
        let mut hdr = [0_u8; OGG_HEADER_FIXED];
        if read_some_retry(reader, &mut hdr).unwrap_or(0) < OGG_HEADER_FIXED {
            break;
        }
        if &hdr[..4] != b"OggS" || hdr[4] != 0 {
            break;
        }
        let header_type = hdr[5];
        let granule_i64 = i64::from_le_bytes(hdr[6..14].try_into().unwrap_or([0; 8]));
        let serial = u32::from_le_bytes(hdr[14..18].try_into().unwrap_or([0; 4]));
        let segs = usize::from(hdr[26]);
        let mut table = [0_u8; 255];
        if read_some_retry(reader, &mut table[..segs]).unwrap_or(0) < segs {
            break;
        }
        let body_len: u64 = u64::try_from(
            table[..segs]
                .iter()
                .fold(0_usize, |acc, &l| acc.saturating_add(usize::from(l))),
        )
        .unwrap_or(0);
        let page_len = 27_u64.saturating_add(segs as u64).saturating_add(body_len);
        if header_type & 0x02 != 0 {
            let charged = u64::try_from(instances.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(INSTANCE_BYTES)
                .saturating_add(INSTANCE_BYTES);
            if charged > MAX_INDEX_BYTES {
                return Err(Error::limit("Ogg link instance index exceeds cap"));
            }
            instances
                .try_reserve(1)
                .map_err(|_| Error::limit("failed to allocate Ogg link index"))?;
            instances.push((serial, None));
            open.try_reserve(1)
                .map_err(|_| Error::limit("failed to allocate Ogg link index"))?;
            open.insert(serial, instances.len() - 1);
        }
        // The first EOS page closes this instance: remove it from the open
        // map so no later page can bind a granule to it, and only a valid
        // granule on that closing page counts. A closed instance without a
        // usable granule reports unknown length instead of borrowing a
        // later link's count (which the pipeline trims decoded PCM to).
        let eos_idx = if header_type & 0x04 != 0 {
            open.remove(&serial)
        } else {
            None
        };
        if let Some(idx) = eos_idx
            && instances[idx].1.is_none()
            && granule_i64 >= 0
        {
            // Validate this EOS page's CRC before trusting its granule.
            let total = usize::try_from(page_len).unwrap_or(0);
            if total > 0 && total <= 1_048_576 && reader.seek(SeekFrom::Start(pos)).is_ok() {
                let mut page = vec![0_u8; total];
                if read_some_retry(reader, &mut page).unwrap_or(0) == total {
                    let stored_crc = u32::from_le_bytes(
                        page.get(22..26)
                            .and_then(|s| s.try_into().ok())
                            .unwrap_or([0; 4]),
                    );
                    let mut crc = ogg_crc_update(0, &page[..22]);
                    crc = ogg_crc_update(crc, &[0_u8; 4]);
                    crc = ogg_crc_update(crc, &page[26..]);
                    if crc == stored_crc {
                        instances[idx].1 = u64::try_from(granule_i64).ok();
                    }
                }
            }
        }
        pos = pos.saturating_add(page_len);
        if page_len == 0 {
            break;
        }
    }
    Ok(instances)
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
