//! ISO BMFF (M4A) muxing for AAC-LC and ALAC.

use std::fs::OpenOptions;
use std::io::{self, Cursor, Read, Write};
use std::path::Path;

use containr::mp4::{AudioCodec, Brand, MuxOptions, Muxer, PacketIn, SampleEntrySpec, TrackSpec};
use containr::{EditEntry, EditList, TrackKind};

use crate::PipelineError;

/// Above this payload size the in-memory faststart rewrite would pin too much
/// RAM; the file-backed muxer streams the same bytes instead.
const IN_MEMORY_MUX_LIMIT: u64 = 64 * 1024 * 1024;
/// Same per-file decoded PCM allowance the pipeline enforces, expressed here so
/// the byte-oriented ALAC entry point can reject an oversized WAV before a copy.
#[cfg(feature = "audio-alac")]
const MAX_PCM_BYTES_PER_FILE: u64 = 512 * 1024 * 1024;

/// Sum of all packet payloads, saturating so an absurd input cannot wrap the budget.
fn packet_payload_bytes(packets: &[(Vec<u8>, u32)]) -> u64 {
    packets.iter().fold(0_u64, |total, (data, _)| {
        total.saturating_add(u64::try_from(data.len()).unwrap_or(u64::MAX))
    })
}

fn use_in_memory_mux(total_bytes: u64) -> bool {
    total_bytes <= IN_MEMORY_MUX_LIMIT
}

/// Writes a fully muxed in-memory buffer to the staging path in one pass.
fn write_muxed_bytes(path: &Path, bytes: &[u8]) -> Result<(), PipelineError> {
    let io_err = |source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(io_err)?;
    file.write_all(bytes).map_err(io_err)?;
    file.flush().map_err(io_err)
}

/// Packets, largest encoded packet and cookie from one ALAC shard.
#[cfg(feature = "audio-alac")]
type AlacShard = (Vec<(Vec<u8>, u32)>, u32, Vec<u8>);

/// Encodes one contiguous shard of whole ALAC frames supplied as little-endian
/// PCM bytes with a private encoder. Working on bytes avoids a per-sample i16
/// bounds check and copy for every shard.
#[cfg(feature = "audio-alac")]
fn encode_alac_shard(
    path: &Path,
    shard: &[u8],
    channels: usize,
    sample_rate: f64,
    chunk_samples: usize,
) -> Result<AlacShard, PipelineError> {
    let ch_u32 = u32::try_from(channels).unwrap_or(u32::MAX);
    let output_fmt =
        fc_alac::FormatDescription::alac(sample_rate, fc_alac::DEFAULT_FRAMES_PER_PACKET, ch_u32);
    let input_fmt = fc_alac::FormatDescription::pcm::<i16>(sample_rate, ch_u32);
    let mut encoder = fc_alac::AlacEncoder::new(&output_fmt);
    let mut out_buf = vec![0_u8; output_fmt.max_packet_size()];
    let chunk_bytes = chunk_samples.saturating_mul(2).max(1);
    let mut max_frame_bytes = 0_u32;
    let mut packets = Vec::with_capacity(shard.len().div_ceil(chunk_bytes));
    for chunk in shard.chunks(chunk_bytes) {
        let written = encoder.encode(&input_fmt, chunk, &mut out_buf);
        // A non-empty chunk always yields a packet: 0 means the encoder
        // rejected the format or could not fit the packet in `max_packet_size`.
        if written == 0 && !chunk.is_empty() {
            return Err(PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: "ALAC encoder rejected a non-empty PCM chunk".to_owned(),
            });
        }
        max_frame_bytes = max_frame_bytes.max(u32::try_from(written).unwrap_or(u32::MAX));
        let frames = u32::try_from(chunk.len() / 2 / channels.max(1)).unwrap_or(u32::MAX);
        packets.push((out_buf[..written].to_vec(), frames));
    }
    Ok((packets, max_frame_bytes, encoder.magic_cookie()))
}

/// Writes one audio track of packets into any seekable sink. Keeping this in one
/// place lets the small-payload path mux into memory and the large-payload path
/// stream to a file with bit-identical output.
fn mux_packets<W: Read + Write + io::Seek>(
    path: &Path,
    writer: W,
    sample_rate: u32,
    track: TrackSpec,
    packets: &[(Vec<u8>, u32)],
) -> Result<W, PipelineError> {
    let options = MuxOptions {
        brand: Brand::Isom,
        faststart: true,
        movie_timescale: sample_rate,
        ..MuxOptions::default()
    };
    let mut muxer = Muxer::new(writer, options).map_err(|err| encode_err(path, &err))?;
    let track_id = muxer
        .add_track(track)
        .map_err(|err| encode_err(path, &err))?;
    let mut cursor = 0_i64;
    for (data, frames) in packets {
        let packet = PacketIn {
            data,
            pts: cursor,
            dts: cursor,
            duration: Some(u64::from(*frames)),
            sync: true,
        };
        muxer
            .write_packet(track_id, &packet)
            .map_err(|err| encode_err(path, &err))?;
        cursor = cursor.saturating_add(i64::from(*frames));
    }
    muxer.finish().map_err(|err| encode_err(path, &err))
}

#[cfg(feature = "audio-alac")]
fn mux_alac_packets(
    path: &Path,
    sample_rate: u32,
    entry: Vec<u8>,
    packets: &[(Vec<u8>, u32)],
) -> Result<(), PipelineError> {
    let mut track = TrackSpec::new(TrackKind::Audio, sample_rate, SampleEntrySpec::Raw(entry));
    track.default_duration = Some(fc_alac::DEFAULT_FRAMES_PER_PACKET);
    if use_in_memory_mux(packet_payload_bytes(packets)) {
        let reserve = usize::try_from(packet_payload_bytes(packets).saturating_add(256 * 1024))
            .unwrap_or(usize::MAX);
        let buffered = mux_packets(
            path,
            Cursor::new(Vec::with_capacity(reserve)),
            sample_rate,
            track,
            packets,
        )?;
        return write_muxed_bytes(path, &buffered.into_inner());
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    mux_packets(path, file, sample_rate, track, packets)?;
    Ok(())
}

/// Writes an ISO/IEC 14496-1 descriptor with the four-byte expanded length form.
fn descriptor(tag: u8, body: &[u8]) -> Vec<u8> {
    let len = u32::try_from(body.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(body.len().saturating_add(5));
    out.push(tag);
    out.push(u8::try_from(0x80 | ((len >> 21) & 0x7F)).unwrap_or(0xFF));
    out.push(u8::try_from(0x80 | ((len >> 14) & 0x7F)).unwrap_or(0xFF));
    out.push(u8::try_from(0x80 | ((len >> 7) & 0x7F)).unwrap_or(0xFF));
    out.push(u8::try_from(len & 0x7F).unwrap_or(0x7F));
    out.extend_from_slice(body);
    out
}

fn build_aac_esds(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let mut decoder_cfg = Vec::with_capacity(asc.len().saturating_add(18));
    decoder_cfg.extend_from_slice(&[0x40, 0x15, 0, 0, 0]);
    decoder_cfg.extend_from_slice(&bitrate_bps.to_be_bytes());
    decoder_cfg.extend_from_slice(&bitrate_bps.to_be_bytes());
    decoder_cfg.extend_from_slice(&descriptor(0x05, asc));

    let mut es_desc = Vec::with_capacity(decoder_cfg.len().saturating_add(12));
    es_desc.extend_from_slice(&[0x00, 0x01, 0x00]);
    es_desc.extend_from_slice(&descriptor(0x04, &decoder_cfg));
    es_desc.extend_from_slice(&descriptor(0x06, &[0x02]));

    let mut esds = Vec::with_capacity(es_desc.len().saturating_add(5));
    esds.extend_from_slice(&[0, 0, 0, 0]);
    esds.extend_from_slice(&descriptor(0x03, &es_desc));
    esds
}

/// Builds a complete `alac` `AudioSampleEntry` box around the encoder magic cookie.
#[cfg(feature = "audio-alac")]
fn build_alac_sample_entry(
    channels: u16,
    sample_rate: u32,
    magic_cookie: &[u8],
) -> Result<Vec<u8>, PipelineError> {
    if magic_cookie.len() < 24 {
        return Err(PipelineError::EncodeFailed {
            path: Path::new("alac-magic-cookie").to_path_buf(),
            reason: format!(
                "ALAC magic cookie is {} bytes, expected at least 24",
                magic_cookie.len()
            ),
        });
    }
    let mut inner = Vec::with_capacity(36);
    inner.extend_from_slice(&36_u32.to_be_bytes());
    inner.extend_from_slice(b"alac");
    inner.extend_from_slice(&0_u32.to_be_bytes());
    inner.extend_from_slice(&magic_cookie[..24]);

    let trailing = &magic_cookie[24..];
    let total = 36_u64
        .saturating_add(u64::try_from(inner.len()).unwrap_or(u64::MAX))
        .saturating_add(u64::try_from(trailing.len()).unwrap_or(u64::MAX));
    let size = u32::try_from(total).map_err(|_| PipelineError::EncodeFailed {
        path: Path::new("alac-sample-entry").to_path_buf(),
        reason: "ALAC sample entry exceeds the 32-bit box size field".to_owned(),
    })?;

    let mut entry = Vec::with_capacity(usize::try_from(total).unwrap_or(usize::MAX));
    entry.extend_from_slice(&size.to_be_bytes());
    entry.extend_from_slice(b"alac");
    entry.extend_from_slice(&[0_u8; 6]);
    entry.extend_from_slice(&1_u16.to_be_bytes());
    entry.extend_from_slice(&[0_u8; 8]);
    entry.extend_from_slice(&channels.to_be_bytes());
    entry.extend_from_slice(&16_u16.to_be_bytes());
    entry.extend_from_slice(&0_u32.to_be_bytes());
    let sample_rate_field = if sample_rate <= 0xFFFF {
        sample_rate << 16
    } else {
        0
    };
    entry.extend_from_slice(&sample_rate_field.to_be_bytes());
    entry.extend_from_slice(&inner);
    entry.extend_from_slice(trailing);
    Ok(entry)
}

fn encode_err(path: &Path, err: &containr::Error) -> PipelineError {
    PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: format!("M4A muxing failed: {err}"),
    }
}

/// Muxes raw AAC-LC access units (without ADTS) into an M4A file.
pub(crate) fn write_m4a_aac(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    bitrate_bps: u32,
    total_input_frames: u64,
    priming_samples: u32,
    packets: &[(Vec<u8>, u32)],
) -> Result<(), PipelineError> {
    let asc = rusty_aac::audio_specific_config_bytes(sample_rate, channels);
    let esds = build_aac_esds(&asc, bitrate_bps);
    let mut track = TrackSpec::new(
        TrackKind::Audio,
        sample_rate,
        SampleEntrySpec::Audio {
            codec: AudioCodec::Aac,
            config: esds,
            channels,
            sample_rate,
        },
    );
    track.default_duration = Some(1024);
    if total_input_frames > 0 {
        track.edit_list = EditList {
            movie_timescale: sample_rate,
            entries: vec![EditEntry {
                segment_duration: total_input_frames,
                media_time: i64::from(priming_samples),
                media_rate: EditEntry::NORMAL_RATE,
            }],
        };
    }
    if use_in_memory_mux(packet_payload_bytes(packets)) {
        let reserve = usize::try_from(packet_payload_bytes(packets).saturating_add(256 * 1024))
            .unwrap_or(usize::MAX);
        let buffered = mux_packets(
            path,
            Cursor::new(Vec::with_capacity(reserve)),
            sample_rate,
            track,
            packets,
        )?;
        return write_muxed_bytes(path, &buffered.into_inner());
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    mux_packets(path, file, sample_rate, track, packets)?;
    Ok(())
}

/// Encodes interleaved 16-bit PCM as ALAC and muxes the result into an M4A file.
///
/// Each worker owns a contiguous run of whole `DEFAULT_FRAME_SIZE` packets, so the
/// ALAC predictor state stays local and only the final packet of the whole stream
/// can be partial. The global `max_frame_bytes` in the magic cookie is patched from
/// all shards; the remaining cookie fields are identical for every worker.
#[cfg(feature = "audio-alac")]
pub(crate) fn encode_alac_m4a(
    path: &Path,
    sample_rate: u32,
    channels: usize,
    samples_i16: &[i16],
    inner_threads: usize,
) -> Result<(), PipelineError> {
    if !(1..=8).contains(&channels) || samples_i16.is_empty() {
        return Err(PipelineError::EncodeFailed {
            path: path.to_path_buf(),
            reason: format!(
                "ALAC supports 1-8 channels and non-empty PCM, got {channels} channels and {} samples",
                samples_i16.len()
            ),
        });
    }
    let byte_len = u64::try_from(samples_i16.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(2);
    if byte_len > MAX_PCM_BYTES_PER_FILE {
        return Err(PipelineError::EncodeFailed {
            path: path.to_path_buf(),
            reason: format!("ALAC PCM exceeds the {MAX_PCM_BYTES_PER_FILE}-byte per-file limit"),
        });
    }
    let mut pcm_bytes = Vec::with_capacity(usize::try_from(byte_len).unwrap_or(usize::MAX));
    for &sample in samples_i16 {
        pcm_bytes.extend_from_slice(&sample.to_le_bytes());
    }
    encode_alac_m4a_le_bytes(path, sample_rate, channels, &pcm_bytes, inner_threads)
}

/// Encodes canonical little-endian 16-bit PCM (the layout of a WAV `data`
/// chunk) as ALAC in an M4A file. Each worker owns a contiguous run of whole
/// `DEFAULT_FRAME_SIZE` packets, so the ALAC predictor state stays local and
/// only the final packet of the stream can be partial.
#[cfg(feature = "audio-alac")]
pub(crate) fn encode_alac_m4a_le_bytes(
    path: &Path,
    sample_rate: u32,
    channels: usize,
    pcm_bytes: &[u8],
    inner_threads: usize,
) -> Result<(), PipelineError> {
    let reject = |reason: String| PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason,
    };
    if !(1..=8).contains(&channels) || pcm_bytes.is_empty() {
        return Err(reject(format!(
            "ALAC supports 1-8 channels and non-empty PCM, got {channels} channels and {} bytes",
            pcm_bytes.len()
        )));
    }
    let frame_bytes = channels.saturating_mul(2);
    if !pcm_bytes.len().is_multiple_of(frame_bytes) {
        return Err(reject(format!(
            "ALAC PCM byte count {} is not a multiple of the {frame_bytes}-byte frame",
            pcm_bytes.len()
        )));
    }
    if u64::try_from(pcm_bytes.len()).unwrap_or(u64::MAX) > MAX_PCM_BYTES_PER_FILE {
        return Err(reject(format!(
            "ALAC PCM exceeds the {MAX_PCM_BYTES_PER_FILE}-byte per-file limit"
        )));
    }
    let ch_u16 = u16::try_from(channels).map_err(|_| {
        reject(format!(
            "ALAC channel count {channels} exceeds the 16-bit field"
        ))
    })?;
    let total_frames = pcm_bytes.len() / frame_bytes;
    let packet_count = total_frames.div_ceil(fc_alac::DEFAULT_FRAME_SIZE);
    let requested_workers = inner_threads.max(1).min(packet_count);
    let packets_per_worker = packet_count.div_ceil(requested_workers);
    let workers = packet_count.div_ceil(packets_per_worker);
    let chunk_samples = fc_alac::DEFAULT_FRAME_SIZE.saturating_mul(channels);
    let sample_rate_f64 = f64::from(sample_rate);

    let mut results: Vec<Option<AlacShard>> = (0..workers).map(|_| None).collect();
    std::thread::scope(|scope| -> Result<(), PipelineError> {
        let mut handles = Vec::with_capacity(workers);
        for (worker_index, slot) in results.iter_mut().enumerate() {
            let start_packet = worker_index.saturating_mul(packets_per_worker);
            if start_packet >= packet_count {
                break;
            }
            let start_frame = start_packet
                .saturating_mul(fc_alac::DEFAULT_FRAME_SIZE)
                .min(total_frames);
            let end_frame = start_frame
                .saturating_add(packets_per_worker.saturating_mul(fc_alac::DEFAULT_FRAME_SIZE))
                .min(total_frames);
            let shard = pcm_bytes
                .get(start_frame.saturating_mul(frame_bytes)..end_frame.saturating_mul(frame_bytes))
                .ok_or_else(|| reject("ALAC shard outside PCM buffer".to_owned()))?;
            handles.push((
                slot,
                scope.spawn(move || {
                    encode_alac_shard(path, shard, channels, sample_rate_f64, chunk_samples)
                }),
            ));
        }
        for (slot, handle) in handles {
            *slot = Some(handle.join().map_err(|_| PipelineError::WorkerPanicked)??);
        }
        Ok(())
    })?;

    let mut packets: Vec<(Vec<u8>, u32)> = Vec::with_capacity(packet_count);
    let mut global_max_frame_bytes = 0_u32;
    let mut cookie: Option<Vec<u8>> = None;
    for (worker_index, result) in results.into_iter().enumerate() {
        let (shard_packets, shard_max, shard_cookie) =
            result.ok_or(PipelineError::WorkerPanicked)?;
        if worker_index == 0 {
            cookie = Some(shard_cookie);
        }
        global_max_frame_bytes = global_max_frame_bytes.max(shard_max);
        packets.extend(shard_packets);
    }
    let mut cookie = cookie.ok_or(PipelineError::WorkerPanicked)?;
    if cookie.len() < 24 {
        return Err(reject(format!(
            "ALAC magic cookie is {} bytes, expected at least 24",
            cookie.len()
        )));
    }
    // ALACSpecificConfig: frame_length(4), version(1), bit_depth(1), PB/MB/KB(1 each),
    // channels(1), max_run(2), max_frame_bytes(4) at byte offset 12.
    cookie[12..16].copy_from_slice(&global_max_frame_bytes.to_be_bytes());
    let entry = build_alac_sample_entry(ch_u16, sample_rate, &cookie)?;
    mux_alac_packets(path, sample_rate, entry, &packets)
}

#[cfg(not(feature = "audio-alac"))]
pub(crate) fn encode_alac_m4a(
    path: &Path,
    _sample_rate: u32,
    _channels: usize,
    _samples_i16: &[i16],
    _inner_threads: usize,
) -> Result<(), PipelineError> {
    Err(PipelineError::feature_disabled(
        path,
        "ALAC encoding",
        "audio-alac",
    ))
}

#[cfg(not(feature = "audio-alac"))]
pub(crate) fn encode_alac_m4a_le_bytes(
    path: &Path,
    _sample_rate: u32,
    _channels: usize,
    _pcm_bytes: &[u8],
    _inner_threads: usize,
) -> Result<(), PipelineError> {
    Err(PipelineError::feature_disabled(
        path,
        "ALAC encoding",
        "audio-alac",
    ))
}

#[cfg(all(test, feature = "audio-alac"))]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;

    #[test]
    fn alac_sample_entry_has_expected_layout() {
        let cookie = vec![0_u8; 24];
        let entry = build_alac_sample_entry(2, 48_000, &cookie).unwrap_or_default();
        assert_eq!(&entry[..4], &72_u32.to_be_bytes());
        assert_eq!(&entry[4..8], b"alac");
        assert_eq!(&entry[24..26], &2_u16.to_be_bytes());
        assert_eq!(&entry[26..28], &16_u16.to_be_bytes());
        assert_eq!(&entry[32..36], &(48_000_u32 << 16).to_be_bytes());
        assert_eq!(&entry[36..40], &36_u32.to_be_bytes());
        assert_eq!(&entry[40..44], b"alac");
        assert_eq!(entry.len(), 72);
    }

    #[test]
    fn rejects_short_alac_cookie() {
        assert!(build_alac_sample_entry(2, 48_000, &[0_u8; 23]).is_err());
    }

    #[test]
    fn alac_sample_entry_forwards_channel_layout() {
        let mut cookie = vec![0_u8; 24];
        cookie.extend_from_slice(&24_u32.to_be_bytes());
        cookie.extend_from_slice(b"chan");
        cookie.extend_from_slice(&[0_u8; 16]);
        let entry = build_alac_sample_entry(6, 48_000, &cookie).unwrap_or_default();
        assert_eq!(&entry[..4], &96_u32.to_be_bytes());
        assert_eq!(entry.len(), 96);
        assert_eq!(&entry[72..76], &24_u32.to_be_bytes());
        assert_eq!(&entry[76..80], b"chan");
    }

    #[test]
    fn descriptor_encodes_expanded_length() {
        assert_eq!(
            descriptor(0x05, &[1, 2]),
            vec![0x05, 0x80, 0x80, 0x80, 2, 1, 2]
        );
    }

    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::formats::TrackType;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
    use symphonia::core::meta::MetadataOptions;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!("fastconv-alac-{label}-{nanos}"));
        let _ = fs::create_dir_all(&path);
        path
    }

    fn probe(
        path: &Path,
    ) -> Result<Box<dyn symphonia::core::formats::FormatReader>, PipelineError> {
        let file = fs::File::open(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let stream = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
        let mut hint = Hint::new();
        hint.with_extension("m4a");
        symphonia::default::get_probe()
            .probe(
                &hint,
                stream,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|err| PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: format!("failed to probe M4A: {err}"),
            })
    }

    fn decode_alac(path: &Path) -> Result<Vec<i16>, PipelineError> {
        let mut reader = probe(path)?;
        let track =
            reader
                .default_track(TrackType::Audio)
                .ok_or_else(|| PipelineError::DecodeFailed {
                    path: path.to_path_buf(),
                    reason: "no audio track".to_owned(),
                })?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|params| params.audio())
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: "no audio parameters".to_owned(),
            })?
            .clone();
        let track_id = track.id;
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(|err| PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: format!("failed to create ALAC decoder: {err}"),
            })?;
        let mut out = Vec::new();
        loop {
            let packet = match reader.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(err) => {
                    return Err(PipelineError::DecodeFailed {
                        path: path.to_path_buf(),
                        reason: format!("failed to read M4A packet: {err}"),
                    });
                }
            };
            if packet.track_id != track_id {
                continue;
            }
            let frame = decoder
                .decode(&packet)
                .map_err(|err| PipelineError::DecodeFailed {
                    path: path.to_path_buf(),
                    reason: format!("failed to decode ALAC packet: {err}"),
                })?;
            let start = out.len();
            let end = start.saturating_add(frame.samples_interleaved());
            out.resize(end, 0);
            if let Some(slot) = out.get_mut(start..end) {
                frame.copy_to_slice_interleaved::<i16, _>(slot);
            }
        }
        Ok(out)
    }

    fn cookie_from_file(path: &Path) -> Result<Vec<u8>, PipelineError> {
        let bytes = fs::read(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // `alac` sample entry: the 36-byte inner box header (36, "alac")
        // precedes the 24-byte ALACSpecificConfig magic cookie.
        let offset = bytes
            .windows(8)
            .position(|window| window[..4] == 36_u32.to_be_bytes() && &window[4..] == b"alac")
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: "no ALAC magic cookie in M4A".to_owned(),
            })?;
        let start = offset.saturating_add(12);
        let cookie = bytes.get(start..start.saturating_add(24)).ok_or_else(|| {
            PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: "truncated ALAC magic cookie".to_owned(),
            }
        })?;
        Ok(cookie.to_vec())
    }

    fn muxed_max_packet(path: &Path) -> Result<usize, PipelineError> {
        let mut reader = probe(path)?;
        let track =
            reader
                .default_track(TrackType::Audio)
                .ok_or_else(|| PipelineError::DecodeFailed {
                    path: path.to_path_buf(),
                    reason: "no audio track".to_owned(),
                })?;
        let track_id = track.id;
        let mut max = 0_usize;
        loop {
            let packet = match reader.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(err) => {
                    return Err(PipelineError::DecodeFailed {
                        path: path.to_path_buf(),
                        reason: format!("failed to read M4A packet: {err}"),
                    });
                }
            };
            if packet.track_id == track_id {
                max = max.max(packet.data.len());
            }
        }
        Ok(max)
    }

    fn tone(frames: usize, channels: usize) -> Vec<i16> {
        (0..frames)
            .flat_map(|frame| {
                (0..channels).map(move |channel| {
                    let phase = (frame.saturating_mul(137 + channel * 29)) % 4096;
                    i16::try_from(
                        i64::try_from(phase).unwrap_or(0).saturating_mul(24_000) / 4096 - 12_000,
                    )
                    .unwrap_or(0)
                })
            })
            .collect()
    }

    #[test]
    fn parallel_alac_roundtrip_is_bit_exact_with_partial_tail() -> Result<(), PipelineError> {
        let dir = temp_dir("parallel-stereo");
        let path = dir.join("out.m4a");
        let samples = tone(fc_alac::DEFAULT_FRAME_SIZE * 3 + 17, 2);
        encode_alac_m4a(&path, 48_000, 2, &samples, 4)?;
        assert_eq!(decode_alac(&path)?, samples);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn parallel_alac_mono_and_single_thread_roundtrip() -> Result<(), PipelineError> {
        let dir = temp_dir("mono-single-thread");
        let path = dir.join("out.m4a");
        let samples = tone(fc_alac::DEFAULT_FRAME_SIZE + 13, 1);
        encode_alac_m4a(&path, 48_000, 1, &samples, 1)?;
        assert_eq!(decode_alac(&path)?, samples);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn alac_roundtrip_covers_every_channel_layout() -> Result<(), PipelineError> {
        for channels in 1..=8 {
            let dir = temp_dir(&format!("layout-{channels}"));
            let path = dir.join("out.m4a");
            let samples = tone(fc_alac::DEFAULT_FRAME_SIZE + 5, channels);
            encode_alac_m4a(&path, 44_100, channels, &samples, 2)?;
            assert_eq!(decode_alac(&path)?, samples, "channels: {channels}");
            let _ = fs::remove_dir_all(&dir);
        }
        Ok(())
    }

    #[test]
    fn alac_roundtrip_covers_tiny_packets_and_silence() -> Result<(), PipelineError> {
        for frames in [1_usize, 2, 4, 5] {
            let dir = temp_dir(&format!("tiny-{frames}"));
            let path = dir.join("out.m4a");
            let samples = tone(frames, 2);
            encode_alac_m4a(&path, 48_000, 2, &samples, 1)?;
            assert_eq!(decode_alac(&path)?, samples, "frames: {frames}");
            let _ = fs::remove_dir_all(&dir);
        }
        let dir = temp_dir("silence");
        let path = dir.join("out.m4a");
        // Full frames of silence exercise the longest zero run the encoder emits.
        let samples = vec![0_i16; fc_alac::DEFAULT_FRAME_SIZE * 2 * 2];
        encode_alac_m4a(&path, 48_000, 2, &samples, 2)?;
        assert_eq!(decode_alac(&path)?, samples);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn parallel_alac_six_channel_roundtrip_is_bit_exact() -> Result<(), PipelineError> {
        let dir = temp_dir("six-channel");
        let path = dir.join("out.m4a");
        let samples = tone(fc_alac::DEFAULT_FRAME_SIZE + 3, 6);
        encode_alac_m4a(&path, 48_000, 6, &samples, 2)?;
        assert_eq!(decode_alac(&path)?, samples);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn alac_extremes_roundtrip_is_bit_exact() -> Result<(), PipelineError> {
        let dir = temp_dir("extremes");
        let path = dir.join("out.m4a");
        // Silence (zero runs), full-scale alternation (Rice escape and the
        // verbatim fallback), and impulses, across a partial frame.
        let mut samples = Vec::new();
        for i in 0..5000_usize {
            let value = match i % 4 {
                0 => 0_i16,
                1 => i16::MAX,
                2 => i16::MIN,
                _ => i16::from(i % 997 == 3),
            };
            samples.push(value);
            samples.push(value.wrapping_neg());
        }
        encode_alac_m4a(&path, 44_100, 2, &samples, 3)?;
        assert_eq!(decode_alac(&path)?, samples);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn parallel_alac_cookie_records_global_max_frame_bytes() -> Result<(), PipelineError> {
        let dir = temp_dir("cookie-max");
        let path = dir.join("out.m4a");
        let samples = tone(fc_alac::DEFAULT_FRAME_SIZE * 5, 2);
        encode_alac_m4a(&path, 48_000, 2, &samples, 4)?;
        let cookie = cookie_from_file(&path)?;
        assert_eq!(&cookie[0..4], &(4096_u32).to_be_bytes());
        assert_eq!(cookie[4], 0, "ALAC compatible version");
        assert_eq!(cookie[5], 16);
        assert_eq!(cookie[9], 2);
        assert_eq!(&cookie[20..24], &48_000_u32.to_be_bytes());
        assert_eq!(cookie[16..20], [0, 0, 0, 0], "avg_bit_rate stays unset");
        let packet_max = u32::try_from(muxed_max_packet(&path)?).unwrap_or(u32::MAX);
        let cookie_max = u32::from_be_bytes(cookie[12..16].try_into().unwrap_or([0, 0, 0, 0]));
        assert_eq!(cookie_max, packet_max);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn parallel_alac_rejects_misaligned_pcm() {
        let dir = temp_dir("misaligned");
        let path = dir.join("out.m4a");
        let result = encode_alac_m4a(&path, 48_000, 2, &[0_i16; 4097], 4);
        assert!(matches!(result, Err(PipelineError::EncodeFailed { .. })));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_memory_mux_limit_boundary() {
        assert!(use_in_memory_mux(0));
        assert!(use_in_memory_mux(IN_MEMORY_MUX_LIMIT));
        assert!(!use_in_memory_mux(IN_MEMORY_MUX_LIMIT.saturating_add(1)));
        assert!(!use_in_memory_mux(u64::MAX));
    }

    #[test]
    fn alac_le_bytes_roundtrip_is_bit_exact() -> Result<(), PipelineError> {
        let dir = temp_dir("le-bytes-roundtrip");
        let path = dir.join("out.m4a");
        let samples = tone(fc_alac::DEFAULT_FRAME_SIZE + 19, 2);
        let mut bytes = Vec::with_capacity(samples.len().saturating_mul(2));
        for &sample in &samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        encode_alac_m4a_le_bytes(&path, 48_000, 2, &bytes, 3)?;
        assert_eq!(decode_alac(&path)?, samples);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn alac_le_bytes_rejects_misaligned_and_empty_input() {
        let dir = temp_dir("le-bytes-invalid");
        let path = dir.join("out.m4a");
        assert!(matches!(
            encode_alac_m4a_le_bytes(&path, 48_000, 2, &[], 1),
            Err(PipelineError::EncodeFailed { .. })
        ));
        assert!(matches!(
            encode_alac_m4a_le_bytes(&path, 48_000, 2, &[0_u8; 7], 1),
            Err(PipelineError::EncodeFailed { .. })
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
