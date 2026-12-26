//! Pure-Rust Opus audio codec (RFC 6716 / RFC 8251) with RFC 7845 Ogg framing.
//!
//! `fc-opus` is fastconv's zero-external-dependency in-tree replacement for
//! `opus-pure`, depending only on `fc-ogg` for Ogg page framing.
//!
//! Currently implemented:
//! - RFC 6716 §3 packet framing (TOC, codes 0-3, RFC 8251 §4 padding) in [`packet`],
//! - bit-exact RFC 6716 §4.1/§5.1 range coder and Laplace energy coder,
//! - FFT-folded `O(N log N)` MDCT/IMDCT with `O(N)` twiddles (`R-MEM-07`),
//! - RFC 6716 Appendix A + RFC 8251 §§8-9 CELT decoder (all bandwidths,
//!   long/short blocks, TF resolution, spreading, recursive PVQ splitting,
//!   intensity/dual stereo, anti-collapse, postfilter, PLC),
//! - CELT-only encoder (fullband/SWB/WB/NB, 2.5/5/10/20 ms, mono/stereo,
//!   CBR/CVBR/VBR, pitch prefilter, transient/TF/spread/trim/stereo analysis),
//! - RFC 7845 `OpusHead`/`OpusTags`, `OggOpusReader`/`OggOpusWriter`, [`Trim`],
//!   and scoped parallel chunk encoding ([`encode_parallel`]).
//!
//! SILK-only and Hybrid frames are not implemented in this release and return
//! [`Error::Unsupported`] from [`OpusDecoder::decode`].
//!
//! Normative CELT tables and algorithms are derived from RFC 6716 Appendix A
//! and RFC 8251 (Simplified BSD License; Copyright (c) 2001-2012 IETF Trust,
//! CSIRO, Xiph.Org Foundation, Gregory Maxwell, Timothy B. Terriberry,
//! Jean-Marc Valin).

mod celt;
mod celt_tables;
mod decoder;
mod encoder;
mod mdct;
mod ogg;
pub mod packet;
mod pvq;
mod range_coder;
mod silk;

use std::fmt;
use std::io;
use std::sync::mpsc;

pub use decoder::OpusDecoder;
pub use encoder::OpusEncoder;
pub use ogg::{OggOpusReader, OggOpusWriter, OggPacket};

/// Re-export matching the old `fc-opus` public API surface.
pub type Packets<'a, R> = ogg::Packets<'a, R>;

/// Maximum size of a single Opus packet buffer in bytes.
pub const MAX_PACKET_BYTES: usize = 4000;
/// Maximum duration of one Opus packet in 48 kHz samples per channel (120 ms).
pub const MAX_PACKET_SAMPLES: usize = 5760;
/// Default encoder warm-up duration in milliseconds for [`encode_parallel`].
pub const DEFAULT_WARMUP_MS: u32 = 125;

/// Maximum `OpusTags` field length accepted during parsing (`R-MEM-02`).
const MAX_TAG_FIELD_BYTES: usize = 1024 * 1024;
/// Maximum number of `OpusTags` comments accepted during parsing (`R-MEM-03`).
const MAX_TAG_COMMENTS: usize = 4096;

/// Error returned by `fc-opus` operations.
#[derive(Debug)]
pub enum Error {
    /// Invalid caller argument or unsupported configuration combination.
    InvalidArgument(&'static str),
    /// Malformed Opus packet framing or corrupted CELT payload.
    InvalidPacket(&'static str),
    /// Malformed Ogg Opus header or metadata.
    InvalidData(&'static str),
    /// Encoder failure (e.g. range-coder overflow or poisoned state).
    EncodeFailed(&'static str),
    /// Feature not implemented (e.g. SILK-only or Hybrid decode).
    Unsupported(&'static str),
    /// Underlying I/O error from an Ogg reader or writer.
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg)
            | Self::InvalidPacket(msg)
            | Self::InvalidData(msg)
            | Self::EncodeFailed(msg)
            | Self::Unsupported(msg) => f.write_str(msg),
            Self::Io(err) => write!(f, "Opus I/O error: {err}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

/// Convenience result alias for `fc-opus`.
pub type Result<T> = std::result::Result<T, Error>;

/// Encoder application tuning preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Application {
    /// Voice-over-IP preset (312-sample lookahead at 48 kHz).
    Voip,
    /// Music/general audio preset (312-sample lookahead at 48 kHz).
    Audio,
    /// Low-delay preset (120-sample lookahead at 48 kHz).
    RestrictedLowdelay,
}

/// Rate-control mode for [`OpusEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateControl {
    /// Unconstrained variable bitrate.
    Vbr,
    /// Constrained variable bitrate (default).
    ConstrainedVbr,
    /// Constant bitrate.
    Cbr,
}

/// RFC 7845 §5.1 `OpusHead` identification header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusHead {
    /// Header version (must have major version 0; writer emits `1`).
    pub version: u8,
    /// Output channel count (`1..=255`).
    pub channel_count: u8,
    /// Samples per channel at 48 kHz to discard from decoder output start.
    pub pre_skip: u16,
    /// Original capture sample rate (informational, little-endian).
    pub input_sample_rate: u32,
    /// Output gain in Q7.8 dB (little-endian).
    pub output_gain: i16,
    /// Channel mapping family (`0`, `1`, or `255`).
    pub mapping_family: u8,
    /// Total elementary streams (mapping family != 0).
    pub stream_count: u8,
    /// Coupled (stereo) elementary streams (mapping family != 0).
    pub coupled_stream_count: u8,
    /// Output-to-stream channel mapping table (mapping family != 0).
    pub channel_mapping: Vec<u8>,
}

impl OpusHead {
    /// Standard 48 kHz lookahead (6.5 ms = 312 samples) for `Application::Audio`.
    pub const RECOMMENDED_PRE_SKIP: u16 = 312;

    /// Constructs a mapping-family-0 `OpusHead` for mono or stereo.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `channels` is not 1 or 2.
    pub fn new(channels: u8, sample_rate: u32) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidArgument(
                "mapping family 0 OpusHead requires 1 or 2 channels",
            ));
        }
        Ok(Self {
            version: 1,
            channel_count: channels,
            pre_skip: Self::RECOMMENDED_PRE_SKIP,
            input_sample_rate: sample_rate,
            output_gain: 0,
            mapping_family: 0,
            stream_count: 1,
            coupled_stream_count: u8::from(channels == 2),
            channel_mapping: Vec::new(),
        })
    }

    /// Constructs an `OpusHead` matching an existing [`OpusEncoder`]'s lookahead.
    #[must_use]
    pub fn for_encoder(encoder: &OpusEncoder, sample_rate: u32) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let channels = encoder.channels() as u8;
        Self {
            version: 1,
            channel_count: channels,
            pre_skip: encoder.lookahead_48k(),
            input_sample_rate: sample_rate,
            output_gain: 0,
            mapping_family: 0,
            stream_count: 1,
            coupled_stream_count: u8::from(channels == 2),
            channel_mapping: Vec::new(),
        }
    }

    /// Parses an RFC 7845 `OpusHead` packet.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidData`] if magic, version, length, or channel
    /// mapping fields are invalid.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 19 || &data[..8] != b"OpusHead" {
            return Err(Error::InvalidData("invalid OpusHead signature or length"));
        }
        let version = data[8];
        if (version & 0xF0) != 0 {
            return Err(Error::InvalidData("unsupported OpusHead major version"));
        }
        let channel_count = data[9];
        if channel_count == 0 {
            return Err(Error::InvalidData("OpusHead channel count must be nonzero"));
        }
        let pre_skip = u16::from_le_bytes([data[10], data[11]]);
        let input_sample_rate = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        let output_gain = i16::from_le_bytes([data[16], data[17]]);
        let mapping_family = data[18];

        let (stream_count, coupled_stream_count, channel_mapping) = if mapping_family == 0 {
            if channel_count > 2 {
                return Err(Error::InvalidData(
                    "mapping family 0 OpusHead supports 1 or 2 channels",
                ));
            }
            (1, u8::from(channel_count == 2), Vec::new())
        } else {
            let needed = 21_usize
                .checked_add(usize::from(channel_count))
                .ok_or(Error::InvalidData("OpusHead mapping length overflow"))?;
            if data.len() < needed {
                return Err(Error::InvalidData("truncated OpusHead channel mapping"));
            }
            let sc = data[19];
            let cc = data[20];
            let total_streams = u16::from(sc) + u16::from(cc);
            if sc == 0 || cc > sc || total_streams > 255 {
                return Err(Error::InvalidData("invalid OpusHead stream counts"));
            }
            if data[21..21 + usize::from(channel_count)]
                .iter()
                .any(|&b| b != 255 && u16::from(b) >= total_streams)
            {
                return Err(Error::InvalidData(
                    "OpusHead channel mapping index out of range",
                ));
            }
            let mut map = Vec::new();
            map.try_reserve_exact(usize::from(channel_count))
                .map_err(|_| Error::InvalidData("failed to allocate OpusHead mapping"))?;
            map.extend_from_slice(&data[21..needed]);
            (sc, cc, map)
        };

        Ok(Self {
            version,
            channel_count,
            pre_skip,
            input_sample_rate,
            output_gain,
            mapping_family,
            stream_count,
            coupled_stream_count,
            channel_mapping,
        })
    }

    /// Serializes this `OpusHead` header into bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let cap = if self.mapping_family == 0 {
            19
        } else {
            21 + self.channel_mapping.len()
        };
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(b"OpusHead");
        out.push(self.version);
        out.push(self.channel_count);
        out.extend_from_slice(&self.pre_skip.to_le_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        out.extend_from_slice(&self.output_gain.to_le_bytes());
        out.push(self.mapping_family);
        if self.mapping_family != 0 {
            out.push(self.stream_count);
            out.push(self.coupled_stream_count);
            out.extend_from_slice(&self.channel_mapping);
        }
        out
    }

    /// Builds an [`OpusDecoder`] configured for this header at `rate` Hz.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] for multichannel mapping families (> 2 ch)
    /// or [`Error::InvalidArgument`] for unsupported rates.
    pub fn decoder(&self, rate: i32) -> Result<OpusDecoder> {
        if self.mapping_family != 0 || (self.channel_count != 1 && self.channel_count != 2) {
            return Err(Error::Unsupported(
                "only mono/stereo mapping-family-0 Opus streams are supported",
            ));
        }
        let mut decoder = OpusDecoder::new(rate, usize::from(self.channel_count))?;
        decoder.gain_q8 = i32::from(self.output_gain);
        Ok(decoder)
    }
}

/// RFC 7845 §5.2 `OpusTags` metadata header.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpusTags {
    vendor: Vec<u8>,
    comments: Vec<Vec<u8>>,
}

impl OpusTags {
    /// Creates an `OpusTags` header identifying `fc-opus`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vendor: b"fastconv fc-opus".to_vec(),
            comments: Vec::new(),
        }
    }

    /// Vendor identification string bytes.
    #[must_use]
    pub fn vendor(&self) -> &[u8] {
        &self.vendor
    }

    /// List of `KEY=VALUE` comment strings.
    #[must_use]
    pub fn comments(&self) -> &[Vec<u8>] {
        &self.comments
    }

    /// Parses an RFC 7845 `OpusTags` packet with strict length bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidData`] if the signature, counts, or lengths are
    /// malformed or exceed safety bounds.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 16 || &data[..8] != b"OpusTags" {
            return Err(Error::InvalidData("invalid OpusTags signature or length"));
        }
        let mut off = 8_usize;
        let vendor_len =
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as usize;
        off += 4;
        if vendor_len > MAX_TAG_FIELD_BYTES {
            return Err(Error::InvalidData("OpusTags vendor string exceeds cap"));
        }
        let vendor_end = off
            .checked_add(vendor_len)
            .filter(|&e| e <= data.len())
            .ok_or(Error::InvalidData("truncated OpusTags vendor string"))?;
        let mut vendor = Vec::new();
        vendor
            .try_reserve_exact(vendor_len)
            .map_err(|_| Error::InvalidData("failed to allocate OpusTags vendor"))?;
        vendor.extend_from_slice(&data[off..vendor_end]);
        off = vendor_end;

        let count_bytes = data
            .get(off..off + 4)
            .ok_or(Error::InvalidData("truncated OpusTags comment count"))?;
        let count = u32::from_le_bytes([
            count_bytes[0],
            count_bytes[1],
            count_bytes[2],
            count_bytes[3],
        ]) as usize;
        off += 4;
        if count > MAX_TAG_COMMENTS {
            return Err(Error::InvalidData("OpusTags comment count exceeds cap"));
        }
        let mut comments = Vec::new();
        comments
            .try_reserve_exact(count.min(data.len().saturating_sub(off) / 4))
            .map_err(|_| Error::InvalidData("failed to allocate OpusTags comments"))?;
        for _ in 0..count {
            let len_bytes = data
                .get(off..off + 4)
                .ok_or(Error::InvalidData("truncated OpusTags comment length"))?;
            let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                as usize;
            off += 4;
            if len > MAX_TAG_FIELD_BYTES {
                return Err(Error::InvalidData("OpusTags comment exceeds cap"));
            }
            let end = off
                .checked_add(len)
                .filter(|&e| e <= data.len())
                .ok_or(Error::InvalidData("truncated OpusTags comment payload"))?;
            let mut item = Vec::new();
            item.try_reserve_exact(len)
                .map_err(|_| Error::InvalidData("failed to allocate OpusTags comment"))?;
            item.extend_from_slice(&data[off..end]);
            comments.push(item);
            off = end;
        }
        Ok(Self { vendor, comments })
    }

    /// Replaces the vendor string bytes.
    pub fn set_vendor(&mut self, vendor: impl AsRef<[u8]>) {
        self.vendor.clear();
        self.vendor.extend_from_slice(vendor.as_ref());
    }

    /// Appends a `key=value` comment entry.
    pub fn add_comment(&mut self, key: &str, value: &str) {
        let mut entry = Vec::with_capacity(key.len() + 1 + value.len());
        entry.extend_from_slice(key.as_bytes());
        entry.push(b'=');
        entry.extend_from_slice(value.as_bytes());
        self.comments.push(entry);
    }

    /// Serializes this `OpusTags` header into bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total =
            16 + self.vendor.len() + self.comments.iter().map(|c| 4 + c.len()).sum::<usize>();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"OpusTags");
        #[allow(clippy::cast_possible_truncation)]
        out.extend_from_slice(&(self.vendor.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.vendor);
        #[allow(clippy::cast_possible_truncation)]
        out.extend_from_slice(&(self.comments.len() as u32).to_le_bytes());
        for comment in &self.comments {
            #[allow(clippy::cast_possible_truncation)]
            out.extend_from_slice(&(comment.len() as u32).to_le_bytes());
            out.extend_from_slice(comment);
        }
        out
    }
}

/// RFC 7845 pre-skip and end-of-stream granule trimming helper.
///
/// Ported semantics from the replaced `opus-pure` Trim: the front skip is
/// `pre_skip.div_ceil(ticks)` while the granule clamp floors
/// `(granule - pre_skip_48k) / ticks`, which keeps the two identities equal;
/// the clamp applies on every packet with a non-negative granule (not only
/// EOS-flagged ones, which a bare-EOS final page would miss).
pub struct Trim {
    channels: usize,
    ticks: u64,
    pre_skip_48k: u64,
    skip_remaining: u64,
    emitted: u64,
}

impl Trim {
    /// Creates a trimmer matching `head.pre_skip` scaled to output `rate` Hz.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for invalid sample rate or channel count.
    pub fn new(head: &OpusHead, rate: i32, channels: usize) -> Result<Self> {
        if channels == 0 || channels > 2 {
            return Err(Error::InvalidArgument("Trim supports 1 or 2 channels"));
        }
        let ticks = match rate {
            48_000 => 1_u64,
            24_000 => 2,
            16_000 => 3,
            12_000 => 4,
            8_000 => 6,
            _ => return Err(Error::InvalidArgument("unsupported Opus sample rate")),
        };
        let pre_skip_48k = u64::from(head.pre_skip);
        Ok(Self {
            channels,
            ticks,
            pre_skip_48k,
            skip_remaining: pre_skip_48k.div_ceil(ticks),
            emitted: 0,
        })
    }

    /// Returns the subslice of `block` to retain after pre-skip and EOS trimming.
    pub fn keep<'a>(&mut self, packet: &OggPacket, block: &'a [f32]) -> &'a [f32] {
        #[allow(clippy::cast_possible_truncation)]
        let total = (block.len() / self.channels) as u64;
        let start = self.skip_remaining.min(total);
        self.skip_remaining -= start;
        let mut end = total;

        if packet.page_granule >= 0 {
            let playable = packet
                .page_granule
                .cast_unsigned()
                .saturating_sub(self.pre_skip_48k)
                / self.ticks;
            end = start + playable.saturating_sub(self.emitted).min(end - start);
        }

        self.emitted += end - start;
        if end <= start {
            return &[];
        }
        let s = usize::try_from(start)
            .unwrap_or(usize::MAX)
            .saturating_mul(self.channels)
            .min(block.len());
        let e = usize::try_from(end)
            .unwrap_or(usize::MAX)
            .saturating_mul(self.channels)
            .min(block.len());
        &block[s..e]
    }
}

/// Configuration for [`encode_parallel`].
#[derive(Debug, Clone)]
pub struct ParallelConfig {
    /// Input sample rate in Hz.
    pub sample_rate: i32,
    /// Channel count (1 or 2).
    pub channels: usize,
    /// Application preset.
    pub application: Application,
    /// Target bitrate in bps.
    pub bitrate_bps: i32,
    /// Rate-control strategy.
    pub rate_control: RateControl,
    /// Complexity (`0..=10`).
    pub complexity: i32,
    /// Warm-up duration in milliseconds encoded before each chunk (discarded).
    pub warmup_ms: u32,
    /// Maximum worker threads.
    pub threads: usize,
}

impl ParallelConfig {
    /// Creates a default parallel encoding configuration.
    #[must_use]
    pub const fn new(sample_rate: i32, channels: usize, application: Application) -> Self {
        Self {
            sample_rate,
            channels,
            application,
            bitrate_bps: if channels == 2 { 128_000 } else { 64_000 },
            rate_control: RateControl::ConstrainedVbr,
            complexity: 9,
            warmup_ms: DEFAULT_WARMUP_MS,
            threads: 1,
        }
    }

    /// Computes how many worker threads would be used for `packet_count`.
    #[must_use]
    pub fn plan(&self, packet_count: usize, _frame_samples: usize) -> ParallelPlan {
        let min_packets_per_worker = 32_usize;
        let max_by_work = packet_count / min_packets_per_worker;
        let workers = self.threads.max(1).min(max_by_work.max(1));
        ParallelPlan { workers }
    }
}

/// Execution plan computed by [`ParallelConfig::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelPlan {
    /// Worker count selected for the job.
    pub workers: usize,
}

/// Encodes `pcm` into `frame_size`-sample Opus packets across scoped threads.
///
/// Each non-leading chunk primes a fresh encoder with up to `config.warmup_ms`
/// of preceding PCM so predictor state converges before emitting packets.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] for invalid config or PCM alignment, or
/// [`Error::EncodeFailed`] if any worker fails to spawn or encode.
pub fn encode_parallel(
    config: &ParallelConfig,
    pcm: &[f32],
    frame_size: usize,
) -> Result<Vec<Vec<u8>>> {
    if config.channels == 0 || config.channels > 2 {
        return Err(Error::InvalidArgument("Opus supports 1 or 2 channels"));
    }
    let per_frame = frame_size
        .checked_mul(config.channels)
        .filter(|&v| v > 0)
        .ok_or(Error::InvalidArgument("invalid frame size"))?;
    if !pcm.len().is_multiple_of(per_frame) {
        return Err(Error::InvalidArgument(
            "PCM length must be an exact multiple of frame_size * channels",
        ));
    }
    let packet_count = pcm.len() / per_frame;
    if packet_count == 0 {
        return Ok(Vec::new());
    }
    let workers = config.plan(packet_count, frame_size).workers;
    if workers <= 1 {
        return encode_chunk(config, pcm, frame_size, 0, packet_count);
    }

    let chunk_packets = packet_count.div_ceil(workers);
    let (res_tx, res_rx) = mpsc::channel();
    let mut spawn_err: Option<Error> = None;
    let mut handles = Vec::new();
    std::thread::scope(|scope| {
        let mut scoped_handles = Vec::new();
        for (worker_idx, start_pkt) in (0..packet_count).step_by(chunk_packets).enumerate() {
            let end_pkt = (start_pkt + chunk_packets).min(packet_count);
            let tx = res_tx.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("fc-opus-{worker_idx}"))
                .spawn_scoped(scope, move || {
                    let result = encode_chunk(config, pcm, frame_size, start_pkt, end_pkt);
                    // Receiver remains live until scope exits; discard only if already closed.
                    drop(tx.send((start_pkt, result)));
                });
            if let Ok(handle) = spawned {
                scoped_handles.push(handle);
            } else {
                spawn_err = Some(Error::EncodeFailed("failed to spawn Opus worker thread"));
                break;
            }
        }
        drop(res_tx);
        for handle in scoped_handles {
            handles.push(handle.join().is_err());
        }
    });
    if handles.into_iter().any(|panicked| panicked) && spawn_err.is_none() {
        spawn_err = Some(Error::EncodeFailed("Opus worker thread panicked"));
    }

    let mut chunks = Vec::new();
    while let Ok((start, res)) = res_rx.recv() {
        chunks.push((start, res?));
    }
    if let Some(err) = spawn_err {
        return Err(err);
    }
    chunks.sort_by_key(|(start, _)| *start);
    let mut packets = Vec::new();
    packets
        .try_reserve_exact(packet_count)
        .map_err(|_| Error::EncodeFailed("failed to allocate packet output list"))?;
    for (_, mut list) in chunks {
        packets.append(&mut list);
    }
    Ok(packets)
}

fn encode_chunk(
    config: &ParallelConfig,
    pcm: &[f32],
    frame_size: usize,
    start_pkt: usize,
    end_pkt: usize,
) -> Result<Vec<Vec<u8>>> {
    let mut encoder = OpusEncoder::new(config.sample_rate, config.channels, config.application)?;
    encoder.bitrate_bps = config.bitrate_bps;
    encoder.rate_control = config.rate_control;
    encoder.complexity = config.complexity;

    let per_frame = frame_size * config.channels;
    let mut packet_buf = vec![0_u8; MAX_PACKET_BYTES];

    // Warm up predictor state using preceding frames before emitting packets.
    if start_pkt > 0 && config.warmup_ms > 0 {
        let warmup_samples = usize::try_from(
            u64::from(config.sample_rate.cast_unsigned()) * u64::from(config.warmup_ms) / 1000,
        )
        .unwrap_or(0);
        let warmup_frames = warmup_samples.div_ceil(frame_size).min(start_pkt);
        let warm_start = start_pkt - warmup_frames;
        for idx in warm_start..start_pkt {
            let s = idx * per_frame;
            encoder.encode(&pcm[s..s + per_frame], frame_size, &mut packet_buf)?;
        }
    }

    let mut out = Vec::new();
    out.try_reserve_exact(end_pkt - start_pkt)
        .map_err(|_| Error::EncodeFailed("failed to allocate chunk packet list"))?;
    for idx in start_pkt..end_pkt {
        let s = idx * per_frame;
        let written = encoder.encode(&pcm[s..s + per_frame], frame_size, &mut packet_buf)?;
        let mut pkt = Vec::new();
        pkt.try_reserve_exact(written)
            .map_err(|_| Error::EncodeFailed("failed to allocate encoded Opus packet"))?;
        pkt.extend_from_slice(&packet_buf[..written]);
        out.push(pkt);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct FailingWriter {
        remaining: usize,
    }

    impl io::Write for FailingWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.remaining == 0 {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "boom"));
            }
            let n = buf.len().min(self.remaining);
            self.remaining -= n;
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn silk_and_hybrid_return_unsupported() -> Result<()> {
        let mut dec = OpusDecoder::new(48_000, 1)?;
        let mut out = vec![0.0_f32; 960];
        let silk_pkt = packet::build_code0(0, false, &[0, 0, 0]);
        assert!(matches!(
            dec.decode(&silk_pkt, 960, &mut out),
            Err(Error::Unsupported(_))
        ));
        let hybrid_pkt = packet::build_code0(12, false, &[0, 0, 0]);
        assert!(matches!(
            dec.decode(&hybrid_pkt, 960, &mut out),
            Err(Error::Unsupported(_))
        ));
        Ok(())
    }

    #[test]
    fn opus_head_and_tags_roundtrip_and_reject_invalid() -> Result<()> {
        let head = OpusHead::new(2, 44_100)?;
        let parsed = OpusHead::parse(&head.to_bytes())?;
        assert_eq!(parsed, head);
        assert_eq!(parsed.pre_skip, OpusHead::RECOMMENDED_PRE_SKIP);

        let mut bad_ver = head.to_bytes();
        bad_ver[8] = 0x10;
        assert!(matches!(
            OpusHead::parse(&bad_ver),
            Err(Error::InvalidData(_))
        ));

        assert!(matches!(
            OpusHead::new(3, 48_000),
            Err(Error::InvalidArgument(_))
        ));

        let mut tags = OpusTags::new();
        tags.add_comment("TITLE", "Test");
        let parsed_tags = OpusTags::parse(&tags.to_bytes())?;
        assert_eq!(parsed_tags.vendor(), b"fastconv fc-opus");
        assert_eq!(parsed_tags.comments(), &[b"TITLE=Test".to_vec()]);

        let mut huge_vendor = b"OpusTags".to_vec();
        huge_vendor.extend_from_slice(&(2_u32 * 1024 * 1024).to_le_bytes());
        huge_vendor.extend_from_slice(&0_u32.to_le_bytes());
        assert!(matches!(
            OpusTags::parse(&huge_vendor),
            Err(Error::InvalidData(_))
        ));
        Ok(())
    }

    #[test]
    fn ogg_writer_poisons_on_error_and_reader_stops_at_eos() -> Result<()> {
        let head = OpusHead::new(1, 48_000)?;
        let mut enc = OpusEncoder::new(48_000, 1, Application::Audio)?;
        let mut pkt = vec![0_u8; MAX_PACKET_BYTES];
        let n = enc.encode(&vec![0.0_f32; 960], 960, &mut pkt)?;

        let sink = FailingWriter { remaining: 110 };
        let mut writer = OggOpusWriter::new(sink, head.clone())?;
        writer.set_page_target(1);
        writer.write_packet(&pkt[..n])?;
        assert!(writer.write_packet(&pkt[..n]).is_err());
        assert!(matches!(writer.finish(), Err(Error::EncodeFailed(_))));

        // Valid stream followed by trailing garbage stops cleanly at EOS.
        let mut writer = OggOpusWriter::new(Vec::new(), head)?;
        writer.write_packet(&pkt[..n])?;
        writer.write_packet(&pkt[..n])?;
        let mut bytes = writer.finish()?;
        bytes.extend_from_slice(b"trailing-garbage-bytes");
        let mut reader = OggOpusReader::new(Cursor::new(bytes))?;
        let mut count = 0_usize;
        for item in reader.packets() {
            assert_ne!(item?.data, [] as [u8; 0]);
            count += 1;
        }
        assert_eq!(count, 2);
        Ok(())
    }

    fn ogg_page_crc(bytes: &[u8]) -> u32 {
        let mut crc = 0_u32;
        for &byte in bytes {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                if crc & 0x8000_0000 != 0 {
                    crc = (crc << 1) ^ 0x04C1_1DB7;
                } else {
                    crc <<= 1;
                }
            }
        }
        crc
    }

    #[test]
    fn ogg_reader_accepts_zero_segment_eos_and_rejects_truncation() -> Result<()> {
        let head = OpusHead::new(1, 48_000)?;
        let mut enc = OpusEncoder::new(48_000, 1, Application::Audio)?;
        let mut pkt = vec![0_u8; 256];
        let n = enc.encode(&vec![0.0_f32; 960], 960, &mut pkt)?;

        let mut writer = OggOpusWriter::new(Vec::new(), head)?;
        writer.set_page_target(1);
        writer.write_packet(&pkt[..n])?;
        let mut bytes = writer.finish()?;

        // Locate the last OggS page and strip its EOS flag (recompute CRC).
        let last_pos = bytes
            .windows(4)
            .rposition(|w| w == b"OggS")
            .ok_or(Error::InvalidData("missing OggS"))?;
        bytes[last_pos + 5] &= !0x04;
        bytes[last_pos + 22..last_pos + 26].fill(0);
        let crc = ogg_page_crc(&bytes[last_pos..]);
        bytes[last_pos + 22..last_pos + 26].copy_from_slice(&crc.to_le_bytes());

        // Truncated (no EOS page): must fail with InvalidData.
        let mut reader = OggOpusReader::new(Cursor::new(bytes.clone()))?;
        let mut seen = 0_usize;
        let mut saw_invalid = false;
        for item in reader.packets() {
            match item {
                Ok(_) => seen += 1,
                Err(Error::InvalidData(_)) => saw_invalid = true,
                Err(err) => return Err(err),
            }
        }
        assert_eq!(seen, 1);
        assert!(saw_invalid);

        // Append a valid zero-segment EOS page on the same serial (seq 3).
        let seq = u32::from_le_bytes([
            bytes[last_pos + 18],
            bytes[last_pos + 19],
            bytes[last_pos + 20],
            bytes[last_pos + 21],
        ]) + 1;
        let mut eos_page = Vec::with_capacity(27);
        eos_page.extend_from_slice(b"OggS");
        eos_page.push(0); // version
        eos_page.push(0x04); // EOS
        eos_page.extend_from_slice(&960_u64.to_le_bytes()); // granule
        eos_page.extend_from_slice(&0_u32.to_le_bytes()); // serial
        eos_page.extend_from_slice(&seq.to_le_bytes());
        eos_page.extend_from_slice(&[0; 4]); // CRC placeholder
        eos_page.push(0); // zero segments
        let eos_crc = ogg_page_crc(&eos_page);
        eos_page[22..26].copy_from_slice(&eos_crc.to_le_bytes());
        bytes.extend_from_slice(&eos_page);
        // Trailing corrupt OggS page after EOS must not be read.
        bytes.extend_from_slice(b"OggS\x00\x00corrupt-trailing");

        let mut reader = OggOpusReader::new(Cursor::new(bytes))?;
        let mut count = 0_usize;
        for item in reader.packets() {
            assert_ne!(item?.data, [] as [u8; 0]);
            count += 1;
        }
        assert_eq!(count, 1);
        Ok(())
    }

    #[test]
    fn encoder_validates_exact_length_and_cbr_buffer_size() -> Result<()> {
        let mut enc = OpusEncoder::new(48_000, 2, Application::Audio)?;
        enc.rate_control = RateControl::Cbr;
        enc.bitrate_bps = 128_000;
        let mut out = vec![0_u8; 64];
        assert!(matches!(
            enc.encode(&vec![0.0_f32; 960 * 2], 960, &mut out),
            Err(Error::InvalidArgument(_))
        ));
        let mut big = vec![0_u8; MAX_PACKET_BYTES];
        assert!(matches!(
            enc.encode(&vec![0.0_f32; 100], 960, &mut big),
            Err(Error::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn parallel_encode_and_plc_roundtrip() -> Result<()> {
        let frames = 96_usize;
        let frame_size = 960_usize;
        let total = frames * frame_size;
        let mut pcm = Vec::with_capacity(total);
        for i in 0..total {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f32 / 48_000.0;
            pcm.push(0.4 * (std::f32::consts::TAU * 440.0 * t).sin());
        }
        let mut cfg = ParallelConfig::new(48_000, 1, Application::Audio);
        cfg.bitrate_bps = 64_000;
        cfg.threads = 3;
        assert!(cfg.plan(frames, frame_size).workers >= 2);
        let packets = encode_parallel(&cfg, &pcm, frame_size)?;
        assert_eq!(packets.len(), frames);

        let mut dec = OpusDecoder::new(48_000, 1)?;
        let mut out = vec![0.0_f32; frame_size];
        for pkt in &packets {
            let n = dec.decode(pkt, frame_size, &mut out)?;
            assert_eq!(n, frame_size);
        }
        // Exercise both pitch-based (<5) and noise-based (>=5) PLC.
        for _ in 0..7 {
            let n = dec.conceal(frame_size, &mut out)?;
            assert_eq!(n, frame_size);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }
}
