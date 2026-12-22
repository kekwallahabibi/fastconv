//! Public encoder API: planar `f32` PCM in, an Ogg Vorbis stream out to a
//! `Write` sink. Pages follow the usual Vorbis layout: the identification
//! header alone on the BOS page, comment + setup sharing the next page,
//! then audio pages with granule positions equal to rendered samples.

use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::io::{self, Write};
use std::num::{NonZeroU8, NonZeroU32};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use fc_ogg::{PacketWriteEndInfo, PacketWriter};

use crate::bitpack::BitWriter;
use crate::floor1;
use crate::mdct::{Mdct, Windows};
use crate::psy;
use crate::residue;
use crate::setup::{CodecSetup, FINE_BOUND, SPLIT};

/// PCM frames appended (and emitted) per step of `encode_audio_block`, so a
/// single huge caller block never inflates the buffered tail or the cost of
/// front compaction.
const APPEND_CHUNK_FRAMES: usize = 4_096;

/// How the encoder spends bits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum BitrateManagementStrategy {
    /// Variable bitrate at a quality from -0.2 (smallest) to 1.0 (best);
    /// 0.4 is roughly 128 kbit/s stereo at 44.1 kHz.
    QualityVbr {
        /// Target quality, clamped to `[-0.2, 1.0]`; non-finite is an error.
        target_quality: f32,
    },
    /// Targets an average bitrate, in bit/s, by picking the quantizer step up
    /// front; the realized rate is approximate (no reservoir feedback).
    Abr {
        /// Average bitrate in bits per second.
        average_bitrate: NonZeroU32,
    },
    /// Managed bitrate under a hard maximum, in bit/s. Treated like [`Abr`]
    /// at the maximum (no hard limiter is streamed).
    ConstrainedAbr {
        /// Maximum bitrate in bits per second.
        maximum_bitrate: NonZeroU32,
    },
    /// Managed bitrate with any of a minimum, an average and a maximum.
    /// The average wins when present, else the maximum, else the minimum; only
    /// that value selects the step, the others are not enforced.
    Managed {
        /// Bit/s floor.
        minimum_bitrate: Option<NonZeroU32>,
        /// Bit/s target.
        average_bitrate: Option<NonZeroU32>,
        /// Bit/s ceiling.
        maximum_bitrate: Option<NonZeroU32>,
    },
}

impl Default for BitrateManagementStrategy {
    fn default() -> Self {
        Self::QualityVbr {
            target_quality: 0.5,
        }
    }
}

/// Why building or writing the encoder failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The VBR quality is NaN or infinite.
    InvalidQuality,
    /// A comment tag is empty or not ASCII 0x20-0x7D without `=` (Vorbis I §5.2.3).
    InvalidCommentTag,
    /// A comment (`TAG=value`) is 4 GiB or longer (its length field is 32 bits).
    CommentTooLong,
    /// [`BitrateManagementStrategy::Managed`] with no bitrate set.
    MissingBitrate,
    /// A block has a different number of channels than the encoder.
    ChannelMismatch {
        /// The encoder's channel count.
        expected: usize,
        /// The block's channel count.
        actual: usize,
    },
    /// A block's channels have different lengths.
    LengthMismatch,
    /// The stream broke earlier (a sink error, or encode after finish).
    StreamBroken,
    /// The sink (or an internal allocation/validation) failed. The stream is
    /// incomplete; the wrapped error names the cause.
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQuality => f.write_str("the VBR quality is not finite"),
            Self::InvalidCommentTag => {
                f.write_str("invalid comment tag (empty, or not ASCII 0x20-0x7D without '=')")
            }
            Self::CommentTooLong => f.write_str("a comment is 4 GiB or longer"),
            Self::MissingBitrate => f.write_str("managed bitrate with no bitrate set"),
            Self::ChannelMismatch { expected, actual } => {
                write!(f, "block has {actual} channels, the encoder {expected}")
            }
            Self::LengthMismatch => f.write_str("block channels differ in length"),
            Self::StreamBroken => f.write_str("the stream is incomplete after an earlier failure"),
            Self::Io(error) => write!(f, "Vorbis I/O or internal error: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Configures an [`Encoder`].
pub struct EncoderBuilder<W: Write> {
    rate: NonZeroU32,
    channels: NonZeroU8,
    sink: W,
    strategy: BitrateManagementStrategy,
    serial: Option<i32>,
    comments: Vec<Vec<u8>>,
    bad_comment: Option<Error>,
}

impl<W: Write> fmt::Debug for EncoderBuilder<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderBuilder")
            .field("rate", &self.rate)
            .field("channels", &self.channels)
            .field("strategy", &self.strategy)
            .field("serial", &self.serial)
            .field("comments", &self.comments.len())
            .finish_non_exhaustive()
    }
}

impl<W: Write> EncoderBuilder<W> {
    /// An encoder of `channels` channels at `rate` Hz into `sink`
    /// (default: VBR quality 0.5, a random non-zero stream serial, no
    /// comments). Channels are in Vorbis order (Vorbis I §4.3.9).
    pub fn new(rate: NonZeroU32, channels: NonZeroU8, sink: W) -> Self {
        Self {
            rate,
            channels,
            sink,
            strategy: BitrateManagementStrategy::default(),
            serial: None,
            comments: Vec::new(),
            bad_comment: None,
        }
    }

    /// How bits are spent.
    #[must_use]
    pub fn bitrate_management_strategy(mut self, strategy: BitrateManagementStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// The Ogg stream serial number. The default is random per process;
    /// serial 0 is remapped to 1 because the zero serial is reserved.
    #[must_use]
    pub fn stream_serial(mut self, serial: i32) -> Self {
        self.serial = Some(serial);
        self
    }

    /// A `TAG=value` user comment, added in call order. The tag must be
    /// non-empty ASCII 0x20-0x7D without `=` (else [`build`](Self::build)
    /// returns [`Error::InvalidCommentTag`]).
    #[must_use]
    pub fn comment_tag(mut self, tag: impl AsRef<str>, value: impl AsRef<str>) -> Self {
        let tag_bytes = tag.as_ref().as_bytes();
        let bad_tag = tag_bytes.is_empty()
            || tag_bytes
                .iter()
                .any(|&byte| !(0x20..=0x7D).contains(&byte) || byte == b'=');
        let mut comment = tag_bytes.to_vec();
        comment.push(b'=');
        comment.extend_from_slice(value.as_ref().as_bytes());
        if self.bad_comment.is_none() {
            if bad_tag {
                self.bad_comment = Some(Error::InvalidCommentTag);
            } else if u32::try_from(comment.len()).is_err() {
                self.bad_comment = Some(Error::CommentTooLong);
            }
        }
        self.comments.push(comment);
        self
    }

    /// Sets the encoder up and writes the three header packets to the sink.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCommentTag`]/[`Error::CommentTooLong`] for the first
    /// invalid comment, [`Error::InvalidQuality`] for a non-finite quality,
    /// [`Error::MissingBitrate`] for an empty managed strategy, and
    /// [`Error::Io`] when the sink fails.
    pub fn build(self) -> Result<Encoder<W>, Error> {
        let Self {
            rate,
            channels,
            sink,
            strategy,
            serial,
            comments,
            bad_comment,
        } = self;
        if let Some(error) = bad_comment {
            return Err(error);
        }
        let channels = usize::from(channels.get());
        let rate = rate.get();
        let step = resolve_step(strategy, rate, channels)?;
        let setup = CodecSetup::build(channels, rate, step).map_err(Error::from)?;
        let short_mdct = Mdct::new(setup.bs0)?;
        let long_mdct = Mdct::new(setup.bs1)?;
        let serial = serial.map_or_else(random_serial, nonzero_serial);
        let ident = setup.ident_packet();
        let comment = crate::setup::comment_packet(&comments)?;
        let setup_packet = setup.setup_packet()?;
        let ogg = PacketWriter::new(sink);
        let mut encoder = Encoder::new(setup, short_mdct, long_mdct, serial, ogg);
        encoder.write_headers(&ident, &comment, &setup_packet)?;
        Ok(encoder)
    }
}

fn nonzero_serial(value: i32) -> u32 {
    let bits = u32::from_le_bytes(value.to_le_bytes());
    if bits == 0 { 1 } else { bits }
}

fn random_serial() -> u32 {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::from(duration.subsec_nanos()) ^ duration.as_secs().wrapping_mul(1_000_000_007)
        });
    let hashed = RandomState::new().hash_one((counter, nanos));
    let serial = u32::try_from(hashed & 0xFFFF_FFFF).unwrap_or(u32::MAX);
    if serial == 0 { 1 } else { serial }
}

fn resolve_step(
    strategy: BitrateManagementStrategy,
    rate: u32,
    channels: usize,
) -> Result<f32, Error> {
    let channels_u32 = u32::try_from(channels).unwrap_or(u32::MAX);
    let step = match strategy {
        BitrateManagementStrategy::QualityVbr { target_quality } => {
            if !target_quality.is_finite() {
                return Err(Error::InvalidQuality);
            }
            psy::step_for_quality(target_quality)
        }
        BitrateManagementStrategy::Abr { average_bitrate } => {
            psy::step_for_bitrate(average_bitrate.get(), rate, channels_u32)
        }
        BitrateManagementStrategy::ConstrainedAbr { maximum_bitrate } => {
            psy::step_for_bitrate(maximum_bitrate.get(), rate, channels_u32)
        }
        BitrateManagementStrategy::Managed {
            minimum_bitrate,
            average_bitrate,
            maximum_bitrate,
        } => {
            let chosen = average_bitrate
                .or(maximum_bitrate)
                .or(minimum_bitrate)
                .ok_or(Error::MissingBitrate)?;
            psy::step_for_bitrate(chosen.get(), rate, channels_u32)
        }
    };
    Ok(step.clamp(0.002, 0.30))
}

/// A Vorbis encoder writing an Ogg stream to `W`. Dropping it without
/// [`finish`](Self::finish) makes a best-effort attempt to end the stream
/// (errors ignored); call `finish` to observe them and recover the sink.
pub struct Encoder<W: Write> {
    ogg: Option<PacketWriter<W>>,
    setup: CodecSetup,
    serial: u32,
    short_mdct: Mdct,
    long_mdct: Mdct,
    channels: usize,
    /// Timeline PCM planes; index 0 is timeline position `buf_start`.
    pcm: Vec<Vec<f32>>,
    buf_start: i64,
    /// Total real samples fed (timeline end, exclusive).
    total_fed: i64,
    /// Output-segment timeline start for the next block to emit.
    next_output_start: i64,
    prev_long: Option<bool>,
    prev_size: Option<usize>,
    /// Decided flag for the block at `next_output_start`, if known.
    pending_long: Option<bool>,
    blocks_emitted: u64,
    /// Body bytes laced into the open Ogg page but not yet flushed.
    page_bytes: usize,
    /// Packets laced into the open Ogg page but not yet flushed.
    page_packets: usize,
    finishing: bool,
    finished: bool,
    broken: bool,
    // Reused scratch (capacities bounded by block size and channel count).
    segment: Vec<Vec<f32>>,
    spectra: Vec<Vec<f32>>,
    amps: Vec<Vec<f32>>,
    region: Vec<Vec<f32>>,
    window: Vec<f32>,
    pv_coarse: Vec<i32>,
    pv_fine: Vec<i32>,
}

impl<W: Write> fmt::Debug for Encoder<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("channels", &self.channels)
            .field("blocks_emitted", &self.blocks_emitted)
            .finish_non_exhaustive()
    }
}

impl<W: Write> Encoder<W> {
    fn new(
        setup: CodecSetup,
        short_mdct: Mdct,
        long_mdct: Mdct,
        serial: u32,
        ogg: PacketWriter<W>,
    ) -> Self {
        let channels = setup.channels;
        let half_long = setup.bs1 / 2;
        let priming = setup.bs1 / 2;
        let mut pcm: Vec<Vec<f32>> = Vec::new();
        let mut segment: Vec<Vec<f32>> = Vec::new();
        let mut spectra: Vec<Vec<f32>> = Vec::new();
        let mut amps: Vec<Vec<f32>> = Vec::new();
        let mut region: Vec<Vec<f32>> = Vec::new();
        for _ in 0..channels {
            pcm.push(vec![0.0_f32; priming]);
            segment.push(vec![0.0_f32; setup.bs1]);
            spectra.push(vec![0.0_f32; half_long]);
            amps.push(vec![0.0_f32; half_long]);
            region.push(vec![0.0_f32; half_long]);
        }
        let bs1_long = setup.bs1;
        Self {
            ogg: Some(ogg),
            next_output_start: -i64::try_from(bs1_long).unwrap_or(i64::MAX) / 2,
            buf_start: -i64::try_from(bs1_long).unwrap_or(i64::MAX) / 2,
            total_fed: 0,
            prev_long: None,
            prev_size: None,
            pending_long: None,
            blocks_emitted: 0,
            page_bytes: 0,
            page_packets: 0,
            finishing: false,
            finished: false,
            broken: false,
            serial,
            setup,
            short_mdct,
            long_mdct,
            channels,
            pcm,
            segment,
            spectra,
            amps,
            region,
            window: vec![0.0_f32; bs1_long],
            pv_coarse: vec![0; half_long * channels],
            pv_fine: vec![0; half_long * channels],
        }
    }

    fn write_headers(
        &mut self,
        ident: &[u8],
        comment: &[u8],
        setup_packet: &[u8],
    ) -> Result<(), Error> {
        let ogg = self.ogg.as_mut().ok_or(Error::StreamBroken)?;
        ogg.write_packet(ident, self.serial, PacketWriteEndInfo::EndPage, 0)?;
        ogg.write_packet(comment, self.serial, PacketWriteEndInfo::NormalPacket, 0)?;
        ogg.write_packet(setup_packet, self.serial, PacketWriteEndInfo::EndPage, 0)?;
        Ok(())
    }

    fn check_usable(&self) -> Result<(), Error> {
        if self.broken || self.finished || self.ogg.is_none() {
            Err(Error::StreamBroken)
        } else {
            Ok(())
        }
    }

    /// Encodes one block of planar samples (one slice per channel in Vorbis
    /// order; all one length). Any block length works, empty included.
    /// Non-finite samples are treated as silence.
    ///
    /// # Errors
    ///
    /// [`Error::ChannelMismatch`] when the block's channel count differs,
    /// [`Error::LengthMismatch`] when channels differ in length (nothing is
    /// encoded and the encoder stays usable), [`Error::Io`] when the sink
    /// fails, and [`Error::StreamBroken`] after an earlier failure.
    pub fn encode_audio_block<B: AsRef<[f32]>>(
        &mut self,
        block: impl IntoIterator<Item = B>,
    ) -> Result<(), Error> {
        self.check_usable()?;
        let block: Vec<B> = block.into_iter().collect();
        if block.len() != self.channels {
            return Err(Error::ChannelMismatch {
                expected: self.channels,
                actual: block.len(),
            });
        }
        let planes: Vec<&[f32]> = block.iter().map(AsRef::as_ref).collect();
        let frames = planes.first().map_or(0, |plane| plane.len());
        if planes.iter().any(|plane| plane.len() != frames) {
            return Err(Error::LengthMismatch);
        }
        if frames == 0 {
            return Ok(());
        }
        // Feed in bounded chunks so the buffered tail stays small no matter
        // how large a single caller block is: appending everything first would
        // make front compaction quadratic and grow memory with the block.
        let mut pushed = 0_usize;
        while pushed < frames {
            let count = (frames - pushed).min(APPEND_CHUNK_FRAMES);
            // Reserve every channel before touching any, so an allocation
            // failure cannot leave the channel timelines out of sync.
            let mut reserve_error = None;
            for plane in &mut self.pcm {
                if let Err(error) = plane.try_reserve(count) {
                    reserve_error = Some(error);
                    break;
                }
            }
            if let Some(error) = reserve_error {
                self.broken = true;
                return Err(Error::Io(error.into()));
            }
            for (index, source) in planes.iter().enumerate() {
                let target = self.pcm.get_mut(index).ok_or(Error::StreamBroken)?;
                let chunk = source.get(pushed..pushed + count).unwrap_or(&[]);
                target.extend(chunk.iter().map(
                    |&sample| {
                        if sample.is_finite() { sample } else { 0.0 }
                    },
                ));
            }
            self.total_fed = self
                .total_fed
                .checked_add(i64::try_from(count).unwrap_or(i64::MAX))
                .unwrap_or(i64::MAX);
            self.emit_ready()?;
            pushed += count;
        }
        Ok(())
    }

    /// Ends the stream (last pages, EOS flag set) and returns the sink.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] when the sink fails now, [`Error::StreamBroken`] when
    /// the stream broke before; the sink is dropped either way.
    pub fn finish(mut self) -> Result<W, Error> {
        let result = self.finish_inner();
        let ogg = self.ogg.take();
        match (result, ogg) {
            (Ok(()), Some(writer)) => {
                let mut sink = writer.into_inner();
                sink.flush()?;
                Ok(sink)
            }
            (Err(error), Some(writer)) => {
                drop(writer.into_inner());
                Err(error)
            }
            (_, None) => Err(Error::StreamBroken),
        }
    }

    fn finish_inner(&mut self) -> Result<(), Error> {
        if self.finished {
            return Ok(());
        }
        self.check_usable()?;
        self.finishing = true;
        loop {
            let cur_long = match self.pending_long.take() {
                Some(flag) => flag,
                None => self.decide_flag(self.next_output_start).unwrap_or(true),
            };
            let seg_len = self.segment_length(cur_long);
            let after = self.next_output_start + seg_len;
            let next_long = self.decide_flag(after).unwrap_or(true);
            let eos = self.blocks_emitted >= 1 && after >= self.total_fed;
            self.emit_block(cur_long, next_long, eos)?;
            self.pending_long = Some(next_long);
            if eos {
                break;
            }
        }
        self.finished = true;
        Ok(())
    }

    fn segment_length(&self, cur_long: bool) -> i64 {
        let cur_size = if cur_long {
            self.setup.bs1
        } else {
            self.setup.bs0
        };
        let prev_size = self.prev_size.unwrap_or(cur_size);
        i64::try_from((prev_size + cur_size) / 4).unwrap_or(i64::MAX)
    }

    /// Decides the next block size at output position `output_start`:
    /// `Some(true)` long, `Some(false)` short. Returns `None` while
    /// streaming lookahead is unavailable.
    fn decide_flag(&mut self, output_start: i64) -> Option<bool> {
        let half_long = i64::try_from(self.setup.bs1 / 2).unwrap_or(i64::MAX);
        if !self.finishing && self.total_fed < output_start + half_long {
            return None;
        }
        // Extract the lookahead region [output_start, output_start+half_long)
        // into scratch planes (zero-padded beyond the fed timeline).
        let region_len = usize::try_from(half_long).unwrap_or(0);
        let buf_start = self.buf_start;
        for (channel, plane) in self.pcm.iter().enumerate() {
            let scratch = self.region.get_mut(channel)?;
            for (slot_index, slot) in scratch.iter_mut().take(region_len).enumerate() {
                let timeline = output_start + i64::try_from(slot_index).unwrap_or(i64::MAX);
                let offset = timeline - buf_start;
                *slot = match usize::try_from(offset) {
                    Ok(index) => plane.get(index).copied().unwrap_or(0.0),
                    Err(_) => 0.0,
                };
            }
        }
        let refs: Vec<&[f32]> = self
            .region
            .iter()
            .map(|plane| plane.get(..region_len).unwrap_or(&[]))
            .collect();
        Some(!psy::is_transient(&refs))
    }

    fn emit_ready(&mut self) -> Result<(), Error> {
        loop {
            let Some(cur_long) = self
                .pending_long
                .or_else(|| self.decide_flag(self.next_output_start))
            else {
                return Ok(());
            };
            let seg_len = self.segment_length(cur_long);
            let after = self.next_output_start + seg_len;
            let Some(next_long) = self.decide_flag(after) else {
                self.pending_long = Some(cur_long);
                return Ok(());
            };
            self.emit_block(cur_long, next_long, false)?;
            self.pending_long = Some(next_long);
        }
    }

    fn segment_start(&self, output_start: i64, cur_long: bool) -> i64 {
        let offset = i64::try_from((self.setup.bs1 - self.setup.bs0) / 4).unwrap_or(i64::MAX);
        match (self.prev_long, cur_long) {
            (Some(true), false) => output_start + offset,
            (Some(false), true) => output_start - offset,
            _ => output_start,
        }
    }

    fn emit_block(&mut self, cur_long: bool, next_long: bool, eos: bool) -> Result<(), Error> {
        let blocksize = if cur_long {
            self.setup.bs1
        } else {
            self.setup.bs0
        };
        let half = blocksize / 2;
        let prev_long = self.prev_long.unwrap_or(cur_long);
        let output_start = self.next_output_start;
        let seg_len = self.segment_length(cur_long);
        let seg_start = self.segment_start(output_start, cur_long);

        // Extract and window each channel segment, then forward MDCT.
        let windows = Windows::new(
            self.short_mdct.window_curve(),
            self.long_mdct.window_curve(),
            self.setup.bs0,
            self.setup.bs1,
        )
        .map_err(Error::from)?;
        windows.fill(
            &mut self.window[..blocksize],
            prev_long,
            cur_long,
            next_long,
        );
        let buf_start = self.buf_start;
        for channel in 0..self.channels {
            let Some(plane) = self.pcm.get(channel) else {
                return Err(Error::StreamBroken);
            };
            let Some(segment) = self.segment.get_mut(channel) else {
                return Err(Error::StreamBroken);
            };
            let Some(spectrum) = self.spectra.get_mut(channel) else {
                return Err(Error::StreamBroken);
            };
            for (index, slot) in segment.iter_mut().take(blocksize).enumerate() {
                let timeline = seg_start + i64::try_from(index).unwrap_or(i64::MAX);
                let offset = timeline - buf_start;
                *slot = match usize::try_from(offset) {
                    Ok(sample_index) => plane.get(sample_index).copied().unwrap_or(0.0),
                    Err(_) => 0.0,
                };
            }
            for (sample, &weight) in segment
                .iter_mut()
                .take(blocksize)
                .zip(self.window.iter().take(blocksize))
            {
                *sample *= weight;
            }
            let mdct = if cur_long {
                &mut self.long_mdct
            } else {
                &mut self.short_mdct
            };
            let input = segment.get(..blocksize).unwrap_or(&[]);
            let output = spectrum.get_mut(..half).unwrap_or(&mut []);
            mdct.forward(input, output);
            for value in output.iter_mut() {
                if !value.is_finite() {
                    *value = 0.0;
                }
            }
        }

        // PCM is already appended and `total_fed` advanced, so a failure here
        // must latch the stream as broken: retrying would append again and
        // silently restart from the retained prefix.
        let packet = match self.build_packet(cur_long, prev_long, next_long, half) {
            Ok(packet) => packet,
            Err(error) => {
                self.broken = true;
                return Err(error);
            }
        };
        let rendered_end = output_start + seg_len;
        let granule = if eos {
            self.total_fed
        } else {
            rendered_end.clamp(0, self.total_fed)
        };
        let granule_u64 = u64::try_from(granule).unwrap_or(u64::MAX);
        self.write_audio_packet(&packet, eos, granule_u64)?;

        self.next_output_start = rendered_end;
        self.prev_long = Some(cur_long);
        self.prev_size = Some(blocksize);
        self.blocks_emitted = self.blocks_emitted.saturating_add(1);
        self.compact_maybe(seg_start);
        Ok(())
    }

    /// Writes one audio packet and tracks the open Ogg page. Pages are paged
    /// out like libogg: once a page holds more than 4 KiB and at least four
    /// packets, flush it instead of waiting for the 255-segment cap. Without
    /// this a quiet stream stays buffered for seconds and forces the
    /// downstream muxer to hold matching video.
    fn write_audio_packet(&mut self, packet: &[u8], eos: bool, granule: u64) -> Result<(), Error> {
        let info = if eos {
            PacketWriteEndInfo::EndStream
        } else if self.page_bytes + packet.len() > 4_096 && self.page_packets + 1 >= 4 {
            PacketWriteEndInfo::EndPage
        } else {
            PacketWriteEndInfo::NormalPacket
        };
        let ogg = self.ogg.as_mut().ok_or(Error::StreamBroken)?;
        ogg.write_packet(packet, self.serial, info, granule)
            .map_err(|error| {
                self.broken = true;
                Error::Io(error)
            })?;
        // Resync from the writer: it can flush a page on its own when the
        // segment table fills, so accumulated counters would drift. An open
        // page is detected by its segment count, not its body length: a page
        // can hold just the zero-length tail lace of a 255-byte multiple.
        let pending = ogg.pending_body_bytes();
        if ogg.pending_segments() == 0 {
            self.page_bytes = 0;
            self.page_packets = 0;
        } else if pending < self.page_bytes + packet.len() {
            // A full page was flushed while lacing this packet; only its tail
            // is still open and this packet ends there.
            self.page_bytes = pending;
            self.page_packets = 1;
        } else {
            self.page_bytes = pending;
            self.page_packets += 1;
        }
        Ok(())
    }

    fn compact_maybe(&mut self, seg_start: i64) {
        // Retain one long block of history before the current segment start
        // (transition segments can start behind the previous segment), and
        // only drop in large amortized chunks.
        let drop_floor = seg_start - i64::try_from(self.setup.bs1).unwrap_or(i64::MAX);
        let backlog = drop_floor - self.buf_start;
        if backlog >= 65_536 {
            let drop_count = usize::try_from(backlog).unwrap_or(0);
            // Every plane has the same length by construction; only advance the
            // timeline when all of them really shrink, so a short plane can
            // never desync `buf_start` from the data.
            if self.pcm.iter().all(|plane| plane.len() >= drop_count) {
                for plane in &mut self.pcm {
                    let len = plane.len();
                    plane.copy_within(drop_count.., 0);
                    plane.truncate(len - drop_count);
                }
                self.buf_start += backlog;
            }
        }
    }

    fn build_packet(
        &mut self,
        cur_long: bool,
        prev_long: bool,
        next_long: bool,
        half: usize,
    ) -> Result<Vec<u8>, Error> {
        let mut writer = BitWriter::with_capacity(2048)?;
        writer.write_bit(false)?; // audio packet type
        writer.write_bits(u32::from(cur_long), 1)?; // mode number (0 short, 1 long)
        if cur_long {
            writer.write_bit(prev_long)?;
            writer.write_bit(next_long)?;
        }
        for channel in 0..self.channels {
            let coeff = self
                .spectra
                .get(channel)
                .and_then(|plane| plane.get(..half))
                .unwrap_or(&[]);
            let amps = self.amps.get_mut(channel).ok_or(Error::StreamBroken)?;
            let amps_slice = amps.get_mut(..half).unwrap_or(&mut []);
            floor1::encode_channel(&mut writer, coeff, &self.setup.floor_book, amps_slice)?;
        }
        // Quantize residue: normalized coefficients split coarse/fine.
        self.quantize_residue(half);
        let total = half * self.channels;
        let coarse = self.pv_coarse.get(..total).unwrap_or(&[]);
        let fine = self.pv_fine.get(..total).unwrap_or(&[]);
        residue::encode(
            &mut writer,
            &residue::ResidueBooks {
                coarse_book: &self.setup.coarse_book,
                fine_book: &self.setup.fine_book,
                class_book: &self.setup.class_book,
                coarse_offset: self.setup.coarse_bound,
                fine_offset: FINE_BOUND,
            },
            coarse,
            fine,
        )?;
        writer.into_bytes().map_err(Error::from)
    }

    fn quantize_residue(&mut self, half: usize) {
        let step = self.setup.fine_step;
        let q_max = crate::bitpack::i32_from_f32((16.0_f32 / step.max(1e-6)).ceil());
        for bin in 0..half {
            for channel in 0..self.channels {
                let index = bin * self.channels + channel;
                let coeff = self
                    .spectra
                    .get(channel)
                    .and_then(|plane| plane.get(bin))
                    .copied()
                    .unwrap_or(0.0);
                let amp = self
                    .amps
                    .get(channel)
                    .and_then(|plane| plane.get(bin))
                    .copied()
                    .unwrap_or(0.0);
                let (coarse_value, fine_value) = if amp > 0.0 {
                    let normalized = coeff / amp;
                    let q_f32 = (normalized / step).round();
                    let q = if q_f32.is_finite() {
                        let clamped = q_f32.clamp(
                            -crate::bitpack::f32_from_i32(q_max),
                            crate::bitpack::f32_from_i32(q_max),
                        );
                        crate::bitpack::i32_from_f32(clamped)
                    } else {
                        0
                    };
                    split_value(q)
                } else {
                    (0, 0)
                };
                if let Some(slot) = self.pv_coarse.get_mut(index) {
                    *slot = coarse_value.clamp(-self.setup.coarse_bound, self.setup.coarse_bound);
                }
                if let Some(slot) = self.pv_fine.get_mut(index) {
                    *slot = fine_value.clamp(-FINE_BOUND, FINE_BOUND);
                }
            }
        }
    }
}

/// Splits quantized value `q` into `(coarse, fine)` with
/// `coarse * SPLIT + fine == q` and `fine` in `[-SPLIT/2, SPLIT/2]`.
fn split_value(q: i32) -> (i32, i32) {
    let shifted = q.saturating_add(SPLIT / 2);
    let fine = shifted.rem_euclid(SPLIT) - SPLIT / 2;
    let coarse = q.saturating_sub(fine) / SPLIT;
    (coarse, fine)
}

impl<W: Write> Drop for Encoder<W> {
    fn drop(&mut self) {
        if self.finished || self.broken || self.ogg.is_none() {
            return;
        }
        if std::thread::panicking() {
            return;
        }
        self.finishing = true;
        let _ = self.finish_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fc_ogg::reading::PacketReader;

    fn tone(frames: usize, channels: usize) -> Vec<Vec<f32>> {
        let mut planes = vec![Vec::with_capacity(frames); channels];
        for (channel, plane) in planes.iter_mut().enumerate() {
            for i in 0..frames {
                let phase = crate::bitpack::f32_from_u32(u32::try_from(i).unwrap_or(u32::MAX))
                    * 0.05
                    * (1.0
                        + crate::bitpack::f32_from_u32(u32::try_from(channel).unwrap_or(u32::MAX)));
                plane.push(phase.sin() * 0.4);
            }
        }
        planes
    }

    #[test]
    fn encodes_valid_headers_and_granules() -> Result<(), Error> {
        let rate = NonZeroU32::new(44_100).ok_or(Error::StreamBroken)?;
        let channels = NonZeroU8::new(2).ok_or(Error::StreamBroken)?;
        let mut encoder = EncoderBuilder::new(rate, channels, Vec::new())
            .bitrate_management_strategy(BitrateManagementStrategy::QualityVbr {
                target_quality: 0.4,
            })
            .build()?;
        let planes = tone(16_384, 2);
        encoder.encode_audio_block(planes.iter())?;
        let bytes = encoder.finish()?;
        assert_eq!(&bytes[..4], b"OggS");
        assert_ne!(
            u32::from_le_bytes(bytes[14..18].try_into().unwrap_or([0; 4])),
            0
        );

        let mut reader = PacketReader::new(bytes.as_slice());
        let mut packets = Vec::new();
        while let Some(packet) = reader.read_packet().map_err(Error::from)? {
            packets.push(packet);
        }
        assert!(packets.len() > 4, "got {} packets", packets.len());
        assert!(packets[0].first_in_stream() && packets[0].last_in_page());
        assert_eq!(packets[0].absgp_page(), 0);
        assert_eq!(packets[0].data.first().copied(), Some(1));
        assert_eq!(packets[1].data.first().copied(), Some(3));
        assert!(!packets[1].last_in_page());
        assert!(packets[2].last_in_page());
        assert_eq!(packets[2].data.first().copied(), Some(5));
        assert!(packets.last().is_some_and(fc_ogg::Packet::last_in_stream));
        assert_eq!(packets.last().map_or(0, fc_ogg::Packet::absgp_page), 16_384);
        let mut previous = 0_u64;
        for packet in packets.iter().skip(3) {
            assert!(
                packet.absgp_page() >= previous,
                "granules must not decrease"
            );
            previous = packet.absgp_page();
        }
        Ok(())
    }

    #[test]
    fn channel_mismatch_is_recoverable() -> Result<(), Error> {
        let rate = NonZeroU32::new(48_000).ok_or(Error::StreamBroken)?;
        let mut encoder = EncoderBuilder::new(
            rate,
            NonZeroU8::new(2).ok_or(Error::StreamBroken)?,
            Vec::new(),
        )
        .build()?;
        let mono = [vec![0.0_f32; 16]];
        let result = encoder.encode_audio_block(mono.iter());
        assert!(matches!(
            result,
            Err(Error::ChannelMismatch {
                expected: 2,
                actual: 1
            })
        ));
        let planes = tone(2048, 2);
        encoder.encode_audio_block(planes.iter())?;
        let _bytes = encoder.finish()?;
        Ok(())
    }

    #[test]
    fn split_value_covers_the_fine_range() {
        for q in -500..=500 {
            let (coarse, fine) = split_value(q);
            assert_eq!(coarse * SPLIT + fine, q, "q={q}");
            assert!(
                (-FINE_BOUND..=FINE_BOUND).contains(&fine),
                "q={q} fine={fine}"
            );
        }
    }

    #[test]
    fn quality_must_be_finite() -> Result<(), Error> {
        let rate = NonZeroU32::new(44_100).ok_or(Error::StreamBroken)?;
        let result = EncoderBuilder::new(
            rate,
            NonZeroU8::new(1).ok_or(Error::StreamBroken)?,
            Vec::new(),
        )
        .bitrate_management_strategy(BitrateManagementStrategy::QualityVbr {
            target_quality: f32::NAN,
        })
        .build();
        assert!(matches!(result, Err(Error::InvalidQuality)));
        Ok(())
    }
}
