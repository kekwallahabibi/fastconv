//! Frame encoding core: subframe candidate search, channel decorrelation,
//! frame-header writing and the two public entry points.

use crate::bitsink::ByteSink;
use crate::component::{Frame, Stream, StreamInfo};
use crate::config::Encoder;
use crate::crc::{crc8, crc16};
use crate::error::{Error, SourceError, Verified};
use crate::lpc::{CANDIDATE_ORDERS, analyze};
use crate::md5::Md5;
use crate::predict::{fixed_residuals, lpc_residuals};
use crate::rice::{self, RicePlan};
use crate::source::{FrameBuf, Source};

/// Largest block size a frame header can express.
const MAX_BLOCK_SIZE: usize = 65_535;

/// Smallest block size allowed for a non-final frame (RFC 9639 streamable
/// subset; the final frame may be shorter).
const MIN_BLOCK_SIZE: usize = 16;

/// Encoded subframe candidate with its exact bit cost.
struct EncodedSubframe {
    /// Header type code (6 bits).
    subframe_type: u32,
    /// Warmup samples written verbatim before the residuals (empty for
    /// constant and verbatim subframes).
    warmup: Vec<i32>,
    /// LPC fields, present only for LPC subframes.
    lpc: Option<LpcFields>,
    /// Residuals coded with `plan` (empty for constant/verbatim).
    residuals: Vec<i64>,
    /// Partitioned-Rice plan for `residuals`.
    plan: Option<RicePlan>,
    /// Exact total bits for this subframe, header included.
    cost: u64,
}

/// LPC header fields of an LPC subframe candidate.
struct LpcFields {
    /// Bits per coefficient (1..=15).
    precision: u32,
    /// Quantized-coefficient shift (0..=15).
    shift: i32,
    /// Quantized coefficients.
    coefficients: Vec<i64>,
}

/// Reinterpret-style cast helper: the caller has already range-checked
/// `value`, this only narrows it for bit storage.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "values are range-checked against the target bit width before narrowing"
)]
fn narrow_i32(value: i64) -> i32 {
    value as i32
}

/// Folds interleaved samples into the PCM MD5: each sample contributes its
/// low `(bits_per_sample + 7) / 8` little-endian bytes.
fn update_md5(md5: &mut Md5, samples: &[i32], bits_per_sample: usize) {
    let width = bits_per_sample.div_ceil(8);
    let mut scratch = [0_u8; 8];
    for &sample in samples {
        scratch[..width].copy_from_slice(&sample.to_le_bytes()[..width]);
        md5.update(&scratch[..width]);
    }
}

/// Validates that every sample fits the signed `bits_per_sample` range.
fn validate_samples(samples: &[i32], bits_per_sample: usize) -> Result<(), Error> {
    // Bit depths are validated to 8..=25 by `StreamInfo::new` on every
    // entry path, so both shifts are in range.
    let minimum = -(1_i32 << (bits_per_sample - 1));
    let maximum = (1_i32 << (bits_per_sample - 1)) - 1;
    for &sample in samples {
        if sample < minimum || sample > maximum {
            return Err(Error::SampleOutOfRange {
                value: sample,
                bits_per_sample,
            });
        }
    }
    Ok(())
}

/// Encodes one channel's samples as the cheapest subframe by exact bit
/// cost. Ties prefer constant, then fixed predictors in ascending order,
/// then LPC in ascending order, then verbatim.
fn encode_subframe(samples: &[i32], effective_bps: usize, use_lpc: bool) -> EncodedSubframe {
    let count = samples.len();
    let mut best: Option<EncodedSubframe> = None;
    let consider = |candidate: EncodedSubframe, best: &mut Option<EncodedSubframe>| {
        let is_better = match best {
            Some(current) => candidate.cost < current.cost,
            None => true,
        };
        if is_better {
            *best = Some(candidate);
        }
    };

    if count > 0 && samples.iter().all(|&sample| sample == samples[0]) {
        consider(
            EncodedSubframe {
                subframe_type: 0,
                warmup: vec![samples[0]],
                lpc: None,
                residuals: Vec::new(),
                plan: None,
                cost: 8 + effective_bps as u64,
            },
            &mut best,
        );
    }

    for order in 0_usize..=4 {
        if order >= count {
            continue;
        }
        let residuals = fixed_residuals(samples, order);
        let Some(plan) = rice::plan(&residuals, count, order) else {
            continue;
        };
        let cost = 8_u64
            .saturating_add(order as u64 * effective_bps as u64)
            .saturating_add(plan.bits);
        consider(
            EncodedSubframe {
                subframe_type: 8 + u32::try_from(order).unwrap_or(0),
                warmup: samples[..order].to_vec(),
                lpc: None,
                residuals,
                plan: Some(plan),
                cost,
            },
            &mut best,
        );
    }

    if use_lpc {
        for &order in &CANDIDATE_ORDERS {
            if order >= count {
                continue;
            }
            let analyzed = analyze(samples, order);
            let residuals = lpc_residuals(samples, &analyzed.coefficients, analyzed.shift);
            let Some(plan) = rice::plan(&residuals, count, order) else {
                continue;
            };
            let cost = 8_u64
                .saturating_add(4)
                .saturating_add(5)
                .saturating_add(order as u64 * u64::from(analyzed.precision))
                .saturating_add(order as u64 * effective_bps as u64)
                .saturating_add(plan.bits);
            consider(
                EncodedSubframe {
                    subframe_type: 32 + u32::try_from(order - 1).unwrap_or(0),
                    warmup: samples[..order].to_vec(),
                    lpc: Some(LpcFields {
                        precision: analyzed.precision,
                        shift: analyzed.shift,
                        coefficients: analyzed.coefficients,
                    }),
                    residuals,
                    plan: Some(plan),
                    cost,
                },
                &mut best,
            );
        }
    }

    let verbatim = EncodedSubframe {
        subframe_type: 1,
        warmup: samples.to_vec(),
        lpc: None,
        residuals: Vec::new(),
        plan: None,
        cost: 8 + count as u64 * effective_bps as u64,
    };
    consider(verbatim, &mut best);
    match best {
        Some(chosen) => chosen,
        None => EncodedSubframe {
            subframe_type: 1,
            warmup: Vec::new(),
            lpc: None,
            residuals: Vec::new(),
            plan: None,
            cost: 8,
        },
    }
}

/// Writes one encoded subframe.
fn write_subframe(sink: &mut ByteSink, subframe: &EncodedSubframe, effective_bps: u32) {
    sink.write_bit(false);
    sink.write_bits(subframe.subframe_type, 6);
    sink.write_bit(false);
    match subframe.subframe_type {
        0 => {
            // Constant: the single sample is the warmup slot's replacement;
            // it rides in `warmup` (see `encode_frame_bytes`).
            for &sample in &subframe.warmup {
                sink.write_signed(i64::from(sample), effective_bps);
            }
        }
        1 => {
            // Verbatim samples ride in `warmup` as well.
            for &sample in &subframe.warmup {
                sink.write_signed(i64::from(sample), effective_bps);
            }
        }
        8..=12 => {
            for &sample in &subframe.warmup {
                sink.write_signed(i64::from(sample), effective_bps);
            }
            if let Some(plan) = &subframe.plan {
                rice::write(
                    sink,
                    &subframe.residuals,
                    plan,
                    subframe.warmup.len() + subframe.residuals.len(),
                    subframe.warmup.len(),
                );
            }
        }
        _ => {
            // LPC subframes store the warmup samples first, then the
            // precision/shift/coefficient header (RFC 9639, section 9.2.5).
            for &sample in &subframe.warmup {
                sink.write_signed(i64::from(sample), effective_bps);
            }
            if let Some(fields) = &subframe.lpc {
                sink.write_bits(fields.precision - 1, 4);
                sink.write_signed(i64::from(fields.shift), 5);
                for &coefficient in &fields.coefficients {
                    sink.write_signed(coefficient, fields.precision);
                }
            }
            if let Some(plan) = &subframe.plan {
                rice::write(
                    sink,
                    &subframe.residuals,
                    plan,
                    subframe.warmup.len() + subframe.residuals.len(),
                    subframe.warmup.len(),
                );
            }
        }
    }
}

/// Block-size header code plus the extra field bits, per RFC 9639.
fn blocksize_code(block_size: usize) -> (u32, Option<(u32, u32)>) {
    match block_size {
        192 => (1, None),
        576 => (2, None),
        1_152 => (3, None),
        2_304 => (4, None),
        4_608 => (5, None),
        256 => (8, None),
        512 => (9, None),
        1_024 => (10, None),
        2_048 => (11, None),
        4_096 => (12, None),
        8_192 => (13, None),
        16_384 => (14, None),
        32_768 => (15, None),
        _ if block_size <= 256 => (6, Some((u32::try_from(block_size - 1).unwrap_or(0), 8))),
        _ => (7, Some((u32::try_from(block_size - 1).unwrap_or(0), 16))),
    }
}

/// Writes the UTF-8 coded frame number (RFC 9639 generalized UTF-8: 1-7
/// bytes carrying 7, 11, 16, 21, 26, 31 or 36 payload bits).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "payload fields are masked to their byte widths below"
)]
fn write_coded_number(sink: &mut ByteSink, frame_number: usize) -> Result<(), Error> {
    // Fixed-blocking streams carry a frame number, which RFC 9639 §9.1.5
    // limits to 31 bits (the longer shapes belong to sample numbers).
    if frame_number > 0x7FFF_FFFF {
        return Err(Error::FrameNumberTooLarge(frame_number));
    }
    let value = u64::try_from(frame_number).unwrap_or(u64::MAX);
    // (total bytes, payload bits in the first byte).
    let shapes: [(usize, u32); 7] = [(1, 7), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), (7, 0)];
    let payload_bits: [u32; 7] = [7, 11, 16, 21, 26, 31, 36];
    let mut chosen: Option<usize> = None;
    for (index, bits) in payload_bits.iter().enumerate() {
        if value < (1_u64 << bits) {
            chosen = Some(index);
            break;
        }
    }
    let Some(index) = chosen else {
        return Err(Error::FrameNumberTooLarge(frame_number));
    };
    let (byte_count, first_payload_bits) = shapes[index];
    let prefixes: [u32; 7] = [0x00, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xFE];
    let mut bytes = [0_u8; 7];
    let mut remaining = value;
    for position in (1..byte_count).rev() {
        bytes[position] = 0x80 | (remaining & 0x3F) as u8;
        remaining >>= 6;
    }
    let first_mask = if first_payload_bits == 0 {
        0
    } else {
        (1_u64 << first_payload_bits) - 1
    };
    bytes[0] = (prefixes[index] | (remaining & first_mask) as u32) as u8;
    sink.write_bytes(&bytes[..byte_count]);
    Ok(())
}

/// One candidate channel assignment with its per-channel effective bit
/// depths. Decorrelation codes follow RFC 9639: 1000 left/side,
/// 1001 right/side, 1010 mid/side.
struct ChannelMode {
    assignment: u32,
    planes: Vec<Vec<i32>>,
    effective_bps: Vec<usize>,
}

/// Splits interleaved samples into per-channel planes.
fn deinterleave(samples: &[i32], channels: usize, block_size: usize) -> Vec<Vec<i32>> {
    let mut planes: Vec<Vec<i32>> = vec![vec![0_i32; block_size]; channels];
    for (frame_index, frame) in samples.chunks_exact(channels).enumerate() {
        for (channel, &sample) in frame.iter().enumerate() {
            planes[channel][frame_index] = sample;
        }
    }
    planes
}

/// Builds the candidate channel assignments for one frame.
fn channel_modes(
    planes: Vec<Vec<i32>>,
    channels: usize,
    bits_per_sample: usize,
) -> Vec<ChannelMode> {
    let mut modes: Vec<ChannelMode> = Vec::new();
    if channels == 2 {
        let left = planes[0].clone();
        let right = planes[1].clone();
        let left_side: Vec<i32> = left
            .iter()
            .zip(&right)
            .map(|(&l, &r)| narrow_i32(i64::from(l) - i64::from(r)))
            .collect();
        let mid: Vec<i32> = left
            .iter()
            .zip(&right)
            .map(|(&l, &r)| narrow_i32((i64::from(l) + i64::from(r)) >> 1))
            .collect();
        modes.push(ChannelMode {
            assignment: 1,
            planes: vec![left.clone(), right.clone()],
            effective_bps: vec![bits_per_sample, bits_per_sample],
        });
        modes.push(ChannelMode {
            assignment: 8,
            planes: vec![left.clone(), left_side.clone()],
            effective_bps: vec![bits_per_sample, bits_per_sample + 1],
        });
        // RFC 9639 section 4.2: in right/side (1001) the *side* subframe comes
        // first at bps + 1 bits and the right subframe second at bps bits;
        // the decoder restores `left = side + right`.
        modes.push(ChannelMode {
            assignment: 9,
            planes: vec![left_side.clone(), right.clone()],
            effective_bps: vec![bits_per_sample + 1, bits_per_sample],
        });
        modes.push(ChannelMode {
            assignment: 10,
            planes: vec![mid, left_side],
            effective_bps: vec![bits_per_sample, bits_per_sample + 1],
        });
    } else {
        modes.push(ChannelMode {
            assignment: u32::try_from(channels - 1).unwrap_or(0),
            planes,
            effective_bps: vec![bits_per_sample; channels],
        });
    }
    modes
}

/// Encodes one frame of interleaved samples into its byte image.
fn encode_frame_bytes(
    samples: &[i32],
    channels: usize,
    bits_per_sample: usize,
    frame_number: usize,
    use_lpc: bool,
) -> Result<Vec<u8>, Error> {
    if channels == 0 || samples.is_empty() || !samples.len().is_multiple_of(channels) {
        return Err(Error::InvalidFrameLength(samples.len()));
    }
    let block_size = samples.len() / channels;
    validate_samples(samples, bits_per_sample)?;

    let planes = deinterleave(samples, channels, block_size);
    let modes = channel_modes(planes, channels, bits_per_sample);

    // Pick the mode with the minimum total exact subframe bit cost; ties
    // keep the earlier mode.
    let mut best_assignment = 0_u32;
    let mut best_effective: Vec<usize> = Vec::new();
    let mut best_subframes: Vec<EncodedSubframe> = Vec::new();
    let mut best_cost = u64::MAX;
    for mode in modes {
        let mut subframes = Vec::with_capacity(mode.planes.len());
        let mut total = 0_u64;
        for (channel_index, plane) in mode.planes.iter().enumerate() {
            let effective = mode.effective_bps[channel_index];
            let encoded = encode_subframe(plane, effective, use_lpc);
            total = total.saturating_add(encoded.cost);
            subframes.push(encoded);
        }
        if total < best_cost {
            best_cost = total;
            best_assignment = mode.assignment;
            best_effective = mode.effective_bps;
            best_subframes = subframes;
        }
    }

    let mut sink = ByteSink::with_capacity(block_size.saturating_mul(channels).max(64));
    sink.write_bits(0x3FFE, 14);
    sink.write_bit(false);
    sink.write_bit(false);
    let (code, extra) = blocksize_code(block_size);
    sink.write_bits(code, 4);
    sink.write_bits(0, 4);
    sink.write_bits(best_assignment, 4);
    sink.write_bits(0, 3);
    sink.write_bit(false);
    write_coded_number(&mut sink, frame_number)?;
    if let Some((value, bits)) = extra {
        sink.write_bits(value, bits);
    }
    let header_crc = crc8(sink.as_slice());
    sink.write_byte(header_crc);
    for (index, subframe) in best_subframes.iter().enumerate() {
        let effective = u32::try_from(best_effective[index]).unwrap_or(0);
        write_subframe(&mut sink, subframe, effective);
    }
    sink.align_to_byte();
    let trailer = crc16(sink.as_slice());
    sink.write_bytes(&trailer.to_be_bytes());
    Ok(sink.into_inner())
}

/// Encodes a whole stream from a [`Source`] in fixed-size blocks.
///
/// The final block may be short and is not padded. An empty source yields
/// an empty stream (no frames, recorded MD5 of the empty input).
///
/// # Errors
///
/// Returns [`Error`] when the source parameters or block size are invalid,
/// a sample falls outside the signed bit-depth range, or the source fails
/// while being read.
pub fn encode_with_fixed_block_size<S: Source>(
    config: &Verified<Encoder>,
    source: S,
    block_size: usize,
) -> Result<Stream, Error> {
    if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&block_size) {
        return Err(Error::InvalidBlockSize(block_size));
    }
    #[cfg(feature = "par")]
    if config.multithread {
        return encode_parallel(config, source, block_size);
    }
    encode_sequential(config, source, block_size)
}

/// Assembles one block of up to `block_size` whole frames into `block`,
/// accumulating across short source reads: `Source::read_samples` may return
/// fewer frames than requested before EOF, but every frame except the final
/// one must have the nominal block size because the stream uses a
/// fixed-blocking header. Returns the assembled frame count.
fn assemble_block<S: Source>(
    source: &mut S,
    buffer: &mut FrameBuf,
    block: &mut Vec<i32>,
    block_size: usize,
) -> Result<usize, SourceError> {
    let channels = source.channels().max(1);
    let target = block_size.saturating_mul(channels);
    block.clear();
    while block.len() < target {
        let wanted = block_size - block.len() / channels;
        let returned = source.read_samples(wanted, buffer)?;
        let filled = buffer.filled_frame_count();
        if returned == 0 || filled == 0 {
            break;
        }
        block.extend_from_slice(buffer.filled_samples());
    }
    Ok(block.len() / channels)
}

/// Sequential streaming encode: read one block, encode it, repeat.
fn encode_sequential<S: Source>(
    config: &Verified<Encoder>,
    source: S,
    block_size: usize,
) -> Result<Stream, Error> {
    let channels = source.channels();
    let bits_per_sample = source.bits_per_sample();
    let info = StreamInfo::new(source.sample_rate(), channels, bits_per_sample)?;
    let use_lpc = config.subframe_coding.use_lpc;
    let mut source = source;
    let mut stream = Stream::new(info);
    let mut md5 = Md5::new();
    let mut frame_number = 0_usize;
    let mut buffer = FrameBuf::with_capacity_unchecked(channels, block_size);
    let mut samples: Vec<i32> = Vec::with_capacity(block_size.saturating_mul(channels));
    loop {
        let filled = assemble_block(&mut source, &mut buffer, &mut samples, block_size)?;
        if filled == 0 {
            break;
        }
        validate_samples(&samples, bits_per_sample)?;
        update_md5(&mut md5, &samples, bits_per_sample);
        let bytes = encode_frame_bytes(&samples, channels, bits_per_sample, frame_number, use_lpc)?;
        stream.stream_info_mut().note_frame(filled, bytes.len());
        stream.push_frame(Frame::new(filled, bytes));
        frame_number = frame_number.saturating_add(1);
    }
    // Fixed-block streams declare the nominal block size for both bounds:
    // the final short block is excluded from the minimum (RFC 9639 §8.2).
    stream
        .stream_info_mut()
        .set_block_sizes(block_size, block_size)?;
    stream.stream_info_mut().set_md5(md5.finalize());
    Ok(stream)
}

/// One parallel-encode job: (frame index, interleaved samples, frames).
#[cfg(feature = "par")]
type ParJob = (usize, Vec<i32>, usize);

/// One parallel-encode outcome: (frame index, frames, encoded bytes).
#[cfg(feature = "par")]
type ParOutcome = (usize, usize, Result<Vec<u8>, Error>);

/// Feeds validated blocks into the job channel in stream order, folding
/// each block into `md5` as it goes. Returns the first feed failure, if
/// any; the caller still drains the outcome channel afterwards so the
/// workers can finish and exit.
#[cfg(feature = "par")]
fn feed_blocks<S: Source>(
    source: &mut S,
    job_sender: &std::sync::mpsc::SyncSender<ParJob>,
    block_size: usize,
    channels: usize,
    bits_per_sample: usize,
    md5: &mut Md5,
) -> Option<Error> {
    let mut frame_number = 0_usize;
    let mut buffer = FrameBuf::with_capacity_unchecked(channels, block_size);
    let mut samples: Vec<i32> = Vec::with_capacity(block_size.saturating_mul(channels));
    loop {
        match assemble_block(source, &mut buffer, &mut samples, block_size) {
            Ok(filled) => {
                if filled == 0 {
                    return None;
                }
                if let Err(error) = validate_samples(&samples, bits_per_sample) {
                    return Some(error);
                }
                update_md5(md5, &samples, bits_per_sample);
                if job_sender
                    .send((frame_number, samples.clone(), filled))
                    .is_err()
                {
                    return Some(Error::Source(crate::error::SourceError::InvalidData(
                        "encoder workers stopped accepting blocks",
                    )));
                }
                frame_number = frame_number.saturating_add(1);
            }
            Err(error) => return Some(Error::Source(error)),
        }
    }
}

/// Spawns the `par` worker pool on `scope`. Returns how many workers
/// started plus the first spawn failure, if any; callers with zero
/// workers must not feed the job channel (it would block forever).
#[cfg(feature = "par")]
fn spawn_workers<'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    workers: usize,
    shared_receiver: &std::sync::Arc<std::sync::Mutex<std::sync::mpsc::Receiver<ParJob>>>,
    outcome_sender: &std::sync::mpsc::Sender<ParOutcome>,
    channels: usize,
    bits_per_sample: usize,
    use_lpc: bool,
) -> (usize, Option<Error>) {
    let mut spawned = 0_usize;
    for _ in 0..workers {
        let receiver = std::sync::Arc::clone(shared_receiver);
        let sender = outcome_sender.clone();
        // `spawn_scoped` (never `Scope::spawn`): a failed spawn must
        // surface as an encoding error instead of panicking the encoder.
        let started = std::thread::Builder::new().spawn_scoped(scope, move || {
            loop {
                let job = match receiver.lock() {
                    Ok(guard) => guard.recv(),
                    Err(_) => break,
                };
                match job {
                    Ok((index, samples, frames)) => {
                        let outcome = (
                            index,
                            frames,
                            encode_frame_bytes(&samples, channels, bits_per_sample, index, use_lpc),
                        );
                        if sender.send(outcome).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        if started.is_ok() {
            spawned += 1;
        } else {
            return (
                spawned,
                Some(Error::Source(crate::error::SourceError::InvalidData(
                    "failed to start FLAC encoder worker",
                ))),
            );
        }
    }
    (spawned, None)
}

/// Parallel streaming encode (the `par` feature): blocks are read on the
/// calling thread, encoded on a worker pool via `std::thread::scope`, and
/// reassembled in order. Output bytes are identical to the sequential
/// path because both use [`encode_frame_bytes`].
#[cfg(feature = "par")]
fn encode_parallel<S: Source>(
    config: &Verified<Encoder>,
    source: S,
    block_size: usize,
) -> Result<Stream, Error> {
    use std::num::NonZeroUsize;
    use std::sync::{Arc, Mutex, mpsc};

    let channels = source.channels();
    let bits_per_sample = source.bits_per_sample();
    let info = StreamInfo::new(source.sample_rate(), channels, bits_per_sample)?;
    let use_lpc = config.subframe_coding.use_lpc;
    let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let workers = config.workers.map_or(available, NonZeroUsize::get).max(1);
    let workers = workers.min(64);

    let (job_sender, job_receiver) = mpsc::sync_channel::<ParJob>(workers.saturating_mul(2));
    let (outcome_sender, outcome_receiver) = mpsc::channel::<ParOutcome>();
    let shared_receiver = Arc::new(Mutex::new(job_receiver));

    std::thread::scope(|scope| -> Result<Stream, Error> {
        let (spawned, mut spawn_error) = spawn_workers(
            scope,
            workers,
            &shared_receiver,
            &outcome_sender,
            channels,
            bits_per_sample,
            use_lpc,
        );
        drop(outcome_sender);

        let mut source = source;
        let mut md5 = Md5::new();
        // With zero workers the bounded job channel would fill and block
        // the feeder forever, so skip feeding and report the spawn error.
        let mut feed_error = if spawned == 0 && spawn_error.is_some() {
            spawn_error.take()
        } else {
            feed_blocks(
                &mut source,
                &job_sender,
                block_size,
                channels,
                bits_per_sample,
                &mut md5,
            )
        };
        drop(job_sender);

        let mut outcomes: Vec<ParOutcome> = Vec::new();
        let mut encode_error: Option<Error> = None;
        while let Ok((index, frames, result)) = outcome_receiver.recv() {
            match result {
                Ok(bytes) => outcomes.push((index, frames, Ok(bytes))),
                Err(error) => {
                    if encode_error.is_none() {
                        encode_error = Some(error);
                    }
                }
            }
        }
        if let Some(error) = feed_error.take() {
            return Err(error);
        }
        if let Some(error) = spawn_error.take() {
            return Err(error);
        }
        if let Some(error) = encode_error {
            return Err(error);
        }
        outcomes.sort_by_key(|(index, _, _)| *index);
        let mut stream = Stream::new(info);
        for (_, frames, outcome) in outcomes {
            if let Ok(bytes) = outcome {
                stream.stream_info_mut().note_frame(frames, bytes.len());
                stream.push_frame(Frame::new(frames, bytes));
            }
        }
        // Fixed-block streams declare the nominal block size for both
        // bounds; the final short block is excluded from the minimum
        // (RFC 9639 §8.2).
        stream
            .stream_info_mut()
            .set_block_sizes(block_size, block_size)?;
        stream.stream_info_mut().set_md5(md5.finalize());
        Ok(stream)
    })
}

/// Encodes the frames currently in `buffer` as one FLAC frame.
///
/// The frame number is `frame_index`; the block size is the buffer's
/// filled-frame count. Stream geometry comes from `info`.
///
/// # Errors
///
/// Returns [`Error`] when the buffer channel count disagrees with `info`,
/// the buffer is empty, or a sample is outside the signed bit-depth range.
pub fn encode_fixed_size_frame(
    config: &Verified<Encoder>,
    buffer: &FrameBuf,
    frame_index: usize,
    info: &StreamInfo,
) -> Result<Frame, Error> {
    if buffer.channels() != info.channels() {
        return Err(Error::ChannelMismatch {
            expected: info.channels(),
            actual: buffer.channels(),
        });
    }
    let filled = buffer.filled_frame_count();
    if filled == 0 {
        return Err(Error::EmptyFrame);
    }
    let bytes = encode_frame_bytes(
        buffer.filled_samples(),
        info.channels(),
        info.bits_per_sample(),
        frame_index,
        config.subframe_coding.use_lpc,
    )?;
    Ok(Frame::new(filled, bytes))
}
