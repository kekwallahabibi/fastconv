//! Streaming audio speed changes with two independent engines.
//!
//! [`AudioSpeedMode::PreservePitch`] is a pure-Rust WSOLA time stretcher: a
//! periodic Hann window with 50 % overlap gives exact constant-overlap-add,
//! while a coarse-to-fine normalized-cross-correlation search on a shared mono
//! mixdown picks one lag that is applied identically to every channel.
//! [`AudioSpeedMode::Resample`] chains `fc-resample`'s anti-aliased asynchronous
//! sinc resampler for a deliberate pitch shift.
//!
//! Both engines are bounded by an explicit byte cap and never emit non-finite
//! or out-of-range samples.
//!
use std::error::Error;
use std::f64::consts::PI;
use std::fmt;

pub use fastconv_domain::AudioSpeedMode;
use fastconv_domain::{ResourceBudget, SpeedFactor};
use fc_resample::audioadapter_buffers::owned::InterleavedOwned;
use fc_resample::{Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters};

/// Default byte cap for one processor, matching `MAX_PCM_BYTES_PER_FILE` and
/// the scale workspace cap.
pub const DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES: usize = 512 * 1024 * 1024;
/// Highest channel count supported by the streaming processor.
pub const MAX_AUDIO_CHANNELS: u16 = 8;

/// WSOLA analysis/synthesis window, in frames (about 43 ms at 48 kHz).
const WINDOW_FRAMES: usize = 2048;
/// 50 % overlap, also the number of frames emitted per hop.
const HOP_FRAMES: usize = WINDOW_FRAMES / 2;
/// NCC search radius around the nominal analysis position, in frames.
const SEARCH_FRAMES: usize = HOP_FRAMES;
/// Coarse scan stride followed by a unit-stride refinement.
const COARSE_STRIDE: usize = 16;
/// Input chunk used when feeding a stage chain, in frames.
const CHUNK_FRAMES: usize = 4096;
/// Upper bound on frames retained per WSOLA stage between two hops.
const WSOLA_KEEP_FRAMES: usize = 6 * HOP_FRAMES;
/// Two reusable interleaved buffers for feeding a stage chain. A four-stage
/// 0.0625x or six-stage 64x chain on 8 channels peaks well below this at the
/// 4096-frame chunk.
const CHAIN_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
/// Input chunk of each sinc resampler stage, in frames.
const RESAMPLE_CHUNK_FRAMES: usize = 4096;
/// Maximum zeros pumped while flushing one sinc stage.
const RESAMPLE_FLUSH_LIMIT: usize = 16;

/// Allocation-free upper bound on the scratch retained by one speed processor.
///
/// Mirrors the combined reservation checked by
/// [`AudioSpeedProcessor::with_max_buffer_bytes`] so admission can charge the
/// exact same memory before any DSP stage is created.
#[must_use]
pub fn audio_speed_workspace_upper_bound(channels: u16, speed: f64, mode: AudioSpeedMode) -> usize {
    if SpeedFactor::is_unity_value(speed) {
        return 0;
    }
    let channels = usize::from(channels.min(MAX_AUDIO_CHANNELS));
    let per_stage = match mode {
        AudioSpeedMode::PreservePitch => WsolaStage::upper_bound(channels),
        AudioSpeedMode::Resample => ResampleStage::upper_bound(channels),
    };
    stage_factors(speed)
        .iter()
        .fold(CHAIN_SCRATCH_BYTES, |sum, _| sum.saturating_add(per_stage))
}

/// Per-stage source-frame lag behind the cumulative target, in frames.
///
/// Every stage caps cumulative emission at `round(total_in / factor)`, so one
/// `push` can emit at most that push's share of the target plus the lag the
/// stage carried into the push. The lag is bounded by the frames a stage
/// retains unprocessed: WSOLA stops emitting 3 hops (3072 frames) before the
/// nominal analysis cursor, and a sinc stage holds back less than one
/// 4096-frame chunk plus its kernel delay. 6144 covers both engines.
const OUTPUT_LAG_FRAMES: usize = 6144;

/// Composes [`OUTPUT_LAG_FRAMES`] through the stage chain for `speed`:
/// `bound_{k} = (bound_{k-1} + lag) / factor_k + 1` per stage.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "Frame bounds are non-negative and saturate at usize::MAX before narrowing; the f64 round-trip only rescales bounded counts"
)]
fn compose_output_bound(bound: usize, speed: f64) -> usize {
    let mut bound = bound;
    for factor in stage_factors(speed) {
        let factor = clamp_stage(factor);
        let next = ((bound as f64 + OUTPUT_LAG_FRAMES as f64) / factor).ceil() + 1.0;
        bound = if next >= usize::MAX as f64 {
            usize::MAX
        } else {
            next as usize
        };
    }
    bound
}

/// Upper bound, in frames, on the output one `push` of `input_frames` frames
/// appends for `speed`/`mode`.
///
/// The bound is per single push: the stages' cumulative targets grow by
/// `input_frames / speed`, and each stage additionally releases at most its
/// retained lag ([`OUTPUT_LAG_FRAMES`]), amplified by every downstream stage.
/// Unity speed is the identity. Non-finite or out-of-range speeds return
/// `usize::MAX` so admission rejects them instead of under-reserving.
#[must_use]
pub fn audio_speed_output_upper_bound_frames(
    input_frames: usize,
    speed: f64,
    _mode: AudioSpeedMode,
) -> usize {
    if !speed.is_finite() || !(SpeedFactor::MIN..=SpeedFactor::MAX).contains(&speed) {
        return usize::MAX;
    }
    if SpeedFactor::is_unity_value(speed) {
        return input_frames;
    }
    compose_output_bound(input_frames, speed).saturating_add(OUTPUT_LAG_FRAMES)
}

/// Upper bound, in frames, on what `finish` appends for `speed`/`mode`.
///
/// `finish` only releases the retained lag ([`OUTPUT_LAG_FRAMES`] per stage,
/// composed through the downstream factors); it never re-emits audio already
/// produced by `push`. Unity speed flushes nothing.
#[must_use]
pub fn audio_speed_finish_output_upper_bound_frames(speed: f64, _mode: AudioSpeedMode) -> usize {
    if !speed.is_finite() || !(SpeedFactor::MIN..=SpeedFactor::MAX).contains(&speed) {
        return usize::MAX;
    }
    if SpeedFactor::is_unity_value(speed) {
        return 0;
    }
    compose_output_bound(0, speed)
}

/// Explicit, non-swallowing failure reasons for [`AudioSpeedProcessor`].
#[derive(Debug, Clone, PartialEq)]
pub enum AudioSpeedError {
    /// A zero sample rate was requested.
    InvalidSampleRate { sample_rate: u32 },
    /// Zero or more than [`MAX_AUDIO_CHANNELS`] channels were requested.
    InvalidChannels { channels: u16 },
    /// A non-finite or out-of-range speed factor was requested.
    InvalidSpeed { speed: f64 },
    /// A buffer did not contain a whole number of interleaved frames.
    UnalignedSamples { len: usize, channels: u16 },
    /// A buffer would exceed the configured byte cap.
    BufferCapExceeded {
        needed_bytes: usize,
        max_bytes: usize,
    },
    /// The sinc resampler rejected a chunk.
    ResamplerFailed { reason: String },
}

impl fmt::Display for AudioSpeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSampleRate { sample_rate } => {
                write!(f, "invalid audio sample rate {sample_rate}")
            }
            Self::InvalidChannels { channels } => write!(
                f,
                "invalid audio channel count {channels} (expected 1..={MAX_AUDIO_CHANNELS})"
            ),
            Self::InvalidSpeed { speed } => write!(
                f,
                "invalid audio speed {speed} (expected {}..={} and finite)",
                SpeedFactor::MIN,
                SpeedFactor::MAX
            ),
            Self::UnalignedSamples { len, channels } => write!(
                f,
                "audio buffer of {len} f32 samples is not a whole number of {channels}-channel frames"
            ),
            Self::BufferCapExceeded {
                needed_bytes,
                max_bytes,
            } => write!(
                f,
                "audio speed buffers need {needed_bytes} bytes, exceeding the {max_bytes}-byte cap"
            ),
            Self::ResamplerFailed { reason } => write!(f, "audio resampling failed: {reason}"),
        }
    }
}

impl Error for AudioSpeedError {}

/// Streaming, bounded, interleaved `f32` audio speed processor.
///
/// One instance handles 1..=8 channels. `push` may be called with arbitrary
/// frame-aligned chunk sizes; `finish` flushes the exact tail.
pub struct AudioSpeedProcessor {
    sample_rate: u32,
    channels: u16,
    speed: f64,
    mode: AudioSpeedMode,
    max_buffer_bytes: usize,
    inner: ProcessorInner,
}

enum ProcessorInner {
    /// Unity speed has no DSP at all.
    Passthrough,
    Wsola(Vec<WsolaStage>),
    Resample(Vec<ResampleStage>),
}

impl AudioSpeedProcessor {
    /// Creates a processor with the default 512 MiB byte cap.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSpeedError`] for an invalid sample rate, channel count,
    /// speed factor, or when the configured buffers exceed the byte cap.
    pub fn new(
        sample_rate: u32,
        channels: u16,
        speed: f64,
        mode: AudioSpeedMode,
    ) -> Result<Self, AudioSpeedError> {
        Self::with_max_buffer_bytes(
            sample_rate,
            channels,
            speed,
            mode,
            DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES,
        )
    }

    /// Creates a processor whose byte cap comes from a validated [`ResourceBudget`].
    ///
    /// # Errors
    ///
    /// Returns [`AudioSpeedError`] for an invalid sample rate, channel count,
    /// speed factor, or when the configured buffers exceed the budget's scratch cap.
    pub fn with_budget(
        sample_rate: u32,
        channels: u16,
        speed: f64,
        mode: AudioSpeedMode,
        budget: &ResourceBudget,
    ) -> Result<Self, AudioSpeedError> {
        Self::with_max_buffer_bytes(
            sample_rate,
            channels,
            speed,
            mode,
            budget.max_scratch_bytes_usize(),
        )
    }

    /// Creates a processor with an explicit byte cap.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSpeedError`] for an invalid sample rate, channel count,
    /// speed factor, or when the configured buffers exceed `max_buffer_bytes`.
    pub fn with_max_buffer_bytes(
        sample_rate: u32,
        channels: u16,
        speed: f64,
        mode: AudioSpeedMode,
        max_buffer_bytes: usize,
    ) -> Result<Self, AudioSpeedError> {
        if sample_rate == 0 {
            return Err(AudioSpeedError::InvalidSampleRate { sample_rate });
        }
        if channels == 0 || channels > MAX_AUDIO_CHANNELS {
            return Err(AudioSpeedError::InvalidChannels { channels });
        }
        if !speed.is_finite() || !(SpeedFactor::MIN..=SpeedFactor::MAX).contains(&speed) {
            return Err(AudioSpeedError::InvalidSpeed { speed });
        }

        let channels_usize = usize::from(channels);
        let inner = if SpeedFactor::is_unity_value(speed) {
            ProcessorInner::Passthrough
        } else {
            let stages = stage_factors(speed);
            // Reject the combined reservation before any stage allocates:
            // per-stage checks alone pass when several small stages together
            // exceed the cap (e.g. 0.0625x on 8 channels).
            let per_stage = match mode {
                AudioSpeedMode::PreservePitch => WsolaStage::upper_bound(channels_usize),
                AudioSpeedMode::Resample => ResampleStage::upper_bound(channels_usize),
            };
            let combined = stages
                .iter()
                .fold(CHAIN_SCRATCH_BYTES, |sum, _| sum.saturating_add(per_stage));
            if combined > max_buffer_bytes {
                return Err(AudioSpeedError::BufferCapExceeded {
                    needed_bytes: combined,
                    max_bytes: max_buffer_bytes,
                });
            }
            match mode {
                AudioSpeedMode::PreservePitch => ProcessorInner::Wsola(
                    stages
                        .iter()
                        .map(|&factor| WsolaStage::new(factor, channels_usize, max_buffer_bytes))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                AudioSpeedMode::Resample => ProcessorInner::Resample(
                    stages
                        .iter()
                        .map(|&factor| ResampleStage::new(factor, channels_usize, max_buffer_bytes))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            }
        };

        let processor = Self {
            sample_rate,
            channels,
            speed,
            mode,
            max_buffer_bytes,
            inner,
        };
        let needed = processor.scratch_bytes();
        if needed > max_buffer_bytes {
            return Err(AudioSpeedError::BufferCapExceeded {
                needed_bytes: needed,
                max_bytes: max_buffer_bytes,
            });
        }
        Ok(processor)
    }

    /// Feeds one interleaved `f32` block and appends produced output to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSpeedError`] for an unaligned buffer or a buffer-cap
    /// violation.
    pub fn push(
        &mut self,
        interleaved_f32: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), AudioSpeedError> {
        if interleaved_f32.is_empty() {
            return Ok(());
        }
        if !interleaved_f32
            .len()
            .is_multiple_of(usize::from(self.channels))
        {
            return Err(AudioSpeedError::UnalignedSamples {
                len: interleaved_f32.len(),
                channels: self.channels,
            });
        }
        match &mut self.inner {
            ProcessorInner::Passthrough => {
                reserve(out, interleaved_f32.len(), self.max_buffer_bytes)?;
                out.extend(interleaved_f32.iter().map(|&value| sanitize(value)));
                Ok(())
            }
            ProcessorInner::Wsola(_) | ProcessorInner::Resample(_) => {
                for chunk in interleaved_f32.chunks(CHUNK_FRAMES * usize::from(self.channels)) {
                    self.push_chunk(chunk, out)?;
                }
                Ok(())
            }
        }
    }

    /// Flushes all buffered audio. Must be called once after the last `push`.
    ///
    /// # Errors
    ///
    /// Returns [`AudioSpeedError`] on a buffer-cap violation.
    pub fn finish(&mut self, out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let chunk_samples = CHUNK_FRAMES * usize::from(self.channels);
        let mut buffer_a = Vec::new();
        let mut buffer_b = Vec::new();
        let mut current: Option<Vec<f32>> = None;
        let mut use_a = true;
        match &mut self.inner {
            ProcessorInner::Passthrough => return Ok(()),
            ProcessorInner::Wsola(stages) => {
                for (index, stage) in stages.iter_mut().enumerate() {
                    let target = if use_a { &mut buffer_a } else { &mut buffer_b };
                    target.clear();
                    if index > 0 {
                        let source: &[f32] = current.as_deref().unwrap_or(&[]);
                        push_stage_output(
                            |part, dst| stage.push(part, dst),
                            source,
                            chunk_samples,
                            target,
                        )?;
                    }
                    stage.finish(target)?;
                    current = Some(std::mem::take(target));
                    use_a = !use_a;
                }
            }
            ProcessorInner::Resample(stages) => {
                for (index, stage) in stages.iter_mut().enumerate() {
                    let target = if use_a { &mut buffer_a } else { &mut buffer_b };
                    target.clear();
                    if index > 0 {
                        let source: &[f32] = current.as_deref().unwrap_or(&[]);
                        push_stage_output(
                            |part, dst| stage.push(part, dst),
                            source,
                            chunk_samples,
                            target,
                        )?;
                    }
                    stage.finish(target)?;
                    current = Some(std::mem::take(target));
                    use_a = !use_a;
                }
            }
        }
        let produced = current.as_deref().unwrap_or(&[]);
        reserve(out, produced.len(), self.max_buffer_bytes)?;
        out.extend_from_slice(produced);
        Ok(())
    }

    /// Upper bound on the processor's internal scratch memory, in bytes.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        match &self.inner {
            ProcessorInner::Passthrough => 0,
            ProcessorInner::Wsola(stages) => stages
                .iter()
                .map(|stage| WsolaStage::upper_bound(stage.channels))
                .sum::<usize>()
                .saturating_add(CHAIN_SCRATCH_BYTES),
            ProcessorInner::Resample(stages) => stages
                .iter()
                .map(|stage| ResampleStage::upper_bound(stage.channels))
                .sum::<usize>()
                .saturating_add(CHAIN_SCRATCH_BYTES),
        }
    }

    /// Configured sample rate.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Configured channel count.
    #[must_use]
    pub const fn channels(&self) -> u16 {
        self.channels
    }

    /// Configured speed factor.
    #[must_use]
    pub const fn speed(&self) -> f64 {
        self.speed
    }

    /// Configured audio speed mode.
    #[must_use]
    pub const fn mode(&self) -> AudioSpeedMode {
        self.mode
    }

    fn push_chunk(&mut self, chunk: &[f32], out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let chunk_samples = CHUNK_FRAMES * usize::from(self.channels);
        let mut buffer_a = Vec::new();
        let mut buffer_b = Vec::new();
        let mut current: Option<Vec<f32>> = None;
        let mut use_a = true;
        match &mut self.inner {
            ProcessorInner::Passthrough => return Ok(()),
            ProcessorInner::Wsola(stages) => {
                for stage in stages.iter_mut() {
                    let target = if use_a { &mut buffer_a } else { &mut buffer_b };
                    target.clear();
                    let source: &[f32] = current.as_deref().unwrap_or(chunk);
                    push_stage_output(
                        |part, dst| stage.push(part, dst),
                        source,
                        chunk_samples,
                        target,
                    )?;
                    current = Some(std::mem::take(target));
                    use_a = !use_a;
                }
            }
            ProcessorInner::Resample(stages) => {
                for stage in stages.iter_mut() {
                    let target = if use_a { &mut buffer_a } else { &mut buffer_b };
                    target.clear();
                    let source: &[f32] = current.as_deref().unwrap_or(chunk);
                    push_stage_output(
                        |part, dst| stage.push(part, dst),
                        source,
                        chunk_samples,
                        target,
                    )?;
                    current = Some(std::mem::take(target));
                    use_a = !use_a;
                }
            }
        }
        let produced = current.as_deref().unwrap_or(chunk);
        reserve(out, produced.len(), self.max_buffer_bytes)?;
        out.extend_from_slice(produced);
        Ok(())
    }
}

/// Splits a speed outside `[0.5, 2.0]` into equal-root stages in that range.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "Speed is finite and bounded to 0.0625..=64, so the stage count is a small non-negative integer and powf exponents stay in f64's exact integer range"
)]
fn stage_factors(speed: f64) -> Vec<f64> {
    let exponent = speed.log2();
    let count = exponent.abs().ceil().max(1.0) as usize;
    let root = clamp_stage(2.0_f64.powf(exponent / count as f64));
    let mut factors = vec![root; count];
    if count > 1 {
        let last = clamp_stage(speed / root.powf((count - 1) as f64));
        factors[count - 1] = last;
    }
    factors
}

fn clamp_stage(value: f64) -> f64 {
    value.clamp(0.5, 2.0)
}

fn sanitize(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Repeats the final interleaved frame until `emitted` reaches `target`.
///
/// The tail is copied in forward order so stereo/surround frames keep their
/// channel assignment; reversing it would swap L/R on every padded frame.
fn pad_last_frame(out: &mut Vec<f32>, channels: usize, target: u64, emitted: &mut u64) {
    if *emitted >= target || out.len() < channels {
        return;
    }
    let tail_start = out.len() - channels;
    let tail: Vec<f32> = out[tail_start..].to_vec();
    while *emitted < target {
        out.extend(tail.iter().copied());
        *emitted = (*emitted).saturating_add(1);
    }
}

fn reserve(out: &mut Vec<f32>, extra: usize, cap_bytes: usize) -> Result<(), AudioSpeedError> {
    let needed_bytes = out
        .len()
        .checked_add(extra)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
        .ok_or(AudioSpeedError::BufferCapExceeded {
            needed_bytes: usize::MAX,
            max_bytes: cap_bytes,
        })?;
    if needed_bytes > cap_bytes {
        return Err(AudioSpeedError::BufferCapExceeded {
            needed_bytes,
            max_bytes: cap_bytes,
        });
    }
    out.try_reserve_exact(extra)
        .map_err(|_| AudioSpeedError::BufferCapExceeded {
            needed_bytes,
            max_bytes: cap_bytes,
        })
}

/// Forwards one stage's output to the next stage in bounded, frame-aligned
/// pieces. A single large push could otherwise make a downstream stage append
/// far more frames than its retention bound before it drains any old frames.
/// The stage keeps its streaming state across pieces, so splitting does not
/// change the produced samples.
fn push_stage_output<E>(
    mut push: impl FnMut(&[f32], &mut Vec<f32>) -> Result<(), E>,
    source: &[f32],
    chunk_samples: usize,
    out: &mut Vec<f32>,
) -> Result<(), E> {
    if source.is_empty() {
        return push(source, out);
    }
    for part in source.chunks(chunk_samples) {
        push(part, out)?;
    }
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "WINDOW_FRAMES is a small constant, so indices are exact in f64 and the normalized cosine fits f32"
)]
fn make_window() -> Vec<f32> {
    (0..WINDOW_FRAMES)
        .map(|index| {
            let phase = 2.0 * PI * index as f64 / WINDOW_FRAMES as f64;
            (0.5 * (1.0 - phase.cos())) as f32
        })
        .collect()
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "At most MAX_AUDIO_CHANNELS channels: the divisor is exact in f64 and the averaged sample stays in [-1, 1]"
)]
fn mono_mixdown(interleaved: &[f32], channels: usize) -> Vec<f32> {
    let frames = interleaved.len() / channels;
    let scale = 1.0 / channels as f64;
    (0..frames)
        .map(|frame| {
            let mut sum = 0.0_f64;
            for channel in 0..channels {
                sum += f64::from(interleaved[frame * channels + channel]);
            }
            (sum * scale) as f32
        })
        .collect()
}

/// One streaming WSOLA stage operating at `speed` in `[0.5, 2.0]`.
struct WsolaStage {
    channels: usize,
    speed: f64,
    max_buffer_bytes: usize,
    window: Vec<f32>,
    samples: Vec<f32>,
    mono: Vec<f32>,
    base: u64,
    total_in: u64,
    nominal: f64,
    prev_second: Vec<f32>,
    prev_template: Vec<f32>,
    prefix: Vec<f64>,
    prefix_sq: Vec<f64>,
    emitted: u64,
}

impl WsolaStage {
    fn new(speed: f64, channels: usize, max_buffer_bytes: usize) -> Result<Self, AudioSpeedError> {
        let bound = Self::upper_bound(channels);
        if bound > max_buffer_bytes {
            return Err(AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            });
        }
        let mut stage = Self {
            channels,
            speed: clamp_stage(speed),
            max_buffer_bytes,
            window: make_window(),
            samples: Vec::new(),
            mono: Vec::new(),
            base: 0,
            total_in: 0,
            nominal: 0.0,
            prev_second: Vec::new(),
            prev_template: Vec::new(),
            prefix: Vec::new(),
            prefix_sq: Vec::new(),
            emitted: 0,
        };
        stage
            .samples
            .try_reserve_exact(WSOLA_KEEP_FRAMES * channels)
            .map_err(|_| AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            })?;
        stage
            .mono
            .try_reserve_exact(WSOLA_KEEP_FRAMES)
            .map_err(|_| AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            })?;
        Ok(stage)
    }

    fn upper_bound(channels: usize) -> usize {
        WSOLA_KEEP_FRAMES
            .saturating_mul(channels)
            .saturating_mul(4)
            .saturating_add(WSOLA_KEEP_FRAMES.saturating_mul(16))
            .saturating_add(WINDOW_FRAMES.saturating_mul(4))
            .saturating_add(HOP_FRAMES.saturating_mul(channels).saturating_mul(8))
    }

    fn available(&self) -> u64 {
        self.base.saturating_add((self.mono.len()) as u64)
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let channels = self.channels;
        let mut clean = Vec::with_capacity(input.len());
        clean.extend(input.iter().copied().map(sanitize));
        self.samples.extend_from_slice(&clean);
        self.mono.extend_from_slice(&mono_mixdown(&clean, channels));
        self.total_in = self
            .total_in
            .saturating_add((input.len() / channels) as u64);
        drop(clean);
        self.emit_hops(out)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "Frame counts come from a byte-capped buffer and fit usize on every supported target"
    )]
    fn finish(&mut self, out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        if self.total_in < WINDOW_FRAMES as u64 {
            return self.finish_short(out);
        }
        let target = self.target_frames();
        let mut guard = 0_usize;
        while self.emitted < target && guard <= target.saturating_add(CHUNK_FRAMES as u64) as usize
        {
            guard = guard.saturating_add(1);
            if !self.emit_one_hop(out)? {
                break;
            }
        }
        self.trim_to_target(out)
    }

    /// Pitch-preserving time-scale modification for clips shorter than one
    /// WSOLA window. The full 2048-frame window cannot be built from these
    /// clips, so smaller Hann grains with 50 % overlap are overlap-added at
    /// `hop * speed` analysis positions. Hann overlap-add preserves the input
    /// pitch while changing its duration; the analysis cursor wraps around the
    /// clip so any target length can be produced. For every grain after the
    /// first, a small normalized-cross-correlation search picks the source
    /// position whose first half best matches the previous grain's second
    /// half, so the 50 % overlap region always combines in phase. The previous
    /// decimating path was a resampler and shifted the pitch by `speed`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "Grain geometry comes from bounded short-clip frame counts; phases, weights and indices stay in range"
    )]
    fn finish_short(&mut self, out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let channels = self.channels;
        let frames = self.samples.len() / channels;
        let target = as_usize(self.target_frames());
        if frames == 0 || target == 0 {
            return Ok(());
        }
        let needed = target.saturating_mul(channels);
        reserve(out, needed, self.max_buffer_bytes)?;

        let hop = (frames / 8).clamp(1, HOP_FRAMES);
        let win = hop.saturating_mul(2);
        let analysis_step = ((hop as f64 * self.speed).round() as usize).clamp(1, frames);
        let max_start = frames.saturating_sub(win).max(1);
        let hops = target.saturating_add(hop.saturating_sub(1)) / hop;
        let mut acc = vec![0.0_f32; needed];

        let mut previous_start = 0_usize;
        for index in 0..hops {
            let out_start = index.saturating_mul(hop);
            let nominal = index.saturating_mul(analysis_step) % max_start;
            // Grain 0 has no predecessor. Later grains are phase-aligned to
            // the grain whose second half overlaps this one in the output;
            // the nominal `hop * speed` position stays the timing anchor.
            let start = if index == 0 {
                nominal
            } else {
                self.best_short_start(nominal, previous_start, hop, frames, max_start)
            };
            for offset in 0..win {
                let frame = out_start.saturating_add(offset);
                if frame >= target {
                    break;
                }
                let source = start.saturating_add(offset) % frames;
                let phase = 2.0 * PI * offset as f64 / win as f64;
                let weight = (0.5 * (1.0 - phase.cos())) as f32;
                for channel in 0..channels {
                    let slot = frame * channels + channel;
                    acc[slot] += self.samples[source * channels + channel] * weight;
                }
            }
            previous_start = start;
        }
        for &value in &acc {
            out.push(sanitize(value));
        }
        self.emitted = target as u64;
        Ok(())
    }

    /// Normalized cross-correlation between the previous grain's second half
    /// and a candidate grain's first half. Both halves are `hop` frames long
    /// and taken as mono mixdowns of wrapped source positions, using the same
    /// statistic as [`Self::score_at`]. Returns `None` when either half is
    /// flat or the correlation is degenerate, so silence keeps the nominal
    /// placement. Reads only existing samples: no allocation and no change to
    /// the byte cap.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Frame and channel counts are small bounded integers; the f64 round-trip only rescales a scale-invariant correlation"
    )]
    fn short_grain_correlation(
        &self,
        previous_start: usize,
        candidate_start: usize,
        hop: usize,
        frames: usize,
    ) -> Option<f64> {
        let channels = self.channels;
        let scale = 1.0 / channels as f64;
        let length = hop as f64;
        let mut sum_previous = 0.0_f64;
        let mut sum_previous_sq = 0.0_f64;
        let mut sum_candidate = 0.0_f64;
        let mut sum_candidate_sq = 0.0_f64;
        let mut cross = 0.0_f64;
        for offset in 0..hop {
            let previous_frame =
                (previous_start.saturating_add(hop).saturating_add(offset)) % frames;
            let candidate_frame = (candidate_start.saturating_add(offset)) % frames;
            let previous_base = previous_frame.saturating_mul(channels);
            let candidate_base = candidate_frame.saturating_mul(channels);
            let mut previous = 0.0_f64;
            let mut candidate = 0.0_f64;
            for channel in 0..channels {
                previous += f64::from(
                    self.samples
                        .get(previous_base.saturating_add(channel))
                        .copied()
                        .map_or(0.0, sanitize),
                );
                candidate += f64::from(
                    self.samples
                        .get(candidate_base.saturating_add(channel))
                        .copied()
                        .map_or(0.0, sanitize),
                );
            }
            previous *= scale;
            candidate *= scale;
            sum_previous += previous;
            sum_previous_sq += previous * previous;
            sum_candidate += candidate;
            sum_candidate_sq += candidate * candidate;
            cross += previous * candidate;
        }
        let var_previous = sum_previous_sq - sum_previous * sum_previous / length;
        let var_candidate = sum_candidate_sq - sum_candidate * sum_candidate / length;
        if var_previous <= 1e-9 || var_candidate <= 1e-9 {
            return None;
        }
        let covariance = cross - sum_previous * sum_candidate / length;
        let denominator = (var_previous * var_candidate).sqrt();
        if denominator <= 1e-9 {
            return None;
        }
        Some(covariance / denominator)
    }

    /// Coarse-to-fine search for the phase-aligned grain start, mirroring
    /// [`Self::find_best_start`] but over absolute positions inside the short
    /// clip. The radius is one short hop so a full local period can be
    /// reached; the nominal `hop * speed` step still sets the output timing.
    fn best_short_start(
        &self,
        nominal: usize,
        previous_start: usize,
        hop: usize,
        frames: usize,
        max_start: usize,
    ) -> usize {
        let lo = nominal.saturating_sub(hop);
        let hi = nominal.saturating_add(hop).min(max_start);
        let mut best = nominal;
        let mut best_score = f64::NEG_INFINITY;

        let mut candidate = lo;
        loop {
            if let Some(score) =
                self.short_grain_correlation(previous_start, candidate, hop, frames)
                && score > best_score
            {
                best_score = score;
                best = candidate;
            }
            if candidate >= hi {
                break;
            }
            candidate = candidate.saturating_add(COARSE_STRIDE).min(hi);
        }
        let refine_lo = best.saturating_sub(COARSE_STRIDE).max(lo);
        let refine_hi = best.saturating_add(COARSE_STRIDE).min(hi);
        for refine in refine_lo..=refine_hi {
            if let Some(score) = self.short_grain_correlation(previous_start, refine, hop, frames)
                && score > best_score
            {
                best_score = score;
                best = refine;
            }
        }
        best
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "Accumulated input frames are non-negative and byte-capped, so the f64 round-trip stays within u64"
    )]
    fn target_frames(&self) -> u64 {
        (self.total_in as f64 / self.speed).round().max(0.0) as u64
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Hop counts are non-negative constants and capped frame counts, so the casts are lossless"
    )]
    fn emit_hops(&mut self, out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        if self.total_in < WINDOW_FRAMES as u64 {
            return Ok(());
        }
        let target = self.target_frames();
        loop {
            if self.available() < self.nominal as u64 + (3 * HOP_FRAMES) as u64 {
                break;
            }
            if self.emitted.saturating_add(HOP_FRAMES as u64) > target {
                break;
            }
            if !self.emit_one_hop(out)? {
                break;
            }
        }
        Ok(())
    }

    /// Returns false when no further hop could be produced.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "Indices come from bounded non-negative frame counts; window values are normalized to [-1, 1]"
    )]
    fn emit_one_hop(&mut self, out: &mut Vec<f32>) -> Result<bool, AudioSpeedError> {
        let channels = self.channels;
        let available = self.available();
        if available <= self.base {
            return Ok(false);
        }
        // Never emit past the exact target: the excess would already have
        // been appended to the caller's buffer by `push` and could not be
        // trimmed from the small flush buffer in `finish`.
        let remaining = (self.target_frames().saturating_sub(self.emitted)) as usize;
        if remaining == 0 {
            return Ok(false);
        }
        self.rebuild_prefix();
        let nominal_frames = self.nominal as u64;
        let first = nominal_frames.saturating_sub(SEARCH_FRAMES as u64);
        let last = nominal_frames.saturating_add(SEARCH_FRAMES as u64);
        let max_start = available.saturating_sub(HOP_FRAMES as u64);
        let best_start = self.find_best_start(first, last, max_start);
        let start = best_start.min(max_start).max(self.base);
        let start_usize = as_usize(start.saturating_sub(self.base));

        let need = HOP_FRAMES.saturating_mul(channels);
        reserve(out, need, self.max_buffer_bytes)?;
        if self.emitted == 0 {
            let end = start_usize
                .saturating_add(HOP_FRAMES)
                .min(self.samples.len() / channels)
                .min(remaining);
            let end_samples = end.saturating_mul(channels);
            out.extend(self.samples[..end_samples].iter().copied().map(sanitize));
            self.emitted = self.emitted.saturating_add(end as u64);
        } else {
            let prev = self.prev_second.clone();
            let current = &self.samples;
            for frame in 0..HOP_FRAMES.min(remaining) {
                let first_weight = self.window[frame];
                let second_weight = self.window[frame + HOP_FRAMES];
                let index = (start_usize + frame).saturating_mul(channels);
                for channel in 0..channels {
                    let a = current.get(index + channel).copied().map_or(0.0, sanitize);
                    let b = prev
                        .get(frame * channels + channel)
                        .copied()
                        .map_or(0.0, sanitize);
                    let mixed = f64::from(a) * f64::from(first_weight)
                        + f64::from(b) * f64::from(second_weight);
                    out.push(sanitize(mixed as f32));
                }
            }
            self.emitted = self
                .emitted
                .saturating_add((HOP_FRAMES.min(remaining)) as u64);
        }

        let second_start = start_usize
            .saturating_add(HOP_FRAMES)
            .saturating_mul(channels);
        self.prev_second = vec![0.0_f32; need];
        if let Some(source) = self.samples.get(second_start..) {
            let usable = source.len().min(need);
            self.prev_second[..usable].copy_from_slice(&source[..usable]);
        }
        self.prev_template = mono_mixdown(&self.prev_second, channels);
        self.nominal += HOP_FRAMES as f64 * self.speed;

        let keep_from = start.saturating_sub(HOP_FRAMES as u64);
        let drop_frames = as_usize(keep_from.saturating_sub(self.base));
        if drop_frames > 0 && drop_frames <= self.mono.len() {
            self.mono.drain(..drop_frames);
            self.samples
                .drain(..drop_frames.saturating_mul(channels).min(self.samples.len()));
            self.base = keep_from;
        }
        Ok(true)
    }

    fn rebuild_prefix(&mut self) {
        self.prefix.clear();
        self.prefix_sq.clear();
        self.prefix.reserve(self.mono.len().saturating_add(1));
        self.prefix_sq.reserve(self.mono.len().saturating_add(1));
        self.prefix.push(0.0);
        self.prefix_sq.push(0.0);
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &value in &self.mono {
            let sample = f64::from(value);
            sum += sample;
            sum_sq += sample * sample;
            self.prefix.push(sum);
            self.prefix_sq.push(sum_sq);
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "Correlation indices are bounded by the capped sample buffer; signed lags are offset after saturating arithmetic"
    )]
    fn find_best_start(&self, first: u64, last: u64, max_start: u64) -> u64 {
        let nominal = (self.nominal as u64).max(self.base).min(max_start);
        let template = &self.prev_template;
        let length = HOP_FRAMES;
        let length_f = length as f64;
        let mut sum_t = 0.0_f64;
        let mut sum_t_sq = 0.0_f64;
        for &value in template {
            let sample = f64::from(value);
            sum_t += sample;
            sum_t_sq += sample * sample;
        }
        let var_t = sum_t_sq - sum_t * sum_t / length_f;
        if var_t <= 1e-9 {
            return nominal;
        }

        let mut best_lag = 0_i64;
        let mut best_score = f64::NEG_INFINITY;
        let nominal_i = self.nominal as i64;
        // `first`/`last` are absolute frame positions; `score_at` works with
        // lags relative to the nominal position.
        let lo = (first as i64).saturating_sub(nominal_i);
        let hi = ((last.min(max_start)) as i64).saturating_sub(nominal_i);
        let mut lag = lo;
        while lag <= hi {
            if let Some(score) = self.score_at(lag, length, length_f, sum_t, var_t)
                && score > best_score
            {
                best_score = score;
                best_lag = lag;
            }
            lag = lag.saturating_add(COARSE_STRIDE as i64);
        }
        let refine_lo = best_lag.saturating_sub(COARSE_STRIDE as i64).max(lo);
        let refine_hi = best_lag.saturating_add(COARSE_STRIDE as i64).min(hi);
        for refine in refine_lo..=refine_hi {
            if let Some(score) = self.score_at(refine, length, length_f, sum_t, var_t)
                && score > best_score
            {
                best_score = score;
                best_lag = refine;
            }
        }
        if best_score == f64::NEG_INFINITY {
            nominal
        } else {
            nominal_i.saturating_add(best_lag).max(0) as u64
        }
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The NCC lag is a bounded position offset and the frame window length is a small constant"
    )]
    fn score_at(
        &self,
        lag: i64,
        length: usize,
        length_f: f64,
        sum_t: f64,
        var_t: f64,
    ) -> Option<f64> {
        let position = (self.nominal as i64).saturating_add(lag);
        if position < 0 {
            return None;
        }
        let from = as_usize((position as u64).checked_sub(self.base)?);
        let to = from.saturating_add(length);
        if to > self.mono.len() || self.prefix.len() <= to {
            return None;
        }
        let sum_x = self.prefix[to] - self.prefix[from];
        let sum_x_sq = self.prefix_sq[to] - self.prefix_sq[from];
        let var_x = sum_x_sq - sum_x * sum_x / length_f;
        if var_x <= 1e-9 {
            return None;
        }
        let mut cross = 0.0_f64;
        for (offset, &template) in self.prev_template.iter().enumerate() {
            cross += f64::from(self.mono[from + offset]) * f64::from(template);
        }
        let covariance = cross - sum_x * sum_t / length_f;
        let denominator = (var_x * var_t).sqrt();
        if denominator <= 1e-9 {
            return None;
        }
        Some(covariance / denominator)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "Target frames are bounded by the configured byte cap and fit usize on every supported target"
    )]
    fn trim_to_target(&self, out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let target = self.target_frames();
        if self.emitted <= target {
            return Ok(());
        }
        let excess = (self.emitted - target) as usize * self.channels;
        if excess > out.len() {
            return Err(AudioSpeedError::BufferCapExceeded {
                needed_bytes: out.len(),
                max_bytes: self.max_buffer_bytes,
            });
        }
        out.truncate(out.len() - excess);
        Ok(())
    }
}

fn as_usize(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// One streaming sinc resampler stage with a ratio in `[0.5, 2.0]`.
struct ResampleStage {
    channels: usize,
    ratio: f64,
    max_buffer_bytes: usize,
    resampler: Async<f32>,
    chunk_in: usize,
    out_max: usize,
    delay: usize,
    skipped: usize,
    pending: Vec<f32>,
    in_storage: Vec<f32>,
    out_storage: Vec<f32>,
    total_in: u64,
    emitted: u64,
}

impl ResampleStage {
    fn new(speed: f64, channels: usize, max_buffer_bytes: usize) -> Result<Self, AudioSpeedError> {
        let ratio = 1.0 / clamp_stage(speed);
        let bound = Self::upper_bound(channels);
        if bound > max_buffer_bytes {
            return Err(AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            });
        }
        let parameters = SincInterpolationParameters::default();
        let resampler = Async::<f32>::new_sinc(
            ratio,
            1.0,
            &parameters,
            RESAMPLE_CHUNK_FRAMES,
            channels,
            FixedAsync::Input,
        )
        .map_err(|error| AudioSpeedError::ResamplerFailed {
            reason: error.to_string(),
        })?;
        let chunk_in = resampler.input_frames_next();
        let out_max = resampler.output_frames_max();
        let delay = resampler.output_delay();
        let mut stage = Self {
            channels,
            ratio,
            max_buffer_bytes,
            resampler,
            chunk_in,
            out_max,
            delay,
            skipped: 0,
            pending: Vec::new(),
            in_storage: Vec::new(),
            out_storage: Vec::new(),
            total_in: 0,
            emitted: 0,
        };
        stage
            .pending
            .try_reserve_exact(chunk_in.saturating_mul(channels))
            .map_err(|_| AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            })?;
        stage
            .in_storage
            .try_reserve_exact(chunk_in.saturating_mul(channels))
            .map_err(|_| AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            })?;
        stage
            .out_storage
            .try_reserve_exact(out_max.saturating_mul(channels))
            .map_err(|_| AudioSpeedError::BufferCapExceeded {
                needed_bytes: bound,
                max_bytes: max_buffer_bytes,
            })?;
        Ok(stage)
    }

    fn upper_bound(channels: usize) -> usize {
        // fc-resample `Async<f32>` with `FixedAsync::Input`, a max relative
        // ratio of 1 and the default sinc (sinc_len 256 taps), ratio in
        // [0.5, 2.0]:
        //   interleaved f32 buffers: pending + in_storage (2 * 4096 frames),
        //     out_storage (<= 2 * 4096 + 2 frames at ratio 2.0), retained
        //     history (chunk + 2 * kernel radius; the radius is at most
        //     sinc_len at ratio >= 0.5, so <= 4096 + 512 frames/ch) and the
        //     channel mask (1 byte/ch)
        //   planar f64 snapshot of the retained history (same frames/ch) plus
        //     the per-output f64 weights (2 * radius + 2 entries)
        //   engine tables: polyphase 257 phase rows x (2 * radius + 1) taps of
        //     f64 (~1.05 MiB at the widest stage) and the 2049-entry Kaiser
        //     window table (~16 KiB)
        //   history compaction retains up to 1 << 16 dead f32 elements
        // Using the 2x ratio for every stage is a documented overestimate.
        const SINC_LEN: usize = 256;
        const POLYPHASE_PHASES: usize = 256;
        const WINDOW_TABLE_INTERVALS: usize = 2048;
        const COMPACT_ELEMENTS: usize = 1 << 16;
        const OUTPUT_HEADROOM: usize = 10;
        let history_frames = RESAMPLE_CHUNK_FRAMES.saturating_add(2 * SINC_LEN);
        let pcm_frames = RESAMPLE_CHUNK_FRAMES
            .saturating_mul(5)
            .saturating_add(OUTPUT_HEADROOM)
            .saturating_add(2 * SINC_LEN);
        let pcm_bytes = pcm_frames
            .saturating_mul(channels)
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_add(channels);
        let planar_bytes = history_frames
            .saturating_mul(channels)
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add((2 * SINC_LEN + 2).saturating_mul(std::mem::size_of::<f64>()));
        let table_bytes = (POLYPHASE_PHASES + 1)
            .saturating_mul(2 * SINC_LEN + 1)
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(
                (WINDOW_TABLE_INTERVALS + 1).saturating_mul(std::mem::size_of::<f64>()),
            );
        let compact_bytes = COMPACT_ELEMENTS.saturating_mul(std::mem::size_of::<f32>());
        pcm_bytes
            .saturating_add(planar_bytes)
            .saturating_add(table_bytes)
            .saturating_add(compact_bytes)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "Accumulated input frames are non-negative and byte-capped, so the f64 round-trip stays within u64"
    )]
    fn target_frames(&self) -> u64 {
        (self.total_in as f64 * self.ratio).round().max(0.0) as u64
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let channels = self.channels;
        self.pending.extend(input.iter().copied().map(sanitize));
        self.total_in = self
            .total_in
            .saturating_add((input.len() / channels) as u64);
        let target = self.target_frames();
        loop {
            if self.pending.len() < self.chunk_in.saturating_mul(channels) {
                break;
            }
            if self.emitted >= target {
                break;
            }
            self.process_chunk(self.chunk_in, None, target, out)?;
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) -> Result<(), AudioSpeedError> {
        let channels = self.channels;
        let target = self.target_frames();
        let remaining = self.pending.len() / channels;
        if remaining > 0 {
            self.process_chunk(remaining, Some(remaining), target, out)?;
        }
        let mut flushes = 0_usize;
        while self.emitted < target && flushes < RESAMPLE_FLUSH_LIMIT {
            flushes = flushes.saturating_add(1);
            let before = self.emitted;
            self.process_chunk(0, Some(0), target, out)?;
            if self.emitted == before {
                break;
            }
        }
        // If the sinc tail still leaves us short, repeat the last frame rather
        // than pad with a silence the listener would hear as a drop-out.
        pad_last_frame(out, channels, target, &mut self.emitted);
        Ok(())
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "Written frame counts are non-negative and bounded by the byte cap, so they fit usize"
    )]
    fn process_chunk(
        &mut self,
        take_frames: usize,
        partial_len: Option<usize>,
        target: u64,
        out: &mut Vec<f32>,
    ) -> Result<(), AudioSpeedError> {
        let channels = self.channels;
        let needed = self.chunk_in.saturating_mul(channels);
        if self.in_storage.len() < needed {
            self.in_storage.resize(needed, 0.0);
        }
        if self.out_storage.len() < self.out_max.saturating_mul(channels) {
            self.out_storage
                .resize(self.out_max.saturating_mul(channels), 0.0);
        }
        let live = take_frames.saturating_mul(channels).min(needed);
        if live > 0 && !self.pending.is_empty() {
            let source = live.min(self.pending.len());
            self.in_storage[..source].copy_from_slice(&self.pending[..source]);
            if source < live {
                self.in_storage[source..live].fill(0.0);
            }
            self.pending.drain(..source);
        } else {
            self.in_storage[..needed].fill(0.0);
        }
        let in_view = InterleavedOwned::new_from(
            std::mem::take(&mut self.in_storage),
            channels,
            self.chunk_in,
        )
        .map_err(|error| AudioSpeedError::ResamplerFailed {
            reason: error.to_string(),
        })?;
        let mut out_view = InterleavedOwned::new_from(
            std::mem::take(&mut self.out_storage),
            channels,
            self.out_max,
        )
        .map_err(|error| AudioSpeedError::ResamplerFailed {
            reason: error.to_string(),
        })?;
        let indexing = Indexing {
            partial_len,
            ..Indexing::default()
        };
        let (_, written) = self
            .resampler
            .process_into_buffer(&in_view, &mut out_view, Some(&indexing))
            .map_err(|error| AudioSpeedError::ResamplerFailed {
                reason: error.to_string(),
            })?;
        self.in_storage = in_view.take_data();
        self.out_storage = out_view.take_data();

        let frames_to_skip = self.delay.saturating_sub(self.skipped);
        self.skipped = self.skipped.saturating_add(frames_to_skip);
        let available = written.saturating_sub(frames_to_skip) as u64;
        let room = target.saturating_sub(self.emitted);
        let usable = (available.min(room) as usize).saturating_mul(channels);
        let start = frames_to_skip.saturating_mul(channels);
        if let Some(source) = self.out_storage.get(start..start.saturating_add(usable)) {
            reserve(out, source.len(), self.max_buffer_bytes)?;
            out.extend(source.iter().copied().map(sanitize));
        }
        self.emitted = self.emitted.saturating_add(available.min(room));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    // Test helpers abort on an impossible *setup* failure; all production
    // paths return explicit errors instead of panicking. Synthetic frame
    // counts and ratios are small and bounded, so saturating casts are safe.
    #![allow(
        clippy::panic,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "Test-only helpers use small bounded synthetic values; panics are confined to impossible setup failures"
    )]

    use super::*;
    use fastconv_domain::{DomainError, ResourceBudget};

    #[test]
    fn with_budget_enforces_the_scratch_cap() -> Result<(), DomainError> {
        let desktop = ResourceBudget::desktop_default();
        let passthrough =
            AudioSpeedProcessor::with_budget(RATE, 2, 1.0, AudioSpeedMode::PreservePitch, &desktop);
        assert!(passthrough.is_ok());
        // A mobile budget's 64 MiB cap still admits a small passthrough state,
        // while a cap below the minimum required workspace is rejected.
        let mobile = ResourceBudget::mobile_preset(None, None);
        assert!(
            AudioSpeedProcessor::with_budget(RATE, 2, 1.0, AudioSpeedMode::PreservePitch, &mobile,)
                .is_ok()
        );
        let tiny = ResourceBudget::new(8, 8, 2, 1024, 1024, true)?;
        assert!(
            AudioSpeedProcessor::with_budget(RATE, 8, 1.5, AudioSpeedMode::PreservePitch, &tiny,)
                .is_err()
        );
        Ok(())
    }

    /// The analytic per-push and finish bounds must cover every stage
    /// engine at every speed, including the short-clip WSOLA path.
    #[test]
    fn output_upper_bounds_cover_every_engine() {
        for mode in [AudioSpeedMode::PreservePitch, AudioSpeedMode::Resample] {
            for speed in [0.0625, 0.5, 0.9, 1.5, 2.0, 8.0, 64.0] {
                let channels = 2_usize;
                let piece = tone(CHUNK_FRAMES, 440.0, channels);
                let mut processor = AudioSpeedProcessor::new(RATE, channels as u16, speed, mode)
                    .unwrap_or_else(|_| panic!("processor {mode:?} {speed}"));
                let mut out = Vec::new();
                processor
                    .push(&piece, &mut out)
                    .unwrap_or_else(|_| panic!("push {mode:?} {speed}"));
                let feed_bound = audio_speed_output_upper_bound_frames(CHUNK_FRAMES, speed, mode);
                assert!(
                    out.len() / channels <= feed_bound,
                    "{mode:?} {speed}x push emitted {} frames, bound {feed_bound}",
                    out.len() / channels
                );
                // Stream several pieces, then measure only the finish flush.
                let mut flushed = Vec::new();
                for _ in 0..3 {
                    processor
                        .push(&piece, &mut flushed)
                        .unwrap_or_else(|_| panic!("push {mode:?} {speed}"));
                }
                flushed.clear();
                processor
                    .finish(&mut flushed)
                    .unwrap_or_else(|_| panic!("finish {mode:?} {speed}"));
                let finish_bound = audio_speed_finish_output_upper_bound_frames(speed, mode);
                assert!(
                    flushed.len() / channels <= finish_bound,
                    "{mode:?} {speed}x finish emitted {} frames, bound {finish_bound}",
                    flushed.len() / channels
                );
                // Short-clip path: a sub-window stream flushes entirely.
                let short = tone(137, 440.0, channels);
                let mut short_processor =
                    AudioSpeedProcessor::new(RATE, channels as u16, speed, mode)
                        .unwrap_or_else(|_| panic!("processor {mode:?} {speed}"));
                let mut short_out = Vec::new();
                short_processor
                    .push(&short, &mut short_out)
                    .unwrap_or_else(|_| panic!("push short {mode:?} {speed}"));
                short_out.clear();
                short_processor
                    .finish(&mut short_out)
                    .unwrap_or_else(|_| panic!("finish short {mode:?} {speed}"));
                assert!(
                    short_out.len() / channels <= finish_bound,
                    "{mode:?} {speed}x short finish emitted {} frames, bound {finish_bound}",
                    short_out.len() / channels
                );
            }
        }
        assert_eq!(
            audio_speed_output_upper_bound_frames(4096, 1.0, AudioSpeedMode::PreservePitch),
            4096
        );
        assert_eq!(
            audio_speed_finish_output_upper_bound_frames(1.0, AudioSpeedMode::Resample),
            0
        );
        assert_eq!(
            audio_speed_output_upper_bound_frames(4096, f64::NAN, AudioSpeedMode::Resample),
            usize::MAX
        );
    }

    const RATE: u32 = 48_000;

    fn tone(frames: usize, frequency: f64, channels: usize) -> Vec<f32> {
        let mut samples = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let value = (2.0 * PI * frequency * frame as f64 / f64::from(RATE)).sin() as f32;
            for _ in 0..channels {
                samples.push(value);
            }
        }
        samples
    }

    fn run(speed: f64, mode: AudioSpeedMode, channels: usize, input: &[f32]) -> Vec<f32> {
        let mut processor = AudioSpeedProcessor::new(RATE, channels as u16, speed, mode)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("processor"));
        let mut out = Vec::new();
        processor
            .push(input, &mut out)
            .unwrap_or_else(|_| panic!("push"));
        processor
            .finish(&mut out)
            .unwrap_or_else(|_| panic!("finish"));
        out
    }

    fn magnitude(samples: &[f32], frequency: f64) -> f64 {
        let frames = samples.len().min(8192);
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (index, &sample) in samples.iter().take(frames).enumerate() {
            let phase = 2.0 * PI * frequency * index as f64 / f64::from(RATE);
            re += f64::from(sample) * phase.cos();
            im -= f64::from(sample) * phase.sin();
        }
        (re * re + im * im).sqrt() / frames.max(1) as f64
    }

    #[test]
    fn hann_window_has_exact_cola() {
        let window = make_window();
        for index in 0..HOP_FRAMES {
            let sum = f64::from(window[index]) + f64::from(window[index + HOP_FRAMES]);
            assert!((sum - 1.0).abs() < 1e-6, "cola at {index}: {sum}");
        }
    }

    #[test]
    fn wsola_duration_scales_across_ratios() {
        let input = tone(24_000, 440.0, 1);
        for speed in [0.25, 0.5, 0.75, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0] {
            let out = run(speed, AudioSpeedMode::PreservePitch, 1, &input);
            let expected = (24_000.0 / speed).round() as usize;
            let error = out.len().abs_diff(expected);
            assert!(
                error <= HOP_FRAMES + 2,
                "speed {speed}: {} vs {expected}",
                out.len()
            );
        }
    }

    #[test]
    fn wsola_preserves_pitch() {
        let input = tone(24_000, 440.0, 1);
        for speed in [1.5, 2.0, 0.75] {
            let out = run(speed, AudioSpeedMode::PreservePitch, 1, &input);
            let wanted = magnitude(&out, 440.0);
            let shifted = magnitude(&out, 440.0 * speed);
            assert!(
                wanted > shifted * 3.0,
                "speed {speed}: {wanted} vs {shifted}"
            );
        }
    }

    #[test]
    fn short_and_full_windows_preserve_pitch_at_two_x() {
        // 1,920 frames need the short-clip path; 2,048/2,049 use the normal
        // WSOLA path. A 1 kHz tone must stay at 1 kHz on both sides of the
        // cutoff instead of being decimated into a 2 kHz resample.
        for frames in [1_920_usize, 2_048, 2_049] {
            let input = tone(frames, 1_000.0, 1);
            let out = run(2.0, AudioSpeedMode::PreservePitch, 1, &input);
            let original = magnitude(&out, 1_000.0);
            let shifted = magnitude(&out, 2_000.0);
            assert!(
                original > shifted * 3.0,
                "frames {frames}: 1 kHz {original} vs 2 kHz {shifted}"
            );
        }
    }

    #[test]
    fn short_clip_preserves_hundred_hertz_at_two_x() {
        // 100 Hz at 48 kHz has a 480-frame period. At speed 2 the nominal
        // grain step is also 480 frames, but grains overlap every 240 frames;
        // without phase alignment the overlap adds opposite half-periods and
        // produces a spurious 200 Hz component.
        let input = tone(1_920, 100.0, 1);
        let out = run(2.0, AudioSpeedMode::PreservePitch, 1, &input);
        let original = magnitude(&out, 100.0);
        let shifted = magnitude(&out, 200.0);
        assert!(
            original > shifted * 3.0,
            "100 Hz {original} vs 200 Hz {shifted}"
        );
    }

    #[test]
    fn resample_shifts_pitch_and_duration() {
        let input = tone(24_000, 440.0, 1);
        let out = run(2.0, AudioSpeedMode::Resample, 1, &input);
        assert!(
            (out.len() as f64 - 12_000.0).abs() <= 32.0,
            "{} frames",
            out.len()
        );
        let original = magnitude(&out, 440.0);
        let shifted = magnitude(&out, 880.0);
        assert!(shifted > original * 3.0, "{original} vs {shifted}");
    }

    #[test]
    fn multichannel_shares_one_lag() {
        for channels in [2_usize, 6, 8] {
            let input = tone(12_000, 440.0, channels);
            let out = run(1.5, AudioSpeedMode::PreservePitch, channels, &input);
            assert!(out.len() > 100);
            assert!(
                out.len().is_multiple_of(channels),
                "channels {channels}: len {}",
                out.len()
            );
            for frame in out.chunks(channels) {
                for &sample in &frame[1..] {
                    assert_eq!(sample, frame[0], "channels diverged at {channels}");
                }
            }
        }
    }

    #[test]
    fn extreme_ratios_are_stable() {
        for speed in [0.0625, 0.25, 16.0, 64.0] {
            let input = tone(6_000, 220.0, 1);
            let out = run(speed, AudioSpeedMode::PreservePitch, 1, &input);
            let expected = (6_000.0 / speed).round() as usize;
            assert!(
                out.len().abs_diff(expected) <= HOP_FRAMES + 4,
                "speed {speed}: {} vs {expected}",
                out.len()
            );
            assert!(
                out.iter()
                    .all(|sample| sample.is_finite() && sample.abs() <= 1.0)
            );
        }
    }

    #[test]
    fn chunked_push_matches_single_shot() {
        let input = tone(18_000, 330.0, 2);
        let whole = run(1.5, AudioSpeedMode::PreservePitch, 2, &input);
        let mut processor = AudioSpeedProcessor::new(RATE, 2, 1.5, AudioSpeedMode::PreservePitch)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("processor"));
        let mut out = Vec::new();
        for chunk in input.chunks(137 * 2) {
            processor
                .push(chunk, &mut out)
                .unwrap_or_else(|_| panic!("push"));
        }
        processor
            .finish(&mut out)
            .unwrap_or_else(|_| panic!("finish"));
        assert_eq!(out.len(), whole.len());
        for (index, (a, b)) in out.iter().zip(&whole).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "chunk mismatch at {index}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn empty_short_and_unity_inputs() {
        let mut processor = AudioSpeedProcessor::new(RATE, 2, 2.0, AudioSpeedMode::PreservePitch)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("processor"));
        let mut out = Vec::new();
        processor
            .push(&[], &mut out)
            .unwrap_or_else(|_| panic!("push"));
        processor
            .finish(&mut out)
            .unwrap_or_else(|_| panic!("finish"));
        assert_eq!(out, Vec::<f32>::new());

        let short = tone(64, 440.0, 2);
        let out = run(0.5, AudioSpeedMode::PreservePitch, 2, &short);
        assert!((out.len() / 2).abs_diff(128) <= 4, "{}", out.len() / 2);

        let unity = tone(128, 440.0, 2);
        let out = run(1.0, AudioSpeedMode::PreservePitch, 2, &unity);
        assert_eq!(out, unity);
    }

    #[test]
    fn non_finite_input_is_sanitized() {
        let mut input = tone(8_000, 440.0, 1);
        input[10] = f32::NAN;
        input[11] = f32::INFINITY;
        input[12] = f32::NEG_INFINITY;
        let out = run(1.5, AudioSpeedMode::PreservePitch, 1, &input);
        assert!(
            out.iter()
                .all(|sample| sample.is_finite() && sample.abs() <= 1.0)
        );
        let out = run(2.0, AudioSpeedMode::Resample, 1, &input);
        assert!(
            out.iter()
                .all(|sample| sample.is_finite() && sample.abs() <= 1.0)
        );
    }

    #[test]
    fn invalid_parameters_and_memory_cap_are_rejected() {
        assert!(matches!(
            AudioSpeedProcessor::new(0, 2, 2.0, AudioSpeedMode::PreservePitch),
            Err(AudioSpeedError::InvalidSampleRate { .. })
        ));
        assert!(matches!(
            AudioSpeedProcessor::new(RATE, 0, 2.0, AudioSpeedMode::PreservePitch),
            Err(AudioSpeedError::InvalidChannels { .. })
        ));
        assert!(matches!(
            AudioSpeedProcessor::new(RATE, 2, f64::NAN, AudioSpeedMode::PreservePitch),
            Err(AudioSpeedError::InvalidSpeed { .. })
        ));
        assert!(matches!(
            AudioSpeedProcessor::with_max_buffer_bytes(
                RATE,
                2,
                2.0,
                AudioSpeedMode::PreservePitch,
                1024
            ),
            Err(AudioSpeedError::BufferCapExceeded { .. })
        ));
        assert!(matches!(
            AudioSpeedProcessor::with_max_buffer_bytes(
                RATE,
                2,
                2.0,
                AudioSpeedMode::Resample,
                1024
            ),
            Err(AudioSpeedError::BufferCapExceeded { .. })
        ));
    }

    #[test]
    fn unaligned_buffer_is_rejected() {
        let mut processor = AudioSpeedProcessor::new(RATE, 2, 2.0, AudioSpeedMode::PreservePitch)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("processor"));
        let mut out = Vec::new();
        assert!(matches!(
            processor.push(&[0.0, 0.0, 0.0], &mut out),
            Err(AudioSpeedError::UnalignedSamples { .. })
        ));
    }

    #[test]
    fn output_byte_cap_counts_samples_times_four() {
        // Passthrough has zero scratch bytes, so a small cap is accepted at
        // construction time; the cap must then be enforced on output *bytes*.
        let mut processor = AudioSpeedProcessor::with_max_buffer_bytes(
            RATE,
            1,
            1.0,
            AudioSpeedMode::PreservePitch,
            1024,
        )
        .map_err(|e| e.to_string())
        .unwrap_or_else(|_| panic!("passthrough processor"));
        assert_eq!(processor.scratch_bytes(), 0);

        let fits = vec![0.25_f32; 256]; // 256 * 4 == 1024 bytes, exactly the cap
        let mut out = Vec::new();
        processor
            .push(&fits, &mut out)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("256 samples fit"));
        assert_eq!(out.len(), 256);

        let exceeds = vec![0.25_f32; 257]; // 257 * 4 == 1028 bytes, over the cap
        let mut out = Vec::new();
        assert!(matches!(
            processor.push(&exceeds, &mut out),
            Err(AudioSpeedError::BufferCapExceeded {
                needed_bytes,
                max_bytes
            }) if needed_bytes == 257 * std::mem::size_of::<f32>() && max_bytes == 1024
        ));
    }

    #[test]
    fn tail_padding_keeps_interleaved_channel_order() {
        let mut out = vec![0.25_f32, 0.75]; // one asymmetric stereo frame
        let mut emitted = 1; // it was emitted by this stage
        pad_last_frame(&mut out, 2, 3, &mut emitted);
        assert_eq!(out, vec![0.25, 0.75, 0.25, 0.75, 0.25, 0.75]);
        assert_eq!(emitted, 3);

        // No padding when the target is already met or the buffer holds no
        // complete frame.
        let mut out = vec![0.25, 0.75];
        let mut emitted = 3;
        pad_last_frame(&mut out, 2, 3, &mut emitted);
        assert_eq!(out, vec![0.25, 0.75]);
        let mut out = vec![0.25];
        let mut emitted = 0;
        pad_last_frame(&mut out, 2, 3, &mut emitted);
        assert_eq!(out, vec![0.25]);
        assert_eq!(emitted, 0);
    }
}
