//! From-scratch resampling (`fc-resample`): the synchronous FFT resampler
//! [`Fft`] and the asynchronous windowed-sinc resampler [`Async`], plus the
//! interleaved-owned buffer type the call sites exchange with them.
//!
//! This crate replaces the external `rubato` dependency. It implements only
//! the surface fastconv uses — `Fft` with [`FixedSync::Both`], `Async` built
//! through `new_sinc` with [`FixedAsync::Input`], [`Indexing`],
//! [`Resampler::process_into_buffer`] and
//! [`audioadapter_buffers::owned::InterleavedOwned`] — as genuine pure-Rust
//! engines with no external dependencies:
//!
//! * `Fft` is an overlap-add (WOLA) FFT resampler: Kaiser-windowed segments
//!   are transformed, the spectrum is truncated or zero-padded to the output
//!   segment length (which is the anti-aliasing filter), inverse-transformed
//!   and overlap-added with the window-weight sum accumulated for exact
//!   division on emission. Rates with no smooth segment pair (all prime
//!   factors of both segment lengths at most 31) fall back to the
//!   windowed-sinc engine with the same lagged, absolute-position semantics.
//! * `Async` is a windowed-sinc resampler over a precomputed polyphase
//!   table (256 phases × taps, linearly interpolated between phases;
//!   Kaiser window from a fixed 2049-entry interpolated table). Very
//!   wide kernels (tiny cutoffs) fall back to direct per-output weights.
//!
//! Streaming semantics are chunk-independent and bit-exact: valid output
//! frame `j` is always a function of the absolute input samples it depends
//! on (zero before sample 0 and after the end of the stream), never of the
//! caller's chunk boundaries. Emission lags the input so look-ahead is
//! always available. [`Fft`] reports its startup delay as `M/2` emitted
//! frames (the leading half of the first output segment); [`Async`] emits
//! no leading garbage, so its delay is 0. Retained history is bounded by
//! O(chunk + kernel support) frames per channel.

#![forbid(unsafe_code)]

mod fft;
mod sinc;

use std::fmt;

/// Maximum channel count accepted by the constructors. Callers bound
/// streams to at most 8 channels; the cap exists so per-channel engine
/// state is never sized by an unbounded caller argument.
pub(crate) const MAX_CHANNELS: usize = 64;

/// Errors returned by resampler construction and buffer processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A sample rate of zero was supplied.
    InvalidSampleRate,
    /// A channel count of zero was supplied.
    InvalidChannelCount,
    /// A fallible allocation for stream-driven growth failed.
    AllocationFailed,
    /// A chunk size of zero was supplied.
    InvalidChunkSize,
    /// The resample ratio was non-finite or not positive.
    InvalidRatio,
    /// The maximum relative ratio was non-finite or not positive.
    InvalidMaxRatio,
    /// The sinc length was too small to build a kernel.
    InvalidSincLength,
    /// The explicit relative cutoff was outside `(0, 1]`.
    InvalidCutoff,
    /// An FFT segment length had a prime factor above the supported radix.
    UnsupportedFftLength,
    /// The kernel support implied by the ratio and cutoff exceeds the
    /// documented bound, so retained history and per-output work stay finite.
    KernelTooWide,
    /// One input chunk would produce more output frames than the documented
    /// bound, so caller-side output buffers stay bounded.
    OutputTooLarge,
    /// A buffer's length did not match `channels * frames`.
    BufferLengthMismatch,
    /// A buffer's channel count differs from the resampler's.
    ChannelMismatch,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidSampleRate => "sample rates must be non-zero",
            Self::InvalidChannelCount => "channel count must be non-zero and at most 64",
            Self::AllocationFailed => "allocation failed while growing resampler buffers",
            Self::InvalidChunkSize => "chunk size must be non-zero",
            Self::InvalidRatio => "resample ratio must be finite and positive",
            Self::InvalidMaxRatio => "maximum relative ratio must be finite and positive",
            Self::InvalidSincLength => "sinc length must be at least 2",
            Self::InvalidCutoff => "relative cutoff must be in (0, 1]",
            Self::UnsupportedFftLength => "FFT segment length has an unsupported prime factor",
            Self::KernelTooWide => "resampling kernel exceeds the supported width",
            Self::OutputTooLarge => "resampler output block exceeds the supported size",
            Self::BufferLengthMismatch => "buffer length does not match channels * frames",
            Self::ChannelMismatch => "buffer channel count differs from the resampler's",
        };
        f.write_str(message)
    }
}

impl std::error::Error for Error {}

/// A sample type the resamplers can compute with. All internal arithmetic
/// is `f64`; conversion happens only at the buffer edges.
pub trait Sample: Copy + Default {
    /// Converts a sample to the internal `f64` representation.
    fn to_f64(self) -> f64;
    /// Converts an internal `f64` value back to a sample.
    fn from_f64(value: f64) -> Self;
}

impl Sample for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "Resampled PCM is range-checked by the callers; narrowing f64 to f32 is the format conversion itself"
    )]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl Sample for f64 {
    fn to_f64(self) -> f64 {
        self
    }

    fn from_f64(value: f64) -> Self {
        value
    }
}

/// Owned interleaved sample buffer exchanged with the resamplers.
///
/// Mirrors the small part of the audioadapter owned-buffer API that the
/// call sites use: construction from an interleaved `Vec` plus channel and
/// frame counts, and taking the data back out.
#[derive(Debug, PartialEq, Eq)]
pub struct InterleavedOwned<T> {
    data: Vec<T>,
    channels: usize,
    frames: usize,
}

impl<T: Sample> InterleavedOwned<T> {
    /// Creates an owned interleaved buffer view over `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidChannelCount`] if `channels` is zero and
    /// [`Error::BufferLengthMismatch`] if `data.len()` is not exactly
    /// `channels * frames` (checked arithmetic, never overflowing).
    pub fn new_from(data: Vec<T>, channels: usize, frames: usize) -> Result<Self, Error> {
        if channels == 0 {
            return Err(Error::InvalidChannelCount);
        }
        let expected = channels
            .checked_mul(frames)
            .ok_or(Error::BufferLengthMismatch)?;
        if data.len() != expected {
            return Err(Error::BufferLengthMismatch);
        }
        Ok(Self {
            data,
            channels,
            frames,
        })
    }

    /// Returns the owned interleaved data, consuming the view.
    #[must_use]
    pub fn take_data(self) -> Vec<T> {
        self.data
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub(crate) const fn channels(&self) -> usize {
        self.channels
    }

    pub(crate) const fn frames(&self) -> usize {
        self.frames
    }
}

/// Namespace mirroring the buffer path the call sites import.
pub mod audioadapter_buffers {
    /// Owned interleaved buffers.
    pub mod owned {
        pub use crate::InterleavedOwned;
    }
}

/// Which frames of the input buffer are real, as opposed to zero padding,
/// and where in the output buffer writing starts.
///
/// When `partial_len` is `Some(n)`, only `n` frames starting at
/// `input_offset` are real samples; everything else is ignored (treated
/// as zeros) while the stream position still advances by the whole buffer.
/// Callers that feed a final partial block, or flush with zero blocks,
/// rely on this. `output_offset` skips that many leading output frames;
/// the returned written count excludes the skipped prefix.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Indexing {
    /// Number of frames to skip at the beginning of the input buffer
    /// before reading. Defaults to 0.
    pub input_offset: usize,
    /// Number of frames to skip at the beginning of the output buffer
    /// before writing. Defaults to 0.
    pub output_offset: usize,
    /// Number of real frames starting at `input_offset`, if partial.
    pub partial_len: Option<usize>,
}

impl Indexing {
    /// Creates indexing with zero offsets and no partial block.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            input_offset: 0,
            output_offset: 0,
            partial_len: None,
        }
    }

    /// Builder: skips `offset` leading frames of the input buffer.
    #[must_use]
    pub fn input_offset(mut self, offset: usize) -> Self {
        self.input_offset = offset;
        self
    }

    /// Builder: skips `offset` leading frames of the output buffer.
    #[must_use]
    pub fn output_offset(mut self, offset: usize) -> Self {
        self.output_offset = offset;
        self
    }

    /// Builder: marks only `len` frames from `input_offset` as real.
    #[must_use]
    pub fn partial_len(mut self, len: usize) -> Self {
        self.partial_len = Some(len);
        self
    }
}

/// Synchronous chunking mode for [`Fft`]. Only the mode fastconv uses is
/// provided: both the input and the output chunk sizes are fixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedSync {
    /// Input and output sizes are both fixed.
    Both,
}

/// Asynchronous chunking mode for [`Async`]. Only the mode fastconv uses
/// is provided: the input size is fixed, the output size varies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedAsync {
    /// Input size is fixed, output size varies.
    Input,
}

/// Parameters for the windowed-sinc engine used by [`Async::new_sinc`].
///
/// The engine precomputes a polyphase Kaiser-windowed sinc table
/// (256 phases), so `oversampling_factor` is retained sizing metadata
/// only. [`Self::default()`] carries `sinc_len = 256` total taps
/// (128 per side).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SincInterpolationParameters {
    /// Total kernel length in taps (both sides). Must be at least 2.
    pub sinc_len: usize,
    /// Optional explicit cutoff relative to the automatic anti-aliasing
    /// cutoff. `None` (the default) picks `min(1, ratio / max_rel_ratio)`.
    pub f_cutoff: Option<f32>,
    /// Sizing metadata kept for parity with the replaced engine's default
    /// parameters; the polyphase phase count is fixed by the engine.
    pub oversampling_factor: usize,
}

impl Default for SincInterpolationParameters {
    fn default() -> Self {
        Self {
            sinc_len: 256,
            f_cutoff: None,
            oversampling_factor: 128,
        }
    }
}

/// Streaming resampler interface shared by [`Fft`] and [`Async`].
pub trait Resampler<T: Sample> {
    /// Processes one input buffer into the output buffer.
    ///
    /// Returns `(input_frames_consumed, output_frames_written)`. The
    /// consumed count is the input buffer's frame count (partial padding
    /// advances the stream position with zeros); the written count never
    /// exceeds the output buffer's frame count and may vary between calls.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ChannelMismatch`] if either buffer's channel count
    /// differs from the resampler's channel count.
    fn process_into_buffer(
        &mut self,
        input: &InterleavedOwned<T>,
        output: &mut InterleavedOwned<T>,
        indexing: Option<&Indexing>,
    ) -> Result<(usize, usize), Error>;

    /// Frames the resampler expects per input buffer.
    fn input_frames_next(&self) -> usize;

    /// Maximum frames the resampler writes per call; this is the size
    /// callers must allocate for the output buffer.
    fn output_frames_next(&self) -> usize;

    /// Upper bound on frames written per call.
    fn output_frames_max(&self) -> usize;

    /// Leading emitted frames that are startup garbage and must be skipped
    /// by the caller. The first valid output frame follows them.
    fn output_delay(&self) -> usize;
}

/// Synchronous FFT resampler with fixed input and output chunk sizes.
///
/// Implemented as an overlap-add FFT (WOLA) stage; see the crate docs.
/// For rate pairs with no smooth segment sizes it transparently uses the
/// windowed-sinc engine with equivalent lag semantics (delay 0).
pub struct Fft<T> {
    engine: FftEngine<T>,
    chunk_in: usize,
    chunk_out_next: usize,
    out_max: usize,
    delay: usize,
}

enum FftEngine<T> {
    Wola(Box<fft::WolaEngine<T>>),
    Sinc(Box<sinc::SincEngine<T>>),
}

impl<T: Sample> Fft<T> {
    /// Creates an FFT resampler for `sample_rate_input` →
    /// `sample_rate_output` with the requested input `chunk_size`.
    ///
    /// The actual input chunk is the WOLA hop size (or the requested chunk
    /// for the sinc fallback); read it back with
    /// [`Resampler::input_frames_next`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSampleRate`], [`Error::InvalidChannelCount`]
    /// or [`Error::InvalidChunkSize`] on zero-valued arguments (channel
    /// counts above 64 are also rejected).
    #[allow(
        clippy::cast_precision_loss,
        reason = "Audio sample rates are far below 2^53, where the f64 ratio conversion is exact for every practical rate pair"
    )]
    pub fn new(
        sample_rate_input: usize,
        sample_rate_output: usize,
        chunk_size: usize,
        nbr_channels: usize,
        fixed: FixedSync,
    ) -> Result<Self, Error> {
        let FixedSync::Both = fixed;
        if sample_rate_input == 0 || sample_rate_output == 0 {
            return Err(Error::InvalidSampleRate);
        }
        if nbr_channels == 0 || nbr_channels > MAX_CHANNELS {
            return Err(Error::InvalidChannelCount);
        }
        if chunk_size == 0 {
            return Err(Error::InvalidChunkSize);
        }
        let from = u64::try_from(sample_rate_input).map_err(|_| Error::InvalidSampleRate)?;
        let to = u64::try_from(sample_rate_output).map_err(|_| Error::InvalidSampleRate)?;
        if let Some((n_len, m_len)) = fft::choose_sizes(from, to, chunk_size) {
            let hop_in = n_len / 2;
            let hop_out = m_len / 2;
            let engine = fft::WolaEngine::new(nbr_channels, n_len, m_len)?;
            Ok(Self {
                engine: FftEngine::Wola(Box::new(engine)),
                chunk_in: hop_in,
                chunk_out_next: hop_out,
                out_max: hop_out,
                delay: hop_out,
            })
        } else {
            // No smooth (N, M) pair exists for these rates (some prime
            // factor above 31 divides every candidate segment length),
            // so fall back to the windowed-sinc engine. It shares the
            // absolute-position, lagged-emission semantics, hence the
            // caller-visible behaviour is unchanged apart from delay 0.
            let ratio = to as f64 / from as f64;
            let params = SincInterpolationParameters::default();
            let engine = sinc::SincEngine::new(ratio, 1.0, &params, chunk_size, nbr_channels)?;
            let chunk_out = output_frames_for(chunk_size, ratio, 2)?;
            Ok(Self {
                engine: FftEngine::Sinc(Box::new(engine)),
                chunk_in: chunk_size,
                chunk_out_next: chunk_out,
                out_max: chunk_out,
                delay: 0,
            })
        }
    }

    /// Upper bound on the bytes this resampler retains at peak for the given
    /// parameters, computed without allocating so a caller can reject a
    /// configuration before construction.
    ///
    /// # Errors
    ///
    /// Same zero/extreme-ratio validation as [`Self::new`].
    #[allow(
        clippy::cast_precision_loss,
        reason = "Audio sample rates are far below 2^53, where the f64 ratio conversion is exact for every practical rate pair"
    )]
    pub fn peak_bytes(
        sample_rate_input: usize,
        sample_rate_output: usize,
        chunk_size: usize,
        nbr_channels: usize,
    ) -> Result<usize, Error> {
        if sample_rate_input == 0 || sample_rate_output == 0 {
            return Err(Error::InvalidSampleRate);
        }
        if nbr_channels == 0 || nbr_channels > MAX_CHANNELS {
            return Err(Error::InvalidChannelCount);
        }
        if chunk_size == 0 {
            return Err(Error::InvalidChunkSize);
        }
        let from = u64::try_from(sample_rate_input).map_err(|_| Error::InvalidSampleRate)?;
        let to = u64::try_from(sample_rate_output).map_err(|_| Error::InvalidSampleRate)?;
        if let Some((n_len, m_len)) = fft::choose_sizes(from, to, chunk_size) {
            Ok(fft::wola_peak_bytes::<T>(n_len, m_len, nbr_channels))
        } else {
            let ratio = to as f64 / from as f64;
            let params = SincInterpolationParameters::default();
            let (_, radius) = sinc::kernel_layout(ratio, 1.0, &params)?;
            // Match `new`'s rejection so the preflight never succeeds where
            // construction would fail.
            let _ = output_frames_for(chunk_size, ratio, 2)?;
            Ok(sinc::peak_bytes::<T>(radius, chunk_size, nbr_channels))
        }
    }

    /// Input frames of zero padding the engine may still need at end of
    /// stream to push its kernel tail out. Callers use it to bound a drain
    /// loop instead of guessing.
    #[must_use]
    pub fn tail_input_frames(&self) -> usize {
        match &self.engine {
            FftEngine::Wola(engine) => engine.tail_input_frames(),
            FftEngine::Sinc(engine) => engine.tail_input_frames(),
        }
    }

    /// Retained bytes of engine state and plans, for caller memory
    /// admission alongside the staging buffers.
    #[must_use]
    pub fn working_set_bytes(&self) -> usize {
        match &self.engine {
            FftEngine::Wola(engine) => engine.working_set_bytes(),
            FftEngine::Sinc(engine) => engine.working_set_bytes(),
        }
    }
}

impl<T: Sample> Resampler<T> for Fft<T> {
    fn process_into_buffer(
        &mut self,
        input: &InterleavedOwned<T>,
        output: &mut InterleavedOwned<T>,
        indexing: Option<&Indexing>,
    ) -> Result<(usize, usize), Error> {
        match &mut self.engine {
            FftEngine::Wola(engine) => engine.process(input, output, indexing),
            FftEngine::Sinc(engine) => engine.process(input, output, indexing),
        }
    }

    fn input_frames_next(&self) -> usize {
        self.chunk_in
    }

    fn output_frames_next(&self) -> usize {
        self.chunk_out_next
    }

    fn output_frames_max(&self) -> usize {
        self.out_max
    }

    fn output_delay(&self) -> usize {
        self.delay
    }
}

/// Asynchronous windowed-sinc resampler with a fixed input chunk size.
///
/// Output frame `j` samples the input at absolute position `j / ratio`,
/// computed from an absolute counter (no per-chunk fractional drift).
/// Emission lags one kernel radius behind the consumed input, so the
/// first emitted frame is already valid `j = 0` and [`Resampler::output_delay`]
/// is 0. The sinc length follows [`SincInterpolationParameters::sinc_len`]
/// (256 taps by default, 128 per side); the kernel support in input frames
/// is `(sinc_len / 2) / cutoff` with `cutoff = min(1, ratio / max_rel_ratio)`
/// (scaled by an explicit `f_cutoff` when present).
pub struct Async<T> {
    engine: sinc::SincEngine<T>,
    chunk_in: usize,
    out_max: usize,
}

impl<T: Sample> Async<T> {
    /// Creates a sinc resampler with the given `resample_ratio`
    /// (output frames per input frame), `max_resample_ratio_relative`
    /// (the ratio the anti-aliasing cutoff is scaled against, 1.0 at the
    /// call sites), sinc `parameters`, input `chunk_size` and channel count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRatio`] or [`Error::InvalidMaxRatio`] for
    /// non-finite or non-positive ratios, [`Error::InvalidChunkSize`] or
    /// [`Error::InvalidChannelCount`] for zero sizes (channel counts
    /// above 64 are also rejected), and
    /// [`Error::InvalidSincLength`] / [`Error::InvalidCutoff`] for invalid
    /// sinc parameters.
    pub fn new_sinc(
        resample_ratio: f64,
        max_resample_ratio_relative: f64,
        parameters: &SincInterpolationParameters,
        chunk_size: usize,
        nbr_channels: usize,
        fixed: FixedAsync,
    ) -> Result<Self, Error> {
        let FixedAsync::Input = fixed;
        if !resample_ratio.is_finite() || resample_ratio <= 0.0 {
            return Err(Error::InvalidRatio);
        }
        if !max_resample_ratio_relative.is_finite() || max_resample_ratio_relative <= 0.0 {
            return Err(Error::InvalidMaxRatio);
        }
        if chunk_size == 0 {
            return Err(Error::InvalidChunkSize);
        }
        if nbr_channels == 0 || nbr_channels > MAX_CHANNELS {
            return Err(Error::InvalidChannelCount);
        }
        let engine = sinc::SincEngine::new(
            resample_ratio,
            max_resample_ratio_relative,
            parameters,
            chunk_size,
            nbr_channels,
        )?;
        let out_max = output_frames_for(chunk_size, resample_ratio, 2)?;
        Ok(Self {
            engine,
            chunk_in: chunk_size,
            out_max,
        })
    }
}

impl<T: Sample> Async<T> {
    /// Upper bound on the bytes this resampler retains at peak for the given
    /// parameters, computed without allocating so a caller can reject a
    /// configuration before construction.
    ///
    /// # Errors
    ///
    /// Same ratio/sinc validation as [`Self::new_sinc`].
    pub fn peak_bytes(
        resample_ratio: f64,
        max_resample_ratio_relative: f64,
        parameters: &SincInterpolationParameters,
        chunk_size: usize,
        nbr_channels: usize,
    ) -> Result<usize, Error> {
        if chunk_size == 0 {
            return Err(Error::InvalidChunkSize);
        }
        if nbr_channels == 0 || nbr_channels > MAX_CHANNELS {
            return Err(Error::InvalidChannelCount);
        }
        let (_, radius) =
            sinc::kernel_layout(resample_ratio, max_resample_ratio_relative, parameters)?;
        // Match `new_sinc`'s rejection so the preflight never succeeds where
        // construction would fail.
        let _ = output_frames_for(chunk_size, resample_ratio, 2)?;
        Ok(sinc::peak_bytes::<T>(radius, chunk_size, nbr_channels))
    }

    /// Retained bytes of engine state and tables at peak, for caller memory
    /// admission alongside the staging buffers.
    #[must_use]
    pub fn working_set_bytes(&self) -> usize {
        self.engine.working_set_bytes()
    }
}

impl<T: Sample> Resampler<T> for Async<T> {
    fn process_into_buffer(
        &mut self,
        input: &InterleavedOwned<T>,
        output: &mut InterleavedOwned<T>,
        indexing: Option<&Indexing>,
    ) -> Result<(usize, usize), Error> {
        self.engine.process(input, output, indexing)
    }

    fn input_frames_next(&self) -> usize {
        self.chunk_in
    }

    fn output_frames_next(&self) -> usize {
        self.out_max
    }

    fn output_frames_max(&self) -> usize {
        self.out_max
    }

    fn output_delay(&self) -> usize {
        0
    }
}

/// Upper bound on the output frames one input chunk may produce. Real call
/// sites stay far below it (a 4096-frame chunk at the widest supported ratio
/// is ~65k frames); the cap keeps caller-side output buffers and per-call
/// work bounded for crafted rate pairs.
pub(crate) const MAX_OUTPUT_FRAMES_PER_CHUNK: usize = 1 << 18;

/// `ceil(chunk * ratio) + slack`, or [`Error::OutputTooLarge`] when the block
/// would exceed [`MAX_OUTPUT_FRAMES_PER_CHUNK`].
#[allow(
    clippy::cast_precision_loss,
    reason = "Chunk sizes and ratios at the call sites keep the product far below 2^53, where f64 integers are exact"
)]
fn output_frames_for(chunk: usize, ratio: f64, slack: usize) -> Result<usize, Error> {
    let value = (chunk as f64 * ratio).ceil();
    if !value.is_finite() || value > MAX_OUTPUT_FRAMES_PER_CHUNK as f64 {
        return Err(Error::OutputTooLarge);
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The value is a checked non-negative ceil within the output cap, so it fits usize exactly"
    )]
    let frames = value as usize;
    let frames = frames.saturating_add(slack);
    if frames > MAX_OUTPUT_FRAMES_PER_CHUNK {
        return Err(Error::OutputTooLarge);
    }
    Ok(frames)
}

/// Modified Bessel function I0 via its power series; accurate for the
/// Kaiser beta range used here (beta <= 16).
pub(crate) fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..=64_u32 {
        let k_f64 = f64::from(k);
        term *= quarter / (k_f64 * k_f64);
        sum += term;
        if term <= sum * 1e-16 {
            break;
        }
    }
    sum
}

/// Kaiser window value at normalized position `t` in `[-1, 1]`, given the
/// precomputed `i0(beta)` denominator.
pub(crate) fn kaiser_at(t: f64, beta: f64, i0_beta: f64) -> f64 {
    let inside = (1.0 - t * t).max(0.0).sqrt() * beta;
    bessel_i0(inside) / i0_beta
}

/// Kaiser window of length `len` for peak sidelobe attenuation set by `beta`.
#[allow(
    clippy::cast_precision_loss,
    reason = "Lengths are segment sizes in the low thousands, exactly representable in f64"
)]
pub(crate) fn kaiser_window(len: usize, beta: f64) -> Result<Vec<f64>, Error> {
    let i0_beta = bessel_i0(beta);
    let half = (len as f64 - 1.0) / 2.0;
    let scale = len as f64 / 2.0;
    let mut window = Vec::new();
    window
        .try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed)?;
    for i in 0..len {
        window.push(kaiser_at((i as f64 - half) / scale, beta, i0_beta));
    }
    Ok(window)
}

/// Appends one consumed input buffer to an engine's retained history:
/// the real interval `[offset, offset + partial)` (clamped to the buffer)
/// is copied, every other frame is appended as zeros, exactly matching
/// the "rest ignored" indexing semantics.
pub(crate) fn append_input_frames<T: Sample>(
    history: &mut Vec<T>,
    data: &[T],
    channels: usize,
    frames: usize,
    offset: usize,
    partial: usize,
) -> Result<(), Error> {
    let samples = frames
        .checked_mul(channels)
        .ok_or(Error::BufferLengthMismatch)?;
    let first = offset.min(frames);
    let past_last = offset.saturating_add(partial).min(frames).max(first);
    let live_start = first
        .checked_mul(channels)
        .ok_or(Error::BufferLengthMismatch)?
        .min(data.len());
    let live_end = past_last
        .checked_mul(channels)
        .ok_or(Error::BufferLengthMismatch)?
        .min(samples)
        .min(data.len())
        .max(live_start);
    let start = history.len();
    let end = start
        .checked_add(samples)
        .ok_or(Error::BufferLengthMismatch)?;
    history
        .try_reserve_exact(samples)
        .map_err(|_| Error::AllocationFailed)?;
    history.resize(end, T::default());
    history[start + live_start..start + live_end].copy_from_slice(&data[live_start..live_end]);
    Ok(())
}

/// Dead-prefix threshold before retained history is physically compacted.
/// The prefix stays allocated until then, so memory bounds include it.
pub(crate) const COMPACT_AFTER_ELEMENTS: usize = 1 << 16;

/// Drops `frames` leading frames from retained interleaved history,
/// advancing its absolute start position. Dropping advances a base
/// offset into the retained buffer; the dead prefix is physically
/// removed only once it passes a threshold, so pruning stays amortised
/// instead of memmoving the whole retained window on every call.
/// Logical frame `f` (0-based from `hist_start`) lives at physical
/// element `hist_base + f * channels`.
pub(crate) fn prune_history<T: Sample>(
    history: &mut Vec<T>,
    hist_base: &mut usize,
    hist_start: &mut i64,
    channels: usize,
    keep_from: i64,
) {
    if keep_from <= *hist_start {
        return;
    }
    let drop_frames = i64_to_usize(keep_from.saturating_sub(*hist_start));
    let drop_samples = drop_frames.saturating_mul(channels);
    if drop_samples == 0 {
        return;
    }
    *hist_base = hist_base.saturating_add(drop_samples);
    *hist_start = keep_from;
    if *hist_base >= COMPACT_AFTER_ELEMENTS {
        let count = (*hist_base).min(history.len());
        if count > 0 {
            history.drain(..count);
            *hist_base = hist_base.saturating_sub(count);
        }
        if history.is_empty() {
            *hist_base = 0;
        }
    }
}

/// Converts a small non-negative counter delta to `usize`, saturating.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "Counters are frame counts bounded by stream lengths held in memory, far below usize::MAX on every supported target"
)]
pub(crate) fn i64_to_usize(value: i64) -> usize {
    if value <= 0 {
        0
    } else if value >= i64::try_from(usize::MAX).unwrap_or(i64::MAX) {
        usize::MAX
    } else {
        value as usize
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]

    use super::{
        Async, Error, Fft, FixedAsync, FixedSync, Indexing, InterleavedOwned, Resampler,
        SincInterpolationParameters,
    };

    type Buffer = InterleavedOwned<f32>;

    fn owned(samples: Vec<f32>, channels: usize, frames: usize) -> Buffer {
        InterleavedOwned::new_from(samples, channels, frames).expect("buffer")
    }

    /// Whole-track driver mirroring the pipeline call sites: feed fixed
    /// input blocks (final one partial), then zero-flush until the delay
    /// plus the exact expected frame count has been produced, and trim.
    fn resample_fft(
        input: &[f32],
        channels: usize,
        from: usize,
        to: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        let mut resampler =
            Fft::<f32>::new(from, to, 1024, channels, FixedSync::Both).expect("fft");
        let chunk_in = resampler.input_frames_next();
        let chunk_out = resampler.output_frames_next().max(1);
        let delay = resampler.output_delay();
        let total_in = input.len() / channels;
        let expected = total_in * to / from;
        let needed = expected + delay;
        let mut in_storage = vec![0.0_f32; chunk_in * channels];
        let mut out_storage = vec![0.0_f32; chunk_out * channels];
        let mut raw: Vec<f32> = Vec::new();
        let mut consumed = 0_usize;
        let mut produced = 0_usize;
        let max_calls = total_in.div_ceil(chunk_in.max(1)) + needed.div_ceil(chunk_out) + 8;
        for _ in 0..max_calls {
            if produced >= needed {
                break;
            }
            let take = chunk_in.min(total_in.saturating_sub(consumed));
            in_storage.fill(0.0);
            let start = consumed * channels;
            let live = take * channels;
            in_storage[..live].copy_from_slice(&input[start..start + live]);
            let in_view = owned(std::mem::take(&mut in_storage), channels, chunk_in);
            let mut out_view = owned(std::mem::take(&mut out_storage), channels, chunk_out);
            let indexing = Indexing::new().partial_len(take);
            let (_, written) = resampler
                .process_into_buffer(&in_view, &mut out_view, Some(&indexing))
                .expect("process");
            in_storage = in_view.take_data();
            out_storage = out_view.take_data();
            let usable = written * channels;
            raw.extend_from_slice(&out_storage[..usable]);
            consumed += take;
            produced += written;
        }
        assert!(produced >= needed, "produced {produced} < needed {needed}");
        let start = delay * channels;
        let end = start + expected * channels;
        (raw[start..end].to_vec(), delay, chunk_in, chunk_out)
    }

    /// Engine-level driver feeding arbitrary view sizes, collecting the raw
    /// emitted stream (including any delay) up to `target` frames total.
    fn collect_fft_raw(
        input: &[f32],
        channels: usize,
        from: usize,
        to: usize,
        view_frames: usize,
        target: usize,
    ) -> Vec<f32> {
        let mut resampler =
            Fft::<f32>::new(from, to, 1024, channels, FixedSync::Both).expect("fft");
        let out_capacity = resampler.output_frames_next().max(1);
        let mut raw: Vec<f32> = Vec::new();
        let mut consumed = 0_usize;
        let total = input.len() / channels;
        let mut guard = 0_usize;
        while raw.len() / channels < target {
            guard += 1;
            assert!(guard < 100_000, "no progress");
            let take = view_frames.min(total.saturating_sub(consumed));
            let mut storage = vec![0.0_f32; view_frames * channels];
            let start = consumed * channels;
            storage[..take * channels].copy_from_slice(&input[start..start + take * channels]);
            let in_view = owned(storage, channels, view_frames);
            let mut out_view = owned(
                vec![0.0_f32; out_capacity * channels],
                channels,
                out_capacity,
            );
            let indexing = Indexing::new().partial_len(take);
            let (_, written) = resampler
                .process_into_buffer(&in_view, &mut out_view, Some(&indexing))
                .expect("process");
            let data = out_view.take_data();
            raw.extend_from_slice(&data[..written * channels]);
            consumed += take;
        }
        raw.truncate(target * channels);
        raw
    }

    fn resample_async(input: &[f32], channels: usize, ratio: f64) -> Vec<f32> {
        let params = SincInterpolationParameters::default();
        let mut resampler =
            Async::<f32>::new_sinc(ratio, 1.0, &params, 4096, channels, FixedAsync::Input)
                .expect("async");
        let chunk_in = resampler.input_frames_next();
        let out_max = resampler.output_frames_max();
        let delay = resampler.output_delay();
        let total_in = input.len() / channels;
        let expected = (total_in as f64 * ratio).round() as usize;
        let mut raw: Vec<f32> = Vec::new();
        let mut consumed = 0_usize;
        // Feed all real blocks, then zero-flush like the filters caller does.
        let mut calls = 0_usize;
        loop {
            calls += 1;
            assert!(calls < 10_000, "no progress");
            let exhausted = consumed >= total_in;
            if exhausted && raw.len() / channels >= delay + expected {
                break;
            }
            let take = chunk_in.min(total_in.saturating_sub(consumed));
            let mut storage = vec![0.0_f32; chunk_in * channels];
            let start = consumed * channels;
            storage[..take * channels].copy_from_slice(&input[start..start + take * channels]);
            let in_view = owned(storage, channels, chunk_in);
            let mut out_view = owned(vec![0.0_f32; out_max * channels], channels, out_max);
            let indexing = Indexing {
                partial_len: Some(take),
                ..Indexing::default()
            };
            let (_, written) = resampler
                .process_into_buffer(&in_view, &mut out_view, Some(&indexing))
                .expect("process");
            let data = out_view.take_data();
            raw.extend_from_slice(&data[..written * channels]);
            consumed += take;
        }
        raw[delay * channels..(delay + expected) * channels].to_vec()
    }

    fn collect_async_raw(
        input: &[f32],
        channels: usize,
        ratio: f64,
        view_frames: usize,
        target: usize,
    ) -> Vec<f32> {
        let params = SincInterpolationParameters::default();
        let mut resampler =
            Async::<f32>::new_sinc(ratio, 1.0, &params, 4096, channels, FixedAsync::Input)
                .expect("async");
        let out_max = resampler.output_frames_max();
        let mut raw: Vec<f32> = Vec::new();
        let mut consumed = 0_usize;
        let total = input.len() / channels;
        let mut guard = 0_usize;
        while raw.len() / channels < target {
            guard += 1;
            assert!(guard < 100_000, "no progress");
            let take = view_frames.min(total.saturating_sub(consumed));
            let mut storage = vec![0.0_f32; view_frames * channels];
            let start = consumed * channels;
            storage[..take * channels].copy_from_slice(&input[start..start + take * channels]);
            let in_view = owned(storage, channels, view_frames);
            let mut out_view = owned(vec![0.0_f32; out_max * channels], channels, out_max);
            let indexing = Indexing::new().partial_len(take);
            let (_, written) = resampler
                .process_into_buffer(&in_view, &mut out_view, Some(&indexing))
                .expect("process");
            let data = out_view.take_data();
            raw.extend_from_slice(&data[..written * channels]);
            consumed += take;
        }
        raw.truncate(target * channels);
        raw
    }

    fn sine(frames: usize, freq: f64, rate: f64) -> Vec<f32> {
        (0..frames)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin() as f32)
            .collect()
    }

    fn snr_db(actual: &[f32], expected: impl Fn(usize) -> f64) -> f64 {
        let mut err = 0.0_f64;
        let mut sig = 0.0_f64;
        for (i, &sample) in actual.iter().enumerate() {
            let want = expected(i);
            err += (f64::from(sample) - want).powi(2);
            sig += want * want;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    fn rms(samples: &[f32]) -> f64 {
        let sum: f64 = samples.iter().map(|&s| f64::from(s).powi(2)).sum();
        (sum / samples.len().max(1) as f64).sqrt()
    }

    #[test]
    fn fft_dc_gain_is_exact_interior() {
        for (from, to) in [
            (44_100_usize, 48_000_usize),
            (48_000, 44_100),
            (48_000, 96_000),
        ] {
            let input = vec![0.75_f32; 16_384];
            let (out, _, _, _) = resample_fft(&input, 1, from, to);
            let mid = &out[out.len() / 4..out.len() / 2];
            let mean: f64 = mid.iter().map(|&s| f64::from(s)).sum::<f64>() / mid.len() as f64;
            assert!((mean - 0.75).abs() < 1e-3, "dc {from}->{to}: mean {mean}");
        }
    }

    #[test]
    fn fft_sine_snr_both_directions() {
        let frames = 48_000_usize;
        for (from, to) in [(44_100_usize, 48_000_usize), (48_000_usize, 44_100)] {
            let input = sine(frames, 1_000.0, from as f64);
            let (out, _, _, _) = resample_fft(&input, 1, from, to);
            assert_eq!(out.len(), frames * to / from);
            let start = out.len() / 4;
            let slice = &out[start..out.len() / 2];
            let snr = snr_db(slice, |i| {
                (2.0 * std::f64::consts::PI * 1_000.0 * (start + i) as f64 / to as f64).sin()
            });
            assert!(snr >= 60.0, "snr {from}->{to}: {snr:.1} dB");
        }
    }

    #[test]
    fn fft_downsample_antialiases() {
        let input = sine(48_000, 20_000.0, 48_000.0);
        let (out, _, _, _) = resample_fft(&input, 1, 48_000, 24_000);
        let mid = &out[out.len() / 4..out.len() / 2];
        let attenuation = rms(mid) / (f64::sqrt(0.5));
        assert!(
            attenuation < 0.01,
            "20 kHz at 48k->24k only attenuated to {attenuation}"
        );
    }

    #[test]
    fn fft_impulse_peaks_at_origin_after_delay_trim() {
        let mut input = vec![0.0_f32; 4_000];
        input[0] = 1.0;
        let (out, delay, _, _) = resample_fft(&input, 1, 48_000, 96_000);
        assert_eq!(out.len(), 8_000);
        assert!(delay > 0);
        let peak = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map_or(usize::MAX, |(i, _)| i);
        assert!(peak < 64, "peak at {peak}");
    }

    #[test]
    fn fft_empty_and_single_frame() {
        let (out, _, _, _) = resample_fft(&[], 2, 44_100, 48_000);
        assert_eq!(out, Vec::<f32>::new());
        let (out, _, _, _) = resample_fft(&[0.5, -0.25], 2, 44_100, 48_000);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn fft_chunk_independence_is_bit_exact() {
        let channels = 2_usize;
        let frames = 5_000_usize;
        let input: Vec<f32> = (0..frames * channels)
            .map(|i| ((i % 997) as f32) / 997.0 - 0.5)
            .collect();
        let whole = collect_fft_raw(&input, channels, 44_100, 48_000, 1_024, 6_000);
        let odd = collect_fft_raw(&input, channels, 44_100, 48_000, 137, 6_000);
        assert_eq!(whole, odd);
        let tiny = collect_fft_raw(&input, channels, 44_100, 48_000, 1, 6_000);
        assert_eq!(whole, tiny);
    }

    #[test]
    fn fft_exotic_rates_fall_back_to_sinc() {
        // 99991 is prime and coprime with 48000, so no smooth segment pair
        // exists; the sinc fallback must still produce exact counts.
        let input = sine(20_000, 300.0, 99_991.0);
        let (out, delay, _, _) = resample_fft(&input, 1, 99_991, 48_000);
        assert_eq!(delay, 0);
        assert_eq!(out.len(), 20_000 * 48_000 / 99_991);
        let mid = &out[out.len() / 4..out.len() / 2];
        let mean_sq = rms(mid);
        assert!(mean_sq > 0.5 && mean_sq < 0.85, "rms {mean_sq}");
    }

    #[test]
    fn sinc_fallback_is_chunk_independent_and_accurate() {
        let input = sine(20_000, 300.0, 99_991.0);
        let whole = collect_fft_raw(&input, 1, 99_991, 48_000, 1_024, 6_000);
        let odd = collect_fft_raw(&input, 1, 99_991, 48_000, 137, 6_000);
        let first = whole
            .iter()
            .zip(odd.iter())
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert!(
            first.is_none(),
            "first mismatch at {first:?}: {first:?} -> {:?} vs {:?}",
            first.map(|i| whole[i]),
            first.map(|i| odd[i])
        );
        let start = whole.len() / 4;
        let slice = &whole[start..whole.len() / 2];
        let snr = snr_db(slice, |i| {
            (2.0 * std::f64::consts::PI * 300.0 * (start + i) as f64 / 48_000.0).sin()
        });
        assert!(snr >= 60.0, "fallback snr {snr:.1} dB");
    }

    #[test]
    fn async_dc_and_sine_and_antialias() {
        let dc = vec![0.5_f32; 16_384];
        let out = resample_async(&dc, 1, 48000.0 / 44100.0);
        let mid = &out[out.len() / 4..out.len() / 2];
        let mean: f64 = mid.iter().map(|&s| f64::from(s)).sum::<f64>() / mid.len() as f64;
        assert!((mean - 0.5).abs() < 1e-4, "async dc {mean}");

        let input = sine(48_000, 1_000.0, 44_100.0);
        let out = resample_async(&input, 1, 48_000.0 / 44_100.0);
        let start = out.len() / 4;
        let slice = &out[start..out.len() / 2];
        let snr = snr_db(slice, |i| {
            (2.0 * std::f64::consts::PI * 1_000.0 * (start + i) as f64 / 48_000.0).sin()
        });
        assert!(snr >= 60.0, "async snr {snr:.1} dB");

        let input = sine(48_000, 20_000.0, 48_000.0);
        let out = resample_async(&input, 1, 0.5);
        let mid = &out[out.len() / 4..out.len() / 2];
        assert!(rms(mid) < 0.01 * f64::sqrt(0.5), "async antialias");
    }

    #[test]
    fn async_impulse_chunk_independence_and_empty() {
        let mut input = vec![0.0_f32; 4_000];
        input[0] = 1.0;
        let out = resample_async(&input, 1, 2.0);
        let peak = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map_or(usize::MAX, |(i, _)| i);
        assert!(peak < 4, "async impulse peak at {peak}");

        assert_eq!(resample_async(&[], 1, 0.5), Vec::<f32>::new());
        assert_eq!(resample_async(&[0.25], 1, 2.0).len(), 2);

        let signal: Vec<f32> = (0..9_000_usize)
            .map(|i| ((i % 331) as f32) / 331.0 - 0.5)
            .collect();
        let whole = collect_async_raw(&signal, 1, 48000.0 / 44100.0, 4_096, 10_000);
        let odd = collect_async_raw(&signal, 1, 48000.0 / 44100.0, 137, 10_000);
        assert_eq!(whole, odd);
    }

    #[test]
    fn async_matches_ratio_downscale_counts() {
        let input = sine(24_000, 440.0, 48_000.0);
        let out = resample_async(&input, 1, 0.5);
        assert!((out.len() as f64 - 12_000.0).abs() <= 2.0, "{}", out.len());
    }

    #[test]
    fn async_channels_do_not_bleed() {
        let params = SincInterpolationParameters::default();
        let frames = 4_096_usize;
        let channels = 2_usize;
        let mut input = vec![0.0_f32; frames * channels];
        for frame in 0..frames {
            input[frame * channels] = ((frame % 101) as f32) / 101.0 - 0.5;
        }
        let mut resampler =
            Async::<f32>::new_sinc(1.0, 1.0, &params, frames, channels, FixedAsync::Input)
                .expect("async");
        let out_max = resampler.output_frames_max();
        let in_view = owned(input, channels, frames);
        let mut out_view = owned(vec![0.0_f32; out_max * channels], channels, out_max);
        let (_, written) = resampler
            .process_into_buffer(&in_view, &mut out_view, None)
            .expect("process");
        assert!(written > 0);
        let data = out_view.take_data();
        let other = data[..written * channels]
            .iter()
            .skip(1)
            .step_by(channels)
            .map(|sample| sample.abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(other, 0.0, "silent channel leaked {other}");
    }

    #[test]
    fn async_chunk_independence_across_non_integer_radii() {
        let signal: Vec<f32> = (0..12_000_usize)
            .map(|i| ((i % 509) as f32) / 509.0 - 0.5)
            .collect();
        for ratio in [
            48_000.0 / 44_100.0,
            44_100.0 / 48_000.0,
            0.886,
            1.37,
            0.5,
            2.0,
        ] {
            let whole = collect_async_raw(&signal, 1, ratio, 4_096, 5_000);
            let odd = collect_async_raw(&signal, 1, ratio, 137, 5_000);
            assert_eq!(whole, odd, "ratio {ratio}");
        }
    }

    #[test]
    fn direct_kernel_path_is_chunk_independent() {
        // ratio 0.01 makes the kernel radius 12 800 frames, above the
        // polyphase table limit, so the direct per-output evaluator runs.
        let signal: Vec<f32> = (0..20_000_usize)
            .map(|i| ((i % 331) as f32) / 331.0 - 0.5)
            .collect();
        let whole = collect_async_raw(&signal, 1, 0.01, 4_096, 100);
        let odd = collect_async_raw(&signal, 1, 0.01, 137, 100);
        assert_eq!(whole, odd);
    }

    #[test]
    fn indexing_offsets_shift_buffers() {
        let params = SincInterpolationParameters::default();
        let signal: Vec<f32> = sine(512, 440.0, 48_000.0);
        // Plain run: one 512-frame view, no indexing.
        let mut plain =
            Async::<f32>::new_sinc(1.0, 1.0, &params, 512, 1, FixedAsync::Input).expect("async");
        let in_view = owned(signal.clone(), 1, 512);
        let mut out_plain = owned(vec![9.0_f32; 600], 1, 600);
        let (_, written_plain) = plain
            .process_into_buffer(&in_view, &mut out_plain, None)
            .expect("process");
        let plain_data = out_plain.take_data();
        // Offset run: garbage prefix below input_offset is ignored, and
        // output starts at output_offset leaving the prefix untouched.
        let mut shifted =
            Async::<f32>::new_sinc(1.0, 1.0, &params, 512, 1, FixedAsync::Input).expect("async");
        let mut padded = vec![7.0_f32; 16];
        padded.extend_from_slice(&signal);
        let in_view = owned(padded, 1, 528);
        let mut out_shifted = owned(vec![9.0_f32; 600], 1, 600);
        let indexing = Indexing::new()
            .input_offset(16)
            .partial_len(512)
            .output_offset(3);
        let (_, written_shifted) = shifted
            .process_into_buffer(&in_view, &mut out_shifted, Some(&indexing))
            .expect("process");
        let shifted_data = out_shifted.take_data();
        // The 16 ignored frames occupy stream positions 0..16 as zeros, so
        // the shifted stream lags the plain one by exactly 16 frames.
        assert_eq!(written_plain + 16, written_shifted);
        assert_eq!(&shifted_data[..3], &[9.0_f32; 3][..]);
        assert_eq!(
            &shifted_data[3 + 16..3 + 16 + written_plain],
            &plain_data[..written_plain]
        );
    }

    #[test]
    fn invalid_arguments_error_not_panic() {
        assert_eq!(
            Fft::<f32>::new(0, 48_000, 1024, 2, FixedSync::Both).err(),
            Some(Error::InvalidSampleRate)
        );
        assert_eq!(
            Fft::<f32>::new(48_000, 0, 1024, 2, FixedSync::Both).err(),
            Some(Error::InvalidSampleRate)
        );
        assert_eq!(
            Fft::<f32>::new(48_000, 44_100, 0, 2, FixedSync::Both).err(),
            Some(Error::InvalidChunkSize)
        );
        assert_eq!(
            Fft::<f32>::new(48_000, 44_100, 1024, 0, FixedSync::Both).err(),
            Some(Error::InvalidChannelCount)
        );
        let params = SincInterpolationParameters::default();
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                Async::<f32>::new_sinc(bad, 1.0, &params, 4096, 1, FixedAsync::Input).err(),
                Some(Error::InvalidRatio)
            );
        }
        assert_eq!(
            Async::<f32>::new_sinc(1.0, 0.0, &params, 4096, 1, FixedAsync::Input).err(),
            Some(Error::InvalidMaxRatio)
        );
        assert_eq!(
            Async::<f32>::new_sinc(1.0, 1.0, &params, 0, 1, FixedAsync::Input).err(),
            Some(Error::InvalidChunkSize)
        );
        assert_eq!(
            Async::<f32>::new_sinc(1.0, 1.0, &params, 4096, 0, FixedAsync::Input).err(),
            Some(Error::InvalidChannelCount)
        );
        assert_eq!(
            Fft::<f32>::new(48_000, 44_100, 1024, 65, FixedSync::Both).err(),
            Some(Error::InvalidChannelCount)
        );
        assert_eq!(
            Async::<f32>::new_sinc(1.0, 1.0, &params, 4096, 65, FixedAsync::Input).err(),
            Some(Error::InvalidChannelCount)
        );
        // Extreme rate pairs are rejected at construction instead of
        // sizing multi-GB history or output buffers.
        assert_eq!(
            Async::<f32>::new_sinc(1e-6, 1.0, &params, 4096, 2, FixedAsync::Input).err(),
            Some(Error::KernelTooWide)
        );
        assert_eq!(
            Async::<f32>::new_sinc(1e6, 1.0, &params, 4096, 2, FixedAsync::Input).err(),
            Some(Error::OutputTooLarge)
        );
        // Preflight sizing must reject exactly what the constructors reject.
        assert_eq!(
            Fft::<f32>::peak_bytes(1, 1_000_000, 4096, 1).err(),
            Some(Error::OutputTooLarge)
        );
        assert_eq!(
            Async::<f32>::peak_bytes(1e6, 1.0, &params, 4096, 1).err(),
            Some(Error::OutputTooLarge)
        );
        let bad_params = SincInterpolationParameters {
            sinc_len: 0,
            ..SincInterpolationParameters::default()
        };
        assert_eq!(
            Async::<f32>::new_sinc(1.0, 1.0, &bad_params, 4096, 1, FixedAsync::Input).err(),
            Some(Error::InvalidSincLength)
        );
        assert_eq!(
            InterleavedOwned::<f32>::new_from(vec![0.0; 3], 2, 2),
            Err(Error::BufferLengthMismatch)
        );
        assert_eq!(
            InterleavedOwned::<f32>::new_from(vec![0.0; 0], 0, 0),
            Err(Error::InvalidChannelCount)
        );
    }
}
