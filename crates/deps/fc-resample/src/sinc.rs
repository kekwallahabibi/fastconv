//! Windowed-sinc engine shared by [`super::Async`] and the [`super::Fft`]
//! fallback. Weights come from a precomputed polyphase table
//! (phase × tap grid, linearly interpolated between adjacent phases),
//! so per-output work is a contiguous MAC pass with no per-tap kernel
//! evaluation. Absurd radii (tiny cutoffs) fall back to direct
//! per-output windowed-sinc evaluation with a phasor recurrence.
//! Retained history is snapshotted into planar lanes once per
//! call so the tap loop runs contiguously per channel.
//!
//! Output `j` is computed from the absolute position `j / ratio` and the
//! retained history by absolute input index, so the emitted sequence is
//! identical for every chunking of the same stream. Output `j` is emitted
//! only once the whole kernel support lies inside consumed input
//! (`j / ratio + radius < in_pos`), lagging the stream by one kernel radius
//! at most one chunk behind; the caller-visible delay is therefore 0.

use std::f64::consts::PI;

use super::{
    Error, Indexing, InterleavedOwned, Sample, SincInterpolationParameters, append_input_frames,
    bessel_i0, i64_to_usize, kaiser_at, prune_history,
};

const KAISER_BETA: f64 = 9.0;
/// Phasor resync interval in taps; bounds recurrence drift.
const RESYNC_TAPS: usize = 32;
/// Kaiser window table resolution over `t` in `[0, 1]`: 2048 intervals,
/// linear interpolation. The window is smooth, so interpolation error
/// stays far below the 60 dB SNR the engine targets, while per-tap
/// evaluation drops from a Bessel series to a few arithmetic ops.
const WINDOW_TABLE_INTERVALS: usize = 2048;
/// Polyphase table phase count (oversampling). Adjacent-phase linear
/// interpolation keeps position/weight error orders below the 60 dB
/// quality gate at this resolution.
const POLYPHASE_PHASES: usize = 256;
/// Upper bound on polyphase entries (phases+1 rows × taps); the phase
/// count is halved until the table fits, bounding memory to ~8 MiB.
const POLYPHASE_MAX_ENTRIES: usize = 1_048_576;
/// Radii above this many input frames use direct per-output evaluation
/// instead of a table (tiny cutoffs would need unbounded tap grids).
const POLYPHASE_MAX_HALF: f64 = 8192.0;
/// Hard cap on the kernel radius in input frames. The radius grows like
/// `sinc_len / cutoff`, so a crafted rate pair (or an explicit tiny cutoff)
/// could otherwise demand multi-GB history and hours of per-output work.
/// 16384 frames is ~340 ms at 48 kHz, already far beyond any audio use; it
/// keeps every buffer and the tap loop finite while leaving the direct
/// per-output evaluator reachable above the polyphase table's 8192-frame
/// limit. Total work stays O(input frames * `sinc_len`) because the tap count
/// and the emission rate move in opposite directions with the ratio.
const MAX_KERNEL_RADIUS: f64 = 16_384.0;

pub(crate) struct SincEngine<T> {
    channels: usize,
    ratio: f64,
    cutoff: f64,
    /// Kernel support in input frames: `(sinc_len / 2) / cutoff`.
    radius: f64,
    /// Upper bound on retained bytes (history, planar snapshot, weights,
    /// tables); see [`peak_bytes`].
    peak_bytes: usize,
    history: Vec<T>,
    /// Physical element offset of logical frame 0 in `history` (dead
    /// prefix awaiting amortised compaction; see `prune_history`).
    hist_base: usize,
    hist_start: i64,
    in_pos: i64,
    next_j: u64,
    weights: Vec<f64>,
    /// Kaiser window samples over `t` in `[0, 1]` (table index = `t * 2048`).
    window_table: Vec<f64>,
    /// Per-call planar `f64` snapshot of the retained history, rebuilt by
    /// [`Self::process`] before emission so the tap loop below runs
    /// contiguously per channel. Lane `ch` is `planar[ch*hist_frames..]`.
    planar: Vec<f64>,
    /// Polyphase weight table, `(phases + 1) * taps` entries row-major by
    /// phase; empty when the direct fallback is active. The extra last
    /// row is phase 1.0 (== phase 0 shifted by one tap) for interpolation.
    table: Vec<f64>,
    /// Phase count of `table` (256 normally, halved for very wide kernels).
    phases: usize,
    /// Tap count per phase row (`2 * half + 1`).
    taps: usize,
    /// Kernel half-support in input frames (`ceil(radius)`), table mode.
    half: i64,
    /// Absolute input index of tap 0 for the most recently built weights.
    tap_lo: i64,
}

impl<T: Sample> SincEngine<T> {
    pub(crate) fn new(
        ratio: f64,
        max_rel_ratio: f64,
        parameters: &SincInterpolationParameters,
        chunk: usize,
        channels: usize,
    ) -> Result<Self, Error> {
        let (cutoff, radius) = kernel_layout(ratio, max_rel_ratio, parameters)?;
        let peak_bytes = peak_bytes::<T>(radius, chunk, channels);
        let i0_beta = bessel_i0(KAISER_BETA);
        #[allow(
            clippy::cast_precision_loss,
            reason = "Table indices are at most 2048, exactly representable in f64"
        )]
        let window_table: Vec<f64> = (0..=WINDOW_TABLE_INTERVALS)
            .map(|i| {
                kaiser_at(
                    i as f64 / WINDOW_TABLE_INTERVALS as f64,
                    KAISER_BETA,
                    i0_beta,
                )
            })
            .collect();
        let mut engine = Self {
            channels,
            ratio,
            cutoff,
            radius,
            peak_bytes,
            history: Vec::new(),
            hist_base: 0,
            hist_start: 0,
            in_pos: 0,
            next_j: 0,
            weights: Vec::new(),
            window_table,
            planar: Vec::new(),
            table: Vec::new(),
            phases: 0,
            taps: 0,
            half: 0,
            tap_lo: 0,
        };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "The radius is validated to be finite and at most MAX_KERNEL_RADIUS, so the cast is exact and small"
        )]
        let max_taps = (radius.ceil() as usize).saturating_mul(2).saturating_add(2);
        engine
            .weights
            .try_reserve_exact(max_taps)
            .map_err(|_| Error::AllocationFailed)?;
        engine.build_polyphase()?;
        Ok(engine)
    }

    /// Precomputes the polyphase weight table when the kernel radius is
    /// table-sized; otherwise leaves `table` empty so
    /// [`Self::build_weights`] evaluates weights directly per output.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "Tap offsets are bounded by POLYPHASE_MAX_HALF frames around the output position, exactly representable in f64"
    )]
    fn build_polyphase(&mut self) -> Result<(), Error> {
        let Some((phases, taps, half)) = table_shape(self.radius) else {
            return Ok(());
        };
        let mut table = Vec::new();
        table
            .try_reserve_exact((phases + 1).saturating_mul(taps))
            .map_err(|_| Error::AllocationFailed)?;
        for p in 0..=phases {
            let phi = p as f64 / phases as f64;
            for ti in 0..taps {
                let offset = ti as i64 - half;
                let d = offset as f64 - phi;
                let u = self.cutoff * d;
                let sinc = if u.abs() < 1e-6 {
                    let scaled = PI * u;
                    1.0 - scaled * scaled / 6.0
                } else {
                    (PI * u).sin() / (PI * u)
                };
                let window = self.window_at((d / self.radius).abs());
                table.push(self.cutoff * sinc * window);
            }
        }
        self.phases = phases;
        self.taps = taps;
        self.half = half;
        self.table = table;
        Ok(())
    }

    pub(crate) fn process(
        &mut self,
        input: &InterleavedOwned<T>,
        output: &mut InterleavedOwned<T>,
        indexing: Option<&Indexing>,
    ) -> Result<(usize, usize), Error> {
        if input.channels() != self.channels || output.channels() != self.channels {
            return Err(Error::ChannelMismatch);
        }
        let frames = input.frames();
        let (input_offset, output_offset, partial) = indexing.map_or((0, 0, frames), |indexing| {
            (
                indexing.input_offset,
                indexing.output_offset,
                indexing.partial_len.unwrap_or(frames),
            )
        });
        append_input_frames(
            &mut self.history,
            input.as_slice(),
            self.channels,
            frames,
            input_offset,
            partial,
        )?;
        self.in_pos = self
            .in_pos
            .saturating_add(i64::try_from(frames).unwrap_or(i64::MAX));
        self.rebuild_planar()?;
        let capacity = output.frames().saturating_sub(output_offset);
        let data = output.as_mut_slice();
        let mut written = 0_usize;
        while written < capacity {
            match self.try_emit(data, output_offset.saturating_add(written)) {
                Some(()) => written += 1,
                None => break,
            }
        }
        self.prune();
        Ok((frames, written))
    }

    /// Snapshots the retained interleaved history into planar lanes
    /// (`planar[ch*hist_frames + frame]`). Runs once per `process` call;
    /// the snapshot is consumed by every emitted frame of that call.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "History length is a multiple of the channel count by construction (frames are appended whole), so the division is exact"
    )]
    fn rebuild_planar(&mut self) -> Result<(), Error> {
        let retained = self.history.len().saturating_sub(self.hist_base);
        let hist_frames = retained / self.channels;
        self.planar.clear();
        self.planar
            .try_reserve_exact(hist_frames.saturating_mul(self.channels))
            .map_err(|_| Error::AllocationFailed)?;
        self.planar.resize(hist_frames * self.channels, 0.0);
        for channel in 0..self.channels {
            let lane = channel * hist_frames;
            for frame in 0..hist_frames {
                self.planar[lane + frame] =
                    self.history[self.hist_base + frame * self.channels + channel].to_f64();
            }
        }
        Ok(())
    }

    /// Input frames of zero padding that may still be needed to emit the
    /// kernel tail at end of stream.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The radius is capped at MAX_KERNEL_RADIUS, so the cast is exact and small"
    )]
    pub(crate) fn tail_input_frames(&self) -> usize {
        (self.radius.ceil() as usize)
            .saturating_mul(2)
            .saturating_add(2)
    }

    /// Retained bytes of history, planar snapshot, weights and tables at
    /// peak (an upper bound, not the current capacity).
    pub(crate) fn working_set_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Emits output `next_j` if its kernel support is fully consumed.
    /// Returns `None` when more input is needed first.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "Frame counters index memory-retained streams (far below 2^53), and tap positions interpolate between exact counters"
    )]
    fn try_emit(&mut self, data: &mut [T], written: usize) -> Option<()> {
        let x = self.next_j as f64 / self.ratio;
        if x + self.radius >= self.in_pos as f64 {
            return None;
        }
        self.build_weights(x);
        let n_lo = self.tap_lo;
        // Taps before the retained history contribute nothing (zero input);
        // skip them in one step instead of branching per tap.
        let skip = i64_to_usize(self.hist_start.saturating_sub(n_lo));
        let available_weights = &self.weights[skip.min(self.weights.len())..];
        let hist_frame = i64_to_usize(
            n_lo.saturating_add(skip as i64)
                .saturating_sub(self.hist_start),
        );
        let hist_frames = self.planar.len() / self.channels;
        // Normalise by the weights actually applied, not the full kernel: at
        // the stream edges skipped taps correspond to zero samples, and the
        // full-kernel sum would attenuate the valid output there.
        let available = available_weights
            .len()
            .min(hist_frames.saturating_sub(hist_frame));
        let weights = &available_weights[..available];
        let normalizer: f64 = weights.iter().sum();
        let base = written * self.channels;
        for channel in 0..self.channels {
            let mut acc = 0.0_f64;
            let lane_start = channel
                .saturating_mul(hist_frames)
                .saturating_add(hist_frame);
            if let Some(samples) = self.planar.get(lane_start..) {
                for (&weight, &sample) in weights.iter().zip(samples.iter()) {
                    acc += weight * sample;
                }
            }
            let value = if normalizer.abs() > 1e-30 {
                acc / normalizer
            } else {
                0.0
            };
            data[base + channel] = T::from_f64(value);
        }
        self.next_j = self.next_j.saturating_add(1);
        Some(())
    }

    /// Kaiser window value at `|t|` in `[0, 1]` by table interpolation.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Positions are clamped to the table's 2048 intervals over [0, 1], so indices fit usize exactly"
    )]
    fn window_at(&self, t_abs: f64) -> f64 {
        // The Kaiser window is zero outside its support. Outermost taps can
        // sit slightly beyond one kernel radius (tap grid is ceil-rounded),
        // and history pruning may drop exactly those; returning the clamped
        // table endpoint there would make the weight depend on retention.
        if t_abs >= 1.0 {
            return 0.0;
        }
        let scaled = t_abs * WINDOW_TABLE_INTERVALS as f64;
        let base = scaled.floor();
        let frac = scaled - base;
        let lo = base as usize;
        let hi = (lo + 1).min(WINDOW_TABLE_INTERVALS);
        let w_lo = self.window_table.get(lo).copied().unwrap_or(0.0);
        let w_hi = self.window_table.get(hi).copied().unwrap_or(0.0);
        w_lo + (w_hi - w_lo) * frac
    }

    /// Polyphase weights for output position `x`: linear interpolation
    /// between the two adjacent phase rows bracketing `frac(x)`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The fractional position lies in [0, 1) by construction, so phase indices fit the table exactly"
    )]
    fn build_weights_polyphase(&mut self, x: f64) {
        let i0 = x.floor();
        let scaled = (x - i0) * self.phases as f64;
        let p0_f = scaled.floor();
        let alpha = scaled - p0_f;
        let p0 = (p0_f as usize).min(self.phases.saturating_sub(1));
        self.tap_lo = (i0 as i64).saturating_sub(self.half);
        self.weights.clear();
        self.weights.resize(self.taps, 0.0);
        let row0 = p0.saturating_mul(self.taps);
        let row1 = (p0 + 1).saturating_mul(self.taps);
        for ti in 0..self.taps {
            let w0 = self.table.get(row0 + ti).copied().unwrap_or(0.0);
            let w1 = self.table.get(row1 + ti).copied().unwrap_or(0.0);
            // The interpolated rows can weight a tap outside the true kernel
            // support (`|tap - x| >= radius`) because the phase grid rounds.
            // Such a tap may not have arrived yet, so a nonzero weight would
            // make the output depend on the caller's chunk boundaries.
            let offset = i0 - self.half as f64 + ti as f64;
            let outside = (offset - x).abs() >= self.radius;
            self.weights[ti] = if outside { 0.0 } else { w0 + alpha * (w1 - w0) };
        }
    }

    /// Builds exact windowed-sinc weights for output position `x`, in tap
    /// order from `ceil(x - radius)` to `floor(x + radius)`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::many_single_char_names,
        reason = "Tap offsets interpolate inside one kernel radius around the exact output position; single-letter names mirror the sinc formulas"
    )]
    fn build_weights(&mut self, x: f64) {
        if !self.table.is_empty() {
            self.build_weights_polyphase(x);
            return;
        }
        self.weights.clear();
        let n_lo = (x - self.radius).ceil() as i64;
        self.tap_lo = n_lo;
        let n_hi = (x + self.radius).floor() as i64;
        let step_angle = PI * self.cutoff;
        let (step_sin, step_cos) = step_angle.sin_cos();
        let first = (n_lo as f64 - x) * step_angle;
        let (mut sin_val, mut cos_val) = first.sin_cos();
        let mut n = n_lo;
        let mut since_sync = 0_usize;
        while n <= n_hi {
            let d = n as f64 - x;
            if since_sync >= RESYNC_TAPS {
                let (s, c) = (d * step_angle).sin_cos();
                sin_val = s;
                cos_val = c;
                since_sync = 0;
            }
            let u = self.cutoff * d;
            let sinc = if u.abs() < 1e-6 {
                let scaled = PI * u;
                1.0 - scaled * scaled / 6.0
            } else {
                sin_val / (PI * u)
            };
            let window = self.window_at((d / self.radius).abs());
            self.weights.push(self.cutoff * sinc * window);
            // Rotate the phasor by one tap step.
            let next_sin = sin_val * step_cos + cos_val * step_sin;
            let next_cos = cos_val * step_cos - sin_val * step_sin;
            sin_val = next_sin;
            cos_val = next_cos;
            since_sync += 1;
            if n == i64::MAX {
                break;
            }
            n += 1;
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "The next output position stays far below 2^53 in memory-bounded streams"
    )]
    fn prune(&mut self) {
        let next_x = self.next_j as f64 / self.ratio;
        let keep = (next_x - self.radius).floor() as i64;
        prune_history(
            &mut self.history,
            &mut self.hist_base,
            &mut self.hist_start,
            self.channels,
            keep,
        );
    }
}

/// Validates the sinc parameters and returns `(cutoff, kernel radius)`.
pub(crate) fn kernel_layout(
    ratio: f64,
    max_rel_ratio: f64,
    parameters: &SincInterpolationParameters,
) -> Result<(f64, f64), Error> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(Error::InvalidRatio);
    }
    if !max_rel_ratio.is_finite() || max_rel_ratio <= 0.0 {
        return Err(Error::InvalidMaxRatio);
    }
    if parameters.sinc_len < 2 {
        return Err(Error::InvalidSincLength);
    }
    let mut cutoff = (ratio / max_rel_ratio).min(1.0);
    if let Some(explicit) = parameters.f_cutoff {
        let explicit = f64::from(explicit);
        if !explicit.is_finite() || explicit <= 0.0 || explicit > 1.0 {
            return Err(Error::InvalidCutoff);
        }
        cutoff *= explicit;
    }
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::InvalidCutoff);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "sinc_len is a small caller constant (256 by default), exact in f64"
    )]
    let radius = (parameters.sinc_len / 2) as f64 / cutoff;
    if !radius.is_finite() || radius > MAX_KERNEL_RADIUS {
        return Err(Error::KernelTooWide);
    }
    Ok((cutoff, radius))
}

/// Polyphase table shape `(phases, taps, half)` for a kernel radius, or
/// `None` when the radius is too large for a table.
#[allow(
    clippy::cast_possible_truncation,
    reason = "The radius is capped at MAX_KERNEL_RADIUS, exactly representable and small"
)]
fn table_shape(radius: f64) -> Option<(usize, usize, i64)> {
    let half_f = radius.ceil();
    if !half_f.is_finite() || half_f > POLYPHASE_MAX_HALF {
        return None;
    }
    let half = half_f as i64;
    let taps = i64_to_usize(half.saturating_mul(2).saturating_add(1));
    if taps == 0 {
        return None;
    }
    let mut phases = POLYPHASE_PHASES;
    while phases > 16 && phases.saturating_mul(taps) > POLYPHASE_MAX_ENTRIES {
        phases /= 2;
    }
    Some((phases, taps, half))
}

/// Upper bound on the bytes a sinc engine retains at peak for `chunk`-frame
/// input: interleaved history plus its compaction prefix, the planar `f64`
/// snapshot, per-output weights, the polyphase table and the window table.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The radius is capped at MAX_KERNEL_RADIUS, so the cast is exact and small"
)]
pub(crate) fn peak_bytes<T: Sample>(radius: f64, chunk: usize, channels: usize) -> usize {
    let support = (radius.ceil() as usize).saturating_mul(2);
    let (phases, taps) = table_shape(radius).map_or((0, 0), |(p, t, _)| (p, t));
    let history_frames = chunk
        .saturating_add(support)
        .saturating_add(super::COMPACT_AFTER_ELEMENTS);
    let planar_frames = chunk.saturating_add(support);
    history_frames
        .saturating_mul(channels)
        .saturating_mul(std::mem::size_of::<T>())
        .saturating_add(
            planar_frames
                .saturating_mul(channels)
                .saturating_mul(std::mem::size_of::<f64>()),
        )
        .saturating_add(
            support
                .saturating_add(2)
                .saturating_mul(std::mem::size_of::<f64>()),
        )
        .saturating_add(
            phases
                .saturating_add(1)
                .saturating_mul(taps)
                .saturating_mul(std::mem::size_of::<f64>()),
        )
        .saturating_add(
            WINDOW_TABLE_INTERVALS
                .saturating_add(1)
                .saturating_mul(std::mem::size_of::<f64>()),
        )
}
