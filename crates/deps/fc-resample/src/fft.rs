//! Overlap-add FFT (WOLA) engine behind [`super::Fft`], plus the internal
//! mixed-radix FFT it runs on. Segment `s` is centred on input hop `s` and
//! output hop `s`, so both segment grids stay in exact rational lockstep
//! (`hop_out / hop_in == to_rate / from_rate`) with no drift. A segment is
//! emitted only after both overlapping neighbours have been generated.

use std::f64::consts::PI;

use super::{
    Error, Indexing, InterleavedOwned, Sample, append_input_frames, i64_to_usize, kaiser_at,
    kaiser_window, prune_history,
};

const KAISER_BETA: f64 = 9.0;
/// Prime factors allowed in segment lengths (all <= 31); lengths with a
/// larger prime factor are rejected during sizing so the transform stays
/// fast, though the recursion can still DFT such a prime directly.
const PRIME_FACTORS: [u64; 11] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31];
/// Largest segment length the size search will select.
const MAX_SEGMENT: usize = 32_768;
/// Largest radix the butterfly stack buffer holds; plans reject any prime
/// factor above it (the engine's sizes are 31-smooth by construction).
const MAX_RADIX: usize = 32;
/// Dead-prefix threshold before accumulator vectors are compacted. The prefix
/// stays allocated until then, so memory bounds include it.
const ACC_COMPACT_AFTER: usize = 16_384;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
}

impl std::ops::Add for Cx {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl std::ops::Mul for Cx {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl std::ops::Sub for Cx {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

/// One butterfly stage of an [`FftPlan`]: radix-`radix` combine over
/// blocks of `radix * sub` samples. `twiddles[r * sub + k1]` is
/// `W_block^(r*k1)`; `dft[r * radix + k2]` is `W_radix^(r*k2)` (empty
/// for the specialised radix-2/4 kernels).
struct Stage {
    radix: usize,
    sub: usize,
    twiddles: Vec<Cx>,
    dft: Vec<Cx>,
}

/// Cached transform plan for one size: a digit-reversal permutation
/// plus iterative mixed-radix stages with precomputed twiddles.
/// Radices are grouped (2·2 → 4, 3·3 → 9) so common sizes run the
/// specialised radix-2/4 kernels; larger prime factors run a generic
/// small DFT from the cached matrix. Plans are built once per segment
/// size (the engine's sizes are fixed at construction).
pub(crate) struct FftPlan {
    n: usize,
    inverse: bool,
    /// `perm[i]` is the digit-reversed index of input sample `i`.
    perm: Vec<usize>,
    stages: Vec<Stage>,
}

impl FftPlan {
    #[allow(
        clippy::cast_precision_loss,
        reason = "Transform sizes are at most MAX_SEGMENT, exact in f64"
    )]
    pub(crate) fn new(n: usize, inverse: bool) -> Result<Self, Error> {
        let sign = if inverse { 1.0 } else { -1.0 };
        let factors = grouped_factors(n)?;
        // Suffix products for digit reversal: suffix[s] = prod_{t>s} f[t].
        let mut suffix = Vec::new();
        suffix
            .try_reserve_exact(factors.len())
            .map_err(|_| Error::AllocationFailed)?;
        suffix.resize(factors.len(), 1_usize);
        for s in (0..factors.len().saturating_sub(1)).rev() {
            suffix[s] = suffix[s + 1].saturating_mul(factors[s + 1]);
        }
        let mut perm = Vec::new();
        perm.try_reserve_exact(n)
            .map_err(|_| Error::AllocationFailed)?;
        perm.resize(n, 0_usize);
        for (i, slot) in perm.iter_mut().enumerate() {
            let mut tmp = i;
            let mut rev = 0_usize;
            for (s, &f) in factors.iter().enumerate() {
                rev = rev.saturating_add((tmp % f).saturating_mul(suffix[s]));
                tmp /= f;
            }
            *slot = rev;
        }
        let mut stages = Vec::new();
        stages
            .try_reserve_exact(factors.len())
            .map_err(|_| Error::AllocationFailed)?;
        let mut sub = 1_usize;
        // Bottom-up: deepest recursion level (last factor) runs first;
        // the permutation above is built from the top-down order.
        for &radix in factors.iter().rev() {
            if radix > MAX_RADIX {
                return Err(Error::UnsupportedFftLength);
            }
            let block = radix * sub;
            let mut twiddles = Vec::new();
            twiddles
                .try_reserve_exact(block)
                .map_err(|_| Error::AllocationFailed)?;
            for r in 0..radix {
                for k1 in 0..sub {
                    let angle = sign * 2.0 * PI * (r * k1) as f64 / block as f64;
                    let (s, c) = angle.sin_cos();
                    twiddles.push(Cx { re: c, im: s });
                }
            }
            let dft = if radix == 2 || radix == 4 {
                Vec::new()
            } else {
                let mut matrix = Vec::new();
                matrix
                    .try_reserve_exact(radix * radix)
                    .map_err(|_| Error::AllocationFailed)?;
                for r in 0..radix {
                    for k2 in 0..radix {
                        let angle = sign * 2.0 * PI * (r * k2) as f64 / radix as f64;
                        let (s, c) = angle.sin_cos();
                        matrix.push(Cx { re: c, im: s });
                    }
                }
                matrix
            };
            stages.push(Stage {
                radix,
                sub,
                twiddles,
                dft,
            });
            sub = block;
        }
        Ok(Self {
            n,
            inverse,
            perm,
            stages,
        })
    }
}

/// Prime factorisation of `n` with small radices grouped (2·2 → 4,
/// 3·3 → 9) for the specialised kernels. Stage order is ascending,
/// matching the digit-reversal permutation in [`FftPlan::new`].
fn grouped_factors(mut n: usize) -> Result<Vec<usize>, Error> {
    let mut primes = Vec::new();
    while n > 1 {
        let p = smallest_prime_factor(n);
        primes.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
        primes.push(p);
        n /= p;
    }
    let mut factors = Vec::new();
    let mut i = 0_usize;
    while i < primes.len() {
        let p = primes[i];
        if p == 2 || p == 3 {
            let grouped = if p == 2 { 4 } else { 9 };
            let mut count = 0_usize;
            while i < primes.len() && primes[i] == p {
                count += 1;
                i += 1;
            }
            while count >= 2 {
                factors
                    .try_reserve(1)
                    .map_err(|_| Error::AllocationFailed)?;
                factors.push(grouped);
                count -= 2;
            }
            if count == 1 {
                factors
                    .try_reserve(1)
                    .map_err(|_| Error::AllocationFailed)?;
                factors.push(p);
            }
        } else {
            factors
                .try_reserve(1)
                .map_err(|_| Error::AllocationFailed)?;
            factors.push(p);
            i += 1;
        }
    }
    Ok(factors)
}

/// Forward DFT (negative exponent) or inverse (positive exponent, scaled
/// by `1/n` once at the top level) of a smooth-length signal, using a
/// freshly built plan. The engine caches plans per size; this wrapper
/// serves tests and one-off sizes.
#[cfg(test)]
#[allow(
    clippy::expect_used,
    reason = "Test-only helper: an invalid size or allocation failure is a test bug and must fail the test"
)]
fn fft_transform(input: &[Cx], inverse: bool) -> Vec<Cx> {
    let plan = FftPlan::new(input.len(), inverse).expect("plan");
    let mut out = Vec::new();
    fft_into(input, &plan, &mut out).expect("fft");
    out
}

/// Runs one transform reusing a caller-owned output buffer, applying
/// the plan's digit-reversal permutation and iterative stages in place.
#[allow(
    clippy::cast_precision_loss,
    reason = "Transform sizes are at most MAX_SEGMENT, exact in f64"
)]
pub(crate) fn fft_into(input: &[Cx], plan: &FftPlan, out: &mut Vec<Cx>) -> Result<(), Error> {
    out.try_reserve(plan.n)
        .map_err(|_| Error::AllocationFailed)?;
    out.resize(plan.n, Cx::ZERO);
    if plan.n == 0 {
        return Ok(());
    }
    for (slot, &sample) in plan.perm.iter().zip(input.iter()) {
        out[*slot] = sample;
    }
    for stage in &plan.stages {
        run_stage(out, stage, plan.inverse);
    }
    if plan.inverse {
        let scale = 1.0 / plan.n as f64;
        for value in out.iter_mut() {
            value.re *= scale;
            value.im *= scale;
        }
    }
    Ok(())
}

/// One iterative butterfly stage: for each block, load the `radix`
/// sub-transform values at `k1`, apply the stage twiddles, combine via
/// the radix DFT, and store back into the same positions (the load
/// completes before any store, so in-place update is safe).
#[allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    reason = "DFT index notation (radix, sub, block, k1, k2, r) mirrors the Cooley-Tukey decomposition; the twiddle index arithmetic needs explicit loop indices"
)]
fn run_stage(buf: &mut [Cx], stage: &Stage, inverse: bool) {
    let radix = stage.radix;
    let sub = stage.sub;
    let block = radix * sub;
    debug_assert!(
        radix <= MAX_RADIX,
        "plan construction rejects larger radices"
    );
    let mut stack = [Cx::ZERO; MAX_RADIX];
    for base in (0..buf.len()).step_by(block) {
        for k1 in 0..sub {
            for r in 0..radix {
                stack[r] = buf[base + r * sub + k1];
            }
            let parts = &stack[..radix];
            let mut twiddled = [Cx::ZERO; MAX_RADIX];
            for r in 1..radix {
                twiddled[r] = parts[r] * stage.twiddles[r * sub + k1];
            }
            twiddled[0] = parts[0];
            let vals = &twiddled[..radix];
            match radix {
                2 => {
                    buf[base + k1] = vals[0] + vals[1];
                    buf[base + k1 + sub] = vals[0] - vals[1];
                }
                4 => {
                    let (a0, a1, a2, a3) = (vals[0], vals[1], vals[2], vals[3]);
                    let d02 = a0 - a2;
                    let d13 = a1 - a3;
                    // rot is -i*d13 forward, +i*d13 inverse; X1 = d02 + rot,
                    // X3 = d02 - rot in both directions.
                    let rot = if inverse {
                        Cx {
                            re: -d13.im,
                            im: d13.re,
                        }
                    } else {
                        Cx {
                            re: d13.im,
                            im: -d13.re,
                        }
                    };
                    buf[base + k1] = a0 + a1 + a2 + a3;
                    buf[base + k1 + sub] = d02 + rot;
                    buf[base + k1 + 2 * sub] = a0 - a1 + a2 - a3;
                    buf[base + k1 + 3 * sub] = d02 - rot;
                }
                _ => {
                    for k2 in 0..radix {
                        let mut acc = Cx::ZERO;
                        for r in 0..radix {
                            acc = acc + vals[r] * stage.dft[r * radix + k2];
                        }
                        buf[base + k1 + sub * k2] = acc;
                    }
                }
            }
        }
    }
}

fn smallest_prime_factor(n: usize) -> usize {
    if n.is_multiple_of(2) {
        return 2;
    }
    let mut d = 3_usize;
    while d <= n / d {
        if n.is_multiple_of(d) {
            return d;
        }
        d += 2;
    }
    n
}

fn is_smooth(mut value: usize) -> bool {
    if value == 0 {
        return false;
    }
    for &prime in &PRIME_FACTORS {
        let prime = usize::try_from(prime).unwrap_or(usize::MAX);
        while value.is_multiple_of(prime) {
            value /= prime;
        }
    }
    value == 1
}

/// Selects segment lengths `N = q*K` (input) and `M = p*K` (output) with
/// `p/q == to/from` reduced, both even and 31-smooth, `N` as close as
/// possible to `2 * chunk_size` (clamped to `[64, 8192]`). Returns `None`
/// when no such pair exists within the size bound — the caller then uses
/// the windowed-sinc fallback.
pub(crate) fn choose_sizes(from: u64, to: u64, chunk_size: usize) -> Option<(usize, usize)> {
    let g = gcd(from, to);
    let p = usize::try_from(to / g).ok()?;
    let q = usize::try_from(from / g).ok()?;
    if p == 0 || q == 0 {
        return None;
    }
    let target = chunk_size.saturating_mul(2).clamp(64, 8192);
    let ideal = target / q;
    // Search outward from the ideal K; the delta cap keeps construction
    // cheap while still covering every rate pair fastconv feeds it.
    let max_delta = ideal.saturating_add(512).max(1024);
    let mut delta = 0_usize;
    loop {
        for candidate in [ideal.saturating_add(delta), ideal.saturating_sub(delta)] {
            if candidate == 0 {
                continue;
            }
            if let Some(pair) = try_candidate(p, q, candidate) {
                return Some(pair);
            }
        }
        if delta >= max_delta {
            return None;
        }
        delta += 1;
    }
}

fn try_candidate(p: usize, q: usize, k: usize) -> Option<(usize, usize)> {
    let n_len = q.checked_mul(k)?;
    let m_len = p.checked_mul(k)?;
    if n_len < 8 || m_len < 8 || n_len > MAX_SEGMENT || m_len > MAX_SEGMENT {
        return None;
    }
    if !n_len.is_multiple_of(2) || !m_len.is_multiple_of(2) {
        return None;
    }
    if !is_smooth(n_len) || !is_smooth(m_len) {
        return None;
    }
    Some((n_len, m_len))
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

pub(crate) struct WolaEngine<T> {
    channels: usize,
    n_len: usize,
    m_len: usize,
    hop_in: i64,
    hop_out: i64,
    window_in: Vec<f64>,
    window_out: Vec<f64>,
    /// Cached FFT plans for the fixed segment sizes.
    plan_fwd: FftPlan,
    plan_inv: FftPlan,
    /// Per-output-sample denominator weight of one output segment:
    /// `window_out[i] * Kaiser_in(i * N / M)`.
    den_weights: Vec<f64>,
    history: Vec<T>,
    /// Physical element offset of logical frame 0 in `history`.
    hist_base: usize,
    hist_start: i64,
    in_pos: i64,
    next_seg: i64,
    emitted_y: i64,
    ready_y: i64,
    acc_start_y: i64,
    /// Leading physically-retained accumulator elements already emitted:
    /// logical index `i` lives at physical `i + acc_base`. Compaction
    /// (a memmove drain) is deferred until the offset passes a threshold
    /// instead of running on every `process` call.
    acc_base: usize,
    numerator: Vec<Vec<f64>>,
    denominator: Vec<f64>,
    /// Reused per-segment transform scratch (engine-owned).
    fft_out: Vec<Cx>,
    spectrum_buf: Vec<Cx>,
    resized_buf: Vec<Cx>,
    /// Upper bound on retained bytes at peak; see [`wola_peak_bytes`].
    peak_bytes: usize,
}

impl<T: Sample> WolaEngine<T> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "Segment lengths are at most MAX_SEGMENT, exact in f64"
    )]
    pub(crate) fn new(channels: usize, n_len: usize, m_len: usize) -> Result<Self, Error> {
        let hop_in = i64::try_from(n_len / 2).unwrap_or(i64::MAX);
        let hop_out = i64::try_from(m_len / 2).unwrap_or(i64::MAX);
        let window_in = kaiser_window(n_len, KAISER_BETA)?;
        let window_out = kaiser_window(m_len, KAISER_BETA)?;
        let i0_beta = super::bessel_i0(KAISER_BETA);
        let half_in = (n_len as f64 - 1.0) / 2.0;
        let scale_in = n_len as f64 / 2.0;
        let ratio_nm = n_len as f64 / m_len as f64;
        let mut den_weights = Vec::new();
        den_weights
            .try_reserve_exact(m_len)
            .map_err(|_| Error::AllocationFailed)?;
        for (i, &window) in window_out.iter().enumerate() {
            let t = (i as f64 * ratio_nm - half_in) / scale_in;
            den_weights.push(window * kaiser_at(t, KAISER_BETA, i0_beta));
        }
        let mut numerator = Vec::new();
        numerator
            .try_reserve_exact(channels)
            .map_err(|_| Error::AllocationFailed)?;
        numerator.resize(channels, Vec::new());
        let mut fft_out = Vec::new();
        fft_out
            .try_reserve_exact(n_len.max(m_len))
            .map_err(|_| Error::AllocationFailed)?;
        let mut spectrum_buf = Vec::new();
        spectrum_buf
            .try_reserve_exact(n_len)
            .map_err(|_| Error::AllocationFailed)?;
        let mut resized_buf = Vec::new();
        resized_buf
            .try_reserve_exact(m_len)
            .map_err(|_| Error::AllocationFailed)?;
        Ok(Self {
            channels,
            n_len,
            m_len,
            hop_in,
            hop_out,
            window_in,
            window_out,
            plan_fwd: FftPlan::new(n_len, false)?,
            plan_inv: FftPlan::new(m_len, true)?,
            den_weights,
            history: Vec::new(),
            hist_base: 0,
            hist_start: 0,
            in_pos: 0,
            next_seg: 0,
            emitted_y: -hop_out,
            ready_y: -hop_out,
            acc_start_y: -hop_out,
            acc_base: 0,
            numerator,
            denominator: Vec::new(),
            fft_out,
            spectrum_buf,
            resized_buf,
            peak_bytes: wola_peak_bytes::<T>(n_len, m_len, channels),
        })
    }

    /// Input frames of zero padding that may still be needed to flush the
    /// overlap-add tail at end of stream.
    pub(crate) fn tail_input_frames(&self) -> usize {
        i64_to_usize(self.hop_in.saturating_mul(2).saturating_add(self.hop_out))
    }

    /// Retained bytes of plans, windows and reused work buffers at peak (an
    /// upper bound, not the current capacity).
    pub(crate) fn working_set_bytes(&self) -> usize {
        self.peak_bytes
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
        while self.next_seg.saturating_add(1).saturating_mul(self.hop_in) <= self.in_pos {
            let segment = self.next_seg;
            self.generate(segment)?;
            self.next_seg = self.next_seg.saturating_add(1);
        }
        let capacity = output.frames().saturating_sub(output_offset);
        let data = output.as_mut_slice();
        let mut written = 0_usize;
        while written < capacity && self.emitted_y < self.ready_y {
            let index = i64_to_usize(self.emitted_y.saturating_sub(self.acc_start_y));
            let physical = index.saturating_add(self.acc_base);
            let denominator = self.denominator.get(physical).copied().unwrap_or(0.0);
            let base = output_offset.saturating_add(written) * self.channels;
            for channel in 0..self.channels {
                let numerator = self
                    .numerator
                    .get(channel)
                    .and_then(|acc| acc.get(physical))
                    .copied()
                    .unwrap_or(0.0);
                let value = if denominator > 1e-12 {
                    numerator / denominator
                } else {
                    0.0
                };
                data[base + channel] = T::from_f64(value);
            }
            self.emitted_y = self.emitted_y.saturating_add(1);
            written += 1;
        }
        self.prune_accumulators();
        self.prune_history();
        Ok((frames, written))
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "Segment lengths are at most MAX_SEGMENT, exact in f64"
    )]
    fn generate(&mut self, segment: i64) -> Result<(), Error> {
        let centre_in = segment.saturating_mul(self.hop_in);
        let y_start = segment
            .saturating_mul(self.hop_out)
            .saturating_sub(self.hop_out);
        let y_end = segment
            .saturating_mul(self.hop_out)
            .saturating_add(self.hop_out);
        self.extend_accumulators(y_end)?;
        let scale = self.m_len as f64 / self.n_len as f64;
        for channel in 0..self.channels {
            self.spectrum_buf.clear();
            self.spectrum_buf
                .try_reserve(self.n_len)
                .map_err(|_| Error::AllocationFailed)?;
            self.spectrum_buf.resize(self.n_len, Cx::ZERO);
            for i in 0..self.n_len {
                let pos = centre_in
                    .saturating_sub(self.hop_in)
                    .saturating_add(i64::try_from(i).unwrap_or(i64::MAX));
                let sample = self.sample_at(pos, channel).unwrap_or(0.0);
                self.spectrum_buf[i] = Cx {
                    re: sample * self.window_in[i],
                    im: 0.0,
                };
            }
            fft_into(&self.spectrum_buf, &self.plan_fwd, &mut self.fft_out)?;
            self.resized_buf.clear();
            self.resized_buf
                .try_reserve(self.m_len)
                .map_err(|_| Error::AllocationFailed)?;
            self.resized_buf.resize(self.m_len, Cx::ZERO);
            let half = self.n_len.min(self.m_len) / 2;
            self.resized_buf[..half].copy_from_slice(&self.fft_out[..half]);
            self.resized_buf[self.m_len - half..]
                .copy_from_slice(&self.fft_out[self.n_len - half..]);
            if self.m_len > self.n_len && self.n_len.is_multiple_of(2) {
                // Split the input Nyquist bin evenly across +/- Nyquist.
                let nyquist = self.fft_out[self.n_len / 2];
                self.resized_buf[self.n_len / 2] = Cx {
                    re: nyquist.re * 0.5,
                    im: nyquist.im * 0.5,
                };
                self.resized_buf[self.m_len - self.n_len / 2] = Cx {
                    re: nyquist.re * 0.5,
                    im: nyquist.im * 0.5,
                };
            } else if self.n_len > self.m_len && self.m_len.is_multiple_of(2) {
                // Fold both input bins onto the output Nyquist bin.
                let folded =
                    self.fft_out[self.m_len / 2] + self.fft_out[self.n_len - self.m_len / 2];
                self.resized_buf[self.m_len / 2] = Cx {
                    re: folded.re * 0.5,
                    im: folded.im * 0.5,
                };
            }
            for value in &mut self.resized_buf {
                value.re *= scale;
                value.im *= scale;
            }
            fft_into(&self.resized_buf, &self.plan_inv, &mut self.fft_out)?;
            for i in 0..self.m_len {
                let pos_y = y_start.saturating_add(i64::try_from(i).unwrap_or(i64::MAX));
                let index = i64_to_usize(pos_y.saturating_sub(self.acc_start_y))
                    .saturating_add(self.acc_base);
                let value = self.fft_out[i].re * self.window_out[i];
                if let Some(slot) = self
                    .numerator
                    .get_mut(channel)
                    .and_then(|acc| acc.get_mut(index))
                {
                    *slot += value;
                }
                if channel == 0
                    && let Some(slot) = self.denominator.get_mut(index)
                {
                    *slot += self.den_weights[i];
                }
            }
        }
        if segment >= 1 {
            let ready = segment.saturating_mul(self.hop_out);
            if ready > self.ready_y {
                self.ready_y = ready;
            }
        }
        Ok(())
    }

    fn extend_accumulators(&mut self, y_end: i64) -> Result<(), Error> {
        let logical_len = self.denominator.len().saturating_sub(self.acc_base);
        let current_end = self
            .acc_start_y
            .saturating_add(i64::try_from(logical_len).unwrap_or(i64::MAX));
        if y_end <= current_end {
            return Ok(());
        }
        let extra = i64_to_usize(y_end.saturating_sub(current_end));
        self.denominator
            .try_reserve_exact(extra)
            .map_err(|_| Error::AllocationFailed)?;
        for acc in &mut self.numerator {
            acc.try_reserve_exact(extra)
                .map_err(|_| Error::AllocationFailed)?;
        }
        self.denominator.resize(self.denominator.len() + extra, 0.0);
        for acc in &mut self.numerator {
            acc.resize(acc.len() + extra, 0.0);
        }
        Ok(())
    }

    fn sample_at(&self, pos: i64, channel: usize) -> Option<f64> {
        if pos < self.hist_start {
            return None;
        }
        let index = i64_to_usize(pos.saturating_sub(self.hist_start))
            .checked_mul(self.channels)?
            .checked_add(channel)?
            .checked_add(self.hist_base)?;
        self.history.get(index).map(|&sample| sample.to_f64())
    }

    fn prune_accumulators(&mut self) {
        let drop = i64_to_usize(self.emitted_y.saturating_sub(self.acc_start_y));
        if drop == 0 {
            return;
        }
        // Advance the base offset instead of memmoving on every call;
        // compact only once the dead prefix is large, keeping total
        // drain cost amortised linear in the emitted frames.
        self.acc_base = self.acc_base.saturating_add(drop);
        self.acc_start_y = self.emitted_y;
        if self.acc_base < ACC_COMPACT_AFTER {
            return;
        }
        let mut count = self.acc_base.min(self.denominator.len());
        for acc in &self.numerator {
            count = count.min(acc.len());
        }
        if count == 0 {
            return;
        }
        self.denominator.drain(..count);
        for acc in &mut self.numerator {
            let n = count.min(acc.len());
            acc.drain(..n);
        }
        self.acc_base = self.acc_base.saturating_sub(count);
        if self.denominator.is_empty() {
            // Fully drained: logical indexing restarts at physical 0.
            self.acc_base = 0;
        }
    }

    fn prune_history(&mut self) {
        let keep_from = self
            .next_seg
            .saturating_mul(self.hop_in)
            .saturating_sub(self.hop_in);
        prune_history(
            &mut self.history,
            &mut self.hist_base,
            &mut self.hist_start,
            self.channels,
            keep_from,
        );
    }
}

/// Upper bound on the bytes a WOLA engine retains at peak: interleaved
/// history plus its compaction prefix, denominator and per-channel
/// accumulators plus their compaction prefix, windows, FFT plans and reused
/// transform scratch.
pub(crate) fn wola_peak_bytes<T: Sample>(n_len: usize, m_len: usize, channels: usize) -> usize {
    use std::mem::size_of;
    let hop_in = n_len / 2;
    let hop_out = m_len / 2;
    // History retention is bounded by two hops plus the dead prefix; the
    // accumulators by a few hops plus their own prefix.
    let history_frames = hop_in
        .saturating_mul(2)
        .saturating_add(super::COMPACT_AFTER_ELEMENTS);
    let acc_frames = hop_out.saturating_mul(4).saturating_add(ACC_COMPACT_AFTER);
    // Per plan: permutation (n usize) + twiddles (at most 2n complex taps)
    // + radix DFT matrices (radices are <= 32 and their squares sum to a
    // small constant, bounded here by 16k taps).
    let plan_bytes = |n: usize| {
        n.saturating_mul(size_of::<usize>())
            .saturating_add(n.saturating_mul(2).saturating_mul(size_of::<Cx>()))
            .saturating_add(16_384_usize.saturating_mul(size_of::<Cx>()))
    };
    history_frames
        .saturating_mul(channels)
        .saturating_mul(size_of::<T>())
        .saturating_add(
            acc_frames
                .saturating_mul(channels)
                .saturating_add(channels)
                .saturating_mul(size_of::<f64>()),
        )
        .saturating_add(channels.saturating_mul(size_of::<Vec<f64>>()))
        .saturating_add(n_len.saturating_add(m_len).saturating_mul(size_of::<f64>()))
        .saturating_add(plan_bytes(n_len))
        .saturating_add(plan_bytes(m_len))
        .saturating_add(
            n_len
                .saturating_add(m_len)
                .saturating_mul(2)
                .saturating_mul(size_of::<Cx>()),
        )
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

    use super::{Cx, choose_sizes, fft_transform};

    fn naive_dft(input: &[Cx], inverse: bool) -> Vec<Cx> {
        let n = input.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut out = vec![Cx::ZERO; n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut acc = Cx::ZERO;
            for (t, &value) in input.iter().enumerate() {
                let angle = sign * 2.0 * std::f64::consts::PI * (k * t % n) as f64 / n as f64;
                let (s, c) = angle.sin_cos();
                acc = acc + value * Cx { re: c, im: s };
            }
            if inverse {
                acc.re /= n as f64;
                acc.im /= n as f64;
            }
            *slot = acc;
        }
        out
    }

    fn probe(n: usize) -> Vec<Cx> {
        (0..n)
            .map(|i| Cx {
                re: ((i * 37 % 11) as f64 - 5.0) / 5.0,
                im: ((i * 53 % 7) as f64 - 3.0) / 3.0,
            })
            .collect()
    }

    #[test]
    fn mixed_radix_matches_naive_dft() {
        for n in [1_usize, 2, 6, 7, 12, 30, 49, 64, 147, 160, 2058, 2240] {
            let input = probe(n);
            for inverse in [false, true] {
                let got = fft_transform(&input, inverse);
                let want = naive_dft(&input, inverse);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g.re - w.re).abs() < 1e-9 && (g.im - w.im).abs() < 1e-9,
                        "n={n} inverse={inverse}: got {g:?} want {w:?}"
                    );
                }
            }
        }
        // Roundtrip on the largest production size.
        let input = probe(2058);
        let back = fft_transform(&fft_transform(&input, false), true);
        for (g, w) in back.iter().zip(&input) {
            assert!((g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12);
        }
    }

    #[test]
    fn size_choice_covers_common_rates() {
        for (from, to) in [
            (44_100_u64, 48_000_u64),
            (48_000, 44_100),
            (48_000, 96_000),
            (48_000, 24_000),
            (44_100, 22_050),
            (8_000, 48_000),
            (192_000, 48_000),
            (48_000, 48_000),
        ] {
            let (n_len, m_len) = choose_sizes(from, to, 1024).expect("smooth pair must exist");
            assert!(n_len.is_multiple_of(2));
            assert!(m_len.is_multiple_of(2));
            assert_eq!(
                (m_len as u64) * from,
                (n_len as u64) * to,
                "ratio lockstep {from}->{to}: {n_len}->{m_len}"
            );
        }
        assert!(choose_sizes(99_991, 48_000, 1024).is_none());
    }
}
