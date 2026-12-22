//! MDCT/IMDCT synthesis and analysis (ISO/IEC 14496-3 section 4.5) via a
//! radix-2 FFT, plus the sine/KBD window halves and scalefactor gain tables.
//!
//! Transform conventions (verified against the spec's naive cosine sums and
//! against `FFmpeg` as an external oracle): analysis MDCT is the spec's
//! cosine sum times [`MDCT_SCALE`]; synthesis IMDCT is the spec's cosine
//! sum times `1 / (2N)` per bin count.
//! With the default [`SPEC_CAL`] = 1 the pair reconstructs the overlap-added
//! signal at unity gain and matches `FFmpeg`'s decoder amplitude.

#![allow(
    clippy::cast_precision_loss,
    reason = "transform and window indices are small and exact in floating point"
)]

use crate::{Error, Result};
use std::f32::consts::PI;

/// Global calibration constant pairing the MDCT/IMDCT normalizations above
/// with the scalefactor gain tables (see [`WindowHalves::normal_gain`]).
pub const SPEC_CAL: f32 = 1.0;
/// Analysis-side scale accompanying `SPEC_CAL`.
pub const MDCT_SCALE: f32 = 4.0 / SPEC_CAL;

/// Reusable complex scratch for FFTs up to the long-window size.
pub struct FftScratch {
    buf: Vec<(f32, f32)>,
}

impl FftScratch {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn ensure(&mut self, n: usize) -> Result<()> {
        if self.buf.len() < n {
            // Bounded transform buffer (<= 2048 complex entries); the size
            // never depends on untrusted input.
            self.buf
                .try_reserve_exact(n - self.buf.len())
                .map_err(|_| Error::invalid("aac: allocation failure in FFT scratch"))?;
            self.buf.resize(n, (0.0, 0.0));
        }
        Ok(())
    }

    /// In-place iterative radix-2 FFT with positive exponent (the
    /// unnormalized inverse-DFT kernel the MDCT derivations use).
    /// `input` length must equal `n` (a power of two).
    fn fft_positive(&mut self, n: usize) -> Result<()> {
        if n == 0 || (n & (n - 1)) != 0 || self.buf.len() < n {
            return Err(Error::invalid("aac: internal FFT size error"));
        }
        // Bit-reversal permutation.
        let mut j = 0_usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j &= !bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                self.buf.swap(i, j);
            }
        }
        let mut len = 2_usize;
        while len <= n {
            let angle = 2.0 * PI / len as f32;
            let (wpr, wpi) = (angle.cos(), angle.sin());
            let half = len / 2;
            for base in (0..n).step_by(len) {
                let (mut wr, mut wi) = (1.0_f32, 0.0_f32);
                for k in 0..half {
                    let a = base + k;
                    let b = a + half;
                    let (ur, ui) = self.buf[a];
                    let (vr, vi) = self.buf[b];
                    let xr = vr * wr - vi * wi;
                    let xi = vr * wi + vi * wr;
                    self.buf[a] = (ur + xr, ui + xi);
                    self.buf[b] = (ur - xr, ui - xi);
                    let next_wr = wr * wpr - wi * wpi;
                    wi = wr * wpi + wi * wpr;
                    wr = next_wr;
                }
            }
            len <<= 1;
        }
        Ok(())
    }
}

impl Default for FftScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// IMDCT: `coeffs.len()` = N bins, `out.len()` = 2N time samples.
/// Computes the spec cosine sum scaled by `SPEC_CAL / (2N)`.
pub fn imdct(coeffs: &[f32], out: &mut [f32], scratch: &mut FftScratch) -> Result<()> {
    let n = coeffs.len();
    let fft_len = 2 * n;
    if out.len() != fft_len || n == 0 {
        return Err(Error::invalid("aac: IMDCT size mismatch"));
    }
    scratch.ensure(fft_len)?;
    for (k, slot) in scratch.buf.iter_mut().take(fft_len).enumerate() {
        if k < n {
            let phase = PI * (k as f32 + 0.5) / 2.0;
            let twist = PI * (k as f32) / (2.0 * n as f32);
            let (sr, si) = (phase.cos(), phase.sin());
            let (tr, ti) = (twist.cos(), twist.sin());
            let x = coeffs[k];
            // X[k] * exp(i*pi*(k+0.5)/2) * exp(i*pi*k/(2N))
            *slot = (x * (sr * tr - si * ti), x * (sr * ti + si * tr));
        } else {
            *slot = (0.0, 0.0);
        }
    }
    scratch.fft_positive(fft_len)?;
    let scale = SPEC_CAL / (2.0 * n as f32);
    for (idx, sample) in out.iter_mut().enumerate() {
        let phase = PI * (idx as f32 + 0.5) / (2.0 * n as f32);
        let (cr, ci) = (phase.cos(), phase.sin());
        let (ar, ai) = scratch.buf[idx];
        *sample = (ar * cr - ai * ci) * scale;
    }
    Ok(())
}

/// MDCT: `time.len()` = 2N windowed samples, `out.len()` = N bins.
/// Computes the spec cosine sum scaled by [`MDCT_SCALE`].
pub fn mdct(time: &[f32], out: &mut [f32], scratch: &mut FftScratch) -> Result<()> {
    let fft_len = time.len();
    let n = fft_len / 2;
    if out.len() != n || n == 0 || !fft_len.is_multiple_of(2) {
        return Err(Error::invalid("aac: MDCT size mismatch"));
    }
    scratch.ensure(fft_len)?;
    for (idx, slot) in scratch.buf.iter_mut().take(fft_len).enumerate() {
        let phase = PI * (idx as f32) / (2.0 * n as f32);
        let x = time[idx];
        *slot = (x * phase.cos(), x * phase.sin());
    }
    scratch.fft_positive(fft_len)?;
    for (k, coeff) in out.iter_mut().enumerate() {
        let phase1 = PI * (k as f32 + 0.5) / 2.0;
        let phase2 = PI * (k as f32 + 0.5) / (2.0 * n as f32);
        let total = phase1 + phase2;
        let (ar, ai) = scratch.buf[k];
        *coeff = (ar * total.cos() - ai * total.sin()) * MDCT_SCALE;
    }
    Ok(())
}

fn bessel_i0(x: f64) -> f64 {
    // I0(x) = sum_j (x^2/4)^j / (j!)^2, iterated to convergence.
    let quarter = x * x / 4.0;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for j in 1..80 {
        term *= quarter / (f64::from(j) * f64::from(j));
        sum += term;
        if term < sum * 1e-15 {
            break;
        }
    }
    sum
}

/// Window halves and gain tables, computed once per decoder/encoder.
pub struct WindowHalves {
    pub sine_long: [f32; 1024],
    pub kbd_long: [f32; 1024],
    pub sine_short: [f32; 128],
    pub kbd_short: [f32; 128],
    /// Dequantization gain per transmitted scalefactor value (0..=255):
    /// `2^((sf-156)/4)` (spec section 4.6.2.3 normalization).
    pub normal_gain: [f32; 256],
    /// Intensity-position gain per transmitted value (0..=255):
    /// `2^(-(sf-155)/4)`; the position itself is `sf - 155`.
    pub intensity_gain: [f32; 256],
}

impl WindowHalves {
    #[must_use]
    pub fn new() -> Self {
        let mut halves = Self {
            sine_long: [0.0; 1024],
            kbd_long: [0.0; 1024],
            sine_short: [0.0; 128],
            kbd_short: [0.0; 128],
            normal_gain: [0.0; 256],
            intensity_gain: [0.0; 256],
        };
        sine_half(&mut halves.sine_long);
        sine_half(&mut halves.sine_short);
        kbd_half(&mut halves.kbd_long, 4.0);
        kbd_half(&mut halves.kbd_short, 6.0);
        for (i, gain) in halves.normal_gain.iter_mut().enumerate() {
            *gain = 2.0_f32.powf((f32::from(i16::try_from(i).unwrap_or(0)) - 156.0) / 4.0);
        }
        for (i, gain) in halves.intensity_gain.iter_mut().enumerate() {
            *gain = 2.0_f32.powf((155.0 - f32::from(i16::try_from(i).unwrap_or(0))) / 4.0);
        }
        halves
    }

    #[must_use]
    pub fn long_half(&self, kbd: bool) -> &[f32; 1024] {
        if kbd { &self.kbd_long } else { &self.sine_long }
    }

    #[must_use]
    pub fn short_half(&self, kbd: bool) -> &[f32; 128] {
        if kbd {
            &self.kbd_short
        } else {
            &self.sine_short
        }
    }
}

impl Default for WindowHalves {
    fn default() -> Self {
        Self::new()
    }
}

fn sine_half(dst: &mut [f32]) {
    let n = dst.len();
    for (idx, slot) in dst.iter_mut().enumerate() {
        *slot = (PI * (idx as f32 + 0.5) / (2.0 * n as f32)).sin();
    }
}

/// Kaiser-Bessel-derived window first half. The kernel
/// `I0(2*alpha*pi*sqrt(k*(N-k))/N)` is symmetric within the half, so the
/// cumulative-sum window satisfies the Princen-Bradley condition exactly
/// with the mirrored second half (normalization total+1 = total+K(0)).
#[allow(
    clippy::cast_possible_truncation,
    reason = "KBD window values lie in [0, 1] before the f64-to-f32 narrowing"
)]
fn kbd_half(dst: &mut [f32], alpha: f64) {
    let n = dst.len();
    let size = n as f64;
    let mut cumulative = Vec::with_capacity(n);
    let mut total = 0.0_f64;
    for k in 0..n {
        let x = 2.0 * alpha * std::f64::consts::PI * ((k as f64) * ((n - k) as f64)).sqrt() / size;
        total += bessel_i0(x);
        cumulative.push(total);
    }
    let denom = total + 1.0;
    for (idx, slot) in dst.iter_mut().enumerate() {
        let c = cumulative.get(idx).copied().unwrap_or(0.0);
        *slot = ((c / denom).max(0.0)).sqrt() as f32;
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test fixtures use small exact integer values"
)]
mod tests {
    use super::{FftScratch, WindowHalves, imdct, mdct};

    fn naive_mdct(time: &[f32]) -> Vec<f64> {
        let n = time.len() / 2;
        (0..n)
            .map(|k| {
                time.iter()
                    .enumerate()
                    .map(|(idx, &x)| {
                        f64::from(x)
                            * (std::f64::consts::PI / n as f64
                                * (idx as f64 + 0.5 + (n / 2) as f64)
                                * (k as f64 + 0.5))
                                .cos()
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn fft_mdct_matches_naive() -> Result<(), Box<dyn std::error::Error>> {
        let n = 64;
        let time: Vec<f32> = (0..2 * n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let mut out = vec![0.0_f32; n];
        let mut scratch = FftScratch::new();
        mdct(&time, &mut out, &mut scratch)?;
        let expected = naive_mdct(&time);
        for (k, coeff) in out.iter().enumerate() {
            let want = expected[k] * 4.0;
            assert!(
                (f64::from(*coeff) - want).abs() < 1e-3,
                "bin {k}: got {coeff}, want {want}"
            );
        }
        Ok(())
    }

    #[test]
    fn overlap_add_reconstructs() -> Result<(), Box<dyn std::error::Error>> {
        // Two ONLY_LONG frames through analysis/synthesis must reproduce the
        // first frame's samples (delayed by one frame) at unity gain: this
        // pins the MDCT_SCALE x (1/2N) IMDCT pairing.
        let n = 128;
        let mut half = [0.0_f32; 128];
        super::sine_half(&mut half);
        let lh = &half;
        let frame0: Vec<f32> = (0..n)
            .map(|i| ((i * 53 % 89) as f32 - 44.0) / 44.0)
            .collect();
        let frame1: Vec<f32> = (0..n)
            .map(|i| ((i * 29 % 67) as f32 - 33.0) / 33.0)
            .collect();
        let mut scratch = FftScratch::new();
        let mut delay = vec![0.0_f32; n];
        let mut prev = vec![0.0_f32; n];
        let mut reconstructed = Vec::new();
        for cur in [&frame0, &frame1] {
            let mut input = prev.clone();
            input.extend_from_slice(cur);
            // Window with the first n entries of the long sine half, which
            // for this test size is a valid PB pair on its own scale.
            let mut windowed = vec![0.0_f32; 2 * n];
            for i in 0..2 * n {
                let w = if i < n { lh[i] } else { lh[n - 1 - (i - n)] };
                windowed[i] = input[i] * w;
            }
            let mut spectrum = vec![0.0_f32; n];
            let mut time = vec![0.0_f32; 2 * n];
            mdct(&windowed, &mut spectrum, &mut scratch)?;
            imdct(&spectrum, &mut time, &mut scratch)?;
            for i in 0..n {
                let w = lh[i];
                reconstructed.push(delay[i] + time[i] * w);
            }
            for i in 0..n {
                delay[i] = time[n + i] * lh[n - 1 - i];
            }
            prev = cur.clone();
        }
        for (i, got) in reconstructed.iter().skip(n).enumerate() {
            assert!(
                (got - frame0[i]).abs() < 1e-3,
                "sample {i}: got {got}, want {}",
                frame0[i]
            );
        }
        Ok(())
    }

    #[test]
    fn window_halves_satisfy_princen_bradley() {
        let w = WindowHalves::new();
        for half in [&w.sine_long, &w.kbd_long] {
            for k in 0..half.len() {
                let sum = f64::from(
                    half[k] * half[k] + half[half.len() - 1 - k] * half[half.len() - 1 - k],
                );
                assert!((sum - 1.0).abs() < 1e-5, "PB violated at {k}: {sum}");
            }
        }
        for half in [&w.sine_short, &w.kbd_short] {
            for k in 0..half.len() {
                let sum = f64::from(
                    half[k] * half[k] + half[half.len() - 1 - k] * half[half.len() - 1 - k],
                );
                assert!((sum - 1.0).abs() < 1e-5, "short PB violated at {k}: {sum}");
            }
        }
        assert!((w.sine_long[0]).abs() < 0.01);
        assert!((w.sine_long[1023] - 1.0).abs() < 0.01);
    }
}
