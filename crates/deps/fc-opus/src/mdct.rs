//! FFT-folded CELT MDCT/IMDCT (`O(N log N)` time, `O(N)` twiddles, `R-MEM-07`).
//!
//! Uses a mixed-radix complex FFT (`N/4` in `{60, 120, 240, 480}`, factored as
//! powers of 2/4 times 3 and 5) matching RFC 6716 `celt/mdct.c` float scaling
//! and windowing exactly.
//!
//! Derived from RFC 6716 Appendix A (Simplified BSD License; Copyright (c)
//! 2007-2012 IETF Trust, CSIRO, Xiph.Org Foundation, Jean-Marc Valin).

use std::f32::consts::TAU;

use crate::celt_tables::{OVERLAP, WINDOW120};

const MAX_MDCT_N: usize = 1920;
const MAX_FFT_N: usize = MAX_MDCT_N / 4; // 480

#[derive(Clone, Copy, Default)]
struct Cpx {
    r: f32,
    i: f32,
}

impl Cpx {
    #[inline]
    const fn new(r: f32, i: f32) -> Self {
        Self { r, i }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.r + o.r, self.i + o.i)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.r - o.r, self.i - o.i)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.r * o.r - self.i * o.i, self.r * o.i + self.i * o.r)
    }
}

/// Precomputed `O(N)` twiddles for CELT 48 kHz MDCT/IMDCT (`shift` 0..=3).
pub(crate) struct CeltMdct {
    /// `cos(2*pi*i/1920)` for `i in 0..=480`.
    trig: [f32; MAX_FFT_N + 1],
    /// `exp(-2*pi*i*k/480)` for `k in 0..480`.
    fft_tw: [Cpx; MAX_FFT_N],
    /// Precomputed 5-point DFT twiddle constants.
    w5_1: Cpx,
    w5_2: Cpx,
    /// Precomputed 3-point DFT imaginary factor (`sin(-2*pi/3)`).
    w3_im: f32,
}

impl CeltMdct {
    /// Builds the `O(N)` twiddle tables (~5.8 KB total).
    #[must_use]
    pub(crate) fn new() -> Self {
        let mut trig = [0.0_f32; MAX_FFT_N + 1];
        for (i, slot) in trig.iter_mut().enumerate() {
            let angle = f64::from(u32::try_from(i).unwrap_or(0)) * std::f64::consts::TAU / 1920.0;
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = angle.cos() as f32;
            }
        }
        let mut fft_tw = [Cpx::default(); MAX_FFT_N];
        for (k, slot) in fft_tw.iter_mut().enumerate() {
            let angle = -f64::from(u32::try_from(k).unwrap_or(0)) * std::f64::consts::TAU / 480.0;
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = Cpx::new(angle.cos() as f32, angle.sin() as f32);
            }
        }
        let a5 = -std::f64::consts::TAU / 5.0;
        #[allow(clippy::cast_possible_truncation)]
        let w5_1 = Cpx::new(a5.cos() as f32, a5.sin() as f32);
        #[allow(clippy::cast_possible_truncation)]
        let w5_2 = Cpx::new((2.0 * a5).cos() as f32, (2.0 * a5).sin() as f32);
        #[allow(clippy::cast_possible_truncation)]
        let w3_im = (-std::f64::consts::TAU / 3.0).sin() as f32;
        Self {
            trig,
            fft_tw,
            w5_1,
            w5_2,
            w3_im,
        }
    }

    /// Computes a mixed-radix complex FFT (forward scales by `1/n`, inverse by `1`).
    fn fft_exec(
        &self,
        input: &[Cpx],
        output: &mut [Cpx],
        n: usize,
        inverse: bool,
        scratch: &mut [Cpx],
    ) {
        // Factor sequences matching static_modes_float.h (all products equal `n`).
        let factors: &[usize] = match n {
            480 => &[4, 4, 2, 3, 5],
            240 => &[4, 4, 3, 5],
            120 => &[4, 2, 3, 5],
            60 => &[4, 3, 5],
            _ => return,
        };
        let fstep = MAX_FFT_N / n;
        let inv_scale = if inverse {
            1.0_f32
        } else {
            #[allow(clippy::cast_precision_loss)]
            {
                1.0_f32 / (n as f32)
            }
        };

        // Recursive decimation-in-time via iterative ping-pong would be longer;
        // explicit depth-<=5 recursion on slices uses zero heap allocation.
        for (o, &x) in output[..n].iter_mut().zip(&input[..n]) {
            *o = Cpx::new(x.r * inv_scale, x.i * inv_scale);
        }
        self.fft_rec(output, scratch, n, 1, factors, fstep, inverse);
    }

    fn twiddle(&self, idx: usize, inverse: bool) -> Cpx {
        let t = self.fft_tw[idx % MAX_FFT_N];
        if inverse { Cpx::new(t.r, -t.i) } else { t }
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "recursive mixed-radix FFT butterfly matching RFC 6716 kiss_fft"
    )]
    fn fft_rec(
        &self,
        data: &mut [Cpx],
        scratch: &mut [Cpx],
        n: usize,
        _stride: usize,
        factors: &[usize],
        fstep: usize,
        inverse: bool,
    ) {
        let Some((&p, rest)) = factors.split_first() else {
            return;
        };
        let m = n / p;
        // Deinterleave into `scratch` as p contiguous blocks of length m.
        for i in 0..m {
            for j in 0..p {
                scratch[j * m + i] = data[i * p + j];
            }
        }
        if !rest.is_empty() {
            for j in 0..p {
                let off = j * m;
                self.fft_rec(
                    &mut scratch[off..off + m],
                    &mut data[off..off + m],
                    m,
                    1,
                    rest,
                    fstep * p,
                    inverse,
                );
            }
        }
        let sgn = if inverse { -1.0_f32 } else { 1.0_f32 };
        match p {
            2 => {
                for k in 0..m {
                    let a = scratch[k];
                    let b = scratch[m + k].mul(self.twiddle(k * fstep, inverse));
                    data[k] = a.add(b);
                    data[m + k] = a.sub(b);
                }
            }
            3 => {
                let im = self.w3_im * sgn;
                for k in 0..m {
                    let z0 = scratch[k];
                    let z1 = scratch[m + k].mul(self.twiddle(k * fstep, inverse));
                    let z2 = scratch[2 * m + k].mul(self.twiddle(2 * k * fstep, inverse));
                    let s1 = z1.add(z2);
                    let d1 = z1.sub(z2);
                    let mid = Cpx::new(z0.r - 0.5 * s1.r, z0.i - 0.5 * s1.i);
                    let rot = Cpx::new(-d1.i * im, d1.r * im);
                    data[k] = z0.add(s1);
                    data[m + k] = mid.add(rot);
                    data[2 * m + k] = mid.sub(rot);
                }
            }
            4 => {
                for k in 0..m {
                    let z0 = scratch[k];
                    let z1 = scratch[m + k].mul(self.twiddle(k * fstep, inverse));
                    let z2 = scratch[2 * m + k].mul(self.twiddle(2 * k * fstep, inverse));
                    let z3 = scratch[3 * m + k].mul(self.twiddle(3 * k * fstep, inverse));
                    let s0 = z0.add(z2);
                    let s1 = z0.sub(z2);
                    let s2 = z1.add(z3);
                    let s3 = z1.sub(z3);
                    let rs3 = if inverse {
                        Cpx::new(-s3.i, s3.r)
                    } else {
                        Cpx::new(s3.i, -s3.r)
                    };
                    data[k] = s0.add(s2);
                    data[m + k] = s1.add(rs3);
                    data[2 * m + k] = s0.sub(s2);
                    data[3 * m + k] = s1.sub(rs3);
                }
            }
            5 => {
                let ya = Cpx::new(self.w5_1.r, self.w5_1.i * sgn);
                let yb = Cpx::new(self.w5_2.r, self.w5_2.i * sgn);
                for k in 0..m {
                    let z0 = scratch[k];
                    let z1 = scratch[m + k].mul(self.twiddle(k * fstep, inverse));
                    let z2 = scratch[2 * m + k].mul(self.twiddle(2 * k * fstep, inverse));
                    let z3 = scratch[3 * m + k].mul(self.twiddle(3 * k * fstep, inverse));
                    let z4 = scratch[4 * m + k].mul(self.twiddle(4 * k * fstep, inverse));
                    let s1 = z1.add(z4);
                    let s2 = z2.add(z3);
                    let d1 = z1.sub(z4);
                    let d2 = z2.sub(z3);
                    data[k] = z0.add(s1).add(s2);
                    let c1 = Cpx::new(
                        z0.r + s1.r * ya.r + s2.r * yb.r,
                        z0.i + s1.i * ya.r + s2.i * yb.r,
                    );
                    let c2 = Cpx::new(
                        z0.r + s1.r * yb.r + s2.r * ya.r,
                        z0.i + s1.i * yb.r + s2.i * ya.r,
                    );
                    let i1 = Cpx::new(-(d1.i * ya.i + d2.i * yb.i), d1.r * ya.i + d2.r * yb.i);
                    let i2 = Cpx::new(-(d1.i * yb.i - d2.i * ya.i), d1.r * yb.i - d2.r * ya.i);
                    data[m + k] = c1.add(i1);
                    data[4 * m + k] = c1.sub(i1);
                    data[2 * m + k] = c2.add(i2);
                    data[3 * m + k] = c2.sub(i2);
                }
            }
            _ => {}
        }
    }

    /// Forward CELT MDCT matching RFC 6716 `clt_mdct_forward` (float mode).
    ///
    /// `input` must have length `>= N2 + OVERLAP`; writes `N2` interleaved
    /// coefficients into `output` with `stride`.
    pub(crate) fn forward(&self, input: &[f32], output: &mut [f32], shift: usize, stride: usize) {
        let n = MAX_MDCT_N >> shift;
        let n2 = n >> 1;
        let n4 = n >> 2;
        #[allow(clippy::cast_precision_loss)]
        let sine = TAU * 0.125_f32 / (n as f32);

        let mut f = [Cpx::default(); MAX_FFT_N];
        let mut fft_out = [Cpx::default(); MAX_FFT_N];
        let mut scratch = [Cpx::default(); MAX_FFT_N];

        // Window, shuffle, fold.
        let half_ov = OVERLAP / 2;
        let mut xp1 = half_ov;
        let mut xp2 = n2 - 1 + half_ov;
        let mut wp1 = half_ov;
        let mut wp2 = half_ov - 1;
        let mut i = 0_usize;
        while i < OVERLAP / 4 {
            let re = WINDOW120[wp2] * input[xp1 + n2] + WINDOW120[wp1] * input[xp2];
            let im = WINDOW120[wp1] * input[xp1] - WINDOW120[wp2] * input[xp2 - n2];
            f[i] = Cpx::new(re, im);
            xp1 += 2;
            xp2 -= 2;
            wp1 += 2;
            wp2 = wp2.saturating_sub(2);
            i += 1;
        }
        while i < n4 - OVERLAP / 4 {
            f[i] = Cpx::new(input[xp2], input[xp1]);
            xp1 += 2;
            xp2 -= 2;
            i += 1;
        }
        wp1 = 0;
        wp2 = OVERLAP - 1;
        while i < n4 {
            let re = -WINDOW120[wp1] * input[xp1 - n2] + WINDOW120[wp2] * input[xp2];
            let im = WINDOW120[wp2] * input[xp1] + WINDOW120[wp1] * input[xp2 + n2];
            f[i] = Cpx::new(re, im);
            xp1 += 2;
            xp2 -= 2;
            wp1 += 2;
            wp2 = wp2.saturating_sub(2);
            i += 1;
        }

        // Pre-rotation.
        for (k, slot) in f[..n4].iter_mut().enumerate() {
            let tc = self.trig[k << shift];
            let ts = self.trig[(n4 - k) << shift];
            let yr = -slot.r * tc - slot.i * ts;
            let yi = -slot.i * tc + slot.r * ts;
            *slot = Cpx::new(yr + yi * sine, yi - yr * sine);
        }

        // N/4 complex FFT (scales by 1/N4 = 4/N).
        self.fft_exec(&f[..n4], &mut fft_out[..n4], n4, false, &mut scratch[..n4]);

        // Post-rotation into strided output.
        for (k, &fp) in fft_out[..n4].iter().enumerate() {
            let tc = self.trig[k << shift];
            let ts = self.trig[(n4 - k) << shift];
            let yr = fp.i * ts + fp.r * tc;
            let yi = fp.r * ts - fp.i * tc;
            output[k * 2 * stride] = yr - yi * sine;
            output[(n2 - 1 - 2 * k) * stride] = yi + yr * sine;
        }
    }

    /// Backward CELT MDCT matching RFC 6716 `clt_mdct_backward` (float mode).
    ///
    /// Reads `N2` strided coefficients from `input` and performs overlap-add
    /// into `output[0..OVERLAP]` and overwrites `output[OVERLAP..N2 + OVERLAP]`.
    pub(crate) fn backward(&self, input: &[f32], output: &mut [f32], shift: usize, stride: usize) {
        let n = MAX_MDCT_N >> shift;
        let n2 = n >> 1;
        let n4 = n >> 2;
        #[allow(clippy::cast_precision_loss)]
        let sine = TAU * 0.125_f32 / (n as f32);

        let mut f2 = [Cpx::default(); MAX_FFT_N];
        let mut f = [Cpx::default(); MAX_FFT_N];
        let mut scratch = [Cpx::default(); MAX_FFT_N];

        // Pre-rotate.
        for (k, slot) in f2[..n4].iter_mut().enumerate() {
            let x1 = input[k * 2 * stride];
            let x2 = input[(n2 - 1 - 2 * k) * stride];
            let tc = self.trig[k << shift];
            let ts = self.trig[(n4 - k) << shift];
            let yr = -x2 * tc + x1 * ts;
            let yi = -x2 * ts - x1 * tc;
            *slot = Cpx::new(yr - yi * sine, yi + yr * sine);
        }

        // Inverse N/4 complex FFT (unscaled).
        self.fft_exec(&f2[..n4], &mut f[..n4], n4, true, &mut scratch[..n4]);

        // Post-rotate.
        for (k, slot) in f[..n4].iter_mut().enumerate() {
            let tc = self.trig[k << shift];
            let ts = self.trig[(n4 - k) << shift];
            let yr = slot.r * tc - slot.i * ts;
            let yi = slot.i * tc + slot.r * ts;
            *slot = Cpx::new(yr - yi * sine, yi + yr * sine);
        }

        // De-shuffle into real buffer `mid[0..N2]`.
        let mut mid = [0.0_f32; MAX_MDCT_N / 2];
        for k in 0..n4 {
            mid[2 * k] = -f[k].r;
            mid[2 * k + 1] = f[n4 - 1 - k].i;
        }

        // Mirror + window + overlap-add (shifted safely by `base = (n2 - OVERLAP) / 2`).
        let base = (n2 - OVERLAP) / 2;
        let flat = n4 - OVERLAP / 2;

        // Left half.
        for i in 0..flat {
            output[n2 - 1 - i - base] = mid[n4 - 1 - i];
        }
        for k in 0..(OVERLAP / 2) {
            let x1 = mid[n4 - 1 - flat - k];
            let w1 = WINDOW120[k];
            let w2 = WINDOW120[OVERLAP - 1 - k];
            output[flat + k - base] += -w1 * x1;
            output[n2 - 1 - flat - k - base] += w2 * x1;
        }

        // Right half.
        for i in 0..flat {
            output[n2 + i - base] = mid[n4 + i];
        }
        for k in 0..(OVERLAP / 2) {
            let x2 = mid[n4 + flat + k];
            let w1 = WINDOW120[k];
            let w2 = WINDOW120[OVERLAP - 1 - k];
            output[n - 1 - flat - k - base] = w1 * x2;
            output[n2 + flat + k - base] = w2 * x2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_direct_dft_all_celt_sizes() {
        let mdct = CeltMdct::new();
        for &n in &[60_usize, 120, 240, 480] {
            let mut input = vec![Cpx::default(); n];
            for (k, x) in input.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let t = k as f32;
                *x = Cpx::new((t * 0.17).sin(), (t * 0.29).cos());
            }
            let mut out = vec![Cpx::default(); n];
            let mut back = vec![Cpx::default(); n];
            let mut scratch = vec![Cpx::default(); n];
            mdct.fft_exec(&input, &mut out, n, false, &mut scratch);
            mdct.fft_exec(&out, &mut back, n, true, &mut scratch);
            let mut max_err = 0.0_f32;
            for (a, b) in input.iter().zip(&back) {
                max_err = max_err.max((a.r - b.r).abs()).max((a.i - b.i).abs());
            }
            assert!(max_err < 1e-4, "n={n} roundtrip max_err={max_err}");

            // Spot-check bin 1 and bin 7 against direct DFT.
            for k in [0_usize, 1, 7, n - 3] {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (j, x) in input.iter().enumerate() {
                    #[allow(clippy::cast_precision_loss)]
                    let ang = -std::f64::consts::TAU * ((k * j) as f64) / (n as f64);
                    re += f64::from(x.r) * ang.cos() - f64::from(x.i) * ang.sin();
                    im += f64::from(x.r) * ang.sin() + f64::from(x.i) * ang.cos();
                }
                #[allow(clippy::cast_precision_loss)]
                let scale = 1.0 / (n as f64);
                #[allow(clippy::cast_possible_truncation)]
                let err = (out[k].r - (re * scale) as f32)
                    .abs()
                    .max((out[k].i - (im * scale) as f32).abs());
                assert!(err < 1e-5, "n={n} k={k} dft err={err}");
            }
        }
    }

    #[test]
    fn tdac_exact_reconstruction_all_frame_sizes() {
        let mdct = CeltMdct::new();
        for shift in 0..=3 {
            let n = MAX_MDCT_N >> shift;
            let frame = n / 2; // 960, 480, 240, 120
            let total_frames = 8;
            let total_len = frame * total_frames;
            let mut signal = vec![0.0_f32; total_len + OVERLAP];
            for (i, s) in signal.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32;
                *s = 0.5 * (t * 0.057).sin() + 0.3 * (t * 0.193).cos();
            }
            let mut freq = vec![0.0_f32; frame];
            let mut x = vec![0.0_f32; frame + OVERLAP];
            let mut overlap_mem = vec![0.0_f32; OVERLAP];
            let mut recon = vec![0.0_f32; total_len];

            for f in 0..total_frames {
                let start = f * frame;
                mdct.forward(&signal[start..start + frame + OVERLAP], &mut freq, shift, 1);
                x[..OVERLAP].fill(0.0);
                mdct.backward(&freq, &mut x, shift, 1);
                for j in 0..OVERLAP {
                    recon[start + j] = x[j] + overlap_mem[j];
                }
                recon[start + OVERLAP..start + frame].copy_from_slice(&x[OVERLAP..frame]);
                overlap_mem.copy_from_slice(&x[frame..frame + OVERLAP]);
            }

            // Delay is `OVERLAP` samples; compare steady-state frames.
            let mut max_err = 0.0_f32;
            for i in OVERLAP..total_len {
                let err = (recon[i] - signal[i]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(max_err < 1e-4, "frame={frame} TDAC max_err={max_err}");
        }
    }
}
