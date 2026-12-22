//! MDCT analysis/synthesis and Vorbis window shapes (Vorbis I §4.3.1, §4.3.8).
//!
//! The forward transform uses the definition
//! `X[k] = (4/N) * sum_i x[i] * w[i] * cos((2*pi/N)(i + 0.5 + N/4)(k + 0.5))`
//! with `N` time samples and `N/2` spectral values. It is the exact transpose
//! (up to the `4/N` scale) of the decoder IMDCT
//! `y[i] = sum_k X[k] * cos((2*pi/N)(i + 0.5 + N/4)(k + 0.5))`, so analysis
//! and synthesis windows that match reconstruct the signal under overlap-add.
//!
//! Window shapes follow the packet window flags: a curve
//! `sin(pi/2 * sin^2(pi/2 * (i+0.5)/half))` over a half block, with
//! transition windows that are zero, sloped over a short half block, or flat
//! one depending on the neighbouring block sizes. The direct IMDCT here is
//! the reusable synthesis primitive for a future Vorbis decoder; the encoder
//! path itself only needs the forward transform.

use std::io;

/// Left-half window curve for a block of `blocksize` samples.
fn window_curve(blocksize: usize) -> Vec<f32> {
    let half = blocksize / 2;
    let mut curve = Vec::new();
    for i in 0..half {
        let frac = std::f64::consts::FRAC_PI_2
            * (f64::from(u32::try_from(i).unwrap_or(u32::MAX)) + 0.5)
            / f64::from(u32::try_from(half).unwrap_or(u32::MAX));
        let value = (std::f64::consts::FRAC_PI_2 * frac.sin().powi(2)).sin();
        curve.push(crate::bitpack::f32_from_f64(value));
    }
    curve
}

/// Forward/inverse MDCT tables for one block size.
pub struct Mdct {
    blocksize: usize,
    half: usize,
    /// `cos_table[k * blocksize + i]`.
    cos_table: Vec<f32>,
    curve: Vec<f32>,
}

impl Mdct {
    /// Builds tables for `blocksize` (a power of two, at least 16).
    ///
    /// # Errors
    ///
    /// Returns an error if `blocksize` is not a supported power of two or
    /// the table reservation fails.
    pub fn new(blocksize: usize) -> io::Result<Self> {
        if !blocksize.is_power_of_two() || blocksize < 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "MDCT blocksize must be a power of two >= 16",
            ));
        }
        let half = blocksize / 2;
        let table_len = blocksize
            .checked_mul(half)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "MDCT table overflow"))?;
        let mut cos_table = Vec::new();
        cos_table
            .try_reserve_exact(table_len)
            .map_err(io::Error::from)?;
        let two_pi_over_n = 2.0 * std::f64::consts::PI / f64_from_usize(blocksize);
        let quarter = f64_from_usize(blocksize) / 4.0;
        cos_table.resize(table_len, 0.0_f32);
        for k in 0..half {
            let kf = f64_from_usize(k) + 0.5;
            for i in 0..blocksize {
                let angle = two_pi_over_n * (f64_from_usize(i) + 0.5 + quarter) * kf;
                let index = k * blocksize + i;
                if let Some(slot) = cos_table.get_mut(index) {
                    *slot = crate::bitpack::f32_from_f64(angle.cos());
                }
            }
        }
        let curve = window_curve(blocksize);
        Ok(Self {
            blocksize,
            half,
            cos_table,
            curve,
        })
    }

    /// Time-domain block length.
    #[must_use]
    pub fn blocksize(&self) -> usize {
        self.blocksize
    }

    /// Number of spectral values (`blocksize / 2`).
    #[must_use]
    pub fn half(&self) -> usize {
        self.half
    }

    /// Left-half window curve for this block size.
    #[must_use]
    pub fn window_curve(&self) -> &[f32] {
        &self.curve
    }

    /// Forward MDCT of the already-windowed `input` (length `blocksize`)
    /// into `out` (length `half`), scaled by `4 / blocksize` so the pair
    /// with the unscaled decoder IMDCT reconstructs at unity gain.
    pub fn forward(&self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.blocksize);
        debug_assert_eq!(out.len(), self.half);
        let scale = 4.0_f32 / blocksize_to_f32(self.blocksize);
        for (k, slot) in out.iter_mut().enumerate() {
            let row_start = k * self.blocksize;
            let mut sum = 0.0_f32;
            for (i, &sample) in input.iter().enumerate() {
                let coeff = self.cos_table.get(row_start + i).copied().unwrap_or(0.0);
                sum += sample * coeff;
            }
            *slot = sum * scale;
        }
    }

    /// Direct IMDCT (decoder convention, unscaled) of `spec` (length `half`)
    /// into `out` (length `blocksize`).
    pub fn imdct(&self, spec: &[f32], out: &mut [f32]) {
        debug_assert_eq!(spec.len(), self.half);
        debug_assert_eq!(out.len(), self.blocksize);
        for slot in out.iter_mut() {
            *slot = 0.0;
        }
        for (k, &value) in spec.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            let row_start = k * self.blocksize;
            for (i, slot) in out.iter_mut().enumerate() {
                let coeff = self.cos_table.get(row_start + i).copied().unwrap_or(0.0);
                *slot += value * coeff;
            }
        }
    }
}

fn blocksize_to_f32(blocksize: usize) -> f32 {
    crate::bitpack::f32_from_u32(u32::try_from(blocksize).unwrap_or(u32::MAX))
}

fn f64_from_usize(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

/// Window curves for the short/long block pair. [`Windows::fill`] produces
/// the analysis window for one block, which equals the synthesis window the
/// decoder applies during overlap-add.
pub struct Windows<'a> {
    /// Left-half curve for short blocks.
    pub short_curve: &'a [f32],
    /// Left-half curve for long blocks.
    pub long_curve: &'a [f32],
    /// Short block size in samples.
    pub bs_short: usize,
    /// Long block size in samples.
    pub bs_long: usize,
}

impl<'a> Windows<'a> {
    /// Bundles the curves and sizes of a short/long MDCT pair.
    #[must_use]
    pub fn new(short: &'a Mdct, long: &'a Mdct) -> Self {
        Self {
            short_curve: short.window_curve(),
            long_curve: long.window_curve(),
            bs_short: short.blocksize(),
            bs_long: long.blocksize(),
        }
    }

    /// Fills `window` (length = current block size) with the analysis
    /// window for a block whose neighbours are short/long per the flags:
    ///
    /// - same-size neighbours: the full symmetric curve for this block size;
    /// - short block next to a long block: the full short curve;
    /// - long block next to a short block: zero up to `(long-short)/4`,
    ///   then the short curve slope, then flat one (mirrored on the right).
    pub fn fill(&self, window: &mut [f32], prev_long: bool, cur_long: bool, next_long: bool) {
        let bs_short = self.bs_short;
        let bs_long = self.bs_long;
        let short_curve = self.short_curve;
        let long_curve = self.long_curve;
        let blocksize = if cur_long { bs_long } else { bs_short };
        let half = blocksize / 2;
        let curve: &[f32] = if cur_long { long_curve } else { short_curve };
        for slot in window.iter_mut() {
            *slot = 0.0;
        }
        // Left half.
        if cur_long && prev_long != cur_long {
            // Long after short (`prev_long == false` here since cur is long
            // and the flags differ): zero, short slope at offset, unity.
            let offset = (bs_long - bs_short) / 4;
            let slope_end = offset + bs_short / 2;
            for (i, slot) in window.iter_mut().enumerate().take(half) {
                *slot = if i < offset {
                    0.0
                } else if i < slope_end {
                    short_curve.get(i - offset).copied().unwrap_or(1.0)
                } else {
                    1.0
                };
            }
        } else {
            for (i, slot) in window.iter_mut().enumerate().take(half) {
                *slot = curve.get(i).copied().unwrap_or(1.0);
            }
        }
        // Right half.
        if cur_long && next_long != cur_long {
            // Long before short: unity, reversed short slope, then zero.
            let offset = (bs_long - bs_short) / 4;
            let slope_end = offset + bs_short / 2;
            for (j, slot) in window.iter_mut().skip(half).enumerate() {
                *slot = if j < offset {
                    1.0
                } else if j < slope_end {
                    let short_index = bs_short / 2 - 1 - (j - offset);
                    short_curve.get(short_index).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
            }
        } else {
            for (j, slot) in window.iter_mut().skip(half).enumerate() {
                let curve_index = half - 1 - j;
                *slot = curve.get(curve_index).copied().unwrap_or(0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Overlap-adds two consecutive blocks the way the decoder does,
    /// returning the samples of the second block's output segment.
    fn synth_segment(
        windows: &Windows<'_>,
        prev_tail: &[f32],
        cur_time: &[f32],
        bs_prev: usize,
        bs_cur: usize,
    ) -> Vec<f32> {
        // Mirror of the decoder synthesis cases.
        let bs_short = windows.bs_short;
        let bs_long = windows.bs_long;
        let short_curve = windows.short_curve;
        let long_curve = windows.long_curve;
        let prev_long = bs_prev == bs_long;
        let cur_long = bs_cur == bs_long;
        let seg_len = (bs_prev + bs_cur) / 4;
        let mut out = vec![0.0_f32; seg_len];
        let win: &[f32] = if cur_long && prev_long {
            long_curve
        } else {
            short_curve
        };
        if prev_long == cur_long {
            for (i, slot) in out.iter_mut().take(bs_cur / 2).enumerate() {
                let w_prev = win.get(bs_cur / 2 - 1 - i).copied().unwrap_or(0.0);
                let w_cur = win.get(i).copied().unwrap_or(0.0);
                *slot = prev_tail.get(i).copied().unwrap_or(0.0) * w_prev
                    + cur_time.get(i).copied().unwrap_or(0.0) * w_cur;
            }
        } else if prev_long && !cur_long {
            let start = (bs_long - bs_short) / 4;
            let end = start + bs_short / 2;
            out[..start].copy_from_slice(&prev_tail[..start]);
            for (offset, slot) in out.iter_mut().skip(start).enumerate() {
                let i = offset;
                if start + i < end {
                    let w_prev = win.get(bs_short / 2 - 1 - i).copied().unwrap_or(0.0);
                    let w_cur = win.get(i).copied().unwrap_or(0.0);
                    *slot = prev_tail.get(start + i).copied().unwrap_or(0.0) * w_prev
                        + cur_time.get(i).copied().unwrap_or(0.0) * w_cur;
                }
            }
        } else {
            let start = (bs_long - bs_short) / 4;
            let end = start + bs_short / 2;
            for (i, slot) in out.iter_mut().take(bs_short / 2).enumerate() {
                let w_prev = win.get(bs_short / 2 - 1 - i).copied().unwrap_or(0.0);
                let w_cur = win.get(i).copied().unwrap_or(0.0);
                *slot = prev_tail.get(i).copied().unwrap_or(0.0) * w_prev
                    + cur_time.get(start + i).copied().unwrap_or(0.0) * w_cur;
            }
            out[bs_short / 2..].copy_from_slice(&cur_time[end..bs_long / 2]);
        }
        out
    }

    fn roundtrip_blocks(sizes: &[usize], samples: &[f32]) -> io::Result<Vec<f32>> {
        // Small sizes keep the direct tables tiny. Timeline starts at
        // -(first/2); each block segment is extracted by the same output
        // tiling the encoder uses: segment starts advance by the previous
        // segment length, with the transition offsets from synthesis.
        let bs_short = 64_usize;
        let bs_long = 256_usize;
        let short = Mdct::new(bs_short)?;
        let long = Mdct::new(bs_long)?;
        let windows = Windows::new(&short, &long);
        let i64_of = |value: usize| i64::try_from(value).unwrap_or(i64::MAX);
        let is_long = |size: usize| size == bs_long;
        let total = samples.len();
        let sample_at = |timeline: i64| -> f32 {
            let index = usize::try_from(timeline).ok();
            match index {
                Some(index) if index < total => samples[index],
                _ => 0.0,
            }
        };
        let mut output_start: i64 = -i64_of(sizes[0]) / 2;
        let mut prev_size = sizes[0];
        let mut prev_tail: Vec<f32> = vec![0.0; sizes[0] / 2];
        let mut rendered: Vec<f32> = Vec::new();
        let mut segment_start_timeline: i64 = output_start;
        for (index, &size) in sizes.iter().enumerate() {
            let cur_long = is_long(size);
            let prev_long = if index == 0 {
                cur_long
            } else {
                is_long(prev_size)
            };
            let next_long = if index + 1 < sizes.len() {
                is_long(sizes[index + 1])
            } else {
                cur_long
            };
            let seg_start = if index == 0 {
                output_start
            } else if prev_long && !cur_long {
                segment_start_timeline + i64_of(bs_long - bs_short) / 4
            } else if !prev_long && cur_long {
                segment_start_timeline - i64_of(bs_long - bs_short) / 4
            } else {
                segment_start_timeline
            };
            let mut segment = vec![0.0_f32; size];
            for (i, slot) in segment.iter_mut().enumerate() {
                *slot = sample_at(seg_start + i64_of(i));
            }
            let mut window = vec![0.0_f32; size];
            windows.fill(&mut window, prev_long, cur_long, next_long);
            for (sample, &w) in segment.iter_mut().zip(&window) {
                *sample *= w;
            }
            let mdct = if cur_long { &long } else { &short };
            let mut spec = vec![0.0_f32; size / 2];
            mdct.forward(&segment, &mut spec);
            let mut time = vec![0.0_f32; size];
            mdct.imdct(&spec, &mut time);
            let segment_out = synth_segment(&windows, &prev_tail, &time, prev_size, size);
            if index > 0 {
                rendered.extend_from_slice(&segment_out);
            }
            prev_tail = time[size / 2..].to_vec();
            let seg_len = (prev_size + size) / 4;
            output_start += i64_of(seg_len);
            segment_start_timeline = output_start;
            prev_size = size;
        }
        Ok(rendered)
    }

    fn f32_of(index: usize) -> f32 {
        crate::bitpack::f32_from_u32(u32::try_from(index).unwrap_or(u32::MAX))
    }

    #[test]
    fn equal_long_blocks_reconstruct() -> io::Result<()> {
        let samples: Vec<f32> = (0..512)
            .map(|i| (f32_of(i) * 0.05).sin() * 0.7 + (f32_of(i) * 0.21).cos() * 0.2)
            .collect();
        let out = roundtrip_blocks(&[256, 256, 256, 256, 256], &samples)?;
        assert_eq!(out.len(), 512);
        for (index, (&expected, &actual)) in samples.iter().zip(&out).enumerate() {
            assert!(
                (expected - actual).abs() < 1e-3,
                "sample {index}: expected {expected}, got {actual}"
            );
        }
        Ok(())
    }

    #[test]
    fn transition_blocks_reconstruct() -> io::Result<()> {
        let samples: Vec<f32> = (0..2048)
            .map(|i| {
                let click = if (1000..1010).contains(&i) { 0.8 } else { 0.0 };
                (f32_of(i) * 0.04).sin() * 0.5 + click
            })
            .collect();
        // Long, long, eight shorts (one long hop), long, long.
        let sizes = [
            256, 256, 64, 64, 64, 64, 64, 64, 64, 64, 256, 256, 256, 256, 256, 256,
        ];
        let out = roundtrip_blocks(&sizes, &samples)?;
        // Rendered length: sum of segment lengths minus the priming segment.
        let expected_len = samples.len().min(out.len());
        assert!(out.len() >= 1024, "rendered {} samples", out.len());
        let mut max_err = 0.0_f32;
        for (&expected, &actual) in samples[..expected_len].iter().zip(&out) {
            max_err = max_err.max((expected - actual).abs());
        }
        assert!(max_err < 5e-3, "transition reconstruction error {max_err}");
        Ok(())
    }

    #[test]
    fn window_curve_endpoints() {
        let curve = window_curve(256);
        assert_eq!(curve.len(), 128);
        assert!(curve[0] < 0.01, "curve starts near zero: {}", curve[0]);
        assert!(curve[127] > 0.999, "curve ends near one: {}", curve[127]);
        // Monotonically non-decreasing.
        assert!(curve.windows(2).all(|pair| pair[0] <= pair[1] + 1e-6));
    }
}
