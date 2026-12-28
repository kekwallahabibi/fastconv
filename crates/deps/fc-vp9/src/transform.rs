//! Inverse transforms (spec §8.7): DCT butterflies, ADST, and WHT.
//! Values are carried in i64 internally; dequantized inputs and outputs fit
//! comfortably, and products with cos64 (≤16384) stay far from i64 limits.

use crate::consts::TX_ADST_DCT;
use crate::tables::COS64_LOOKUP;

/// Spec Round2(v, shift) = (v + (1 << (shift-1))) >> shift (arithmetic).
#[must_use]
pub(crate) fn round2(value: i64, shift: u32) -> i64 {
    if shift == 0 {
        value
    } else {
        (value + (1_i64 << (shift - 1))) >> shift
    }
}

fn brev(num_bits: u32, x: i32) -> i32 {
    let mut t = 0_i32;
    for i in 0..num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
    }
    t
}

fn cos64(angle: i32) -> i64 {
    let angle2 = angle & 127;
    if angle2 <= 32 {
        i64::from(COS64_LOOKUP[usize::try_from(angle2).unwrap_or(0)])
    } else if angle2 <= 64 {
        -i64::from(COS64_LOOKUP[usize::try_from(64 - angle2).unwrap_or(0)])
    } else if angle2 <= 96 {
        -i64::from(COS64_LOOKUP[usize::try_from(angle2 - 64).unwrap_or(0)])
    } else {
        i64::from(COS64_LOOKUP[usize::try_from(128 - angle2).unwrap_or(0)])
    }
}

fn sin64(angle: i32) -> i64 {
    cos64(angle - 32)
}

/// 1D transform workspace: `t` main array, `s` ADST scratch (spec §8.7.1.1).
#[derive(Debug, Clone, Copy)]
struct Tx1d {
    t: [i64; 32],
    s: [i64; 32],
}

impl Tx1d {
    fn new() -> Self {
        Self {
            t: [0; 32],
            s: [0; 32],
        }
    }

    // Butterfly temporaries use the spec §8.7.1.1 single-letter names.
    #[allow(clippy::many_single_char_names)]
    fn b(&mut self, a: usize, b: usize, angle: i32, flip: bool) {
        let (ta, tb) = (self.t[a], self.t[b]);
        let c = cos64(angle);
        let sn = sin64(angle);
        let x = round2(ta * c - tb * sn, 14);
        let y = round2(ta * sn + tb * c, 14);
        self.t[a] = x;
        self.t[b] = y;
        if flip {
            self.t.swap(a, b);
        }
    }

    fn h(&mut self, a: usize, b: usize, flip: bool) {
        // Spec §8.7.1.1: H(a,b,0) sets T[a]=x+y, T[b]=x-y with x=T[a],
        // y=T[b]; H(a,b,1) is H(b,a,0), so the sum lands in T[b] and the
        // difference (T[b]-T[a]) in T[a].
        if flip {
            let (x, y) = (self.t[b], self.t[a]);
            self.t[b] = x + y;
            self.t[a] = x - y;
        } else {
            let (x, y) = (self.t[a], self.t[b]);
            self.t[a] = x + y;
            self.t[b] = x - y;
        }
    }

    fn sb(&mut self, a: usize, b: usize, angle: i32, flip: bool) {
        let (ta, tb) = (self.t[a], self.t[b]);
        let c = cos64(angle);
        let sn = sin64(angle);
        self.s[a] = ta * c - tb * sn;
        self.s[b] = ta * sn + tb * c;
        if flip {
            self.s.swap(a, b);
        }
    }

    fn sh(&mut self, a: usize, b: usize) {
        let (sa, sb) = (self.s[a], self.s[b]);
        self.t[a] = round2(sa + sb, 14);
        self.t[b] = round2(sa - sb, 14);
    }

    // Permutation index loop mirrors the spec §8.7.1.2 walk.
    #[allow(clippy::needless_range_loop)]
    fn dct_permute(&mut self, n: u32) {
        let n0 = 1_usize << n;
        let copy = self.t;
        for i in 0..n0 {
            let src = brev(n, i32::try_from(i).unwrap_or(0));
            self.t[i] = copy[usize::try_from(src).unwrap_or(0)];
        }
    }

    /// Inverse ADST input permutation (§8.7.1.4).
    fn adst_in_permute(&mut self, n: u32) {
        let n0 = 1_usize << n;
        let n1 = 1_usize << (n - 1);
        let copy = self.t;
        for i in 0..n1 {
            self.t[2 * i] = copy[n0 - 1 - 2 * i];
            self.t[2 * i + 1] = copy[2 * i];
        }
    }

    /// Inverse ADST output permutation (§8.7.1.5).
    fn adst_out_permute(&mut self, n: u32) {
        let copy = self.t;
        if n == 4 {
            for a in 0..2 {
                for b in 0..2 {
                    for c in 0..2 {
                        for d in 0..2 {
                            let dst = 8 * a + 4 * b + 2 * c + d;
                            let src = 8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a;
                            self.t[dst] = copy[src];
                        }
                    }
                }
            }
        } else {
            for a in 0..2 {
                for b in 0..2 {
                    for c in 0..2 {
                        let dst = 4 * a + 2 * b + c;
                        let src = 4 * (c ^ b) + 2 * (b ^ a) + a;
                        self.t[dst] = copy[src];
                    }
                }
            }
        }
    }

    /// Inverse DCT (§8.7.1.3), in-place on the first 2^n entries of `t`.
    fn inv_dct(&mut self, n: u32) {
        let n0 = 1_usize << n;
        let n1 = 1_usize << (n - 1);
        let n2 = 1_usize << (n - 2);
        let n3 = if n >= 3 { 1_usize << (n - 3) } else { 0 };
        // Step 1.
        if n == 2 {
            self.b(0, 1, 16, true);
        } else {
            self.inv_dct(n - 1);
        }
        // Step 2.
        for i in 0..n2 {
            let idx = i32::try_from(n1 + i).unwrap_or(0);
            self.b(n1 + i, n0 - 1 - i, 32 - brev(5, idx), false);
        }
        // Step 3.
        if n >= 3 {
            for i in 0..n3 {
                for j in 0..2 {
                    self.h(n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j == 1);
                }
            }
        }
        // Step 4.
        if n == 5 {
            for i in 0..2 {
                for j in 0..2 {
                    self.b(
                        n0 - 5 + 3 - n2 * j - 4 * i,
                        n1 + 5 - 4 + n2 * j + 4 * i,
                        28 - 16 * i32::try_from(i).unwrap_or(0)
                            + 56 * i32::try_from(j).unwrap_or(0),
                        true,
                    );
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    self.h(n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, j & 1 == 1);
                }
            }
        }
        // Step 5.
        if n >= 4 {
            let imax = usize::from(n == 5);
            for i in 0..=imax {
                for j in 0..2 {
                    self.b(
                        n0 - (usize::try_from(n).unwrap_or(0)) + 2 - i - n2 * j,
                        n1 + (usize::try_from(n).unwrap_or(0)) - 3 + i + n2 * j,
                        24 + 48 * i32::try_from(j).unwrap_or(0),
                        true,
                    );
                }
            }
            let lim = (2 * usize::try_from(n).unwrap_or(0)).saturating_sub(7);
            for i in 0..=lim {
                for j in 0..2 {
                    self.h(n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, j & 1 == 1);
                }
            }
        }
        // Step 6.
        if n >= 3 {
            for i in 0..n3 {
                self.b(n0 - n3 - 1 - i, n1 + n3 + i, 16, true);
            }
        }
        // Step 7.
        for i in 0..n1 {
            self.h(i, n0 - 1 - i, false);
        }
    }

    fn inv_adst4(&mut self) {
        const SINPI_1_9: i64 = 5283;
        const SINPI_2_9: i64 = 9929;
        const SINPI_3_9: i64 = 13377;
        const SINPI_4_9: i64 = 15212;
        let (t0, t1, t2, t3) = (self.t[0], self.t[1], self.t[2], self.t[3]);
        let s0 = SINPI_1_9 * t0;
        let s1 = SINPI_2_9 * t0;
        let s2 = SINPI_3_9 * t1;
        let s3 = SINPI_4_9 * t2;
        let s4 = SINPI_1_9 * t2;
        let s5 = SINPI_2_9 * t3;
        let s6 = SINPI_4_9 * t3;
        let v = t0 - t2 + t3;
        let s7 = SINPI_3_9 * v;
        let x0 = s0 + s3 + s5;
        let x1 = s1 - s4 - s6;
        let x2 = s7;
        let x3 = s2;
        self.t[0] = round2(x0 + x3, 14);
        self.t[1] = round2(x1 + x3, 14);
        self.t[2] = round2(x2, 14);
        self.t[3] = round2(x0 + x1 - x3, 14);
    }

    fn inv_adst8(&mut self) {
        self.adst_in_permute(3);
        for i in 0..4 {
            self.sb(
                2 * i,
                1 + 2 * i,
                30 - 8 * i32::try_from(i).unwrap_or(0),
                true,
            );
        }
        for i in 0..4 {
            self.sh(i, 4 + i);
        }
        for i in 0..2 {
            self.sb(
                4 + 3 * i,
                5 + i,
                24 - 16 * i32::try_from(i).unwrap_or(0),
                true,
            );
        }
        for i in 0..2 {
            self.sh(4 + i, 6 + i);
        }
        for i in 0..2 {
            self.h(i, 2 + i, false);
        }
        for i in 0..2 {
            self.b(2 + 4 * i, 3 + 4 * i, 16, true);
        }
        self.adst_out_permute(3);
        for i in 0..4 {
            self.t[1 + 2 * i] = -self.t[1 + 2 * i];
        }
    }

    fn inv_adst16(&mut self) {
        self.adst_in_permute(4);
        for i in 0..8 {
            self.sb(
                2 * i,
                1 + 2 * i,
                31 - 4 * i32::try_from(i).unwrap_or(0),
                true,
            );
        }
        for i in 0..8 {
            self.sh(i, 8 + i);
        }
        for i in 0..4 {
            self.sb(
                8 + 2 * i,
                9 + 2 * i,
                28 - 16 * i32::try_from(i).unwrap_or(0),
                true,
            );
        }
        for i in 0..4 {
            self.sh(8 + i, 12 + i);
        }
        for i in 0..4 {
            self.h(i, 4 + i, false);
        }
        for i in 0..2 {
            for j in 0..2 {
                self.sb(
                    4 + 8 * i + 3 * j,
                    5 + 8 * i + j,
                    24 - 16 * i32::try_from(j).unwrap_or(0),
                    true,
                );
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.sh(4 + 8 * j + i, 6 + 8 * j + i);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.h(8 * j + i, 2 + 8 * j + i, false);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                let xorv = i32::try_from(i ^ j).unwrap_or(0);
                self.b(2 + 4 * j + 8 * i, 3 + 4 * j + 8 * i, 48 + 64 * xorv, false);
            }
        }
        self.adst_out_permute(4);
        for i in 0..2 {
            for j in 0..2 {
                let idx = 1 + 12 * j + 2 * i;
                self.t[idx] = -self.t[idx];
            }
        }
    }

    fn inv_adst(&mut self, n: u32) {
        match n {
            2 => self.inv_adst4(),
            3 => self.inv_adst8(),
            _ => self.inv_adst16(),
        }
    }

    /// Inverse WHT on 4 entries (§8.7.1.10).
    // Temporaries a/b/c/d/e follow spec §8.7.1.10 verbatim.
    #[allow(clippy::many_single_char_names)]
    fn inv_wht(&mut self, shift: u32) {
        let mut a = self.t[0] >> shift;
        let mut c = self.t[1] >> shift;
        let mut d = self.t[2] >> shift;
        let mut b = self.t[3] >> shift;
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;
        self.t[0] = a;
        self.t[1] = b;
        self.t[2] = c;
        self.t[3] = d;
    }

    fn inv_dct_full(&mut self, n: u32) {
        self.dct_permute(n);
        self.inv_dct(n);
    }
}

/// Apply one 1D inverse transform (used by the encoder to build forward
/// matrices numerically). `kind`: 0 = inverse DCT, 1 = inverse ADST,
/// 2 = inverse WHT with shift 2 (row pass of lossless), 3 = inverse WHT
/// with shift 0 (column pass of lossless). Input length must be 2^n (n<=5);
/// for WHT it must be 4.
#[cfg(feature = "encoder")]
pub(crate) fn inv_1d_apply(input: &[i64], n: u32, kind: u8) -> Vec<i64> {
    let mut tx = Tx1d::new();
    for (i, &v) in input.iter().enumerate() {
        if i < tx.t.len() {
            tx.t[i] = v;
        }
    }
    match kind {
        0 => tx.inv_dct_full(n),
        1 => tx.inv_adst(n),
        2 => tx.inv_wht(2),
        _ => tx.inv_wht(0),
    }
    let n0 = 1_usize << n;
    tx.t[..n0].to_vec()
}

/// 2D inverse transform (§8.7.2) on a row-major `n0 x n0` buffer.
/// `n` is log2(width) (2..=5). Lossless frames use WHT (4x4 only).
pub(crate) fn inv_tx_2d(buf: &mut [i64], n: u32, tx_type: usize, lossless: bool) {
    let n0 = 1_usize << n;
    let mut tx = Tx1d::new();
    // Rows.
    for i in 0..n0 {
        for j in 0..n0 {
            tx.t[j] = buf[i * n0 + j];
        }
        if lossless {
            tx.inv_wht(2);
        } else if tx_type == TX_ADST_DCT || tx_type == 0 {
            // DCT_DCT or ADST_DCT (tx_type 0): row transform is DCT.
            tx.inv_dct_full(n);
        } else {
            tx.inv_adst(n);
        }
        for j in 0..n0 {
            buf[i * n0 + j] = tx.t[j];
        }
    }
    // Columns.
    let final_shift = (n + 2).min(6);
    for j in 0..n0 {
        for i in 0..n0 {
            tx.t[i] = buf[i * n0 + j];
        }
        if lossless {
            tx.inv_wht(0);
        } else if tx_type == 0 || tx_type == 2 {
            // DCT_DCT, DCT_ADST: column transform is DCT.
            tx.inv_dct_full(n);
        } else {
            tx.inv_adst(n);
        }
        for i in 0..n0 {
            buf[i * n0 + j] = if lossless {
                tx.t[i]
            } else {
                round2(tx.t[i], final_shift)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::inv_tx_2d;

    fn basis(n: u32, ti: usize, tj: usize) -> Vec<i64> {
        let n0 = 1_usize << n;
        let mut buf = vec![0_i64; n0 * n0];
        buf[ti * n0 + tj] = 1 << 20;
        inv_tx_2d(&mut buf, n, 0, false);
        buf
    }

    #[test]
    // Test basis values are small exact integers (<= 2^21), well within f64 precision.
    #[allow(clippy::cast_precision_loss)]
    fn dc_basis_is_constant() {
        for n in 2..=5_u32 {
            let buf = basis(n, 0, 0);
            assert!(
                buf.iter().all(|&v| v == buf[0]),
                "DC basis must be constant for n={n}"
            );
            assert!(buf[0] > 0, "DC basis must be positive for n={n}");
        }
    }

    #[test]
    // Test basis values are small exact integers (<= 2^21), well within f64 precision.
    #[allow(clippy::cast_precision_loss)]
    fn ac_bases_match_cosine_shape() {
        // Each 1D basis row must correlate >0.999 with the corresponding
        // DCT-III cosine (per-frequency scale/sign fitted by least squares
        // must be positive: libvpx forward coefficients for a +cos pattern
        // are positive, so the inverse basis must be +cos, not -cos).
        for n in [3_u32, 4, 5] {
            let n0 = 1_usize << n;
            for k in 1..n0 {
                let buf = basis(n, 0, k);
                let row: Vec<f64> = buf[..n0].iter().map(|&v| v as f64).collect();
                let cos: Vec<f64> = (0..n0)
                    .map(|j| {
                        (std::f64::consts::PI * k as f64 * (2 * j + 1) as f64 / (2.0 * n0 as f64))
                            .cos()
                    })
                    .collect();
                let num: f64 = row.iter().zip(&cos).map(|(a, b)| a * b).sum();
                let den: f64 = cos.iter().map(|b| b * b).sum();
                let scale = num / den;
                assert!(
                    scale > 0.0,
                    "basis n={n} k={k} must have positive cosine scale (got {scale})"
                );
                let err: f64 = row
                    .iter()
                    .zip(&cos)
                    .map(|(a, b)| (a - scale * b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let norm: f64 = row.iter().map(|a| a * a).sum::<f64>().sqrt();
                assert!(
                    err / norm < 0.01,
                    "basis n={n} k={k} deviates from cosine shape: rel err {}",
                    err / norm
                );
            }
        }
    }
}
