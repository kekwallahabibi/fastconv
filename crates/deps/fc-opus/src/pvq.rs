//! CELT CWRS pulse coding and Pyramid Vector Quantization (`cwrs.c`, `vq.c`).
//!
//! Derived from RFC 6716 Appendix A (Simplified BSD License; Copyright (c)
//! 2007-2012 IETF Trust, CSIRO, Xiph.Org Foundation, Timothy B. Terriberry,
//! Jean-Marc Valin).

use std::f32::consts::FRAC_PI_2;

use crate::celt_tables::{SPREAD_FACTOR, SPREAD_NONE};
use crate::range_coder::{RangeDecoder, RangeEncoder, isqrt32};

const EPSILON: f32 = 1e-15_f32;
const VERY_LARGE16: f32 = 1e15_f32;

#[inline]
fn unext(ui: &mut [u32], len: usize, mut ui0: u32) {
    let mut j = 1_usize;
    while j < len {
        let ui1 = ui[j].wrapping_add(ui[j - 1]).wrapping_add(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
        j += 1;
    }
    ui[j - 1] = ui0;
}

#[inline]
fn uprev(ui: &mut [u32], n: usize, mut ui0: u32) {
    let mut j = 1_usize;
    while j < n {
        let ui1 = ui[j].wrapping_sub(ui[j - 1]).wrapping_sub(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
        j += 1;
    }
    ui[j - 1] = ui0;
}

#[inline]
const fn ucwrs2(k: u32) -> u32 {
    k + (k - 1)
}

#[inline]
const fn ncwrs2(k: u32) -> u32 {
    4 * k
}

#[inline]
const fn ucwrs3(k: u32) -> u32 {
    (2 * k - 2).wrapping_mul(k).wrapping_add(1)
}

#[inline]
const fn ncwrs3(k: u32) -> u32 {
    2 * (2 * k * k + 1)
}

#[inline]
const fn ucwrs4(k: u32) -> u32 {
    let k64 = k as i64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (((2 * k64) * ((2 * k64 - 3) * k64 + 4) - 3) / 3) as u32
    }
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "k^3 <= 128^3 fits u32 in CELT"
)]
const fn ncwrs4(k: u32) -> u32 {
    let k64 = k as u64;
    ((((k64 * k64 + 2) * k64) / 3) << 3) as u32
}

#[allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "RFC 6716 cwrs.c combinatorial indexing with bounded n<=176, k<=128"
)]
fn ncwrs_urow(n: usize, k: usize, u: &mut [u32]) -> u32 {
    let len = k + 2;
    u[0] = 0;
    u[1] = 1;
    // Build the row with repeated unext (the encoder icwrs construction):
    // entries are U(n,k) mod 2^32 via wrapping additions only. The libopus
    // division shortcut U_k=((2n-1)U_{k-1}-U_{k-2})/(k-1)+U_{k-2} needs the
    // exact unbounded state -- in u64 it overflows once U(n,k) > 2^64
    // (e.g. n=176,k=10), and truncating the state per step diverges from
    // the encoder table because the division does not commute with mod 2^32.
    for idx in 2..len {
        #[allow(clippy::cast_possible_truncation)]
        {
            u[idx] = ((idx << 1) - 1) as u32;
        }
    }
    for _ in 2..n {
        unext(&mut u[1..], k + 1, 1);
    }
    u[k].wrapping_add(u[k + 1])
}

#[inline]
const fn cwrsi1(k: i32, i: u32, y: &mut [i32]) {
    let s = -(i.cast_signed());
    y[0] = (k + s) ^ s;
}

#[inline]
#[allow(clippy::many_single_char_names, reason = "RFC 6716 cwrs.c naming")]
fn cwrsi2(mut k: i32, mut i: u32, y: &mut [i32]) {
    let p = ucwrs2(k.cast_unsigned() + 1);
    let s = if i >= p { -1_i32 } else { 0_i32 };
    i = i.wrapping_sub(p & s.cast_unsigned());
    let yj = k;
    k = ((i + 1) >> 1).cast_signed();
    let p2 = if k > 0 { ucwrs2(k.cast_unsigned()) } else { 0 };
    i = i.wrapping_sub(p2);
    y[0] = ((yj - k) + s) ^ s;
    cwrsi1(k, i, &mut y[1..]);
}

#[allow(clippy::many_single_char_names, reason = "RFC 6716 cwrs.c naming")]
fn cwrsi3(mut k: i32, mut i: u32, y: &mut [i32]) {
    let p = ucwrs3(k.cast_unsigned() + 1);
    let s = if i >= p { -1_i32 } else { 0_i32 };
    i = i.wrapping_sub(p & s.cast_unsigned());
    let yj = k;
    k = if i > 0 {
        ((isqrt32(2 * i - 1) + 1) >> 1).cast_signed()
    } else {
        0
    };
    let p2 = if k > 0 { ucwrs3(k.cast_unsigned()) } else { 0 };
    i = i.wrapping_sub(p2);
    y[0] = ((yj - k) + s) ^ s;
    cwrsi2(k, i, &mut y[1..]);
}

#[allow(clippy::many_single_char_names, reason = "RFC 6716 cwrs.c naming")]
fn cwrsi4(mut k: i32, mut i: u32, y: &mut [i32]) {
    let p = ucwrs4(k.cast_unsigned() + 1);
    let s = if i >= p { -1_i32 } else { 0_i32 };
    i = i.wrapping_sub(p & s.cast_unsigned());
    let yj = k;
    let mut kl = 0_i32;
    let mut kr = k;
    let mut p2;
    loop {
        k = (kl + kr) >> 1;
        p2 = if k > 0 { ucwrs4(k.cast_unsigned()) } else { 0 };
        match p2.cmp(&i) {
            std::cmp::Ordering::Less => {
                if k >= kr {
                    break;
                }
                kl = k + 1;
            }
            std::cmp::Ordering::Greater => kr = k - 1,
            std::cmp::Ordering::Equal => break,
        }
    }
    i = i.wrapping_sub(p2);
    y[0] = ((yj - k) + s) ^ s;
    cwrsi3(k, i, &mut y[1..]);
}

#[allow(clippy::many_single_char_names, reason = "RFC 6716 cwrs.c naming")]
fn cwrsi(n: usize, mut k: usize, mut i: u32, y: &mut [i32], u: &mut [u32]) {
    for slot in &mut y[..n] {
        let p = u[k + 1];
        let s = if i >= p { -1_i32 } else { 0_i32 };
        i = i.wrapping_sub(p & s.cast_unsigned());
        let yj = k;
        let mut pk = u[k];
        while pk > i && k > 0 {
            k -= 1;
            pk = u[k];
        }
        i = i.wrapping_sub(pk);
        let mag = i32::try_from(yj - k).unwrap_or(i32::MAX);
        *slot = (mag + s) ^ s;
        uprev(u, k + 2, 0);
    }
}

#[inline]
fn icwrs1(y: &[i32]) -> (u32, usize) {
    (u32::from(y[0] < 0), y[0].unsigned_abs() as usize)
}

#[inline]
#[allow(clippy::cast_possible_truncation, reason = "CELT pulse counts fit u32")]
fn icwrs2(y: &[i32]) -> (u32, usize) {
    let (mut i, mut k) = icwrs1(&y[1..]);
    if k > 0 {
        i = i.wrapping_add(ucwrs2(k as u32));
    }
    k += y[0].unsigned_abs() as usize;
    if y[0] < 0 {
        i = i.wrapping_add(ucwrs2(k as u32 + 1));
    }
    (i, k)
}

#[inline]
#[allow(clippy::cast_possible_truncation, reason = "CELT pulse counts fit u32")]
fn icwrs3(y: &[i32]) -> (u32, usize) {
    let (mut i, mut k) = icwrs2(&y[1..]);
    if k > 0 {
        i = i.wrapping_add(ucwrs3(k as u32));
    }
    k += y[0].unsigned_abs() as usize;
    if y[0] < 0 {
        i = i.wrapping_add(ucwrs3(k as u32 + 1));
    }
    (i, k)
}

#[inline]
#[allow(clippy::cast_possible_truncation, reason = "CELT pulse counts fit u32")]
fn icwrs4(y: &[i32]) -> (u32, usize) {
    let (mut i, mut k) = icwrs3(&y[1..]);
    if k > 0 {
        i = i.wrapping_add(ucwrs4(k as u32));
    }
    k += y[0].unsigned_abs() as usize;
    if y[0] < 0 {
        i = i.wrapping_add(ucwrs4(k as u32 + 1));
    }
    (i, k)
}

#[allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "RFC 6716 cwrs.c naming with bounded k<=128"
)]
fn icwrs(n: usize, k_total: usize, y: &[i32], u: &mut [u32]) -> (u32, u32) {
    u[0] = 0;
    for idx in 1..=k_total + 1 {
        u[idx] = ((idx << 1) - 1) as u32;
    }
    let (mut i, mut k) = icwrs1(&y[n - 1..]);
    let mut j = n - 2;
    i = i.wrapping_add(u[k]);
    k += y[j].unsigned_abs() as usize;
    if y[j] < 0 {
        i = i.wrapping_add(u[k + 1]);
    }
    while j > 0 {
        j -= 1;
        unext(u, k_total + 2, 0);
        i = i.wrapping_add(u[k]);
        k += y[j].unsigned_abs() as usize;
        if y[j] < 0 {
            i = i.wrapping_add(u[k + 1]);
        }
    }
    (i, u[k].wrapping_add(u[k + 1]))
}

#[allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    reason = "RFC 6716 cwrs.c naming with bounded k<=128"
)]
pub(crate) fn decode_pulses(y: &mut [i32], n: usize, k: usize, dec: &mut RangeDecoder<'_>) {
    if k == 0 || n == 0 {
        y[..n].fill(0);
        return;
    }
    match n {
        1 => {
            let idx = dec.uint(2);
            cwrsi1(i32::try_from(k).unwrap_or(i32::MAX), idx, y);
        }
        2 => {
            let idx = dec.uint(ncwrs2(k as u32));
            cwrsi2(i32::try_from(k).unwrap_or(i32::MAX), idx, y);
        }
        3 => {
            let idx = dec.uint(ncwrs3(k as u32));
            cwrsi3(i32::try_from(k).unwrap_or(i32::MAX), idx, y);
        }
        4 => {
            let idx = dec.uint(ncwrs4(k as u32));
            cwrsi4(i32::try_from(k).unwrap_or(i32::MAX), idx, y);
        }
        _ => {
            let mut u = [0_u32; 132];
            if k + 2 > u.len() {
                y[..n].fill(0);
                return;
            }
            let nc = ncwrs_urow(n, k, &mut u[..k + 2]);
            let idx = dec.uint(nc);
            cwrsi(n, k, idx, y, &mut u[..k + 2]);
        }
    }
}

#[allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    reason = "RFC 6716 cwrs.c naming with bounded k<=128"
)]
pub(crate) fn encode_pulses(y: &[i32], n: usize, k: usize, enc: &mut RangeEncoder) {
    if k == 0 || n == 0 {
        return;
    }
    match n {
        1 => {
            let (i, _) = icwrs1(y);
            enc.uint(i, 2);
        }
        2 => {
            let (i, kk) = icwrs2(y);
            enc.uint(i, ncwrs2(kk as u32));
        }
        3 => {
            let (i, kk) = icwrs3(y);
            enc.uint(i, ncwrs3(kk as u32));
        }
        4 => {
            let (i, kk) = icwrs4(y);
            enc.uint(i, ncwrs4(kk as u32));
        }
        _ => {
            let mut u = [0_u32; 132];
            if k + 2 > u.len() {
                return;
            }
            let (i, nc) = icwrs(n, k, y, &mut u[..k + 2]);
            enc.uint(i, nc);
        }
    }
}

fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    if len <= stride {
        return;
    }
    for i in 0..len - stride {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 - s * x2;
    }
    if len > 2 * stride {
        let mut i = len - 2 * stride - 1;
        loop {
            let x1 = x[i];
            let x2 = x[i + stride];
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 - s * x2;
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
}

fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize) {
    if 2 * k >= len || spread == SPREAD_NONE || spread > 3 || stride == 0 {
        return;
    }
    let factor = SPREAD_FACTOR[spread - 1];
    #[allow(clippy::cast_precision_loss)]
    let gain = (len as f32)
        / ((i32::try_from(len).unwrap_or(i32::MAX) + factor * i32::try_from(k).unwrap_or(i32::MAX))
            as f32);
    let theta = 0.5_f32 * gain * gain;
    let c = (FRAC_PI_2 * theta).cos();
    let s = (FRAC_PI_2 * (1.0_f32 - theta)).cos();

    let mut stride2 = 0_usize;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let sub = len / stride;
    for i in 0..stride {
        let slice = &mut x[i * sub..(i + 1) * sub];
        if dir < 0 {
            if stride2 > 0 {
                exp_rotation1(slice, sub, stride2, s, c);
            }
            exp_rotation1(slice, sub, 1, c, s);
        } else {
            exp_rotation1(slice, sub, 1, c, -s);
            if stride2 > 0 {
                exp_rotation1(slice, sub, stride2, s, -c);
            }
        }
    }
}

fn normalise_residual(iy: &[i32], x: &mut [f32], n: usize, ryy: f32, gain: f32) {
    let g = if ryy > 0.0 { gain / ryy.sqrt() } else { 0.0 };
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        {
            x[i] = g * (iy[i] as f32);
        }
    }
}

fn extract_collapse_mask(iy: &[i32], n: usize, b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = n / b;
    let mut mask = 0_u32;
    for i in 0..b {
        for j in 0..n0 {
            if iy[i * n0 + j] != 0 {
                mask |= 1_u32 << i;
            }
        }
    }
    mask
}

/// Normalizes `x[..n]` to L2 norm equal to `gain`.
pub(crate) fn renormalise_vector(x: &mut [f32], n: usize, gain: f32) {
    let mut e = EPSILON;
    for &v in &x[..n] {
        e += v * v;
    }
    let g = gain / e.sqrt();
    for v in &mut x[..n] {
        *v *= g;
    }
}

/// Decodes a PVQ shape vector matching RFC 6716 `alg_unquant`.
#[allow(clippy::many_single_char_names, reason = "RFC 6716 vq.c naming")]
pub(crate) fn alg_unquant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    dec: &mut RangeDecoder<'_>,
    gain: f32,
) -> u32 {
    let mut iy = vec![0_i32; n];
    decode_pulses(&mut iy, n, k, dec);
    let mut ryy = 0.0_f32;
    for &v in &iy {
        #[allow(clippy::cast_precision_loss)]
        let f = v as f32;
        ryy += f * f;
    }
    normalise_residual(&iy, x, n, ryy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(&iy, n, b)
}

/// Encodes a PVQ shape vector (with resynthesis) matching RFC 6716 `alg_quant`.
#[allow(clippy::many_single_char_names, reason = "RFC 6716 vq.c naming")]
pub(crate) fn alg_quant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    enc: &mut RangeEncoder,
    gain: f32,
) -> u32 {
    let mut y = vec![0.0_f32; n];
    let mut iy = vec![0_i32; n];
    let mut signx = vec![1.0_f32; n];

    exp_rotation(x, n, 1, b, k, spread);

    for j in 0..n {
        if x[j] > 0.0 {
            signx[j] = 1.0;
        } else {
            signx[j] = -1.0;
            x[j] = -x[j];
        }
    }

    let mut xy = 0.0_f32;
    let mut yy = 0.0_f32;
    let mut pulses_left = i32::try_from(k).unwrap_or(i32::MAX);

    if k > (n >> 1) {
        let mut sum = 0.0_f32;
        for &v in &x[..n] {
            sum += v;
        }
        if !(sum > EPSILON && sum < 64.0) {
            x[0] = 1.0;
            x[1..n].fill(0.0);
            sum = 1.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let rcp = ((k - 1) as f32) / sum;
        for j in 0..n {
            #[allow(clippy::cast_possible_truncation)]
            let q = (rcp * x[j]).floor() as i32;
            iy[j] = q;
            #[allow(clippy::cast_precision_loss)]
            let yf = q as f32;
            y[j] = yf;
            yy += yf * yf;
            xy += x[j] * yf;
            y[j] *= 2.0;
            pulses_left -= q;
        }
    }

    if pulses_left > i32::try_from(n + 3).unwrap_or(i32::MAX) {
        #[allow(clippy::cast_precision_loss)]
        let tmp = pulses_left as f32;
        yy += tmp * tmp + tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }

    for _ in 0..pulses_left.max(0) {
        let mut best_id = 0_usize;
        let mut best_num = -VERY_LARGE16;
        let mut best_den = 0.0_f32;
        yy += 1.0;
        for j in 0..n {
            let mut rxy = xy + x[j];
            let ryy = yy + y[j];
            rxy *= rxy;
            if best_den * rxy > ryy * best_num {
                best_den = ryy;
                best_num = rxy;
                best_id = j;
            }
        }
        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }

    for j in 0..n {
        x[j] *= signx[j];
        if signx[j] < 0.0 {
            iy[j] = -iy[j];
        }
    }
    encode_pulses(&iy, n, k, enc);
    normalise_residual(&iy, x, n, yy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(&iy, n, b)
}

/// Computes the stereo mid/side angle `itheta` in `0..=16384` (RFC 6716 `vq.c`).
#[allow(
    clippy::many_single_char_names,
    clippy::approx_constant,
    reason = "RFC 6716 vq.c naming and literal 0.63662f"
)]
pub(crate) fn stereo_itheta(x: &[f32], y: &[f32], stereo: bool, n: usize) -> i32 {
    let mut e_mid = EPSILON;
    let mut e_side = EPSILON;
    if stereo {
        for i in 0..n {
            let m = 0.5_f32 * x[i] + 0.5_f32 * y[i];
            let s = 0.5_f32 * x[i] - 0.5_f32 * y[i];
            e_mid += m * m;
            e_side += s * s;
        }
    } else {
        for i in 0..n {
            e_mid += x[i] * x[i];
            e_side += y[i] * y[i];
        }
    }
    let mid = e_mid.sqrt();
    let side = e_side.sqrt();
    #[allow(clippy::cast_possible_truncation)]
    let itheta = (0.5_f32 + 16_384.0_f32 * 0.636_62_f32 * side.atan2(mid)).floor() as i32;
    itheta.clamp(0, 16_384)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range_coder::RangeEncoder;

    #[test]
    fn cwrs_roundtrip_dimensions_1_to_16() -> crate::Result<()> {
        let cases: &[(usize, &[i32])] = &[
            (1, &[-3]),
            (2, &[2, -1]),
            (3, &[0, -2, 3]),
            (4, &[-1, 2, 0, -1]),
            (6, &[1, -1, 0, 2, -1, 0]),
            (16, &[1, 0, -1, 0, 0, 2, 0, -1, 0, 0, 1, 0, 0, 0, -1, 1]),
        ];
        for &(n, vec) in cases {
            let k: usize = vec.iter().map(|v| v.unsigned_abs() as usize).sum();
            let mut enc = RangeEncoder::new(64)?;
            encode_pulses(vec, n, k, &mut enc);
            let buf = enc.done()?.to_vec();
            let mut dec = RangeDecoder::new(&buf);
            let mut out = vec![0_i32; n];
            decode_pulses(&mut out, n, k, &mut dec);
            assert_eq!(&out, vec, "n={n} k={k}");
            assert!(!dec.error());
        }
        Ok(())
    }

    #[test]
    fn ncwrs_urow_wraps_mod_2pow32_like_libopus() {
        // Exact U(n,k) exceeds 2^64 for these (n,k) (outside the allocator's
        // nc<2^32 envelope, but ncwrs_urow must still not overflow/panic):
        // the table is the encoder's (unext-built) row truncated mod 2^32.
        let cases: &[(usize, usize, u32)] = &[
            (176, 10, 3_761_887_744),
            (48, 16, 3_158_355_968),
            (16, 52, 41_925_632),
        ];
        for &(n, k, expected) in cases {
            let mut u = [0_u32; 132];
            assert_eq!(ncwrs_urow(n, k, &mut u[..k + 2]), expected, "n={n} k={k}");
        }
    }
}
