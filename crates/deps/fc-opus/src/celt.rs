//! Normative CELT decoder, encoder, pitch prefilter/postfilter, and PLC.
//!
//! Derived from RFC 6716 Appendix A (`celt.c`, `bands.c`, `quant_bands.c`,
//! `rate.c`, `pitch.c`, `celt_lpc.c`) plus RFC 8251 Sections 8 and 9 updates
//! (Simplified BSD License; Copyright (c) 2007-2012 IETF Trust, CSIRO,
//! Xiph.Org Foundation, Gregory Maxwell, Jean-Marc Valin).

use crate::celt_tables::{
    ALLOC_STEPS, BAND_ALLOCATION, BETA_COEF, BETA_INTRA, BIT_DEINTERLEAVE_TABLE,
    BIT_INTERLEAVE_TABLE, BITRES, CACHE_BITS, CACHE_CAPS, CACHE_INDEX, COMB_FILTER_GAINS,
    COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, DECODE_BUFFER_SIZE, E_MEANS, E_PROB_MODEL, EBANDS,
    EFF_EBANDS, EXP2_TABLE8, FINE_OFFSET, LOG_MAX_PSEUDO, LOG_N, LOG2_FRAC_TABLE, LPC_ORDER,
    MAX_FINE_BITS, MAX_LM, MAX_PERIOD, NB_ALLOC_VECTORS, NB_EBANDS, ORDERY_TABLE, OVERLAP,
    PRED_COEF, PREEMPH, QTHETA_OFFSET, QTHETA_OFFSET_TWOPHASE, SECOND_CHECK, SHORT_MDCT_SIZE,
    SMALL_ENERGY_ICDF, SPREAD_AGGRESSIVE, SPREAD_ICDF, SPREAD_LIGHT, SPREAD_NONE, SPREAD_NORMAL,
    SQRT_M_INV, TAPSET_ICDF, TF_SELECT_TABLE, TRIM_ICDF, WINDOW120, get_pulses,
};
use crate::mdct::CeltMdct;
use crate::pvq::{alg_quant, alg_unquant, renormalise_vector, stereo_itheta};
use crate::range_coder::{RangeDecoder, RangeEncoder, ec_ilog, isqrt32};
use crate::{Error, Result};

const EPSILON: f32 = 1e-15_f32;
const CELT_SIG_SCALE: f32 = 32_768.0_f32;
const MAX_FRAME_BYTES: usize = 1275;
const MAX_FRAME_BINS: usize = SHORT_MDCT_SIZE << MAX_LM; // 960

#[inline]
const fn celt_lcg_rand(seed: u32) -> u32 {
    1_664_525_u32.wrapping_mul(seed).wrapping_add(1_013_904_223)
}

#[inline]
fn to_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "matches RFC 6716 Appendix A opus_int16 truncation in MULT16_16_Q15"
)]
const fn frac_mul16(a: i32, b: i32) -> i32 {
    (16_384 + (a as i16 as i32) * (b as i16 as i32)) >> 15
}

/// Bit-exact cosine approximation (RFC 6716 `bands.c`), affects bit allocation.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "matches RFC 6716 Appendix A opus_int16 truncation in bitexact_cos"
)]
const fn bitexact_cos(x: i32) -> i32 {
    let xi = x as i16 as i32;
    let tmp = (4_096 + xi * xi) >> 13;
    let x2 = tmp;
    let poly = -7_651 + frac_mul16(x2, 8_277 + frac_mul16(-626, x2));
    1 + (32_767 - x2) + frac_mul16(x2, poly)
}

/// Bit-exact `log2(tan)` approximation (RFC 6716 `bands.c`).
#[inline]
const fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = ec_ilog(icos.cast_unsigned());
    let ls = ec_ilog(isin.cast_unsigned());
    if 15 >= lc {
        icos <<= 15 - lc;
    } else {
        icos >>= lc - 15;
    }
    if 15 >= ls {
        isin <<= 15 - ls;
    } else {
        isin >>= ls - 15;
    }
    (ls - lc) * (1 << 11) + frac_mul16(isin, frac_mul16(isin, -2_597) + 7_932)
        - frac_mul16(icos, frac_mul16(icos, -2_597) + 7_932)
}

#[inline]
fn bits2pulses(band: usize, lm: i32, mut bits: i32) -> usize {
    let lm_idx = (lm + 1).cast_unsigned() as usize;
    let idx = CACHE_INDEX[lm_idx * NB_EBANDS + band];
    if idx < 0 {
        return 0;
    }
    let cache = &CACHE_BITS[idx.cast_unsigned() as usize..];
    let mut lo = 0_usize;
    let mut hi = usize::from(cache[0]);
    bits -= 1;
    for _ in 0..LOG_MAX_PSEUDO {
        let mid = (lo + hi + 1) >> 1;
        if i32::from(cache[mid]) >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_bits = if lo == 0 { -1 } else { i32::from(cache[lo]) };
    if bits - lo_bits <= i32::from(cache[hi]) - bits {
        lo
    } else {
        hi
    }
}

#[inline]
fn pulses2bits(band: usize, lm: i32, pulses: usize) -> i32 {
    if pulses == 0 {
        return 0;
    }
    let lm_idx = (lm + 1).cast_unsigned() as usize;
    let idx = CACHE_INDEX[lm_idx * NB_EBANDS + band];
    if idx < 0 {
        return 0;
    }
    let cache = &CACHE_BITS[idx.cast_unsigned() as usize..];
    i32::from(cache[pulses]) + 1
}

fn init_caps(cap: &mut [i32; NB_EBANDS], lm: usize, channels: usize) {
    let base = NB_EBANDS * (2 * lm + channels - 1);
    let c = to_i32(channels);
    for (i, slot) in cap.iter_mut().enumerate() {
        let n = to_i32((EBANDS[i + 1] - EBANDS[i]) << lm);
        *slot = ((i32::from(CACHE_CAPS[base + i]) + 64) * c * n) >> 2;
    }
}

/// Unified handle so allocation and shape quantization share identical logic.
enum EcCtx<'a, 'b> {
    Dec(&'a mut RangeDecoder<'b>),
    Enc(&'a mut RangeEncoder),
}

impl EcCtx<'_, '_> {
    #[inline]
    fn is_encode(&self) -> bool {
        matches!(self, Self::Enc(_))
    }

    #[inline]
    fn tell_frac(&self) -> i32 {
        match self {
            Self::Dec(d) => d.tell_frac(),
            Self::Enc(e) => e.tell_frac(),
        }
    }

    #[inline]
    fn bit_logp(&mut self, val: i32, logp: u32) -> i32 {
        match self {
            Self::Dec(d) => d.bit_logp(logp),
            Self::Enc(e) => {
                e.bit_logp(val, logp);
                val
            }
        }
    }

    #[inline]
    fn uint(&mut self, val: u32, ft: u32) -> u32 {
        match self {
            Self::Dec(d) => d.uint(ft),
            Self::Enc(e) => {
                e.uint(val, ft);
                val
            }
        }
    }

    #[inline]
    fn bits(&mut self, val: u32, nbits: u32) -> u32 {
        match self {
            Self::Dec(d) => d.bits(nbits),
            Self::Enc(e) => {
                e.bits(val, nbits);
                val
            }
        }
    }
}

fn haar1(x: &mut [f32], n0: usize, stride: usize) {
    let half = n0 >> 1;
    let s = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..stride {
        for j in 0..half {
            let a = stride * 2 * j + i;
            let b = stride * (2 * j + 1) + i;
            let t1 = s * x[a];
            let t2 = s * x[b];
            x[a] = t1 + t2;
            x[b] = t1 - t2;
        }
    }
}

fn deinterleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    let mut tmp = [0.0_f32; MAX_FRAME_BINS];
    if hadamard && stride >= 2 {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            let dst = ordery[i] * n0;
            for j in 0..n0 {
                tmp[dst + j] = x[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[i * n0 + j] = x[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

fn interleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    let mut tmp = [0.0_f32; MAX_FRAME_BINS];
    if hadamard && stride >= 2 {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            let src = ordery[i] * n0;
            for j in 0..n0 {
                tmp[j * stride + i] = x[src + j];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[i * n0 + j];
            }
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    let mut n2 = to_i32(2 * n - 1);
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b - pulse_cap - (4 << BITRES)).min((b + n2 * offset) / n2);
    qb = qb.min(8 << BITRES);
    if qb < (1 << (BITRES - 1)) {
        1
    } else {
        let shift = 14 - (qb >> BITRES);
        let qn = EXP2_TABLE8[(qb & 0x7).cast_unsigned() as usize] >> shift;
        ((qn + 1) >> 1) << 1
    }
}

fn intensity_stereo(x: &mut [f32], y: &[f32], band_e: &[f32], band_id: usize, n: usize) {
    let left = band_e[band_id];
    let right = band_e[band_id + NB_EBANDS];
    let norm = EPSILON + (EPSILON + left * left + right * right).sqrt();
    let a1 = left / norm;
    let a2 = right / norm;
    for j in 0..n {
        x[j] = a1 * x[j] + a2 * y[j];
    }
}

#[allow(clippy::many_single_char_names, reason = "RFC 6716 bands.c DSP naming")]
fn stereo_split(x: &mut [f32], y: &mut [f32], n: usize) {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    for j in 0..n {
        let l = s * x[j];
        let r = s * y[j];
        x[j] = l + r;
        y[j] = r - l;
    }
}

#[allow(clippy::many_single_char_names, reason = "RFC 6716 bands.c DSP naming")]
fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, n: usize) {
    let mut xp = 0.0_f32;
    let mut side = 0.0_f32;
    for j in 0..n {
        xp += x[j] * y[j];
        side += y[j] * y[j];
    }
    xp *= mid;
    // In float mode RFC 6716's `SHR32(mid, 1)` is a no-op (`mid` is already unit-scaled).
    let mid2 = mid;
    let el = mid2 * mid2 + side - 2.0_f32 * xp;
    let er = mid2 * mid2 + side + 2.0_f32 * xp;
    if er < 6e-4_f32 || el < 6e-4_f32 {
        y[..n].copy_from_slice(&x[..n]);
        return;
    }
    let lgain = 1.0_f32 / el.sqrt();
    let rgain = 1.0_f32 / er.sqrt();
    for j in 0..n {
        let l = mid * x[j];
        let r = y[j];
        x[j] = lgain * (l - r);
        y[j] = rgain * (l + r);
    }
}

fn compute_band_energies(freq: &[f32], band_e: &mut [f32], end: usize, channels: usize, m: usize) {
    let n = m * SHORT_MDCT_SIZE;
    for c in 0..channels {
        for i in 0..end {
            let mut sum = 1e-27_f32;
            for j in (m * EBANDS[i])..(m * EBANDS[i + 1]) {
                let v = freq[c * n + j];
                sum += v * v;
            }
            band_e[i + c * NB_EBANDS] = sum.sqrt();
        }
    }
}

fn normalise_bands(
    freq: &[f32],
    x: &mut [f32],
    band_e: &[f32],
    end: usize,
    channels: usize,
    m: usize,
) {
    let n = m * SHORT_MDCT_SIZE;
    for c in 0..channels {
        for i in 0..end {
            let g = 1.0_f32 / (1e-27_f32 + band_e[i + c * NB_EBANDS]);
            for j in (m * EBANDS[i])..(m * EBANDS[i + 1]) {
                x[c * n + j] = freq[c * n + j] * g;
            }
        }
    }
}

#[allow(clippy::many_single_char_names, reason = "RFC 6716 bands.c DSP naming")]
fn denormalise_bands(
    x: &[f32],
    freq: &mut [f32],
    band_e: &[f32],
    end: usize,
    channels: usize,
    m: usize,
) {
    let n = m * SHORT_MDCT_SIZE;
    for c in 0..channels {
        let f_ch = &mut freq[c * n..(c + 1) * n];
        let x_ch = &x[c * n..(c + 1) * n];
        for i in 0..end {
            let g = band_e[i + c * NB_EBANDS];
            let s = m * EBANDS[i];
            let e = m * EBANDS[i + 1];
            for j in s..e {
                f_ch[j] = x_ch[j] * g;
            }
        }
        let tail = m * EBANDS[end];
        if tail < n {
            f_ch[tail..n].fill(0.0);
        }
    }
}

fn log2_amp(start: usize, end: usize, band_e: &mut [f32], old_ebands: &[f32], channels: usize) {
    for c in 0..channels {
        let off = c * NB_EBANDS;
        for i in 0..start {
            band_e[off + i] = 0.0;
        }
        for i in start..end {
            // RFC 8251 §8: cap log-domain energy before exp2 to prevent Inf/NaN.
            let lg = (old_ebands[off + i] + E_MEANS[i]).min(32.0_f32);
            band_e[off + i] = lg.exp2();
        }
        for i in end..NB_EBANDS {
            band_e[off + i] = 0.0;
        }
    }
}

fn amp2_log2(eff_end: usize, end: usize, band_e: &[f32], band_log_e: &mut [f32], channels: usize) {
    for c in 0..channels {
        let off = c * NB_EBANDS;
        for i in 0..eff_end {
            band_log_e[off + i] = band_e[off + i].log2() - E_MEANS[i];
        }
        for i in eff_end..end {
            band_log_e[off + i] = -14.0_f32;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "faithful RFC 6716 rate.c interp_bits2pulses port"
)]
fn interp_bits2pulses(
    start: usize,
    end: usize,
    skip_start: usize,
    bits1: &[i32; NB_EBANDS],
    bits2: &[i32; NB_EBANDS],
    thresh: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    mut total: i32,
    balance_out: &mut i32,
    skip_rsv: i32,
    intensity: &mut usize,
    mut intensity_rsv: i32,
    dual_stereo: &mut i32,
    mut dual_stereo_rsv: i32,
    bits: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    channels: usize,
    lm: usize,
    ec: &mut EcCtx<'_, '_>,
    prev: usize,
) -> usize {
    let c = to_i32(channels);
    let alloc_floor = c << BITRES;
    let stereo = usize::from(channels > 1);
    let log_m = to_i32(lm) << BITRES;

    let mut lo = 0_i32;
    let mut hi = 1_i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        let mut psum = 0_i32;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let mut psum = 0_i32;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((lo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }

    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = to_i32(EBANDS[coded_bands] - EBANDS[start]);
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - to_i32(EBANDS[j] - EBANDS[start])).max(0);
        let band_width = to_i32(EBANDS[coded_bands] - EBANDS[j]);
        let mut band_bits = bits[j] + percoeff * band_width + rem;
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            let stop = if ec.is_encode() {
                let thresh_num = if j < prev { 7 } else { 9 };
                let flag = i32::from(band_bits > ((thresh_num * band_width) << lm << BITRES) >> 4);
                ec.bit_logp(flag, 1)
            } else {
                ec.bit_logp(0, 1)
            };
            if stop != 0 {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = LOG2_FRAC_TABLE[j - start];
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
        coded_bands -= 1;
    }

    if intensity_rsv > 0 {
        let range = u32::try_from(coded_bands + 1 - start).unwrap_or(1);
        if ec.is_encode() {
            *intensity = (*intensity).clamp(start, coded_bands);
            let val = u32::try_from(*intensity - start).unwrap_or(0);
            ec.uint(val, range);
        } else {
            *intensity = start + ec.uint(0, range) as usize;
        }
    } else {
        *intensity = 0;
    }
    if *intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if dual_stereo_rsv > 0 {
        *dual_stereo = ec.bit_logp(*dual_stereo, 1);
    } else {
        *dual_stereo = 0;
    }

    let mut left = total - psum;
    let span = to_i32(EBANDS[coded_bands] - EBANDS[start]);
    let percoeff = left / span;
    left -= span * percoeff;
    for j in start..coded_bands {
        bits[j] += percoeff * to_i32(EBANDS[j + 1] - EBANDS[j]);
    }
    for j in start..coded_bands {
        let tmp = left.min(to_i32(EBANDS[j + 1] - EBANDS[j]));
        bits[j] += tmp;
        left -= tmp;
    }

    let mut balance = 0_i32;
    for j in start..coded_bands {
        let n0 = EBANDS[j + 1] - EBANDS[j];
        let n = n0 << lm;
        bits[j] += balance;
        let mut excess;
        if n > 1 {
            excess = (bits[j] - cap[j]).max(0);
            bits[j] -= excess;
            let extra_dof =
                i32::from(channels == 2 && n > 2 && *dual_stereo == 0 && j < *intensity);
            let den = c * to_i32(n) + extra_dof;
            let nc_log_n = den * (LOG_N[j] + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += den << (BITRES - 2);
            }
            if bits[j] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            let mut eb = ((bits[j] + offset + (den << (BITRES - 1))) / (den << BITRES)).max(0);
            if c * eb > (bits[j] >> BITRES) {
                eb = bits[j] >> stereo >> BITRES;
            }
            eb = eb.min(MAX_FINE_BITS);
            fine_priority[j] = i32::from(eb * (den << BITRES) >= bits[j] + offset);
            bits[j] -= (c * eb) << BITRES;
            ebits[j] = eb;
        } else {
            excess = (bits[j] - (c << BITRES)).max(0);
            bits[j] -= excess;
            ebits[j] = 0;
            fine_priority[j] = 1;
        }
        if excess > 0 {
            let extra_fine = (excess >> (stereo + BITRES as usize)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = (extra_fine * c) << BITRES;
            fine_priority[j] = i32::from(extra_bits >= excess - balance);
            excess -= extra_bits;
        }
        balance = excess;
    }
    *balance_out = balance;

    for j in coded_bands..end {
        ebits[j] = bits[j] >> stereo >> BITRES;
        bits[j] = 0;
        fine_priority[j] = i32::from(ebits[j] < 1);
    }
    coded_bands
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "faithful RFC 6716 rate.c compute_allocation port"
)]
fn compute_allocation(
    start: usize,
    end: usize,
    offsets: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    alloc_trim: i32,
    intensity: &mut usize,
    dual_stereo: &mut i32,
    mut total: i32,
    balance: &mut i32,
    pulses: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    channels: usize,
    lm: usize,
    ec: &mut EcCtx<'_, '_>,
    prev: usize,
) -> usize {
    total = total.max(0);
    let c = to_i32(channels);
    let mut skip_start = start;
    let skip_rsv = if total >= (1 << BITRES) {
        1 << BITRES
    } else {
        0
    };
    total -= skip_rsv;
    let mut intensity_rsv = 0_i32;
    let mut dual_stereo_rsv = 0_i32;
    if channels == 2 {
        intensity_rsv = LOG2_FRAC_TABLE[end - start];
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= (1 << BITRES) {
                1 << BITRES
            } else {
                0
            };
            total -= dual_stereo_rsv;
        }
    }

    let mut bits1 = [0_i32; NB_EBANDS];
    let mut bits2 = [0_i32; NB_EBANDS];
    let mut thresh = [0_i32; NB_EBANDS];
    let mut trim_offset = [0_i32; NB_EBANDS];

    for j in start..end {
        let w = to_i32(EBANDS[j + 1] - EBANDS[j]);
        thresh[j] = (c << BITRES).max(((3 * w) << lm << BITRES) >> 4);
        let mut to = (c
            * w
            * (alloc_trim - 5 - to_i32(lm))
            * to_i32(end - j - 1)
            * (1_i32 << (to_i32(lm) + BITRES)))
            >> 6;
        if (w << lm) == 1 {
            to -= c << BITRES;
        }
        trim_offset[j] = to;
    }

    let mut lo = 1_i32;
    let mut hi = to_i32(NB_ALLOC_VECTORS) - 1;
    while lo <= hi {
        let mut done = false;
        let mut psum = 0_i32;
        let mid = (lo + hi) >> 1;
        let mid_u = mid.cast_unsigned() as usize;
        for j in (start..end).rev() {
            let n = to_i32(EBANDS[j + 1] - EBANDS[j]);
            let mut band_bits = ((c * n * BAND_ALLOCATION[mid_u * NB_EBANDS + j]) << lm) >> 2;
            if band_bits > 0 {
                band_bits = (band_bits + trim_offset[j]).max(0);
            }
            band_bits += offsets[j];
            if band_bits >= thresh[j] || done {
                done = true;
                psum += band_bits.min(cap[j]);
            } else if band_bits >= (c << BITRES) {
                psum += c << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi_idx = lo.cast_unsigned() as usize;
    let lo_idx = (lo - 1).cast_unsigned() as usize;

    for j in start..end {
        let n = to_i32(EBANDS[j + 1] - EBANDS[j]);
        let mut b1 = ((c * n * BAND_ALLOCATION[lo_idx * NB_EBANDS + j]) << lm) >> 2;
        let mut b2 = if hi_idx >= NB_ALLOC_VECTORS {
            cap[j]
        } else {
            ((c * n * BAND_ALLOCATION[hi_idx * NB_EBANDS + j]) << lm) >> 2
        };
        if b1 > 0 {
            b1 = (b1 + trim_offset[j]).max(0);
        }
        if b2 > 0 {
            b2 = (b2 + trim_offset[j]).max(0);
        }
        if lo_idx > 0 {
            b1 += offsets[j];
        }
        b2 += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits1[j] = b1;
        bits2[j] = (b2 - b1).max(0);
    }

    interp_bits2pulses(
        start,
        end,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        balance,
        skip_rsv,
        intensity,
        intensity_rsv,
        dual_stereo,
        dual_stereo_rsv,
        pulses,
        ebits,
        fine_priority,
        channels,
        lm,
        ec,
        prev,
    )
}

fn unquant_coarse_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    intra: usize,
    dec: &mut RangeDecoder<'_>,
    channels: usize,
    lm: usize,
) {
    let prob_model = &E_PROB_MODEL[lm][intra];
    let mut prev = [0.0_f32; 2];
    let (coef, beta) = if intra != 0 {
        (0.0_f32, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    let budget = to_i32(dec.storage() * 8);
    for i in start..end {
        for (c, prev_slot) in prev.iter_mut().enumerate().take(channels) {
            let tell = dec.tell();
            let qi = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                dec.laplace_decode(
                    u32::from(prob_model[pi]) << 7,
                    i32::from(prob_model[pi + 1]) << 6,
                )
            } else if budget - tell >= 2 {
                let s = to_i32(dec.icdf(&SMALL_ENERGY_ICDF, 2));
                (s >> 1) ^ -(s & 1)
            } else if budget - tell >= 1 {
                -dec.bit_logp(1)
            } else {
                -1
            };
            #[allow(clippy::cast_precision_loss)]
            let q = qi as f32;
            let idx = i + c * NB_EBANDS;
            let old_e = old_ebands[idx].max(-9.0_f32);
            old_ebands[idx] = coef * old_e + *prev_slot + q;
            *prev_slot = *prev_slot + q - beta * q;
        }
    }
}

fn unquant_fine_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    for (i, &fq) in fine_quant.iter().enumerate().take(end).skip(start) {
        if fq <= 0 {
            continue;
        }
        let fq_u = fq.cast_unsigned();
        #[allow(
            clippy::cast_precision_loss,
            reason = "1 << (14 - fq) <= 16384 fits f32 exactly"
        )]
        let step = (1_i32 << (14 - fq)) as f32 * (1.0_f32 / 16_384.0_f32);
        for c in 0..channels {
            let q2 = dec.bits(fq_u);
            #[allow(clippy::cast_precision_loss)]
            let offset = (q2 as f32 + 0.5_f32) * step - 0.5_f32;
            old_ebands[i + c * NB_EBANDS] += offset;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "RFC 6716 quant_bands.c signature"
)]
fn unquant_energy_finalise(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    let c_i = to_i32(channels);
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c_i {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "1 << (14 - fq - 1) <= 8192 fits f32 exactly"
            )]
            let step = (1_i32 << (14 - fine_quant[i] - 1)) as f32 * (1.0_f32 / 16_384.0_f32);
            for c in 0..channels {
                let q2 = dec.bits(1);
                #[allow(clippy::cast_precision_loss)]
                let offset = (q2 as f32 - 0.5_f32) * step;
                old_ebands[i + c * NB_EBANDS] += offset;
                bits_left -= 1;
            }
        }
    }
}

fn loss_distortion(
    ebands: &[f32],
    old_ebands: &[f32],
    start: usize,
    end: usize,
    channels: usize,
) -> f32 {
    let mut dist = 0.0_f32;
    for c in 0..channels {
        let off = c * NB_EBANDS;
        for i in start..end {
            let d = ebands[off + i] - old_ebands[off + i];
            dist += d * d;
        }
    }
    dist.min(200.0_f32)
}

#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy_impl(
    start: usize,
    end: usize,
    ebands: &[f32],
    old_ebands: &mut [f32],
    budget: i32,
    tell0: i32,
    prob_model: &[u8; 42],
    error: &mut [f32],
    enc: &mut RangeEncoder,
    channels: usize,
    lm: usize,
    intra: usize,
    max_decay: f32,
) -> i32 {
    let mut badness = 0_i32;
    let mut prev = [0.0_f32; 2];
    if tell0 + 3 <= budget {
        enc.bit_logp(to_i32(intra), 3);
    }
    let (coef, beta) = if intra != 0 {
        (0.0_f32, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    for i in start..end {
        for (c, prev_slot) in prev.iter_mut().enumerate().take(channels) {
            let idx = i + c * NB_EBANDS;
            let x = ebands[idx];
            let old_e = old_ebands[idx].max(-9.0_f32);
            let f = x - coef * old_e - *prev_slot;
            #[allow(clippy::cast_possible_truncation)]
            let mut qi = (0.5_f32 + f).floor() as i32;
            let decay_bound = old_ebands[idx].max(-28.0_f32) - max_decay;
            if qi < 0 && x < decay_bound {
                #[allow(clippy::cast_possible_truncation)]
                let adj = (decay_bound - x) as i32;
                qi += adj;
                if qi > 0 {
                    qi = 0;
                }
            }
            let qi0 = qi;
            let tell = enc.tell();
            let bits_left = budget - tell - 3 * to_i32(channels) * to_i32(end - i);
            if i != start && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                enc.laplace_encode(
                    &mut qi,
                    u32::from(prob_model[pi]) << 7,
                    i32::from(prob_model[pi + 1]) << 6,
                );
            } else if budget - tell >= 2 {
                qi = qi.clamp(-1, 1);
                let sym = (2 * qi) ^ (if qi < 0 { -1 } else { 0 });
                enc.icdf(sym.cast_unsigned() as usize, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = qi.min(0);
                enc.bit_logp(-qi, 1);
            } else {
                qi = -1;
            }
            #[allow(clippy::cast_precision_loss)]
            let q = qi as f32;
            error[idx] = f - q;
            badness += (qi0 - qi).abs();
            old_ebands[idx] = coef * old_e + *prev_slot + q;
            *prev_slot = *prev_slot + q - beta * q;
        }
    }
    badness
}

#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy(
    start: usize,
    end: usize,
    eff_end: usize,
    ebands: &[f32],
    old_ebands: &mut [f32],
    budget: i32,
    error: &mut [f32],
    enc: &mut RangeEncoder,
    channels: usize,
    lm: usize,
    nb_available_bytes: i32,
    force_intra: bool,
    delayed_intra: &mut f32,
    mut two_pass: bool,
    loss_rate: i32,
) {
    #[allow(
        clippy::cast_precision_loss,
        reason = "2 * channels * (end - start) <= 84 fits f32 exactly"
    )]
    let mut intra = usize::from(
        force_intra
            || (!two_pass
                && *delayed_intra > (2 * channels * (end - start)) as f32
                && nb_available_bytes > to_i32((end - start) * channels)),
    );
    #[allow(clippy::cast_precision_loss)]
    let intra_bias =
        ((budget as f32) * *delayed_intra * (loss_rate as f32)) / ((channels * 512) as f32);
    let new_distortion = loss_distortion(ebands, old_ebands, start, eff_end, channels);

    let tell = enc.tell();
    if tell + 3 > budget {
        two_pass = false;
        intra = 0;
    }
    #[allow(clippy::cast_precision_loss)]
    let max_decay = 16.0_f32.min(0.125_f32 * (nb_available_bytes as f32));

    let enc_start_state = enc.clone();
    let mut old_ebands_intra = [0.0_f32; 2 * NB_EBANDS];
    let mut error_intra = [0.0_f32; 2 * NB_EBANDS];
    let len = channels * NB_EBANDS;
    old_ebands_intra[..len].copy_from_slice(&old_ebands[..len]);

    let mut badness1 = 0_i32;
    if two_pass || intra != 0 {
        badness1 = quant_coarse_energy_impl(
            start,
            end,
            ebands,
            &mut old_ebands_intra[..len],
            budget,
            tell,
            &E_PROB_MODEL[lm][1],
            &mut error_intra[..len],
            enc,
            channels,
            lm,
            1,
            max_decay,
        );
    }

    if intra == 0 {
        let tell_intra = enc.tell_frac();
        let enc_intra_state = enc.clone();
        let nstart_bytes = enc_start_state.range_bytes();
        let intra_snapshot = enc_intra_state.range_slice(nstart_bytes).to_vec();
        *enc = enc_start_state;
        let badness2 = quant_coarse_energy_impl(
            start,
            end,
            ebands,
            &mut old_ebands[..len],
            budget,
            tell,
            &E_PROB_MODEL[lm][0],
            &mut error[..len],
            enc,
            channels,
            lm,
            0,
            max_decay,
        );
        #[allow(clippy::cast_precision_loss)]
        let choose_intra = two_pass
            && (badness1 < badness2
                || (badness1 == badness2
                    && (enc.tell_frac() as f32) + intra_bias > tell_intra as f32));
        if choose_intra {
            *enc = enc_intra_state;
            enc.copy_range_bytes(nstart_bytes, &intra_snapshot);
            old_ebands[..len].copy_from_slice(&old_ebands_intra[..len]);
            error[..len].copy_from_slice(&error_intra[..len]);
            intra = 1;
        }
    } else {
        old_ebands[..len].copy_from_slice(&old_ebands_intra[..len]);
        error[..len].copy_from_slice(&error_intra[..len]);
    }

    if intra != 0 {
        *delayed_intra = new_distortion;
    } else {
        *delayed_intra = PRED_COEF[lm] * PRED_COEF[lm] * *delayed_intra + new_distortion;
    }
}

fn quant_fine_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    error: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    enc: &mut RangeEncoder,
    channels: usize,
) {
    for (i, &fq) in fine_quant.iter().enumerate().take(end).skip(start) {
        if fq <= 0 {
            continue;
        }
        let frac = 1_i32 << fq;
        #[allow(clippy::cast_precision_loss)]
        let frac_f = frac as f32;
        #[allow(
            clippy::cast_precision_loss,
            reason = "1 << (14 - fq) <= 16384 fits f32 exactly"
        )]
        let step = (1_i32 << (14 - fq)) as f32 * (1.0_f32 / 16_384.0_f32);
        for c in 0..channels {
            let idx = i + c * NB_EBANDS;
            #[allow(clippy::cast_possible_truncation)]
            let q2 = ((error[idx] + 0.5_f32) * frac_f).floor() as i32;
            let q2 = q2.clamp(0, frac - 1);
            enc.bits(q2.cast_unsigned(), fq.cast_unsigned());
            #[allow(clippy::cast_precision_loss)]
            let offset = (q2 as f32 + 0.5_f32) * step - 0.5_f32;
            old_ebands[idx] += offset;
            error[idx] -= offset;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_energy_finalise(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    error: &[f32],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    enc: &mut RangeEncoder,
    channels: usize,
) {
    let c_i = to_i32(channels);
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c_i {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "1 << (14 - fq - 1) <= 8192 fits f32 exactly"
            )]
            let step = (1_i32 << (14 - fine_quant[i] - 1)) as f32 * (1.0_f32 / 16_384.0_f32);
            for c in 0..channels {
                let idx = i + c * NB_EBANDS;
                let q2 = u32::from(error[idx] >= 0.0_f32);
                enc.bits(q2, 1);
                #[allow(clippy::cast_precision_loss)]
                let offset = (q2 as f32 - 0.5_f32) * step;
                old_ebands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}

fn tf_decode(
    start: usize,
    end: usize,
    is_transient: usize,
    tf_res: &mut [i32; NB_EBANDS],
    lm: usize,
    dec: &mut RangeDecoder<'_>,
) {
    let mut budget = to_i32(dec.storage() * 8);
    let mut tell = dec.tell();
    let mut logp = if is_transient != 0 { 2_u32 } else { 4_u32 };
    let tf_select_rsv = lm > 0 && tell + logp.cast_signed() < budget;
    if tf_select_rsv {
        budget -= 1;
    }
    let mut tf_changed = 0_i32;
    let mut curr = 0_i32;
    for slot in &mut tf_res[start..end] {
        if tell + logp.cast_signed() <= budget {
            curr ^= dec.bit_logp(logp);
            tell = dec.tell();
            tf_changed |= curr;
        }
        *slot = curr;
        logp = if is_transient != 0 { 4 } else { 5 };
    }
    let mut tf_select = 0_usize;
    let base = 4 * is_transient;
    if tf_select_rsv
        && TF_SELECT_TABLE[lm][base + tf_changed.cast_unsigned() as usize]
            != TF_SELECT_TABLE[lm][base + 2 + tf_changed.cast_unsigned() as usize]
    {
        tf_select = dec.bit_logp(1).cast_unsigned() as usize;
    }
    for slot in &mut tf_res[start..end] {
        *slot =
            i32::from(TF_SELECT_TABLE[lm][base + 2 * tf_select + slot.cast_unsigned() as usize]);
    }
}

fn tf_encode(
    start: usize,
    end: usize,
    is_transient: usize,
    tf_res: &mut [i32; NB_EBANDS],
    lm: usize,
    mut tf_select: usize,
    enc: &mut RangeEncoder,
) {
    let mut budget = to_i32(enc.storage() * 8);
    let mut tell = enc.tell();
    let mut logp = if is_transient != 0 { 2_u32 } else { 4_u32 };
    let tf_select_rsv = lm > 0 && tell + logp.cast_signed() < budget;
    if tf_select_rsv {
        budget -= 1;
    }
    let mut curr = 0_i32;
    let mut tf_changed = 0_i32;
    for slot in &mut tf_res[start..end] {
        if tell + logp.cast_signed() <= budget {
            enc.bit_logp(*slot ^ curr, logp);
            tell = enc.tell();
            curr = *slot;
            tf_changed |= curr;
        } else {
            *slot = curr;
        }
        logp = if is_transient != 0 { 4 } else { 5 };
    }
    let base = 4 * is_transient;
    if tf_select_rsv
        && TF_SELECT_TABLE[lm][base + tf_changed.cast_unsigned() as usize]
            != TF_SELECT_TABLE[lm][base + 2 + tf_changed.cast_unsigned() as usize]
    {
        enc.bit_logp(to_i32(tf_select), 1);
    } else {
        tf_select = 0;
    }
    for slot in &mut tf_res[start..end] {
        *slot =
            i32::from(TF_SELECT_TABLE[lm][base + 2 * tf_select + slot.cast_unsigned() as usize]);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "faithful recursive RFC 6716 bands.c quant_band port"
)]
fn quant_band(
    i: usize,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    mut n: usize,
    mut b: i32,
    spread: usize,
    mut b_blocks: usize,
    intensity: usize,
    mut tf_change: i32,
    lowband: Option<&mut [f32]>,
    ec: &mut EcCtx<'_, '_>,
    remaining_bits: &mut i32,
    mut lm: i32,
    mut lowband_out: Option<&mut [f32]>,
    band_e: Option<&[f32]>,
    level: usize,
    seed: &mut u32,
    gain: f32,
    mut fill: u32,
) -> u32 {
    let encode = ec.is_encode();
    let n0 = n;
    let mut n_b = n / b_blocks;
    let mut b0 = b_blocks;
    let mut time_divide = 0_usize;
    let mut recombine = 0_usize;
    let mut inv = 0_i32;
    let mid;
    let side;
    let long_blocks = b0 == 1;
    let stereo = y.is_some();
    let mut split = stereo;
    let mut cm = 0_u32;

    if n == 1 {
        let mut sign = 0_u32;
        if *remaining_bits >= (1 << BITRES) {
            sign = if encode {
                let s = u32::from(x[0] < 0.0);
                ec.bits(s, 1)
            } else {
                ec.bits(0, 1)
            };
            *remaining_bits -= 1 << BITRES;
        }
        x[0] = if sign != 0 { -1.0 } else { 1.0 };
        if let Some(yv) = y.as_deref_mut() {
            let mut ysign = 0_u32;
            if *remaining_bits >= (1 << BITRES) {
                ysign = if encode {
                    let s = u32::from(yv[0] < 0.0);
                    ec.bits(s, 1)
                } else {
                    ec.bits(0, 1)
                };
                *remaining_bits -= 1 << BITRES;
            }
            yv[0] = if ysign != 0 { -1.0 } else { 1.0 };
        }
        if let Some(lbo) = lowband_out {
            lbo[0] = x[0];
        }
        return 1;
    }

    // Store lowband copy in a local stack buffer if we need to transform it in place.
    let mut local_lb = [0.0_f32; 256];
    let mut lowband: Option<&mut [f32]> = lowband;
    if !stereo && level == 0 {
        if tf_change > 0 {
            recombine = tf_change.cast_unsigned() as usize;
        }
        let need_copy = recombine > 0 || ((n_b & 1) == 0 && tf_change < 0) || b0 > 1;
        if need_copy && let Some(lb) = lowband.take() {
            local_lb[..n].copy_from_slice(&lb[..n]);
            lowband = Some(&mut local_lb[..n]);
        }
        for k in 0..recombine {
            if encode {
                haar1(x, n >> k, 1 << k);
            }
            if let Some(lb) = lowband.as_deref_mut() {
                haar1(lb, n >> k, 1 << k);
            }
            fill = BIT_INTERLEAVE_TABLE[(fill & 0xF) as usize]
                | (BIT_INTERLEAVE_TABLE[((fill >> 4) & 0xF) as usize] << 2);
        }
        b_blocks >>= recombine;
        n_b <<= recombine;
        while (n_b & 1) == 0 && tf_change < 0 {
            if encode {
                haar1(x, n_b, b_blocks);
            }
            if let Some(lb) = lowband.as_deref_mut() {
                haar1(lb, n_b, b_blocks);
            }
            fill |= fill << b_blocks;
            b_blocks <<= 1;
            n_b >>= 1;
            time_divide += 1;
            tf_change += 1;
        }
        b0 = b_blocks;
        if b0 > 1 {
            if encode {
                deinterleave_hadamard(x, n_b >> recombine, b0 << recombine, long_blocks);
            }
            if let Some(lb) = lowband.as_deref_mut() {
                deinterleave_hadamard(lb, n_b >> recombine, b0 << recombine, long_blocks);
            }
        }
    }
    let n_b0 = n_b;

    // Check mono recursive split.
    let cache_off = CACHE_INDEX[((lm + 1).cast_unsigned() as usize) * NB_EBANDS + i];
    if !stereo && lm != -1 && n > 2 && cache_off >= 0 {
        let cache = &CACHE_BITS[cache_off.cast_unsigned() as usize..];
        let max_bits = i32::from(cache[usize::from(cache[0])]) + 12;
        if b > max_bits {
            n >>= 1;
            split = true;
            lm -= 1;
            if b_blocks == 1 {
                fill = (fill & 1) | (fill << 1);
            }
            b_blocks = (b_blocks + 1) >> 1;
        }
    }

    if split {
        let (x_half, y_half): (&mut [f32], &mut [f32]) = if let Some(yv) = y.take() {
            (x, yv)
        } else {
            x.split_at_mut(n)
        };
        let pulse_cap = LOG_N[i] + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1)
            - if stereo && n == 2 {
                QTHETA_OFFSET_TWOPHASE
            } else {
                QTHETA_OFFSET
            };
        let mut qn = compute_qn(n, b, offset, pulse_cap, stereo);
        if stereo && i >= intensity {
            qn = 1;
        }
        let mut itheta = if encode {
            stereo_itheta(x_half, y_half, stereo, n)
        } else {
            0
        };
        let tell = ec.tell_frac();
        if qn != 1 {
            if encode {
                itheta = (itheta * qn + 8_192) >> 14;
            }
            if stereo && n > 2 {
                let p0 = 3_i32;
                let x0 = qn / 2;
                let ft = (p0 * (x0 + 1) + x0).cast_unsigned();
                match ec {
                    EcCtx::Enc(enc) => {
                        let fl = if itheta <= x0 {
                            p0 * itheta
                        } else {
                            (itheta - 1 - x0) + (x0 + 1) * p0
                        };
                        let fh = if itheta <= x0 {
                            p0 * (itheta + 1)
                        } else {
                            (itheta - x0) + (x0 + 1) * p0
                        };
                        enc.encode(fl.cast_unsigned(), fh.cast_unsigned(), ft);
                    }
                    EcCtx::Dec(dec) => {
                        let fs = dec.decode(ft).cast_signed();
                        let xv = if fs < (x0 + 1) * p0 {
                            fs / p0
                        } else {
                            x0 + 1 + (fs - (x0 + 1) * p0)
                        };
                        let fl = if xv <= x0 {
                            p0 * xv
                        } else {
                            (xv - 1 - x0) + (x0 + 1) * p0
                        };
                        let fh = if xv <= x0 {
                            p0 * (xv + 1)
                        } else {
                            (xv - x0) + (x0 + 1) * p0
                        };
                        dec.update(fl.cast_unsigned(), fh.cast_unsigned(), ft);
                        itheta = xv;
                    }
                }
            } else if b0 > 1 || stereo {
                itheta = ec
                    .uint(itheta.cast_unsigned(), (qn + 1).cast_unsigned())
                    .cast_signed();
            } else {
                let qn_half = qn >> 1;
                let ft = (qn_half + 1) * (qn_half + 1);
                match ec {
                    EcCtx::Enc(enc) => {
                        let fs = if itheta <= qn_half {
                            itheta + 1
                        } else {
                            qn + 1 - itheta
                        };
                        let fl = if itheta <= qn_half {
                            (itheta * (itheta + 1)) >> 1
                        } else {
                            ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1)
                        };
                        enc.encode(
                            fl.cast_unsigned(),
                            (fl + fs).cast_unsigned(),
                            ft.cast_unsigned(),
                        );
                    }
                    EcCtx::Dec(dec) => {
                        let fm = dec.decode(ft.cast_unsigned()).cast_signed();
                        let (fl, fs);
                        if fm < ((qn_half * (qn_half + 1)) >> 1) {
                            itheta =
                                ((isqrt32((8 * fm + 1).cast_unsigned()) - 1) >> 1).cast_signed();
                            fs = itheta + 1;
                            fl = (itheta * (itheta + 1)) >> 1;
                        } else {
                            let d = (ft - fm - 1).cast_unsigned();
                            itheta = (2 * (qn + 1) - isqrt32(8 * d + 1).cast_signed()) >> 1;
                            fs = qn + 1 - itheta;
                            fl = ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
                        }
                        dec.update(
                            fl.cast_unsigned(),
                            (fl + fs).cast_unsigned(),
                            ft.cast_unsigned(),
                        );
                    }
                }
            }
            itheta = (itheta * 16_384) / qn;
            if encode && stereo {
                if itheta == 0 {
                    if let Some(be) = band_e {
                        intensity_stereo(x_half, y_half, be, i, n);
                    }
                } else {
                    stereo_split(x_half, y_half, n);
                }
            }
        } else if stereo {
            if encode {
                inv = i32::from(itheta > 8_192);
                if inv != 0 {
                    for v in &mut y_half[..n] {
                        *v = -*v;
                    }
                }
                if let Some(be) = band_e {
                    intensity_stereo(x_half, y_half, be, i, n);
                }
            }
            if b > (2 << BITRES) && *remaining_bits > (2 << BITRES) {
                inv = ec.bit_logp(inv, 2);
            } else {
                inv = 0;
            }
            itheta = 0;
        }

        let qalloc = ec.tell_frac() - tell;
        b -= qalloc;
        let orig_fill = fill;
        let mut delta;
        let (imid, iside);
        if itheta == 0 {
            imid = 32_767;
            iside = 0;
            fill &= (1_u32 << b_blocks) - 1;
            delta = -16_384;
        } else if itheta == 16_384 {
            imid = 0;
            iside = 32_767;
            fill &= ((1_u32 << b_blocks) - 1) << b_blocks;
            delta = 16_384;
        } else {
            imid = bitexact_cos(itheta);
            iside = bitexact_cos(16_384 - itheta);
            delta = frac_mul16((to_i32(n) - 1) << 7, bitexact_log2tan(iside, imid));
        }
        #[allow(clippy::cast_precision_loss)]
        {
            mid = (imid as f32) * (1.0_f32 / 32_768.0_f32);
            side = (iside as f32) * (1.0_f32 / 32_768.0_f32);
        }

        if n == 2 && stereo {
            let mut sbits = 0_i32;
            if itheta != 0 && itheta != 16_384 {
                sbits = 1 << BITRES;
            }
            let mbits = b - sbits;
            let use_y = itheta > 8_192;
            *remaining_bits -= qalloc + sbits;
            let (x2, y2): (&mut [f32], &mut [f32]) = if use_y {
                (y_half, x_half)
            } else {
                (x_half, y_half)
            };
            let mut sign = 0_i32;
            if sbits != 0 {
                sign = if encode {
                    let s = i32::from(x2[0] * y2[1] - x2[1] * y2[0] < 0.0);
                    ec.bits(s.cast_unsigned(), 1).cast_signed()
                } else {
                    ec.bits(0, 1).cast_signed()
                };
            }
            sign = 1 - 2 * sign;
            cm = quant_band(
                i,
                x2,
                None,
                n,
                mbits,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lowband,
                ec,
                remaining_bits,
                lm,
                lowband_out,
                None,
                level,
                seed,
                gain,
                orig_fill,
            );
            #[allow(clippy::cast_precision_loss)]
            let sf = sign as f32;
            y2[0] = -sf * x2[1];
            y2[1] = sf * x2[0];
            x_half[0] *= mid;
            x_half[1] *= mid;
            y_half[0] *= side;
            y_half[1] *= side;
            let t0 = x_half[0];
            x_half[0] = t0 - y_half[0];
            y_half[0] += t0;
            let t1 = x_half[1];
            x_half[1] = t1 - y_half[1];
            y_half[1] += t1;
            if inv != 0 {
                for v in &mut y_half[..n] {
                    *v = -*v;
                }
            }
            return cm;
        }

        if b0 > 1 && !stereo && (itheta & 0x3FFF) != 0 {
            if itheta > 8_192 {
                delta -= delta >> (4 - lm);
            } else {
                delta = 0.min(delta + (to_i32(n) << BITRES >> (5 - lm)));
            }
        }
        let mut mbits = ((b - delta) / 2).clamp(0, b);
        let mut sbits = b - mbits;
        *remaining_bits -= qalloc;

        let (lb1, lb2): (Option<&mut [f32]>, Option<&mut [f32]>) = match lowband {
            Some(lb) if !stereo => {
                let (a, b_slice) = lb.split_at_mut(n);
                (Some(a), Some(b_slice))
            }
            Some(lb) => (Some(lb), None),
            None => (None, None),
        };
        let next_lowband_out1 = if stereo { lowband_out.take() } else { None };
        let next_level = if stereo { level } else { level + 1 };
        let mid_gain = if stereo { 1.0_f32 } else { gain * mid };
        let side_gain = gain * side;
        let cm_shift = if stereo { 0 } else { b0 >> 1 };

        let rebalance0 = *remaining_bits;
        if mbits >= sbits {
            cm = quant_band(
                i,
                x_half,
                None,
                n,
                mbits,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1,
                ec,
                remaining_bits,
                lm,
                next_lowband_out1,
                None,
                next_level,
                seed,
                mid_gain,
                fill,
            );
            let reb = mbits - (rebalance0 - *remaining_bits);
            if reb > (3 << BITRES) && itheta != 0 {
                sbits += reb - (3 << BITRES);
            }
            cm |= quant_band(
                i,
                y_half,
                None,
                n,
                sbits,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb2,
                ec,
                remaining_bits,
                lm,
                None,
                None,
                next_level,
                seed,
                side_gain,
                fill >> b_blocks,
            ) << cm_shift;
        } else {
            cm = quant_band(
                i,
                y_half,
                None,
                n,
                sbits,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb2,
                ec,
                remaining_bits,
                lm,
                None,
                None,
                next_level,
                seed,
                side_gain,
                fill >> b_blocks,
            ) << cm_shift;
            let reb = sbits - (rebalance0 - *remaining_bits);
            if reb > (3 << BITRES) && itheta != 16_384 {
                mbits += reb - (3 << BITRES);
            }
            cm |= quant_band(
                i,
                x_half,
                None,
                n,
                mbits,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1,
                ec,
                remaining_bits,
                lm,
                next_lowband_out1,
                None,
                next_level,
                seed,
                mid_gain,
                fill,
            );
        }

        if stereo {
            stereo_merge(x_half, y_half, mid, n);
            if inv != 0 {
                for v in &mut y_half[..n] {
                    *v = -*v;
                }
            }
            return cm;
        }
    } else {
        // Basic no-split case.
        let mut q = bits2pulses(i, lm, b);
        let mut curr_bits = pulses2bits(i, lm, q);
        *remaining_bits -= curr_bits;
        while *remaining_bits < 0 && q > 0 {
            *remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(i, lm, q);
            *remaining_bits -= curr_bits;
        }
        if q != 0 {
            let k = get_pulses(q);
            cm = match ec {
                EcCtx::Enc(enc) => alg_quant(x, n, k, spread, b_blocks, enc, gain),
                EcCtx::Dec(dec) => alg_unquant(x, n, k, spread, b_blocks, dec, gain),
            };
        } else {
            let cm_mask = (1_u32 << b_blocks) - 1;
            fill &= cm_mask;
            if fill == 0 {
                x[..n].fill(0.0);
            } else {
                if let Some(lb) = lowband {
                    for j in 0..n {
                        *seed = celt_lcg_rand(*seed);
                        let tmp = if (*seed & 0x8000) != 0 {
                            1.0_f32 / 256.0_f32
                        } else {
                            -1.0_f32 / 256.0_f32
                        };
                        x[j] = lb[j] + tmp;
                    }
                    cm = fill;
                } else {
                    for v in &mut x[..n] {
                        *seed = celt_lcg_rand(*seed);
                        #[allow(clippy::cast_precision_loss)]
                        {
                            *v = ((*seed).cast_signed() >> 20) as f32;
                        }
                    }
                    cm = cm_mask;
                }
                renormalise_vector(x, n, gain);
            }
        }
    }

    if !stereo && level == 0 {
        if b0 > 1 {
            interleave_hadamard(x, n_b >> recombine, b0 << recombine, long_blocks);
        }
        let mut cur_nb = n_b0;
        let mut cur_bits = b0;
        for _ in 0..time_divide {
            cur_bits >>= 1;
            cur_nb <<= 1;
            cm |= cm >> cur_bits;
            haar1(x, cur_nb, cur_bits);
        }
        for k in 0..recombine {
            cm = BIT_DEINTERLEAVE_TABLE[(cm & 0xF) as usize];
            haar1(x, n0 >> k, 1 << k);
        }
        cur_bits <<= recombine;
        if let Some(lbo) = lowband_out {
            #[allow(clippy::cast_precision_loss)]
            let scale = (n0 as f32).sqrt();
            for j in 0..n0 {
                lbo[j] = scale * x[j];
            }
        }
        cm &= (1_u32 << cur_bits) - 1;
    }
    cm
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "faithful RFC 6716 bands.c quant_all_bands port"
)]
fn quant_all_bands(
    start: usize,
    end: usize,
    x_buf: &mut [f32],
    mut y_buf: Option<&mut [f32]>,
    collapse_masks: &mut [u8],
    band_e: Option<&[f32]>,
    pulses: &[i32; NB_EBANDS],
    short_blocks: usize,
    spread: usize,
    mut dual_stereo: i32,
    intensity: usize,
    tf_res: &[i32; NB_EBANDS],
    total_bits: i32,
    mut balance: i32,
    ec: &mut EcCtx<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
) {
    let m = 1_usize << lm;
    let b_blocks = if short_blocks != 0 { m } else { 1 };
    let channels = if y_buf.is_some() { 2 } else { 1 };
    let norm_len = m * EBANDS[NB_EBANDS];
    let mut norm = vec![0.0_f32; channels * norm_len];

    let mut lowband_offset = 0_usize;
    let mut update_lowband = true;

    for i in start..end {
        let off = m * EBANDS[i];
        let n = m * EBANDS[i + 1] - off;
        let tell = ec.tell_frac();
        if i != start {
            balance -= tell;
        }
        let mut remaining_bits = total_bits - tell - 1;
        let b = if i < coded_bands {
            let curr_balance = balance / 3.min(to_i32(coded_bands - i));
            (pulses[i] + curr_balance)
                .min(remaining_bits + 1)
                .clamp(0, 16_383)
        } else {
            0
        };

        // RFC 8251 §9: hybrid folding fix (harmless no-op for CELT-only start==0).
        if (m * EBANDS[i] >= n + m * EBANDS[start] || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }
        if i == start + 1 && start + 2 <= NB_EBANDS {
            let n1 = m * (EBANDS[start + 1] - EBANDS[start]);
            let n2 = m * (EBANDS[start + 2] - EBANDS[start + 1]);
            let base = m * EBANDS[start];
            if n2 > n1 && 2 * n1 >= n2 {
                let copy_len = n2 - n1;
                let src = base + 2 * n1 - n2;
                let dst = base + n1;
                norm.copy_within(src..src + copy_len, dst);
                if channels == 2 {
                    norm.copy_within(norm_len + src..norm_len + src + copy_len, norm_len + dst);
                }
            }
        }

        let tf_change = tf_res[i];
        let mut effective_lowband = None;
        let mut x_cm;
        let mut y_cm;
        if lowband_offset != 0 && (spread != SPREAD_AGGRESSIVE || b_blocks > 1 || tf_change < 0) {
            let eff = (m * EBANDS[start]).max((m * EBANDS[lowband_offset]).saturating_sub(n));
            let mut fold_start = lowband_offset;
            while fold_start > 0 {
                fold_start -= 1;
                if m * EBANDS[fold_start] <= eff {
                    break;
                }
            }
            let mut fold_end = lowband_offset.saturating_sub(1);
            while fold_end + 1 < i && m * EBANDS[fold_end + 1] < eff + n {
                fold_end += 1;
            }
            fold_end = (fold_end + 1).min(i);
            x_cm = 0_u32;
            y_cm = 0_u32;
            let mut fi = fold_start;
            loop {
                x_cm |= u32::from(collapse_masks[fi * channels]);
                y_cm |= u32::from(collapse_masks[fi * channels + channels - 1]);
                fi += 1;
                if fi >= fold_end {
                    break;
                }
            }
            effective_lowband = Some(eff);
        } else {
            x_cm = (1_u32 << b_blocks) - 1;
            y_cm = x_cm;
        }

        if dual_stereo != 0 && i == intensity {
            dual_stereo = 0;
            for j in (m * EBANDS[start])..(m * EBANDS[i]) {
                norm[j] = norm[j].midpoint(norm[norm_len + j]);
            }
        }

        let (norm1, norm2) = norm.split_at_mut(norm_len);
        if i >= EFF_EBANDS {
            continue;
        }

        // Split norm buffers cleanly so `lowband` (always < off) and `lowband_out` (at off) never alias.
        if dual_stereo != 0 {
            let (left_norm1, right_norm1) = norm1.split_at_mut(off);
            let lb1 = effective_lowband
                .filter(|&eff| eff + n <= off)
                .map(|eff| &mut left_norm1[eff..eff + n]);
            x_cm = quant_band(
                i,
                &mut x_buf[off..off + n],
                None,
                n,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1,
                ec,
                &mut remaining_bits,
                to_i32(lm),
                Some(&mut right_norm1[..n]),
                band_e,
                0,
                seed,
                1.0_f32,
                x_cm,
            );
            let (left_norm2, right_norm2) = norm2.split_at_mut(off);
            let lb2 = effective_lowband
                .filter(|&eff| eff + n <= off)
                .map(|eff| &mut left_norm2[eff..eff + n]);
            let y_slice = y_buf
                .as_deref_mut()
                .map_or(&mut x_buf[off..off + n], |yb| &mut yb[off..off + n]);
            y_cm = quant_band(
                i,
                y_slice,
                None,
                n,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb2,
                ec,
                &mut remaining_bits,
                to_i32(lm),
                Some(&mut right_norm2[..n]),
                band_e,
                0,
                seed,
                1.0_f32,
                y_cm,
            );
        } else {
            let (left_norm1, right_norm1) = norm1.split_at_mut(off);
            let lb1 = effective_lowband
                .filter(|&eff| eff + n <= off)
                .map(|eff| &mut left_norm1[eff..eff + n]);
            let y_opt = y_buf.as_deref_mut().map(|yb| &mut yb[off..off + n]);
            x_cm = quant_band(
                i,
                &mut x_buf[off..off + n],
                y_opt,
                n,
                b,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1,
                ec,
                &mut remaining_bits,
                to_i32(lm),
                Some(&mut right_norm1[..n]),
                band_e,
                0,
                seed,
                1.0_f32,
                x_cm | y_cm,
            );
            y_cm = x_cm;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            collapse_masks[i * channels] = x_cm as u8;
            collapse_masks[i * channels + channels - 1] = y_cm as u8;
        }
        balance += pulses[i] + tell;
        update_lowband = b > (to_i32(n) << BITRES);
    }
}

#[allow(clippy::too_many_arguments)]
fn anti_collapse(
    x_buf: &mut [f32],
    collapse_masks: &[u8],
    lm: usize,
    channels: usize,
    size: usize,
    start: usize,
    end: usize,
    log_e: &[f32],
    prev1_log_e: &[f32],
    prev2_log_e: &[f32],
    pulses: &[i32; NB_EBANDS],
    mut seed: u32,
) {
    for i in start..end {
        let n0 = EBANDS[i + 1] - EBANDS[i];
        let n = n0 << lm;
        #[allow(clippy::cast_precision_loss)]
        let depth = ((1 + pulses[i]) / to_i32(n)) as f32;
        let thresh = 0.5_f32 * (-0.125_f32 * depth).exp2();
        #[allow(clippy::cast_precision_loss)]
        let sqrt_1 = 1.0_f32 / (n as f32).sqrt();
        for c in 0..channels {
            let mut prev1 = prev1_log_e[c * NB_EBANDS + i];
            let mut prev2 = prev2_log_e[c * NB_EBANDS + i];
            if channels == 1 {
                prev1 = prev1.max(prev1_log_e[NB_EBANDS + i]);
                prev2 = prev2.max(prev2_log_e[NB_EBANDS + i]);
            }
            let ediff = (log_e[c * NB_EBANDS + i] - prev1.min(prev2)).max(0.0_f32);
            let mut r = 2.0_f32 * (-ediff).exp2();
            if lm == 3 {
                r *= std::f32::consts::SQRT_2;
            }
            r = thresh.min(r) * sqrt_1;
            let x_off = c * size + (EBANDS[i] << lm);
            let x = &mut x_buf[x_off..x_off + n];
            let mut renorm = false;
            for k in 0..(1_usize << lm) {
                if (u32::from(collapse_masks[i * channels + c]) & (1_u32 << k)) == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x[(j << lm) + k] = if (seed & 0x8000) != 0 { r } else { -r };
                    }
                    renorm = true;
                }
            }
            if renorm {
                renormalise_vector(x, n, 1.0_f32);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn comb_filter_in_place(
    buf: &mut [f32],
    base: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
    overlap: usize,
) {
    let g00 = g0 * COMB_FILTER_GAINS[tapset0][0];
    let g01 = g0 * COMB_FILTER_GAINS[tapset0][1];
    let g02 = g0 * COMB_FILTER_GAINS[tapset0][2];
    let g10 = g1 * COMB_FILTER_GAINS[tapset1][0];
    let g11 = g1 * COMB_FILTER_GAINS[tapset1][1];
    let g12 = g1 * COMB_FILTER_GAINS[tapset1][2];

    for (i, &w) in WINDOW120.iter().enumerate().take(overlap) {
        let f = w * w;
        let f0 = 1.0_f32 - f;
        let xi = base + i;
        let p0 = xi - t0;
        let p1 = xi - t1;
        buf[xi] += f0 * g00 * buf[p0]
            + f0 * g01 * (buf[p0 - 1] + buf[p0 + 1])
            + f0 * g02 * (buf[p0 - 2] + buf[p0 + 2])
            + f * g10 * buf[p1]
            + f * g11 * (buf[p1 - 1] + buf[p1 + 1])
            + f * g12 * (buf[p1 - 2] + buf[p1 + 2]);
    }
    for i in overlap..n {
        let xi = base + i;
        let p1 = xi - t1;
        buf[xi] +=
            g10 * buf[p1] + g11 * (buf[p1 - 1] + buf[p1 + 1]) + g12 * (buf[p1 - 2] + buf[p1 + 2]);
    }
}

#[allow(clippy::too_many_arguments)]
fn comb_filter_fir(
    y: &mut [f32],
    x: &[f32],
    x_base: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
    overlap: usize,
) {
    let g00 = g0 * COMB_FILTER_GAINS[tapset0][0];
    let g01 = g0 * COMB_FILTER_GAINS[tapset0][1];
    let g02 = g0 * COMB_FILTER_GAINS[tapset0][2];
    let g10 = g1 * COMB_FILTER_GAINS[tapset1][0];
    let g11 = g1 * COMB_FILTER_GAINS[tapset1][1];
    let g12 = g1 * COMB_FILTER_GAINS[tapset1][2];

    for (i, &w) in WINDOW120.iter().enumerate().take(overlap) {
        let f = w * w;
        let f0 = 1.0_f32 - f;
        let xi = x_base + i;
        let p0 = xi - t0;
        let p1 = xi - t1;
        y[i] = x[xi]
            + f0 * g00 * x[p0]
            + f0 * g01 * (x[p0 - 1] + x[p0 + 1])
            + f0 * g02 * (x[p0 - 2] + x[p0 + 2])
            + f * g10 * x[p1]
            + f * g11 * (x[p1 - 1] + x[p1 + 1])
            + f * g12 * (x[p1 - 2] + x[p1 + 2]);
    }
    for (i, y_slot) in y.iter_mut().enumerate().take(n).skip(overlap) {
        let xi = x_base + i;
        let p1 = xi - t1;
        *y_slot =
            x[xi] + g10 * x[p1] + g11 * (x[p1 - 1] + x[p1 + 1]) + g12 * (x[p1 - 2] + x[p1 + 2]);
    }
}

fn celt_lpc(lpc: &mut [f32], ac: &[f32], p: usize) {
    lpc[..p].fill(0.0);
    if ac[0] == 0.0 {
        return;
    }
    let mut error = ac[0];
    for i in 0..p {
        let mut rr = 0.0_f32;
        for j in 0..i {
            rr += lpc[j] * ac[i - j];
        }
        rr += ac[i + 1];
        let r = -rr / error;
        lpc[i] = r;
        for j in 0..((i + 1) >> 1) {
            let t1 = lpc[j];
            let t2 = lpc[i - 1 - j];
            lpc[j] = t1 + r * t2;
            lpc[i - 1 - j] = t2 + r * t1;
        }
        error -= r * r * error;
        if error < 0.001_f32 * ac[0] {
            break;
        }
    }
}

fn celt_fir(x: &mut [f32], num: &[f32], n: usize, ord: usize, mem: &mut [f32]) {
    for xi in &mut x[..n] {
        let cur = *xi;
        let mut sum = cur;
        for j in 0..ord {
            sum += num[j] * mem[j];
        }
        for j in (1..ord).rev() {
            mem[j] = mem[j - 1];
        }
        if ord > 0 {
            mem[0] = cur;
        }
        *xi = sum;
    }
}

fn celt_iir(x: &mut [f32], den: &[f32], n: usize, ord: usize, mem: &mut [f32]) {
    for xi in &mut x[..n] {
        let mut sum = *xi;
        for j in 0..ord {
            sum -= den[j] * mem[j];
        }
        for j in (1..ord).rev() {
            mem[j] = mem[j - 1];
        }
        if ord > 0 {
            mem[0] = sum;
        }
        *xi = sum;
    }
}

fn celt_autocorr(x: &[f32], ac: &mut [f32], overlap: usize, lag: usize, n: usize) {
    let mut xx = vec![0.0_f32; n];
    xx.copy_from_slice(&x[..n]);
    for i in 0..overlap {
        xx[i] *= WINDOW120[i];
        xx[n - i - 1] *= WINDOW120[i];
    }
    for k in (0..=lag).rev() {
        let mut d = 0.0_f32;
        for i in k..n {
            d += xx[i] * xx[i - k];
        }
        ac[k] = d;
    }
    ac[0] += 10.0_f32;
}

fn find_best_pitch(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize) -> [usize; 2] {
    let mut syy = 1.0_f32;
    let mut best_num = [-1.0_f32; 2];
    let mut best_den = [0.0_f32; 2];
    let mut best_pitch = [0_usize, 1];
    for &yv in &y[..len] {
        syy += yv * yv;
    }
    for i in 0..max_pitch {
        if xcorr[i] > 0.0 {
            let num = xcorr[i] * xcorr[i];
            if num * best_den[1] > best_num[1] * syy {
                if num * best_den[0] > best_num[0] * syy {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best_pitch[1] = best_pitch[0];
                    best_num[0] = num;
                    best_den[0] = syy;
                    best_pitch[0] = i;
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best_pitch[1] = i;
                }
            }
        }
        syy += y[i + len] * y[i + len] - y[i] * y[i];
        syy = syy.max(1.0_f32);
    }
    best_pitch
}

fn pitch_downsample(ch0: &[f32], ch1: Option<&[f32]>, x_lp: &mut [f32], len: usize) {
    let half = len >> 1;
    x_lp[0] = 0.25_f32 * ch0[1] + 0.5_f32 * ch0[0];
    for i in 1..half {
        x_lp[i] = 0.25_f32 * (ch0[2 * i - 1] + ch0[2 * i + 1]) + 0.5_f32 * ch0[2 * i];
    }
    if let Some(c1) = ch1 {
        x_lp[0] += 0.25_f32 * c1[1] + 0.5_f32 * c1[0];
        for i in 1..half {
            x_lp[i] += 0.25_f32 * (c1[2 * i - 1] + c1[2 * i + 1]) + 0.5_f32 * c1[2 * i];
        }
    }
    let mut ac = [0.0_f32; 5];
    celt_autocorr(x_lp, &mut ac, 0, 4, half);
    ac[0] *= 1.0001_f32;
    for (i, a) in ac.iter_mut().enumerate().skip(1) {
        #[allow(clippy::cast_precision_loss)]
        let fi = 0.008_f32 * (i as f32);
        *a -= *a * fi * fi;
    }
    let mut lpc = [0.0_f32; 4];
    celt_lpc(&mut lpc, &ac, 4);
    let mut tmp = 1.0_f32;
    for coeff in &mut lpc {
        tmp *= 0.9_f32;
        *coeff *= tmp;
    }
    let mut mem = [0.0_f32; 4];
    celt_fir(x_lp, &lpc, half, 4, &mut mem);
    let mut mem1 = [0.0_f32; 1];
    celt_fir(x_lp, &[0.8_f32], half, 1, &mut mem1);
}

fn pitch_search(x_lp: &[f32], y: &[f32], len: usize, max_pitch: usize) -> usize {
    let lag = len + max_pitch;
    let len4 = len >> 2;
    let lag4 = lag >> 2;
    let mut x_lp4 = vec![0.0_f32; len4];
    let mut y_lp4 = vec![0.0_f32; lag4];
    let mut xcorr = vec![0.0_f32; max_pitch >> 1];
    for j in 0..len4 {
        x_lp4[j] = x_lp[2 * j];
    }
    for j in 0..lag4 {
        y_lp4[j] = y[2 * j];
    }
    for i in 0..(max_pitch >> 2) {
        let mut sum = 0.0_f32;
        for j in 0..len4 {
            sum += x_lp4[j] * y_lp4[i + j];
        }
        xcorr[i] = sum.max(-1.0_f32);
    }
    let bp4 = find_best_pitch(&xcorr, &y_lp4, len4, max_pitch >> 2);
    let mp2 = max_pitch >> 1;
    let len2 = len >> 1;
    for i in 0..mp2 {
        xcorr[i] = 0.0;
        let d0 = i.abs_diff(2 * bp4[0]);
        let d1 = i.abs_diff(2 * bp4[1]);
        if d0 > 2 && d1 > 2 {
            continue;
        }
        let mut sum = 0.0_f32;
        for j in 0..len2 {
            sum += x_lp[j] * y[i + j];
        }
        xcorr[i] = sum.max(-1.0_f32);
    }
    let bp2 = find_best_pitch(&xcorr, y, len2, mp2);
    let offset = if bp2[0] > 0 && bp2[0] < mp2 - 1 {
        let a = xcorr[bp2[0] - 1];
        let b = xcorr[bp2[0]];
        let c = xcorr[bp2[0] + 1];
        if (c - a) > 0.7_f32 * (b - a) {
            1_i32
        } else if (a - c) > 0.7_f32 * (b - c) {
            -1_i32
        } else {
            0
        }
    } else {
        0
    };
    (to_i32(2 * bp2[0]) - offset).max(0).cast_unsigned() as usize
}

#[allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    reason = "RFC 6716 pitch.c remove_doubling naming and indexed correlation"
)]
fn remove_doubling(
    x: &[f32],
    maxperiod0: usize,
    minperiod0: usize,
    n0: usize,
    t0_ref: &mut usize,
    prev_period0: usize,
    prev_gain: f32,
) -> f32 {
    let maxperiod = maxperiod0 / 2;
    let minperiod = minperiod0 / 2;
    let mut t0 = *t0_ref / 2;
    let prev_period = prev_period0 / 2;
    let n = n0 / 2;
    let base = maxperiod;
    if t0 >= maxperiod {
        t0 = maxperiod - 1;
    }
    let mut t = t0;
    let mut xx = 0.0_f32;
    let mut xy = 0.0_f32;
    let mut yy = 0.0_f32;
    for i in 0..n {
        let a = x[base + i];
        let b = x[base + i - t0];
        xy += a * b;
        xx += a * a;
        yy += b * b;
    }
    let mut best_xy = xy;
    let mut best_energy_y = yy;
    let g0 = xy / (1.0_f32 + xx * yy).sqrt();
    let mut g = g0;
    for k in 2..=15_usize {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < minperiod {
            break;
        }
        let t1b = if k == 2 {
            if t1 + t0 > maxperiod { t0 } else { t0 + t1 }
        } else {
            (2 * SECOND_CHECK[k].cast_unsigned() as usize * t0 + k) / (2 * k)
        };
        xy = 0.0;
        yy = 0.0;
        for i in 0..n {
            let a = x[base + i];
            let b1 = x[base + i - t1];
            let b2 = x[base + i - t1b];
            xy += a * b1 + a * b2;
            yy += b1 * b1 + b2 * b2;
        }
        let g1 = xy / (1.0_f32 + 2.0_f32 * xx * yy).sqrt();
        let cont = if t1.abs_diff(prev_period) <= 1 {
            prev_gain
        } else if t1.abs_diff(prev_period) <= 2 && 5 * k * k < t0 {
            0.5_f32 * prev_gain
        } else {
            0.0_f32
        };
        if g1 > 0.3_f32 + 0.4_f32 * g0 - cont {
            best_xy = xy;
            best_energy_y = yy;
            t = t1;
            g = g1;
        }
    }
    let mut pg = if best_energy_y <= best_xy {
        1.0_f32
    } else {
        best_xy / (best_energy_y + 1.0_f32)
    };
    let mut xcorr = [0.0_f32; 3];
    for (k, slot) in xcorr.iter_mut().enumerate() {
        if t + k == 0 {
            continue;
        }
        let t1 = t + k - 1;
        let mut s = 0.0_f32;
        for i in 0..n {
            s += x[base + i] * x[base + i - t1];
        }
        *slot = s;
    }
    let offset = if (xcorr[2] - xcorr[0]) > 0.7_f32 * (xcorr[1] - xcorr[0]) {
        1_i32
    } else if (xcorr[0] - xcorr[2]) > 0.7_f32 * (xcorr[1] - xcorr[2]) {
        -1_i32
    } else {
        0
    };
    if pg > g {
        pg = g;
    }
    let final_t = (to_i32(2 * t) + offset)
        .max(to_i32(minperiod0))
        .cast_unsigned() as usize;
    *t0_ref = final_t;
    pg
}

fn transient_analysis(input: &[f32], len: usize, channels: usize) -> bool {
    let block = OVERLAP / 2;
    let n = len / block;
    let mut tmp = vec![0.0_f32; len];
    if channels == 1 {
        tmp.copy_from_slice(&input[..len]);
    } else {
        for (i, slot) in tmp.iter_mut().enumerate() {
            *slot = input[i].midpoint(input[i + len]);
        }
    }
    let mut mem0 = 0.0_f32;
    let mut mem1 = 0.0_f32;
    for slot in &mut tmp {
        let x = *slot;
        let y = mem0 + x;
        mem0 = mem1 + y - 2.0_f32 * x;
        mem1 = x - 0.5_f32 * y;
        *slot = y;
    }
    for slot in tmp.iter_mut().take(12.min(len)) {
        *slot = 0.0;
    }
    let mut bins = vec![0.0_f32; n];
    for (i, slot) in bins.iter_mut().enumerate() {
        let mut max_abs = 0.0_f32;
        for &v in &tmp[i * block..(i + 1) * block] {
            max_abs = max_abs.max(v.abs());
        }
        *slot = max_abs;
    }
    let mut is_transient = false;
    for i in 0..n {
        let t1 = 0.15_f32 * bins[i];
        let t2 = 0.4_f32 * bins[i];
        let t3 = 0.15_f32 * bins[i];
        let mut conseq = 0_usize;
        for &bv in &bins[..i] {
            if bv < t1 {
                conseq += 1;
            }
            if bv < t2 {
                conseq += 1;
            } else {
                conseq = 0;
            }
        }
        if conseq >= 3 {
            is_transient = true;
        }
        conseq = 0;
        for &bv in &bins[i + 1..n] {
            if bv < t3 {
                conseq += 1;
            } else {
                conseq = 0;
            }
        }
        if conseq >= 7 {
            is_transient = true;
        }
    }
    is_transient
}

#[allow(clippy::too_many_arguments)]
fn spreading_decision(
    x: &[f32],
    average: &mut i32,
    last_decision: usize,
    hf_average: &mut i32,
    tapset_decision: &mut usize,
    update_hf: bool,
    end: usize,
    channels: usize,
    m: usize,
) -> usize {
    let n0 = m * SHORT_MDCT_SIZE;
    if m * (EBANDS[end] - EBANDS[end - 1]) <= 8 {
        return SPREAD_NONE;
    }
    let mut sum = 0_i32;
    let mut nb_bands = 0_i32;
    let mut hf_sum = 0_i32;
    for c in 0..channels {
        for i in 0..end {
            let n = m * (EBANDS[i + 1] - EBANDS[i]);
            if n <= 8 {
                continue;
            }
            let slice = &x[m * EBANDS[i] + c * n0..m * EBANDS[i] + c * n0 + n];
            #[allow(clippy::cast_precision_loss)]
            let nf = n as f32;
            let mut tc0 = 0_usize;
            let mut tc1 = 0_usize;
            let mut tc2 = 0_usize;
            for &v in slice {
                let x2n = v * v * nf;
                if x2n < 0.25_f32 {
                    tc0 += 1;
                }
                if x2n < 0.0625_f32 {
                    tc1 += 1;
                }
                if x2n < 0.015_625_f32 {
                    tc2 += 1;
                }
            }
            if i + 4 > NB_EBANDS {
                hf_sum += to_i32(32 * (tc1 + tc0) / n);
            }
            let tmp = i32::from(2 * tc2 >= n) + i32::from(2 * tc1 >= n) + i32::from(2 * tc0 >= n);
            sum += tmp * 256;
            nb_bands += 1;
        }
    }
    if update_hf {
        if hf_sum != 0 {
            let denom = to_i32((channels * (4 + end - NB_EBANDS)).max(1));
            hf_sum /= denom;
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        let mut hs = *hf_average;
        if *tapset_decision == 2 {
            hs += 4;
        } else if *tapset_decision == 0 {
            hs -= 4;
        }
        if hs > 22 {
            *tapset_decision = 2;
        } else if hs > 18 {
            *tapset_decision = 1;
        } else {
            *tapset_decision = 0;
        }
    }
    if nb_bands == 0 {
        return SPREAD_NONE;
    }
    sum /= nb_bands;
    sum = (sum + *average) >> 1;
    *average = sum;
    sum = (3 * sum + (((3 - to_i32(last_decision)) << 7) + 64) + 2) >> 2;
    if sum < 80 {
        SPREAD_AGGRESSIVE
    } else if sum < 256 {
        SPREAD_NORMAL
    } else if sum < 384 {
        SPREAD_LIGHT
    } else {
        SPREAD_NONE
    }
}

fn l1_metric(tmp: &[f32], n: usize, lm: usize, width: usize) -> f32 {
    let mut l1 = 0.0_f32;
    for i in 0..(1_usize << lm) {
        let mut l2 = 0.0_f32;
        for j in 0..(n >> lm) {
            let v = tmp[(j << lm) + i];
            l2 += v * v;
        }
        l1 += l2.sqrt();
    }
    l1 *= SQRT_M_INV[lm];
    #[allow(clippy::cast_precision_loss)]
    let lm_f = lm as f32;
    let bias = if width == 1 {
        0.12_f32 * lm_f
    } else if width == 2 {
        0.05_f32 * lm_f
    } else {
        0.02_f32 * lm_f
    };
    l1 + bias * l1
}

#[allow(clippy::too_many_arguments)]
fn tf_analysis(
    len: usize,
    channels: usize,
    is_transient: usize,
    tf_res: &mut [i32; NB_EBANDS],
    nb_compressed_bytes: i32,
    x: &[f32],
    n0: usize,
    lm: usize,
    tf_sum: &mut i32,
) -> usize {
    if nb_compressed_bytes < 15 * to_i32(channels) {
        *tf_sum = 0;
        for slot in &mut tf_res[..len] {
            *slot = to_i32(is_transient);
        }
        return 0;
    }
    let lambda = if nb_compressed_bytes < 40 {
        12_i32
    } else if nb_compressed_bytes < 60 {
        6
    } else if nb_compressed_bytes < 100 {
        4
    } else {
        3
    };
    let mut metric = [0_i32; NB_EBANDS];
    let mut tmp = [0.0_f32; MAX_FRAME_BINS];
    *tf_sum = 0;
    for i in 0..len {
        let n = (EBANDS[i + 1] - EBANDS[i]) << lm;
        let off = EBANDS[i] << lm;
        tmp[..n].copy_from_slice(&x[off..off + n]);
        if channels == 2 {
            for j in 0..n {
                tmp[j] += x[n0 + off + j];
            }
        }
        let mut best_l1 = l1_metric(&tmp, n, if is_transient != 0 { lm } else { 0 }, n >> lm);
        let mut best_level = 0_i32;
        for k in 0..lm {
            let b = if is_transient != 0 { lm - k - 1 } else { k + 1 };
            if is_transient != 0 {
                haar1(&mut tmp, n >> (lm - k), 1 << (lm - k));
            } else {
                haar1(&mut tmp, n >> k, 1 << k);
            }
            let l1 = l1_metric(&tmp, n, b, n >> lm);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = to_i32(k + 1);
            }
        }
        metric[i] = if is_transient != 0 {
            best_level
        } else {
            -best_level
        };
        *tf_sum += metric[i];
    }
    let tf_select = 0_usize;
    let mut path0 = [0_i32; NB_EBANDS];
    let mut path1 = [0_i32; NB_EBANDS];
    let mut cost0 = 0_i32;
    let mut cost1 = if is_transient != 0 { 0 } else { lambda };
    let t0 = i32::from(TF_SELECT_TABLE[lm][4 * is_transient]);
    let t1 = i32::from(TF_SELECT_TABLE[lm][4 * is_transient + 1]);
    for i in 1..len {
        let curr0 = if cost0 < cost1 + lambda {
            path0[i] = 0;
            cost0
        } else {
            path0[i] = 1;
            cost1 + lambda
        };
        let curr1 = if cost0 + lambda < cost1 {
            path1[i] = 0;
            cost0 + lambda
        } else {
            path1[i] = 1;
            cost1
        };
        cost0 = curr0 + (metric[i] - t0).abs();
        cost1 = curr1 + (metric[i] - t1).abs();
    }
    tf_res[len - 1] = i32::from(cost0 >= cost1);
    for i in (0..len - 1).rev() {
        tf_res[i] = if tf_res[i + 1] == 1 {
            path1[i + 1]
        } else {
            path0[i + 1]
        };
    }
    tf_select
}

fn alloc_trim_analysis(
    x: &[f32],
    band_log_e: &[f32],
    end: usize,
    lm: usize,
    channels: usize,
    n0: usize,
) -> i32 {
    let mut trim_index = 5_i32;
    if channels == 2 {
        let mut sum = 0.0_f32;
        for i in 0..8 {
            let mut partial = 0.0_f32;
            for j in (EBANDS[i] << lm)..(EBANDS[i + 1] << lm) {
                partial += x[j] * x[n0 + j];
            }
            sum += partial;
        }
        sum *= 0.125_f32;
        if sum > 0.995_f32 {
            trim_index -= 4;
        } else if sum > 0.92_f32 {
            trim_index -= 3;
        } else if sum > 0.85_f32 {
            trim_index -= 2;
        } else if sum > 0.8_f32 {
            trim_index -= 1;
        }
    }
    let mut diff = 0.0_f32;
    for c in 0..channels {
        for i in 0..end - 1 {
            #[allow(clippy::cast_precision_loss)]
            let w = to_i32(2 + 2 * i) - to_i32(NB_EBANDS);
            #[allow(clippy::cast_precision_loss)]
            {
                diff += band_log_e[i + c * NB_EBANDS] * (w as f32);
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    {
        diff /= (2 * channels * (end - 1)) as f32;
    }
    if diff > 2.0_f32 {
        trim_index -= 1;
    }
    if diff > 8.0_f32 {
        trim_index -= 1;
    }
    if diff < -4.0_f32 {
        trim_index += 1;
    }
    if diff < -10.0_f32 {
        trim_index += 1;
    }
    trim_index.clamp(0, 10)
}

fn stereo_analysis(x: &[f32], lm: usize, n0: usize) -> i32 {
    let mut sum_lr = EPSILON;
    let mut sum_ms = EPSILON;
    for i in 0..13 {
        for j in (EBANDS[i] << lm)..(EBANDS[i + 1] << lm) {
            let l = x[j];
            let r = x[n0 + j];
            sum_lr += l.abs() + r.abs();
            sum_ms += (l + r).abs() + (l - r).abs();
        }
    }
    sum_ms *= std::f32::consts::FRAC_1_SQRT_2;
    let thetas = if lm <= 1 { 5_i32 } else { 13_i32 };
    #[allow(clippy::cast_precision_loss)]
    let lhs = (to_i32(EBANDS[13] << (lm + 1)) + thetas) as f32 * sum_ms;
    #[allow(clippy::cast_precision_loss)]
    let rhs = (EBANDS[13] << (lm + 1)) as f32 * sum_lr;
    i32::from(lhs > rhs)
}

/// CELT 48 kHz decoder state (RFC 6716 §4.3).
pub(crate) struct CeltDecoder {
    mdct: CeltMdct,
    channels: usize,
    stream_channels: usize,
    downsample: usize,
    start: usize,
    end: usize,
    rng: u32,
    skip_plc: bool,
    last_pitch_index: usize,
    loss_count: usize,
    postfilter_period: usize,
    postfilter_period_old: usize,
    postfilter_gain: f32,
    postfilter_gain_old: f32,
    postfilter_tapset: usize,
    postfilter_tapset_old: usize,
    preemph_mem_d: [f32; 2],
    decode_mem: Vec<f32>,
    lpc: [f32; 2 * LPC_ORDER],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    background_log_e: [f32; 2 * NB_EBANDS],
}

impl CeltDecoder {
    pub(crate) fn new(output_rate: i32, channels: usize) -> Result<Self> {
        let downsample = match output_rate {
            48_000 => 1,
            24_000 => 2,
            16_000 => 3,
            12_000 => 4,
            8_000 => 6,
            _ => return Err(Error::InvalidArgument("unsupported Opus sample rate")),
        };
        if channels == 0 || channels > 2 {
            return Err(Error::InvalidArgument("Opus supports 1 or 2 channels"));
        }
        let mut st = Self {
            mdct: CeltMdct::new(),
            channels,
            stream_channels: channels,
            downsample,
            start: 0,
            end: EFF_EBANDS,
            rng: 0,
            skip_plc: true,
            last_pitch_index: 0,
            loss_count: 0,
            postfilter_period: 0,
            postfilter_period_old: 0,
            postfilter_gain: 0.0,
            postfilter_gain_old: 0.0,
            postfilter_tapset: 0,
            postfilter_tapset_old: 0,
            preemph_mem_d: [0.0; 2],
            decode_mem: vec![0.0_f32; channels * (DECODE_BUFFER_SIZE + OVERLAP)],
            lpc: [0.0; 2 * LPC_ORDER],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            background_log_e: [0.0; 2 * NB_EBANDS],
        };
        st.reset();
        Ok(st)
    }

    pub(crate) fn reset(&mut self) {
        self.rng = 0;
        self.skip_plc = true;
        self.last_pitch_index = 0;
        self.loss_count = 0;
        self.postfilter_period = 0;
        self.postfilter_period_old = 0;
        self.postfilter_gain = 0.0;
        self.postfilter_gain_old = 0.0;
        self.postfilter_tapset = 0;
        self.postfilter_tapset_old = 0;
        self.preemph_mem_d = [0.0; 2];
        self.decode_mem.fill(0.0);
        self.lpc.fill(0.0);
        self.old_band_e.fill(0.0);
        self.old_log_e.fill(-28.0);
        self.old_log_e2.fill(-28.0);
        self.background_log_e.fill(0.0);
    }

    pub(crate) fn set_stream_channels(&mut self, stream_channels: usize) {
        self.stream_channels = stream_channels.clamp(1, 2);
    }

    pub(crate) fn set_end_band(&mut self, end_band: usize) {
        self.end = end_band.clamp(1, NB_EBANDS);
    }

    pub(crate) fn set_start_band(&mut self, start_band: usize) {
        self.start = start_band.min(NB_EBANDS - 1);
    }

    fn compute_inv_mdcts(&mut self, short_blocks: usize, freq: &[f32], lm: usize) {
        let n = SHORT_MDCT_SIZE << lm;
        let stride = DECODE_BUFFER_SIZE + OVERLAP;
        let mut x = [0.0_f32; MAX_FRAME_BINS + OVERLAP];
        for c in 0..self.channels {
            let (n2, b_count, shift) = if short_blocks != 0 {
                (SHORT_MDCT_SIZE, short_blocks, MAX_LM)
            } else {
                (n, 1, MAX_LM - lm)
            };
            x[..OVERLAP].fill(0.0);
            for b in 0..b_count {
                self.mdct.backward(
                    &freq[b + c * n2 * b_count..],
                    &mut x[n2 * b..],
                    shift,
                    b_count,
                );
            }
            let ch_base = c * stride;
            let out_base = ch_base + DECODE_BUFFER_SIZE - n;
            let ov_base = ch_base + DECODE_BUFFER_SIZE;
            for j in 0..OVERLAP {
                self.decode_mem[out_base + j] = x[j] + self.decode_mem[ov_base + j];
            }
            self.decode_mem[out_base + OVERLAP..out_base + n].copy_from_slice(&x[OVERLAP..n]);
            self.decode_mem[ov_base..ov_base + OVERLAP].copy_from_slice(&x[n..n + OVERLAP]);
        }
    }

    fn deemphasis(&mut self, pcm: &mut [f32], n: usize) {
        let cc = self.channels;
        let stride = DECODE_BUFFER_SIZE + OVERLAP;
        let ds = self.downsample;
        for c in 0..cc {
            let mut m = self.preemph_mem_d[c];
            let src_base = c * stride + DECODE_BUFFER_SIZE - n;
            let mut count = 0_usize;
            let mut y_idx = c;
            for j in 0..n {
                let x = self.decode_mem[src_base + j];
                let tmp = x + m;
                m = PREEMPH[0] * tmp - PREEMPH[1] * x;
                let out_s = PREEMPH[3] * tmp * (1.0_f32 / CELT_SIG_SCALE);
                if count == 0 && y_idx < pcm.len() {
                    pcm[y_idx] = out_s;
                }
                count += 1;
                if count == ds {
                    y_idx += cc;
                    count = 0;
                }
            }
            self.preemph_mem_d[c] = m;
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "faithful RFC 6716 celt_decode_lost PLC port"
    )]
    fn decode_lost(&mut self, pcm: &mut [f32], n: usize, lm: usize) -> usize {
        let cc = self.channels;
        let stride = DECODE_BUFFER_SIZE + OVERLAP;
        if self.loss_count >= 5 || self.start != 0 || self.skip_plc {
            // Noise concealment: pitch history is untrusted afterwards
            // until two good packets arrive (libopus celt_decode_lost).
            self.skip_plc = true;
            let mut freq = [0.0_f32; 2 * MAX_FRAME_BINS];
            let mut x = [0.0_f32; 2 * MAX_FRAME_BINS];
            let mut band_e = [0.0_f32; 2 * NB_EBANDS];
            let eff_end = self.end.min(EFF_EBANDS);
            if self.loss_count >= 5 {
                log2_amp(
                    self.start,
                    self.end,
                    &mut band_e,
                    &self.background_log_e,
                    cc,
                );
            } else {
                let decay = if self.loss_count == 0 {
                    1.5_f32
                } else {
                    0.5_f32
                };
                for c in 0..cc {
                    for i in self.start..self.end {
                        self.old_band_e[c * NB_EBANDS + i] -= decay;
                    }
                }
                log2_amp(self.start, self.end, &mut band_e, &self.old_band_e, cc);
            }
            let mut seed = self.rng;
            for c in 0..cc {
                for i in self.start..EFF_EBANDS {
                    let boffs = n * c + (EBANDS[i] << lm);
                    let blen = (EBANDS[i + 1] - EBANDS[i]) << lm;
                    for v in &mut x[boffs..boffs + blen] {
                        seed = celt_lcg_rand(seed);
                        #[allow(clippy::cast_precision_loss)]
                        {
                            *v = (seed.cast_signed() >> 20) as f32;
                        }
                    }
                    renormalise_vector(&mut x[boffs..boffs + blen], blen, 1.0_f32);
                }
            }
            self.rng = seed;
            denormalise_bands(&x, &mut freq, &band_e, EFF_EBANDS, cc, 1 << lm);
            for c in 0..cc {
                let s = EBANDS[self.start] << lm;
                freq[c * n..c * n + s].fill(0.0);
                let mut bound = EBANDS[eff_end] << lm;
                if self.downsample != 1 {
                    bound = bound.min(n / self.downsample);
                }
                freq[c * n + bound..(c + 1) * n].fill(0.0);
            }
            for ch in 0..cc {
                let base = ch * stride;
                self.decode_mem
                    .copy_within(base + n..base + DECODE_BUFFER_SIZE, base);
            }
            self.compute_inv_mdcts(0, &freq, lm);
        } else {
            // Simple pitch-based repetition with decay + LPC guard.
            let mut pitch_index = self.last_pitch_index;
            let fade = if self.loss_count == 0 {
                let ch0 = &self.decode_mem[..DECODE_BUFFER_SIZE];
                let ch1 = (cc == 2).then(|| &self.decode_mem[stride..stride + DECODE_BUFFER_SIZE]);
                let mut pitch_buf = [0.0_f32; DECODE_BUFFER_SIZE / 2];
                pitch_downsample(ch0, ch1, &mut pitch_buf, DECODE_BUFFER_SIZE);
                let poffset = 720_usize;
                let p = pitch_search(
                    &pitch_buf[poffset / 2..],
                    &pitch_buf,
                    DECODE_BUFFER_SIZE - poffset,
                    poffset - 100,
                );
                pitch_index =
                    (poffset.saturating_sub(p)).clamp(COMBFILTER_MINPERIOD, MAX_PERIOD - 1);
                self.last_pitch_index = pitch_index;
                1.0_f32
            } else {
                0.8_f32
            };
            let len = n + OVERLAP;
            for c in 0..cc {
                let ch_base = c * stride;
                let out_start = ch_base + DECODE_BUFFER_SIZE - MAX_PERIOD;
                let exc_slice = &self.decode_mem[out_start..out_start + MAX_PERIOD];
                let mut exc = [0.0_f32; MAX_PERIOD];
                exc.copy_from_slice(exc_slice);
                if self.loss_count == 0 {
                    let mut ac = [0.0_f32; LPC_ORDER + 1];
                    celt_autocorr(&exc, &mut ac, OVERLAP, LPC_ORDER, MAX_PERIOD);
                    ac[0] *= 1.0001_f32;
                    for (i, a) in ac.iter_mut().enumerate().skip(1) {
                        #[allow(clippy::cast_precision_loss)]
                        let fi = 0.008_f32 * (i as f32);
                        *a -= *a * fi * fi;
                    }
                    celt_lpc(&mut self.lpc[c * LPC_ORDER..], &ac, LPC_ORDER);
                }
                let mut mem = [0.0_f32; LPC_ORDER];
                for i in 0..LPC_ORDER {
                    mem[i] = exc[MAX_PERIOD - 1 - i];
                }
                celt_fir(
                    &mut exc,
                    &self.lpc[c * LPC_ORDER..],
                    MAX_PERIOD,
                    LPC_ORDER,
                    &mut mem,
                );
                let period = pitch_index.clamp(1, MAX_PERIOD / 2);
                let mut e1 = 1.0_f32;
                let mut e2 = 1.0_f32;
                for i in 0..period {
                    let a = exc[MAX_PERIOD - period + i];
                    let b = exc[MAX_PERIOD - 2 * period + i];
                    e1 += a * a;
                    e2 += b * b;
                }
                let decay = (e1.min(e2) / e2).sqrt();
                // Separate attenuation: fade*decay, decay^2*fade, ... per
                // pitch period (libopus celt_decode_lost), never decay^2^k.
                let mut atten = fade * decay;
                let mut offset = MAX_PERIOD.saturating_sub(pitch_index);
                let mut e = vec![0.0_f32; len];
                let mut s1 = 0.0_f32;
                for slot in &mut e {
                    if offset >= MAX_PERIOD {
                        offset = offset.saturating_sub(pitch_index);
                        atten *= decay;
                    }
                    *slot = atten * exc[offset];
                    let orig = self.decode_mem[out_start + offset];
                    s1 += orig * orig;
                    offset += 1;
                }
                let mut iir_mem = [0.0_f32; LPC_ORDER];
                for i in 0..LPC_ORDER {
                    iir_mem[i] = self.decode_mem[out_start + MAX_PERIOD - 1 - i];
                }
                celt_iir(
                    &mut e,
                    &self.lpc[c * LPC_ORDER..],
                    len,
                    LPC_ORDER,
                    &mut iir_mem,
                );
                let s2: f32 = e.iter().map(|v| v * v).sum();
                if s1.partial_cmp(&(0.2_f32 * s2)) != Some(std::cmp::Ordering::Greater) {
                    e.fill(0.0);
                } else if s1 < s2 {
                    let ratio = ((s1 + 1.0_f32) / (s2 + 1.0_f32)).sqrt();
                    for v in &mut e {
                        *v *= ratio;
                    }
                }
                self.decode_mem
                    .copy_within(ch_base + n..ch_base + DECODE_BUFFER_SIZE, ch_base);
                self.decode_mem[ch_base + DECODE_BUFFER_SIZE - n..ch_base + DECODE_BUFFER_SIZE]
                    .copy_from_slice(&e[..n]);
                let ov_base = ch_base + DECODE_BUFFER_SIZE;
                for i in 0..OVERLAP / 2 {
                    let t = WINDOW120[i] * e[n + OVERLAP - 1 - i]
                        + WINDOW120[OVERLAP - i - 1] * e[n + i];
                    self.decode_mem[ov_base + i] = WINDOW120[OVERLAP - i - 1] * t;
                    self.decode_mem[ov_base + OVERLAP - i - 1] = WINDOW120[i] * t;
                }
            }
        }
        self.deemphasis(pcm, n);
        self.loss_count += 1;
        n / self.downsample
    }

    /// Decodes one CELT frame (at 48 kHz internal frame size `120`, `240`, `480`, or `960`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for invalid frame size/buffer or
    /// [`Error::InvalidPacket`] if range decoding exceeds frame length.
    #[allow(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "faithful RFC 6716 celt_decode_with_ec port"
    )]
    pub(crate) fn decode_frame(
        &mut self,
        data: Option<&[u8]>,
        pcm: &mut [f32],
        frame_size_48k: usize,
    ) -> Result<usize> {
        let lm = match frame_size_48k {
            120 => 0_usize,
            240 => 1,
            480 => 2,
            960 => 3,
            _ => return Err(Error::InvalidArgument("invalid CELT frame size")),
        };
        let m = 1_usize << lm;
        let n = frame_size_48k;
        let out_frames = n / self.downsample;
        if pcm.len() < out_frames * self.channels {
            return Err(Error::InvalidArgument("output PCM buffer too small"));
        }
        let Some(bytes) = data.filter(|b| b.len() > 1) else {
            return Ok(self.decode_lost(pcm, n, lm));
        };
        if bytes.len() > MAX_FRAME_BYTES {
            return Err(Error::InvalidPacket("CELT frame exceeds 1275 bytes"));
        }
        // libopus celt_decode_with_ec: pitch PLC is only trusted after a
        // decoded frame when the loss counter was already clear on entry.
        if self.loss_count == 0 {
            self.skip_plc = false;
        }

        let cc = self.channels;
        let c = self.stream_channels;
        let eff_end = self.end.min(EFF_EBANDS);
        let mut dec = RangeDecoder::new(bytes);

        if c == 1 {
            for i in 0..NB_EBANDS {
                self.old_band_e[i] = self.old_band_e[i].max(self.old_band_e[NB_EBANDS + i]);
            }
        }

        let mut total_bits = to_i32(bytes.len() * 8);
        let mut tell = dec.tell();
        let silence = if tell >= total_bits {
            1
        } else if tell == 1 {
            dec.bit_logp(15)
        } else {
            0
        };
        if silence != 0 {
            tell = total_bits;
        }

        let mut postfilter_gain = 0.0_f32;
        let mut postfilter_pitch = 0_usize;
        let mut postfilter_tapset = 0_usize;
        if self.start == 0 && tell + 16 <= total_bits {
            if dec.bit_logp(1) != 0 {
                let octave = dec.uint(6);
                let base_p = (16_u32 << octave) + dec.bits(4 + octave) - 1;
                postfilter_pitch =
                    (base_p as usize).clamp(COMBFILTER_MINPERIOD, COMBFILTER_MAXPERIOD);
                let qg = dec.bits(3);
                if dec.tell() + 2 <= total_bits {
                    postfilter_tapset = dec.icdf(&TAPSET_ICDF, 2);
                }
                #[allow(clippy::cast_precision_loss)]
                {
                    postfilter_gain = 0.093_75_f32 * ((qg + 1) as f32);
                }
            }
            tell = dec.tell();
        }

        let is_transient = if lm > 0 && tell + 3 <= total_bits {
            let t = dec.bit_logp(3);
            tell = dec.tell();
            t.cast_unsigned() as usize
        } else {
            0
        };
        let short_blocks = if is_transient != 0 { m } else { 0 };

        let intra_ener = if silence == 0 && tell + 3 <= total_bits {
            dec.bit_logp(3).cast_unsigned() as usize
        } else {
            0
        };
        if silence == 0 {
            unquant_coarse_energy(
                self.start,
                self.end,
                &mut self.old_band_e,
                intra_ener,
                &mut dec,
                c,
                lm,
            );
        }

        let mut tf_res = [0_i32; NB_EBANDS];
        if silence == 0 {
            tf_decode(
                self.start,
                self.end,
                is_transient,
                &mut tf_res,
                lm,
                &mut dec,
            );
        }

        tell = if silence != 0 { total_bits } else { dec.tell() };
        let spread_decision = if silence == 0 && tell + 4 <= total_bits {
            dec.icdf(&SPREAD_ICDF, 5)
        } else {
            SPREAD_NORMAL
        };

        let mut cap = [0_i32; NB_EBANDS];
        init_caps(&mut cap, lm, c);
        let mut offsets = [0_i32; NB_EBANDS];
        let mut dynalloc_logp = 6_u32;
        total_bits <<= BITRES;
        tell = if silence != 0 {
            total_bits
        } else {
            dec.tell_frac()
        };
        if silence == 0 {
            for i in self.start..self.end {
                let width = to_i32((c * (EBANDS[i + 1] - EBANDS[i])) << lm);
                let quanta = (width << BITRES).min(width.max(6 << BITRES));
                let mut loop_logp = dynalloc_logp;
                let mut boost = 0_i32;
                while tell + (loop_logp.cast_signed() << BITRES) < total_bits && boost < cap[i] {
                    let flag = dec.bit_logp(loop_logp);
                    tell = dec.tell_frac();
                    if flag == 0 {
                        break;
                    }
                    boost += quanta;
                    total_bits -= quanta;
                    loop_logp = 1;
                }
                offsets[i] = boost;
                if boost > 0 {
                    dynalloc_logp = dynalloc_logp.saturating_sub(1).max(2);
                }
            }
        }

        let alloc_trim = if silence == 0 && tell + (6 << BITRES) <= total_bits {
            to_i32(dec.icdf(&TRIM_ICDF, 7))
        } else {
            5
        };

        let mut pulses = [0_i32; NB_EBANDS];
        let mut fine_quant = [0_i32; NB_EBANDS];
        let mut fine_priority = [0_i32; NB_EBANDS];
        let mut intensity = 0_usize;
        let mut dual_stereo = 0_i32;
        let mut balance = 0_i32;
        let anti_collapse_rsv;
        let mut anti_collapse_on = 0_u32;
        let mut collapse_masks = [0_u8; 2 * NB_EBANDS];
        let mut x = [0.0_f32; 2 * MAX_FRAME_BINS];

        if silence == 0 {
            let mut bits = to_i32((bytes.len() * 8) << BITRES) - dec.tell_frac() - 1;
            anti_collapse_rsv =
                if is_transient != 0 && lm >= 2 && bits >= ((to_i32(lm) + 2) << BITRES) {
                    1 << BITRES
                } else {
                    0
                };
            bits -= anti_collapse_rsv;
            let coded_bands;
            {
                let mut ctx = EcCtx::Dec(&mut dec);
                coded_bands = compute_allocation(
                    self.start,
                    self.end,
                    &offsets,
                    &cap,
                    alloc_trim,
                    &mut intensity,
                    &mut dual_stereo,
                    bits,
                    &mut balance,
                    &mut pulses,
                    &mut fine_quant,
                    &mut fine_priority,
                    c,
                    lm,
                    &mut ctx,
                    0,
                );
            }
            unquant_fine_energy(
                self.start,
                self.end,
                &mut self.old_band_e,
                &fine_quant,
                &mut dec,
                c,
            );
            {
                let mut ctx = EcCtx::Dec(&mut dec);
                let (x_ch0, x_ch1) = x.split_at_mut(n);
                let y_opt = (c == 2).then_some(x_ch1);
                quant_all_bands(
                    self.start,
                    self.end,
                    x_ch0,
                    y_opt,
                    &mut collapse_masks,
                    None,
                    &pulses,
                    short_blocks,
                    spread_decision,
                    dual_stereo,
                    intensity,
                    &tf_res,
                    to_i32((bytes.len() * 8) << BITRES) - anti_collapse_rsv,
                    balance,
                    &mut ctx,
                    lm,
                    coded_bands,
                    &mut self.rng,
                );
            }
            if anti_collapse_rsv > 0 {
                anti_collapse_on = dec.bits(1);
            }
            let bits_left = to_i32(bytes.len() * 8) - dec.tell();
            unquant_energy_finalise(
                self.start,
                self.end,
                &mut self.old_band_e,
                &fine_quant,
                &fine_priority,
                bits_left,
                &mut dec,
                c,
            );
            if anti_collapse_on != 0 {
                anti_collapse(
                    &mut x,
                    &collapse_masks,
                    lm,
                    c,
                    n,
                    self.start,
                    self.end,
                    &self.old_band_e,
                    &self.old_log_e,
                    &self.old_log_e2,
                    &pulses,
                    self.rng,
                );
            }
        }

        let mut band_e = [0.0_f32; 2 * NB_EBANDS];
        log2_amp(self.start, self.end, &mut band_e, &self.old_band_e, c);
        if silence != 0 {
            band_e.fill(0.0);
            self.old_band_e.fill(-28.0);
        }

        let mut freq = [0.0_f32; 2 * MAX_FRAME_BINS];
        denormalise_bands(&x, &mut freq, &band_e, eff_end, c, m);

        let stride = DECODE_BUFFER_SIZE + OVERLAP;
        for ch in 0..cc {
            let base = ch * stride;
            self.decode_mem
                .copy_within(base + n..base + DECODE_BUFFER_SIZE, base);
        }
        for ch in 0..c {
            let s = m * EBANDS[self.start];
            freq[ch * n..ch * n + s].fill(0.0);
            let mut bound = m * EBANDS[eff_end];
            if self.downsample != 1 {
                bound = bound.min(n / self.downsample);
            }
            freq[ch * n + bound..(ch + 1) * n].fill(0.0);
        }
        if cc == 2 && c == 1 {
            freq.copy_within(0..n, n);
        }
        if cc == 1 && c == 2 {
            for j in 0..n {
                freq[j] = freq[j].midpoint(freq[n + j]);
            }
        }

        self.compute_inv_mdcts(short_blocks, &freq, lm);

        for ch in 0..cc {
            let p_cur = self.postfilter_period.max(COMBFILTER_MINPERIOD);
            let p_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
            let p_new = postfilter_pitch.max(COMBFILTER_MINPERIOD);
            let ch_base = ch * stride;
            let syn_base = DECODE_BUFFER_SIZE - n;
            let buf = &mut self.decode_mem[ch_base..ch_base + DECODE_BUFFER_SIZE];
            comb_filter_in_place(
                buf,
                syn_base,
                p_old,
                p_cur,
                SHORT_MDCT_SIZE,
                self.postfilter_gain_old,
                self.postfilter_gain,
                self.postfilter_tapset_old,
                self.postfilter_tapset,
                OVERLAP,
            );
            if lm != 0 {
                comb_filter_in_place(
                    buf,
                    syn_base + SHORT_MDCT_SIZE,
                    p_cur,
                    p_new,
                    n - SHORT_MDCT_SIZE,
                    self.postfilter_gain,
                    postfilter_gain,
                    self.postfilter_tapset,
                    postfilter_tapset,
                    OVERLAP,
                );
            }
        }
        self.postfilter_period_old = self.postfilter_period;
        self.postfilter_gain_old = self.postfilter_gain;
        self.postfilter_tapset_old = self.postfilter_tapset;
        self.postfilter_period = postfilter_pitch;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;
        if lm != 0 {
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;
        }

        if c == 1 {
            for i in 0..NB_EBANDS {
                self.old_band_e[NB_EBANDS + i] = self.old_band_e[i];
            }
        }
        if is_transient == 0 {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
            #[allow(clippy::cast_precision_loss)]
            let drift = (m as f32) * 0.001_f32;
            for i in 0..2 * NB_EBANDS {
                self.background_log_e[i] =
                    (self.background_log_e[i] + drift).min(self.old_band_e[i]);
            }
        } else {
            for i in 0..2 * NB_EBANDS {
                self.old_log_e[i] = self.old_log_e[i].min(self.old_band_e[i]);
            }
        }
        for ch in 0..2 {
            let off = ch * NB_EBANDS;
            for i in 0..self.start {
                self.old_band_e[off + i] = 0.0;
                self.old_log_e[off + i] = -28.0;
                self.old_log_e2[off + i] = -28.0;
            }
            for i in self.end..NB_EBANDS {
                self.old_band_e[off + i] = 0.0;
                self.old_log_e[off + i] = -28.0;
                self.old_log_e2[off + i] = -28.0;
            }
        }
        self.rng = dec.rng();
        self.deemphasis(pcm, n);
        self.loss_count = 0;

        if silence == 0 && dec.tell() > to_i32(bytes.len() * 8) {
            return Err(Error::InvalidPacket("CELT decoder overran packet boundary"));
        }
        if dec.error() {
            return Err(Error::InvalidPacket("CELT range decoder error"));
        }
        Ok(out_frames)
    }
}

/// CELT 48 kHz encoder state (RFC 6716 §5.3).
#[allow(
    clippy::struct_excessive_bools,
    reason = "matches RFC 6716 CELTEncoder control flags"
)]
pub(crate) struct CeltEncoder {
    mdct: CeltMdct,
    channels: usize,
    stream_channels: usize,
    upsample: usize,
    start: usize,
    end: usize,
    pub(crate) complexity: i32,
    pub(crate) bitrate: i32,
    pub(crate) vbr: bool,
    pub(crate) constrained_vbr: bool,
    force_intra: bool,
    disable_pf: bool,
    loss_rate: i32,
    rng: u32,
    spread_decision: usize,
    delayed_intra: f32,
    tonal_average: i32,
    last_coded_bands: usize,
    hf_average: i32,
    tapset_decision: usize,
    prefilter_period: usize,
    prefilter_gain: f32,
    prefilter_tapset: usize,
    consec_transient: usize,
    preemph_mem_e: [f32; 2],
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,
    in_mem: [f32; 2 * OVERLAP],
    prefilter_mem: [f32; 2 * COMBFILTER_MAXPERIOD],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
}

impl CeltEncoder {
    pub(crate) fn new(input_rate: i32, channels: usize) -> Result<Self> {
        let upsample = match input_rate {
            48_000 => 1,
            24_000 => 2,
            16_000 => 3,
            12_000 => 4,
            8_000 => 6,
            _ => return Err(Error::InvalidArgument("unsupported Opus sample rate")),
        };
        if channels == 0 || channels > 2 {
            return Err(Error::InvalidArgument("Opus supports 1 or 2 channels"));
        }
        Ok(Self {
            mdct: CeltMdct::new(),
            channels,
            stream_channels: channels,
            upsample,
            start: 0,
            end: EFF_EBANDS,
            complexity: 9,
            bitrate: 128_000,
            vbr: true,
            constrained_vbr: true,
            force_intra: false,
            disable_pf: false,
            loss_rate: 0,
            rng: 0,
            spread_decision: SPREAD_NORMAL,
            delayed_intra: 1.0,
            tonal_average: 256,
            last_coded_bands: 0,
            hf_average: 0,
            tapset_decision: 0,
            prefilter_period: 0,
            prefilter_gain: 0.0,
            prefilter_tapset: 0,
            consec_transient: 0,
            preemph_mem_e: [0.0; 2],
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
            in_mem: [0.0; 2 * OVERLAP],
            prefilter_mem: [0.0; 2 * COMBFILTER_MAXPERIOD],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
        })
    }

    pub(crate) fn set_end_band(&mut self, end_band: usize) {
        self.end = end_band.clamp(1, EFF_EBANDS);
    }

    fn compute_mdcts(&self, short_blocks: usize, input: &[f32], freq: &mut [f32], lm: usize) {
        let cc = self.channels;
        let n_frame = SHORT_MDCT_SIZE << lm;
        let (n, b_count, shift) = if short_blocks != 0 {
            (SHORT_MDCT_SIZE, short_blocks, MAX_LM)
        } else {
            (n_frame, 1, MAX_LM - lm)
        };
        for c in 0..cc {
            let in_ch = c * (n_frame + OVERLAP);
            for b in 0..b_count {
                self.mdct.forward(
                    &input[in_ch + b * n..in_ch + b * n + n + OVERLAP],
                    &mut freq[b + c * n * b_count..],
                    shift,
                    b_count,
                );
            }
        }
    }

    /// Encodes one frame of interleaved `f32` PCM (`[-1.0, 1.0]`) into `out[..nb_bytes]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for invalid frame size/buffer or
    /// [`Error::EncodeFailed`] if the range encoder overflows.
    #[allow(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "faithful RFC 6716 celt_encode_with_ec port"
    )]
    pub(crate) fn encode_frame(
        &mut self,
        pcm: &[f32],
        frame_size_input: usize,
        out: &mut [u8],
        max_bytes: usize,
    ) -> Result<usize> {
        let frame_size = frame_size_input * self.upsample;
        let lm = match frame_size {
            120 => 0_usize,
            240 => 1,
            480 => 2,
            960 => 3,
            _ => return Err(Error::InvalidArgument("invalid CELT frame size")),
        };
        if max_bytes < 2 || out.len() < max_bytes {
            return Err(Error::InvalidArgument("CELT output buffer too small"));
        }
        let cc = self.channels;
        let c = self.stream_channels;
        if pcm.len() < frame_size_input * cc {
            return Err(Error::InvalidArgument("CELT input PCM shorter than frame"));
        }
        let m = 1_usize << lm;
        let n = frame_size;
        let mut nb_compressed_bytes = to_i32(max_bytes.min(MAX_FRAME_BYTES));

        let (vbr_rate, effective_bytes) = if self.vbr {
            let den = 48_000_i64 >> BITRES;
            let vr = ((i64::from(self.bitrate) * i64::from(to_i32(n))) + (den >> 1)) / den;
            let vr_i32 = i32::try_from(vr).unwrap_or(i32::MAX);
            (vr_i32, vr_i32 >> (3 + BITRES))
        } else {
            let target =
                (i64::from(self.bitrate) * i64::from(to_i32(n)) + 4 * 48_000) / (8 * 48_000);
            nb_compressed_bytes = i32::try_from(target)
                .unwrap_or(nb_compressed_bytes)
                .clamp(2, nb_compressed_bytes);
            (0, nb_compressed_bytes)
        };

        let mut enc = RangeEncoder::new(nb_compressed_bytes.cast_unsigned() as usize)?;
        if vbr_rate > 0 && self.constrained_vbr {
            let vbr_bound = vbr_rate;
            let max_allowed = ((vbr_rate + vbr_bound - self.vbr_reservoir) >> (BITRES + 3))
                .max(2)
                .min(nb_compressed_bytes);
            if max_allowed < nb_compressed_bytes {
                nb_compressed_bytes = max_allowed;
                enc.shrink(nb_compressed_bytes.cast_unsigned() as usize);
            }
        }
        let mut total_bits = nb_compressed_bytes * 8;
        let eff_end = self.end.min(EFF_EBANDS);

        // Pre-emphasis and pitch prefilter input buffer.
        let mut in_buf = vec![0.0_f32; cc * (n + OVERLAP)];
        let mut pre = vec![0.0_f32; cc * (COMBFILTER_MAXPERIOD + n)];
        let mut silence = true;
        for ch in 0..cc {
            let in_off = ch * (n + OVERLAP) + OVERLAP;
            let pre_off = ch * (COMBFILTER_MAXPERIOD + n);
            let mut count = 0_usize;
            let mut pcm_idx = ch;
            for i in 0..n {
                let mut x = if count == 0 {
                    let s = pcm[pcm_idx] * CELT_SIG_SCALE;
                    pcm_idx += cc;
                    s
                } else {
                    0.0
                };
                if !x.is_finite() {
                    x = 0.0;
                }
                x = x.clamp(-65_536.0_f32, 65_536.0_f32);
                count += 1;
                if count == self.upsample {
                    count = 0;
                }
                let tmp = PREEMPH[2] * x;
                let s = tmp + self.preemph_mem_e[ch];
                self.preemph_mem_e[ch] = PREEMPH[1] * s - PREEMPH[0] * tmp;
                if s != 0.0 {
                    silence = false;
                }
                in_buf[in_off + i] = s;
            }
            pre[pre_off..pre_off + COMBFILTER_MAXPERIOD].copy_from_slice(
                &self.prefilter_mem[ch * COMBFILTER_MAXPERIOD..(ch + 1) * COMBFILTER_MAXPERIOD],
            );
            pre[pre_off + COMBFILTER_MAXPERIOD..pre_off + COMBFILTER_MAXPERIOD + n]
                .copy_from_slice(&in_buf[in_off..in_off + n]);
        }

        // Pending analysis overlap from the previous frame is encoded too;
        // a silence packet must not silently discard it.
        if silence && self.in_mem[..cc * OVERLAP].iter().any(|v| *v != 0.0) {
            silence = false;
        }

        enc.bit_logp(i32::from(silence), 15);
        if silence {
            if vbr_rate > 0 {
                nb_compressed_bytes = nb_compressed_bytes.min(2);
                enc.shrink(nb_compressed_bytes.cast_unsigned() as usize);
            }
            let out_bytes = enc.done()?;
            let copy_len = out_bytes.len();
            out[..copy_len].copy_from_slice(out_bytes);
            self.old_band_e.fill(-28.0);
            self.old_log_e.fill(-28.0);
            self.old_log_e2.fill(-28.0);
            self.in_mem.fill(0.0);
            for ch in 0..cc {
                let pm_base = ch * COMBFILTER_MAXPERIOD;
                if n >= COMBFILTER_MAXPERIOD {
                    self.prefilter_mem[pm_base..pm_base + COMBFILTER_MAXPERIOD].fill(0.0);
                } else {
                    self.prefilter_mem
                        .copy_within(pm_base + n..pm_base + COMBFILTER_MAXPERIOD, pm_base);
                    self.prefilter_mem
                        [pm_base + COMBFILTER_MAXPERIOD - n..pm_base + COMBFILTER_MAXPERIOD]
                        .fill(0.0);
                }
            }
            self.consec_transient = 0;
            self.prefilter_gain = 0.0;
            self.prefilter_period = 0;
            self.prefilter_tapset = 0;
            self.rng = enc.rng();
            return Ok(copy_len);
        }

        // Pitch prefilter analysis.
        let mut pitch_index = COMBFILTER_MINPERIOD;
        let mut gain1 = 0.0_f32;
        let mut prefilter_tapset = 0_usize;
        if nb_compressed_bytes > 12 * to_i32(cc)
            && self.start == 0
            && !self.disable_pf
            && self.complexity >= 5
        {
            let p_len = COMBFILTER_MAXPERIOD + n;
            let mut pitch_buf = vec![0.0_f32; p_len >> 1];
            let ch0 = &pre[..p_len];
            let ch1 = (cc == 2).then(|| &pre[p_len..2 * p_len]);
            pitch_downsample(ch0, ch1, &mut pitch_buf, p_len);
            let p = pitch_search(
                &pitch_buf[COMBFILTER_MAXPERIOD / 2..],
                &pitch_buf,
                n,
                COMBFILTER_MAXPERIOD - COMBFILTER_MINPERIOD,
            );
            pitch_index = COMBFILTER_MAXPERIOD.saturating_sub(p);
            gain1 = remove_doubling(
                &pitch_buf,
                COMBFILTER_MAXPERIOD,
                COMBFILTER_MINPERIOD,
                n,
                &mut pitch_index,
                self.prefilter_period,
                self.prefilter_gain,
            );
            if pitch_index > COMBFILTER_MAXPERIOD - 2 {
                pitch_index = COMBFILTER_MAXPERIOD - 2;
            }
            gain1 *= 0.7_f32;
            if self.loss_rate > 2 {
                gain1 *= 0.5_f32;
            }
            if self.loss_rate > 4 {
                gain1 *= 0.5_f32;
            }
            if self.loss_rate > 8 {
                gain1 = 0.0;
            }
            prefilter_tapset = self.tapset_decision;
        }

        let mut pf_threshold = 0.2_f32;
        if pitch_index.abs_diff(self.prefilter_period) * 10 > pitch_index {
            pf_threshold += 0.2_f32;
        }
        if nb_compressed_bytes < 25 {
            pf_threshold += 0.1_f32;
        }
        if nb_compressed_bytes < 35 {
            pf_threshold += 0.1_f32;
        }
        if self.prefilter_gain > 0.4_f32 {
            pf_threshold -= 0.1_f32;
        }
        if self.prefilter_gain > 0.55_f32 {
            pf_threshold -= 0.1_f32;
        }
        pf_threshold = pf_threshold.max(0.2_f32);

        let pf_on;
        if gain1 < pf_threshold {
            if self.start == 0 && enc.tell() + 16 <= total_bits {
                enc.bit_logp(0, 1);
            }
            gain1 = 0.0;
            pf_on = false;
        } else {
            if (gain1 - self.prefilter_gain).abs() < 0.1_f32 {
                gain1 = self.prefilter_gain;
            }
            #[allow(clippy::cast_possible_truncation)]
            let qg = ((0.5_f32 + gain1 * 32.0_f32 / 3.0_f32).floor() as i32 - 1).clamp(0, 7);
            enc.bit_logp(1, 1);
            let p1 = u32::try_from(pitch_index + 1).unwrap_or(0);
            let octave = (ec_ilog(p1) - 5).max(0).cast_unsigned();
            enc.uint(octave, 6);
            enc.bits(p1 - (16_u32 << octave), 4 + octave);
            enc.bits(qg.cast_unsigned(), 3);
            if enc.tell() + 2 <= total_bits {
                enc.icdf(prefilter_tapset, &TAPSET_ICDF, 2);
            } else {
                prefilter_tapset = 0;
            }
            #[allow(clippy::cast_precision_loss)]
            {
                gain1 = 0.093_75_f32 * ((qg + 1) as f32);
            }
            pf_on = true;
        }

        // Apply prefilter comb filter to input frames.
        for ch in 0..cc {
            let offset = SHORT_MDCT_SIZE - OVERLAP;
            let pf_p = self.prefilter_period.max(COMBFILTER_MINPERIOD);
            let in_ch = ch * (n + OVERLAP);
            let pre_ch = ch * (COMBFILTER_MAXPERIOD + n);
            in_buf[in_ch..in_ch + OVERLAP]
                .copy_from_slice(&self.in_mem[ch * OVERLAP..(ch + 1) * OVERLAP]);
            comb_filter_fir(
                &mut in_buf[in_ch + OVERLAP + offset..in_ch + OVERLAP + n],
                &pre,
                pre_ch + COMBFILTER_MAXPERIOD + offset,
                pf_p,
                pitch_index.max(COMBFILTER_MINPERIOD),
                n - offset,
                -self.prefilter_gain,
                -gain1,
                self.prefilter_tapset,
                prefilter_tapset,
                OVERLAP,
            );
            self.in_mem[ch * OVERLAP..(ch + 1) * OVERLAP]
                .copy_from_slice(&in_buf[in_ch + n..in_ch + n + OVERLAP]);
            let pm_base = ch * COMBFILTER_MAXPERIOD;
            if n > COMBFILTER_MAXPERIOD {
                self.prefilter_mem[pm_base..pm_base + COMBFILTER_MAXPERIOD]
                    .copy_from_slice(&pre[pre_ch + n..pre_ch + n + COMBFILTER_MAXPERIOD]);
            } else {
                self.prefilter_mem
                    .copy_within(pm_base + n..pm_base + COMBFILTER_MAXPERIOD, pm_base);
                self.prefilter_mem
                    [pm_base + COMBFILTER_MAXPERIOD - n..pm_base + COMBFILTER_MAXPERIOD]
                    .copy_from_slice(
                        &pre[pre_ch + COMBFILTER_MAXPERIOD..pre_ch + COMBFILTER_MAXPERIOD + n],
                    );
            }
        }

        let mut is_transient = 0_usize;
        let mut short_blocks = 0_usize;
        if lm > 0 && enc.tell() + 3 <= total_bits {
            if self.complexity > 1 && transient_analysis(&in_buf, n + OVERLAP, cc) {
                is_transient = 1;
                short_blocks = m;
            }
            enc.bit_logp(to_i32(is_transient), 3);
        }

        let mut freq = [0.0_f32; 2 * MAX_FRAME_BINS];
        self.compute_mdcts(short_blocks, &in_buf, &mut freq, lm);
        if self.upsample != 1 {
            let bound = n / self.upsample;
            for ch in 0..c {
                #[allow(clippy::cast_precision_loss)]
                let up = self.upsample as f32;
                for v in &mut freq[ch * n..ch * n + bound] {
                    *v *= up;
                }
                freq[ch * n + bound..(ch + 1) * n].fill(0.0);
            }
        }

        let mut band_e = [0.0_f32; 2 * NB_EBANDS];
        let mut band_log_e = [0.0_f32; 2 * NB_EBANDS];
        let mut x = [0.0_f32; 2 * MAX_FRAME_BINS];
        compute_band_energies(&freq, &mut band_e, eff_end, c, m);
        amp2_log2(eff_end, self.end, &band_e, &mut band_log_e, c);
        normalise_bands(&freq, &mut x, &band_e, eff_end, c, m);

        let mut tf_res = [0_i32; NB_EBANDS];
        let mut tf_sum = 0_i32;
        let tf_select = tf_analysis(
            eff_end,
            c,
            is_transient,
            &mut tf_res,
            effective_bytes,
            &x,
            n,
            lm,
            &mut tf_sum,
        );
        for i in eff_end..self.end {
            tf_res[i] = tf_res[eff_end - 1];
        }

        let mut error = [0.0_f32; 2 * NB_EBANDS];
        quant_coarse_energy(
            self.start,
            self.end,
            eff_end,
            &band_log_e,
            &mut self.old_band_e,
            total_bits,
            &mut error,
            &mut enc,
            c,
            lm,
            nb_compressed_bytes,
            self.force_intra,
            &mut self.delayed_intra,
            self.complexity >= 4,
            self.loss_rate,
        );

        tf_encode(
            self.start,
            self.end,
            is_transient,
            &mut tf_res,
            lm,
            tf_select,
            &mut enc,
        );

        let last_spread_decision = self.spread_decision;
        self.spread_decision = SPREAD_NORMAL;
        if enc.tell() + 4 <= total_bits {
            if short_blocks != 0 || self.complexity < 3 || nb_compressed_bytes < 10 * to_i32(c) {
                if self.complexity == 0 {
                    self.spread_decision = SPREAD_NONE;
                }
            } else {
                self.spread_decision = spreading_decision(
                    &x,
                    &mut self.tonal_average,
                    last_spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    pf_on && short_blocks == 0,
                    eff_end,
                    c,
                    m,
                );
            }
            enc.icdf(self.spread_decision, &SPREAD_ICDF, 5);
        }

        let mut cap = [0_i32; NB_EBANDS];
        init_caps(&mut cap, lm, c);
        let mut offsets = [0_i32; NB_EBANDS];
        if effective_bytes > 50 && lm >= 1 {
            let (t1, t2) = if lm <= 1 {
                (3.0_f32, 5.0_f32)
            } else {
                (2.0_f32, 4.0_f32)
            };
            for i in (self.start + 1)..(self.end - 1) {
                let mut d2 = 2.0_f32 * band_log_e[i] - band_log_e[i - 1] - band_log_e[i + 1];
                if c == 2 {
                    d2 = 0.5_f32
                        * (d2 + 2.0_f32 * band_log_e[i + NB_EBANDS]
                            - band_log_e[i - 1 + NB_EBANDS]
                            - band_log_e[i + 1 + NB_EBANDS]);
                }
                if d2 > t1 {
                    offsets[i] += 1;
                }
                if d2 > t2 {
                    offsets[i] += 1;
                }
            }
        }

        let mut dynalloc_logp = 6_u32;
        total_bits <<= BITRES;
        let mut total_boost = 0_i32;
        let mut tell = enc.tell_frac();
        for i in self.start..self.end {
            let width = to_i32((c * (EBANDS[i + 1] - EBANDS[i])) << lm);
            let quanta = (width << BITRES).min(width.max(6 << BITRES));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0_i32;
            let mut j = 0_i32;
            while tell + (loop_logp.cast_signed() << BITRES) < total_bits - total_boost
                && boost < cap[i]
            {
                let flag = i32::from(j < offsets[i]);
                enc.bit_logp(flag, loop_logp);
                tell = enc.tell_frac();
                if flag == 0 {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                loop_logp = 1;
                j += 1;
            }
            if j > 0 {
                dynalloc_logp = dynalloc_logp.saturating_sub(1).max(2);
            }
            offsets[i] = boost;
        }

        let mut alloc_trim = 5_i32;
        if tell + (6 << BITRES) <= total_bits - total_boost {
            alloc_trim = alloc_trim_analysis(&x, &band_log_e, self.end, lm, c, n);
            enc.icdf(alloc_trim.cast_unsigned() as usize, &TRIM_ICDF, 7);
            tell = enc.tell_frac();
        }

        // VBR/CVBR target adjustment (RFC 6716 celt.c).
        if vbr_rate > 0 {
            let lm_diff = MAX_LM - lm;
            let mut target =
                vbr_rate + (self.vbr_offset >> lm_diff) - ((40 * to_i32(c) + 20) << BITRES);
            if short_blocks != 0 || tf_sum < -2 * to_i32(self.end - self.start) {
                target = 7 * target / 4;
            } else if tf_sum < -to_i32(self.end - self.start) {
                target = 3 * target / 2;
            } else if m > 1 {
                target -= (target + 14) / 28;
            }
            target += tell;
            let min_allowed =
                ((tell + total_boost + (1 << (BITRES + 3)) - 1) >> (BITRES + 3)).max(2);
            let mut nb_avail = (target + (1 << (BITRES + 2))) >> (BITRES + 3);
            nb_avail = nb_avail.max(min_allowed).min(nb_compressed_bytes);
            let delta = target - vbr_rate;
            let adj_target = nb_avail << (BITRES + 3);
            let alpha = if self.vbr_count < 970 {
                self.vbr_count += 1;
                #[allow(clippy::cast_precision_loss)]
                {
                    1.0_f32 / ((self.vbr_count + 20) as f32)
                }
            } else {
                0.001_f32
            };
            if self.constrained_vbr {
                self.vbr_reservoir += adj_target - vbr_rate;
            }
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            {
                let d = (delta << lm_diff) - self.vbr_offset - self.vbr_drift;
                self.vbr_drift += (alpha * (d as f32)) as i32;
            }
            self.vbr_offset = -self.vbr_drift;
            if self.constrained_vbr && self.vbr_reservoir < 0 {
                nb_avail += (-self.vbr_reservoir) / (8 << BITRES);
                self.vbr_reservoir = 0;
            }
            nb_compressed_bytes = nb_compressed_bytes.min(nb_avail);
            enc.shrink(nb_compressed_bytes.cast_unsigned() as usize);
        }

        let mut intensity = 0_usize;
        let mut dual_stereo = 0_i32;
        if c == 2 {
            if lm != 0 {
                dual_stereo = stereo_analysis(&x, lm, n);
            }
            let eff_rate = ((8 * effective_bytes - 80) >> lm) * 2 / 5;
            intensity = if eff_rate < 35 {
                8
            } else if eff_rate < 50 {
                12
            } else if eff_rate < 68 {
                16
            } else if eff_rate < 84 {
                18
            } else if eff_rate < 102 {
                19
            } else if eff_rate < 130 {
                20
            } else {
                100
            };
            intensity = intensity.min(self.end).max(self.start);
        }

        let mut pulses = [0_i32; NB_EBANDS];
        let mut fine_quant = [0_i32; NB_EBANDS];
        let mut fine_priority = [0_i32; NB_EBANDS];
        let mut balance = 0_i32;
        let mut bits = ((nb_compressed_bytes * 8) << BITRES) - enc.tell_frac() - 1;
        let anti_collapse_rsv =
            if is_transient != 0 && lm >= 2 && bits >= ((to_i32(lm) + 2) << BITRES) {
                1 << BITRES
            } else {
                0
            };
        bits -= anti_collapse_rsv;

        let coded_bands;
        {
            let mut ctx = EcCtx::Enc(&mut enc);
            coded_bands = compute_allocation(
                self.start,
                self.end,
                &offsets,
                &cap,
                alloc_trim,
                &mut intensity,
                &mut dual_stereo,
                bits,
                &mut balance,
                &mut pulses,
                &mut fine_quant,
                &mut fine_priority,
                c,
                lm,
                &mut ctx,
                self.last_coded_bands,
            );
        }
        self.last_coded_bands = coded_bands;

        quant_fine_energy(
            self.start,
            self.end,
            &mut self.old_band_e,
            &mut error,
            &fine_quant,
            &mut enc,
            c,
        );

        let mut collapse_masks = [0_u8; 2 * NB_EBANDS];
        {
            let mut ctx = EcCtx::Enc(&mut enc);
            let (x_ch0, x_ch1) = x.split_at_mut(n);
            let y_opt = (c == 2).then_some(x_ch1);
            quant_all_bands(
                self.start,
                self.end,
                x_ch0,
                y_opt,
                &mut collapse_masks,
                Some(&band_e),
                &pulses,
                short_blocks,
                self.spread_decision,
                dual_stereo,
                intensity,
                &tf_res,
                ((nb_compressed_bytes * 8) << BITRES) - anti_collapse_rsv,
                balance,
                &mut ctx,
                lm,
                coded_bands,
                &mut self.rng,
            );
        }

        if anti_collapse_rsv > 0 {
            let ac_on = u32::from(self.consec_transient < 2);
            enc.bits(ac_on, 1);
        }

        let bits_left = nb_compressed_bytes * 8 - enc.tell();
        quant_energy_finalise(
            self.start,
            self.end,
            &mut self.old_band_e,
            &error,
            &fine_quant,
            &fine_priority,
            bits_left,
            &mut enc,
            c,
        );

        self.prefilter_period = pitch_index;
        self.prefilter_gain = gain1;
        self.prefilter_tapset = prefilter_tapset;

        if is_transient == 0 {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
        } else {
            for i in 0..2 * NB_EBANDS {
                self.old_log_e[i] = self.old_log_e[i].min(self.old_band_e[i]);
            }
        }
        if is_transient != 0 {
            self.consec_transient += 1;
        } else {
            self.consec_transient = 0;
        }
        self.rng = enc.rng();
        let final_bytes = enc.done()?;
        let len = final_bytes.len();
        out[..len].copy_from_slice(final_bytes);
        Ok(len)
    }
}
