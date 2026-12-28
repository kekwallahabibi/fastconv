//! CAVLC encoding helpers and forward 4x4 transform/quantization
//! (spec §8.5.2/§8.5.3, §9.3.3 inverse of the decoder).
//!
//! The forward integer transform applies the spec core matrix
//! `[[1,1,1,1],[2,1,-1,-2],[1,-1,-1,1],[1,-2,2,-1]]` to rows then columns;
//! quantization divides by `LevelScale * scaling << (qp/6 + 2)` so the
//! decoder pipeline (`<< (qp/6+2)`, inverse transform `>>6`) reconstructs
//! the residual.

use crate::bitstream::BitWriter;
use crate::tables::{
    CAVLC_CHROMA_DC_END_BITS, CAVLC_CHROMA_DC_END_LEN, CAVLC_CHROMA_DC_TOKEN_BITS,
    CAVLC_CHROMA_DC_TOKEN_LEN, CAVLC_END_BITS, CAVLC_END_LEN, CAVLC_END_LEN_ROWS, CAVLC_RUN_BITS,
    CAVLC_RUN_LEN, CAVLC_TOKEN_BITS, CAVLC_TOKEN_LEN,
};

const SUFFIX_LIMITS: [i32; 7] = [0, 3, 6, 12, 24, 48, i32::MAX];

const fn token_table_idx(n_c: i32) -> usize {
    if n_c <= 1 {
        0
    } else if n_c <= 3 {
        1
    } else if n_c <= 7 {
        2
    } else {
        3
    }
}

fn write_codeword(w: &mut BitWriter, len: u8, bits: u8) {
    w.write_bits(u32::from(bits), u32::from(len));
}

fn find_codeword(lens: &[u8], bits: &[u8], symbol: usize) -> (u8, u8) {
    (lens[symbol], bits[symbol])
}

/// Map a level to its unsigned code (inverse of the decoder mapping):
/// +1→0, −1→1, +2→2, −2→3, …
pub(crate) const fn code_of_level(level: i32) -> u32 {
    if level > 0 {
        (2 * (level - 1)).cast_unsigned()
    } else {
        (2 * (-level) - 1).cast_unsigned()
    }
}

fn write_unary(w: &mut BitWriter, zeros: u32) {
    for _ in 0..zeros {
        w.write_bit(0);
    }
    w.write_bit(1);
}

/// Write a non-first level with the given suffix length.
fn write_level(w: &mut BitWriter, level: i32, suffix_len: u32) {
    let code = code_of_level(level);
    if (code >> suffix_len) < 15 {
        write_unary(w, code >> suffix_len);
        if suffix_len > 0 {
            w.write_bits(code & ((1_u32 << suffix_len) - 1), suffix_len);
        }
        return;
    }
    // Escape forms: prefix >= 15.
    let base15 = 15_u32 << suffix_len;
    if code < base15 + 4096 {
        write_unary(w, 15);
        w.write_bits(code - base15, 12);
        return;
    }
    let mut p: u32 = 16;
    loop {
        let base = base15 + ((1_u32 << (p - 3)) - 4096);
        let span = 1_u32 << (p - 3);
        if code < base + span {
            write_unary(w, p);
            w.write_bits(code - base, p - 3);
            return;
        }
        p += 1;
        if p > 28 {
            // Unreachable for sane levels; clamp to the widest form.
            write_unary(w, 28);
            w.write_bits(code.saturating_sub(base15 + ((1_u32 << 25) - 4096)), 25);
            return;
        }
    }
}

/// Write the first non-trailing level.
fn write_first_level(w: &mut BitWriter, level: i32, total: u32, trailing: u32) {
    let sl0: u32 = u32::from(total > 10 && trailing < 3);
    let mut code = code_of_level(level);
    if trailing < 3 {
        code = code.saturating_sub(2);
    }
    if code >= 30 {
        // Long form via prefix >= 15 escapes.
        if code < 4126 {
            write_unary(w, 15);
            w.write_bits(code - 30, 12);
        } else {
            let mut p: u32 = 16;
            loop {
                let base = 30 + ((1_u32 << (p - 3)) - 4096);
                let span = 1_u32 << (p - 3);
                if code < base + span {
                    write_unary(w, p);
                    w.write_bits(code - base, p - 3);
                    break;
                }
                p += 1;
                if p > 28 {
                    break;
                }
            }
        }
        return;
    }
    if sl0 == 1 {
        if code >= 28 {
            write_unary(w, 14);
            w.write_bits(code - 28, 1);
            return;
        }
    } else if (14..30).contains(&code) {
        write_unary(w, 14);
        w.write_bits(code - 14, 4);
        return;
    }
    write_unary(w, code >> sl0);
    if sl0 > 0 {
        w.write_bits(code & 1, 1);
    }
}

/// Encode one CAVLC block from raster levels. `scan[i]` = raster position
/// of scan index i. Returns total coefficient count.
pub(crate) fn encode_block(
    w: &mut BitWriter,
    levels: &[i32],
    scan: &[u8],
    n_c: i32,
    chroma_dc: bool,
) -> u32 {
    let max_coeff = scan.len();
    // Non-zero entries in scan order.
    let mut nz: Vec<(usize, i32)> = Vec::new();
    for (i, &pos) in scan.iter().enumerate() {
        let v = levels[usize::from(pos)];
        if v != 0 {
            nz.push((i, v));
        }
    }
    let total = u32::try_from(nz.len()).unwrap_or(0);
    // Trailing ones: leading entries of the reversed (decode-order) list
    // with |level| == 1, at most 3.
    let mut trailing: u32 = 0;
    for &(_, v) in nz.iter().rev() {
        if trailing < 3 && v.abs() == 1 {
            trailing += 1;
        } else {
            break;
        }
    }
    if chroma_dc {
        let (len, bits) = find_codeword(
            &CAVLC_CHROMA_DC_TOKEN_LEN,
            &CAVLC_CHROMA_DC_TOKEN_BITS,
            (total * 4 + trailing) as usize,
        );
        write_codeword(w, len, bits);
    } else {
        let t = token_table_idx(n_c);
        let lens = &CAVLC_TOKEN_LEN[t * 68..(t + 1) * 68];
        let bits = &CAVLC_TOKEN_BITS[t * 68..(t + 1) * 68];
        let (len, bits) = find_codeword(lens, bits, (total * 4 + trailing) as usize);
        write_codeword(w, len, bits);
    }
    if total == 0 {
        return 0;
    }
    // Decode order = reverse scan order.
    let rev: Vec<(usize, i32)> = nz.iter().rev().copied().collect();
    for entry in &rev[..trailing as usize] {
        w.write_bit(u32::from(entry.1 < 0));
    }
    if trailing < total {
        write_first_level(w, rev[trailing as usize].1, total, trailing);
        let mut suffix_len: u32 = u32::from(total > 10 && trailing < 3);
        suffix_len = suffix_len.max(1);
        if rev[trailing as usize].1.unsigned_abs()
            > SUFFIX_LIMITS[suffix_len.min(6) as usize].cast_unsigned()
        {
            suffix_len = suffix_len.saturating_add(1).min(6);
        }
        for entry in &rev[(trailing as usize + 1)..] {
            write_level(w, entry.1, suffix_len);
            if entry.1.unsigned_abs() > SUFFIX_LIMITS[suffix_len.min(6) as usize].cast_unsigned() {
                suffix_len = suffix_len.saturating_add(1).min(6);
            }
        }
    }
    // total_zeros
    let first_pos = u32::try_from(rev[0].0).unwrap_or(0);
    let zeros_left = first_pos + 1 - total;
    if total as usize != max_coeff {
        if chroma_dc {
            let row = (total - 1) as usize;
            let idx = row * 4 + zeros_left as usize;
            write_codeword(
                w,
                CAVLC_CHROMA_DC_END_LEN[idx],
                CAVLC_CHROMA_DC_END_BITS[idx],
            );
        } else {
            let row = (total - 1) as usize;
            let off: usize = CAVLC_END_LEN_ROWS[..row]
                .iter()
                .map(|&v| usize::from(v))
                .sum();
            let idx = off + zeros_left as usize;
            write_codeword(w, CAVLC_END_LEN[idx], CAVLC_END_BITS[idx]);
        }
    }
    // run_before for remaining coefficients.
    let mut zeros_remaining = zeros_left;
    let mut prev_pos = first_pos.cast_signed();
    for &(pos, _level) in rev.iter().skip(1) {
        if zeros_remaining > 0 {
            let run = (prev_pos - i32::try_from(pos).unwrap_or(0) - 1).cast_unsigned();
            write_run(w, zeros_remaining, run);
            zeros_remaining = zeros_remaining.saturating_sub(run);
        }
        prev_pos = i32::try_from(pos).unwrap_or(0);
    }
    total
}

fn write_run(w: &mut BitWriter, zeros_left: u32, run: u32) {
    const RUN_ROWS: [usize; 7] = [2, 3, 4, 5, 6, 7, 15];
    if zeros_left >= 7 && run == 15 {
        // Extended unary form: eleven zeros + one.
        for _ in 0..11 {
            w.write_bit(0);
        }
        w.write_bit(1);
        return;
    }
    let row = if zeros_left >= 7 {
        6
    } else {
        (zeros_left.saturating_sub(1)) as usize
    };
    let base: usize = RUN_ROWS[..row].iter().sum();
    let idx = base + run as usize;
    write_codeword(w, CAVLC_RUN_LEN[idx], CAVLC_RUN_BITS[idx]);
}

/// Forward 4x4 integer transform (spec §8.5.2 core matrix).
pub(crate) fn forward_transform4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0_i32; 16];
    // Rows.
    for y in 0..4 {
        let b = y * 4;
        let (a, bb, c, d) = (input[b], input[b + 1], input[b + 2], input[b + 3]);
        tmp[b] = a + bb + c + d;
        tmp[b + 1] = 2 * a + bb - c - 2 * d;
        tmp[b + 2] = a - bb - c + d;
        tmp[b + 3] = a - 2 * bb + 2 * c - d;
    }
    let mut out = [0_i32; 16];
    // Columns.
    for x in 0..4 {
        let (a, bb, c, d) = (tmp[x], tmp[x + 4], tmp[x + 8], tmp[x + 12]);
        out[x] = a + bb + c + d;
        out[x + 4] = 2 * a + bb - c - 2 * d;
        out[x + 8] = a - bb - c + d;
        out[x + 12] = a - 2 * bb + 2 * c - d;
    }
    out
}

/// Quantize transform coefficients so reconstruction through the
/// decoder pipeline (`(level*LS*scal<<(qp/6+2)+32)>>6`, inverse
/// transform `>>6`) approximates the forward coefficients: the
/// effective step is `LS*scal<<(qp/6)` with the forward transform's
/// DC gain of 16 against the inverse's 64, i.e. `level = 4F/step`.
pub(crate) fn quantize4(coeff: &[i32; 16], qp: i32, scaling: &[u8; 16]) -> [i32; 16] {
    let shift = qp.div_euclid(6);
    let mut out = [0_i32; 16];
    for i in 0..16 {
        let d = i64::from((crate::mb::level_scale4(qp, i) * i32::from(scaling[i])) << shift);
        // Forward/inverse gain products (decoder pipeline dequant4+idct4)
        // are position-class dependent: (even,even) 16/64, mixed 20/64,
        // (odd,odd) 25/64 — row norms 4/10 with the odd-row 1/2 factors of
        // the spec butterfly. The numerator therefore scales by class:
        // 64, 256/5, 1024/25 respectively, so level*d reconstructs coeff.
        let (num, den) = match ((i & 1) + ((i >> 2) & 1),) {
            (0,) => (64_i64, d),
            (1,) => (256_i64, d * 5),
            _ => (1024_i64, d * 25),
        };
        let v = i64::from(coeff[i]) * num;
        let q = if v >= 0 {
            (v + den / 2) / den
        } else {
            -((-v + den / 2) / den)
        };
        out[i] = i32::try_from(q).unwrap_or(0).clamp(-2047, 2047);
    }
    out
}

/// Forward Hadamard for I16 luma DC: inverse of the decoder's `hadamard4_dc`
/// is itself (same matrix, no scaling), so encoding applies it directly to
/// the DC values the decoder will consume pre-transform.
pub(crate) fn forward_dc4(dc: &[i32; 16]) -> [i32; 16] {
    crate::mb::hadamard4_dc(dc)
}
