//! Spectral and scalefactor Huffman codebook access (ISO/IEC 14496-3
//! section 4.6.3). Index-to-tuple mapping follows the spec's tuple order:
//! quads are base-3 digits, signed pairs are offset base-(2*lav+1) digits,
//! unsigned pairs are magnitude base-(lav+1) digits, and book 11 is
//! base-17 with the escape sequence for magnitudes >= 16.

use crate::bits::BitReader;
use crate::tables::{
    SCALEFACTOR_BOOK, SPECTRAL_BOOK_1, SPECTRAL_BOOK_2, SPECTRAL_BOOK_3, SPECTRAL_BOOK_4,
    SPECTRAL_BOOK_5, SPECTRAL_BOOK_6, SPECTRAL_BOOK_7, SPECTRAL_BOOK_8, SPECTRAL_BOOK_9,
    SPECTRAL_BOOK_10, SPECTRAL_BOOK_11,
};
use crate::{Error, Result};

pub const ZERO_HCB: u8 = 0;
pub const RESERVED_HCB: u8 = 12;
pub const NOISE_HCB: u8 = 13;
pub const INTENSITY_HCB2: u8 = 14;
pub const INTENSITY_HCB: u8 = 15;

const BOOK_MAX_LEN: [u32; 12] = [0, 11, 9, 16, 12, 13, 11, 12, 10, 15, 12, 12];
const SF_MAX_LEN: u32 = 19;

#[must_use]
pub fn book_table(cb: u8) -> &'static [u32] {
    match cb {
        1 => SPECTRAL_BOOK_1,
        2 => SPECTRAL_BOOK_2,
        3 => SPECTRAL_BOOK_3,
        4 => SPECTRAL_BOOK_4,
        5 => SPECTRAL_BOOK_5,
        6 => SPECTRAL_BOOK_6,
        7 => SPECTRAL_BOOK_7,
        8 => SPECTRAL_BOOK_8,
        9 => SPECTRAL_BOOK_9,
        10 => SPECTRAL_BOOK_10,
        11 => SPECTRAL_BOOK_11,
        _ => &[],
    }
}

fn decode_index_in(reader: &mut BitReader, table: &[u32], max_len: u32) -> Result<usize> {
    let (peek, available) = reader.peek_padded(max_len);
    for (index, &entry) in table.iter().enumerate() {
        let len = entry >> 24;
        if len == 0 || usize::try_from(len).unwrap_or(usize::MAX) > available {
            continue;
        }
        if (peek >> (max_len - len)) == (entry & 0x00FF_FFFF) {
            reader.skip(len)?;
            return Ok(index);
        }
    }
    Err(Error::invalid("aac: invalid Huffman codeword"))
}

/// Decode one spectral codebook index from `reader`.
pub fn decode_spectral_index(reader: &mut BitReader, cb: u8) -> Result<usize> {
    let max_len = *BOOK_MAX_LEN
        .get(usize::from(cb))
        .ok_or_else(|| Error::invalid("aac: invalid spectral codebook"))?;
    decode_index_in(reader, book_table(cb), max_len)
}

/// Decode one scalefactor code (0..=120, delta = code - 60).
pub fn decode_scalefactor(reader: &mut BitReader) -> Result<u32> {
    let index = decode_index_in(reader, SCALEFACTOR_BOOK, SF_MAX_LEN)?;
    u32::try_from(index).map_err(|_| Error::invalid("aac: scalefactor code overflow"))
}

/// Packed table entry (codeword + length) for an encoder index.
#[must_use]
pub fn book_entry(cb: u8, index: usize) -> u32 {
    book_table(cb).get(index).copied().unwrap_or(0)
}

/// Packed scalefactor entry for a delta code value (0..=120).
#[must_use]
pub fn scalefactor_entry(code: u32) -> u32 {
    SCALEFACTOR_BOOK
        .get(usize::try_from(code).unwrap_or(usize::MAX))
        .copied()
        .unwrap_or(0)
}

/// Dequantization power: |`q`|^(4/3) for a quantized magnitude.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "magnitudes are bounded by the escape maximum (8191), exact in f32"
)]
pub fn pow43(magnitude: u32) -> f32 {
    (magnitude as f32).powf(4.0 / 3.0)
}

// --- Index <-> tuple mapping (spec tuple order) ---

/// Signed quad (books 1-2): base-3 digits offset by 1.
#[must_use]
pub fn quad_signed(index: usize) -> [i32; 4] {
    let d = quad_digits(index);
    [d[0] - 1, d[1] - 1, d[2] - 1, d[3] - 1]
}

/// Magnitude quad (books 3-4): base-3 digits (0..=2).
#[must_use]
pub fn quad_magnitudes(index: usize) -> [u32; 4] {
    let d = quad_digits(index);
    [
        u32::try_from(d[0]).unwrap_or(0),
        u32::try_from(d[1]).unwrap_or(0),
        u32::try_from(d[2]).unwrap_or(0),
        u32::try_from(d[3]).unwrap_or(0),
    ]
}

fn quad_digits(index: usize) -> [i32; 4] {
    let mut rest = index;
    let mut digits = [0_i32; 4];
    for slot in (0..4).rev() {
        digits[slot] = i32::try_from(rest % 3).unwrap_or(0);
        rest /= 3;
    }
    digits
}

/// Signed pair (books 5-6): base-9 digits offset by 4.
#[must_use]
pub fn pair_signed(index: usize) -> [i32; 2] {
    let modulo = 9_usize;
    let a = i32::try_from(index / modulo).unwrap_or(0) - 4;
    let b = i32::try_from(index % modulo).unwrap_or(0) - 4;
    [a, b]
}

/// Magnitude pair (books 7-11): base-`modulo` digits.
#[must_use]
pub fn pair_magnitudes(index: usize, modulo: usize) -> [u32; 2] {
    [
        u32::try_from(index / modulo).unwrap_or(u32::MAX),
        u32::try_from(index % modulo).unwrap_or(u32::MAX),
    ]
}

#[must_use]
pub fn quad_signed_index(values: [i32; 4]) -> usize {
    let mut index = 0_usize;
    for &v in &values {
        index = index * 3 + usize::try_from((v + 1).clamp(0, 2)).unwrap_or(0);
    }
    index
}

#[must_use]
pub fn quad_magnitude_index(values: [u32; 4]) -> usize {
    let mut index = 0_usize;
    for &v in &values {
        index = index * 3 + usize::try_from(v.min(2)).unwrap_or(0);
    }
    index
}

#[must_use]
pub fn pair_signed_index(values: [i32; 2]) -> usize {
    let a = usize::try_from((values[0] + 4).clamp(0, 8)).unwrap_or(0);
    let b = usize::try_from((values[1] + 4).clamp(0, 8)).unwrap_or(0);
    a * 9 + b
}

#[must_use]
pub fn pair_magnitude_index(values: [u32; 2], modulo: usize) -> usize {
    let cap = u32::try_from(modulo - 1).unwrap_or(u32::MAX);
    usize::try_from(values[0].min(cap)).unwrap_or(0) * modulo
        + usize::try_from(values[1].min(cap)).unwrap_or(0)
}

/// Largest magnitude representable by the book-11 escape sequence (n < 9).
pub const ESCAPE_MAX_MAGNITUDE: u32 = (1 << 13) - 1;
