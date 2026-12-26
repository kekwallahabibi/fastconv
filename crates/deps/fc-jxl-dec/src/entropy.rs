//! Entropy coding: hybrid unsigned integers, canonical Huffman codes,
//! ANS with alias tables, context maps, LZ77 and the symbol reader that
//! combines them (ISO/IEC 18181-1 Annexes on entropy coding).

use crate::bit_reader::{BitReader, U2s};
use crate::error::{Error, Result};
use crate::headers::unpack_signed;

// ---------------------------------------------------------------------------
// Hybrid uint
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HybridUint {
    split_token: u32,
    split_exponent: u32,
    msb_in_token: u32,
    lsb_in_token: u32,
}

impl HybridUint {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn decode(log_alpha_size: usize, br: &mut BitReader<'_>) -> Result<Self> {
        let split_exponent = br.read(ceil_log2_usize(log_alpha_size + 1))? as u32;
        let split_token = 1u32 << split_exponent;
        let (msb_in_token, lsb_in_token);
        if split_exponent == log_alpha_size as u32 {
            msb_in_token = 0;
            lsb_in_token = 0;
        } else {
            let nbits = ceil_log2_usize((split_exponent + 1) as usize);
            msb_in_token = br.read(nbits)? as u32;
            if msb_in_token > split_exponent {
                return Err(Error::InvalidUintConfig);
            }
            let nbits = ceil_log2_usize((split_exponent - msb_in_token + 1) as usize);
            lsb_in_token = br.read(nbits)? as u32;
        }
        if lsb_in_token + msb_in_token > split_exponent {
            return Err(Error::InvalidUintConfig);
        }
        Ok(Self {
            split_token,
            split_exponent,
            msb_in_token,
            lsb_in_token,
        })
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(&self, symbol: u32, br: &mut BitReader<'_>) -> Result<u32> {
        if symbol < self.split_token {
            return Ok(symbol);
        }
        let bits_in_token = self.lsb_in_token + self.msb_in_token;
        let token_offset = (symbol - self.split_token) >> bits_in_token;
        let nbits = self
            .split_exponent
            .checked_sub(bits_in_token)
            .and_then(|base| base.checked_add(token_offset))
            .ok_or(Error::InvalidUintConfig)?;
        if nbits >= 32 {
            return Err(Error::InvalidUintConfig);
        }
        let bits = br.read(nbits as usize)? as u32;
        let low = if self.lsb_in_token == 0 {
            0
        } else {
            symbol & ((1u32 << self.lsb_in_token) - 1)
        };
        let symbol_nolow = symbol >> self.lsb_in_token;
        let hi_mask = if self.msb_in_token >= 32 {
            u32::MAX
        } else {
            (1u32 << self.msb_in_token) - 1
        };
        let hi = (symbol_nolow & hi_mask) | (1u32 << self.msb_in_token);
        Ok((((hi << nbits) | bits) << self.lsb_in_token) | low)
    }
}

pub(crate) fn ceil_log2_usize(x: usize) -> usize {
    if x <= 1 {
        0
    } else {
        (x - 1).ilog2() as usize + 1
    }
}

// ---------------------------------------------------------------------------
// Huffman codes (canonical, two-level lookup)
// ---------------------------------------------------------------------------

pub(crate) const HUFFMAN_MAX_BITS: usize = 15;
const ROOT_BITS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct HuffEntry {
    bits: u8,
    value: u32,
}

const LONG_ENTRY_BITS: u8 = 0xff;

type LongGroup = (u32, usize, Vec<(u32, u8, u32)>, u8);

#[derive(Debug)]
pub(crate) struct HuffmanTable {
    root: Vec<HuffEntry>,
    /// Secondary tables for codes longer than `ROOT_BITS`, keyed by the
    /// 8-bit prefix pattern; indexed parallel to `root` long entries.
    secondaries: Vec<Vec<HuffEntry>>,
    single_symbol: Option<u32>,
}

fn reverse_bits(mut value: u32, len: u8) -> u32 {
    let mut reversed = 0u32;
    for _ in 0..len {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    reversed
}

impl HuffmanTable {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
    )]
    fn build(code_lengths: &[u8]) -> Result<Self> {
        if code_lengths.len() > (1 << HUFFMAN_MAX_BITS) {
            return Err(Error::InvalidHuffman);
        }
        // Kraft validation in units of 2^-15.
        let mut space: i64 = 1 << 15;
        let mut nonzero = 0usize;
        let mut single = 0u32;
        for (sym, &len) in code_lengths.iter().enumerate() {
            if len > 15 {
                return Err(Error::InvalidHuffman);
            }
            if len != 0 {
                space -= 1i64 << (15 - len);
                if space < 0 {
                    return Err(Error::InvalidHuffman);
                }
                nonzero += 1;
                single = sym as u32;
            }
        }
        let root_size = 1usize << ROOT_BITS;
        if nonzero == 1 {
            return Ok(Self {
                root: vec![
                    HuffEntry {
                        bits: 0,
                        value: single,
                    };
                    root_size
                ],
                secondaries: Vec::new(),
                single_symbol: Some(single),
            });
        }
        if space != 0 {
            return Err(Error::InvalidHuffman);
        }
        // Canonical code assignment in (length, symbol) order.
        let mut counts = [0u32; HUFFMAN_MAX_BITS + 1];
        for &len in code_lengths {
            counts[len as usize] += 1;
        }
        counts[0] = 0;
        let mut next_code = [0u32; HUFFMAN_MAX_BITS + 1];
        let mut code = 0u32;
        for len in 1..=HUFFMAN_MAX_BITS {
            code = (code + counts[len - 1]) << 1;
            next_code[len] = code;
        }
        let mut root = vec![HuffEntry { bits: 0, value: 0 }; root_size];
        // Group long codes by their 8-bit stream prefix.
        let mut long_groups: Vec<LongGroup> = Vec::new();
        for (sym, &len) in code_lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let assigned = next_code[len as usize];
            next_code[len as usize] += 1;
            let pattern = reverse_bits(assigned, len);
            if len as usize <= ROOT_BITS {
                let step = 1usize << len;
                let mut idx = pattern as usize;
                while idx < root_size {
                    root[idx] = HuffEntry {
                        bits: len,
                        value: sym as u32,
                    };
                    idx += step;
                }
            } else {
                let prefix = pattern & 0xff;
                let rest = pattern >> ROOT_BITS;
                let rest_len = len - ROOT_BITS as u8;
                let found = long_groups.iter_mut().find(|(p, _, _, _)| *p == prefix);
                match found {
                    Some((_, _, codes, max_rest)) => {
                        if rest_len > *max_rest {
                            *max_rest = rest_len;
                        }
                        codes.push((rest, rest_len, sym as u32));
                    }
                    None => {
                        long_groups.push((prefix, 0, vec![(rest, rest_len, sym as u32)], rest_len));
                    }
                }
            }
        }
        let mut secondaries: Vec<Vec<HuffEntry>> = Vec::new();
        for (prefix, _, codes, max_rest) in &long_groups {
            let size = 1usize << max_rest;
            let mut table = vec![HuffEntry { bits: 0, value: 0 }; size];
            for &(rest, rest_len, sym) in codes {
                let step = 1usize << rest_len;
                let mut idx = rest as usize;
                while idx < size {
                    table[idx] = HuffEntry {
                        bits: rest_len,
                        value: sym,
                    };
                    idx += step;
                }
            }
            let sec_idx = secondaries.len() as u32;
            secondaries.push(table);
            root[*prefix as usize] = HuffEntry {
                bits: LONG_ENTRY_BITS,
                value: sec_idx,
            };
        }
        Ok(Self {
            root,
            secondaries,
            single_symbol: None,
        })
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    fn decode(al_size: usize, br: &mut BitReader<'_>) -> Result<Self> {
        const STATIC_HUFF_BITS: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4];
        const STATIC_HUFF_VALS: [u8; 16] = [0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5];
        const CODE_LENGTH_CODE_ORDER: [u8; 18] =
            [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        if al_size == 1 {
            let root_size = 1usize << ROOT_BITS;
            return Ok(Self {
                root: vec![HuffEntry { bits: 0, value: 0 }; root_size],
                secondaries: Vec::new(),
                single_symbol: Some(0),
            });
        }
        if al_size > (1 << HUFFMAN_MAX_BITS) {
            return Err(Error::InvalidHuffman);
        }
        let simple_code_or_skip = br.read(2)? as usize;
        if simple_code_or_skip == 1 {
            return Self::decode_simple(al_size, br);
        }
        // Code length code: static prefix code + order permutation.
        let mut cl_lengths = [0u8; 18];
        let mut space: i32 = 32;
        let mut num_codes = 0usize;
        for i in simple_code_or_skip..18 {
            if space <= 0 {
                break;
            }
            let idx = br.peek(4) as usize;
            br.consume(STATIC_HUFF_BITS[idx] as usize)?;
            let v = STATIC_HUFF_VALS[idx];
            cl_lengths[CODE_LENGTH_CODE_ORDER[i] as usize] = v;
            if v != 0 {
                space -= 32 >> v;
                num_codes += 1;
            }
        }
        if num_codes != 1 && space != 0 {
            return Err(Error::InvalidHuffman);
        }
        let lengths = decode_code_lengths(&cl_lengths, al_size, br)?;
        Self::build(&lengths)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    fn decode_simple(al_size: usize, br: &mut BitReader<'_>) -> Result<Self> {
        let max_bits = ceil_log2_usize(al_size);
        let num_symbols = br.read(2)? as usize + 1;
        let mut symbols = [0u32; 4];
        for slot in symbols.iter_mut().take(num_symbols) {
            let sym = br.read(max_bits)? as u32;
            if sym as usize >= al_size {
                return Err(Error::InvalidHuffman);
            }
            *slot = sym;
        }
        for i in 0..num_symbols {
            for j in i + 1..num_symbols {
                if symbols[i] == symbols[j] {
                    return Err(Error::InvalidHuffman);
                }
            }
        }
        let special_4 = num_symbols == 4 && br.read(1)? != 0;
        let mut lengths = vec![0u8; al_size];
        let set_len = |lengths: &mut Vec<u8>, sym: u32, len: u8| {
            lengths[sym as usize] = len;
        };
        match (num_symbols, special_4) {
            (1, _) => {
                let root_size = 1usize << ROOT_BITS;
                return Ok(Self {
                    root: vec![
                        HuffEntry {
                            bits: 0,
                            value: symbols[0],
                        };
                        root_size
                    ],
                    secondaries: Vec::new(),
                    single_symbol: Some(symbols[0]),
                });
            }
            (2, _) => {
                let mut s = [symbols[0], symbols[1]];
                s.sort_unstable();
                set_len(&mut lengths, s[0], 1);
                set_len(&mut lengths, s[1], 1);
            }
            (3, _) => {
                let mut rest = [symbols[1], symbols[2]];
                rest.sort_unstable();
                set_len(&mut lengths, symbols[0], 1);
                set_len(&mut lengths, rest[0], 2);
                set_len(&mut lengths, rest[1], 2);
            }
            (4, false) => {
                let mut s = symbols;
                s.sort_unstable();
                for sym in s {
                    set_len(&mut lengths, sym, 2);
                }
            }
            (4, true) => {
                let mut rest = [symbols[2], symbols[3]];
                rest.sort_unstable();
                set_len(&mut lengths, symbols[0], 1);
                set_len(&mut lengths, symbols[1], 2);
                set_len(&mut lengths, rest[0], 3);
                set_len(&mut lengths, rest[1], 3);
            }
            _ => return Err(Error::InvalidHuffman),
        }
        Self::build(&lengths)
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(&self, br: &mut BitReader<'_>) -> Result<u32> {
        if let Some(sym) = self.single_symbol {
            return Ok(sym);
        }
        let idx = br.peek(ROOT_BITS) as usize;
        let entry = self.root[idx];
        if entry.bits == LONG_ENTRY_BITS {
            let table = &self.secondaries[entry.value as usize];
            // Secondary key: the following bits after the root prefix.
            // peek up to 15 bits total; rest pattern occupies bits 8..
            let peeked = br.peek(HUFFMAN_MAX_BITS);
            let rest_idx = (peeked >> ROOT_BITS) as usize;
            // Table size is a power of two; mask to its length.
            let sub = table[rest_idx & (table.len() - 1)];
            br.consume(ROOT_BITS + sub.bits as usize)?;
            Ok(sub.value)
        } else {
            br.consume(entry.bits as usize)?;
            Ok(entry.value)
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn decode_code_lengths(
    cl_lengths: &[u8; 18],
    al_size: usize,
    br: &mut BitReader<'_>,
) -> Result<Vec<u8>> {
    const REPEAT_CODE: u32 = 16;
    const DEFAULT_CODE_LENGTH: u8 = 8;
    let table = HuffmanTable::build(cl_lengths)?;
    let mut lengths: Vec<u8> = Vec::new();
    lengths
        .try_reserve_exact(al_size)
        .map_err(|_| Error::SizeOverflow)?;
    lengths.resize(al_size, 0);
    let mut symbol = 0usize;
    let mut prev_code_len = DEFAULT_CODE_LENGTH;
    let mut repeat = 0usize;
    let mut repeat_code_len: u8 = 0;
    let mut space: i64 = 1 << 15;
    while symbol < al_size && space > 0 {
        let code_len = table.read(br)?;
        if code_len < REPEAT_CODE {
            repeat = 0;
            lengths[symbol] = code_len as u8;
            symbol += 1;
            if code_len != 0 {
                prev_code_len = code_len as u8;
                space -= 32768i64 >> code_len;
                if space < 0 {
                    return Err(Error::InvalidHuffman);
                }
            }
        } else {
            let extra_bits = (code_len - 14) as usize;
            let new_len = if code_len == REPEAT_CODE {
                prev_code_len
            } else {
                0
            };
            if repeat_code_len != new_len {
                repeat = 0;
                repeat_code_len = new_len;
            }
            let old_repeat = repeat;
            if repeat > 0 {
                repeat = (repeat - 2) << extra_bits;
            }
            repeat += br.read(extra_bits)? as usize + 3;
            let repeat_delta = repeat - old_repeat;
            if symbol + repeat_delta > al_size {
                return Err(Error::InvalidHuffman);
            }
            for slot in lengths.iter_mut().skip(symbol).take(repeat_delta) {
                *slot = repeat_code_len;
            }
            symbol += repeat_delta;
            if repeat_code_len != 0 {
                space -= (repeat_delta as i64) << (15 - repeat_code_len);
                if space < 0 {
                    return Err(Error::InvalidHuffman);
                }
            }
        }
    }
    if space != 0 {
        return Err(Error::InvalidHuffman);
    }
    Ok(lengths)
}

#[derive(Debug)]
pub(crate) struct HuffmanCodes {
    tables: Vec<HuffmanTable>,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn decode_varint16(br: &mut BitReader<'_>) -> Result<u16> {
    if br.read(1)? != 0 {
        let nbits = br.read(4)? as usize;
        if nbits == 0 {
            Ok(1)
        } else {
            Ok((1u16 << nbits) + br.read(nbits)? as u16)
        }
    } else {
        Ok(0)
    }
}

impl HuffmanCodes {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn decode(num: usize, br: &mut BitReader<'_>) -> Result<Self> {
        let mut alphabet_sizes: Vec<usize> = Vec::new();
        alphabet_sizes
            .try_reserve_exact(num)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..num {
            alphabet_sizes.push(decode_varint16(br)? as usize + 1);
        }
        let max = alphabet_sizes.iter().copied().max().unwrap_or(0);
        if max >= (1 << HUFFMAN_MAX_BITS) {
            return Err(Error::InvalidHuffman);
        }
        let mut tables = Vec::new();
        tables
            .try_reserve_exact(num)
            .map_err(|_| Error::SizeOverflow)?;
        for &sz in &alphabet_sizes {
            tables.push(HuffmanTable::decode(sz, br)?);
        }
        Ok(Self { tables })
    }

    pub(crate) fn read(&self, br: &mut BitReader<'_>, cluster: usize) -> Result<u32> {
        self.tables[cluster].read(br)
    }
}

// ---------------------------------------------------------------------------
// ANS codes with alias tables
// ---------------------------------------------------------------------------

const LOG_SUM_PROBS: usize = 12;
const SUM_PROBS: u16 = 1 << LOG_SUM_PROBS;
#[allow(
    clippy::cast_possible_truncation,
    reason = "LOG_SUM_PROBS (12) is far below u16::MAX"
)]
const RLE_MARKER_SYM: u16 = LOG_SUM_PROBS as u16 + 1;
/// Expected final ANS state.
pub(crate) const ANS_CHECKSUM: u32 = 0x13_0000;

#[derive(Clone, Copy, Debug, Default)]
struct AnsBucket {
    dist: u16,
    alias_symbol: u8,
    alias_offset: u16,
    alias_cutoff: u16,
    alias_dist: u16,
}

#[derive(Debug)]
pub(crate) struct AnsCodes {
    buckets: Vec<AnsBucket>,
    log_alpha_size: usize,
    log_bucket_size: usize,
    bucket_mask: u32,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn ans_read_u8(br: &mut BitReader<'_>) -> Result<u8> {
    if br.read(1)? != 0 {
        let n = br.read(3)? as u32;
        Ok(((1u32 << n) + br.read(n as usize)? as u32) as u8)
    } else {
        Ok(0)
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn ans_read_prefix(br: &mut BitReader<'_>) -> Result<u16> {
    // Spec prefix code for ANS distribution entries: table indexed by the
    // next 7 stream bits, entry = (symbol, code length in bits).
    #[rustfmt::skip]
    const TABLE: [(u8, u8); 128] = [
        (10, 3), (12, 7), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), (11, 6), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), (13, 7), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), (11, 6), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
        (10, 3), ( 0, 5), (7, 3), (3, 4), (6, 3), (8, 3), (9, 3), (5, 4),
        (10, 3), ( 4, 4), (7, 3), (1, 4), (6, 3), (8, 3), (9, 3), (2, 4),
    ];
    let index = br.peek(7) as usize;
    let (sym, bits) = TABLE[index];
    br.consume(bits as usize)?;
    Ok(u16::from(sym))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn ans_decode_dist_two_symbols(br: &mut BitReader<'_>, dist: &mut [u16]) -> Result<usize> {
    let v0 = ans_read_u8(br)? as usize;
    let v1 = ans_read_u8(br)? as usize;
    if v0 == v1 {
        return Err(Error::InvalidAnsHistogram);
    }
    let alphabet_size = v0.max(v1) + 1;
    if alphabet_size > dist.len() {
        return Err(Error::InvalidAnsHistogram);
    }
    let prob = br.read(LOG_SUM_PROBS)? as u16;
    dist[v0] = prob;
    dist[v1] = SUM_PROBS - prob;
    Ok(alphabet_size)
}

fn ans_decode_dist_single(br: &mut BitReader<'_>, dist: &mut [u16]) -> Result<usize> {
    let val = ans_read_u8(br)? as usize;
    let alphabet_size = val + 1;
    if alphabet_size > dist.len() {
        return Err(Error::InvalidAnsHistogram);
    }
    dist[val] = SUM_PROBS;
    Ok(alphabet_size)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn ans_decode_dist_even(br: &mut BitReader<'_>, dist: &mut [u16]) -> Result<usize> {
    let alphabet_size = ans_read_u8(br)? as usize + 1;
    if alphabet_size > dist.len() {
        return Err(Error::InvalidAnsHistogram);
    }
    let base = SUM_PROBS as usize / alphabet_size;
    let remainder = SUM_PROBS as usize % alphabet_size;
    for (i, slot) in dist.iter_mut().enumerate().take(alphabet_size) {
        *slot = (base + usize::from(i < remainder)) as u16;
    }
    Ok(alphabet_size)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn ans_decode_dist_complex(br: &mut BitReader<'_>, dist: &mut [u16]) -> Result<usize> {
    let mut len = 0usize;
    while len < 3 {
        if br.read(1)? != 0 {
            len += 1;
        } else {
            break;
        }
    }
    let shift = (br.read(len)? + (1u64 << len) - 1) as i32;
    if shift > 13 {
        return Err(Error::InvalidAnsHistogram);
    }
    let alphabet_size = ans_read_u8(br)? as usize + 3;
    if alphabet_size > dist.len() {
        return Err(Error::InvalidAnsHistogram);
    }
    let mut repeat_ranges: [(usize, usize); 64] = [(0, 0); 64];
    let mut num_repeat_ranges = 0usize;
    let mut omit_data: Option<(u16, usize)> = None;
    let mut idx = 0usize;
    while idx < alphabet_size {
        dist[idx] = ans_read_prefix(br)?;
        if dist[idx] == RLE_MARKER_SYM {
            let repeat_count = ans_read_u8(br)? as usize + 4;
            if idx + repeat_count > alphabet_size || num_repeat_ranges >= 64 {
                return Err(Error::InvalidAnsHistogram);
            }
            repeat_ranges[num_repeat_ranges] = (idx, idx + repeat_count);
            num_repeat_ranges += 1;
            idx += repeat_count;
            continue;
        }
        match &mut omit_data {
            Some((log, pos)) => {
                if dist[idx] > *log {
                    *log = dist[idx];
                    *pos = idx;
                }
            }
            slot @ None => {
                *slot = Some((dist[idx], idx));
            }
        }
        idx += 1;
    }
    let Some((_, omit_pos)) = omit_data else {
        return Err(Error::InvalidAnsHistogram);
    };
    if dist.get(omit_pos + 1) == Some(&RLE_MARKER_SYM) {
        return Err(Error::InvalidAnsHistogram);
    }
    let mut repeat_range_idx = 0usize;
    let mut acc = 0u32;
    let mut prev_dist = 0u16;
    for (idx, entry) in dist.iter_mut().enumerate() {
        if repeat_range_idx < num_repeat_ranges && repeat_ranges[repeat_range_idx].0 <= idx {
            if repeat_ranges[repeat_range_idx].1 == idx {
                repeat_range_idx += 1;
            } else {
                *entry = prev_dist;
                acc += u32::from(*entry);
                if acc >= u32::from(SUM_PROBS) {
                    return Err(Error::InvalidAnsHistogram);
                }
                continue;
            }
        }
        if *entry == 0 {
            prev_dist = 0;
            continue;
        }
        if idx == omit_pos {
            prev_dist = 0;
            continue;
        }
        if *entry > 1 {
            let zeros = i32::from(*entry - 1);
            let bitcount = (shift - ((LOG_SUM_PROBS as i32 - zeros) >> 1)).clamp(0, zeros);
            *entry = (1u16 << zeros) + ((br.read(bitcount as usize)? as u16) << (zeros - bitcount));
        }
        prev_dist = *entry;
        acc += u32::from(*entry);
        if acc >= u32::from(SUM_PROBS) {
            return Err(Error::InvalidAnsHistogram);
        }
    }
    dist[omit_pos] = SUM_PROBS - acc as u16;
    Ok(alphabet_size)
}

/// Builds alias buckets exactly as the spec prescribes (stack-based Vose
/// alias construction with buckets processed in index order).
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn ans_build_alias(dist: &[u16], alphabet_size: usize, bucket_size: u16, out: &mut [AnsBucket]) {
    #[derive(Clone, Copy)]
    struct Work {
        dist: u16,
        alias_symbol: u16,
        alias_offset: u16,
        alias_cutoff: u16,
    }
    let table_size = dist.len();
    let mut work: Vec<Work> = Vec::with_capacity(table_size);
    for (i, &d) in dist.iter().enumerate() {
        work.push(Work {
            dist: d,
            alias_symbol: if i < alphabet_size { i as u16 } else { 0 },
            alias_offset: 0,
            alias_cutoff: d,
        });
    }
    let mut underfull: Vec<u8> = Vec::new();
    let mut overfull: Vec<u8> = Vec::new();
    for (idx, w) in work.iter().enumerate().take(table_size) {
        match w.dist.cmp(&bucket_size) {
            std::cmp::Ordering::Less => underfull.push(idx as u8),
            std::cmp::Ordering::Equal => {}
            std::cmp::Ordering::Greater => overfull.push(idx as u8),
        }
    }
    while !underfull.is_empty() && !overfull.is_empty() {
        let (Some(o), Some(u)) = (overfull.pop(), underfull.pop()) else {
            break;
        };
        let o = o as usize;
        let u = u as usize;
        let by = bucket_size - work[u].alias_cutoff;
        work[o].alias_cutoff -= by;
        work[u].alias_symbol = o as u16;
        work[u].alias_offset = work[o].alias_cutoff;
        match work[o].alias_cutoff.cmp(&bucket_size) {
            std::cmp::Ordering::Less => underfull.push(o as u8),
            std::cmp::Ordering::Equal => {}
            std::cmp::Ordering::Greater => overfull.push(o as u8),
        }
    }
    debug_assert!(overfull.is_empty() && underfull.is_empty());
    out[..table_size]
        .iter_mut()
        .enumerate()
        .for_each(|(idx, slot)| {
            let w = &work[idx];
            if w.alias_cutoff == bucket_size {
                *slot = AnsBucket {
                    dist: w.dist,
                    alias_symbol: idx as u8,
                    alias_offset: 0,
                    alias_cutoff: w.alias_cutoff,
                    alias_dist: w.dist,
                };
            } else {
                *slot = AnsBucket {
                    dist: w.dist,
                    alias_symbol: w.alias_symbol as u8,
                    alias_offset: w.alias_offset - w.alias_cutoff,
                    alias_cutoff: w.alias_cutoff,
                    alias_dist: work[w.alias_symbol as usize].dist,
                };
            }
        });
}

impl AnsCodes {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn decode(
        num: usize,
        log_alpha_size: usize,
        br: &mut BitReader<'_>,
    ) -> Result<Self> {
        if !(5..=8).contains(&log_alpha_size) {
            return Err(Error::InvalidAnsHistogram);
        }
        let log_bucket_size = LOG_SUM_PROBS - log_alpha_size;
        let bucket_size = 1u16 << log_bucket_size;
        let table_size = 1usize << log_alpha_size;
        let mut buckets: Vec<AnsBucket> = Vec::new();
        buckets
            .try_reserve_exact(num * table_size)
            .map_err(|_| Error::SizeOverflow)?;
        buckets.resize(num * table_size, AnsBucket::default());
        for chunk in buckets.chunks_exact_mut(table_size) {
            let mut dist = vec![0u16; table_size];
            let alphabet_size = match (br.read(1)?, br.read(1)?) {
                (1, 1) => ans_decode_dist_two_symbols(br, &mut dist)?,
                (1, _) => ans_decode_dist_single(br, &mut dist)?,
                (_, 1) => ans_decode_dist_even(br, &mut dist)?,
                _ => ans_decode_dist_complex(br, &mut dist)?,
            };
            let single = dist.iter().position(|&d| d == SUM_PROBS).map(|x| x as u32);
            if let Some(single_sym) = single {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = AnsBucket {
                        dist: dist[i],
                        alias_symbol: single_sym as u8,
                        alias_offset: bucket_size * i as u16,
                        alias_cutoff: 0,
                        alias_dist: SUM_PROBS,
                    };
                }
            } else {
                ans_build_alias(&dist, alphabet_size, bucket_size, chunk);
            }
        }
        Ok(Self {
            buckets,
            log_alpha_size,
            log_bucket_size,
            bucket_mask: (1u32 << log_bucket_size) - 1,
        })
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(
        &self,
        br: &mut BitReader<'_>,
        state: &mut u32,
        cluster: usize,
    ) -> Result<u32> {
        // Single-symbol fast path still advances the ANS state exactly once.
        let idx = *state & 0xfff;
        let i = (idx >> self.log_bucket_size) as usize;
        let pos = idx & self.bucket_mask;
        let bucket = self.buckets[(cluster << self.log_alpha_size) | i];
        let (symbol, dist, offset) = if pos >= u32::from(bucket.alias_cutoff)
            && bucket.alias_cutoff != (1u16 << self.log_bucket_size)
        {
            (
                u32::from(bucket.alias_symbol),
                u32::from(bucket.alias_dist),
                u32::from(bucket.alias_offset) + pos,
            )
        } else if bucket.alias_cutoff == 0 && bucket.alias_dist == SUM_PROBS {
            // Single-symbol histogram bucket.
            (
                u32::from(bucket.alias_symbol),
                u32::from(SUM_PROBS),
                u32::from(bucket.alias_offset) + pos,
            )
        } else {
            (i as u32, u32::from(bucket.dist), pos)
        };
        let next_state = (*state >> LOG_SUM_PROBS) * dist + offset;
        if next_state < (1 << 16) {
            let appended = (next_state << 16) | (br.read(16)? as u32);
            *state = appended;
        } else {
            *state = next_state;
        }
        Ok(symbol)
    }
}

// ---------------------------------------------------------------------------
// Context map
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn decode_context_map(
    num_contexts: usize,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<Vec<u8>> {
    let is_simple = br.read(1)? != 0;
    let map: Vec<u8> = if is_simple {
        let bits_per_entry = br.read(2)? as usize;
        let mut map: Vec<u8> = Vec::new();
        map.try_reserve_exact(num_contexts)
            .map_err(|_| Error::SizeOverflow)?;
        if bits_per_entry == 0 {
            map.resize(num_contexts, 0);
        } else {
            for _ in 0..num_contexts {
                map.push(br.read(bits_per_entry)? as u8);
            }
        }
        map
    } else {
        let use_mtf = br.read(1)? != 0;
        let histograms = Histograms::decode(1, br, num_contexts > 2, lz77_window)?;
        let mut reader = SymbolReader::new(&histograms, br, None, lz77_window)?;
        let mut map: Vec<u8> = Vec::new();
        map.try_reserve_exact(num_contexts)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..num_contexts {
            let v = reader.read_unsigned(br, &histograms, 0)?;
            if v > u32::from(u8::MAX) {
                return Err(Error::InvalidContextMap(v));
            }
            map.push(v as u8);
        }
        reader.check_final_state(&histograms)?;
        if use_mtf {
            inverse_move_to_front(&mut map);
        }
        map
    };
    // Verify no holes: distinct values must be exactly 0..max.
    let max = map.iter().copied().max().unwrap_or(0);
    let mut seen = [false; 256];
    for &v in &map {
        seen[v as usize] = true;
    }
    let distinct = seen.iter().filter(|&&s| s).count() as u32;
    if distinct != u32::from(max) + 1 {
        return Err(Error::InvalidContextMap(u32::from(max)));
    }
    Ok(map)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn inverse_move_to_front(map: &mut [u8]) {
    let mut mtf: [u8; 256] = std::array::from_fn(|x| x as u8);
    for val in map.iter_mut() {
        let index = *val as usize;
        *val = mtf[index];
        if index != 0 {
            let value = mtf[index];
            mtf.copy_within(0..index, 1);
            mtf[0] = value;
        }
    }
}

// ---------------------------------------------------------------------------
// Histograms
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) struct Lz77Params {
    pub enabled: bool,
    pub min_symbol: Option<u32>,
    pub min_length: Option<u32>,
}

#[derive(Debug)]
pub(crate) enum Codes {
    Huffman(HuffmanCodes),
    Ans(AnsCodes),
}

#[derive(Debug)]
pub(crate) struct Histograms {
    lz77_params: Lz77Params,
    lz77_length_uint: Option<HybridUint>,
    context_map: Vec<u8>,
    lz_dist_cluster: u8,
    uint_configs: Vec<HybridUint>,
    codes: Codes,
}

impl Histograms {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn decode(
        num_contexts: usize,
        br: &mut BitReader<'_>,
        allow_lz77: bool,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        let lz77_params = read_lz77_params(br)?;
        if !allow_lz77 && lz77_params.enabled {
            return Err(Error::Lz77Error("LZ77 not allowed here"));
        }
        let (num_contexts, lz77_length_uint) = if lz77_params.enabled {
            (num_contexts + 1, Some(HybridUint::decode(8, br)?))
        } else {
            (num_contexts, None)
        };
        let context_map = if num_contexts > 1 {
            decode_context_map(num_contexts, br, lz77_window)?
        } else {
            vec![0]
        };
        // Capture the LZ77 distance cluster BEFORE any later resize can pad
        // context_map with zeros.
        let lz_dist_cluster = if lz77_params.enabled {
            *context_map
                .last()
                .ok_or(Error::InvalidValue("empty context map"))?
        } else {
            0
        };
        let use_prefix_code = br.read(1)? != 0;
        let log_alpha_size = if use_prefix_code {
            HUFFMAN_MAX_BITS
        } else {
            br.read(2)? as usize + 5
        };
        // Cluster indices are u8, so a map using cluster 255 yields 256
        // histograms; count in usize to avoid overflow.
        let num_histograms = usize::from(*context_map.iter().max().unwrap_or(&0)) + 1;
        let uint_configs = (0..num_histograms)
            .map(|_| HybridUint::decode(log_alpha_size, br))
            .collect::<Result<Vec<_>>>()?;
        let codes = if use_prefix_code {
            Codes::Huffman(HuffmanCodes::decode(num_histograms, br)?)
        } else {
            Codes::Ans(AnsCodes::decode(num_histograms, log_alpha_size, br)?)
        };
        Ok(Self {
            lz77_params,
            lz77_length_uint,
            context_map,
            lz_dist_cluster,
            uint_configs,
            codes,
        })
    }

    pub(crate) fn map_context(&self, context: usize) -> usize {
        self.context_map[context] as usize
    }

    pub(crate) fn lz77_params(&self) -> Lz77Params {
        self.lz77_params
    }

    pub(crate) fn lz_dist_cluster(&self) -> usize {
        self.lz_dist_cluster as usize
    }

    pub(crate) fn is_ans(&self) -> bool {
        matches!(self.codes, Codes::Ans(_))
    }

    pub(crate) fn resize_context_map(&mut self, num_contexts: usize) {
        self.context_map.resize(num_contexts, 0);
    }
}

fn read_lz77_params(br: &mut BitReader<'_>) -> Result<Lz77Params> {
    let enabled = br.read(1)? != 0;
    if !enabled {
        return Ok(Lz77Params {
            enabled: false,
            min_symbol: None,
            min_length: None,
        });
    }
    let min_symbol = u2s_helper(
        br,
        &[
            U2s::Val(224),
            U2s::Val(512),
            U2s::Val(4096),
            U2s::BitsOffset { n: 15, off: 8 },
        ],
    )?;
    let min_length = u2s_helper(
        br,
        &[
            U2s::Val(3),
            U2s::Val(4),
            U2s::BitsOffset { n: 2, off: 5 },
            U2s::BitsOffset { n: 8, off: 9 },
        ],
    )?;
    Ok(Lz77Params {
        enabled: true,
        min_symbol: Some(min_symbol),
        min_length: Some(min_length),
    })
}

fn u2s_helper(br: &mut BitReader<'_>, coders: &[U2s; 4]) -> Result<u32> {
    br.u2s(coders)
}

// ---------------------------------------------------------------------------
// Symbol reader with LZ77
// ---------------------------------------------------------------------------

const WINDOW_MASK: u32 = (1 << 20) - 1;

#[rustfmt::skip]
const SPECIAL_DISTANCES: [(i8, u8); 120] = [
    ( 0, 1), ( 1, 0), ( 1, 1), (-1, 1), ( 0, 2), ( 2, 0), ( 1, 2), (-1, 2), ( 2, 1), (-2, 1),
    ( 2, 2), (-2, 2), ( 0, 3), ( 3, 0), ( 1, 3), (-1, 3), ( 3, 1), (-3, 1), ( 2, 3), (-2, 3),
    ( 3, 2), (-3, 2), ( 0, 4), ( 4, 0), ( 1, 4), (-1, 4), ( 4, 1), (-4, 1), ( 3, 3), (-3, 3),
    ( 2, 4), (-2, 4), ( 4, 2), (-4, 2), ( 0, 5), ( 3, 4), (-3, 4), ( 4, 3), (-4, 3), ( 5, 0),
    ( 1, 5), (-1, 5), ( 5, 1), (-5, 1), ( 2, 5), (-2, 5), ( 5, 2), (-5, 2), ( 4, 4), (-4, 4),
    ( 3, 5), (-3, 5), ( 5, 3), (-5, 3), ( 0, 6), ( 6, 0), ( 1, 6), (-1, 6), ( 6, 1), (-6, 1),
    ( 2, 6), (-2, 6), ( 6, 2), (-6, 2), ( 4, 5), (-4, 5), ( 5, 4), (-5, 4), ( 3, 6), (-3, 6),
    ( 6, 3), (-6, 3), ( 0, 7), ( 7, 0), ( 1, 7), (-1, 7), ( 5, 5), (-5, 5), ( 7, 1), (-7, 1),
    ( 4, 6), (-4, 6), ( 6, 4), (-6, 4), ( 2, 7), (-2, 7), ( 7, 2), (-7, 2), ( 3, 7), (-3, 7),
    ( 7, 3), (-7, 3), ( 5, 6), (-5, 6), ( 6, 5), (-6, 5), ( 8, 0), ( 4, 7), (-4, 7), ( 7, 4),
    (-7, 4), ( 8, 1), ( 8, 2), ( 6, 6), (-6, 6), ( 8, 3), ( 5, 7), (-5, 7), ( 7, 5), (-7, 5),
    ( 8, 4), ( 6, 7), (-6, 7), ( 7, 6), (-7, 6), ( 8, 5), ( 7, 7), (-7, 7), ( 8, 6), ( 8, 7),
];

struct Lz77State {
    min_symbol: u32,
    min_length: u32,
    dist_multiplier: u32,
    window: Vec<u32>,
    num_to_copy: u32,
    copy_pos: u32,
    num_decoded: u32,
}

impl Lz77State {
    fn pull_symbol(&mut self) -> Option<u32> {
        if self.num_to_copy == 0 {
            return None;
        }
        let sym = *self
            .window
            .get((self.copy_pos & WINDOW_MASK) as usize)
            .unwrap_or(&0);
        self.copy_pos += 1;
        self.num_to_copy -= 1;
        Some(sym)
    }

    fn push_symbol(&mut self, sym: u32) {
        let offset = (self.num_decoded & WINDOW_MASK) as usize;
        if offset < self.window.len() {
            self.window[offset] = sym;
        } else {
            self.window.push(sym);
        }
        self.num_decoded = self.num_decoded.wrapping_add(1);
    }

    fn apply_copy(&mut self, distance_sym: u32, num_to_copy: u32) {
        let distance_sub_1 = if self.dist_multiplier == 0 {
            distance_sym
        } else if let Some(d) = distance_sym.checked_sub(120) {
            d
        } else {
            let (offset, dist) = SPECIAL_DISTANCES[distance_sym as usize];
            self.dist_multiplier
                .checked_mul(u32::from(dist))
                .and_then(|d| d.checked_add_signed(i32::from(offset) - 1))
                .unwrap_or(0)
        };
        let distance = ((WINDOW_MASK).min(distance_sub_1) + 1).min(self.num_decoded);
        self.copy_pos = self.num_decoded - distance;
        self.num_to_copy = num_to_copy;
    }
}

enum ReaderState {
    Plain,
    Lz77(Box<Lz77State>),
}

pub(crate) struct SymbolReader {
    state: ReaderState,
    ans_state: u32,
}

fn read_token_free(
    codes: &Codes,
    ans_state: &mut u32,
    br: &mut BitReader<'_>,
    cluster: usize,
) -> Result<u32> {
    match codes {
        Codes::Huffman(hc) => hc.read(br, cluster),
        Codes::Ans(ans) => ans.read(br, ans_state, cluster),
    }
}

impl SymbolReader {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn new(
        histograms: &Histograms,
        br: &mut BitReader<'_>,
        image_width: Option<usize>,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        let ans_state = if histograms.is_ans() {
            br.read(32)? as u32
        } else {
            ANS_CHECKSUM
        };
        let params = histograms.lz77_params();
        let state = if params.enabled {
            let mut window = std::mem::take(lz77_window);
            window.clear();
            ReaderState::Lz77(Box::new(Lz77State {
                min_symbol: params
                    .min_symbol
                    .ok_or(Error::Lz77Error("missing min symbol"))?,
                min_length: params
                    .min_length
                    .ok_or(Error::Lz77Error("missing min length"))?,
                dist_multiplier: image_width.unwrap_or(0) as u32,
                window,
                num_to_copy: 0,
                copy_pos: 0,
                num_decoded: 0,
            }))
        } else {
            ReaderState::Plain
        };
        Ok(Self { state, ans_state })
    }

    pub(crate) fn reclaim_window(&mut self, lz77_window: &mut Vec<u32>) {
        if let ReaderState::Lz77(state) = &mut self.state {
            state.window.clear();
            *lz77_window = std::mem::take(&mut state.window);
        }
    }

    /// Reads one unsigned value from a specific cluster (context already
    /// mapped), expanding LZ77 copies transparently.
    pub(crate) fn read_unsigned_clustered(
        &mut self,
        br: &mut BitReader<'_>,
        histograms: &Histograms,
        cluster: usize,
    ) -> Result<u32> {
        match &mut self.state {
            ReaderState::Plain => {
                let token = read_token_free(&histograms.codes, &mut self.ans_state, br, cluster)?;
                histograms.uint_configs[cluster].read(token, br)
            }
            ReaderState::Lz77(state) => {
                if let Some(sym) = state.pull_symbol() {
                    state.push_symbol(sym);
                    return Ok(sym);
                }
                let token = read_token_free(&histograms.codes, &mut self.ans_state, br, cluster)?;
                let Some(lz_token) = token.checked_sub(state.min_symbol) else {
                    let sym = histograms.uint_configs[cluster].read(token, br)?;
                    state.push_symbol(sym);
                    return Ok(sym);
                };
                if state.num_decoded == 0 {
                    return Err(Error::Lz77Error("repeat at stream start"));
                }
                let num_to_copy = histograms
                    .lz77_length_uint
                    .ok_or(Error::Lz77Error("missing length config"))?
                    .read(lz_token, br)?;
                let num_to_copy = num_to_copy
                    .checked_add(state.min_length)
                    .ok_or(Error::Lz77Error("copy length overflow"))?;
                let dist_cluster = histograms.lz_dist_cluster();
                let dist_token =
                    read_token_free(&histograms.codes, &mut self.ans_state, br, dist_cluster)?;
                let distance_sym = histograms.uint_configs[dist_cluster].read(dist_token, br)?;
                state.apply_copy(distance_sym, num_to_copy);
                let sym = state.pull_symbol().ok_or(Error::Lz77Error("empty copy"))?;
                state.push_symbol(sym);
                Ok(sym)
            }
        }
    }

    pub(crate) fn read_unsigned(
        &mut self,
        br: &mut BitReader<'_>,
        histograms: &Histograms,
        context: usize,
    ) -> Result<u32> {
        let cluster = histograms.map_context(context);
        self.read_unsigned_clustered(br, histograms, cluster)
    }

    pub(crate) fn read_signed(
        &mut self,
        br: &mut BitReader<'_>,
        histograms: &Histograms,
        context: usize,
    ) -> Result<i32> {
        Ok(unpack_signed(self.read_unsigned(br, histograms, context)?))
    }

    pub(crate) fn check_final_state(&self, histograms: &Histograms) -> Result<()> {
        if histograms.is_ans() && self.ans_state != ANS_CHECKSUM {
            return Err(Error::AnsChecksumMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod ans_tests {
    use super::*;

    #[test]
    fn ans_single_symbol_vector() -> Result<()> {
        let mut br = BitReader::new(&[0b0010_0101, 0b01]);
        let codes = AnsCodes::decode(1, 5, &mut br)?;
        assert_eq!(codes.buckets[20].alias_symbol, 20);
        assert_eq!(codes.buckets[20].dist, SUM_PROBS);
        Ok(())
    }

    #[test]
    fn ans_two_symbols_vector() -> Result<()> {
        let mut br = BitReader::new(&[0b1001_1111, 0b1001_0010, 0b0000_0000, 0b00010]);
        let codes = AnsCodes::decode(1, 5, &mut br)?;
        assert_eq!(codes.buckets[10].dist, 256);
        assert_eq!(codes.buckets[20].dist, SUM_PROBS - 256);
        Ok(())
    }
}
