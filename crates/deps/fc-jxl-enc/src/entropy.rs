//! Entropy coding writer: hybrid unsigned integers, canonical Huffman codes
//! (including simple 1..=4 symbol codes), rANS with exact alias inverse tables,
//! context maps, and combined token-stream encoding (ISO/IEC 18181-1 Annex E).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::bit_writer::BitWriter;
use crate::error::{EncodeError, Result, try_clone_slice, try_reserve_exact, try_vec_filled};

/// Maximum canonical Huffman code length permitted by ISO/IEC 18181-1.
pub const HUFFMAN_MAX_BITS: usize = 15;

/// Log2 of the ANS probability sum (`4096`).
pub const ANS_LOG_TAB_SIZE: usize = 12;

/// Sum of normalized ANS probabilities (`4096`).
pub const ANS_TAB_SIZE: u16 = 1 << ANS_LOG_TAB_SIZE;

/// Expected final ANS state checksum checked by conforming decoders.
pub const ANS_CHECKSUM: u32 = 0x13_0000;

/// Returns `ceil(log2(x))` (`0` for `x <= 1`).
#[must_use]
pub const fn ceil_log2(x: usize) -> usize {
    if x <= 1 {
        0
    } else {
        (x - 1).ilog2() as usize + 1
    }
}

// ---------------------------------------------------------------------------
// Hybrid unsigned integers
// ---------------------------------------------------------------------------

/// Hybrid uint tokenizing configuration (exact inverse of decoder `HybridUint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridUintConfig {
    split_exponent: u32,
    msb_in_token: u32,
    lsb_in_token: u32,
}

impl Default for HybridUintConfig {
    fn default() -> Self {
        // Spec-friendly configuration for Modular/VarDCT residuals: exact
        // values 0..15 plus 2 MSBs per power-of-two bucket.
        Self {
            split_exponent: 4,
            msb_in_token: 2,
            lsb_in_token: 0,
        }
    }
}

impl HybridUintConfig {
    /// Creates a validated configuration for `log_alpha_size` (`1..=15`).
    ///
    /// # Errors
    /// Returns [`EncodeError::InvalidEntropy`] if constraints are violated.
    pub fn new(split_exponent: u32, msb_in_token: u32, lsb_in_token: u32) -> Result<Self> {
        if split_exponent > 15 {
            // HUFFMAN_MAX_BITS bound (log_alpha_size <= 15)
            return Err(EncodeError::InvalidEntropy(
                "split_exponent exceeds 15 (log_alpha_size bound)",
            ));
        }
        if msb_in_token.saturating_add(lsb_in_token) > split_exponent {
            return Err(EncodeError::InvalidEntropy(
                "msb_in_token + lsb_in_token exceeds split_exponent",
            ));
        }
        Ok(Self {
            split_exponent,
            msb_in_token,
            lsb_in_token,
        })
    }

    /// Split exponent accessor.
    #[must_use]
    pub const fn split_exponent(self) -> u32 {
        self.split_exponent
    }

    /// MSB-in-token accessor.
    #[must_use]
    pub const fn msb_in_token(self) -> u32 {
        self.msb_in_token
    }

    /// LSB-in-token accessor.
    #[must_use]
    pub const fn lsb_in_token(self) -> u32 {
        self.lsb_in_token
    }

    /// Re-validates invariants (defense for internal callers).
    pub(crate) fn validate(self) -> Result<()> {
        if self.split_exponent > 15
            || self.msb_in_token.saturating_add(self.lsb_in_token) > self.split_exponent
        {
            return Err(EncodeError::InvalidEntropy("invalid HybridUintConfig"));
        }
        Ok(())
    }

    /// Encodes `value` into `(token, nbits, extra_bits)`.
    ///
    /// Precondition: config was built via [`HybridUintConfig::new`] or
    /// `Default` (`split_exponent <= 15`), so shifts cannot overflow.
    #[must_use]
    pub const fn encode(self, value: u32) -> (u32, u8, u32) {
        let split_token = 1u32 << self.split_exponent;
        if value < split_token {
            return (value, 0, 0);
        }
        let n = value.ilog2();
        let m = n - self.split_exponent;
        let bits_in_token = self.msb_in_token + self.lsb_in_token;
        let nbits = n - bits_in_token;
        let low = if self.lsb_in_token == 0 {
            0
        } else {
            value & ((1u32 << self.lsb_in_token) - 1)
        };
        let stripped = value >> self.lsb_in_token;
        let bits = if nbits == 0 {
            0
        } else {
            stripped & ((1u32 << nbits) - 1)
        };
        let hi = if self.msb_in_token == 0 {
            0
        } else {
            (stripped >> nbits) & ((1u32 << self.msb_in_token) - 1)
        };
        let token = split_token + (((m << self.msb_in_token) | hi) << self.lsb_in_token) + low;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "nbits <= value.ilog2() <= 31, always fits in u8"
        )]
        (token, nbits as u8, bits)
    }

    /// Writes this config for an alphabet of size `1 << log_alpha_size`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] if `split_exponent > log_alpha_size` or writer fails.
    pub fn write(self, log_alpha_size: usize, bw: &mut BitWriter) -> Result<()> {
        let log_alpha_u32 = u32::try_from(log_alpha_size)
            .map_err(|_| EncodeError::InvalidEntropy("log_alpha_size overflow"))?;
        if self.split_exponent > log_alpha_u32 {
            return Err(EncodeError::InvalidEntropy(
                "split_exponent exceeds log_alpha_size",
            ));
        }
        if self.msb_in_token.saturating_add(self.lsb_in_token) > self.split_exponent {
            return Err(EncodeError::InvalidEntropy(
                "msb_in_token + lsb_in_token exceeds split_exponent",
            ));
        }
        bw.write_bits(
            u64::from(self.split_exponent),
            ceil_log2(log_alpha_size + 1),
        );
        if self.split_exponent != log_alpha_u32 {
            bw.write_bits(
                u64::from(self.msb_in_token),
                ceil_log2(self.split_exponent as usize + 1),
            );
            bw.write_bits(
                u64::from(self.lsb_in_token),
                ceil_log2((self.split_exponent - self.msb_in_token) as usize + 1),
            );
        }
        bw.check()
    }

    /// Ensures this config fits inside `1 << log_alpha_size` for `max_token`.
    #[must_use]
    pub fn fits_alphabet(self, max_token: u32, log_alpha_size: usize) -> bool {
        (self.split_exponent as usize) <= log_alpha_size
            && (max_token as usize) < (1usize << log_alpha_size)
    }
}

// ---------------------------------------------------------------------------
// Canonical Huffman coding
// ---------------------------------------------------------------------------

/// Reverses the low `len` bits of `value` for LSB-first bitstream emission.
const fn reverse_bits(mut value: u32, len: u8) -> u32 {
    let mut reversed = 0u32;
    let mut i = 0u8;
    while i < len {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
        i += 1;
    }
    reversed
}

/// Builds Kraft-complete length-limited canonical Huffman code lengths (`<= max_bits`)
/// using a min-heap (never `Vec::remove` scans).
///
/// # Errors
/// Returns [`EncodeError`] on overflow, empty/unrepresentable alphabet, or OOM.
pub fn build_huffman_lengths(freqs: &[u64], max_bits: usize) -> Result<Vec<u8>> {
    if freqs.is_empty() || max_bits == 0 || max_bits > HUFFMAN_MAX_BITS {
        return Err(EncodeError::InvalidEntropy("invalid Huffman parameters"));
    }
    let max_syms = 1usize << max_bits;
    let active: Vec<(usize, u64)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(sym, &f)| (f > 0).then_some((sym, f)))
        .collect();
    if active.is_empty() {
        let mut lengths = try_vec_filled(freqs.len(), 0u8, "huffman lengths")?;
        lengths[0] = 1;
        return Ok(lengths);
    }
    if active.len() > max_syms {
        return Err(EncodeError::InvalidEntropy(
            "too many active symbols for Huffman max_bits",
        ));
    }
    let mut lengths = try_vec_filled(freqs.len(), 0u8, "huffman lengths")?;
    if active.len() == 1 {
        lengths[active[0].0] = 1;
        return Ok(lengths);
    }

    // Standard min-heap Huffman tree represented by parent indices (no recursion).
    let n = active.len();
    let max_nodes = n.checked_mul(2).ok_or(EncodeError::SizeOverflow)?;
    let mut parent = try_vec_filled(max_nodes, usize::MAX, "huffman parents")?;
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    heap.try_reserve_exact(n)
        .map_err(|_| EncodeError::OutOfMemory("huffman heap"))?;
    for (idx, &(_, freq)) in active.iter().enumerate() {
        heap.push(Reverse((freq, idx)));
    }
    let mut next_node = n;
    while heap.len() > 1 {
        let Some(Reverse((fa, a))) = heap.pop() else {
            break;
        };
        let Some(Reverse((fb, b))) = heap.pop() else {
            break;
        };
        parent[a] = next_node;
        parent[b] = next_node;
        heap.push(Reverse((fa.saturating_add(fb), next_node)));
        next_node += 1;
    }

    // Clamp depths > max_bits, then solve exact length-limited optimal codes
    // via Package-Merge whenever clamping occurs so Kraft equality always holds.
    let mut overflow = false;
    for (idx, &(sym, _)) in active.iter().enumerate() {
        let mut depth = 0usize;
        let mut cur = idx;
        while parent[cur] != usize::MAX {
            depth += 1;
            cur = parent[cur];
        }
        if depth > max_bits {
            overflow = true;
            lengths[sym] = u8::try_from(max_bits)
                .map_err(|_| EncodeError::InvalidEntropy("max_bits overflow"))?;
        } else {
            lengths[sym] =
                u8::try_from(depth).map_err(|_| EncodeError::InvalidEntropy("depth overflow"))?;
        }
    }

    if overflow {
        let mut sorted = active;
        sorted.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let pm_lengths = package_merge_lengths(&sorted, max_bits)?;
        lengths.fill(0);
        for (&(sym, _), &len) in sorted.iter().zip(pm_lengths.iter()) {
            lengths[sym] = len;
        }
    }

    // Verify exact Kraft completeness before returning.
    let target = 1i64 << max_bits;
    let mut space = target;
    for &len in &lengths {
        if len != 0 {
            space -= 1i64 << (max_bits - len as usize);
        }
    }
    if space != 0 {
        return Err(EncodeError::InvalidEntropy(
            "Huffman table not Kraft-complete",
        ));
    }
    Ok(lengths)
}

/// Optimal length-limited prefix-code builder (Package-Merge algorithm).
/// `sorted` must be sorted ascending by frequency (`n >= 2`, `n <= 2^max_bits`).
fn package_merge_lengths(sorted: &[(usize, u64)], max_bits: usize) -> Result<Vec<u8>> {
    let n = sorted.len();
    let mut prev: Vec<(u64, Vec<usize>)> = Vec::new();
    for _level in 0..max_bits {
        // Merge original coins (singleton indices) with paired coins from prev.
        let mut merged: Vec<(u64, Vec<usize>)> = Vec::new();
        try_reserve_exact(&mut merged, n + prev.len() / 2, "package-merge level")?;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < n || j + 1 < prev.len() {
            let take_coin = if i >= n {
                false
            } else if j + 1 >= prev.len() {
                true
            } else {
                sorted[i].1 <= prev[j].0.saturating_add(prev[j + 1].0)
            };
            if take_coin {
                merged.push((sorted[i].1, vec![i]));
                i += 1;
            } else {
                let weight = prev[j].0.saturating_add(prev[j + 1].0);
                let mut indices = Vec::new();
                try_reserve_exact(
                    &mut indices,
                    prev[j].1.len() + prev[j + 1].1.len(),
                    "package-merge indices",
                )?;
                indices.extend_from_slice(&prev[j].1);
                indices.extend_from_slice(&prev[j + 1].1);
                merged.push((weight, indices));
                j += 2;
            }
        }
        prev = merged;
    }
    let need = 2 * n - 2;
    if prev.len() < need {
        return Err(EncodeError::InvalidEntropy("package-merge underflow"));
    }
    let mut lens = try_vec_filled(n, 0u8, "package-merge lengths")?;
    for (_, indices) in prev.into_iter().take(need) {
        for idx in indices {
            lens[idx] = lens[idx].saturating_add(1);
        }
    }
    Ok(lens)
}

/// Precomputed reversed canonical Huffman code table for fast LSB-first writes.
#[derive(Clone, Debug)]
pub struct HuffmanEncoder {
    codes: Vec<(u32, u8)>,
    single_symbol: Option<u32>,
}

impl HuffmanEncoder {
    /// Builds an encoder from Kraft-complete `code_lengths` (`<= 15`).
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid code lengths or OOM.
    pub fn from_lengths(code_lengths: &[u8]) -> Result<Self> {
        let nonzero = code_lengths.iter().filter(|&&l| l != 0).count();
        if nonzero == 0 {
            return Err(EncodeError::InvalidEntropy("empty Huffman table"));
        }
        if nonzero == 1 {
            let sole = u32::try_from(
                code_lengths
                    .iter()
                    .position(|&l| l != 0)
                    .ok_or(EncodeError::InvalidEntropy("empty Huffman table"))?,
            )
            .map_err(|_| EncodeError::InvalidEntropy("Huffman symbol overflow"))?;
            if code_lengths[sole as usize] as usize > HUFFMAN_MAX_BITS {
                return Err(EncodeError::InvalidEntropy("Huffman code length > 15"));
            }
            let codes = try_vec_filled(code_lengths.len(), (0u32, 0u8), "huffman codes")?;
            return Ok(Self {
                codes,
                single_symbol: Some(sole),
            });
        }
        // Kraft completeness: lengths must exactly fill the code space.
        {
            let mut space: i64 = 1 << HUFFMAN_MAX_BITS;
            for &len in code_lengths {
                if len as usize > HUFFMAN_MAX_BITS {
                    return Err(EncodeError::InvalidEntropy("Huffman code length > 15"));
                }
                if len != 0 {
                    space -= 1i64 << (HUFFMAN_MAX_BITS - len as usize);
                    if space < 0 {
                        return Err(EncodeError::InvalidEntropy(
                            "Huffman lengths oversubscribed",
                        ));
                    }
                }
            }
            if space != 0 {
                return Err(EncodeError::InvalidEntropy("Huffman lengths incomplete"));
            }
        }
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
        let mut codes = try_vec_filled(code_lengths.len(), (0u32, 0u8), "huffman codes")?;
        for (sym, &len) in code_lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let assigned = next_code[len as usize];
            next_code[len as usize] += 1;
            codes[sym] = (reverse_bits(assigned, len), len);
        }
        Ok(Self {
            codes,
            single_symbol: None,
        })
    }

    /// Writes `symbol` to `bw` (0 bits for single-symbol tables).
    ///
    /// # Errors
    /// Returns [`EncodeError`] if `symbol` has zero code length or is out of range.
    pub fn encode(&self, symbol: u32, bw: &mut BitWriter) -> Result<()> {
        if let Some(sole) = self.single_symbol {
            if symbol == sole {
                return Ok(());
            }
            return Err(EncodeError::InvalidEntropy(
                "Huffman symbol not in single-symbol table",
            ));
        }
        let &(bits, len) = self
            .codes
            .get(symbol as usize)
            .ok_or(EncodeError::InvalidEntropy("Huffman symbol out of range"))?;
        if len == 0 {
            return Err(EncodeError::InvalidEntropy("Huffman symbol unassigned"));
        }
        bw.write_bits(u64::from(bits), len as usize);
        Ok(())
    }
}

fn write_varint16(value: u16, bw: &mut BitWriter) {
    if value == 0 {
        bw.write_bool(false);
    } else if value == 1 {
        bw.write_bool(true);
        bw.write_bits(0, 4);
    } else {
        bw.write_bool(true);
        let nbits = value.ilog2();
        bw.write_bits(u64::from(nbits), 4);
        bw.write_bits(u64::from(value - (1u16 << nbits)), nbits as usize);
    }
}

/// Writes the Huffman alphabet size (`al_size - 1`) and table definition,
/// returning the encoder matching the exact emitted bit pattern.
///
/// # Errors
/// Returns [`EncodeError`] if `freqs` cannot form a valid table or writer fails.
pub fn write_huffman_histogram(freqs: &[u64], bw: &mut BitWriter) -> Result<HuffmanEncoder> {
    write_huffman_alphabet_size(freqs, bw)?;
    let encoder = write_huffman_table_for_freqs(freqs, bw)?;
    bw.check()?;
    Ok(encoder)
}

/// Writes only the Huffman alphabet-size prefix (`al_size - 1`).
///
/// Multi-cluster writers must emit every alphabet size before any table
/// (decoder `HuffmanCodes::decode` reads sizes first, then tables).
pub(crate) fn write_huffman_alphabet_size(freqs: &[u64], bw: &mut BitWriter) -> Result<()> {
    let al_size = freqs.len();
    if al_size == 0 || al_size > (1 << HUFFMAN_MAX_BITS) {
        return Err(EncodeError::InvalidEntropy("Huffman alphabet size"));
    }
    let al_u16 = u16::try_from(al_size - 1)
        .map_err(|_| EncodeError::InvalidEntropy("Huffman alphabet size overflow"))?;
    write_varint16(al_u16, bw);
    Ok(())
}

fn write_huffman_table_for_freqs(freqs: &[u64], bw: &mut BitWriter) -> Result<HuffmanEncoder> {
    let al_size = freqs.len();
    if al_size == 1 {
        return HuffmanEncoder::from_lengths(&[1]);
    }
    let mut active: Vec<(u32, u64)> = Vec::new();
    for (sym, &freq) in freqs.iter().enumerate() {
        if freq > 0 {
            let s = u32::try_from(sym)
                .map_err(|_| EncodeError::InvalidEntropy("Huffman symbol overflow"))?;
            active.push((s, freq));
        }
    }
    if active.is_empty() {
        active.push((0, 1));
    }
    if active.len() <= 4 {
        return write_simple_huffman(al_size, &active, bw);
    }
    let lengths = build_huffman_lengths(freqs, HUFFMAN_MAX_BITS)?;
    write_complex_huffman(&lengths, bw)?;
    HuffmanEncoder::from_lengths(&lengths)
}

fn write_simple_huffman(
    al_size: usize,
    active: &[(u32, u64)],
    bw: &mut BitWriter,
) -> Result<HuffmanEncoder> {
    let max_bits = ceil_log2(al_size);
    bw.write_bits(1, 2); // simple code marker
    bw.write_bits((active.len() - 1) as u64, 2);
    let mut sorted: Vec<(u32, u64)> = active.to_vec();
    sorted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut lengths = try_vec_filled(al_size, 0u8, "simple huffman lengths")?;
    let mut symbols = [0u32; 4];
    let mut special_4 = false;
    match sorted.len() {
        1 => {
            symbols[0] = sorted[0].0;
            lengths[symbols[0] as usize] = 1;
        }
        2 => {
            let mut s = [sorted[0].0, sorted[1].0];
            s.sort_unstable();
            symbols[0] = s[0];
            symbols[1] = s[1];
            lengths[s[0] as usize] = 1;
            lengths[s[1] as usize] = 1;
        }
        3 => {
            symbols[0] = sorted[0].0;
            let mut rest = [sorted[1].0, sorted[2].0];
            rest.sort_unstable();
            symbols[1] = rest[0];
            symbols[2] = rest[1];
            lengths[symbols[0] as usize] = 1;
            lengths[rest[0] as usize] = 2;
            lengths[rest[1] as usize] = 2;
        }
        4 => {
            // Use (1, 2, 3, 3) when the heaviest symbol dominates.
            let total: u128 = sorted.iter().map(|&(_, f)| u128::from(f)).sum();
            if u128::from(sorted[0].1) * 2 > total {
                special_4 = true;
                symbols[0] = sorted[0].0;
                symbols[1] = sorted[1].0;
                let mut rest = [sorted[2].0, sorted[3].0];
                rest.sort_unstable();
                symbols[2] = rest[0];
                symbols[3] = rest[1];
                lengths[symbols[0] as usize] = 1;
                lengths[symbols[1] as usize] = 2;
                lengths[rest[0] as usize] = 3;
                lengths[rest[1] as usize] = 3;
            } else {
                let mut s = [sorted[0].0, sorted[1].0, sorted[2].0, sorted[3].0];
                s.sort_unstable();
                symbols = s;
                for sym in s {
                    lengths[sym as usize] = 2;
                }
            }
        }
        _ => return Err(EncodeError::InvalidEntropy("simple huffman count")),
    }
    for &sym in symbols.iter().take(sorted.len()) {
        bw.write_bits(u64::from(sym), max_bits);
    }
    if sorted.len() == 4 {
        bw.write_bool(special_4);
    }
    HuffmanEncoder::from_lengths(&lengths)
}

const CODE_LENGTH_CODE_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const STATIC_CL_CODES: [(u64, usize); 6] = [
    (0b00, 2),   // 0
    (0b0111, 4), // 1
    (0b011, 3),  // 2
    (0b10, 2),   // 3
    (0b01, 2),   // 4
    (0b1111, 4), // 5
];

fn write_complex_huffman(lengths: &[u8], bw: &mut BitWriter) -> Result<()> {
    // Emit literal lengths (0..=15) and zero-runs (code 17) to keep code-length
    // tables compact without risking repeat-state mismatches.
    let mut seq: Vec<(u8, u8, u64)> = Vec::new();
    let mut i = 0usize;
    let mut space: i64 = 1 << HUFFMAN_MAX_BITS;
    let mut cl_freqs = [0u64; 18];
    while i < lengths.len() && space > 0 {
        let len = lengths[i];
        if len == 0 {
            let mut run = 1usize;
            while i + run < lengths.len() && lengths[i + run] == 0 {
                run += 1;
            }
            if run >= 3 {
                // One code-17 chunk (3..=10 zeros) followed by literal zeros.
                // Consecutive code-17 symbols would be expanded cumulatively
                // by the decoder repeat state machine (`repeat = ((repeat - 2) << 3) + extra + 3`),
                // while a literal code resets `repeat = 0`.
                let take = run.min(10);
                seq.push((17, 3, (take - 3) as u64));
                cl_freqs[17] += 1;
                for _ in take..run {
                    seq.push((0, 0, 0));
                    cl_freqs[0] += 1;
                }
                i += run;
                continue;
            }
        }
        seq.push((len, 0, 0));
        cl_freqs[len as usize] += 1;
        if len != 0 {
            space -= 1i64 << (HUFFMAN_MAX_BITS - len as usize);
        }
        i += 1;
    }

    let cl_lengths = build_huffman_lengths(&cl_freqs, 5)?;
    let cl_enc = HuffmanEncoder::from_lengths(&cl_lengths)?;

    bw.write_bits(0, 2); // skip = 0 (general Huffman table)
    let mut cl_space: i32 = 32;
    let mut num_cl_nonzero = 0usize;
    for &ord in &CODE_LENGTH_CODE_ORDER {
        if cl_space <= 0 {
            break;
        }
        let v = cl_lengths[ord];
        let (bits, nbits) = STATIC_CL_CODES[v as usize];
        bw.write_bits(bits, nbits);
        if v != 0 {
            cl_space -= 32 >> v;
            num_cl_nonzero += 1;
        }
    }
    if num_cl_nonzero != 1 && cl_space != 0 {
        return Err(EncodeError::InvalidEntropy("code-length table incomplete"));
    }
    for (sym, extra_bits, extra_val) in seq {
        cl_enc.encode(u32::from(sym), bw)?;
        bw.write_bits(extra_val, extra_bits as usize);
    }
    bw.check()
}

// ---------------------------------------------------------------------------
// ANS coding
// ---------------------------------------------------------------------------

const RLE_MARKER_SYM: u16 = 13;

/// Writes the ANS small unsigned integer (`0..=255`).
fn ans_write_u8(val: u8, bw: &mut BitWriter) {
    if val == 0 {
        bw.write_bool(false);
    } else {
        bw.write_bool(true);
        let n = val.ilog2();
        bw.write_bits(u64::from(n), 3);
        bw.write_bits(u64::from(val - (1u8 << n)), n as usize);
    }
}

/// Exact inverse of the spec 7-bit ANS prefix table (`ans_read_prefix`).
const ANS_DIST_PREFIX: [(u64, usize); 14] = [
    (0b001_0001, 5), // 0
    (0b1011, 4),     // 1
    (0b1111, 4),     // 2
    (0b0011, 4),     // 3
    (0b1001, 4),     // 4
    (0b0111, 4),     // 5
    (0b100, 3),      // 6
    (0b010, 3),      // 7
    (0b101, 3),      // 8
    (0b110, 3),      // 9
    (0b000, 3),      // 10
    (0b010_0001, 6), // 11
    (0b000_0001, 7), // 12
    (0b100_0001, 7), // 13 (RLE marker)
];

/// Normalizes `freqs` into counts summing to `ANS_TAB_SIZE` (`4096`), giving
/// every active symbol count `>= 1`.
///
/// # Errors
/// Returns [`EncodeError`] if `freqs` is empty, exceeds `256` entries, or has
/// more than `4096` active symbols.
pub fn normalize_ans_counts(freqs: &[u64]) -> Result<Vec<u16>> {
    if freqs.is_empty() || freqs.len() > 256 {
        return Err(EncodeError::InvalidEntropy(
            "ANS alphabet size out of range",
        ));
    }
    let active_count = freqs.iter().filter(|&&f| f > 0).count();
    let mut dist = try_vec_filled(freqs.len(), 0u16, "ANS dist")?;
    if active_count == 0 {
        dist[0] = ANS_TAB_SIZE;
        return Ok(dist);
    }
    if active_count == 1 {
        if let Some((pos, _)) = freqs.iter().enumerate().find(|&(_, &f)| f > 0) {
            dist[pos] = ANS_TAB_SIZE;
        }
        return Ok(dist);
    }
    let total: u128 = freqs.iter().map(|&f| u128::from(f)).sum();
    let target = u128::from(ANS_TAB_SIZE);
    let mut assigned = 0u32;
    let mut best_idx = 0usize;
    let mut best_count = 0u16;
    for (i, &f) in freqs.iter().enumerate() {
        if f == 0 {
            continue;
        }
        let scaled = (u128::from(f) * target + total / 2) / total;
        let clamped = scaled.clamp(1, u128::from(ANS_TAB_SIZE - 1));
        #[allow(
            clippy::cast_possible_truncation,
            reason = "clamped strictly into 1..=4095"
        )]
        let c = clamped as u16;
        dist[i] = c;
        assigned += u32::from(c);
        if c >= best_count {
            best_count = c;
            best_idx = i;
        }
    }
    // Adjust largest bucket(s) so sum == ANS_TAB_SIZE while keeping every active >= 1.
    while assigned > u32::from(ANS_TAB_SIZE) {
        let mut max_i = best_idx;
        let mut max_v = dist[max_i];
        for (i, &v) in dist.iter().enumerate() {
            if v > max_v {
                max_v = v;
                max_i = i;
            }
        }
        if max_v <= 1 {
            return Err(EncodeError::InvalidEntropy("cannot normalize ANS counts"));
        }
        let drop = (assigned - u32::from(ANS_TAB_SIZE)).min(u32::from(max_v - 1));
        #[allow(clippy::cast_possible_truncation, reason = "drop <= max_v - 1 < 4096")]
        let drop_u16 = drop as u16;
        dist[max_i] -= drop_u16;
        assigned -= drop;
    }
    if assigned < u32::from(ANS_TAB_SIZE) {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "deficit <= ANS_TAB_SIZE == 4096"
        )]
        let add = (u32::from(ANS_TAB_SIZE) - assigned) as u16;
        dist[best_idx] += add;
    }
    Ok(dist)
}

/// Writes one normalized ANS histogram (`dist.len() <= 1 << log_alpha_size`).
///
/// # Errors
/// Returns [`EncodeError`] on invalid histogram invariants or writer failure.
pub fn write_ans_histogram(dist: &[u16], bw: &mut BitWriter) -> Result<()> {
    if dist.len() > 256 {
        return Err(EncodeError::InvalidEntropy("ANS alphabet size > 256"));
    }
    let active: Vec<(usize, u16)> = dist
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d > 0).then_some((i, d)))
        .collect();
    let sum: u32 = dist.iter().map(|&d| u32::from(d)).sum();
    if sum != u32::from(ANS_TAB_SIZE) || active.is_empty() {
        return Err(EncodeError::InvalidEntropy("ANS histogram sum != 4096"));
    }
    if active.len() == 1 {
        let sym = u8::try_from(active[0].0)
            .map_err(|_| EncodeError::InvalidEntropy("ANS symbol > 255"))?;
        bw.write_bool(true);
        bw.write_bool(false);
        ans_write_u8(sym, bw);
        return bw.check();
    }
    if active.len() == 2 {
        let v0 = u8::try_from(active[0].0)
            .map_err(|_| EncodeError::InvalidEntropy("ANS symbol > 255"))?;
        let v1 = u8::try_from(active[1].0)
            .map_err(|_| EncodeError::InvalidEntropy("ANS symbol > 255"))?;
        bw.write_bool(true);
        bw.write_bool(true);
        ans_write_u8(v0, bw);
        ans_write_u8(v1, bw);
        bw.write_bits(u64::from(active[0].1), ANS_LOG_TAB_SIZE);
        return bw.check();
    }
    // General exact distribution with shift = 12 (zero quantization error).
    let last_nonzero = active[active.len() - 1].0;
    let alphabet_size = (last_nonzero + 1).max(3).min(dist.len());
    let alpha_u8 = u8::try_from(alphabet_size - 3)
        .map_err(|_| EncodeError::InvalidEntropy("ANS alphabet size > 256"))?;
    bw.write_bool(false);
    bw.write_bool(false);
    // Encode shift = 12: three 1-bits (len = 3), then 12 - 7 = 5 in 3 bits.
    bw.write_bits(0b111, 3);
    bw.write_bits(5, 3);
    ans_write_u8(alpha_u8, bw);

    let mut omit_pos = 0usize;
    let mut omit_log = 0u16;
    for (i, &d) in dist.iter().enumerate().take(alphabet_size) {
        let log = if d == 0 {
            0
        } else {
            u16::try_from(d.ilog2() + 1)
                .map_err(|_| EncodeError::InvalidEntropy("ANS log overflow"))?
        };
        if i == 0 || log > omit_log {
            omit_log = log;
            omit_pos = i;
        }
        let (bits, nbits) = ANS_DIST_PREFIX[log as usize];
        bw.write_bits(bits, nbits);
    }
    let _ = RLE_MARKER_SYM;
    for (i, &d) in dist.iter().enumerate().take(alphabet_size) {
        if i == omit_pos || d <= 1 {
            continue;
        }
        let zeros = d.ilog2();
        bw.write_bits(u64::from(d - (1u16 << zeros)), zeros as usize);
    }
    bw.check()
}

#[derive(Clone, Copy)]
struct AliasWork {
    dist: u16,
    alias_symbol: u16,
    alias_offset: u16,
    alias_cutoff: u16,
}

/// Exact inverse lookup table mapping `(symbol, remainder)` to the 12-bit ANS
/// slot index produced by the spec alias construction.
#[derive(Clone, Debug)]
pub struct AnsEncoderTable {
    dist: Vec<u16>,
    cum_start: Vec<u16>,
    inv_slot: Vec<u16>,
}

impl AnsEncoderTable {
    /// Builds the inverse alias table for normalized `dist` and `log_alpha_size`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid parameters or OOM.
    pub fn build(dist: &[u16], log_alpha_size: usize) -> Result<Self> {
        if !(5..=8).contains(&log_alpha_size) {
            return Err(EncodeError::InvalidEntropy(
                "ANS log_alpha_size not in 5..=8",
            ));
        }
        let table_size = 1usize << log_alpha_size;
        if dist.len() > table_size {
            return Err(EncodeError::InvalidEntropy("ANS dist exceeds table size"));
        }
        let log_bucket_size = ANS_LOG_TAB_SIZE - log_alpha_size;
        let bucket_size = 1u16 << log_bucket_size;

        let mut padded = try_vec_filled(table_size, 0u16, "ANS padded dist")?;
        padded[..dist.len()].copy_from_slice(dist);

        // Build cumulative offsets for each symbol's logical positions 0..dist[s].
        let mut cum_start = try_vec_filled(table_size, 0u16, "ANS cum_start")?;
        let mut cursor = 0u32;
        for (s, &d) in padded.iter().enumerate() {
            cum_start[s] = u16::try_from(cursor)
                .map_err(|_| EncodeError::InvalidEntropy("ANS sum overflow"))?;
            cursor += u32::from(d);
        }
        if cursor != u32::from(ANS_TAB_SIZE) {
            return Err(EncodeError::InvalidEntropy("ANS dist sum != 4096"));
        }

        let mut inv_slot = try_vec_filled(ANS_TAB_SIZE as usize, 0u16, "ANS inv_slot")?;
        if let Some(single_sym) = padded.iter().position(|&d| d == ANS_TAB_SIZE) {
            for (pos, slot) in inv_slot.iter_mut().enumerate() {
                *slot = u16::try_from(pos)
                    .map_err(|_| EncodeError::InvalidEntropy("ANS slot overflow"))?;
            }
            let _ = single_sym;
            return Ok(Self {
                dist: padded,
                cum_start,
                inv_slot,
            });
        }

        // Mirror spec Vose alias construction exactly so every 12-bit slot `idx`
        // maps to a unique `(symbol, offset)` pair.
        let mut work = Vec::new();
        try_reserve_exact(&mut work, table_size, "ANS alias work")?;
        for (i, &d) in padded.iter().enumerate() {
            work.push(AliasWork {
                dist: d,
                alias_symbol: u16::try_from(i)
                    .map_err(|_| EncodeError::InvalidEntropy("ANS idx overflow"))?,
                alias_offset: 0,
                alias_cutoff: d,
            });
        }
        let mut underfull: Vec<usize> = Vec::new();
        let mut overfull: Vec<usize> = Vec::new();
        try_reserve_exact(&mut underfull, table_size, "ANS underfull")?;
        try_reserve_exact(&mut overfull, table_size, "ANS overfull")?;
        for (idx, w) in work.iter().enumerate() {
            match w.dist.cmp(&bucket_size) {
                std::cmp::Ordering::Less => underfull.push(idx),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => overfull.push(idx),
            }
        }
        while let (Some(o), Some(u)) = (overfull.last().copied(), underfull.last().copied()) {
            overfull.pop();
            underfull.pop();
            let by = bucket_size - work[u].alias_cutoff;
            work[o].alias_cutoff -= by;
            work[u].alias_symbol = u16::try_from(o)
                .map_err(|_| EncodeError::InvalidEntropy("ANS alias symbol overflow"))?;
            work[u].alias_offset = work[o].alias_cutoff;
            match work[o].alias_cutoff.cmp(&bucket_size) {
                std::cmp::Ordering::Less => underfull.push(o),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => overfull.push(o),
            }
        }
        if !overfull.is_empty() || !underfull.is_empty() {
            return Err(EncodeError::InvalidEntropy("ANS alias balancing failed"));
        }
        for (i, w) in work.iter().enumerate() {
            let alias_off = if w.alias_cutoff == bucket_size {
                0
            } else {
                w.alias_offset - w.alias_cutoff
            };
            for pos in 0..bucket_size {
                let idx = (i << log_bucket_size) | pos as usize;
                let (sym, off) = if pos >= w.alias_cutoff && w.alias_cutoff != bucket_size {
                    (w.alias_symbol as usize, alias_off + pos)
                } else {
                    (i, pos)
                };
                let target = cum_start[sym] as usize + off as usize;
                inv_slot[target] = u16::try_from(idx)
                    .map_err(|_| EncodeError::InvalidEntropy("ANS idx overflow"))?;
            }
        }
        Ok(Self {
            dist: padded,
            cum_start,
            inv_slot,
        })
    }

    fn encode_symbol(
        &self,
        symbol: usize,
        state: &mut u32,
        chunks: &mut Vec<(u32, u8)>,
    ) -> Result<()> {
        let &d = self
            .dist
            .get(symbol)
            .ok_or(EncodeError::InvalidEntropy("ANS symbol out of range"))?;
        if d == 0 {
            return Err(EncodeError::InvalidEntropy(
                "ANS symbol has zero probability",
            ));
        }
        let d_u32 = u32::from(d);
        // Use u64 so d == 4096 (single symbol) gives 1 << 32 without overflowing u32.
        let max_state = u64::from(d_u32) << (32 - ANS_LOG_TAB_SIZE);
        if u64::from(*state) >= max_state {
            chunks.push((*state & 0xffff, 16));
            *state >>= 16;
        }
        let q = *state / d_u32;
        let rem = *state % d_u32;
        let idx = self.inv_slot[self.cum_start[symbol] as usize + rem as usize];
        *state = (q << ANS_LOG_TAB_SIZE) | u32::from(idx);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Context maps & combined stream writer
// ---------------------------------------------------------------------------

/// Writes a context map mapping `0..num_contexts` to contiguous clusters
/// `0..num_clusters`, returning `num_clusters`.
///
/// # Errors
/// Returns [`EncodeError`] on empty maps, non-contiguous clusters, or writer failure.
/// Validates non-emptiness and cluster contiguity without touching a writer.
pub(crate) fn validate_context_map(ctx_map: &[u8]) -> Result<usize> {
    if ctx_map.is_empty() {
        return Err(EncodeError::InvalidEntropy("empty context map"));
    }
    let max_cluster = ctx_map.iter().copied().max().unwrap_or(0);
    let mut seen = [false; 256];
    for &c in ctx_map {
        seen[c as usize] = true;
    }
    let distinct = seen.iter().filter(|&&s| s).count();
    if distinct != usize::from(max_cluster) + 1 {
        return Err(EncodeError::InvalidEntropy("context map has cluster holes"));
    }
    Ok(distinct)
}

/// Writes a context map mapping `0..num_contexts` to contiguous clusters
/// `0..num_clusters`, returning `num_clusters`.
///
/// # Errors
/// Returns [`EncodeError`] on empty maps, non-contiguous clusters, or writer failure.
pub fn write_context_map(ctx_map: &[u8], bw: &mut BitWriter) -> Result<usize> {
    let distinct = validate_context_map(ctx_map)?;
    let max_cluster = ctx_map.iter().copied().max().unwrap_or(0);
    if ctx_map.len() == 1 {
        return Ok(1);
    }
    if max_cluster <= 7 {
        let bits_per_entry = if max_cluster == 0 {
            0
        } else {
            ceil_log2(usize::from(max_cluster) + 1)
        };
        bw.write_bool(true); // is_simple
        bw.write_bits(bits_per_entry as u64, 2);
        if bits_per_entry > 0 {
            for &c in ctx_map {
                bw.write_bits(u64::from(c), bits_per_entry);
            }
        }
        bw.check()?;
        return Ok(distinct);
    }
    // Non-simple context map (up to 256 clusters): no MTF, single Huffman cluster.
    bw.write_bool(false); // is_simple = false
    bw.write_bool(false); // use_mtf = false
    let mut tokens: Vec<Token> = Vec::new();
    try_reserve_exact(&mut tokens, ctx_map.len(), "context map tokens")?;
    for &c in ctx_map {
        tokens.push(Token {
            context: 0,
            value: u32::from(c),
        });
    }
    let cfg = HybridUintConfig::new(4, 2, 0)?;
    encode_tokens_huffman(&tokens, 1, &[0], &[cfg], bw)?;
    Ok(distinct)
}

/// One symbol emitted into an entropy-coded token stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub context: u16,
    pub value: u32,
}

/// Prepared canonical Huffman histogram tables ready to emit one or more
/// symbol streams sharing the same header (for example a Modular global tree).
#[derive(Clone, Debug)]
pub struct PreparedHuffman {
    ctx_map: Vec<u8>,
    uint_configs: Vec<HybridUintConfig>,
    encoders: Vec<HuffmanEncoder>,
}

impl PreparedHuffman {
    /// Builds Huffman histograms from `tokens` and writes the histogram header
    /// (`lz77 = false`, context map, `use_prefix_code = true`, uint configs, and
    /// Huffman tables) to `bw`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid context maps, overflow, OOM, or writer failure.
    pub fn write_header(
        tokens: &[Token],
        num_contexts: usize,
        ctx_map: &[u8],
        uint_configs: &[HybridUintConfig],
        bw: &mut BitWriter,
    ) -> Result<Self> {
        Self::write_header_multi(&[tokens], num_contexts, ctx_map, uint_configs, bw)
    }

    /// Like [`Self::write_header`], but histograms every token slice without
    /// materialising a concatenated copy.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid context maps, overflow, OOM, or writer failure.
    pub fn write_header_multi(
        token_slices: &[&[Token]],
        num_contexts: usize,
        ctx_map: &[u8],
        uint_configs: &[HybridUintConfig],
        bw: &mut BitWriter,
    ) -> Result<Self> {
        if ctx_map.len() != num_contexts {
            return Err(EncodeError::InvalidEntropy("context map length mismatch"));
        }
        // Validate everything before the first write so errors never leave a
        // partially emitted header in `bw`.
        let num_clusters = validate_context_map(ctx_map)?;
        if uint_configs.len() != num_clusters {
            return Err(EncodeError::InvalidEntropy("uint config count mismatch"));
        }
        for &cfg in uint_configs {
            cfg.validate()?;
        }
        let mut max_token = try_vec_filled(num_clusters, 0u32, "huffman max token")?;
        for &tok in token_slices.iter().flat_map(|tokens| tokens.iter()) {
            let cluster = *ctx_map
                .get(tok.context as usize)
                .ok_or(EncodeError::InvalidEntropy("token context out of range"))?
                as usize;
            let (sym, _, _) = uint_configs[cluster].encode(tok.value);
            if sym >= (1 << HUFFMAN_MAX_BITS) {
                return Err(EncodeError::InvalidEntropy("Huffman token exceeds 2^15"));
            }
            max_token[cluster] = max_token[cluster].max(sym);
        }
        bw.write_bool(false); // lz77 disabled
        let written_clusters = write_context_map(ctx_map, bw)?;
        if written_clusters != num_clusters {
            return Err(EncodeError::InvalidEntropy("context map cluster mismatch"));
        }
        bw.write_bool(true); // use_prefix_code = Huffman
        for &cfg in uint_configs {
            cfg.write(HUFFMAN_MAX_BITS, bw)?;
        }
        // Single pass over tokens filling every cluster's frequency table.
        let mut all_freqs: Vec<Vec<u64>> = Vec::new();
        try_reserve_exact(&mut all_freqs, num_clusters, "huffman freqs")?;
        for &max_tok in &max_token {
            all_freqs.push(try_vec_filled(max_tok as usize + 1, 0u64, "huffman freqs")?);
        }
        for &tok in token_slices.iter().flat_map(|tokens| tokens.iter()) {
            let c = ctx_map[tok.context as usize] as usize;
            let (sym, _, _) = uint_configs[c].encode(tok.value);
            all_freqs[c][sym as usize] += 1;
        }
        // Decoder reads every alphabet size first, then every table.
        for freqs in &all_freqs {
            write_huffman_alphabet_size(freqs, bw)?;
        }
        let mut encoders: Vec<HuffmanEncoder> = Vec::new();
        try_reserve_exact(&mut encoders, num_clusters, "huffman encoders")?;
        for freqs in &all_freqs {
            let encoder = write_huffman_table_for_freqs(freqs, bw)?;
            bw.check()?;
            encoders.push(encoder);
        }
        bw.check()?;
        Ok(Self {
            ctx_map: try_clone_slice(ctx_map, "prepared ctx_map")?,
            uint_configs: try_clone_slice(uint_configs, "prepared uint_configs")?,
            encoders,
        })
    }

    /// Encodes `tokens` into `bw` using the previously written histogram header.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on out-of-range context/symbol or writer failure.
    pub fn write_tokens(&self, tokens: &[Token], bw: &mut BitWriter) -> Result<()> {
        for &tok in tokens {
            let cluster = *self
                .ctx_map
                .get(tok.context as usize)
                .ok_or(EncodeError::InvalidEntropy("token context out of range"))?
                as usize;
            let (sym, nbits, extra) = self.uint_configs[cluster].encode(tok.value);
            self.encoders[cluster].encode(sym, bw)?;
            bw.write_bits(u64::from(extra), nbits as usize);
        }
        bw.check()
    }
}

/// Prepared rANS histogram tables ready to emit one or more symbol streams
/// sharing the same header (for example a Modular global tree).
#[derive(Clone, Debug)]
pub struct PreparedAns {
    ctx_map: Vec<u8>,
    uint_configs: Vec<HybridUintConfig>,
    tables: Vec<AnsEncoderTable>,
}

impl PreparedAns {
    /// Builds ANS histograms from `tokens` and writes the histogram header to `bw`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] if any token exceeds 255, context map is invalid,
    /// or allocation/writer limits are exceeded.
    pub fn write_header(
        tokens: &[Token],
        num_contexts: usize,
        ctx_map: &[u8],
        uint_configs: &[HybridUintConfig],
        bw: &mut BitWriter,
    ) -> Result<Self> {
        Self::write_header_multi(&[tokens], num_contexts, ctx_map, uint_configs, bw)
    }

    /// Like [`Self::write_header`], but histograms every token slice without
    /// materialising a concatenated copy.
    ///
    /// # Errors
    /// Returns [`EncodeError`] if any token exceeds 255, context map is invalid,
    /// or allocation/writer limits are exceeded.
    pub fn write_header_multi(
        token_slices: &[&[Token]],
        num_contexts: usize,
        ctx_map: &[u8],
        uint_configs: &[HybridUintConfig],
        bw: &mut BitWriter,
    ) -> Result<Self> {
        if ctx_map.len() != num_contexts {
            return Err(EncodeError::InvalidEntropy("context map length mismatch"));
        }
        let num_clusters = validate_context_map(ctx_map)?;
        if uint_configs.len() != num_clusters {
            return Err(EncodeError::InvalidEntropy("uint config count mismatch"));
        }
        for &cfg in uint_configs {
            cfg.validate()?;
        }
        let mut max_sym = 0u32;
        for &tok in token_slices.iter().flat_map(|tokens| tokens.iter()) {
            let cluster = *ctx_map
                .get(tok.context as usize)
                .ok_or(EncodeError::InvalidEntropy("token context out of range"))?
                as usize;
            let (sym, _, _) = uint_configs[cluster].encode(tok.value);
            if sym > 255 {
                return Err(EncodeError::InvalidEntropy("ANS token exceeds 255"));
            }
            max_sym = max_sym.max(sym);
        }
        // Alphabet must also cover every config's split exponent (tokens for
        // values >= 2^split reach that token), not just observed symbols.
        let split_requirement = uint_configs
            .iter()
            .map(|c| c.split_exponent as usize)
            .max()
            .unwrap_or(0);
        let required_log_alpha = ceil_log2(max_sym as usize + 1)
            .max(split_requirement)
            .max(5);
        if required_log_alpha > 8 {
            return Err(EncodeError::InvalidEntropy(
                "uint config requires ANS log_alpha_size > 8",
            ));
        }
        let log_alpha_size = required_log_alpha.clamp(5, 8);
        // Pre-validate uint configs against the alphabet before any write.
        let log_alpha_u32 = u32::try_from(log_alpha_size)
            .map_err(|_| EncodeError::InvalidEntropy("log_alpha_size overflow"))?;
        for &cfg in uint_configs {
            if cfg.split_exponent > log_alpha_u32
                || cfg.msb_in_token.saturating_add(cfg.lsb_in_token) > cfg.split_exponent
            {
                return Err(EncodeError::InvalidEntropy(
                    "uint config exceeds log_alpha_size",
                ));
            }
        }
        bw.write_bool(false); // lz77 disabled
        let written_clusters = write_context_map(ctx_map, bw)?;
        if written_clusters != num_clusters {
            return Err(EncodeError::InvalidEntropy("context map cluster mismatch"));
        }
        bw.write_bool(false); // use_prefix_code = ANS
        bw.write_bits((log_alpha_size - 5) as u64, 2);
        for &cfg in uint_configs {
            cfg.write(log_alpha_size, bw)?;
        }
        // Single pass over tokens filling every cluster's frequency table.
        let mut all_freqs: Vec<Vec<u64>> = Vec::new();
        try_reserve_exact(&mut all_freqs, num_clusters, "ANS freqs")?;
        for _ in 0..num_clusters {
            all_freqs.push(try_vec_filled(max_sym as usize + 1, 0u64, "ANS freqs")?);
        }
        for &tok in token_slices.iter().flat_map(|tokens| tokens.iter()) {
            let c = ctx_map[tok.context as usize] as usize;
            let (sym, _, _) = uint_configs[c].encode(tok.value);
            all_freqs[c][sym as usize] += 1;
        }
        let mut tables: Vec<AnsEncoderTable> = Vec::new();
        try_reserve_exact(&mut tables, num_clusters, "ANS tables")?;
        for freqs in &all_freqs {
            let dist = normalize_ans_counts(freqs)?;
            write_ans_histogram(&dist, bw)?;
            tables.push(AnsEncoderTable::build(&dist, log_alpha_size)?);
        }
        bw.check()?;
        Ok(Self {
            ctx_map: try_clone_slice(ctx_map, "prepared ctx_map")?,
            uint_configs: try_clone_slice(uint_configs, "prepared uint_configs")?,
            tables,
        })
    }

    /// Encodes `tokens` in reverse order from [`ANS_CHECKSUM`] and writes the
    /// final 32-bit state followed by forward refill/extra-bit chunks.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on out-of-range context/symbol, OOM, or writer failure.
    pub fn write_tokens(&self, tokens: &[Token], bw: &mut BitWriter) -> Result<()> {
        let mut chunks: Vec<(u32, u8)> = Vec::new();
        let extra_est = tokens
            .len()
            .checked_mul(2)
            .ok_or(EncodeError::SizeOverflow)?;
        try_reserve_exact(&mut chunks, extra_est, "ANS chunks")?;
        let mut state = ANS_CHECKSUM;
        for &tok in tokens.iter().rev() {
            let cluster = *self
                .ctx_map
                .get(tok.context as usize)
                .ok_or(EncodeError::InvalidEntropy("token context out of range"))?
                as usize;
            let (sym, nbits, extra) = self.uint_configs[cluster].encode(tok.value);
            if nbits > 0 {
                chunks.push((extra, nbits));
            }
            self.tables[cluster].encode_symbol(sym as usize, &mut state, &mut chunks)?;
        }
        bw.write_bits(u64::from(state), 32);
        for &(bits, nbits) in chunks.iter().rev() {
            bw.write_bits(u64::from(bits), nbits as usize);
        }
        bw.check()
    }
}

/// Encodes `tokens` using canonical Huffman codes (LZ77 disabled).
///
/// # Errors
/// Returns [`EncodeError`] on invalid context maps, overflow, OOM, or writer failure.
pub fn encode_tokens_huffman(
    tokens: &[Token],
    num_contexts: usize,
    ctx_map: &[u8],
    uint_configs: &[HybridUintConfig],
    bw: &mut BitWriter,
) -> Result<()> {
    let prepared = PreparedHuffman::write_header(tokens, num_contexts, ctx_map, uint_configs, bw)?;
    prepared.write_tokens(tokens, bw)
}

/// Encodes `tokens` using rANS codes with exact alias inverse tables (LZ77 disabled).
///
/// # Errors
/// Returns [`EncodeError`] if any token exceeds the 8-bit ANS alphabet (`255`),
/// context maps are invalid, or allocation/writer limits are exceeded.
pub fn encode_tokens_ans(
    tokens: &[Token],
    num_contexts: usize,
    ctx_map: &[u8],
    uint_configs: &[HybridUintConfig],
    bw: &mut BitWriter,
) -> Result<()> {
    let prepared = PreparedAns::write_header(tokens, num_contexts, ctx_map, uint_configs, bw)?;
    prepared.write_tokens(tokens, bw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_uint_roundtrips_range_and_powers_of_two() -> Result<()> {
        let configs = [
            HybridUintConfig::new(0, 0, 0)?,
            HybridUintConfig::new(4, 2, 0)?,
            HybridUintConfig::new(4, 1, 1)?,
            HybridUintConfig::new(6, 2, 1)?,
        ];
        let mut values: Vec<u32> = (0..1024).collect();
        for shift in 10..32 {
            values.push(1u32 << shift);
            values.push((1u32 << shift) - 1);
            values.push((1u32 << shift) | 0x2aa);
        }
        values.push(u32::MAX);
        for cfg in configs {
            for &val in &values {
                let (token, nbits, extra) = cfg.encode(val);
                let decoded = if token < (1u32 << cfg.split_exponent) {
                    assert_eq!(nbits, 0);
                    token
                } else {
                    let bits_in_token = cfg.lsb_in_token + cfg.msb_in_token;
                    let tok_off = (token - (1u32 << cfg.split_exponent)) >> bits_in_token;
                    let expected_nbits = cfg.split_exponent - bits_in_token + tok_off;
                    assert_eq!(u32::from(nbits), expected_nbits);
                    let low = if cfg.lsb_in_token == 0 {
                        0
                    } else {
                        token & ((1u32 << cfg.lsb_in_token) - 1)
                    };
                    let hi = ((token >> cfg.lsb_in_token) & ((1u32 << cfg.msb_in_token) - 1))
                        | (1u32 << cfg.msb_in_token);
                    (((hi << nbits) | extra) << cfg.lsb_in_token) | low
                };
                assert_eq!(decoded, val, "cfg={cfg:?} val={val} tok={token}");
            }
        }
        Ok(())
    }

    #[test]
    fn ans_dist_normalization_sums_to_tab_size() -> Result<()> {
        for freqs in [
            vec![10u64],
            vec![0, 5, 0, 5],
            vec![1000, 1, 1, 1, 1, 1, 1, 1],
            (1u64..=64).collect::<Vec<_>>(),
        ] {
            let dist = normalize_ans_counts(&freqs)?;
            let sum: u32 = dist.iter().map(|&d| u32::from(d)).sum();
            assert_eq!(sum, u32::from(ANS_TAB_SIZE));
            for (f, d) in freqs.iter().zip(dist.iter()) {
                if *f > 0 {
                    assert!(*d >= 1);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn huffman_lengths_are_kraft_complete_even_for_fibonacci_skew() -> Result<()> {
        let mut fib = vec![1u64, 1];
        for i in 2..24 {
            fib.push(fib[i - 1] + fib[i - 2]);
        }
        let lengths = build_huffman_lengths(&fib, HUFFMAN_MAX_BITS)?;
        let mut space = 1i64 << HUFFMAN_MAX_BITS;
        for &len in &lengths {
            assert!((1..=15).contains(&len));
            space -= 1i64 << (HUFFMAN_MAX_BITS - len as usize);
        }
        assert_eq!(space, 0);
        Ok(())
    }

    #[test]
    fn context_map_rejects_holes() {
        let mut bw = BitWriter::new(64);
        assert!(matches!(
            write_context_map(&[0, 2], &mut bw),
            Err(EncodeError::InvalidEntropy(_))
        ));
    }

    #[test]
    fn ans_prefix_codes_match_spec_table() {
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
        for (sym, &(bits, nbits)) in ANS_DIST_PREFIX.iter().enumerate() {
            let idx = usize::try_from(bits & 0x7f).unwrap_or(0);
            let (got_sym, got_len) = TABLE[idx];
            assert_eq!(usize::from(got_sym), sym, "bits={bits:#b} got={got_sym}");
            assert_eq!(usize::from(got_len), nbits, "sym={sym} got_len={got_len}");
        }
    }
}
