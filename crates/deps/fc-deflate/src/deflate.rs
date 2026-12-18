//! RFC 1951 deflate: open-addressing hash-chain LZ77, package-merge
//! Huffman codes and exact per-block cost choice.

use crate::bits::BitWriter;
use crate::checksum::adler32;
use crate::huffman::{canonical_codes, package_merge, reverse_bits};
use crate::{Compression, Error};

/// Maximum match distance (RFC 1951 window).
const WINDOW: usize = 32_768;
/// Mask for the sliding previous-position ring.
const WINDOW_MASK: usize = WINDOW - 1;
/// Shortest LZ77 match.
const MIN_MATCH: usize = 3;
/// Longest LZ77 match (symbol 285).
const MAX_MATCH: usize = 258;
/// Bits of the 3-byte hash.
const HASH_BITS: u32 = 15;
/// Open-addressing table slots (twice the window keeps probes short).
const HASH_SIZE: usize = 1 << HASH_BITS;
/// Slot mask.
const HASH_MASK: usize = HASH_SIZE - 1;
/// Defensive probe cap before a slot is recycled.
const MAX_PROBES: usize = 64;
/// Input bytes gathered per token block.
const BLOCK_INPUT: usize = 128 * 1024;
/// Largest stored-block payload.
const MAX_STORED: usize = 65_535;

/// Base lengths for length symbols 257..=285.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
/// Extra bits for length symbols 257..=285.
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Base distances for distance symbols 0..=29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
/// Extra bits for distance symbols 0..=29.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// Transmitted order of code-length code lengths.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// One LZ77 decision.
#[derive(Clone, Copy, Debug)]
enum Token {
    Literal(u8),
    Match { len: u16, dist: u16 },
}

/// Search effort for one compression level.
#[derive(Clone, Copy, Debug)]
struct Params {
    max_chain: usize,
    nice: usize,
    lazy: bool,
}

/// Level tuning. Chain caps trade ratio for speed; `nice` stops a search as
/// soon as a match is long enough that more search rarely helps.
fn params(level: Compression) -> Params {
    match level {
        Compression::Stored | Compression::Fast => Params {
            max_chain: 16,
            nice: 32,
            lazy: false,
        },
        Compression::Default => Params {
            max_chain: 128,
            nice: 128,
            lazy: true,
        },
        Compression::Best => Params {
            max_chain: 1024,
            nice: MAX_MATCH,
            lazy: true,
        },
    }
}

/// Hashes three bytes at `pos`; `pos + 3 <= data.len()` is required.
fn hash3(data: &[u8], pos: usize) -> usize {
    let value =
        u32::from(data[pos]) | u32::from(data[pos + 1]) << 8 | u32::from(data[pos + 2]) << 16;
    (value.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

/// LZ77 matcher over the whole input slice.
///
/// The dictionary is the input itself: `head` is an open-addressing table
/// mapping a 3-byte hash to the newest position, and `prev` chains older
/// positions with the same hash. Hash equality is only a hint; every match is
/// verified against the input bytes.
struct Matcher<'a> {
    data: &'a [u8],
    head: Vec<usize>,
    prev: Vec<usize>,
    params: Params,
}

impl<'a> Matcher<'a> {
    fn new(data: &'a [u8], params: Params) -> Self {
        Self {
            data,
            head: vec![0; HASH_SIZE],
            prev: vec![0; WINDOW],
            params,
        }
    }

    /// Probes for the newest fresh position with the same hash.
    fn find(&self, pos: usize) -> Option<usize> {
        if pos + MIN_MATCH > self.data.len() {
            return None;
        }
        let hash = hash3(self.data, pos);
        let mut slot = hash;
        for _ in 0..MAX_PROBES {
            let value = self.head[slot];
            if value == 0 {
                return None;
            }
            let candidate = value - 1;
            if candidate + WINDOW >= pos && hash3(self.data, candidate) == hash {
                return Some(candidate);
            }
            slot = (slot + 1) & HASH_MASK;
        }
        None
    }

    /// Records `pos` in the hash table and returns the previous position with
    /// the same hash.
    fn insert(&mut self, pos: usize) -> Option<usize> {
        if pos + MIN_MATCH > self.data.len() {
            return None;
        }
        let hash = hash3(self.data, pos);
        let mut slot = hash;
        for _ in 0..MAX_PROBES {
            let value = self.head[slot];
            if value == 0 || value - 1 + WINDOW < pos {
                // Empty or out-of-window slot: recycle it.
                self.head[slot] = pos + 1;
                self.prev[pos & WINDOW_MASK] = 0;
                return None;
            }
            let candidate = value - 1;
            if hash3(self.data, candidate) == hash {
                self.prev[pos & WINDOW_MASK] = value;
                self.head[slot] = pos + 1;
                return Some(candidate);
            }
            slot = (slot + 1) & HASH_MASK;
        }
        // Pathologically clustered hashes: recycle the home slot.
        self.head[hash] = pos + 1;
        self.prev[pos & WINDOW_MASK] = 0;
        None
    }

    /// Longest match at `pos` that stays before `limit`, as `(len, dist)`.
    fn find_match(&self, pos: usize, limit: usize) -> (usize, usize) {
        if pos + MIN_MATCH > limit {
            return (0, 0);
        }
        let Some(mut candidate) = self.find(pos) else {
            return (0, 0);
        };
        let max_len = MAX_MATCH.min(limit - pos);
        let mut best_len = MIN_MATCH - 1;
        let mut best_dist = 0;
        for _ in 0..self.params.max_chain {
            let distance = pos - candidate;
            if distance > WINDOW {
                break;
            }
            // Cheap rejection before comparing the full match.
            if self.data[candidate + best_len] == self.data[pos + best_len] {
                let len = match_len(
                    &self.data[candidate..candidate + max_len],
                    &self.data[pos..pos + max_len],
                );
                if len > best_len {
                    best_len = len;
                    best_dist = distance;
                    if len >= self.params.nice || len == max_len {
                        break;
                    }
                }
            }
            let previous = self.prev[candidate & WINDOW_MASK];
            if previous == 0 {
                break;
            }
            candidate = previous - 1;
        }
        if best_len >= MIN_MATCH {
            (best_len, best_dist)
        } else {
            (0, 0)
        }
    }

    /// Tokenizes `start..end`, keeping the hash history across blocks.
    fn tokenize(&mut self, start: usize, end: usize, tokens: &mut Vec<Token>) {
        let mut pos = start;
        while pos < end {
            let (len, dist) = self.find_match(pos, end);
            if len < MIN_MATCH {
                self.insert(pos);
                tokens.push(Token::Literal(self.data[pos]));
                pos += 1;
                continue;
            }
            // Lazy matching: defer one byte when a longer match starts there.
            if self.params.lazy && pos + 1 < end {
                self.insert(pos);
                let (next_len, _) = self.find_match(pos + 1, end);
                if next_len > len {
                    tokens.push(Token::Literal(self.data[pos]));
                    pos += 1;
                    continue;
                }
                tokens.push(Token::Match {
                    len: narrow_u16(len),
                    dist: narrow_u16(dist),
                });
                for covered in pos + 1..pos + len {
                    self.insert(covered);
                }
                pos += len;
                continue;
            }
            tokens.push(Token::Match {
                len: narrow_u16(len),
                dist: narrow_u16(dist),
            });
            for covered in pos..pos + len {
                self.insert(covered);
            }
            pos += len;
        }
    }
}

/// Narrows a value the caller proved fits: match lengths are at most 258 and
/// distances at most 32768.
fn narrow_u16(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

/// Length of the common prefix, with an 8-byte fast path.
fn match_len(a: &[u8], b: &[u8]) -> usize {
    let mut len = 0;
    while len + 8 <= a.len() && a[len..len + 8] == b[len..len + 8] {
        len += 8;
    }
    while len < a.len() && a[len] == b[len] {
        len += 1;
    }
    len
}

/// Maps a match length to `(symbol, extra bits, extra value)`.
fn length_symbol(len: u16) -> (u16, u8, u16) {
    let mut index = 0;
    for (candidate, &base) in LENGTH_BASE.iter().enumerate() {
        if base > len {
            break;
        }
        index = candidate;
    }
    // `index` is at most 28, so the symbol is at most 285.
    (
        u16::try_from(257 + index).unwrap_or(u16::MAX),
        LENGTH_EXTRA[index],
        len - LENGTH_BASE[index],
    )
}

/// Maps a distance to `(symbol, extra bits, extra value)`.
fn distance_symbol(dist: u16) -> (u16, u8, u16) {
    let mut index = 0;
    for (candidate, &base) in DIST_BASE.iter().enumerate() {
        if base > dist {
            break;
        }
        index = candidate;
    }
    // `index` is at most 29.
    (
        u16::try_from(index).unwrap_or(u16::MAX),
        DIST_EXTRA[index],
        dist - DIST_BASE[index],
    )
}

/// Canonical code table for the encoder.
#[derive(Debug)]
struct Codes {
    lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl Codes {
    fn new(lengths: Vec<u8>) -> Self {
        let codes = canonical_codes(&lengths);
        Self { lengths, codes }
    }

    /// Writes one symbol; Huffman codes go most-significant bit first.
    fn write(&self, writer: &mut BitWriter, symbol: usize) {
        let length = self.lengths[symbol];
        writer.write(
            u32::from(reverse_bits(self.codes[symbol], length)),
            u32::from(length),
        );
    }
}

/// Fixed Huffman tables (RFC 1951 §3.2.6).
struct Fixed {
    litlen: Codes,
    dist: Codes,
}

impl Fixed {
    fn new() -> Self {
        let mut litlen = vec![8u8; 288];
        for len in &mut litlen[144..256] {
            *len = 9;
        }
        for len in &mut litlen[256..280] {
            *len = 7;
        }
        Self {
            litlen: Codes::new(litlen),
            dist: Codes::new(vec![5u8; 32]),
        }
    }

    /// Bit cost of `tokens` with the fixed tables.
    fn cost(&self, tokens: &[Token]) -> u64 {
        let mut bits = u64::from(self.litlen.lengths[256]);
        for token in tokens {
            match *token {
                Token::Literal(byte) => bits += u64::from(self.litlen.lengths[usize::from(byte)]),
                Token::Match { len, dist } => {
                    let (len_symbol, len_extra, _) = length_symbol(len);
                    let (dist_symbol, dist_extra, _) = distance_symbol(dist);
                    bits += u64::from(self.litlen.lengths[usize::from(len_symbol)])
                        + u64::from(len_extra)
                        + u64::from(self.dist.lengths[usize::from(dist_symbol)])
                        + u64::from(dist_extra);
                }
            }
        }
        bits
    }
}

/// Precomputed dynamic-Huffman block, reused by cost and emission.
struct DynamicPlan {
    litlen: Codes,
    dist: Codes,
    code_length: Codes,
    /// `(code-length symbol, extra value)` pairs.
    rle: Vec<(u8, u8)>,
    hlit: usize,
    hdist: usize,
    hclen: usize,
    header_bits: u64,
    token_bits: u64,
}

/// Runs of equal code lengths compressed with symbols 16/17/18.
fn rle_lengths(lengths: &[u8]) -> Vec<(u8, u8)> {
    let mut out = Vec::new();
    let mut index = 0;
    while index < lengths.len() {
        let value = lengths[index];
        let mut run = 1;
        while index + run < lengths.len() && lengths[index + run] == value {
            run += 1;
        }
        index += run;
        if value == 0 {
            let mut remaining = run;
            while remaining >= 11 {
                let take = remaining.min(138);
                out.push((18, u8::try_from(take - 11).unwrap_or(0)));
                remaining -= take;
            }
            while remaining >= 3 {
                let take = remaining.min(10);
                out.push((17, u8::try_from(take - 3).unwrap_or(0)));
                remaining -= take;
            }
            for _ in 0..remaining {
                out.push((0, 0));
            }
        } else {
            out.push((value, 0));
            let mut remaining = run - 1;
            while remaining >= 3 {
                let take = remaining.min(6);
                out.push((16, u8::try_from(take - 3).unwrap_or(0)));
                remaining -= take;
            }
            for _ in 0..remaining {
                out.push((value, 0));
            }
        }
    }
    out
}

/// Index one past the last non-zero length, at least `minimum`.
fn trimmed(lengths: &[u8], minimum: usize) -> usize {
    let mut last = minimum;
    for (index, &len) in lengths.iter().enumerate() {
        if len > 0 && index + 1 > last {
            last = index + 1;
        }
    }
    last.min(lengths.len())
}

/// Bit cost of `tokens` under the given code lengths.
fn token_cost(tokens: &[Token], litlen: &[u8], dist_lengths: &[u8]) -> u64 {
    let mut bits = u64::from(litlen[256]);
    for token in tokens {
        match *token {
            Token::Literal(byte) => bits += u64::from(litlen[usize::from(byte)]),
            Token::Match { len, dist } => {
                let (len_symbol, len_extra, _) = length_symbol(len);
                let (dist_symbol, dist_extra, _) = distance_symbol(dist);
                bits += u64::from(litlen[usize::from(len_symbol)])
                    + u64::from(len_extra)
                    + u64::from(dist_lengths[usize::from(dist_symbol)])
                    + u64::from(dist_extra);
            }
        }
    }
    bits
}

/// Builds the dynamic-Huffman block: frequencies, package-merge trees, RLE of
/// the code lengths and the exact header/token bit costs.
fn plan_dynamic(tokens: &[Token]) -> DynamicPlan {
    let mut litlen_freq = [0u32; 286];
    let mut dist_freq = [0u32; 30];
    for token in tokens {
        match *token {
            Token::Literal(byte) => litlen_freq[usize::from(byte)] += 1,
            Token::Match { len, dist } => {
                let (len_symbol, _, _) = length_symbol(len);
                let (dist_symbol, _, _) = distance_symbol(dist);
                litlen_freq[usize::from(len_symbol)] += 1;
                dist_freq[usize::from(dist_symbol)] += 1;
            }
        }
    }
    litlen_freq[256] += 1;
    let litlen_lengths = package_merge(&litlen_freq, 15);
    let used_dist = dist_freq.iter().filter(|&&frequency| frequency > 0).count();
    let dist_lengths = if used_dist == 0 {
        // Keep one one-bit distance code so every decoder accepts the header.
        let mut lengths = vec![0u8; 30];
        lengths[0] = 1;
        lengths
    } else {
        package_merge(&dist_freq, 15)
    };

    let hlit = trimmed(&litlen_lengths, 257);
    let hdist = trimmed(&dist_lengths, 1);
    let mut all_lengths = Vec::with_capacity(hlit + hdist);
    all_lengths.extend_from_slice(&litlen_lengths[..hlit]);
    all_lengths.extend_from_slice(&dist_lengths[..hdist]);
    let rle = rle_lengths(&all_lengths);

    let mut code_length_freq = [0u32; 19];
    for &(symbol, _) in &rle {
        code_length_freq[usize::from(symbol)] += 1;
    }
    let mut code_length_lengths = package_merge(&code_length_freq, 7);
    if code_length_lengths.iter().filter(|&&len| len > 0).count() < 2 {
        // The code-length tree must be complete; give a second symbol one bit.
        if let Some(slot) = code_length_lengths.iter_mut().find(|len| **len == 0) {
            *slot = 1;
        }
    }
    let mut hclen = 4;
    for (index, &symbol) in CODE_LENGTH_ORDER.iter().enumerate() {
        if code_length_lengths[symbol] > 0 {
            hclen = hclen.max(index + 1);
        }
    }

    let mut header_bits = 5 + 5 + 4 + 3 * hclen as u64;
    for &(symbol, _) in &rle {
        header_bits += u64::from(code_length_lengths[usize::from(symbol)]);
        header_bits += match symbol {
            16 => 2,
            17 => 3,
            18 => 7,
            _ => 0,
        };
    }

    let token_bits = token_cost(tokens, &litlen_lengths, &dist_lengths);
    DynamicPlan {
        litlen: Codes::new(litlen_lengths),
        dist: Codes::new(dist_lengths),
        code_length: Codes::new(code_length_lengths),
        rle,
        hlit,
        hdist,
        hclen,
        header_bits,
        token_bits,
    }
}

/// Bit cost of stored blocks starting at bit offset `start`, for `len` bytes.
fn stored_cost(start: u64, len: usize) -> u64 {
    let mut bits = start;
    let mut cost = 0u64;
    let mut remaining = len;
    loop {
        let chunk = remaining.min(MAX_STORED);
        cost += 3;
        bits += 3;
        let pad = (8 - bits % 8) % 8;
        cost += pad + 32 + 8 * chunk as u64;
        bits += pad + 32 + 8 * chunk as u64;
        remaining -= chunk;
        if remaining == 0 {
            return cost;
        }
    }
}

/// Writes stored blocks for `data`, splitting at the 65535-byte limit.
fn write_stored(writer: &mut BitWriter, data: &[u8], last: bool) {
    let mut remaining = data;
    loop {
        let take = remaining.len().min(MAX_STORED);
        let (chunk, rest) = remaining.split_at(take);
        let final_chunk = last && rest.is_empty();
        writer.write(u32::from(final_chunk), 1);
        writer.write(0, 2);
        writer.align_to_byte();
        let len = narrow_u16(chunk.len());
        writer.write(u32::from(len), 16);
        writer.write(u32::from(!len), 16);
        writer.write_aligned_bytes(chunk);
        remaining = rest;
        if remaining.is_empty() {
            return;
        }
    }
}

/// Writes a fixed-Huffman block.
fn write_fixed(writer: &mut BitWriter, tokens: &[Token], last: bool, fixed: &Fixed) {
    writer.write(u32::from(last), 1);
    writer.write(1, 2);
    for token in tokens {
        match *token {
            Token::Literal(byte) => fixed.litlen.write(writer, usize::from(byte)),
            Token::Match { len, dist } => {
                let (len_symbol, len_extra, len_value) = length_symbol(len);
                fixed.litlen.write(writer, usize::from(len_symbol));
                writer.write(u32::from(len_value), u32::from(len_extra));
                let (dist_symbol, dist_extra, dist_value) = distance_symbol(dist);
                fixed.dist.write(writer, usize::from(dist_symbol));
                writer.write(u32::from(dist_value), u32::from(dist_extra));
            }
        }
    }
    fixed.litlen.write(writer, 256);
}

/// Writes a dynamic-Huffman block described by `plan`.
fn write_dynamic(writer: &mut BitWriter, tokens: &[Token], last: bool, plan: &DynamicPlan) {
    writer.write(u32::from(last), 1);
    writer.write(2, 2);
    writer.write(u32::from(narrow_u16(plan.hlit - 257)), 5);
    writer.write(u32::from(narrow_u16(plan.hdist - 1)), 5);
    writer.write(u32::from(narrow_u16(plan.hclen - 4)), 4);
    for &symbol in CODE_LENGTH_ORDER.iter().take(plan.hclen) {
        writer.write(u32::from(plan.code_length.lengths[symbol]), 3);
    }
    for &(symbol, extra) in &plan.rle {
        plan.code_length.write(writer, usize::from(symbol));
        let extra_bits = match symbol {
            16 => 2,
            17 => 3,
            18 => 7,
            _ => 0,
        };
        writer.write(u32::from(extra), extra_bits);
    }
    for token in tokens {
        match *token {
            Token::Literal(byte) => plan.litlen.write(writer, usize::from(byte)),
            Token::Match { len, dist } => {
                let (len_symbol, len_extra, len_value) = length_symbol(len);
                plan.litlen.write(writer, usize::from(len_symbol));
                writer.write(u32::from(len_value), u32::from(len_extra));
                let (dist_symbol, dist_extra, dist_value) = distance_symbol(dist);
                plan.dist.write(writer, usize::from(dist_symbol));
                writer.write(u32::from(dist_value), u32::from(dist_extra));
            }
        }
    }
    plan.litlen.write(writer, 256);
}

/// Emits one token block, picking the cheapest representation.
fn emit_block(
    writer: &mut BitWriter,
    block: &[u8],
    tokens: &[Token],
    level: Compression,
    last: bool,
    fixed: &Fixed,
) {
    let stored = stored_cost(writer.bit_len(), block.len());
    match level {
        Compression::Fast | Compression::Default | Compression::Best => {
            let plan = plan_dynamic(tokens);
            let dynamic = 3 + plan.header_bits + plan.token_bits;
            let bits = 3 + fixed.cost(tokens);
            if dynamic <= bits && dynamic <= stored {
                write_dynamic(writer, tokens, last, &plan);
            } else if bits <= stored {
                write_fixed(writer, tokens, last, fixed);
            } else {
                write_stored(writer, block, last);
            }
        }
        // `deflate` handles the stored level before any tokenizing happens.
        Compression::Stored => write_stored(writer, block, last),
    }
}

/// Emits the single block needed for empty input.
fn emit_empty(writer: &mut BitWriter, level: Compression) {
    if level == Compression::Stored {
        write_stored(writer, &[], true);
    } else {
        // Fixed final block containing only end-of-block (7 zero bits).
        writer.write(1, 1);
        writer.write(1, 2);
        writer.write(0, 7);
    }
}

/// Compresses to a raw RFC 1951 stream.
///
/// # Errors
///
/// Encoder-side validation only; the pinned encoder always produces a valid
/// stream for any input, so this currently never fails.
pub fn deflate(input: &[u8], level: Compression) -> Result<Vec<u8>, Error> {
    let mut writer = BitWriter::with_capacity(input.len() / 4 + 16);
    if input.is_empty() {
        emit_empty(&mut writer, level);
        return Ok(writer.finish());
    }
    let params = params(level);
    if level == Compression::Stored {
        write_stored(&mut writer, input, true);
        return Ok(writer.finish());
    }
    let fixed = Fixed::new();
    let mut matcher = Matcher::new(input, params);
    let mut tokens = Vec::with_capacity(BLOCK_INPUT.min(input.len()));
    let mut start = 0;
    while start < input.len() {
        let end = (start + BLOCK_INPUT).min(input.len());
        tokens.clear();
        matcher.tokenize(start, end, &mut tokens);
        emit_block(
            &mut writer,
            &input[start..end],
            &tokens,
            level,
            end == input.len(),
            &fixed,
        );
        start = end;
    }
    Ok(writer.finish())
}

/// Compresses to an RFC 1950 zlib stream (CMF `0x78`, `FLEVEL` per level,
/// Adler-32 trailer).
///
/// `FLEVEL` is `0` for [`Compression::Stored`]/[`Compression::Fast`], `2` for
/// [`Compression::Default`] (matching zlib's own default header `0x789C`) and
/// `3` for [`Compression::Best`]; `FDICT` is always 0.
///
/// # Errors
///
/// Same as [`deflate`].
pub fn zlib_compress(input: &[u8], level: Compression) -> Result<Vec<u8>, Error> {
    let flevel: u8 = match level {
        Compression::Stored | Compression::Fast => 0,
        Compression::Default => 2,
        Compression::Best => 3,
    };
    let cmf = 0x78u8;
    let mut flg = flevel << 6;
    while (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        flg += 1;
    }
    let mut out = Vec::with_capacity(input.len() / 4 + 16);
    out.push(cmf);
    out.push(flg);
    out.extend_from_slice(&deflate(input, level)?);
    out.extend_from_slice(&adler32(input).to_be_bytes());
    Ok(out)
}
