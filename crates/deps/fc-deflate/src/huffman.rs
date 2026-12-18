//! Canonical Huffman machinery: a primary/secondary lookup decoder and
//! package-merge length limiting for the encoder.

use crate::Error;
use crate::bits::BitReader;

/// Bits indexed by the primary lookup table.
const PRIMARY_BITS: u8 = 9;

/// Entries of the primary lookup table.
const PRIMARY_SIZE: usize = 1 << PRIMARY_BITS;

/// Longest code length DEFLATE allows for the literal/length and distance
/// trees (the code-length tree is limited to 7).
const MAX_CODE_BITS: u8 = 15;

/// One lookup slot. `len == 0` marks a bit pattern no code covers.
#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    symbol: u16,
    /// Total code length of the entry, or 9 for a primary entry that points
    /// at a secondary table.
    len: u8,
    /// Secondary table width in bits (primary entries only, 0 = direct).
    sub_len: u8,
    /// Start of this prefix's secondary table.
    offset: u32,
}

/// Policy for Kraft-incomplete trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Incomplete {
    /// Reject any incomplete tree (the code-length alphabet).
    Forbid,
    /// Accept a single one-bit code (zlib's allowance for literal and
    /// distance trees).
    AllowSingle,
    /// Also accept a completely empty distance tree.
    AllowSingleOrEmpty,
}

/// Decoder table: a 9-bit primary table with per-prefix secondary tables for
/// longer codes, so every symbol is decoded from a single lookup peek.
#[derive(Debug)]
pub(crate) struct DecodeTable {
    primary: Vec<Entry>,
    secondary: Vec<Entry>,
}

impl DecodeTable {
    /// Decodes one symbol, or reports truncation/invalid bits.
    pub(crate) fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, Error> {
        let (index, available) = reader.peek_upto(u32::from(PRIMARY_BITS));
        let entry = self.primary[index as usize];
        if entry.sub_len == 0 {
            if entry.len == 0 {
                return Err(if available < u32::from(PRIMARY_BITS) {
                    Error::Truncated
                } else {
                    Error::InvalidCode
                });
            }
            if u32::from(entry.len) > available {
                return Err(Error::Truncated);
            }
            reader.consume(u32::from(entry.len));
            return Ok(entry.symbol);
        }
        let total = u32::from(PRIMARY_BITS) + u32::from(entry.sub_len);
        let (bits, available) = reader.peek_upto(total);
        let inner = (bits >> PRIMARY_BITS) & ((1 << entry.sub_len) - 1);
        let Some(sub) = self.secondary.get(entry.offset as usize + inner as usize) else {
            return Err(Error::InvalidCode);
        };
        if sub.len == 0 {
            return Err(if available < total {
                Error::Truncated
            } else {
                Error::InvalidCode
            });
        }
        if u32::from(sub.len) > available {
            return Err(Error::Truncated);
        }
        reader.consume(u32::from(sub.len));
        Ok(sub.symbol)
    }
}

/// Reverses the low `len` bits of `code`.
///
/// DEFLATE writes Huffman codes most-significant bit first into an LSB-first
/// stream, so table indices and writer input are bit-reversed codes.
pub(crate) const fn reverse_bits(code: u16, len: u8) -> u16 {
    let mut reversed = 0u16;
    let mut bit = 0;
    while bit < len {
        reversed = (reversed << 1) | ((code >> bit) & 1);
        bit += 1;
    }
    reversed
}

/// Per-length code counts, rejecting lengths above `max_bits`.
fn count_lengths(lengths: &[u8], max_bits: u8) -> Result<[u16; 16], Error> {
    let mut count = [0u16; MAX_CODE_BITS as usize + 1];
    for &len in lengths {
        if len == 0 {
            continue;
        }
        if len > max_bits {
            return Err(Error::InvalidCode);
        }
        count[usize::from(len)] += 1;
    }
    Ok(count)
}

/// Checks the Kraft sum: oversubscribed always fails, incomplete per policy.
fn check_kraft(count: &[u16; 16], max_bits: u8, incomplete: Incomplete) -> Result<(), Error> {
    let mut left: i32 = 1;
    let mut max_len = 0usize;
    for (len, &codes) in count
        .iter()
        .enumerate()
        .take(usize::from(max_bits) + 1)
        .skip(1)
    {
        left <<= 1;
        left -= i32::from(codes);
        if left < 0 {
            return Err(Error::InvalidCode);
        }
        if codes > 0 {
            max_len = len;
        }
    }
    if left > 0 {
        let allowed = match incomplete {
            Incomplete::Forbid => false,
            Incomplete::AllowSingle => max_len == 1,
            Incomplete::AllowSingleOrEmpty => max_len <= 1,
        };
        if !allowed {
            return Err(Error::InvalidCode);
        }
    }
    Ok(())
}

/// Assigns canonical codes (RFC 1951 §3.2.2) as `(symbol, reversed code, len)`.
fn canonical(lengths: &[u8], count: &[u16; 16]) -> Result<Vec<(u16, u16, u8)>, Error> {
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=usize::from(MAX_CODE_BITS) {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut assigned = Vec::with_capacity(lengths.len());
    for (symbol, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let code = next_code[usize::from(len)];
        next_code[usize::from(len)] += 1;
        let symbol = u16::try_from(symbol).map_err(|_| Error::InvalidCode)?;
        assigned.push((symbol, reverse_bits(code, len), len));
    }
    Ok(assigned)
}

/// Fills the primary table and the per-prefix secondary tables.
fn build_lookup(assigned: &[(u16, u16, u8)]) -> Result<DecodeTable, Error> {
    let mut prefix_max = [0u8; PRIMARY_SIZE];
    for &(_, reversed, len) in assigned {
        if len > PRIMARY_BITS {
            let prefix = usize::from(reversed) & (PRIMARY_SIZE - 1);
            prefix_max[prefix] = prefix_max[prefix].max(len);
        }
    }
    let mut primary = vec![Entry::default(); PRIMARY_SIZE];
    let mut offset = [0u32; PRIMARY_SIZE];
    let mut secondary_len = 0usize;
    for (prefix, &max) in prefix_max.iter().enumerate() {
        if max > PRIMARY_BITS {
            offset[prefix] = u32::try_from(secondary_len).map_err(|_| Error::InvalidCode)?;
            secondary_len += 1 << (max - PRIMARY_BITS);
            primary[prefix] = Entry {
                symbol: 0,
                len: PRIMARY_BITS,
                sub_len: max - PRIMARY_BITS,
                offset: offset[prefix],
            };
        }
    }
    let mut secondary = vec![Entry::default(); secondary_len];
    for &(symbol, reversed, len) in assigned {
        if len <= PRIMARY_BITS {
            let step = 1usize << len;
            let mut index = usize::from(reversed);
            while index < PRIMARY_SIZE {
                primary[index] = Entry {
                    symbol,
                    len,
                    sub_len: 0,
                    offset: 0,
                };
                index += step;
            }
        } else {
            let prefix = usize::from(reversed) & (PRIMARY_SIZE - 1);
            let base = offset[prefix] as usize;
            let width = prefix_max[prefix] - PRIMARY_BITS;
            let step = 1usize << (len - PRIMARY_BITS);
            let mut index = usize::from(reversed) >> PRIMARY_BITS;
            while index < 1 << width {
                secondary[base + index] = Entry {
                    symbol,
                    len,
                    sub_len: 0,
                    offset: 0,
                };
                index += step;
            }
        }
    }
    Ok(DecodeTable { primary, secondary })
}

/// Builds a decoder table from per-symbol code lengths.
///
/// Oversubscribed trees always fail; incomplete trees follow `incomplete`.
pub(crate) fn decode_table(
    lengths: &[u8],
    max_bits: u8,
    incomplete: Incomplete,
) -> Result<DecodeTable, Error> {
    let count = count_lengths(lengths, max_bits)?;
    check_kraft(&count, max_bits, incomplete)?;
    let assigned = canonical(lengths, &count)?;
    build_lookup(&assigned)
}

/// One candidate in the package-merge list: a weight plus the symbols it
/// covers.
#[derive(Clone, Debug)]
struct Item {
    weight: u64,
    symbols: Vec<u16>,
}

/// Merges leaves and packages by weight, keeping only the `limit` cheapest.
fn merge_lists(leaves: &[Item], packages: &[Item], limit: usize) -> Vec<Item> {
    let mut merged = Vec::with_capacity((leaves.len() + packages.len()).min(limit));
    let mut leaf = 0;
    let mut package = 0;
    while merged.len() < limit && (leaf < leaves.len() || package < packages.len()) {
        let take_leaf = package >= packages.len()
            || (leaf < leaves.len() && leaves[leaf].weight <= packages[package].weight);
        if take_leaf {
            merged.push(leaves[leaf].clone());
            leaf += 1;
        } else {
            merged.push(packages[package].clone());
            package += 1;
        }
    }
    merged
}

/// Computes optimal code lengths limited to `max_len` bits via package-merge.
///
/// Zero-frequency symbols get length 0. The caller must guarantee
/// `max_len >= ceil(log2(used))`; the trees in this crate always satisfy it
/// (at most 286 literal/length symbols with 15 bits, 30 distance symbols with
/// 15 bits, 19 code-length symbols with 7 bits).
pub(crate) fn package_merge(frequencies: &[u32], max_len: u8) -> Vec<u8> {
    let mut lengths = vec![0u8; frequencies.len()];
    let mut leaves: Vec<Item> = frequencies
        .iter()
        .enumerate()
        .filter(|&(_, &frequency)| frequency > 0)
        .map(|(symbol, &frequency)| Item {
            weight: u64::from(frequency),
            symbols: vec![u16::try_from(symbol).unwrap_or(u16::MAX)],
        })
        .collect();
    match leaves.len() {
        0 => return lengths,
        1 => {
            lengths[leaves[0].symbols[0] as usize] = 1;
            return lengths;
        }
        _ => {}
    }
    leaves.sort_by_key(|item| item.weight);
    // A length-limited code satisfies the Kraft equality with 2n-2 selected
    // items, so nothing beyond that many can ever matter.
    let limit = 2 * leaves.len() - 2;
    let mut list = leaves.clone();
    for _ in 1..max_len {
        let (pairs, _odd) = list.as_chunks::<2>();
        let mut packages: Vec<Item> = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let mut symbols = Vec::with_capacity(pair[0].symbols.len() + pair[1].symbols.len());
            symbols.extend_from_slice(&pair[0].symbols);
            symbols.extend_from_slice(&pair[1].symbols);
            packages.push(Item {
                weight: pair[0].weight + pair[1].weight,
                symbols,
            });
        }
        list = merge_lists(&leaves, &packages, limit);
    }
    for item in list.iter().take(limit) {
        for &symbol in &item.symbols {
            lengths[symbol as usize] += 1;
        }
    }
    lengths
}

/// Assigns canonical codes (`MSB-first` values) to non-zero lengths.
pub(crate) fn canonical_codes(lengths: &[u8]) -> Vec<u16> {
    let mut count = [0u16; 16];
    for &len in lengths {
        if len > 0 {
            count[usize::from(len)] += 1;
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=usize::from(MAX_CODE_BITS) {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u16; lengths.len()];
    for (symbol, &len) in lengths.iter().enumerate() {
        if len > 0 {
            codes[symbol] = next_code[usize::from(len)];
            next_code[usize::from(len)] += 1;
        }
    }
    codes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    #[test]
    fn single_distance_code_decodes_and_rejects_other_pattern() -> Result<(), Error> {
        let table = decode_table(&[1], 15, Incomplete::AllowSingleOrEmpty)?;
        let mut reader = BitReader::new(&[0x00, 0x00]);
        assert_eq!(table.decode(&mut reader)?, 0);
        let mut reader = BitReader::new(&[0x01, 0x00]);
        assert!(matches!(table.decode(&mut reader), Err(Error::InvalidCode)));
        Ok(())
    }

    #[test]
    fn empty_distance_tree_is_allowed_but_unusable() -> Result<(), Error> {
        let table = decode_table(&[0, 0, 0], 15, Incomplete::AllowSingleOrEmpty)?;
        let mut reader = BitReader::new(&[0x00, 0x00]);
        assert!(matches!(table.decode(&mut reader), Err(Error::InvalidCode)));
        Ok(())
    }

    #[test]
    fn empty_litlen_tree_is_rejected() {
        assert!(matches!(
            decode_table(&[0; 3], 15, Incomplete::AllowSingle),
            Err(Error::InvalidCode)
        ));
    }

    #[test]
    fn oversubscribed_is_rejected() {
        assert!(matches!(
            decode_table(&[1, 1, 1], 15, Incomplete::Forbid),
            Err(Error::InvalidCode)
        ));
    }

    #[test]
    fn incomplete_above_one_bit_is_rejected() {
        assert!(matches!(
            decode_table(&[2, 2], 15, Incomplete::AllowSingle),
            Err(Error::InvalidCode)
        ));
    }

    #[test]
    fn package_merge_respects_limit_and_is_complete() {
        let mut frequencies = Vec::new();
        let (mut a, mut b) = (1u32, 1u32);
        for _ in 0..286 {
            frequencies.push(a);
            let next = a.saturating_add(b);
            a = b;
            b = next;
        }
        let lengths = package_merge(&frequencies, 15);
        assert!(lengths.iter().all(|&len| len <= 15));
        let max = lengths.iter().copied().max().unwrap_or(0);
        let kraft: u64 = lengths
            .iter()
            .map(|&len| if len == 0 { 0 } else { 1u64 << (max - len) })
            .sum();
        assert_eq!(kraft, 1u64 << max);
    }

    #[test]
    fn package_merge_small_cases() {
        assert_eq!(package_merge(&[1, 1, 1, 1], 2), vec![2, 2, 2, 2]);
        let mut lengths = package_merge(&[1, 1, 2], 15);
        lengths.sort_unstable();
        assert_eq!(lengths, vec![1, 2, 2]);
    }

    #[test]
    fn canonical_codes_match_rfc_fixed_codes() {
        let mut lengths = vec![8u8; 288];
        for len in &mut lengths[144..256] {
            *len = 9;
        }
        for len in &mut lengths[256..280] {
            *len = 7;
        }
        let codes = canonical_codes(&lengths);
        assert_eq!(codes[256], 0);
        assert_eq!(codes[0], 0x30);
        assert_eq!(codes[280], 0xC0);
    }
}
