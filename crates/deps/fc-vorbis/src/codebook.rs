//! Vorbis I codebooks (Vorbis I §3.2): Huffman codeword assignment, the
//! packed-float32 quantizer format, and setup-header emission.
//!
//! The encoder uses two codebook flavours: scalar (lookup type 0) books whose
//! entries are plain integers (floor1 offsets, residue classwords), and
//! dimension-1 vector books (lookup type 1) whose entries quantize residue
//! values on a `min + index * delta` grid. Codeword lengths always form a
//! complete prefix code, which strict decoders require.

use std::io;

use crate::bitpack::BitWriter;

/// Largest accepted codeword length in a Vorbis codebook (the length field
/// stores `length - 1` in five bits, and decoders cap tables at 32).
const MAX_CODEWORD_LEN: u8 = 32;

/// Unpacks a Vorbis packed float32 (Vorbis I §9.2.2).
#[must_use]
pub fn float32_unpack(x: u32) -> f32 {
    let mantissa = x & 0x001F_FFFF;
    let sign = x & 0x8000_0000;
    let exponent = ((x & 0x7FE0_0000) >> 21).cast_signed();
    let value = crate::bitpack::f32_from_u32(mantissa) * 2.0_f32.powi(exponent - 788);
    if sign == 0 { value } else { -value }
}

/// Packs a finite float into the Vorbis packed float32 format.
///
/// # Panics
///
/// Never panics; non-finite inputs pack as zero. Callers only pass finite
/// quantizer parameters derived from clamped quality/bitrate settings.
#[must_use]
pub fn float32_pack(value: f32) -> u32 {
    if value == 0.0 || !value.is_finite() {
        return 0;
    }
    let sign = if value < 0.0 { 0x8000_0000_u32 } else { 0 };
    let magnitude = value.abs();
    // Work on the IEEE fields: magnitude = (1 + f/2^23) * 2^(e-127). The
    // packed mantissa is round((1 + f/2^23) * 2^20) (21 bits) and the field
    // exponent E = e + 641 makes mantissa * 2^(E-788) == magnitude.
    let bits = magnitude.to_bits();
    let raw_exp = i32::try_from((bits >> 23) & 0xFF).unwrap_or(0);
    let fraction = bits & 0x007F_FFFF;
    let (fraction, raw_exp) = if raw_exp == 0 {
        // Subnormal input: renormalize by scaling into the normal range.
        // Quantizer parameters never reach this branch (steps are >= 1e-3),
        // but keep the packer total anyway.
        let scaled = magnitude * 1.844_674_4e19_f32; // 2^64
        let scaled_bits = scaled.to_bits();
        let scaled_exp = i32::try_from((scaled_bits >> 23) & 0xFF).unwrap_or(0);
        (scaled_bits & 0x007F_FFFF, scaled_exp - 64)
    } else {
        (fraction, raw_exp)
    };
    // mantissa = round((2^23 + f) / 8), in [2^20, 2^21].
    let mut mantissa = (8_388_608_u32 + fraction + 4) >> 3;
    let mut field_exp = raw_exp + 641;
    if mantissa >= 2_097_152 {
        mantissa = 1_048_576;
        field_exp += 1;
    }
    debug_assert!((0..1024).contains(&field_exp));
    let exp_u32 = u32::try_from(field_exp).unwrap_or(0);
    sign | (exp_u32 << 21) | (mantissa & 0x001F_FFFF)
}

/// Computes optimal Huffman codeword lengths for the given symbol weights.
///
/// Weights need not sum to one. Extremely skewed weights are clamped so the
/// deepest codeword stays well inside the 32-bit Vorbis limit. The returned
/// lengths always form a complete prefix code (unless there is one symbol,
/// which gets length 1 — the documented single-entry special case).
#[must_use]
pub fn huffman_lengths(weights: &[f64]) -> Vec<u8> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1];
    }
    let max_weight = weights.iter().copied().fold(0.0_f64, f64::max).max(1e-300);
    let min_weight = max_weight * f64::powi(2.0, -20);
    let clamped: Vec<f64> = weights
        .iter()
        .map(|&w| {
            if w.is_finite() && w > 0.0 {
                w.max(min_weight)
            } else {
                min_weight
            }
        })
        .collect();

    let mut nodes: Vec<Node> = clamped
        .iter()
        .enumerate()
        .map(|(symbol, &weight)| Node {
            weight,
            symbol: Some(symbol),
            left: None,
            right: None,
        })
        .collect();

    while nodes.len() > 1 {
        // Extract the two smallest nodes; ties break towards earlier creation
        // order so the result is deterministic.
        let mut smallest: Vec<usize> = Vec::with_capacity(2);
        for index in 0..nodes.len() {
            if smallest.len() < 2 {
                smallest.push(index);
                continue;
            }
            // Keep the two minima by weight (stable by index).
            let mut candidates = smallest.clone();
            candidates.push(index);
            candidates.sort_by(|&a, &b| {
                nodes[a]
                    .weight
                    .partial_cmp(&nodes[b].weight)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            candidates.truncate(2);
            smallest = candidates;
        }
        smallest.sort_unstable();
        let (first, second) = (smallest[0], smallest[1]);
        let right = nodes.remove(second);
        let left = nodes.remove(first);
        debug_assert!(nodes.len() + 2 >= 2);
        let weight = left.weight + right.weight;
        nodes.push(Node {
            weight,
            symbol: None,
            left: Some(Box::new(left)),
            right: Some(Box::new(right)),
        });
    }

    let mut lengths = vec![0_u8; n];
    if let Some(root) = nodes.first() {
        huffman_walk(root, 0, &mut lengths);
    }
    lengths
}

/// Huffman tree node used while computing codeword lengths.
struct Node {
    weight: f64,
    symbol: Option<usize>,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

fn huffman_walk(node: &Node, depth: u32, lengths: &mut [u8]) {
    if let Some(symbol) = node.symbol {
        lengths[symbol] = u8::try_from(depth.min(u32::from(MAX_CODEWORD_LEN))).unwrap_or(32);
        return;
    }
    if let Some(left) = &node.left {
        huffman_walk(left, depth + 1, lengths);
    }
    if let Some(right) = &node.right {
        huffman_walk(right, depth + 1, lengths);
    }
}

/// Assigns canonical codewords for the given per-entry lengths using the
/// Vorbis I §3.2.3 assignment algorithm (the same table-driven procedure the
/// reference decoder uses). Returned codewords are MSB-first values: write
/// bit `len-1` down to bit `0` into the packet.
///
/// # Errors
///
/// Returns an error if the lengths are overspecified or do not form a complete
/// code (strict decoders reject both).
pub fn make_words(lengths: &[u8]) -> io::Result<Vec<u32>> {
    let mut codewords = vec![0_u32; lengths.len()];
    let mut next_codeword = [0_u32; 33];
    for (entry, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let codeword_len = usize::from(len);
        let codeword = next_codeword[codeword_len];
        if len < 32 && (codeword >> len) > 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overspecified codebook",
            ));
        }
        for i in (1..=codeword_len).rev() {
            if next_codeword[i] & 1 == 1 {
                if i == 1 {
                    next_codeword[1] = next_codeword[1].wrapping_add(1);
                } else {
                    next_codeword[i] = next_codeword[i - 1] << 1;
                }
                break;
            }
            next_codeword[i] = next_codeword[i].wrapping_add(1);
        }
        let branch = next_codeword[codeword_len];
        for (j, next) in next_codeword[codeword_len..].iter_mut().enumerate().skip(1) {
            if *next == codeword << j {
                *next = branch << j;
            } else {
                break;
            }
        }
        codewords[entry] = codeword;
    }
    // A single length-1 entry is the documented special case (both 1-bit
    // codewords decode to it); every other book must be complete.
    let single_entry =
        lengths.iter().filter(|&&len| len > 0).count() == 1 && lengths.iter().all(|&len| len <= 1);
    if !single_entry {
        for (i, &code) in next_codeword.iter().enumerate().skip(1) {
            if code & (u32::MAX >> (32 - i)) != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "underspecified codebook",
                ));
            }
        }
    }
    Ok(codewords)
}

/// Validates that `lengths` form a complete prefix code (Kraft sum equals 1).
fn is_complete(lengths: &[u8]) -> bool {
    // Kraft sum in units of 2^-32.
    let mut sum: u64 = 0;
    for &len in lengths {
        if len == 0 {
            continue;
        }
        if len > 32 {
            return false;
        }
        sum = sum.saturating_add(1_u64 << (32 - u32::from(len)));
    }
    sum == (1_u64 << 32)
}

/// Vector-quantization lookup parameters for a dimension-1 codebook.
#[derive(Debug, Clone)]
pub struct Lookup1 {
    /// Quantizer origin passed through the packed float32 format.
    pub min_value: f32,
    /// Quantizer step passed through the packed float32 format.
    pub delta_value: f32,
    /// Bits per multiplicand in the setup packet.
    pub value_bits: u32,
    /// Multiplicand offsets, one per entry (dimension 1).
    pub multiplicands: Vec<u16>,
}

/// A Vorbis codebook ready for setup emission and packet encoding.
#[derive(Debug)]
pub struct Codebook {
    dimensions: u16,
    entries: u32,
    lengths: Vec<u8>,
    codewords: Vec<u32>,
    lookup: Option<Lookup1>,
}

impl Codebook {
    /// Builds a scalar (lookup type 0) codebook whose entry indices are the
    /// values themselves. `weights` ranks entries by expected frequency.
    ///
    /// # Errors
    ///
    /// Returns an error if the entry count is empty or the reservation fails.
    pub fn scalar(dimensions: u16, weights: &[f64]) -> io::Result<Self> {
        if weights.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty codebook"));
        }
        let lengths = huffman_lengths(weights);
        let codewords = make_words(&lengths)?;
        let entries = u32::try_from(weights.len()).unwrap_or(u32::MAX);
        Ok(Self {
            dimensions,
            entries,
            lengths,
            codewords,
            lookup: None,
        })
    }

    /// Builds a dimension-1 lookup-type-1 codebook mapping entry `i` to the
    /// float value `min_value + i * delta_value`. Entry counts above 65535
    /// are rejected because multiplicands are stored in 16 bits.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid sizes or reservation failure.
    pub fn vq_scalar_1d(
        min_value: f32,
        delta_value: f32,
        entry_count: usize,
        weights: &[f64],
    ) -> io::Result<Self> {
        if entry_count == 0 || entry_count > 65_535 || weights.len() != entry_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid VQ codebook size",
            ));
        }
        if !min_value.is_finite() || !delta_value.is_finite() || delta_value <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid VQ quantizer",
            ));
        }
        let lengths = huffman_lengths(weights);
        let codewords = make_words(&lengths)?;
        let entries = u32::try_from(entry_count).unwrap_or(u32::MAX);
        let value_bits = {
            let max_mult = u32::try_from(entry_count.saturating_sub(1)).unwrap_or(u32::MAX);
            crate::bitpack::ilog(max_mult).max(1)
        };
        let mut multiplicands = Vec::new();
        multiplicands
            .try_reserve(entry_count)
            .map_err(io::Error::from)?;
        for i in 0..entry_count {
            multiplicands.push(u16::try_from(i).unwrap_or(u16::MAX));
        }
        Ok(Self {
            dimensions: 1,
            entries,
            lengths,
            codewords,
            lookup: Some(Lookup1 {
                min_value,
                delta_value,
                value_bits,
                multiplicands,
            }),
        })
    }

    /// Number of entries in this codebook.
    #[must_use]
    pub fn entries(&self) -> u32 {
        self.entries
    }

    /// Vector dimension of VQ entries (1 for scalar books used as scalars
    /// here unless the classbook dimension is requested explicitly).
    #[must_use]
    pub fn dimensions(&self) -> u16 {
        self.dimensions
    }

    /// Decoded float value of VQ entry `entry` (dimension-1 books only).
    ///
    /// # Panics
    ///
    /// Panics in debug builds via `debug_assert` if used on a scalar book;
    /// release builds return `0.0`. Callers only query VQ books.
    #[must_use]
    #[allow(
        dead_code,
        reason = "decode-side reuse primitive for the planned fc-audio-demux Vorbis decoder"
    )]
    pub fn vq_value(&self, entry: u32) -> f32 {
        if let Some(lookup) = &self.lookup {
            let mult = lookup
                .multiplicands
                .get(entry as usize)
                .copied()
                .unwrap_or(0);
            crate::bitpack::f32_from_u32(u32::from(mult)) * lookup.delta_value + lookup.min_value
        } else {
            debug_assert!(false, "vq_value on a scalar codebook");
            0.0
        }
    }

    /// Writes an entry's codeword into a packet bitstream.
    ///
    /// # Errors
    ///
    /// Returns an error if growing the packet buffer fails.
    pub fn write_entry(&self, writer: &mut BitWriter, entry: u32) -> io::Result<()> {
        let index = usize::try_from(entry).unwrap_or(usize::MAX);
        let codeword = self.codewords.get(index).copied().unwrap_or(0);
        let length = self.lengths.get(index).copied().unwrap_or(1);
        if length == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unused codebook entry",
            ));
        }
        writer.write_codeword(codeword, length)
    }

    /// Writes this codebook into a setup-header bitstream (Vorbis I §3.2).
    ///
    /// # Errors
    ///
    /// Returns an error if growing the setup buffer fails or the codeword
    /// lengths are not a complete code.
    pub fn write_setup(&self, writer: &mut BitWriter) -> io::Result<()> {
        if !is_complete(&self.lengths) {
            // Single-entry books (length 1) are the one documented exception.
            let used: Vec<u8> = self
                .lengths
                .iter()
                .copied()
                .filter(|&len| len > 0)
                .collect();
            if !(used.len() == 1 && used[0] == 1) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incomplete codebook in setup",
                ));
            }
        }
        writer.write_bits(0x0056_4342, 24)?;
        writer.write_bits(u32::from(self.dimensions), 16)?;
        writer.write_bits(self.entries, 24)?;
        // Unordered, dense codeword length list.
        writer.write_bit(false)?;
        writer.write_bit(false)?;
        for &len in &self.lengths {
            // Every entry is used, so lengths are in 1..=32.
            let stored = u32::from(len.saturating_sub(1));
            writer.write_bits(stored, 5)?;
        }
        match &self.lookup {
            None => writer.write_bits(0, 4),
            Some(lookup) => {
                writer.write_bits(1, 4)?;
                writer.write_bits(float32_pack(lookup.min_value), 32)?;
                writer.write_bits(float32_pack(lookup.delta_value), 32)?;
                writer.write_bits(lookup.value_bits.saturating_sub(1), 4)?;
                writer.write_bit(false)?; // sequence_p = false
                for &mult in &lookup.multiplicands {
                    writer.write_bits(u32::from(mult), lookup.value_bits)?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_words_matches_reference_assignment() -> io::Result<()> {
        let lengths = [2_u8, 4, 4, 4, 4, 2, 3, 3];
        let codewords = make_words(&lengths)?;
        assert_eq!(codewords, vec![0, 4, 5, 6, 7, 2, 6, 7]);
        Ok(())
    }

    #[test]
    fn make_words_rejects_overspecified() {
        assert!(make_words(&[1, 1, 1]).is_err());
    }

    #[test]
    fn make_words_rejects_underspecified() {
        assert!(make_words(&[2, 2]).is_err());
    }

    #[test]
    fn huffman_lengths_are_complete() {
        let weights: Vec<f64> = (0..64).map(|i| 1.0 / f64::from(i + 1)).collect();
        let lengths = huffman_lengths(&weights);
        assert!(
            is_complete(&lengths),
            "lengths {lengths:?} must be complete"
        );
        assert!(lengths.iter().all(|&len| (1..=32).contains(&len)));
    }

    #[test]
    fn float_pack_roundtrips_quantizer_values() {
        for value in [1.0_f32, -8.0, 0.03, -0.24, 2.5, 0.002, 125.0, -4096.0] {
            let roundtripped = float32_unpack(float32_pack(value));
            let tolerance = value.abs().max(1.0) * 1e-6;
            assert!(
                (roundtripped - value).abs() <= tolerance,
                "{value} -> {roundtripped}"
            );
        }
        assert_eq!(float32_pack(0.0), 0);
        assert_eq!(float32_unpack(0), 0.0);
    }

    #[test]
    fn vq_scalar_maps_entries_onto_grid() -> io::Result<()> {
        let weights = [8.0, 4.0, 2.0, 1.0, 1.0, 2.0, 4.0, 8.0];
        // 8 entries would be signed levels -4..3 with delta 0.5 from min -2.
        let book = Codebook::vq_scalar_1d(-2.0, 0.5, 8, &weights)?;
        assert_eq!(book.vq_value(0), -2.0);
        assert_eq!(book.vq_value(7), 1.5);
        Ok(())
    }
}
