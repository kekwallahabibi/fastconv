//! RFC 1951 inflate and RFC 1950 zlib decompression.

use crate::Error;
use crate::bits::{BitReader, check_output};
use crate::checksum::adler32;
use crate::huffman::{DecodeTable, Incomplete, decode_table};

/// Base length for literal/length symbols 257..=285 (RFC 1951 §3.2.5).
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for literal/length symbols 257..=285.
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distance for distance symbols 0..=29 (RFC 1951 §3.2.5).
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for distance symbols 0..=29.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Order in which dynamic-block code-length code lengths are transmitted.
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Largest literal/length alphabet RFC 1951 defines.
const MAX_LITLEN: usize = 286;

/// Largest distance alphabet a dynamic header may declare (RFC 1951 §3.2.7
/// allows 1..=32; entries 30 and 31 are reserved and never valid in payloads).
const MAX_DIST_HEADER: usize = 32;

/// Inflates a raw RFC 1951 stream, ignoring bytes after the final block.
///
/// # Errors
///
/// Returns [`Error::OutputTooLarge`] when the output would exceed
/// `max_output`, and the corresponding [`Error`] for truncated, malformed or
/// invalid streams.
pub fn inflate(input: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    inflate_impl(input, max_output).map(|(output, _consumed)| output)
}

/// Inflates and also reports how many input bytes the stream consumed.
pub(crate) fn inflate_impl(input: &[u8], max_output: usize) -> Result<(Vec<u8>, usize), Error> {
    let capacity = input
        .len()
        .saturating_mul(3)
        .saturating_add(64)
        .min(max_output);
    let mut out = Vec::with_capacity(capacity);
    let mut reader = BitReader::new(input);
    let fixed = FixedTables::new()?;
    loop {
        let final_block = reader.read(1)? == 1;
        match reader.read(2)? {
            0 => stored_block(&mut reader, &mut out, max_output)?,
            1 => decode_block(
                &mut reader,
                &mut out,
                &fixed.litlen,
                &fixed.dist,
                max_output,
            )?,
            2 => {
                let (litlen, dist) = dynamic_tables(&mut reader)?;
                decode_block(&mut reader, &mut out, &litlen, &dist, max_output)?;
            }
            _ => return Err(Error::InvalidBlockType),
        }
        if final_block {
            return Ok((out, reader.bytes_consumed()));
        }
    }
}

/// Fixed Huffman tables from RFC 1951 §3.2.6.
struct FixedTables {
    litlen: DecodeTable,
    dist: DecodeTable,
}

impl FixedTables {
    fn new() -> Result<Self, Error> {
        let mut litlen_lengths = [0u8; 288];
        for (symbol, len) in litlen_lengths.iter_mut().enumerate() {
            *len = match symbol {
                144..=255 => 9,
                256..=279 => 7,
                _ => 8,
            };
        }
        let dist_lengths = [5u8; 32];
        Ok(Self {
            litlen: decode_table(&litlen_lengths, 15, Incomplete::Forbid)?,
            dist: decode_table(&dist_lengths, 15, Incomplete::Forbid)?,
        })
    }
}

/// Decodes a stored block (BTYPE 0).
fn stored_block(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Result<(), Error> {
    reader.align_to_byte();
    let len = reader.read(16)?;
    let nlen = reader.read(16)?;
    if len ^ nlen != 0xFFFF {
        return Err(Error::InvalidStoredLength);
    }
    let len = usize::try_from(len).map_err(|_| Error::InvalidStoredLength)?;
    reader.copy_aligned_bytes(out, len, max_output)
}

/// Decodes literal/length and distance symbols until end-of-block.
fn decode_block(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    litlen: &DecodeTable,
    dist: &DecodeTable,
    max_output: usize,
) -> Result<(), Error> {
    loop {
        let symbol = litlen.decode(reader)?;
        match symbol {
            0..=255 => {
                if out.len() >= max_output {
                    return Err(Error::OutputTooLarge);
                }
                let byte = u8::try_from(symbol).map_err(|_| Error::InvalidCode)?;
                out.push(byte);
            }
            256 => return Ok(()),
            _ => {
                let index = usize::from(symbol - 257);
                let Some((&base, &extra)) = LENGTH_BASE.get(index).zip(LENGTH_EXTRA.get(index))
                else {
                    return Err(Error::InvalidCode);
                };
                let length = u32::from(base) + reader.read(u32::from(extra))?;
                let dist_symbol = dist.decode(reader)?;
                let dist_index = usize::from(dist_symbol);
                let Some((&dist_base, &dist_extra)) =
                    DIST_BASE.get(dist_index).zip(DIST_EXTRA.get(dist_index))
                else {
                    return Err(Error::InvalidCode);
                };
                let distance = u32::from(dist_base) + reader.read(u32::from(dist_extra))?;
                copy_match(out, distance, length, max_output)?;
            }
        }
    }
}

/// Appends a back-reference, honouring overlap and the output cap.
fn copy_match(
    out: &mut Vec<u8>,
    distance: u32,
    length: u32,
    max_output: usize,
) -> Result<(), Error> {
    let distance = usize::try_from(distance).map_err(|_| Error::InvalidDistanceTooFar)?;
    let length = usize::try_from(length).map_err(|_| Error::InvalidCode)?;
    if distance == 0 || distance > out.len() {
        return Err(Error::InvalidDistanceTooFar);
    }
    check_output(max_output, out.len(), length)?;
    let start = out.len() - distance;
    let mut remaining = length;
    while remaining > 0 {
        // A chunk no longer than the distance is fully present, so copying it
        // from the same start reproduces the byte-by-byte overlap semantics.
        let chunk = remaining.min(distance);
        out.extend_from_within(start..start + chunk);
        remaining -= chunk;
    }
    Ok(())
}

/// Reads a dynamic block header (RFC 1951 §3.2.7) and builds both tables.
fn dynamic_tables(reader: &mut BitReader<'_>) -> Result<(DecodeTable, DecodeTable), Error> {
    let litlen_count = reader.read(5)? as usize + 257;
    let dist_count = reader.read(5)? as usize + 1;
    let code_length_count = reader.read(4)? as usize + 4;
    if litlen_count > MAX_LITLEN || dist_count > MAX_DIST_HEADER {
        return Err(Error::InvalidCode);
    }
    let mut code_lengths = [0u8; 19];
    for &symbol in CODE_LENGTH_ORDER.iter().take(code_length_count) {
        code_lengths[symbol] = u8::try_from(reader.read(3)?).map_err(|_| Error::InvalidCode)?;
    }
    let code_length_table = decode_table(&code_lengths, 7, Incomplete::Forbid)?;

    let total = litlen_count + dist_count;
    let mut lengths = vec![0u8; total];
    let mut index = 0;
    while index < total {
        let symbol = code_length_table.decode(reader)?;
        match symbol {
            0..=15 => {
                lengths[index] = u8::try_from(symbol).map_err(|_| Error::InvalidCode)?;
                index += 1;
            }
            16 => {
                let Some(&previous) = index.checked_sub(1).and_then(|i| lengths.get(i)) else {
                    return Err(Error::InvalidCode);
                };
                let repeat = reader.read(2)? as usize + 3;
                if repeat > total - index {
                    return Err(Error::InvalidCode);
                }
                for _ in 0..repeat {
                    lengths[index] = previous;
                    index += 1;
                }
            }
            17 | 18 => {
                let (extra_bits, base) = if symbol == 17 { (3, 3) } else { (7, 11) };
                let repeat = reader.read(extra_bits)? as usize + base;
                if repeat > total - index {
                    return Err(Error::InvalidCode);
                }
                index += repeat;
            }
            _ => return Err(Error::InvalidCode),
        }
    }

    let (litlen_lengths, dist_lengths) = lengths.split_at(litlen_count);
    if litlen_lengths.get(256).copied().unwrap_or(0) == 0 {
        return Err(Error::InvalidCode);
    }
    let litlen = decode_table(litlen_lengths, 15, Incomplete::AllowSingle)?;
    let dist = decode_table(dist_lengths, 15, Incomplete::AllowSingleOrEmpty)?;
    Ok((litlen, dist))
}

/// Decompresses an RFC 1950 zlib stream, verifying the Adler-32 trailer.
///
/// Extra bytes after the four-byte trailer are rejected with
/// [`Error::InvalidCode`].
///
/// # Errors
///
/// Returns [`Error::InvalidZlibHeader`] or [`Error::UnsupportedZlibHeader`]
/// for bad headers, [`Error::OutputTooLarge`] when the output would exceed
/// `max_output`, [`Error::ChecksumMismatch`] for a wrong Adler-32 trailer and
/// the corresponding [`Error`] for truncated or malformed streams.
pub fn zlib_decompress(input: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    let [cmf, flg, rest @ ..] = input else {
        return Err(Error::Truncated);
    };
    let header = u16::from(*cmf) << 8 | u16::from(*flg);
    if cmf & 0x0F != 8 || cmf >> 4 > 7 || header % 31 != 0 {
        return Err(Error::InvalidZlibHeader);
    }
    if flg & 0x20 != 0 {
        return Err(Error::UnsupportedZlibHeader);
    }
    let (out, consumed) = inflate_impl(rest, max_output)?;
    let trailer = rest.get(consumed..).ok_or(Error::Truncated)?;
    let Some((&adler, extra)) = trailer.split_first_chunk::<4>() else {
        return Err(Error::Truncated);
    };
    if u32::from_be_bytes(adler) != adler32(&out) {
        return Err(Error::ChecksumMismatch);
    }
    if !extra.is_empty() {
        return Err(Error::InvalidCode);
    }
    Ok(out)
}
