//! Per-block compression: `None`, `LZW`, `Deflate` and `PackBits` drains.
//!
//! `PackBits` (TIFF 6.0 section 9) is byte oriented: a header byte `n` in
//! `0..=127` introduces a literal run of `n + 1` bytes, `128` is a no-op and
//! `129..=255` repeats the next byte `257 - n` times.

use crate::Error;

/// Decompresses one strip or tile whose decompressed length is known.
pub(crate) fn decompress_block(
    compression: u16,
    data: &[u8],
    expected: usize,
) -> Result<Vec<u8>, Error> {
    match compression {
        1 => {
            if data.len() != expected {
                return Err(Error::invalid("uncompressed block length mismatch"));
            }
            Ok(data.to_vec())
        }
        5 => {
            let decoded = fc_lzw::decode(data, 8, fc_lzw::Flavor::Tiff, expected)?;
            check_exact_length(decoded, expected)
        }
        8 | 32946 => {
            let decoded = fc_deflate::zlib_decompress(data, expected)?;
            check_exact_length(decoded, expected)
        }
        32773 => packbits_decode(data, expected),
        other => Err(Error::UnsupportedCompression(other)),
    }
}

fn check_exact_length(decoded: Vec<u8>, expected: usize) -> Result<Vec<u8>, Error> {
    if decoded.len() == expected {
        Ok(decoded)
    } else {
        Err(Error::invalid("decompressed block length mismatch"))
    }
}

/// Decodes `PackBits` bytes, requiring the output and the input to end together.
pub(crate) fn packbits_decode(data: &[u8], expected: usize) -> Result<Vec<u8>, Error> {
    let mut output =
        Vec::with_capacity(expected.min(data.len().saturating_mul(2).saturating_add(16)));
    let mut index = 0_usize;
    while output.len() < expected {
        let Some(&header) = data.get(index) else {
            return Err(Error::Truncated);
        };
        index += 1;
        match header {
            0..=127 => {
                let count = usize::from(header) + 1;
                let remaining = expected
                    .checked_sub(output.len())
                    .ok_or_else(|| Error::invalid("PackBits output overflow"))?;
                if count > remaining {
                    return Err(Error::invalid("PackBits literal run exceeds block"));
                }
                let end = index
                    .checked_add(count)
                    .ok_or_else(|| Error::invalid("PackBits input overflow"))?;
                let literal = data.get(index..end).ok_or(Error::Truncated)?;
                output.extend_from_slice(literal);
                index = end;
            }
            128 => {}
            _ => {
                let count = 257_usize.saturating_sub(usize::from(header));
                let remaining = expected
                    .checked_sub(output.len())
                    .ok_or_else(|| Error::invalid("PackBits output overflow"))?;
                if count > remaining {
                    return Err(Error::invalid("PackBits repeat run exceeds block"));
                }
                let Some(&byte) = data.get(index) else {
                    return Err(Error::Truncated);
                };
                index += 1;
                let end = output.len() + count;
                output.resize(end, byte);
            }
        }
    }
    if index != data.len()
        && !data
            .get(index..)
            .is_some_and(|trailing| trailing.iter().all(|byte| *byte == 128))
    {
        return Err(Error::invalid("PackBits stream has trailing bytes"));
    }
    Ok(output)
}

/// Encodes `PackBits` bytes: runs of at least three identical bytes become
/// repeats, everything else is emitted as literal runs of at most 128 bytes.
pub(crate) fn packbits_encode(data: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(
        data.len()
            .saturating_add(data.len() / 128)
            .saturating_add(1),
    );
    let mut literal_start = 0_usize;
    let mut index = 0_usize;
    while index < data.len() {
        let Some(&byte) = data.get(index) else {
            break;
        };
        let mut run_end = index + 1;
        while run_end < data.len() && data.get(run_end) == Some(&byte) {
            run_end += 1;
        }
        let run = run_end - index;
        if run >= 3 {
            flush_literals(&mut output, &data[literal_start..index]);
            let mut remaining = run;
            while remaining >= 3 {
                let take = remaining.min(128);
                let header = u8::try_from(257_usize.saturating_sub(take)).unwrap_or(129);
                output.push(header);
                output.push(byte);
                remaining -= take;
                index += take;
            }
            literal_start = index;
        } else {
            index = run_end;
        }
    }
    flush_literals(&mut output, &data[literal_start..]);
    output
}

fn flush_literals(output: &mut Vec<u8>, literals: &[u8]) {
    for chunk in literals.chunks(128) {
        let header = u8::try_from(chunk.len().saturating_sub(1)).unwrap_or(127);
        output.push(header);
        output.extend_from_slice(chunk);
    }
}
