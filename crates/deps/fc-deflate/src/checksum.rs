//! CRC-32 (IEEE, slice-by-8) and Adler-32, both with a chaining update.

/// Largest chunk processed by Adler-32 between modulo reductions.
///
/// With 16-bit sums this many bytes keep `b` below `u32::MAX` even for the
/// worst-case all-`0xFF` input (classic `NMAX` from the zlib reference).
const ADLER_CHUNK: usize = 5552;

/// Adler-32 modulus (largest prime below `2^16`).
const ADLER_MOD: u32 = 65521;

/// Reflected IEEE polynomial for CRC-32.
const CRC_POLY: u32 = 0xEDB8_8320;

/// Builds the eight slice-by-8 lookup tables at compile time.
const fn crc_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut index = 0u32;
    while index < 256 {
        let mut crc = index;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ CRC_POLY
            } else {
                crc >> 1
            };
            bit += 1;
        }
        tables[0][index as usize] = crc;
        index += 1;
    }
    let mut slice = 1;
    while slice < 8 {
        let mut index = 0;
        while index < 256 {
            let previous = tables[slice - 1][index];
            tables[slice][index] = (previous >> 8) ^ tables[0][(previous & 0xFF) as usize];
            index += 1;
        }
        slice += 1;
    }
    tables
}

/// Slice-by-8 CRC-32 tables.
static CRC_TABLES: [[u32; 256]; 8] = crc_tables();

/// Continues a CRC-32 (IEEE) over `data`.
///
/// `crc` is a finished CRC as returned by [`crc32`]: the state is inverted on
/// entry and exit, so `crc32_update(crc32(a), b) == crc32(a ++ b)`.
#[must_use]
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut state = !crc;
    let (chunks, remainder) = data.as_chunks::<8>();
    for chunk in chunks {
        let first = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ state;
        let second = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        state = CRC_TABLES[7][(first & 0xFF) as usize]
            ^ CRC_TABLES[6][((first >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[5][((first >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[4][(first >> 24) as usize]
            ^ CRC_TABLES[3][(second & 0xFF) as usize]
            ^ CRC_TABLES[2][((second >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[1][((second >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[0][(second >> 24) as usize];
    }
    for &byte in remainder {
        state = (state >> 8) ^ CRC_TABLES[0][((state ^ u32::from(byte)) & 0xFF) as usize];
    }
    !state
}

/// CRC-32 (IEEE) of `data`; empty input is `0`.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Continues an Adler-32 over `data`.
///
/// `adler` is a finished checksum as returned by [`adler32`], and the sums are
/// reduced modulo 65521, so `adler32_update(adler32(a), b) == adler32(a ++ b)`.
#[must_use]
pub fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    let mut a = adler & 0xFFFF;
    let mut b = adler >> 16;
    for chunk in data.chunks(ADLER_CHUNK) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= ADLER_MOD;
        b %= ADLER_MOD;
    }
    (b << 16) | a
}

/// Adler-32 of `data`; empty input is `1`.
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    adler32_update(1, data)
}
