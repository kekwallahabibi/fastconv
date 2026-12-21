//! CRC-8 and CRC-16 for FLAC frame headers and trailers (RFC 9639).
//!
//! Both checksums are MSB-first with initial value 0 and no final XOR:
//! CRC-8 uses polynomial `0x07`, CRC-16 uses `0x8005`. Lookup tables are
//! generated at compile time.

/// Builds the CRC-8 table for polynomial `0x07`.
const fn build_crc8_table() -> [u8; 256] {
    let mut table = [0_u8; 256];
    let mut index = 0_u8;
    let mut slot = 0_usize;
    loop {
        let mut crc = index;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[slot] = crc;
        slot += 1;
        let (next, overflow) = index.overflowing_add(1);
        if overflow {
            break;
        }
        index = next;
    }
    table
}

/// Builds the CRC-16 table for polynomial `0x8005`.
const fn build_crc16_table() -> [u16; 256] {
    let mut table = [0_u16; 256];
    let mut index = 0_u8;
    let mut slot = 0_usize;
    loop {
        let mut crc = u16::from_le_bytes([0, index]);
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[slot] = crc;
        slot += 1;
        let (next, overflow) = index.overflowing_add(1);
        if overflow {
            break;
        }
        index = next;
    }
    table
}

const CRC8_TABLE: [u8; 256] = build_crc8_table();
const CRC16_TABLE: [u16; 256] = build_crc16_table();

/// Folds `data` into an in-progress CRC-8.
pub(crate) fn crc8_update(mut crc: u8, data: &[u8]) -> u8 {
    for &byte in data {
        crc = CRC8_TABLE[usize::from(crc ^ byte)];
    }
    crc
}

/// CRC-8 (polynomial `0x07`, initial value 0) of one buffer.
pub(crate) fn crc8(data: &[u8]) -> u8 {
    crc8_update(0, data)
}

/// Folds `data` into an in-progress CRC-16.
pub(crate) fn crc16_update(mut crc: u16, data: &[u8]) -> u16 {
    for &byte in data {
        let top = u8::try_from(crc >> 8).unwrap_or(0);
        let index = usize::from(top ^ byte);
        crc = (crc << 8) ^ CRC16_TABLE[index];
    }
    crc
}

/// CRC-16 (polynomial `0x8005`, initial value 0) of one buffer.
pub(crate) fn crc16(data: &[u8]) -> u16 {
    crc16_update(0, data)
}

#[cfg(test)]
mod tests {
    use super::{crc8, crc8_update, crc16, crc16_update};

    #[test]
    fn crc8_matches_standard_check_value() {
        // CRC-8/SMBUS check value for "123456789".
        assert_eq!(crc8(b"123456789"), 0xF4);
        assert_eq!(crc8(b""), 0);
    }

    #[test]
    fn crc16_incremental_updates_match_one_shot() {
        let data = b"\xFF\xF8\x00hello flac frame";
        let split = 5;
        assert_eq!(
            crc16_update(crc16_update(0, &data[..split]), &data[split..]),
            crc16(data)
        );
        assert_eq!(crc16(b""), 0);
    }

    #[test]
    fn crc8_incremental_updates_match_one_shot() {
        let data = b"\xFF\xF8\x00hello flac frame";
        let split = 5;
        assert_eq!(
            crc8_update(crc8_update(0, &data[..split]), &data[split..]),
            crc8(data)
        );
    }
}
