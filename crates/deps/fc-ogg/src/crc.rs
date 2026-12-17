//! CRC-32 exactly as Ogg specifies it.
//!
//! Ogg uses a non-reflected CRC: polynomial `0x04C1_1DB7`, initial value 0 and
//! no final XOR (RFC 3533, section 6). This module folds one byte at a time,
//! eight polynomial divisions per byte, so it needs no 1 KiB lookup table.

/// The Ogg CRC polynomial, without its implicit `x^32` term.
const POLYNOMIAL: u32 = 0x04C1_1DB7;

/// Folds `data` into an in-progress Ogg CRC.
///
/// Pass 0 to start a new checksum, or the previous return value to continue
/// over a discontiguous buffer (the writer feeds header, lacing table and body
/// separately).
pub(crate) fn update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 == 0 {
                crc << 1
            } else {
                (crc << 1) ^ POLYNOMIAL
            };
        }
    }
    crc
}

/// Ogg CRC of one contiguous buffer.
#[cfg(test)]
pub(crate) fn checksum(data: &[u8]) -> u32 {
    update(0, data)
}

#[cfg(test)]
mod tests {
    use super::{POLYNOMIAL, checksum, update};

    /// Independent oracle: classic polynomial long division of
    /// `message * x^32` by the generator, most-significant bit first. Different
    /// loop structure from the byte-wise implementation under test.
    fn long_division(data: &[u8]) -> u32 {
        let mut remainder = 0_u32;
        let bits = data
            .iter()
            .flat_map(|&byte| (0..8).rev().map(move |bit| (byte >> bit) & 1))
            // CRC appends 32 zero bits to the message before dividing.
            .chain(std::iter::repeat_n(0_u8, 32));
        for bit in bits {
            let next = u32::from(bit);
            let carry = remainder >> 31;
            remainder = (remainder << 1) | next;
            if carry == 1 {
                remainder ^= POLYNOMIAL;
            }
        }
        remainder
    }

    #[test]
    fn ogg_matches_polynomial_long_division() {
        for data in [
            b"".as_slice(),
            b"123456789".as_slice(),
            b"OggS".as_slice(),
            &[0xFF; 64],
            &[0x00; 64],
        ] {
            assert_eq!(checksum(data), long_division(data), "{data:02X?}");
        }
    }

    #[test]
    fn ogg_polynomial_is_divisible_by_itself() {
        // The generator polynomial including its x^32 term, followed by the 32
        // zero bits CRC appends, is an exact multiple of the generator, so the
        // remainder is zero. This known answer does not depend on either
        // implementation.
        assert_eq!(checksum(&[0x01, 0x04, 0xC1, 0x1D, 0xB7]), 0);
    }

    #[test]
    fn ogg_incremental_updates_match_one_shot() {
        let data = b"OggS\x00\x02see the incremental CRC agree";
        let split = 7;
        let incremental = update(update(0, &data[..split]), &data[split..]);
        assert_eq!(incremental, checksum(data));
    }
}
