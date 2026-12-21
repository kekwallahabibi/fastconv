//! MD5 (RFC 1321) over the unencoded PCM, for the `STREAMINFO` checksum.
//!
//! The round constants are computed at initialization as
//! `floor(|sin(i + 1)| * 2^32)`, exactly as RFC 1321 defines them.

/// Per-round left-rotate amounts: one group of four per 16-round phase,
/// each repeating every four rounds within its phase.
const SHIFTS: [[u32; 4]; 4] = [
    [7, 12, 17, 22],
    [5, 9, 14, 20],
    [4, 11, 16, 23],
    [6, 10, 15, 21],
];

/// Streaming MD5 hasher.
pub(crate) struct Md5 {
    /// Chaining state `A`, `B`, `C`, `D`.
    state: [u32; 4],
    /// Partial block waiting for more input.
    buffer: [u8; 64],
    /// Valid bytes in `buffer`.
    buffer_len: usize,
    /// Total input bytes fed so far.
    total_len: u64,
    /// Round constants `K[0..64]`.
    constants: [u32; 64],
}

impl Md5 {
    /// Creates a hasher with the RFC 1321 initial state.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "RFC 1321 defines K by a floating-point formula that fits u32 by construction"
    )]
    pub(crate) fn new() -> Self {
        let mut constants = [0_u32; 64];
        for (index, slot) in constants.iter_mut().enumerate() {
            let term = ((index + 1) as f64).sin().abs() * 4_294_967_296.0;
            *slot = term.floor() as u32;
        }
        Self {
            state: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476],
            buffer: [0_u8; 64],
            buffer_len: 0,
            total_len: 0,
            constants,
        }
    }

    /// Feeds `data` into the hash.
    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self
            .total_len
            .wrapping_add(u64::try_from(data.len()).unwrap_or(u64::MAX));
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.process_block(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0_u8; 64];
            block.copy_from_slice(&data[..64]);
            self.process_block(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    /// Applies the RFC 1321 padding and returns the 16-byte digest.
    pub(crate) fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0_u8]);
        }
        self.update(&bit_len.to_le_bytes());
        debug_assert_eq!(self.buffer_len, 0);
        let mut digest = [0_u8; 16];
        for (index, word) in self.state.iter().enumerate() {
            digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        digest
    }

    /// Runs the 64 rounds over one 64-byte block.
    fn process_block(&mut self, block: &[u8; 64]) {
        let mut words = [0_u32; 16];
        for (index, word) in words.iter_mut().enumerate() {
            let offset = index * 4;
            *word = u32::from(block[offset])
                | (u32::from(block[offset + 1]) << 8)
                | (u32::from(block[offset + 2]) << 16)
                | (u32::from(block[offset + 3]) << 24);
        }
        let (mut a, mut b, mut c, mut d) =
            (self.state[0], self.state[1], self.state[2], self.state[3]);
        for round in 0..64_usize {
            let (function, input_index) = match round {
                0..=15 => ((b & c) | (!b & d), round),
                16..=31 => ((d & b) | (!d & c), (5 * round + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * round + 5) % 16),
                _ => (c ^ (b | !d), (7 * round) % 16),
            };
            let sum = a
                .wrapping_add(function)
                .wrapping_add(self.constants[round])
                .wrapping_add(words[input_index]);
            let rotated = sum.rotate_left(SHIFTS[round / 16][round % 4]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(rotated);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

#[cfg(test)]
mod tests {
    use super::Md5;

    fn hex_of(digest: [u8; 16]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for byte in digest {
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0xF)]));
        }
        out
    }

    fn digest_hex(data: &[u8]) -> String {
        let mut hasher = Md5::new();
        hasher.update(data);
        hex_of(hasher.finalize())
    }

    #[test]
    fn matches_rfc1321_test_suite() {
        assert_eq!(digest_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(digest_hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(digest_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            digest_hex(b"message digest"),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            digest_hex(b"The quick brown fox jumps over the lazy dog"),
            "9e107d9d372bb6826bd81d3542a419d6"
        );
    }

    #[test]
    fn streaming_matches_one_shot_across_block_boundaries() {
        let data: Vec<u8> = (0..200_u32).map(|value| (value % 251) as u8).collect();
        let expected = digest_hex(&data);
        for split in [1_usize, 63, 64, 65, 127, 128] {
            let mut hasher = Md5::new();
            hasher.update(&data[..split]);
            hasher.update(&data[split..]);
            let out = hex_of(hasher.finalize());
            assert_eq!(out, expected, "split {split}");
        }
    }
}
