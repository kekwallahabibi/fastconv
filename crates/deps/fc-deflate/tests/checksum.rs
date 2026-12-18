//! CRC-32 and Adler-32 known vectors plus the chaining laws.

mod common;

use fc_deflate::{adler32, adler32_update, crc32, crc32_update};

#[test]
fn known_vectors() {
    assert_eq!(crc32(b""), 0);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(b"abc"), 0x3524_41C2);
    assert_eq!(crc32(&[0xFF; 32]), 0xFF6C_AB0B);
    assert_eq!(adler32(b""), 1);
    assert_eq!(adler32(b"123456789"), 0x091E_01DE);
    assert_eq!(adler32(b"abc"), 0x024D_0127);
    assert_eq!(adler32(&[0xFF; 32]), 0x0E2E_1FE1);
}

#[test]
fn chaining_at_every_split() {
    let mut data = common::english();
    data.extend_from_slice(&common::random_block());
    let whole_crc = crc32(&data);
    let whole_adler = adler32(&data);
    for split in 0..=data.len() {
        let (left, right) = data.split_at(split);
        assert_eq!(
            crc32_update(crc32(left), right),
            whole_crc,
            "crc split {split}"
        );
        assert_eq!(
            adler32_update(adler32(left), right),
            whole_adler,
            "adler split {split}"
        );
    }
    assert_eq!(crc32_update(0, &data), whole_crc);
    assert_eq!(adler32_update(1, &data), whole_adler);
}

#[test]
fn chunked_update_over_the_modulo_chunk() {
    // One MiB crosses Adler's 5552-byte modulo chunk many times.
    let data = common::xorshift(0xDEAD_BEEF, 1024 * 1024);
    let whole_crc = crc32(&data);
    let whole_adler = adler32(&data);
    let mut crc = 0u32;
    let mut adler = 1u32;
    for chunk in data.chunks(777) {
        crc = crc32_update(crc, chunk);
        adler = adler32_update(adler, chunk);
    }
    assert_eq!(crc, whole_crc);
    assert_eq!(adler, whole_adler);
}
