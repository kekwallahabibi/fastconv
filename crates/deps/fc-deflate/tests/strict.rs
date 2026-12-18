//! Strictness: corrupt and truncated streams map to the documented errors
//! and never panic.

mod common;

use fc_deflate::{Compression, Error, deflate, inflate, zlib_compress, zlib_decompress};

/// `BFINAL=1, BTYPE=3` (reserved).
const BTYPE3: &str = "07";
/// Stored block, `LEN=3`, `NLEN=0xFFFD` (not the one's complement).
const BAD_NLEN: &str = "010300fdff";
/// Fixed block: literal `'a'`, then length 3 at distance 2 with one byte out.
const DIST_TOO_FAR: &str = "4b0442";
/// Dynamic header whose code-length tree is oversubscribed.
const OVERSUBSCRIBED: &str = "05009204";
/// Dynamic header whose first code-length symbol is a repeat with no history.
const REPEAT16_FIRST: &str = "05001200";
/// Dynamic header whose repeat code 16 follows a zero code length (valid:
/// the repeat copies the zero) and whose payload is empty.
const REPEAT16_AFTER_ZERO: &str = "05c005090000000020e2ff6705";
/// Dynamic header declaring 32 distance lengths (entries 30/31 reserved, zero
/// and unused) with a single one-bit end-of-block code and no output.
const DIST_COUNT_32: &str = "05df81000000000090ff6b2b00";
/// python3 zlib level 9 compression of one MiB of zero bytes (1039 bytes).
const ZERO_BOMB: &str = "78daedc13101000000c2a0f54f6d085fa000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003e0300f00001";

#[test]
fn rejects_reserved_block_type() {
    assert!(matches!(
        inflate(&common::hex(BTYPE3), 1024),
        Err(Error::InvalidBlockType)
    ));
}

#[test]
fn rejects_bad_stored_length() {
    assert!(matches!(
        inflate(&common::hex(BAD_NLEN), 1024),
        Err(Error::InvalidStoredLength)
    ));
}

#[test]
fn rejects_distance_too_far() {
    assert!(matches!(
        inflate(&common::hex(DIST_TOO_FAR), 1024),
        Err(Error::InvalidDistanceTooFar)
    ));
}

#[test]
fn rejects_oversubscribed_tree() {
    assert!(matches!(
        inflate(&common::hex(OVERSUBSCRIBED), 1024),
        Err(Error::InvalidCode)
    ));
}

#[test]
fn rejects_repeat_without_history() {
    assert!(matches!(
        inflate(&common::hex(REPEAT16_FIRST), 1024),
        Err(Error::InvalidCode)
    ));
}

/// Wraps a raw stream in zlib framing with the Adler-32 of empty output.
fn framed_empty(raw: &str) -> Vec<u8> {
    let mut framed = common::hex("7801");
    framed.extend_from_slice(&common::hex(raw));
    framed.extend_from_slice(&[0, 0, 0, 1]);
    framed
}

#[test]
fn accepts_repeat16_after_zero_length() -> Result<(), Error> {
    assert_eq!(
        inflate(&common::hex(REPEAT16_AFTER_ZERO), 1024)?,
        Vec::<u8>::new()
    );
    assert_eq!(
        zlib_decompress(&framed_empty(REPEAT16_AFTER_ZERO), 1024)?,
        Vec::<u8>::new()
    );
    Ok(())
}

#[test]
fn accepts_32_distance_lengths_in_header() -> Result<(), Error> {
    assert_eq!(
        inflate(&common::hex(DIST_COUNT_32), 1024)?,
        Vec::<u8>::new()
    );
    assert_eq!(
        zlib_decompress(&framed_empty(DIST_COUNT_32), 1024)?,
        Vec::<u8>::new()
    );
    Ok(())
}

#[test]
fn rejects_bad_zlib_headers() {
    // FCHECK not a multiple of 31.
    assert!(matches!(
        zlib_decompress(&common::hex("7800"), 1024),
        Err(Error::InvalidZlibHeader)
    ));
    // CINFO = 8 (> 7) with a valid FCHECK.
    assert!(matches!(
        zlib_decompress(&common::hex("881c"), 1024),
        Err(Error::InvalidZlibHeader)
    ));
    // FDICT set with a valid FCHECK.
    assert!(matches!(
        zlib_decompress(&common::hex("7820"), 1024),
        Err(Error::UnsupportedZlibHeader)
    ));
    // No header at all.
    assert!(matches!(zlib_decompress(&[], 1024), Err(Error::Truncated)));
}

#[test]
fn rejects_flipped_adler_trailer() -> Result<(), Error> {
    let data = common::english();
    let mut framed = zlib_compress(&data, Compression::Default)?;
    let last = framed.len() - 1;
    framed[last] ^= 0xFF;
    assert!(matches!(
        zlib_decompress(&framed, 1024 * 1024),
        Err(Error::ChecksumMismatch)
    ));
    Ok(())
}

#[test]
fn rejects_missing_zlib_trailer() -> Result<(), Error> {
    let data = common::english();
    let framed = zlib_compress(&data, Compression::Default)?;
    let cut = framed.len() - 4;
    assert!(matches!(
        zlib_decompress(&framed[..cut], 1024 * 1024),
        Err(Error::Truncated)
    ));
    Ok(())
}

#[test]
fn every_byte_flip_stays_within_the_cap() -> Result<(), Error> {
    let data = common::english();
    let raw = deflate(&data, Compression::Default)?;
    for index in 0..raw.len() {
        for flip in [0x01u8, 0x80] {
            let mut corrupted = raw.clone();
            corrupted[index] ^= flip;
            // A flip can yield another structurally valid stream; the output
            // cap must still hold and nothing may panic.
            if let Ok(out) = inflate(&corrupted, 1024 * 1024) {
                assert!(out.len() <= 1024 * 1024, "cap violated at byte {index}");
                assert!(
                    matches!(inflate(&corrupted, 1024 * 1024), Ok(ref again) if again.len() == out.len()),
                    "non-deterministic decode at byte {index}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn every_raw_prefix_is_truncated_or_exact() -> Result<(), Error> {
    let data = common::abc_repeat();
    let raw = deflate(&data, Compression::Default)?;
    let mut errors = 0;
    for cut in 0..raw.len() {
        match inflate(&raw[..cut], 1024 * 1024) {
            Ok(out) => assert_eq!(out, data, "prefix {cut} decoded wrong bytes"),
            Err(_) => errors += 1,
        }
    }
    assert!(
        errors >= raw.len() - 1,
        "only {errors} of {} prefixes errored",
        raw.len()
    );
    Ok(())
}

#[test]
fn every_zlib_prefix_errors() -> Result<(), Error> {
    let data = common::abc_repeat();
    let framed = zlib_compress(&data, Compression::Default)?;
    for cut in 0..framed.len() {
        assert!(
            zlib_decompress(&framed[..cut], 1024 * 1024).is_err(),
            "zlib prefix {cut} of {} decoded",
            framed.len()
        );
    }
    Ok(())
}

#[test]
fn max_output_caps_output() -> Result<(), Error> {
    let data = common::patterned(100_000);
    let raw = deflate(&data, Compression::Default)?;
    assert!(matches!(inflate(&raw, 99_999), Err(Error::OutputTooLarge)));
    // Exactly the output size is allowed.
    assert_eq!(inflate(&raw, 100_000)?, data);
    Ok(())
}

#[test]
fn bomb_hits_cap_without_huge_allocation() {
    let result = zlib_decompress(&common::hex(ZERO_BOMB), 10);
    assert!(matches!(result, Err(Error::OutputTooLarge)));
}

#[test]
fn max_output_zero_on_empty_stream() -> Result<(), Error> {
    // A valid empty stream produces no output, so a zero cap is fine.
    let raw = deflate(&[], Compression::Default)?;
    assert_eq!(inflate(&raw, 0)?, Vec::<u8>::new());
    let framed = zlib_compress(&[], Compression::Default)?;
    assert_eq!(zlib_decompress(&framed, 0)?, Vec::<u8>::new());
    // Anything non-empty overflows a zero cap.
    let raw = deflate(b"x", Compression::Default)?;
    assert!(matches!(inflate(&raw, 0), Err(Error::OutputTooLarge)));
    Ok(())
}
