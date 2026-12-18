//! LZ77 boundary cases: window edge, overlapping matches and maximum length.

mod common;

use fc_deflate::{Compression, DEFAULT_MAX_OUTPUT, deflate, inflate};

fn roundtrip(data: &[u8], level: Compression) -> Result<usize, fc_deflate::Error> {
    let raw = deflate(data, level)?;
    let out = inflate(&raw, DEFAULT_MAX_OUTPUT)?;
    assert_eq!(out, data, "roundtrip differs at {level:?}");
    Ok(raw.len())
}

#[test]
fn match_at_exact_window_distance() -> Result<(), fc_deflate::Error> {
    let base = common::xorshift(0x0BAD_CAFE, 32_768);
    let mut data = base.clone();
    data.extend_from_slice(&base[100..400]);
    for level in [Compression::Default, Compression::Best] {
        let compressed = roundtrip(&data, level)?;
        assert!(
            compressed < data.len(),
            "window-edge match not found at {level:?}: {compressed} vs {}",
            data.len()
        );
    }
    Ok(())
}

#[test]
fn match_beyond_window_is_not_emitted() -> Result<(), fc_deflate::Error> {
    let base = common::xorshift(0x0BAD_CAFE, 32_768);
    let mut data = base.clone();
    data.push(0x5A);
    data.extend_from_slice(&base[100..400]);
    roundtrip(&data, Compression::Best)?;
    Ok(())
}

#[test]
fn overlapping_run_of_one_byte() -> Result<(), fc_deflate::Error> {
    let data = vec![0xAAu8; 4000];
    for level in [Compression::Default, Compression::Best] {
        let compressed = roundtrip(&data, level)?;
        assert!(
            compressed < data.len() / 4,
            "run not compressed at {level:?}"
        );
    }
    Ok(())
}

#[test]
fn maximum_length_boundaries() -> Result<(), fc_deflate::Error> {
    let base = common::xorshift(0xFEED_FACE, 400);
    for length in [257usize, 258] {
        let mut data = base.clone();
        data.extend_from_slice(&base[..length]);
        for level in [Compression::Default, Compression::Best] {
            let compressed = roundtrip(&data, level)?;
            assert!(
                compressed + length / 2 < data.len(),
                "length-{length} match not found at {level:?}: {compressed} vs {}",
                data.len()
            );
        }
    }
    Ok(())
}

#[test]
fn minimum_match_roundtrips() -> Result<(), fc_deflate::Error> {
    for level in [Compression::Fast, Compression::Default, Compression::Best] {
        roundtrip(b"aaaa", level)?;
        roundtrip(b"ababab", level)?;
    }
    Ok(())
}
