//! Roundtrip, ratio-bar and stored-fallback tests for our encoder.

mod common;

use fc_deflate::{
    Compression, DEFAULT_MAX_OUTPUT, Error, deflate, inflate, zlib_compress, zlib_decompress,
};

const LEVELS: [Compression; 4] = [
    Compression::Stored,
    Compression::Fast,
    Compression::Default,
    Compression::Best,
];

/// Sizes covering block, stored-chunk and window boundaries.
const SIZES: [usize; 9] = [0, 1, 2, 3, 255, 65_535, 65_536, 100 * 1024, 1024 * 1024];

fn named_corpora() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("empty", Vec::new()),
        ("one_a", b"a".to_vec()),
        ("digits", b"123456789".to_vec()),
        ("abc_repeat", common::abc_repeat()),
        ("english", common::english()),
        ("random", common::random_block()),
        ("png_like", common::png_like()),
    ]
}

#[test]
fn roundtrip_named_corpora() -> Result<(), Error> {
    for level in LEVELS {
        for (name, data) in named_corpora() {
            let raw = deflate(&data, level)?;
            assert_eq!(
                inflate(&raw, DEFAULT_MAX_OUTPUT)?,
                data,
                "raw {name} at {level:?}"
            );
            let framed = zlib_compress(&data, level)?;
            assert_eq!(
                zlib_decompress(&framed, DEFAULT_MAX_OUTPUT)?,
                data,
                "zlib {name} at {level:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn roundtrip_size_sweep() -> Result<(), Error> {
    for level in LEVELS {
        for size in SIZES {
            let data = common::patterned(size);
            let raw = deflate(&data, level)?;
            assert_eq!(
                inflate(&raw, DEFAULT_MAX_OUTPUT)?,
                data,
                "raw sweep {size} at {level:?}"
            );
            let framed = zlib_compress(&data, level)?;
            assert_eq!(
                zlib_decompress(&framed, DEFAULT_MAX_OUTPUT)?,
                data,
                "zlib sweep {size} at {level:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn roundtrip_incompressible() -> Result<(), Error> {
    for size in [1usize, 1000, 65_535, 65_536, 200_000] {
        let data = common::xorshift(0xDEAD_BEEF, size);
        for level in LEVELS {
            let raw = deflate(&data, level)?;
            assert_eq!(
                inflate(&raw, DEFAULT_MAX_OUTPUT)?,
                data,
                "{size} at {level:?}"
            );
            // Stored fallback: never expand by more than block headers.
            assert!(
                raw.len() <= data.len() + data.len() / 1000 + 16,
                "{size} at {level:?} expanded to {}",
                raw.len()
            );
        }
    }
    Ok(())
}

#[test]
fn stored_output_is_exact() -> Result<(), Error> {
    for size in [0usize, 1, 65_535, 65_536, 100_000] {
        let data = common::patterned(size);
        let raw = deflate(&data, Compression::Stored)?;
        let blocks = size.div_ceil(65_535).max(1);
        assert_eq!(raw.len(), size + 5 * blocks);
    }
    Ok(())
}

/// Size of the embedded python-zlib vector for `(corpus, level, raw)`.
fn oracle_size(corpus: &str, level: u32) -> Option<usize> {
    include_str!("vectors/oracle.txt")
        .lines()
        .find(|line| line.starts_with(&format!("{corpus} {level} default raw ")))
        .and_then(|line| line.split_whitespace().nth(4))
        .map(|hex| hex.len() / 2)
}

#[test]
fn ratio_bars_against_python_zlib() -> Result<(), String> {
    let corpora: [(&str, Vec<u8>); 3] = [
        ("english", common::english()),
        ("abc_repeat", common::abc_repeat()),
        ("png_like", common::png_like()),
    ];
    for (name, data) in corpora {
        let fast = deflate(&data, Compression::Fast).map_err(|error| error.to_string())?;
        let default = deflate(&data, Compression::Default).map_err(|error| error.to_string())?;
        let best = deflate(&data, Compression::Best).map_err(|error| error.to_string())?;
        let python1 =
            oracle_size(name, 1).ok_or_else(|| format!("missing level-1 vector for {name}"))?;
        let python6 =
            oracle_size(name, 6).ok_or_else(|| format!("missing level-6 vector for {name}"))?;
        let python9 =
            oracle_size(name, 9).ok_or_else(|| format!("missing level-9 vector for {name}"))?;
        assert!(
            fast.len() * 100 <= python1 * 125,
            "Fast {name}: {} vs python {python1}",
            fast.len()
        );
        assert!(
            default.len() * 100 <= python6 * 110,
            "Default {name}: {} vs python {python6}",
            default.len()
        );
        assert!(
            best.len() * 100 <= python9 * 108,
            "Best {name}: {} vs python {python9}",
            best.len()
        );
        assert!(
            best.len() * 100 <= default.len() * 101,
            "Best {name}: {} vs Default {}",
            best.len(),
            default.len()
        );
    }
    Ok(())
}

/// Regression for the Fast level emitting fixed-Huffman blocks only: on real
/// text that blew the 1.25x bar versus python zlib level 1 (about 1.44x), even
/// though Fast's greedy tokenization was fine.
///
/// `PYTHON_L1` is the size of the raw DEFLATE stream produced on 2026-12-18 by
/// python3 zlib 1.3, `zlib.compressobj(1, zlib.DEFLATED, -15, 8,
/// zlib.Z_DEFAULT_STRATEGY)`, over `common::word_text()` and
/// `common::patterned(64 * 1024)` (exact generators documented next to them).
#[test]
fn fast_ratio_regression() -> Result<(), String> {
    const PYTHON_L1: [(&str, usize); 2] = [("word_text", 16407), ("patterned_64k", 8953)];
    let corpora: [(&str, Vec<u8>); 2] = [
        ("word_text", common::word_text()),
        ("patterned_64k", common::patterned(64 * 1024)),
    ];
    for ((name, data), (constant_name, python1)) in corpora.into_iter().zip(PYTHON_L1) {
        assert_eq!(name, constant_name);
        let fast = deflate(&data, Compression::Fast).map_err(|error| error.to_string())?;
        assert_eq!(
            inflate(&fast, DEFAULT_MAX_OUTPUT).map_err(|error| error.to_string())?,
            data,
            "Fast {name} roundtrip"
        );
        assert!(
            fast.len() * 100 <= python1 * 125,
            "Fast {name}: {} vs python {python1}",
            fast.len()
        );
    }
    Ok(())
}
