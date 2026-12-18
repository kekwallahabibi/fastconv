//! Shared corpora, deterministic generators and small helpers for the
//! integration tests.
//!
//! Every corpus is generated deterministically so the embedded oracle
//! vectors (compressed with python zlib) can be checked against it.

// This module is compiled into several test binaries and each uses a
// different subset of the helpers, so unused-item warnings are expected.
#![allow(dead_code)]

/// Parses lowercase hex; test literals are known-good.
pub fn hex(text: &str) -> Vec<u8> {
    let (pairs, _odd) = text.as_bytes().as_chunks::<2>();
    pairs
        .iter()
        .map(|pair| (nibble(pair[0]) << 4) | nibble(pair[1]))
        .collect()
}

fn nibble(ascii: u8) -> u8 {
    match ascii {
        b'0'..=b'9' => ascii - b'0',
        b'a'..=b'f' => ascii - b'a' + 10,
        _ => 0,
    }
}

/// 32-bit xorshift generator, used for pseudo-random corpora.
pub fn xorshift(seed: u32, len: usize) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.truncate(len);
    out
}

/// English-like prose paragraph.
pub fn english() -> Vec<u8> {
    const PARAGRAPH: &str = "The quick brown fox jumps over the lazy dog. \
Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump! \
Sphinx of black quartz, judge my vow. The five boxing wizards jump quickly, \
and the public was amazed by their agility. Compression loves repetition: \
the the the and and and of of of to to to in in in. ";
    PARAGRAPH.repeat(4).into_bytes()
}

/// `"abc"` repeated a thousand times.
pub fn abc_repeat() -> Vec<u8> {
    "abc".repeat(1000).into_bytes()
}

/// Varied English-like text, 32 KiB.
///
/// Recipe (mirrored exactly by the python snippet that produced the embedded
/// level-1 sizes): a 1280-word vocabulary is the mixed-radix product of
/// `ONSETS[i % 16]`, `VOWELS[(i / 16) % 5]`, `CODAS[(i / 80) % 16]`;
/// `state = 0x1234_5678`; loop until 32 KiB: `state = xorshift32(state)`
/// (`^= <<13`, `^= >>17`, `^= <<5`), append word `state % 1280`, xorshift
/// again, append `SEPARATORS[state % 5]`.
pub fn word_text() -> Vec<u8> {
    const ONSETS: [&str; 16] = [
        "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v",
    ];
    const VOWELS: [&str; 5] = ["a", "e", "i", "o", "u"];
    const CODAS: [&str; 16] = [
        "", "ck", "d", "g", "l", "m", "n", "p", "r", "s", "t", "x", "ng", "st", "sh", "th",
    ];
    const SEPARATORS: [&str; 5] = [" ", " ", " ", ", ", ".\n"];
    const VOCABULARY: usize = ONSETS.len() * VOWELS.len() * CODAS.len();
    let mut state = 0x1234_5678u32;
    let mut out = Vec::new();
    while out.len() < 32 * 1024 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let index = state as usize % VOCABULARY;
        out.extend_from_slice(ONSETS[(index / 80) % ONSETS.len()].as_bytes());
        out.extend_from_slice(VOWELS[(index / 16) % VOWELS.len()].as_bytes());
        out.extend_from_slice(CODAS[index % CODAS.len()].as_bytes());
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        out.extend_from_slice(SEPARATORS[(state as usize) % SEPARATORS.len()].as_bytes());
    }
    out
}

/// Repeating 8 KiB pseudo-random base, for any length.
pub fn patterned(len: usize) -> Vec<u8> {
    let base = xorshift(0x5EED_1234, 8192);
    (0..len).map(|index| base[index % base.len()]).collect()
}

/// PNG-like filtered scanlines: alternating Sub/Up filter bytes over a smooth
/// RGBA gradient.
pub fn png_like() -> Vec<u8> {
    let mut out = Vec::new();
    let width = 64u8;
    let height = 64u8;
    for y in 0..height {
        out.push(if y % 2 == 0 { 1 } else { 2 });
        for x in 0..width {
            out.push(x.wrapping_mul(3).wrapping_add(y));
            out.push(x.wrapping_add(y.wrapping_mul(2)));
            out.push(x.wrapping_mul(y));
            out.push(255);
        }
    }
    out
}

/// 4 KiB pseudo-random bytes.
pub fn random_block() -> Vec<u8> {
    xorshift(0x1234_5678, 4096)
}
