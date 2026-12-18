//! Behavioral tests for the fc-lzw public API.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::rc::Rc;

use fc_lzw::{
    DEFAULT_MAX_OUTPUT, Decoder, Encoder, Error, Flavor, decode, encode, encode_with_capacity,
};

const FLAVORS: [Flavor; 2] = [Flavor::Gif, Flavor::Tiff];

type TestResult = Result<(), Error>;

fn roundtrip(data: &[u8], min_code_size: u8) -> TestResult {
    for flavor in FLAVORS {
        let encoded = encode(data, min_code_size, flavor)?;
        let decoded = decode(&encoded, min_code_size, flavor, DEFAULT_MAX_OUTPUT)?;
        assert_eq!(
            decoded,
            data,
            "roundtrip failed: {flavor:?} min={min_code_size} len={}",
            data.len()
        );
        let hinted = encode_with_capacity(data, min_code_size, flavor, 0)?;
        assert_eq!(hinted, encoded, "capacity hint changed the output");
    }
    Ok(())
}

/// Deterministic xorshift64 generator: no `rand` dependency in tests.
fn xorshift_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24).to_le_bytes()[0]
        })
        .collect()
}

fn two_bit_bytes(seed: u64, len: usize) -> Vec<u8> {
    xorshift_bytes(seed, len)
        .into_iter()
        .map(|byte| byte & 0x03)
        .collect()
}

#[test]
fn roundtrip_empty() -> TestResult {
    roundtrip(&[], 8)?;
    roundtrip(&[], 2)?;
    let encoded = encode(&[], 8, Flavor::Gif)?;
    assert_eq!(decode(&encoded, 8, Flavor::Gif, DEFAULT_MAX_OUTPUT)?, b"");
    Ok(())
}

#[test]
fn roundtrip_single_byte() -> TestResult {
    for value in 0..=255u8 {
        roundtrip(&[value], 8)?;
    }
    for value in 0..=3u8 {
        roundtrip(&[value], 2)?;
    }
    Ok(())
}

#[test]
fn roundtrip_alternating() -> TestResult {
    let data: Vec<u8> = b"AB".iter().copied().cycle().take(4001).collect();
    roundtrip(&data, 8)?;
    let small: Vec<u8> = [0u8, 1].iter().copied().cycle().take(1001).collect();
    roundtrip(&small, 2)
}

#[test]
fn roundtrip_all_byte_values() -> TestResult {
    let data: Vec<u8> = (0..=255u8).collect();
    roundtrip(&data, 8)
}

#[test]
fn roundtrip_pseudo_random() -> TestResult {
    roundtrip(&xorshift_bytes(0x9E37_79B9_7F4A_7C15, 4096), 8)?;
    roundtrip(&two_bit_bytes(0xDEAD_BEEF, 4096), 2)
}

#[test]
fn roundtrip_highly_compressible() -> TestResult {
    // Long runs force KwKwK entries and very long dictionary entries.
    roundtrip(&vec![b'A'; 10_000], 8)?;
    roundtrip(&vec![1u8; 10_000], 2)
}

#[test]
fn roundtrip_incompressible() -> TestResult {
    // 100 KiB of noise fills the dictionary, forces deferred Clear and
    // exercises every code width up to 12 bits.
    roundtrip(&xorshift_bytes(42, 100 * 1024), 8)
}

#[test]
fn roundtrip_width_boundaries() -> TestResult {
    // Sizes chosen to sit on and around every width-growth threshold.
    let lengths = [
        1usize, 2, 3, 6, 7, 8, 9, 14, 15, 16, 17, 30, 31, 32, 33, 62, 63, 64, 65, 126, 127, 128,
        129, 254, 255, 256, 257, 510, 511, 512, 513, 1022, 1023, 1024, 1025,
    ];
    for length in lengths {
        roundtrip(&xorshift_bytes(7, length), 8)?;
        roundtrip(&two_bit_bytes(7, length), 2)?;
    }
    Ok(())
}

#[test]
fn roundtrip_clear_codes_mid_stream() -> TestResult {
    // 300 KiB of noise guarantees several dictionary-full Clear cycles.
    roundtrip(&xorshift_bytes(1234, 300 * 1024), 8)
}

#[test]
fn cross_flavor_streams_do_not_panic() -> TestResult {
    let data = xorshift_bytes(3, 512);
    for source in FLAVORS {
        let target = if source == Flavor::Gif {
            Flavor::Tiff
        } else {
            Flavor::Gif
        };
        let encoded = encode(&data, 8, source)?;
        // Either an error or different bytes is fine; a panic is not.
        drop(decode(&encoded, 8, target, DEFAULT_MAX_OUTPUT));
    }
    Ok(())
}

#[test]
fn invalid_min_code_sizes_are_rejected() {
    for size in [0u8, 1, 9, 255] {
        assert!(matches!(
            encode(b"x", size, Flavor::Gif),
            Err(Error::InvalidMinCodeSize(rejected)) if rejected == size
        ));
        assert!(matches!(
            decode(&[0, 1, 2], size, Flavor::Gif, 1024),
            Err(Error::InvalidMinCodeSize(rejected)) if rejected == size
        ));
    }
}

#[test]
fn encode_rejects_symbols_outside_alphabet() {
    // A GIF stream with min=2 only holds the four palette indices 0..=3.
    assert!(encode(&[0, 1, 2, 3], 2, Flavor::Gif).is_ok());
    assert!(matches!(
        encode(&[0, 4], 2, Flavor::Gif),
        Err(Error::InvalidCode(4))
    ));
    assert!(matches!(
        encode(&[255], 2, Flavor::Tiff),
        Err(Error::InvalidCode(255))
    ));
}

#[test]
fn decode_requires_eoi() -> TestResult {
    let encoded = encode(b"hello world", 8, Flavor::Gif)?;
    let truncated = &encoded[..encoded.len() - 1];
    assert!(matches!(
        decode(truncated, 8, Flavor::Gif, DEFAULT_MAX_OUTPUT),
        Err(Error::Truncated)
    ));
    assert!(matches!(
        decode(&[], 8, Flavor::Gif, DEFAULT_MAX_OUTPUT),
        Err(Error::Truncated)
    ));
    Ok(())
}

#[test]
fn decode_rejects_invalid_code() {
    // Clear code then code 300 while only 258 codes exist.
    for flavor in FLAVORS {
        let stream = pack_codes(&[256, 300], 9, flavor == Flavor::Tiff);
        assert!(matches!(
            decode(&stream, 8, flavor, DEFAULT_MAX_OUTPUT),
            Err(Error::InvalidCode(300))
        ));
    }
}

#[test]
fn output_cap_is_enforced() -> TestResult {
    let data = vec![b'A'; 1000];
    let encoded = encode(&data, 8, Flavor::Gif)?;
    assert!(matches!(
        decode(&encoded, 8, Flavor::Gif, 10),
        Err(Error::OutputTooLarge)
    ));
    assert!(matches!(
        decode(&encoded, 8, Flavor::Gif, 0),
        Err(Error::OutputTooLarge)
    ));
    assert_eq!(decode(&encoded, 8, Flavor::Gif, data.len())?, data);
    Ok(())
}

#[test]
fn trailing_bytes_after_eoi_are_ignored() -> TestResult {
    let encoded = encode(b"trailing", 8, Flavor::Tiff)?;
    let mut extended = encoded;
    extended.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    assert_eq!(
        decode(&extended, 8, Flavor::Tiff, DEFAULT_MAX_OUTPUT)?,
        b"trailing"
    );
    Ok(())
}

#[test]
fn streaming_encoder_matches_slice() -> TestResult {
    let data = xorshift_bytes(9, 2000);
    for flavor in FLAVORS {
        let expected = encode(&data, 8, flavor)?;
        for chunk in [1usize, 3, 7, 64, 4096] {
            let mut encoder = Encoder::new(Vec::new(), 8, flavor)?;
            for part in data.chunks(chunk) {
                encoder.write_chunk(part)?;
            }
            assert_eq!(encoder.finish()?, expected, "chunk={chunk} {flavor:?}");
        }
    }
    Ok(())
}

#[test]
fn encoder_implements_write() -> TestResult {
    let data = xorshift_bytes(11, 300);
    let expected = encode(&data, 8, Flavor::Gif)?;
    let mut encoder = Encoder::new(Vec::new(), 8, Flavor::Gif)?;
    encoder.write_all(&data)?;
    assert_eq!(encoder.finish()?, expected);
    Ok(())
}

#[test]
fn streaming_decoder_matches_slice() -> TestResult {
    let data = xorshift_bytes(10, 3000);
    for flavor in FLAVORS {
        let encoded = encode(&data, 8, flavor)?;
        let expected = decode(&encoded, 8, flavor, DEFAULT_MAX_OUTPUT)?;
        for buffer in [1usize, 3, 7, 64, 4096] {
            let mut decoder = Decoder::new(&encoded[..], 8, flavor, DEFAULT_MAX_OUTPUT);
            let mut out = Vec::new();
            let mut buf = vec![0u8; buffer];
            loop {
                let read = decoder.read(&mut buf)?;
                if read == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..read]);
            }
            assert_eq!(out, expected, "buffer={buffer} {flavor:?}");
        }
    }
    Ok(())
}

#[test]
fn streaming_decoder_reports_missing_eoi() -> TestResult {
    let encoded = encode(b"abcabcabc", 8, Flavor::Gif)?;
    let truncated = &encoded[..encoded.len() - 1];
    let mut decoder = Decoder::new(truncated, 8, Flavor::Gif, DEFAULT_MAX_OUTPUT);
    let mut out = Vec::new();
    let mut buf = [0u8; 4];
    let mut error_kind = None;
    loop {
        match decoder.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => out.extend_from_slice(&buf[..read]),
            Err(error) => {
                error_kind = Some(error.kind());
                break;
            }
        }
    }
    assert_eq!(out, b"abcabcabc");
    assert_eq!(error_kind, Some(std::io::ErrorKind::InvalidData));
    Ok(())
}

#[test]
fn streaming_decoder_enforces_output_cap() -> TestResult {
    let encoded = encode(&vec![b'B'; 500], 8, Flavor::Tiff)?;
    let mut decoder = Decoder::new(&encoded[..], 8, Flavor::Tiff, 16);
    let mut out = Vec::new();
    let mut buf = [0u8; 8];
    let mut error_kind = None;
    loop {
        match decoder.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => out.extend_from_slice(&buf[..read]),
            Err(error) => {
                error_kind = Some(error.kind());
                break;
            }
        }
    }
    assert!(out.len() <= 16);
    assert_eq!(error_kind, Some(std::io::ErrorKind::InvalidData));
    Ok(())
}

#[test]
fn streaming_decoder_rejects_invalid_min_code_size() {
    let mut decoder = Decoder::new(&b""[..], 1, Flavor::Gif, DEFAULT_MAX_OUTPUT);
    let mut buf = [0u8; 8];
    assert!(matches!(
        decoder.read(&mut buf),
        Err(ref error) if error.kind() == std::io::ErrorKind::InvalidData
    ));
}

/// Writer that accepts `limit` bytes in total, then fails every further call.
/// Bytes it accepted are recorded in a shared log.
struct FailingWriter {
    log: Rc<RefCell<Vec<u8>>>,
    limit: usize,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut log = self.log.borrow_mut();
        if log.len() >= self.limit {
            return Err(std::io::Error::other("writer failed"));
        }
        let take = buf.len().min(self.limit - log.len());
        log.extend_from_slice(&buf[..take]);
        if take < buf.len() {
            return Err(std::io::Error::other("writer failed mid-buffer"));
        }
        Ok(take)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Reader that fails once, with `InvalidData`, after `fail_after` bytes and
/// then recovers, so retryability of source errors can be observed.
struct FlakyReader<'a> {
    data: &'a [u8],
    pos: usize,
    fail_after: usize,
    failed: bool,
}

impl Read for FlakyReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if !self.failed && self.pos >= self.fail_after {
            self.failed = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "transient source error",
            ));
        }
        let end = (self.pos + buf.len()).min(self.data.len());
        let read = end - self.pos;
        buf[..read].copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(read)
    }
}

#[test]
fn streaming_decoder_retries_source_errors() -> TestResult {
    let data = xorshift_bytes(12, 600);
    let encoded = encode(&data, 8, Flavor::Gif)?;
    let expected = decode(&encoded, 8, Flavor::Gif, DEFAULT_MAX_OUTPUT)?;
    let source = FlakyReader {
        data: &encoded,
        pos: 0,
        fail_after: 10,
        failed: false,
    };
    let mut decoder = Decoder::new(source, 8, Flavor::Gif, DEFAULT_MAX_OUTPUT);
    let mut out = Vec::new();
    let mut buf = [0u8; 4];
    let mut errors = 0;
    loop {
        match decoder.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => out.extend_from_slice(&buf[..read]),
            Err(_) => {
                errors += 1;
                assert!(errors < 3, "source error must not become terminal");
            }
        }
    }
    assert_eq!(errors, 1, "the source error must be reported exactly once");
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn streaming_decoder_failures_are_terminal() -> TestResult {
    let mut buf = [0u8; 8];
    let mut decoder = Decoder::new(&b""[..], 1, Flavor::Gif, DEFAULT_MAX_OUTPUT);
    for _ in 0..3 {
        assert!(decoder.read(&mut buf).is_err());
    }

    let encoded = encode(&vec![b'B'; 500], 8, Flavor::Tiff)?;
    let mut decoder = Decoder::new(&encoded[..], 8, Flavor::Tiff, 16);
    let mut failed = false;
    for _ in 0..10 {
        match decoder.read(&mut buf) {
            Ok(0) => {
                assert!(!failed, "decoder reported a clean end after a failure");
                break;
            }
            Ok(_) => assert!(!failed, "decoder resumed after a terminal failure"),
            Err(_) => failed = true,
        }
    }
    assert!(failed, "the output cap must be enforced");
    Ok(())
}

#[test]
fn encoder_writer_failure_is_permanent_and_not_replayed() -> TestResult {
    let log = Rc::new(RefCell::new(Vec::new()));
    let writer = FailingWriter {
        log: Rc::clone(&log),
        limit: 100,
    };
    let mut encoder = Encoder::new(writer, 8, Flavor::Gif)?;
    let data = xorshift_bytes(5, 10_000);
    assert!(matches!(encoder.write_chunk(&data), Err(Error::Io(_))));
    let delivered = log.borrow().len();
    assert!(delivered > 0);
    assert!(matches!(encoder.write_chunk(&data), Err(Error::Io(_))));
    assert_eq!(
        log.borrow().len(),
        delivered,
        "a failed writer must not receive replayed bytes"
    );
    assert!(encoder.finish().is_err());
    assert_eq!(log.borrow().len(), delivered);
    Ok(())
}

#[test]
fn encoder_write_adapter_reports_progress_on_writer_error() -> TestResult {
    let log = Rc::new(RefCell::new(Vec::new()));
    let writer = FailingWriter {
        log: Rc::clone(&log),
        limit: 100,
    };
    let mut encoder = Encoder::new(writer, 8, Flavor::Gif)?;
    let data = xorshift_bytes(6, 10_000);
    assert_eq!(encoder.write(&data)?, data.len());
    assert!(encoder.write(&data).is_err());
    assert!(encoder.finish().is_err());
    Ok(())
}

/// Packs `codes`, all `width` bits wide, into bytes in the given bit order.
fn pack_codes(codes: &[u16], width: u8, msb_first: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut nbits = 0u8;
    for &code in codes {
        if msb_first {
            acc = (acc << width) | u32::from(code);
        } else {
            acc |= u32::from(code) << nbits;
        }
        nbits += width;
        while nbits >= 8 {
            if msb_first {
                let shift = nbits - 8;
                out.push((acc >> shift).to_le_bytes()[0]);
                acc &= (1u32 << shift) - 1;
            } else {
                out.push(acc.to_le_bytes()[0]);
                acc >>= 8;
            }
            nbits -= 8;
        }
    }
    if nbits > 0 {
        if msb_first {
            out.push((acc << (8 - nbits)).to_le_bytes()[0]);
        } else {
            out.push(acc.to_le_bytes()[0]);
        }
    }
    out
}

#[test]
fn error_display_and_source() {
    let io = Error::from(std::io::Error::other("boom"));
    assert!(io.to_string().contains("boom"));
    assert!(std::error::Error::source(&io).is_some());
    assert!(Error::Truncated.to_string().contains("truncated"));
}

#[test]
fn empty_stream_is_minimal() -> TestResult {
    assert_eq!(encode(&[], 8, Flavor::Gif)?, [0x00, 0x03, 0x02]);
    assert_eq!(encode(&[], 8, Flavor::Tiff)?, [0x80, 0x40, 0x40]);
    Ok(())
}
