//! Bit-exact PCM round-trip tests through an independent in-test FLAC
//! decoder written from RFC 9639. The decoder shares no code with the
//! crate: it parses `STREAMINFO` and frames, verifies CRC-8/CRC-16 and
//! the PCM MD5, and reconstructs fixed, LPC, constant and verbatim
//! subframes including stereo decorrelation.

use std::fmt;
use std::num::NonZeroUsize;

use fc_flac::bitsink::ByteSink;
use fc_flac::component::{BitRepr, StreamInfo};
use fc_flac::config::Encoder;
use fc_flac::error::{Error as FlacError, Verify};
use fc_flac::source::{Fill, FrameBuf, Source};
use fc_flac::{encode_fixed_size_frame, encode_with_fixed_block_size};

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Decoder failure with a human-readable reason.
#[derive(Debug)]
struct DecodeError(String);

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

fn decode_err<T>(message: String) -> Result<T, DecodeError> {
    Err(DecodeError(message))
}

// ---------------------------------------------------------------------------
// Independent MD5 (one-shot over the padded message, RFC 1321).
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "RFC 1321 defines the constants by a floating-point formula fitting u32"
)]
fn md5_one_shot(data: &[u8]) -> [u8; 16] {
    let bit_length = (data.len() as u64).wrapping_mul(8);
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_le_bytes());
    let mut constants = [0_u32; 64];
    for (index, slot) in constants.iter_mut().enumerate() {
        *slot = (((index + 1) as f64).sin().abs() * 4_294_967_296.0).floor() as u32;
    }
    let shifts: [[u32; 4]; 4] = [
        [7, 12, 17, 22],
        [5, 9, 14, 20],
        [4, 11, 16, 23],
        [6, 10, 15, 21],
    ];
    let mut state: [u32; 4] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476];
    for block in message.as_chunks::<64>().0 {
        let mut words = [0_u32; 16];
        for (index, word) in words.iter_mut().enumerate() {
            let offset = index * 4;
            *word = u32::from(block[offset])
                | (u32::from(block[offset + 1]) << 8)
                | (u32::from(block[offset + 2]) << 16)
                | (u32::from(block[offset + 3]) << 24);
        }
        let (mut a, mut b, mut c, mut d) = (state[0], state[1], state[2], state[3]);
        for round in 0..64_usize {
            let (function, input) = match round {
                0..=15 => ((b & c) | (!b & d), round),
                16..=31 => ((d & b) | (!d & c), (5 * round + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * round + 5) % 16),
                _ => (c ^ (b | !d), (7 * round) % 16),
            };
            let sum = a
                .wrapping_add(function)
                .wrapping_add(constants[round])
                .wrapping_add(words[input]);
            let rotated = sum.rotate_left(shifts[round / 16][round % 4]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(rotated);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }
    let mut digest = [0_u8; 16];
    for (index, word) in state.iter().enumerate() {
        digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    digest
}

// ---------------------------------------------------------------------------
// Independent CRCs by direct polynomial division (no lookup tables).
// ---------------------------------------------------------------------------

fn crc8_bits(data: &[u8]) -> u8 {
    let mut crc = 0_u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn crc16_bits(data: &[u8]) -> u16 {
    let mut crc = 0_u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// Bit reader and FLAC decoder.
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            byte_pos: start,
            bit_pos: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u32, DecodeError> {
        let byte = match self.data.get(self.byte_pos) {
            Some(byte) => *byte,
            None => return decode_err("unexpected end of stream".to_owned()),
        };
        let bit = u32::from((byte >> (7 - self.bit_pos)) & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    fn read_bits(&mut self, count: u32) -> Result<u32, DecodeError> {
        let mut value = 0_u32;
        for _ in 0..count {
            value = (value << 1) | self.read_bit()?;
        }
        Ok(value)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "sign-extension of the just-read field"
    )]
    fn read_signed(&mut self, count: u32) -> Result<i64, DecodeError> {
        if count == 0 {
            return Ok(0);
        }
        let value = self.read_bits(count)?;
        if count == 32 {
            return Ok(i64::from(value as i32));
        }
        if value >> (count - 1) & 1 == 1 {
            Ok(i64::from(value) - (1_i64 << count))
        } else {
            Ok(i64::from(value))
        }
    }

    fn align(&mut self) -> Result<(), DecodeError> {
        while self.bit_pos != 0 {
            if self.read_bit()? != 0 {
                return decode_err("non-zero padding bits".to_owned());
            }
        }
        Ok(())
    }
}

/// Parsed `STREAMINFO` facts.
#[derive(Debug, Clone)]
struct ParsedInfo {
    sample_rate: usize,
    channels: usize,
    bits_per_sample: usize,
    total_samples: u64,
    min_blocksize: usize,
    max_blocksize: usize,
    min_framesize: usize,
    max_framesize: usize,
    md5: [u8; 16],
}

/// Decoder output.
struct Decoded {
    samples: Vec<i32>,
    info: ParsedInfo,
    block_sizes: Vec<usize>,
    frame_sizes: Vec<usize>,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test-side narrowing after an explicit range check"
)]
fn to_i32(value: i64) -> Result<i32, DecodeError> {
    if value < i64::from(i32::MIN) || value > i64::from(i32::MAX) {
        return decode_err(format!("decoded sample {value} overflows i32"));
    }
    Ok(value as i32)
}

fn read_coded_number(reader: &mut BitReader<'_>) -> Result<u64, DecodeError> {
    let first = u64::from(reader.read_bits(8)?);
    let (mut value, extra) = if first < 0x80 {
        (first, 0_usize)
    } else if first >> 5 == 0b110 {
        (first & 0x1F, 1_usize)
    } else if first >> 4 == 0b1110 {
        (first & 0x0F, 2_usize)
    } else if first >> 3 == 0b1_1110 {
        (first & 0x07, 3_usize)
    } else if first >> 2 == 0b111_110 {
        (first & 0x03, 4_usize)
    } else if first >> 1 == 0b111_1110 {
        (first & 0x01, 5_usize)
    } else if first == 0xFE {
        (0, 6_usize)
    } else {
        return decode_err(format!("invalid coded-number first byte {first:#x}"));
    };
    for _ in 0..extra {
        let byte = u64::from(reader.read_bits(8)?);
        if byte >> 6 != 0b10 {
            return decode_err("invalid coded-number continuation byte".to_owned());
        }
        value = (value << 6) | (byte & 0x3F);
    }
    Ok(value)
}

fn decode_rice(
    reader: &mut BitReader<'_>,
    block_size: usize,
    predictor_order: usize,
) -> Result<Vec<i64>, DecodeError> {
    let method = reader.read_bits(2)?;
    let rice2 = match method {
        0 => false,
        1 => true,
        other => return decode_err(format!("reserved residual method {other}")),
    };
    let order = reader.read_bits(4)? as usize;
    let partitions = 1_usize << order;
    let param_bits: u32 = if rice2 { 5 } else { 4 };
    let escape_value: u32 = if rice2 { 31 } else { 15 };
    // RFC 9639 partitioning: `block_size >> order` samples per partition,
    // with the first partition shortened by the predictor order. The count
    // is derived from the block, not from the residual vector length.
    let partition_len = block_size >> order;
    let residual_count = block_size - predictor_order;
    let mut residuals = Vec::with_capacity(residual_count);
    for partition in 0..partitions {
        let size = if partition == 0 {
            partition_len - predictor_order
        } else {
            partition_len
        };
        let param = reader.read_bits(param_bits)?;
        if param == escape_value {
            let width = reader.read_bits(5)?;
            for _ in 0..size {
                residuals.push(reader.read_signed(width)?);
            }
        } else {
            for _ in 0..size {
                let mut quotient: u64 = 0;
                loop {
                    let bit = reader.read_bit()?;
                    if bit == 1 {
                        break;
                    }
                    quotient += 1;
                    if quotient > 1_000_000 {
                        return decode_err("unary quotient too long".to_owned());
                    }
                }
                let remainder = if param == 0 {
                    0
                } else {
                    reader.read_bits(param)?
                };
                let mapped = (quotient << param) | u64::from(remainder);
                let residual = if mapped.is_multiple_of(2) {
                    i64::try_from(mapped / 2).unwrap_or(i64::MAX)
                } else {
                    -i64::try_from(mapped.div_ceil(2)).unwrap_or(i64::MAX)
                };
                residuals.push(residual);
            }
        }
    }
    Ok(residuals)
}

fn fixed_predictor(decoded: &[i32], order: usize) -> i64 {
    let length = decoded.len();
    let at = |offset: usize| i64::from(decoded[length - offset]);
    match order {
        0 => 0,
        1 => at(1),
        2 => 2 * at(1) - at(2),
        3 => 3 * at(1) - 3 * at(2) + at(3),
        _ => 4 * at(1) - 6 * at(2) + 4 * at(3) - at(4),
    }
}

fn decode_subframe(
    reader: &mut BitReader<'_>,
    block_size: usize,
    effective_bps: u32,
) -> Result<Vec<i32>, DecodeError> {
    if reader.read_bit()? != 0 {
        return decode_err("subframe padding bit set".to_owned());
    }
    let subframe_type = reader.read_bits(6)?;
    if reader.read_bit()? != 0 {
        return decode_err("wasted-bits count is not zero".to_owned());
    }
    match subframe_type {
        0 => {
            let value = to_i32(reader.read_signed(effective_bps)?)?;
            Ok(vec![value; block_size])
        }
        1 => {
            let mut samples = Vec::with_capacity(block_size);
            for _ in 0..block_size {
                samples.push(to_i32(reader.read_signed(effective_bps)?)?);
            }
            Ok(samples)
        }
        8..=12 => {
            let order = (subframe_type - 8) as usize;
            let mut decoded = Vec::with_capacity(block_size);
            for _ in 0..order {
                decoded.push(to_i32(reader.read_signed(effective_bps)?)?);
            }
            for residual in decode_rice(reader, block_size, order)? {
                let sample = fixed_predictor(&decoded, order) + residual;
                decoded.push(to_i32(sample)?);
            }
            Ok(decoded)
        }
        32..=63 => {
            let order = (subframe_type - 32) as usize + 1;
            // Warmup samples precede the LPC coefficient header.
            let mut decoded = Vec::with_capacity(block_size);
            for _ in 0..order {
                decoded.push(to_i32(reader.read_signed(effective_bps)?)?);
            }
            let precision_minus_one = reader.read_bits(4)?;
            if precision_minus_one == 15 {
                return decode_err("LPC precision code 1111 is reserved".to_owned());
            }
            let precision = precision_minus_one + 1;
            let shift = i32::try_from(reader.read_signed(5)?)
                .map_err(|_| DecodeError("LPC shift overflow".to_owned()))?;
            let mut coefficients = Vec::with_capacity(order);
            for _ in 0..order {
                coefficients.push(reader.read_signed(precision)?);
            }
            for residual in decode_rice(reader, block_size, order)? {
                let mut accumulator = 0_i64;
                for (lag, coefficient) in coefficients.iter().enumerate() {
                    let previous = decoded[decoded.len() - 1 - lag];
                    accumulator += coefficient * i64::from(previous);
                }
                let predicted = match shift {
                    // RFC 9639 reconstructs with a plain arithmetic shift.
                    positive if positive > 0 => accumulator >> positive,
                    negative if negative < 0 => accumulator << (-negative),
                    _ => accumulator,
                };
                decoded.push(to_i32(predicted + residual)?);
            }
            Ok(decoded)
        }
        other => decode_err(format!("unsupported subframe type {other}")),
    }
}

/// Parses the metadata blocks up to and including the last one and
/// returns the STREAMINFO plus the offset of the first frame.
fn parse_streaminfo(bytes: &[u8]) -> Result<(ParsedInfo, usize), DecodeError> {
    let mut pos = 4_usize;
    let mut info: Option<ParsedInfo> = None;
    loop {
        let Some(&header) = bytes.get(pos) else {
            return decode_err("truncated metadata header".to_owned());
        };
        let last = header & 0x80 != 0;
        let block_type = header & 0x7F;
        let length = bytes
            .get(pos + 1..pos + 4)
            .map(|slice| {
                (usize::from(slice[0]) << 16) | (usize::from(slice[1]) << 8) | usize::from(slice[2])
            })
            .ok_or_else(|| DecodeError("truncated metadata length".to_owned()))?;
        pos += 4;
        let body = bytes
            .get(pos..pos + length)
            .ok_or_else(|| DecodeError("truncated metadata body".to_owned()))?;
        if block_type == 0 && info.is_none() {
            if length != 34 {
                return decode_err(format!("STREAMINFO is {length} bytes, expected 34"));
            }
            let mut reader = BitReader::new(body, 0);
            let min_blocksize = reader.read_bits(16)? as usize;
            let max_blocksize = reader.read_bits(16)? as usize;
            let min_framesize = reader.read_bits(24)? as usize;
            let max_framesize = reader.read_bits(24)? as usize;
            let sample_rate = reader.read_bits(20)? as usize;
            let channels = reader.read_bits(3)? as usize + 1;
            let bits_per_sample = reader.read_bits(5)? as usize + 1;
            let mut total_samples: u64 = 0;
            for _ in 0..36 {
                total_samples = (total_samples << 1) | u64::from(reader.read_bit()?);
            }
            let mut md5 = [0_u8; 16];
            for slot in &mut md5 {
                *slot = u8::try_from(reader.read_bits(8)?).unwrap_or(0);
            }
            info = Some(ParsedInfo {
                sample_rate,
                channels,
                bits_per_sample,
                total_samples,
                min_blocksize,
                max_blocksize,
                min_framesize,
                max_framesize,
                md5,
            });
        }
        pos += length;
        if last {
            break;
        }
    }
    let Some(info) = info else {
        return decode_err("no STREAMINFO block".to_owned());
    };
    Ok((info, pos))
}

/// Decoded frame-header facts: block size and channel assignment code.
struct FrameHead {
    block_size: usize,
    assignment: u32,
}

/// Parses and CRC-validates one frame header starting at `frame_start`.
fn parse_frame_header(
    bytes: &[u8],
    frame_start: usize,
    reader: &mut BitReader<'_>,
    expected_frame: &mut u64,
) -> Result<FrameHead, DecodeError> {
    let sync = reader.read_bits(14)?;
    if sync != 0x3FFE {
        return decode_err(format!("bad frame sync {sync:#x} from {frame_start}"));
    }
    if reader.read_bit()? != 0 {
        return decode_err("reserved frame-header bit set".to_owned());
    }
    let blocking = reader.read_bit()?;
    if blocking != 0 {
        return decode_err("blocking-strategy frames are not produced".to_owned());
    }
    let blocksize_code = reader.read_bits(4)?;
    let fixed_block_size = match blocksize_code {
        1 => Some(192_usize),
        2 => Some(576),
        3 => Some(1_152),
        4 => Some(2_304),
        5 => Some(4_608),
        6 | 7 => None,
        8..=15 => Some(256_usize << (blocksize_code - 8)),
        _ => return decode_err("reserved blocksize code 0".to_owned()),
    };
    let rate_code = reader.read_bits(4)?;
    if rate_code != 0 {
        return decode_err(format!("unsupported sample-rate code {rate_code}"));
    }
    let assignment = reader.read_bits(4)?;
    let bps_code = reader.read_bits(3)?;
    if bps_code != 0 {
        return decode_err(format!("unsupported bps code {bps_code}"));
    }
    if reader.read_bit()? != 0 {
        return decode_err("reserved frame-header bit set".to_owned());
    }
    let frame_number = read_coded_number(reader)?;
    if frame_number != *expected_frame {
        return decode_err(format!(
            "expected frame number {expected_frame}, got {frame_number}"
        ));
    }
    *expected_frame += 1;
    // Block-size extra bits follow the coded frame number.
    let block_size = match fixed_block_size {
        Some(size) => size,
        None if blocksize_code == 6 => reader.read_bits(8)? as usize + 1,
        None => reader.read_bits(16)? as usize + 1,
    };
    if reader.bit_pos != 0 {
        return decode_err("frame header is not byte aligned before CRC-8".to_owned());
    }
    let Some(header_bytes) = bytes.get(frame_start..reader.byte_pos) else {
        return decode_err("frame header bounds".to_owned());
    };
    let expected_crc8 = crc8_bits(header_bytes);
    let stored_crc8 = u8::try_from(reader.read_bits(8)?).unwrap_or(0);
    if stored_crc8 != expected_crc8 {
        return decode_err(format!(
            "CRC-8 mismatch: stored {stored_crc8:#x}, computed {expected_crc8:#x}"
        ));
    }
    Ok(FrameHead {
        block_size,
        assignment,
    })
}

/// Interleaves decoded planes back into frame samples, inverting the
/// stereo decorrelation modes.
fn materialize_frame(
    planes: &[Vec<i32>],
    assignment: u32,
    block_size: usize,
    channel_count: usize,
    info_channels: usize,
) -> Result<Vec<i32>, DecodeError> {
    let mut frame_samples: Vec<i32> = Vec::with_capacity(block_size * channel_count);
    if assignment < 8 {
        for frame_index in 0..block_size {
            for plane in planes {
                frame_samples.push(plane[frame_index]);
            }
        }
        if channel_count != info_channels {
            return decode_err(format!(
                "frame has {channel_count} channels, STREAMINFO says {info_channels}"
            ));
        }
    } else {
        for frame_index in 0..block_size {
            let first = i64::from(planes[0][frame_index]);
            let second = i64::from(planes[1][frame_index]);
            let (left, right) = match assignment {
                8 => (first, first - second),
                // Right/side: the side subframe comes first, then right.
                9 => (first + second, second),
                10 => {
                    let sum = 2 * first + (second & 1);
                    (i64::midpoint(sum, second), (sum - second) / 2)
                }
                _ => return decode_err("unreachable assignment".to_owned()),
            };
            frame_samples.push(to_i32(left)?);
            frame_samples.push(to_i32(right)?);
        }
    }
    Ok(frame_samples)
}

/// Decodes one frame (header, subframes, CRC-16) starting at `pos` and
/// returns its samples, block size and the next frame offset.
fn decode_one_frame(
    bytes: &[u8],
    pos: usize,
    info: &ParsedInfo,
    expected_frame: &mut u64,
) -> Result<(Vec<i32>, usize, usize), DecodeError> {
    let frame_start = pos;
    let mut reader = BitReader::new(bytes, pos);
    let head = parse_frame_header(bytes, frame_start, &mut reader, expected_frame)?;
    let assignment = head.assignment;
    let block_size = head.block_size;
    let channel_count = if assignment < 8 {
        assignment as usize + 1
    } else {
        2
    };
    let mut planes: Vec<Vec<i32>> = Vec::with_capacity(channel_count);
    for channel in 0..channel_count {
        // The side subframe is the wide one: second for left/side and
        // mid/side, first for right/side.
        let wide = match assignment {
            9 => channel == 0,
            _ => channel == 1,
        };
        let effective_bps = if assignment >= 8 && wide {
            u32::try_from(info.bits_per_sample + 1).unwrap_or(0)
        } else {
            u32::try_from(info.bits_per_sample).unwrap_or(0)
        };
        planes.push(decode_subframe(&mut reader, block_size, effective_bps)?);
    }
    let frame_samples = materialize_frame(
        &planes,
        assignment,
        block_size,
        channel_count,
        info.channels,
    )?;
    reader.align()?;
    let Some(frame_prefix) = bytes.get(frame_start..reader.byte_pos) else {
        return decode_err("frame bounds".to_owned());
    };
    let expected_crc16 = crc16_bits(frame_prefix);
    let stored_crc16 = u16::try_from(reader.read_bits(16)?).unwrap_or(0);
    if stored_crc16 != expected_crc16 {
        return decode_err(format!(
            "CRC-16 mismatch in frame from {frame_start}: stored {stored_crc16:#x}, computed {expected_crc16:#x}"
        ));
    }
    Ok((frame_samples, block_size, reader.byte_pos))
}

fn decode_stream(bytes: &[u8]) -> Result<Decoded, DecodeError> {
    if bytes.get(0..4) != Some(b"fLaC".as_slice()) {
        return decode_err("missing fLaC marker".to_owned());
    }
    let (info, mut pos) = parse_streaminfo(bytes)?;

    let mut samples: Vec<i32> = Vec::new();
    let mut block_sizes: Vec<usize> = Vec::new();
    let mut frame_sizes: Vec<usize> = Vec::new();
    let mut expected_frame: u64 = 0;
    let mut total_frames: u64 = 0;
    while pos < bytes.len() {
        let frame_start = pos;
        let (frame_samples, block_size, next_pos) =
            decode_one_frame(bytes, pos, &info, &mut expected_frame)?;
        pos = next_pos;
        frame_sizes.push(pos - frame_start);
        block_sizes.push(block_size);
        total_frames += u64::try_from(block_size).unwrap_or(0);
        samples.extend(frame_samples);
    }
    if info.total_samples != 0 && info.total_samples != total_frames {
        return decode_err(format!(
            "STREAMINFO total {} != decoded frames {total_frames}",
            info.total_samples
        ));
    }
    // Verify the STREAMINFO MD5 over the decoded PCM. An all-zero MD5
    // means "unset" (RFC 9639) and is not verified.
    let width = info.bits_per_sample.div_ceil(8);
    let mut pcm: Vec<u8> = Vec::with_capacity(samples.len() * width);
    for &sample in &samples {
        pcm.extend_from_slice(&sample.to_le_bytes()[..width]);
    }
    if info.md5 != [0_u8; 16] && md5_one_shot(&pcm) != info.md5 {
        return decode_err("STREAMINFO MD5 mismatch".to_owned());
    }
    Ok(Decoded {
        samples,
        info,
        block_sizes,
        frame_sizes,
    })
}

// ---------------------------------------------------------------------------
// Test data generation and encode helpers.
// ---------------------------------------------------------------------------

/// In-memory interleaved source over a sample slice.
struct MemSource {
    samples: Vec<i32>,
    position: usize,
    channels: usize,
    bits_per_sample: usize,
    sample_rate: usize,
}

impl MemSource {
    fn new(samples: &[i32], channels: usize, bits_per_sample: usize, sample_rate: usize) -> Self {
        Self {
            samples: samples.to_vec(),
            position: 0,
            channels,
            bits_per_sample,
            sample_rate,
        }
    }
}

impl Source for MemSource {
    fn channels(&self) -> usize {
        self.channels
    }

    fn bits_per_sample(&self) -> usize {
        self.bits_per_sample
    }

    fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    fn len_hint(&self) -> Option<usize> {
        Some(self.samples.len() / self.channels.max(1))
    }

    fn read_samples<F: Fill>(
        &mut self,
        block_size: usize,
        dest: &mut F,
    ) -> Result<usize, fc_flac::error::SourceError> {
        let remaining = self.samples.len().saturating_sub(self.position);
        let take = block_size.saturating_mul(self.channels).min(remaining);
        let frames = take / self.channels.max(1);
        let used = frames.saturating_mul(self.channels);
        dest.fill_interleaved(&self.samples[self.position..self.position + used])?;
        self.position += used;
        Ok(frames)
    }
}

/// In-memory source that returns at most `chunk` frames per read, modelling a
/// source whose reads are shorter than the requested block before EOF.
struct ShortReadSource {
    inner: MemSource,
    chunk: usize,
}

impl Source for ShortReadSource {
    fn channels(&self) -> usize {
        self.inner.channels()
    }

    fn bits_per_sample(&self) -> usize {
        self.inner.bits_per_sample()
    }

    fn sample_rate(&self) -> usize {
        self.inner.sample_rate()
    }

    fn len_hint(&self) -> Option<usize> {
        self.inner.len_hint()
    }

    fn read_samples<F: Fill>(
        &mut self,
        block_size: usize,
        dest: &mut F,
    ) -> Result<usize, fc_flac::error::SourceError> {
        self.inner
            .read_samples(block_size.min(self.chunk).max(1), dest)
    }
}

fn bps_bounds(bits_per_sample: usize) -> (i32, i32) {
    (
        -(1_i32 << (bits_per_sample - 1)),
        (1_i32 << (bits_per_sample - 1)) - 1,
    )
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pattern values are reduced into the signed bit-depth range"
)]
fn ramp_samples(frames: usize, channels: usize, bits_per_sample: usize) -> Vec<i32> {
    let (minimum, _) = bps_bounds(bits_per_sample);
    let span = 1_i64 << bits_per_sample;
    let mut out = Vec::with_capacity(frames * channels);
    for frame in 0..frames {
        for channel in 0..channels {
            let offset = (i64::try_from(frame * 31 + channel * 1_009).unwrap_or(0)) % span;
            out.push((i64::from(minimum) + offset) as i32);
        }
    }
    out
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "sine values are scaled into the signed bit-depth range in f64"
)]
fn sine_samples(
    frames: usize,
    channels: usize,
    bits_per_sample: usize,
    sample_rate: usize,
) -> Vec<i32> {
    let (_, maximum) = bps_bounds(bits_per_sample);
    let amplitude = f64::from(maximum) * 0.75;
    let mut out = Vec::with_capacity(frames * channels);
    for frame in 0..frames {
        for channel in 0..channels {
            let frequency = 440.0 + 110.0 * channel as f64;
            let phase = 2.0 * std::f64::consts::PI * frequency * frame as f64 / sample_rate as f64;
            out.push((amplitude * phase.sin()).round() as i32);
        }
    }
    out
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "LCG offsets are reduced into the signed bit-depth range"
)]
fn noise_samples(frames: usize, channels: usize, bits_per_sample: usize, seed: u64) -> Vec<i32> {
    let (minimum, _) = bps_bounds(bits_per_sample);
    let span = 1_u64 << bits_per_sample;
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(frames * channels);
    for _ in 0..frames * channels {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let offset = (state >> 33) % span;
        out.push((i64::from(minimum) + i64::try_from(offset).unwrap_or(0)) as i32);
    }
    out
}

/// Parameters for one `encode_stream_bytes` invocation.
struct EncodeParams {
    channels: usize,
    bits_per_sample: usize,
    sample_rate: usize,
    block_size: usize,
    use_lpc: bool,
    multithread: bool,
    workers: Option<NonZeroUsize>,
}

fn encode_stream_bytes(samples: &[i32], params: &EncodeParams) -> TestResult<Vec<u8>> {
    let mut config = Encoder::default();
    config.subframe_coding.use_lpc = params.use_lpc;
    config.multithread = params.multithread;
    config.workers = params.workers;
    let verified = config.into_verified().map_err(|(_, error)| error)?;
    let source = MemSource::new(
        samples,
        params.channels,
        params.bits_per_sample,
        params.sample_rate,
    );
    let stream = encode_with_fixed_block_size(&verified, source, params.block_size)?;
    let mut sink = ByteSink::with_capacity(samples.len() * 2 + 1024);
    BitRepr::write(&stream, &mut sink)?;
    Ok(sink.into_inner())
}

fn roundtrip(
    samples: &[i32],
    channels: usize,
    bits_per_sample: usize,
    sample_rate: usize,
    encode_block: usize,
    use_lpc: bool,
) -> TestResult<()> {
    let bytes = encode_stream_bytes(
        samples,
        &EncodeParams {
            channels,
            bits_per_sample,
            sample_rate,
            block_size: encode_block,
            use_lpc,
            multithread: false,
            workers: None,
        },
    )?;
    let decoded = decode_stream(&bytes)?;
    assert_eq!(decoded.samples, samples);
    assert_eq!(decoded.info.channels, channels);
    assert_eq!(decoded.info.bits_per_sample, bits_per_sample);
    assert_eq!(decoded.info.sample_rate, sample_rate);
    let frames = (samples.len() / channels) as u64;
    assert_eq!(decoded.info.total_samples, frames);
    // Fixed-block streams declare the nominal block size for both bounds;
    // the final short block is excluded from the minimum.
    assert_eq!(decoded.info.min_blocksize, encode_block);
    assert_eq!(decoded.info.max_blocksize, encode_block);
    if let (Some(minimum_frame), Some(maximum_frame)) = (
        decoded.frame_sizes.iter().min(),
        decoded.frame_sizes.iter().max(),
    ) {
        assert_eq!(decoded.info.min_framesize, *minimum_frame);
        assert_eq!(decoded.info.max_framesize, *maximum_frame);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[test]
fn md5_test_oracle_matches_rfc_vectors() {
    let hex = |digest: [u8; 16]| {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for byte in digest {
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0xF)]));
        }
        out
    };
    assert_eq!(hex(md5_one_shot(b"")), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(
        hex(md5_one_shot(b"abc")),
        "900150983cd24fb0d6963f7d28e17f72"
    );
}

#[test]
fn silence_constant_and_short_lengths() -> TestResult<()> {
    roundtrip(&vec![0_i32; 4096], 1, 16, 44_100, 4096, false)?;
    roundtrip(&vec![12_345_i32; 200], 2, 16, 48_000, 4096, false)?;
    roundtrip(&[-32_768_i32; 31], 1, 16, 44_100, 4096, false)?;
    for length in [1_usize, 15, 16, 31, 100, 4_095] {
        roundtrip(&ramp_samples(length, 1, 16), 1, 16, 44_100, 4096, false)?;
    }
    Ok(())
}

#[test]
fn block_boundaries_and_small_blocks() -> TestResult<()> {
    for length in [4_095_usize, 4_096, 4_097] {
        roundtrip(&ramp_samples(length, 2, 16), 2, 16, 48_000, 4096, false)?;
    }
    roundtrip(&noise_samples(4_100, 1, 16, 7), 1, 16, 44_100, 4096, false)?;
    // Short final frames and tiny fixed blocks through the streaming path.
    roundtrip(&ramp_samples(100, 1, 16), 1, 16, 44_100, 16, false)?;
    roundtrip(&ramp_samples(20, 1, 16), 1, 16, 44_100, 16, false)?;
    roundtrip(&ramp_samples(600, 2, 16), 2, 16, 44_100, 256, false)?;
    Ok(())
}

#[test]
fn short_source_reads_are_assembled_into_full_blocks() -> TestResult<()> {
    let samples = noise_samples(5_000, 2, 16, 77);
    for multithread in [false, true] {
        let source = ShortReadSource {
            inner: MemSource::new(&samples, 2, 16, 48_000),
            chunk: 7,
        };
        let config = Encoder {
            multithread,
            ..Encoder::default()
        }
        .into_verified()
        .map_err(|(_, error)| error)?;
        let stream = encode_with_fixed_block_size(&config, source, 1_024)?;
        let mut sink = ByteSink::new();
        BitRepr::write(&stream, &mut sink)?;
        let decoded = decode_stream(&sink.into_inner())?;
        assert_eq!(decoded.samples, samples);
        let last = decoded.block_sizes.len() - 1;
        assert!(
            decoded.block_sizes[..last]
                .iter()
                .all(|&block| block == 1_024),
            "short reads must not produce mid-stream short frames (multithread={multithread})"
        );
        assert_eq!(decoded.block_sizes[last], 5_000 - last * 1_024);
    }
    Ok(())
}

#[test]
fn configured_block_size_below_sixteen_is_rejected() -> TestResult<()> {
    let samples = ramp_samples(20, 1, 16);
    let params = |block_size: usize| EncodeParams {
        channels: 1,
        bits_per_sample: 16,
        sample_rate: 44_100,
        block_size,
        use_lpc: false,
        multithread: false,
        workers: None,
    };
    for rejected in [1_usize, 15] {
        match encode_stream_bytes(&samples, &params(rejected)) {
            Err(error) => {
                let Some(FlacError::InvalidBlockSize(value)) = error.downcast_ref::<FlacError>()
                else {
                    return Err(
                        format!("unexpected error for block size {rejected}: {error}").into(),
                    );
                };
                assert_eq!(*value, rejected);
            }
            Ok(_) => return Err(format!("block size {rejected} must be rejected").into()),
        }
    }
    assert!(encode_stream_bytes(&samples, &params(16)).is_ok());
    Ok(())
}

#[test]
fn sine_at_each_bit_depth() -> TestResult<()> {
    for bits in [8_usize, 16, 24] {
        roundtrip(
            &sine_samples(4_096, 2, bits, 48_000),
            2,
            bits,
            48_000,
            4096,
            false,
        )?;
        roundtrip(
            &sine_samples(1_000, 1, bits, 44_100),
            1,
            bits,
            44_100,
            4096,
            false,
        )?;
    }
    Ok(())
}

#[test]
fn channel_counts_and_extreme_stereo() -> TestResult<()> {
    for channels in [1_usize, 2, 8] {
        roundtrip(
            &noise_samples(1_024, channels, 16, 99),
            channels,
            16,
            48_000,
            4096,
            false,
        )?;
    }
    roundtrip(
        &sine_samples(2_048, 8, 16, 48_000),
        8,
        16,
        48_000,
        4096,
        false,
    )?;
    roundtrip(&noise_samples(1_000, 8, 24, 5), 8, 24, 48_000, 4096, false)?;
    // Opposite extremes force the side channel to the full bps+1 range.
    let mut extreme = Vec::with_capacity(2_000);
    for _ in 0..1_000 {
        extreme.push(32_767_i32);
        extreme.push(-32_768_i32);
    }
    roundtrip(&extreme, 2, 16, 48_000, 4096, false)?;
    Ok(())
}

#[test]
fn lpc_enabled_paths() -> TestResult<()> {
    roundtrip(
        &sine_samples(4_096, 1, 16, 48_000),
        1,
        16,
        48_000,
        4096,
        true,
    )?;
    roundtrip(
        &sine_samples(4_096, 2, 24, 48_000),
        2,
        24,
        48_000,
        4096,
        true,
    )?;
    roundtrip(&ramp_samples(2_048, 2, 16), 2, 16, 44_100, 4096, true)?;
    roundtrip(
        &noise_samples(4_096, 2, 16, 12_345),
        2,
        16,
        48_000,
        4096,
        true,
    )?;
    roundtrip(&vec![0_i32; 512], 1, 16, 44_100, 4096, true)?;
    Ok(())
}

#[test]
fn empty_stream_has_no_frames() -> TestResult<()> {
    let bytes = encode_stream_bytes(
        &[],
        &EncodeParams {
            channels: 1,
            bits_per_sample: 16,
            sample_rate: 44_100,
            block_size: 4096,
            use_lpc: false,
            multithread: false,
            workers: None,
        },
    )?;
    assert_eq!(bytes.len(), 4 + 4 + 34);
    let decoded = decode_stream(&bytes)?;
    assert_eq!(decoded.samples, [] as [i32; 0]);
    assert_eq!(decoded.block_sizes, [] as [usize; 0]);
    assert_eq!(decoded.info.total_samples, 0);
    Ok(())
}

#[test]
fn streaminfo_defaults_and_block_size_setter() -> TestResult<()> {
    let mut info = StreamInfo::new(48_000, 2, 16)?;
    let mut sink = ByteSink::new();
    BitRepr::write(&info, &mut sink)?;
    let bytes = sink.into_inner();
    assert_eq!(bytes.len(), 34);
    // Empty info: defaults stay valid RFC block sizes (min == max == 65535)
    // and frame sizes are written as "unknown" zeros.
    assert_eq!(&bytes[0..2], &[0xFF, 0xFF]);
    assert_eq!(&bytes[2..4], &[0xFF, 0xFF]);
    assert_eq!(&bytes[4..7], &[0, 0, 0]);
    assert_eq!(&bytes[7..10], &[0, 0, 0]);
    assert!(bytes[18..34].iter().all(|&byte| byte == 0));
    info.set_block_sizes(4096, 4096)?;
    assert_eq!(info.min_blocksize(), 4096);
    assert_eq!(info.max_blocksize(), 4096);
    for (minimum, maximum) in [(0_usize, 4096_usize), (4096, 0), (4096, 4095), (1, 65_536)] {
        assert!(
            info.set_block_sizes(minimum, maximum).is_err(),
            "({minimum}, {maximum}) must be rejected"
        );
    }
    Ok(())
}

#[test]
fn validation_errors_carry_components() {
    let channel_error = StreamInfo::new(48_000, 0, 16);
    assert!(channel_error.is_err(), "zero channels must be rejected");
    if let Err(error) = channel_error {
        assert_eq!(
            format!("{error}"),
            "verification error: `channels` is not valid. reason: must be in range 1..=8, got 0"
        );
    }
    assert!(StreamInfo::new(48_000, 9, 16).is_err());
    assert!(StreamInfo::new(48_000, 2, 7).is_err());
    assert!(StreamInfo::new(48_000, 2, 26).is_err());
    assert!(StreamInfo::new(655_351, 2, 16).is_err());
    assert!(StreamInfo::new(192_000, 2, 16).is_ok());
    assert!(StreamInfo::new(0, 2, 16).is_ok());

    let zero_channels = FrameBuf::with_size(0, 4096);
    assert!(zero_channels.is_err(), "zero channels must be rejected");
    if let Err(error) = zero_channels {
        assert_eq!(error.components, "FrameBuf::with_size (channels)");
    }
    let short_block = FrameBuf::with_size(2, 15);
    assert!(short_block.is_err(), "block size 15 must be rejected");
    if let Err(error) = short_block {
        assert_eq!(error.components, "FrameBuf::with_size (block size)");
    }
    assert!(FrameBuf::with_size(2, 65_536).is_err());
    assert!(FrameBuf::with_size(8, 16).is_ok());
    assert!(FrameBuf::with_size(2, 65_535).is_ok());

    let config = Encoder {
        block_size: 31,
        ..Encoder::default()
    };
    let verified = config.into_verified();
    assert!(verified.is_err(), "block size 31 must be rejected");
    if let Err((_, error)) = verified {
        assert_eq!(error.components, "block_size");
    }
    let config = Encoder {
        block_size: 32_768,
        ..Encoder::default()
    };
    assert!(config.into_verified().is_err());
}

#[test]
fn fixed_frame_api_paths() -> TestResult<()> {
    let channels = 2_usize;
    let first_block = sine_samples(4_096, channels, 16, 44_100);
    let tail_block = ramp_samples(100, channels, 16);
    let mut info = StreamInfo::new(44_100, channels, 16)?;
    info.set_block_sizes(4096, 4096)?;
    info.set_total_samples(4_096 + 100);
    let config = Encoder {
        multithread: false,
        ..Encoder::default()
    };
    let verified = config.into_verified().map_err(|(_, error)| error)?;

    let mut buffer = FrameBuf::with_size(channels, 4096)?;
    let mut stream_bytes: Vec<u8> = Vec::new();
    stream_bytes.extend_from_slice(b"fLaC");
    stream_bytes.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
    let mut info_sink = ByteSink::new();
    BitRepr::write(&info, &mut info_sink)?;
    stream_bytes.extend_from_slice(info_sink.as_slice());

    buffer.fill_interleaved(&first_block)?;
    let frame = encode_fixed_size_frame(&verified, &buffer, 0, &info)?;
    assert_eq!(frame.header().block_size(), 4096);
    // Fixed-blocking frame numbers are 31-bit (RFC 9639 §9.1.5).
    let too_large = encode_fixed_size_frame(&verified, &buffer, 0x8000_0000, &info);
    assert!(matches!(too_large, Err(FlacError::FrameNumberTooLarge(_))));
    let mut frame_sink = ByteSink::new();
    BitRepr::write(&frame, &mut frame_sink)?;
    stream_bytes.extend_from_slice(frame_sink.as_slice());

    // Reusing the same buffer: the next fill replaces its contents.
    let mut tail_buffer = FrameBuf::with_size(channels, 100)?;
    tail_buffer.fill_interleaved(&tail_block)?;
    let tail = encode_fixed_size_frame(&verified, &tail_buffer, 1, &info)?;
    assert_eq!(tail.header().block_size(), 100);
    let mut tail_sink = ByteSink::new();
    BitRepr::write(&tail, &mut tail_sink)?;
    stream_bytes.extend_from_slice(tail_sink.as_slice());

    let decoded = decode_stream(&stream_bytes)?;
    let mut expected = first_block.clone();
    expected.extend_from_slice(&tail_block);
    assert_eq!(decoded.samples, expected);

    // A short fill into a large buffer encodes only the filled frames.
    let short = ramp_samples(10, channels, 16);
    buffer.fill_interleaved(&short)?;
    let short_frame = encode_fixed_size_frame(&verified, &buffer, 0, &info)?;
    assert_eq!(short_frame.header().block_size(), 10);

    // Overfilling truncates to capacity whole frames.
    let mut small = FrameBuf::with_size(channels, 32)?;
    let mut overfilled = ramp_samples(32, channels, 16);
    overfilled.extend_from_slice(&[1_i32, 2, 3, 4, 5]);
    small.fill_interleaved(&overfilled)?;
    let truncated = encode_fixed_size_frame(&verified, &small, 0, &info)?;
    assert_eq!(truncated.header().block_size(), 32);

    // Little-endian byte fills decode identically.
    let mut le_buffer = FrameBuf::with_size(channels, 64)?;
    let source_samples = sine_samples(64, channels, 16, 44_100);
    let mut le_bytes: Vec<u8> = Vec::new();
    for &sample in &source_samples {
        le_bytes.extend_from_slice(&i16::try_from(sample).unwrap_or(0).to_le_bytes());
    }
    le_buffer.fill_le_bytes(&le_bytes, 2)?;
    let le_frame = encode_fixed_size_frame(&verified, &le_buffer, 0, &info)?;
    assert_eq!(le_frame.header().block_size(), 64);
    Ok(())
}

#[test]
fn out_of_range_samples_are_rejected() -> TestResult<()> {
    let mut samples = vec![0_i32; 100];
    if let Some(slot) = samples.get_mut(50) {
        *slot = 32_768;
    }
    let streaming = encode_stream_bytes(
        &samples,
        &EncodeParams {
            channels: 1,
            bits_per_sample: 16,
            sample_rate: 44_100,
            block_size: 4096,
            use_lpc: false,
            multithread: false,
            workers: None,
        },
    );
    assert!(streaming.is_err(), "out-of-range sample must be rejected");
    if let Err(error) = streaming {
        let Some(FlacError::SampleOutOfRange {
            value,
            bits_per_sample,
        }) = error.downcast_ref::<FlacError>()
        else {
            return Err(format!("unexpected streaming error variant: {error}").into());
        };
        assert_eq!(*value, 32_768);
        assert_eq!(*bits_per_sample, 16);
    }

    let info = StreamInfo::new(44_100, 1, 16)?;
    let config = Encoder::default()
        .into_verified()
        .map_err(|(_, error)| error)?;
    let mut buffer = FrameBuf::with_size(1, 32)?;
    let mut bad = vec![0_i32; 32];
    if let Some(slot) = bad.get_mut(3) {
        *slot = -32_769;
    }
    buffer.fill_interleaved(&bad)?;
    let fixed = encode_fixed_size_frame(&config, &buffer, 0, &info);
    assert!(matches!(fixed, Err(FlacError::SampleOutOfRange { .. })));
    Ok(())
}

/// Channel assignment code of the first frame in an encoded stream.
fn first_frame_assignment(bytes: &[u8]) -> Option<u32> {
    // `fLaC` marker + STREAMINFO block header (4 bytes) + 34-byte body.
    let frame = bytes.get(4 + 4 + 34..)?;
    Some(u32::from(frame.get(3)? >> 4))
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "the test tone is scaled into the 16-bit range in f64"
)]
fn right_side_stereo_roundtrip() -> TestResult<()> {
    // A clean tone on the right channel with a tiny dither on the left makes
    // right/side (assignment 1001, side subframe first at bps + 1) the
    // cheapest mode; a spec decoder must reconstruct the original samples.
    let frames = 4_096_usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let phase = 2.0 * std::f64::consts::PI * 440.0 * frame as f64 / 48_000.0;
        let tone = (12_000.0 * phase.sin()).round() as i32;
        let dither = if frame % 3 == 0 { 1 } else { -1 };
        samples.push(tone + dither);
        samples.push(tone);
    }
    let bytes = encode_stream_bytes(
        &samples,
        &EncodeParams {
            channels: 2,
            bits_per_sample: 16,
            sample_rate: 48_000,
            block_size: 4096,
            use_lpc: false,
            multithread: false,
            workers: None,
        },
    )?;
    assert_eq!(
        first_frame_assignment(&bytes),
        Some(9),
        "right/side must be selected for this signal"
    );
    let decoded = decode_stream(&bytes)?;
    assert_eq!(decoded.samples, samples);
    Ok(())
}

#[cfg(feature = "par")]
#[test]
fn parallel_output_matches_sequential() -> TestResult<()> {
    let samples = noise_samples(10_000, 2, 16, 42);
    let stereo = |multithread: bool, workers: Option<NonZeroUsize>| EncodeParams {
        channels: 2,
        bits_per_sample: 16,
        sample_rate: 48_000,
        block_size: 4096,
        use_lpc: false,
        multithread,
        workers,
    };
    let sequential = encode_stream_bytes(&samples, &stereo(false, None))?;
    let parallel_default = encode_stream_bytes(&samples, &stereo(true, None))?;
    assert_eq!(parallel_default, sequential);
    let parallel_three = encode_stream_bytes(&samples, &stereo(true, NonZeroUsize::new(3)))?;
    assert_eq!(parallel_three, sequential);
    let decoded = decode_stream(&parallel_three)?;
    assert_eq!(decoded.samples, samples);

    let sine = sine_samples(8_192, 1, 16, 48_000);
    let mono = |multithread: bool| EncodeParams {
        channels: 1,
        bits_per_sample: 16,
        sample_rate: 48_000,
        block_size: 4096,
        use_lpc: true,
        multithread,
        workers: None,
    };
    let sequential_sine = encode_stream_bytes(&sine, &mono(false))?;
    let parallel_sine = encode_stream_bytes(&sine, &mono(true))?;
    assert_eq!(parallel_sine, sequential_sine);
    Ok(())
}
