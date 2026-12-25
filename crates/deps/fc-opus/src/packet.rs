//! Opus packet framing, TOC byte decoding, and frame-packing parser (RFC 6716 §3, RFC 8251 §4).

use crate::{Error, MAX_PACKET_SAMPLES, Result};

/// Maximum size in bytes of a single compressed Opus frame (RFC 6716 §3.2.1).
pub(crate) const MAX_FRAME_BYTES: usize = 1275;

/// Operating mode encoded in the 5-bit TOC configuration field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// SILK-only mode (configurations 0..=11).
    Silk,
    /// Hybrid SILK + CELT mode (configurations 12..=15).
    Hybrid,
    /// CELT-only mode (configurations 16..=31).
    Celt,
}

/// Audio bandwidth encoded in the 5-bit TOC configuration field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bandwidth {
    /// Narrowband (4 kHz audio bandwidth).
    Narrowband,
    /// Mediumband (6 kHz audio bandwidth).
    Mediumband,
    /// Wideband (8 kHz audio bandwidth).
    Wideband,
    /// Super-wideband (12 kHz audio bandwidth).
    SuperWideband,
    /// Fullband (20 kHz audio bandwidth).
    Fullband,
}

/// Decoded Table of Contents (TOC) byte (RFC 6716 §3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Toc {
    /// Configuration number in `0..=31`.
    pub config: u8,
    /// Stereo flag (`true` for stereo, `false` for mono).
    pub stereo: bool,
    /// Frame-packing code in `0..=3`.
    pub code: u8,
}

impl Toc {
    /// Operating mode for this configuration.
    #[must_use]
    pub const fn mode(&self) -> Mode {
        if self.config < 12 {
            Mode::Silk
        } else if self.config < 16 {
            Mode::Hybrid
        } else {
            Mode::Celt
        }
    }

    /// Audio bandwidth for this configuration.
    #[must_use]
    pub const fn bandwidth(&self) -> Bandwidth {
        match self.config {
            0..=3 | 16..=19 => Bandwidth::Narrowband,
            4..=7 => Bandwidth::Mediumband,
            8..=11 | 20..=23 => Bandwidth::Wideband,
            12..=13 | 24..=27 => Bandwidth::SuperWideband,
            _ => Bandwidth::Fullband,
        }
    }

    /// Frame duration in samples per channel at 48 kHz (RFC 6716 §3.1 Table 2).
    #[must_use]
    pub const fn frame_samples_48k(&self) -> usize {
        match self.config {
            16 | 20 | 24 | 28 => 120,
            17 | 21 | 25 | 29 => 240,
            0 | 4 | 8 | 12 | 14 | 18 | 22 | 26 | 30 => 480,
            1 | 5 | 9 | 13 | 15 | 19 | 23 | 27 | 31 => 960,
            2 | 6 | 10 => 1920,
            _ => 2880,
        }
    }
}

/// Borrowed slice for one compressed Opus frame inside a packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame<'a> {
    /// Compressed frame bytes (at most 1275 bytes).
    pub data: &'a [u8],
}

/// Parsed Opus packet header and frame slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPacket<'a> {
    /// Decoded TOC byte.
    pub toc: Toc,
    /// Individual compressed frames contained in the packet (1..=48).
    pub frames: Vec<Frame<'a>>,
}

/// Parses just the TOC byte of an Opus packet.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if `data` is empty.
pub fn toc(data: &[u8]) -> Result<Toc> {
    let &byte = data
        .first()
        .ok_or(Error::InvalidPacket("empty Opus packet"))?;
    Ok(Toc {
        config: byte >> 3,
        stereo: (byte & 0x04) != 0,
        code: byte & 0x03,
    })
}

/// Reads an RFC 6716 §3.2.1 1- or 2-byte frame length field.
fn parse_frame_length(data: &[u8]) -> Result<(usize, usize)> {
    let &b0 = data
        .first()
        .ok_or(Error::InvalidPacket("truncated Opus frame length"))?;
    let len0 = usize::from(b0);
    if len0 < 252 {
        Ok((len0, 1))
    } else {
        let &b1 = data
            .get(1)
            .ok_or(Error::InvalidPacket("truncated 2-byte Opus frame length"))?;
        let length = usize::from(b1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(len0))
            .ok_or(Error::InvalidPacket("Opus frame length overflow"))?;
        if length > MAX_FRAME_BYTES {
            return Err(Error::InvalidPacket("Opus frame length exceeds 1275 bytes"));
        }
        Ok((length, 2))
    }
}

/// Parses an Opus packet (non-self-delimited) into its TOC and frame slices.
///
/// Implements RFC 6716 §3.2 including RFC 8251 §4 overflow-safe padding
/// consumption.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] on malformed framing, inconsistent lengths,
/// invalid padding, frame counts outside `1..=48`, total duration > 120 ms, or
/// any frame exceeding 1275 bytes.
#[allow(
    clippy::too_many_lines,
    reason = "single RFC 6716 §3.2 + RFC 8251 §4 packet frame parser"
)]
pub fn parse(data: &[u8]) -> Result<ParsedPacket<'_>> {
    let header = toc(data)?;
    let frame_samples = header.frame_samples_48k();
    let mut rest = &data[1..];
    let mut sizes = [0_usize; 48];
    let count: usize;

    match header.code {
        0 => {
            count = 1;
            if rest.len() > MAX_FRAME_BYTES {
                return Err(Error::InvalidPacket("code-0 Opus frame exceeds 1275 bytes"));
            }
            sizes[0] = rest.len();
        }
        1 => {
            count = 2;
            if !rest.len().is_multiple_of(2) {
                return Err(Error::InvalidPacket("code-1 Opus packet has odd payload"));
            }
            let half = rest.len() / 2;
            if half > MAX_FRAME_BYTES {
                return Err(Error::InvalidPacket("code-1 Opus frame exceeds 1275 bytes"));
            }
            sizes[0] = half;
            sizes[1] = half;
        }
        2 => {
            count = 2;
            let (first_len, used) = parse_frame_length(rest)?;
            rest = rest
                .get(used..)
                .ok_or(Error::InvalidPacket("truncated code-2 Opus header"))?;
            if first_len > rest.len() {
                return Err(Error::InvalidPacket("code-2 first frame exceeds payload"));
            }
            let second_len = rest.len() - first_len;
            if second_len > MAX_FRAME_BYTES {
                return Err(Error::InvalidPacket(
                    "code-2 second frame exceeds 1275 bytes",
                ));
            }
            sizes[0] = first_len;
            sizes[1] = second_len;
        }
        _ => {
            let &count_byte = rest
                .first()
                .ok_or(Error::InvalidPacket("missing code-3 frame count byte"))?;
            rest = &rest[1..];
            count = usize::from(count_byte & 0x3F);
            if count == 0 || count > 48 {
                return Err(Error::InvalidPacket("invalid code-3 Opus frame count"));
            }
            let total_samples = frame_samples
                .checked_mul(count)
                .ok_or(Error::InvalidPacket("Opus packet duration overflow"))?;
            if total_samples > MAX_PACKET_SAMPLES {
                return Err(Error::InvalidPacket("Opus packet exceeds 120 ms"));
            }

            let mut remaining = rest.len();
            // RFC 8251 §4: decrement remaining length directly to avoid overflow.
            if (count_byte & 0x40) != 0 {
                loop {
                    let &pad = rest
                        .first()
                        .ok_or(Error::InvalidPacket("truncated Opus padding length"))?;
                    rest = &rest[1..];
                    remaining = remaining
                        .checked_sub(1)
                        .ok_or(Error::InvalidPacket("Opus padding underflow"))?;
                    let strip = if pad == 255 { 254 } else { usize::from(pad) };
                    remaining = remaining
                        .checked_sub(strip)
                        .ok_or(Error::InvalidPacket("Opus padding exceeds payload"))?;
                    if pad != 255 {
                        break;
                    }
                }
            }

            let is_vbr = (count_byte & 0x80) != 0;
            if is_vbr {
                let mut payload_left = remaining;
                for slot in sizes.iter_mut().take(count - 1) {
                    let (frame_len, used) = parse_frame_length(rest)?;
                    if used > payload_left {
                        return Err(Error::InvalidPacket(
                            "code-3 VBR frame header exceeds payload",
                        ));
                    }
                    rest = &rest[used..];
                    payload_left -= used;
                    if frame_len > payload_left {
                        return Err(Error::InvalidPacket("code-3 VBR frame exceeds payload"));
                    }
                    *slot = frame_len;
                    payload_left -= frame_len;
                }
                if payload_left > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket(
                        "code-3 VBR final frame exceeds 1275 bytes",
                    ));
                }
                sizes[count - 1] = payload_left;
            } else {
                if !remaining.is_multiple_of(count) {
                    return Err(Error::InvalidPacket(
                        "code-3 CBR payload not divisible by frame count",
                    ));
                }
                let each = remaining / count;
                if each > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket("code-3 CBR frame exceeds 1275 bytes"));
                }
                for slot in sizes.iter_mut().take(count) {
                    *slot = each;
                }
            }
        }
    }

    let mut frames = Vec::new();
    frames
        .try_reserve_exact(count)
        .map_err(|_| Error::InvalidPacket("failed to allocate Opus frame list"))?;
    let mut cursor = rest;
    for &size in sizes.iter().take(count) {
        let frame_bytes = cursor
            .get(..size)
            .ok_or(Error::InvalidPacket("Opus frame extends past packet"))?;
        frames.push(Frame { data: frame_bytes });
        cursor = &cursor[size..];
    }

    Ok(ParsedPacket {
        toc: header,
        frames,
    })
}

/// Returns the number of frames in an Opus packet.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if the packet header is malformed.
pub fn nb_frames(data: &[u8]) -> Result<usize> {
    let header = toc(data)?;
    match header.code {
        0 => Ok(1),
        1 | 2 => Ok(2),
        _ => {
            let &count_byte = data
                .get(1)
                .ok_or(Error::InvalidPacket("missing code-3 frame count byte"))?;
            let count = usize::from(count_byte & 0x3F);
            if count == 0 || count > 48 {
                return Err(Error::InvalidPacket("invalid code-3 Opus frame count"));
            }
            Ok(count)
        }
    }
}

/// Returns the packet duration in samples per channel at 48 kHz.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if the packet is malformed or exceeds 120 ms.
pub fn samples_48k(data: &[u8]) -> Result<usize> {
    let header = toc(data)?;
    let frames = nb_frames(data)?;
    let total = header
        .frame_samples_48k()
        .checked_mul(frames)
        .ok_or(Error::InvalidPacket("Opus packet duration overflow"))?;
    if total > MAX_PACKET_SAMPLES {
        return Err(Error::InvalidPacket("Opus packet exceeds 120 ms"));
    }
    Ok(total)
}

/// Returns the packet duration in samples per channel at `rate` Hz.
///
/// Valid rates are 8000, 12000, 16000, 24000, and 48000.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] for unsupported sample rates or
/// [`Error::InvalidPacket`] if the packet header is malformed.
pub fn samples(data: &[u8], rate: i32) -> Result<usize> {
    let factor = match rate {
        48_000 => 1,
        24_000 => 2,
        16_000 => 3,
        12_000 => 4,
        8_000 => 6,
        _ => return Err(Error::InvalidArgument("unsupported Opus sample rate")),
    };
    Ok(samples_48k(data)? / factor)
}

/// Builds a code-0 (single-frame) Opus packet with the given TOC parameters.
#[must_use]
pub fn build_code0(config: u8, stereo: bool, frame: &[u8]) -> Vec<u8> {
    let toc_byte = ((config & 0x1F) << 3) | (u8::from(stereo) << 2);
    let mut out = Vec::with_capacity(1 + frame.len());
    out.push(toc_byte);
    out.extend_from_slice(frame);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code3_padding_rejects_overflow_and_accepts_multi_255() -> Result<()> {
        // TOC: config 31 (CELT FB 20 ms), mono, code 3
        let mut pkt = vec![31_u8 << 3 | 3, 0x41, 255, 1];
        pkt.extend_from_slice(&[0_u8; 255 + 10]);
        let parsed = parse(&pkt)?;
        assert_eq!(parsed.frames.len(), 1);
        assert_eq!(parsed.frames[0].data.len(), 10);

        // Claimed padding exceeds payload.
        let bad = vec![31_u8 << 3 | 3, 0x41, 10, 1, 2, 3];
        assert!(matches!(parse(&bad), Err(Error::InvalidPacket(_))));
        Ok(())
    }

    #[test]
    fn code3_vbr_uses_exact_two_byte_length() -> Result<()> {
        // 2 VBR frames: first length = 252 + 4*1 = 256, second = 5.
        let mut pkt = vec![31_u8 << 3 | 3, 0x82, 252, 1];
        pkt.extend_from_slice(&[0xAA_u8; 256]);
        pkt.extend_from_slice(&[0xBB_u8; 5]);
        let parsed = parse(&pkt)?;
        assert_eq!(parsed.frames.len(), 2);
        assert_eq!(parsed.frames[0].data.len(), 256);
        assert_eq!(parsed.frames[1].data.len(), 5);
        Ok(())
    }

    #[test]
    fn rejects_over_120ms_and_over_1275_byte_frames() {
        // 7 * 20 ms = 140 ms > 120 ms.
        let over_dur = vec![31_u8 << 3 | 3, 0x07, 1, 2, 3, 4, 5, 6, 7];
        assert!(matches!(parse(&over_dur), Err(Error::InvalidPacket(_))));
        // Code 0 > 1275 bytes.
        let mut over_len = vec![31_u8 << 3];
        over_len.resize(1 + 1276, 0);
        assert!(matches!(parse(&over_len), Err(Error::InvalidPacket(_))));
        // Code 1 odd length.
        let odd = vec![31_u8 << 3 | 1, 1, 2, 3];
        assert!(matches!(parse(&odd), Err(Error::InvalidPacket(_))));
    }
}
