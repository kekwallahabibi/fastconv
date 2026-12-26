//! MPEG-1/2/2.5 Layer III (MP3) encoder and decoder with zero external
//! dependencies, implemented from the format specification
//! (ISO/IEC 11172-3 and 13818-3).
//!
//! The decoder is a streaming [`Mp3Decoder`]: feed compressed bytes with
//! [`Mp3Decoder::feed`], then pull interleaved `f32` frames with
//! [`Mp3Decoder::next_frame`]. It handles the full Layer III syntax used by
//! real-world encoders: the bit reservoir, long/start/stop/short/mixed
//! blocks, MS and intensity joint stereo, quad (`count1`) codes and
//! escape (`linbits`) pairs.
//!
//! The encoder ([`Mp3Encoder`]) emits constant-bitrate frames, prefixed by
//! an `Info` (Xing) header frame whose frame/byte counts are finalized by
//! [`Mp3Encoder::lame_tag_frame`] after [`Mp3Encoder::finish`]. The
//! quality configuration selects a bitrate from the VBR ladder and encodes
//! at that constant bitrate. It uses long blocks only with per-band
//! scalefactor quantization shaped by band energy.

#![forbid(unsafe_code)]

mod decode;
mod encode;
mod tables;
#[cfg(test)]
mod test_fixture;
#[cfg(test)]
mod tests;

pub use decode::{DecodedFrame, Header, Mp3Decoder, parse_header};
pub use encode::{Mp3Encoder, Mp3EncoderConfig, vbr_quality_index};

use std::fmt;
use std::sync::OnceLock;

/// Errors returned by the MP3 encoder and decoder.
///
/// [`Error::Eof`] and [`Error::Again`] mirror the streaming conventions of
/// the frame APIs: `Again` means more input is required, `Eof` means the
/// stream is finished and drained.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// Stream finished and fully drained (encoder), or no more buffered
    /// frames would be produced (decoder at a clean frame boundary).
    Eof,
    /// More input samples/bytes are required before a packet/frame exists.
    Again,
    /// A frame header or granule side information failed validation.
    InvalidFrame,
    /// Sample rate is not one of the nine MPEG Layer III rates, or the
    /// requested bitrate has no Layer III table entry for the rate.
    InvalidRate,
    /// Channel count or sample layout is not representable (mono/stereo
    /// only, whole frames only).
    InvalidInput,
    /// A PCM sample was non-finite.
    InvalidSample,
    /// The decoder input buffer exceeded its bound without yielding a
    /// frame (garbage or truncated stream).
    BufferOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Eof => "end of stream",
            Self::Again => "need more input",
            Self::InvalidFrame => "invalid MP3 frame",
            Self::InvalidRate => "unsupported MP3 sample rate or bitrate",
            Self::InvalidInput => "invalid MP3 encoder input",
            Self::InvalidSample => "non-finite PCM sample",
            Self::BufferOverflow => "MP3 decoder buffer overflow",
        };
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

/// MPEG version from the frame header (`00`/`10`/`11` in the bitstream).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Version {
    /// MPEG-2.5 (`00`): 576 samples per frame, low sample rates.
    V25,
    /// MPEG-2 (`10`): 576 samples per frame (Layer III LSF).
    V2,
    /// MPEG-1 (`11`): 1152 samples per frame, two granules.
    V1,
}

impl Version {
    /// Layer III is LSF (low sampling frequency) for MPEG-2/2.5.
    pub(crate) const fn is_lsf(self) -> bool {
        !matches!(self, Self::V1)
    }

    /// Samples per channel in one frame.
    pub(crate) const fn samples_per_frame(self) -> usize {
        match self {
            Self::V1 => 1152,
            Self::V2 | Self::V25 => 576,
        }
    }

    /// Granules per frame.
    pub(crate) const fn granules(self) -> usize {
        match self {
            Self::V1 => 2,
            Self::V2 | Self::V25 => 1,
        }
    }

    const fn header_bits(self) -> u32 {
        match self {
            Self::V1 => 0b11,
            Self::V2 => 0b10,
            Self::V25 => 0b00,
        }
    }
}

/// Channel mode from the frame header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChannelMode {
    Stereo,
    JointStereo {
        /// MS stereo used below the intensity bound.
        ms: bool,
        /// Intensity stereo used above the intensity bound.
        intensity: bool,
    },
    DualChannel,
    SingleChannel,
}

impl ChannelMode {
    const fn bits(self) -> u32 {
        match self {
            Self::Stereo => 0b00,
            Self::JointStereo { .. } => 0b01,
            Self::DualChannel => 0b10,
            Self::SingleChannel => 0b11,
        }
    }

    fn mode_ext(self) -> u32 {
        match self {
            // Bitstream order: MS bit first, intensity bit second.
            Self::JointStereo { ms, intensity } => (u32::from(ms) << 1) | u32::from(intensity),
            _ => 0,
        }
    }
}

/// Bitrate table (kbps) for MPEG-1 Layer III, indices 1..=14.
pub(crate) const BITRATES_MPEG1: [u32; 15] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];
/// Bitrate table (kbps) for MPEG-2/2.5 Layer III, indices 1..=14.
pub(crate) const BITRATES_MPEG2: [u32; 15] =
    [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0];

/// Sample rates by version; the second element is the index bits.
pub(crate) const fn sample_rate(version: Version, index_bits: u32) -> Option<u32> {
    match version {
        Version::V1 => match index_bits {
            0 => Some(44_100),
            1 => Some(48_000),
            2 => Some(32_000),
            _ => None,
        },
        Version::V2 => match index_bits {
            0 => Some(22_050),
            1 => Some(24_000),
            2 => Some(16_000),
            _ => None,
        },
        Version::V25 => match index_bits {
            0 => Some(11_025),
            1 => Some(12_000),
            2 => Some(8_000),
            _ => None,
        },
    }
}

/// Maps (version, sample-rate index bits) to the band-table row used by
/// the specification tables: 44100, 48000, 32000, 22050, 24000, 16000,
/// 11025, 12000, 8000.
pub(crate) const fn band_row(version: Version, index_bits: u32) -> usize {
    match version {
        Version::V1 => index_bits as usize,
        Version::V2 => 3 + index_bits as usize,
        Version::V25 => 6 + index_bits as usize,
    }
}

/// The nine Layer III sample rates and their (version, index bits).
pub(crate) const fn rate_parts(rate: u32) -> Option<(Version, u32)> {
    match rate {
        44_100 => Some((Version::V1, 0)),
        48_000 => Some((Version::V1, 1)),
        32_000 => Some((Version::V1, 2)),
        22_050 => Some((Version::V2, 0)),
        24_000 => Some((Version::V2, 1)),
        16_000 => Some((Version::V2, 2)),
        11_025 => Some((Version::V25, 0)),
        12_000 => Some((Version::V25, 1)),
        8_000 => Some((Version::V25, 2)),
        _ => None,
    }
}

/// Largest Layer III table bitrate at or below `kbps` for `version`
/// (falls back to the smallest table entry when `kbps` is below the table).
pub(crate) fn snap_bitrate(version: Version, kbps: u32) -> u32 {
    let table = match version {
        Version::V1 => BITRATES_MPEG1,
        Version::V2 | Version::V25 => BITRATES_MPEG2,
    };
    let mut best = 0_u32;
    for &value in &table {
        if value != 0 && value <= kbps {
            best = value;
        }
    }
    if best == 0 {
        table
            .iter()
            .copied()
            .find(|&value| value != 0)
            .unwrap_or(kbps)
    } else {
        best
    }
}

/// Bitrate index (1..=14) for a kbps value at a version, if present.
pub(crate) fn bitrate_index(version: Version, kbps: u32) -> Option<u32> {
    let table = match version {
        Version::V1 => BITRATES_MPEG1,
        Version::V2 | Version::V25 => BITRATES_MPEG2,
    };
    let mut i = 0_usize;
    while i < table.len() {
        if table[i] == kbps && kbps != 0 {
            return Some(u32::try_from(i + 1).unwrap_or(0));
        }
        i += 1;
    }
    None
}

/// Frame length in bytes for a header with the given parameters.
pub(crate) fn frame_length(version: Version, kbps: u32, rate: u32, padding: bool) -> usize {
    // bytes = samples_per_frame/8 * bitrate / rate * 8... in units:
    // MPEG-1: 144 * kbps*1000 / rate; MPEG-2/2.5: 72 * kbps*1000 / rate.
    let coeff = match version {
        Version::V1 => 144_u64,
        Version::V2 | Version::V25 => 72,
    };
    let bytes = coeff * u64::from(kbps) * 1000 / u64::from(rate);
    usize::try_from(bytes).unwrap_or(usize::MAX) + usize::from(padding)
}

/// MSB-first bit reader over a byte slice. Reads past the end yield zero
/// bits and record the overread so callers can reject truncated granules.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos_bits: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos_bits: 0 }
    }

    pub(crate) fn bits_read(&self) -> usize {
        self.pos_bits
    }

    /// Bits still available without overread.
    pub(crate) fn bits_left(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.pos_bits)
    }

    pub(crate) fn read(&mut self, count: u32) -> u32 {
        let mut value = 0_u32;
        let mut done = 0_u32;
        while done < count {
            let byte_index = self.pos_bits / 8;
            let bit_index = 7 - (self.pos_bits % 8);
            let bit = if byte_index < self.data.len() {
                let byte = self.data[byte_index];
                u32::from((byte >> bit_index) & 1)
            } else {
                0
            };
            value = (value << 1) | bit;
            self.pos_bits += 1;
            done += 1;
        }
        value
    }

    pub(crate) fn read_bool(&mut self) -> bool {
        self.read(1) != 0
    }

    /// Advance the cursor without materializing the skipped bits.
    pub(crate) fn skip_bits(&mut self, count: usize) {
        self.pos_bits = self.pos_bits.saturating_add(count);
    }

    /// Rewind (or jump) to an absolute bit position, used to discard a
    /// speculative decode that would cross a granule boundary.
    pub(crate) fn set_position(&mut self, pos: usize) {
        self.pos_bits = pos;
    }
}

/// MSB-first bit writer appending to a byte vector.
#[derive(Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    used_bits: u32,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn write(&mut self, value: u32, count: u32) {
        let mut left = count;
        while left > 0 {
            if self.used_bits == 0 {
                self.bytes.push(0);
            }
            let room = 8 - self.used_bits;
            let take = room.min(left);
            let shift = left - take;
            let chunk = if shift >= 32 {
                0
            } else {
                (value >> shift) & ((1_u32 << take) - 1)
            };
            let last = self.bytes.len() - 1;
            self.bytes[last] |= u8::try_from(chunk << (room - take)).unwrap_or(0);
            self.used_bits += take;
            if self.used_bits == 8 {
                self.used_bits = 0;
            }
            left -= take;
        }
    }

    /// Bits written so far (including the partial last byte).
    pub(crate) fn bits_written(&self) -> usize {
        self.bytes
            .len()
            .saturating_mul(8)
            .saturating_sub(usize::try_from((8 - self.used_bits) % 8).unwrap_or(0))
    }

    /// Pad to a byte boundary with zero bits and return the bytes.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.used_bits != 0 {
            self.used_bits = 0;
        }
        std::mem::take(&mut self.bytes)
    }
}

/// Requantization normalization from the specification IMDCT scalar.
pub(crate) const GLOBAL_GAIN: f32 = 1.0 / 1.759;

/// Synthesis modulation matrix `W[m] * cos((2k+1) * theta[m] * pi/64)`
/// defined by the specification polyphase window and its DCT-IV
/// modulation phases. The same matrix transposed is the encoder
/// analysis filterbank.
pub(crate) fn modulation_matrix() -> &'static [[f32; 32]] {
    static MATRIX: OnceLock<Vec<[f32; 32]>> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let mut matrix = vec![[0.0_f32; 32]; 512];
        for (m, row) in matrix.iter_mut().enumerate() {
            let theta = f32::from(tables::SYNTH_THETA[m]);
            #[allow(
                clippy::cast_precision_loss,
                reason = "window values are bounded by 75038, exactly representable in f32"
            )]
            let window = tables::SYNTH_W[m] as f32 / 32_768.0;
            for (k, slot) in row.iter_mut().enumerate() {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "subband indices below 32 convert exactly"
                )]
                let kf = k as f32;
                let argument = (2.0 * kf + 1.0) * theta * core::f32::consts::PI / 64.0;
                *slot = window * argument.cos();
            }
        }
        matrix
    })
}

/// Inverse DFT matrix for the 36-point IMDCT (18 coefficients -> 36
/// time samples), `cos((2 pi/36)(n+0.5+9)(k+0.5))`.
pub(crate) fn imdct36_matrix() -> &'static [[f32; 18]; 36] {
    static MATRIX: OnceLock<[[f32; 18]; 36]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let mut matrix = [[0.0_f32; 18]; 36];
        for (n, row) in matrix.iter_mut().enumerate() {
            for (k, slot) in row.iter_mut().enumerate() {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "small non-negative indices convert exactly"
                )]
                let nf = n as f32;
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "small non-negative indices convert exactly"
                )]
                let kf = k as f32;
                let argument = (nf + 0.5 + 9.0) * (kf + 0.5) * core::f32::consts::TAU / 36.0;
                *slot = argument.cos();
            }
        }
        matrix
    })
}

/// Inverse DFT matrix for the 12-point IMDCT (6 coefficients -> 12
/// time samples).
pub(crate) fn imdct12_matrix() -> &'static [[f32; 6]; 12] {
    static MATRIX: OnceLock<[[f32; 6]; 12]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let mut matrix = [[0.0_f32; 6]; 12];
        for (n, row) in matrix.iter_mut().enumerate() {
            for (k, slot) in row.iter_mut().enumerate() {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "small non-negative indices convert exactly"
                )]
                let nf = n as f32;
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "small non-negative indices convert exactly"
                )]
                let kf = k as f32;
                let argument = (nf + 0.5 + 3.0) * (kf + 0.5) * core::f32::consts::TAU / 12.0;
                *slot = argument.cos();
            }
        }
        matrix
    })
}

/// Sine windows for the IMDCT overlap-add stages.
pub(crate) fn imdct36(samples: &[f32; 18]) -> [f32; 36] {
    let matrix = imdct36_matrix();
    let mut out = [0.0_f32; 36];
    for n in 0..36 {
        let mut acc = 0.0_f32;
        for k in 0..18 {
            acc += matrix[n][k] * samples[k];
        }
        out[n] = acc;
    }
    out
}

pub(crate) fn imdct12(samples: &[f32; 6]) -> [f32; 12] {
    let matrix = imdct12_matrix();
    let mut out = [0.0_f32; 12];
    for n in 0..12 {
        let mut acc = 0.0_f32;
        for k in 0..6 {
            acc += matrix[n][k] * samples[k];
        }
        out[n] = acc;
    }
    out
}

/// Long-block sine window over 36 samples.
pub(crate) fn long_window(n: usize) -> f32 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "small non-negative indices convert exactly"
    )]
    let v = (n as f32) + 0.5;
    (core::f32::consts::PI * v / 36.0).sin()
}

/// Window for a long block that precedes short blocks: full-scale in the
/// middle of the second half, then a short fall, zero at the very end.
pub(crate) fn start_window(n: usize) -> f32 {
    if n >= 30 {
        0.0
    } else if n >= 24 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "small non-negative indices convert exactly"
        )]
        let v = (n as f32) - 18.0 + 0.5;
        (core::f32::consts::PI * v / 12.0).sin()
    } else if n >= 18 {
        1.0
    } else {
        long_window(n)
    }
}

/// Window for a long block that follows short blocks: zero at the start,
/// a short rise, full scale, then the long fall.
pub(crate) fn stop_window(n: usize) -> f32 {
    if n < 6 {
        0.0
    } else if n < 12 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "small non-negative indices convert exactly"
        )]
        let v = (n as f32) - 6.0 + 0.5;
        (core::f32::consts::PI * v / 12.0).sin()
    } else if n < 18 {
        1.0
    } else {
        long_window(n)
    }
}

/// Short-block sine window over 12 samples.
pub(crate) fn short_window(n: usize) -> f32 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "small non-negative indices convert exactly"
    )]
    let v = (n as f32) + 0.5;
    (core::f32::consts::PI * v / 12.0).sin()
}
