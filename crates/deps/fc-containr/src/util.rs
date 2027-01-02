//! Internal helpers: GCD, exact rational timestamp math, bounded reads.

use std::io::{Read, Seek, SeekFrom};

use crate::Error;

/// Greatest common divisor of two `u64` values (`gcd(0, 0) == 0`).
pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// Greatest common divisor of two `u128` values.
pub(crate) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// Upper bound on a single packet payload read through `read_packet_into`.
pub(crate) const MAX_PACKET_BYTES: u64 = 512 * 1024 * 1024;

/// Reads `len` bytes at absolute `offset` into `buf`, replacing its contents.
///
/// The length is checked against [`MAX_PACKET_BYTES`] before any
/// allocation, and the buffer growth is fallible (`try_reserve_exact`).
///
/// # Errors
/// Returns an I/O error on seek/read failure, or an invalid-data error when
/// the requested length exceeds the packet cap.
pub(crate) fn read_at_into<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    len: u64,
    buf: &mut Vec<u8>,
) -> Result<(), Error> {
    if len > MAX_PACKET_BYTES {
        return Err(Error::invalid(format!(
            "packet payload of {len} bytes exceeds the {MAX_PACKET_BYTES}-byte cap"
        )));
    }
    let len_usize = usize::try_from(len)
        .map_err(|_| Error::invalid("packet payload length exceeds addressable memory"))?;
    buf.clear();
    buf.try_reserve_exact(len_usize)
        .map_err(|_| Error::invalid("packet payload allocation failed"))?;
    // Capacity is now reserved exactly, so this resize cannot allocate.
    buf.resize(len_usize, 0);
    if len_usize == 0 {
        return Ok(());
    }
    reader.seek(SeekFrom::Start(offset))?;
    reader.read_exact(buf)?;
    Ok(())
}

/// Reads exactly `len` bytes at absolute `offset` into a fresh buffer whose
/// allocation is fallible and pre-checked against `cap`.
///
/// # Errors
/// Returns an I/O error on seek/read failure or invalid-data when `len`
/// exceeds `cap`.
pub(crate) fn read_at_vec<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    len: u64,
    cap: u64,
) -> Result<Vec<u8>, Error> {
    if len > cap {
        return Err(Error::invalid(format!(
            "element of {len} bytes exceeds the {cap}-byte cap"
        )));
    }
    let len_usize = usize::try_from(len)
        .map_err(|_| Error::invalid("element length exceeds addressable memory"))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len_usize)
        .map_err(|_| Error::invalid("element allocation failed"))?;
    buf.resize(len_usize, 0);
    if len_usize == 0 {
        return Ok(buf);
    }
    reader.seek(SeekFrom::Start(offset))?;
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

/// Probes the total length of a seekable reader, restoring position 0.
///
/// # Errors
/// Returns the underlying seek error.
pub(crate) fn reader_len<R: Read + Seek>(reader: &mut R) -> Result<u64, Error> {
    let len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;
    Ok(len)
}

/// An exact rational number of seconds, reduced to lowest terms with a
/// positive denominator. Used for stream-copy timestamp planning so that
/// conversions between container timescales never accumulate floating
/// point error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Seconds {
    /// Numerator (may be negative).
    pub num: i128,
    /// Denominator (always positive).
    pub den: i128,
}

impl Seconds {
    /// Creates a reduced rational from unreduced parts (denominator may be
    /// negative); `den == 0` is a programming error yielding `0/1`.
    pub(crate) fn new(num: i128, den: i128) -> Self {
        if den == 0 {
            return Self { num: 0, den: 1 };
        }
        let (mut num, mut den) = if den < 0 { (-num, -den) } else { (num, den) };
        if num == 0 {
            return Self { num: 0, den: 1 };
        }
        let divisor = gcd_u128(num.unsigned_abs(), den.unsigned_abs());
        if divisor > 1 {
            #[allow(
                clippy::unnecessary_fallible_conversions,
                reason = "the divisor is a GCD of two i128 operands, so it fits i128; the checked conversion keeps the bound explicit"
            )]
            let divisor = i128::try_from(divisor).unwrap_or(i128::MAX);
            num /= divisor;
            den /= divisor;
        }
        Self { num, den }
    }

    /// Zero seconds.
    pub(crate) const ZERO: Self = Self { num: 0, den: 1 };

    /// Converts integer `ticks` of `num/den` seconds-per-tick to seconds.
    pub(crate) fn from_ticks(ticks: i64, num: i128, den: i128) -> Self {
        Self::new(i128::from(ticks).saturating_mul(num), den)
    }

    /// Converts unsigned ticks to seconds.
    pub(crate) fn from_unsigned_ticks(ticks: u64, num: i128, den: i128) -> Self {
        Self::new(i128::from(ticks).saturating_mul(num), den)
    }

    /// Whole-nanosecond value when exact; `None` otherwise.
    pub(crate) fn to_nanoseconds_exact(self) -> Option<i128> {
        let scaled = self.num.checked_mul(1_000_000_000)?;
        (scaled % self.den == 0).then(|| scaled / self.den)
    }

    /// Converts to ticks of `target` ticks-per-second exactly.
    pub(crate) fn to_ticks_exact(self, target: i128) -> Option<i128> {
        let scaled = self.num.checked_mul(target)?;
        (scaled % self.den == 0).then(|| scaled / self.den)
    }

    /// Converts to ticks of `target` ticks-per-second, rounding to nearest
    /// (ties away from zero).
    pub(crate) fn to_ticks_rounded(self, target: i128) -> i128 {
        let scaled = self.num.saturating_mul(target);
        let quotient = scaled / self.den;
        let remainder = (scaled % self.den).unsigned_abs();
        let adjust = if remainder.saturating_mul(2) >= self.den.unsigned_abs() {
            if scaled >= 0 { 1 } else { -1 }
        } else {
            0
        };
        quotient.saturating_add(adjust)
    }

    /// Converts to nanoseconds, rounding to nearest (ties away from zero).
    pub(crate) fn to_nanoseconds_rounded(self) -> i128 {
        self.to_ticks_rounded(1_000_000_000)
    }
}

impl Seconds {
    // Scales both operands by the reduced (lcm) denominator before
    // combining, so equal large denominators cancel instead of squaring.
    fn combine(self, rhs: Self, subtract: bool) -> Self {
        let gcd = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs());
        let gcd = i128::try_from(gcd)
            .ok()
            .filter(|&value| value > 0)
            .unwrap_or(1);
        let self_scale = rhs.den / gcd;
        let rhs_scale = self.den / gcd;
        let left = self.num.saturating_mul(self_scale);
        let right = rhs.num.saturating_mul(rhs_scale);
        Self::new(
            if subtract {
                left.saturating_sub(right)
            } else {
                left.saturating_add(right)
            },
            self.den.saturating_mul(self_scale),
        )
    }
}

impl std::ops::Add for Seconds {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.combine(rhs, false)
    }
}

impl std::ops::Sub for Seconds {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.combine(rhs, true)
    }
}

impl std::ops::Neg for Seconds {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

/// Least common multiple with an inclusive cap; `None` when it exceeds it.
pub(crate) fn lcm_capped(a: u128, b: u128, cap: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let divisor = gcd_u128(a, b);
    let value = (a / divisor).checked_mul(b)?;
    (value <= cap).then_some(value)
}

fn descriptor(tag: u8, body: &[u8]) -> Vec<u8> {
    let len = u32::try_from(body.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(body.len().saturating_add(5));
    out.push(tag);
    out.push(0x80 | u8::try_from((len >> 21) & 0x7F).unwrap_or(0xFF));
    out.push(0x80 | u8::try_from((len >> 14) & 0x7F).unwrap_or(0xFF));
    out.push(0x80 | u8::try_from((len >> 7) & 0x7F).unwrap_or(0xFF));
    out.push(u8::try_from(len & 0x7F).unwrap_or(0x7F));
    out.extend_from_slice(body);
    out
}

/// Builds an `esds` body (version/flags included) for `object_type`.
pub(crate) fn esds_body(object_type: u8, asc: &[u8]) -> Vec<u8> {
    let mut decoder_cfg = Vec::with_capacity(asc.len().saturating_add(18));
    decoder_cfg.extend_from_slice(&[object_type, 0x15, 0, 0, 0]);
    decoder_cfg.extend_from_slice(&0_u32.to_be_bytes());
    decoder_cfg.extend_from_slice(&0_u32.to_be_bytes());
    decoder_cfg.extend_from_slice(&descriptor(0x05, asc));
    let mut es_desc = Vec::with_capacity(decoder_cfg.len().saturating_add(12));
    // Keep `ES_ID = 0` for output parity with the previous `containr` muxer;
    // readers resolve tracks by the sample entry, not this descriptor field.
    es_desc.extend_from_slice(&[0x00, 0x00, 0x00]);
    es_desc.extend_from_slice(&descriptor(0x04, &decoder_cfg));
    es_desc.extend_from_slice(&descriptor(0x06, &[0x02]));
    let mut esds = Vec::with_capacity(es_desc.len().saturating_add(5));
    esds.extend_from_slice(&[0, 0, 0, 0]);
    esds.extend_from_slice(&descriptor(0x03, &es_desc));
    esds
}

/// Converts a Matroska `OpusHead` payload to an ISO-BMFF `dOps` body.
///
/// # Errors
/// Returns an error for a truncated or non-OpusHead payload.
pub(crate) fn opus_head_to_dops(head: &[u8]) -> Result<Vec<u8>, Error> {
    if head.len() < 19 || !head.starts_with(b"OpusHead") {
        return Err(Error::invalid("invalid OpusHead for dOps conversion"));
    }
    let channels = head[9];
    if channels == 0 {
        return Err(Error::invalid("OpusHead declares zero channels"));
    }
    let pre_skip = u16::from_le_bytes([head[10], head[11]]);
    let input_rate = u32::from_le_bytes(head[12..16].try_into().unwrap_or([0; 4]));
    let gain = u16::from_le_bytes([head[16], head[17]]);
    let mapping_family = head[18];
    let mut out = Vec::with_capacity(head.len());
    out.push(0);
    out.push(channels);
    out.extend_from_slice(&pre_skip.to_be_bytes());
    out.extend_from_slice(&input_rate.to_be_bytes());
    out.extend_from_slice(&gain.to_be_bytes());
    out.push(mapping_family);
    if mapping_family != 0 {
        // The channel-mapping table is `stream count` + `coupled count` + one
        // byte per channel; copy exactly that many bytes so a truncated table
        // is rejected and trailing garbage is not carried into `dOps`.
        let table_len = 2_usize.saturating_add(usize::from(channels));
        let table = head
            .get(19..19_usize.saturating_add(table_len))
            .ok_or_else(|| Error::invalid("OpusHead channel mapping table is truncated"))?;
        out.extend_from_slice(table);
    }
    Ok(out)
}

/// Converts an ISO-BMFF `dOps` body to a Matroska `OpusHead` payload.
///
/// # Errors
/// Returns an error for a truncated or unsupported `dOps` record.
pub(crate) fn dops_to_opus_head(dops: &[u8]) -> Result<Vec<u8>, Error> {
    if dops.len() < 11 {
        return Err(Error::invalid("dOps record is too short"));
    }
    if dops[0] != 0 {
        return Err(Error::invalid("unsupported dOps version"));
    }
    let channels = dops[1];
    if channels == 0 {
        return Err(Error::invalid("dOps declares zero channels"));
    }
    let pre_skip = u16::from_be_bytes([dops[2], dops[3]]);
    let input_rate = u32::from_be_bytes(dops[4..8].try_into().unwrap_or([0; 4]));
    let gain = i16::from_be_bytes([dops[8], dops[9]]);
    let mapping_family = dops[10];
    let mut out = Vec::with_capacity(19 + dops.len().saturating_sub(11));
    out.extend_from_slice(b"OpusHead");
    out.push(1);
    out.push(channels);
    out.extend_from_slice(&pre_skip.to_le_bytes());
    // `OpusHead` stores the input sample rate little-endian (RFC 7845 §5.1);
    // only `dOps` uses big-endian.
    out.extend_from_slice(&input_rate.to_le_bytes());
    out.extend_from_slice(&gain.to_le_bytes());
    out.push(mapping_family);
    if mapping_family != 0 {
        // `dOps` carries the same `stream count` + `coupled count` + one byte
        // per channel table as `OpusHead`. Copy exactly that table: accepting a
        // truncated record would emit an `OpusHead` that the inverse
        // converter rejects, and copying `dops[11..]` would also carry
        // trailing garbage into the Matroska codec private data.
        let table_len = 2_usize.saturating_add(usize::from(channels));
        let table = dops
            .get(11..11_usize.saturating_add(table_len))
            .ok_or_else(|| Error::invalid("dOps channel mapping table is truncated"))?;
        out.extend_from_slice(table);
    }
    Ok(out)
}

struct Vp9Features {
    profile: Option<u8>,
    level: Option<u8>,
    bit_depth: Option<u8>,
    chroma_subsampling: Option<u8>,
    full_range: Option<bool>,
    colour_primaries: Option<u8>,
    transfer: Option<u8>,
    matrix: Option<u8>,
    init_data: Vec<u8>,
}

fn parse_vp9_codec_private(data: &[u8]) -> Option<Vp9Features> {
    let mut features = Vp9Features {
        profile: None,
        level: None,
        bit_depth: None,
        chroma_subsampling: None,
        full_range: None,
        colour_primaries: None,
        transfer: None,
        matrix: None,
        init_data: Vec::new(),
    };
    let mut idx = 0_usize;
    while idx < data.len() {
        let id = *data.get(idx)?;
        let len = usize::from(*data.get(idx.checked_add(1)?)?);
        idx = idx.checked_add(2)?;
        let end = idx.checked_add(len)?;
        let value = data.get(idx..end)?;
        idx = end;
        if (1..=8).contains(&id) {
            if len != 1 {
                return None;
            }
            let byte = *value.first()?;
            match id {
                1 => features.profile = Some(byte),
                2 => features.level = Some(byte),
                3 => features.bit_depth = Some(byte),
                4 => features.chroma_subsampling = Some(byte),
                5 => features.full_range = Some(byte != 0),
                6 => features.colour_primaries = Some(byte),
                7 => features.transfer = Some(byte),
                8 => features.matrix = Some(byte),
                _ => {}
            }
        } else if id == 9 {
            features.init_data = value.to_vec();
        }
    }
    Some(features)
}

fn vp9_features_to_codec_private(features: &Vp9Features) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut push = |id: u8, value: u8| {
        out.push(id);
        out.push(1);
        out.push(value);
    };
    if let Some(value) = features.profile {
        push(1, value);
    }
    if let Some(value) = features.level {
        push(2, value);
    }
    if let Some(value) = features.bit_depth {
        push(3, value);
    }
    if let Some(value) = features.chroma_subsampling {
        push(4, value);
    }
    if let Some(value) = features.full_range {
        push(5, u8::from(value));
    }
    if let Some(value) = features.colour_primaries {
        push(6, value);
    }
    if let Some(value) = features.transfer {
        push(7, value);
    }
    if let Some(value) = features.matrix {
        push(8, value);
    }
    if !features.init_data.is_empty() {
        // Record id 9 carries a one-byte length, so longer init data cannot be
        // represented; fail instead of silently writing an incomplete record.
        let len = u8::try_from(features.init_data.len()).map_err(|_| {
            Error::invalid("VP9 initialization data exceeds the Matroska record length")
        })?;
        out.push(9);
        out.push(len);
        out.extend_from_slice(&features.init_data);
    }
    Ok(out)
}

/// Converts a `vpcC` body to Matroska VP9 codec-feature records; returns an
/// empty payload for bodies that do not parse.
pub(crate) fn vpcc_to_codec_private(body: &[u8]) -> Result<Vec<u8>, Error> {
    let parse = |body: &[u8]| -> Option<Vp9Features> {
        if *body.first()? != 1 {
            return None;
        }
        let packed = *body.get(6)?;
        let chroma = (packed >> 1) & 0x07;
        if chroma > 3 {
            return None;
        }
        let size = u16::from_be_bytes([*body.get(10)?, *body.get(11)?]);
        let end = 12_usize.checked_add(usize::from(size))?;
        Some(Vp9Features {
            profile: Some(*body.get(4)?),
            level: Some(*body.get(5)?),
            bit_depth: Some(packed >> 4),
            chroma_subsampling: Some(chroma),
            full_range: Some(packed & 1 != 0),
            colour_primaries: Some(*body.get(7)?),
            transfer: Some(*body.get(8)?),
            matrix: Some(*body.get(9)?),
            init_data: body.get(12..end)?.to_vec(),
        })
    };
    parse(body).map_or_else(
        || Ok(Vec::new()),
        |features| vp9_features_to_codec_private(&features),
    )
}

/// Converts Matroska VP9 codec-feature records to a `vpcC` body.
pub(crate) fn codec_private_to_vpcc(data: &[u8]) -> Option<Vec<u8>> {
    if data.is_empty() {
        return None;
    }
    let features = parse_vp9_codec_private(data)?;
    let bit_depth = features.bit_depth.unwrap_or(8);
    let chroma = features.chroma_subsampling.unwrap_or(0);
    let matrix = features.matrix.unwrap_or(1);
    if bit_depth > 15
        || chroma > 3
        || (matrix == 0 && chroma != 3)
        || features.init_data.len() > usize::from(u16::MAX)
    {
        return None;
    }
    let packed = (bit_depth << 4) | (chroma << 1) | u8::from(features.full_range.unwrap_or(false));
    let size = u16::try_from(features.init_data.len()).ok()?;
    let mut out = Vec::with_capacity(12_usize.saturating_add(features.init_data.len()));
    out.extend_from_slice(&[1, 0, 0, 0]);
    out.push(features.profile.unwrap_or(0));
    out.push(features.level.unwrap_or(0));
    out.push(packed);
    out.push(features.colour_primaries.unwrap_or(1));
    out.push(features.transfer.unwrap_or(1));
    out.push(matrix);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(&features.init_data);
    Some(out)
}
