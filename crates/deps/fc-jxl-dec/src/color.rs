//! Colour conversion, restoration filters and blending stages.
//!
//! Pipeline order mirrors the spec render pipeline: chroma upsampling,
//! Gaborish, EPF passes, upsampling, XYB->encoded conversion, blending.

use crate::bit_reader::BitReader;
use crate::entropy::{Histograms, SymbolReader};
use crate::error::{Error, Result};
use crate::frame_header::FrameHeader;
use crate::headers::{ColorEncoding, ColorSpace, Primaries, TransferFunction, WhitePoint};

// ---------------------------------------------------------------------------
// Transfer functions (scalar, spec formulas)
// ---------------------------------------------------------------------------

pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub(crate) fn bt709_to_linear(c: f32) -> f32 {
    if c < 0.081 {
        c / 4.5
    } else {
        ((c + 0.099) / 1.099).powf(1.0 / 0.45)
    }
}

pub(crate) fn linear_to_bt709(c: f32) -> f32 {
    if c < 0.018 {
        4.5 * c
    } else {
        1.099 * c.powf(0.45) - 0.099
    }
}

/// PQ (ST 2084) electro-optical transfer, input in units of the display
/// peak (1.0 = 10000 nits * intensity scaling handled by caller).
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
)]
pub(crate) fn linear_to_pq(c: f32) -> f32 {
    let c = c.max(0.0);
    let m1 = 0.159_301_757_812_5_f32;
    let m2 = 78.84375f32;
    let c1 = 0.835_937_5_f32;
    let c2 = 18.851_562_5_f32;
    let c3 = 18.6875f32;
    let cp = c.powf(m1);
    ((c1 + c2 * cp) / (1.0 + c3 * cp)).powf(m2)
}

#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
)]
pub(crate) fn pq_to_linear(c: f32) -> f32 {
    let m1 = 0.159_301_757_812_5_f32;
    let m2 = 78.84375f32;
    let c1 = 0.835_937_5_f32;
    let c2 = 18.851_562_5_f32;
    let c3 = 18.6875f32;
    let cp = c.clamp(0.0, 1.0).powf(1.0 / m2);
    let num = (cp - c1).max(0.0);
    let den = c2 - c3 * cp;
    (num / den.max(1e-12)).powf(1.0 / m1)
}

/// Encoded -> linear for a structured transfer function (gamma stored as
/// the display gamma `1/g` exponent applied to linear values).
#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
pub(crate) fn tf_to_linear(enc: &ColorEncoding, v: f32) -> f32 {
    if enc.have_gamma {
        let g = enc.gamma as f32 * 1e-7;
        if g <= 0.0 {
            return v;
        }
        return v.abs().powf(1.0 / g).copysign(v);
    }
    match enc.transfer_function {
        TransferFunction::Srgb => srgb_to_linear(v),
        TransferFunction::Bt709 => bt709_to_linear(v),
        TransferFunction::Dci => v.abs().powf(2.6).copysign(v),
        TransferFunction::Pq => pq_to_linear(v),
        // Linear, Hlg (approximated as linear scene values), unknown.
        TransferFunction::Linear | TransferFunction::Hlg | TransferFunction::UnknownTf => v,
    }
}

/// Linear -> encoded for a structured transfer function.
#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
pub(crate) fn linear_to_tf(enc: &ColorEncoding, v: f32) -> f32 {
    if enc.have_gamma {
        let g = enc.gamma as f32 * 1e-7;
        if g <= 0.0 {
            return v;
        }
        return v.abs().powf(g).copysign(v);
    }
    match enc.transfer_function {
        TransferFunction::Srgb => linear_to_srgb(v),
        TransferFunction::Bt709 => linear_to_bt709(v),
        TransferFunction::Dci => v.abs().powf(1.0 / 2.6).copysign(v),
        TransferFunction::Pq => linear_to_pq(v),
        TransferFunction::Linear | TransferFunction::Hlg | TransferFunction::UnknownTf => v,
    }
}

// ---------------------------------------------------------------------------
// 3x3 matrices over f64 (XYZ conversions)
// ---------------------------------------------------------------------------

pub(crate) type Mat3 = [[f64; 3]; 3];

pub(crate) fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub(crate) fn mat_inv(m: &Mat3) -> Result<Mat3> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det == 0.0 || !det.is_finite() {
        return Err(Error::InvalidValue("singular colour matrix"));
    }
    let inv_det = 1.0 / det;
    Ok([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ])
}

fn white_xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Matrix mapping linear RGB with the given primaries/white to XYZ.
#[allow(
    clippy::many_single_char_names,
    reason = "spec formula variables keep their conventional single-letter names"
)]
pub(crate) fn primaries_to_xyz(r: (f64, f64), g: (f64, f64), b: (f64, f64), w: (f64, f64)) -> Mat3 {
    let p: Mat3 = [
        [r.0 / r.1, g.0 / g.1, b.0 / b.1],
        [1.0, 1.0, 1.0],
        [
            (1.0 - r.0 - r.1) / r.1,
            (1.0 - g.0 - g.1) / g.1,
            (1.0 - b.0 - b.1) / b.1,
        ],
    ];
    let white = white_xyz(w.0, w.1);
    // Solve p * s = white via the inverse.
    let Ok(pinv) = mat_inv(&p) else {
        return [[0.0; 3]; 3];
    };
    let s = [
        pinv[0][0] * white[0] + pinv[0][1] * white[1] + pinv[0][2] * white[2],
        pinv[1][0] * white[0] + pinv[1][1] * white[1] + pinv[1][2] * white[2],
        pinv[2][0] * white[0] + pinv[2][1] * white[1] + pinv[2][2] * white[2],
    ];
    [
        [p[0][0] * s[0], p[0][1] * s[1], p[0][2] * s[2]],
        [s[0], s[1], s[2]],
        [p[2][0] * s[0], p[2][1] * s[1], p[2][2] * s[2]],
    ]
}

#[allow(
    clippy::many_single_char_names,
    reason = "spec formula variables keep their conventional single-letter names"
)]
pub(crate) fn primaries_to_xyz_d50(
    r: (f64, f64),
    g: (f64, f64),
    b: (f64, f64),
    w: (f64, f64),
) -> Result<Mat3> {
    let m = primaries_to_xyz(r, g, b, w);
    let adapt = adapt_to_xyz_d50(w)?;
    Ok(mat_mul(&adapt, &m))
}

/// Bradford chromatic adaptation from the given white point to D50.
pub(crate) fn adapt_to_xyz_d50(w: (f64, f64)) -> Result<Mat3> {
    const BRADFORD: Mat3 = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let d50 = white_xyz(0.3457, 0.3585);
    let src = white_xyz(w.0, w.1);
    let cone_src = apply_mat(&BRADFORD, &src);
    let cone_dst = apply_mat(&BRADFORD, &d50);
    let mut scale = [[0.0; 3]; 3];
    for i in 0..3 {
        scale[i][i] = cone_dst[i] / cone_src[i];
    }
    let adapted = mat_mul(&scale, &BRADFORD);
    let inv = mat_inv(&BRADFORD)?;
    Ok(mat_mul(&inv, &adapted))
}

pub(crate) fn apply_mat(m: &Mat3, v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn encoding_primaries_xy(enc: &ColorEncoding) -> ((f64, f64), (f64, f64), (f64, f64)) {
    match enc.primaries {
        Primaries::Srgb => ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
        Primaries::Bt2100 => ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
        Primaries::P3 => ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
        Primaries::Custom => (
            xy_i32(enc.custom_primaries[0]),
            xy_i32(enc.custom_primaries[1]),
            xy_i32(enc.custom_primaries[2]),
        ),
    }
}

pub(crate) fn encoding_white_xy(enc: &ColorEncoding) -> (f64, f64) {
    match enc.white_point {
        WhitePoint::D65 => (0.3127, 0.3290),
        WhitePoint::Custom => xy_i32(enc.white_xy),
        WhitePoint::E => (1.0 / 3.0, 1.0 / 3.0),
        WhitePoint::Dci => (0.314, 0.351),
    }
}

fn xy_i32(v: (i32, i32)) -> (f64, f64) {
    (f64::from(v.0) / 1_000_000.0, f64::from(v.1) / 1_000_000.0)
}

pub(crate) const SRGB_PRIMARIES: ((f64, f64), (f64, f64), (f64, f64)) =
    ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06));
pub(crate) const D65: (f64, f64) = (0.3127, 0.3290);

/// Linear-RGB (in the encoding's primaries) -> linear sRGB matrix.
pub(crate) fn linear_to_srgb_matrix(enc: &ColorEncoding) -> Result<Mat3> {
    let (r, g, b) = encoding_primaries_xy(enc);
    let w = encoding_white_xy(enc);
    if (r, g, b) == SRGB_PRIMARIES && w == D65 {
        return Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    let orig_to_xyzd50 = primaries_to_xyz_d50(r, g, b, w)?;
    let srgb_to_xyzd50 =
        primaries_to_xyz_d50(SRGB_PRIMARIES.0, SRGB_PRIMARIES.1, SRGB_PRIMARIES.2, D65)?;
    let xyzd50_to_orig = mat_inv(&orig_to_xyzd50)?;
    let orig_to_srgb = mat_mul(&mat_inv(&srgb_to_xyzd50)?, &orig_to_xyzd50);
    let _ = xyzd50_to_orig;
    Ok(orig_to_srgb)
}

// ---------------------------------------------------------------------------
// XYB -> encoded-space conversion
// ---------------------------------------------------------------------------

pub(crate) struct XybConvertParams {
    pub mat: [f32; 9],
    pub bias_cbrt: [f32; 3],
    pub scaled_bias: [f32; 3],
    pub intensity_scale: f32,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn xyb_params(
    file_header: &crate::headers::FileHeader,
    intensity_target: f32,
) -> Result<XybConvertParams> {
    let opsin = &file_header.transform_data.opsin;
    let mut inverse = opsin.inverse_matrix;
    let enc = &file_header.metadata.color_encoding;
    if !enc.want_icc && enc.color_space != ColorSpace::Xyb {
        match enc.color_space {
            ColorSpace::Rgb => {
                if enc.primaries != Primaries::Srgb || enc.white_point != WhitePoint::D65 {
                    let (r, g, b) = encoding_primaries_xy(enc);
                    let w = encoding_white_xy(enc);
                    let srgb_to_xyzd50 = primaries_to_xyz_d50(
                        SRGB_PRIMARIES.0,
                        SRGB_PRIMARIES.1,
                        SRGB_PRIMARIES.2,
                        D65,
                    )?;
                    let orig_to_xyz = primaries_to_xyz(r, g, b, w);
                    let adapt = adapt_to_xyz_d50(w)?;
                    let orig_d50 = mat_mul(&adapt, &orig_to_xyz);
                    let to_orig = mat_mul(&mat_inv(&orig_d50)?, &srgb_to_xyzd50);
                    let base: Mat3 = [
                        [
                            f64::from(inverse[0]),
                            f64::from(inverse[1]),
                            f64::from(inverse[2]),
                        ],
                        [
                            f64::from(inverse[3]),
                            f64::from(inverse[4]),
                            f64::from(inverse[5]),
                        ],
                        [
                            f64::from(inverse[6]),
                            f64::from(inverse[7]),
                            f64::from(inverse[8]),
                        ],
                    ];
                    let combined = mat_mul(&to_orig, &base);
                    for i in 0..3 {
                        for j in 0..3 {
                            inverse[i * 3 + j] = combined[i][j] as f32;
                        }
                    }
                }
            }
            ColorSpace::Gray => {
                let lum = [0.2126f32, 0.7152, 0.0722];
                inverse.fill(0.0);
                for i in 0..3 {
                    inverse[i * 3..i * 3 + 3].copy_from_slice(&lum);
                }
            }
            ColorSpace::Xyb => {}
        }
    }
    let intensity_scale = 255.0 / intensity_target;
    Ok(XybConvertParams {
        mat: inverse,
        bias_cbrt: opsin.opsin_biases.map(f32::cbrt),
        scaled_bias: opsin.opsin_biases.map(|x| x * intensity_scale),
        intensity_scale,
    })
}

/// Converts one XYB pixel to encoded-space RGB (original primaries/TF).
#[allow(
    clippy::many_single_char_names,
    reason = "spec formula variables keep their conventional single-letter names"
)]
pub(crate) fn xyb_to_encoded(
    params: &XybConvertParams,
    enc: &ColorEncoding,
    x: f32,
    y: f32,
    b: f32,
) -> [f32; 3] {
    let l_in = y + x - params.bias_cbrt[0];
    let m_in = y - x - params.bias_cbrt[1];
    let s_in = b - params.bias_cbrt[2];
    let scale = params.intensity_scale;
    let l = l_in * l_in * (l_in * scale) + params.scaled_bias[0];
    let m = m_in * m_in * (m_in * scale) + params.scaled_bias[1];
    let s = s_in * s_in * (s_in * scale) + params.scaled_bias[2];
    let mat = params.mat;
    let r = mat[0] * l + mat[1] * m + mat[2] * s;
    let g = mat[3] * l + mat[4] * m + mat[5] * s;
    let bb = mat[6] * l + mat[7] * m + mat[8] * s;
    if enc.want_icc || enc.color_space == ColorSpace::Xyb {
        // Working space is linear in the (unknown/HDR) primaries; callers
        // apply the TF of the encoding (sRGB default for XYB/ICC).
        [r, g, bb]
    } else {
        [
            linear_to_tf(enc, r),
            linear_to_tf(enc, g),
            linear_to_tf(enc, bb),
        ]
    }
}

// ---------------------------------------------------------------------------
// ICC profile decompression + matrix conversion
// ---------------------------------------------------------------------------

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn read_u8(&mut self) -> Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or(Error::InvalidValue("ICC stream"))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(Error::SizeOverflow)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(Error::InvalidValue("ICC stream"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut value: u64 = 0;
        let mut shift = 0u32;
        while shift < 63 {
            let b = self.read_u8()?;
            value |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        Ok(value)
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
}

fn icc_predict_header(idx: usize, output_size: u32, header: &[u8]) -> u8 {
    match idx {
        0..=3 => output_size.to_be_bytes()[idx],
        8 => 4,
        12..=23 => b"mntrRGB XYZ "[idx - 12],
        36..=39 => b"acsp"[idx - 36],
        41..=43 => {
            if header.get(40) == Some(&b'A') {
                b"PL\0"[idx - 41]
            } else if header.get(40) == Some(&b'M') {
                b"SFT"[idx - 41]
            } else if header.get(40) == Some(&b'S') && header.get(41) == Some(&b'G') {
                b"\0I "[idx - 41]
            } else if header.get(40) == Some(&b'S') && header.get(41) == Some(&b'U') {
                b"\0NW"[idx - 41]
            } else {
                0
            }
        }
        70 => 246,
        71 => 214,
        73 => 1,
        78 => 211,
        79 => 45,
        80..=83 => header.get(4 + idx - 80).copied().unwrap_or(0),
        _ => 0,
    }
}

fn shuffle_w2(bytes: &[u8]) -> Vec<u8> {
    let height = bytes.len() / 2;
    let odd = bytes.len() % 2;
    let mut out = Vec::with_capacity(bytes.len());
    for idx in 0..height {
        out.push(bytes[idx]);
        out.push(bytes[idx + height + odd]);
    }
    if odd != 0 {
        out.push(bytes[height]);
    }
    out
}

fn shuffle_w4(bytes: &[u8]) -> Vec<u8> {
    let len = bytes.len();
    let step = len / 4;
    let wide_count = len % 4;
    let mut out = Vec::with_capacity(len);
    for idx in 0..step {
        let mut base = idx;
        for _ in 0..wide_count {
            out.push(bytes[base]);
            base += step + 1;
        }
        for _ in wide_count..4 {
            out.push(bytes[base]);
            base += step;
        }
    }
    for idx in 1..=wide_count {
        out.push(bytes[(step + 1) * idx - 1]);
    }
    out
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
fn decompress_icc_inner(command_stream: &[u8]) -> Result<Vec<u8>> {
    const COMMON_TAGS: [&[u8; 4]; 19] = [
        b"rTRC", b"rXYZ", b"cprt", b"wtpt", b"bkpt", b"rXYZ", b"gXYZ", b"bXYZ", b"kXYZ", b"rTRC",
        b"gTRC", b"bTRC", b"kTRC", b"chad", b"desc", b"chrm", b"dmnd", b"dmdd", b"lumi",
    ];
    let mut stream = ByteCursor {
        data: command_stream,
        pos: 0,
    };
    let output_size = stream.read_varint()?;
    let commands_size = stream.read_varint()?;
    // Bound expansion before allocating: decompressed ICC is at most a
    // small multiple of the entropy-coded command stream (and an absolute
    // ceiling), never the raw 256 MiB a crafted varint could claim.
    if output_size > (1 << 24) || output_size > command_stream.len() as u64 * 8 + 4096 {
        return Err(Error::InvalidValue("ICC profile too large"));
    }
    let bytes_read = stream.pos as u64;
    if bytes_read + commands_size > command_stream.len() as u64
        || output_size.saturating_add(65536) < command_stream.len() as u64
    {
        return Err(Error::InvalidValue("ICC stream size"));
    }
    let commands = stream.read_exact(commands_size as usize)?.to_vec();
    let mut commands_cursor = ByteCursor {
        data: &commands,
        pos: 0,
    };
    // Header (up to 128 bytes) with prediction.
    let header_size = (output_size as usize).min(128);
    let header_data = stream.read_exact(header_size)?.to_vec();
    let mut profile: Vec<u8> = Vec::new();
    profile
        .try_reserve_exact(output_size as usize)
        .map_err(|_| Error::SizeOverflow)?;
    for (idx, &e) in header_data.iter().enumerate() {
        let p = icc_predict_header(idx, output_size as u32, &header_data);
        profile.push(p.wrapping_add(e));
    }
    if output_size <= 128 {
        return Ok(profile);
    }
    profile.resize(output_size as usize, 0);
    let mut write_pos = 128usize;
    // Tag list.
    let v = commands_cursor.read_varint()?;
    if v >= 1 {
        let num_tags = v - 1;
        if (output_size - 128) / 12 < num_tags {
            return Err(Error::InvalidValue("ICC tag count"));
        }
        let num_tags = num_tags as u32;
        if write_pos + 4 > profile.len() {
            return Err(Error::InvalidValue("ICC tag table overflow"));
        }
        profile[write_pos..write_pos + 4].copy_from_slice(&num_tags.to_be_bytes());
        write_pos += 4;
        let mut prev_tagstart = num_tags
            .checked_mul(12)
            .and_then(|x| x.checked_add(128))
            .ok_or(Error::SizeOverflow)?;
        let mut prev_tagsize: u32 = 0;
        while let Ok(command) = commands_cursor.read_u8() {
            let tagcode = command & 63;
            let tag: [u8; 4] = match tagcode {
                0 => break,
                1 => {
                    let mut t = [0u8; 4];
                    t.copy_from_slice(stream.read_exact(4)?);
                    t
                }
                2..=20 => *COMMON_TAGS[(tagcode - 2) as usize],
                _ => return Err(Error::InvalidValue("ICC tag code")),
            };
            let tagstart = if command & 64 == 0 {
                prev_tagstart
                    .checked_add(prev_tagsize)
                    .ok_or(Error::SizeOverflow)?
            } else {
                u32::try_from(commands_cursor.read_varint()?)
                    .map_err(|_| Error::InvalidValue("ICC tag start"))?
            };
            let tagsize = if command & 128 != 0 {
                u32::try_from(commands_cursor.read_varint()?)
                    .map_err(|_| Error::InvalidValue("ICC tag size"))?
            } else {
                match &tag {
                    b"rXYZ" | b"gXYZ" | b"bXYZ" | b"kXYZ" | b"wtpt" | b"bkpt" | b"lumi" => 20,
                    _ => prev_tagsize,
                }
            };
            if u64::from(tagstart) + u64::from(tagsize) > output_size {
                return Err(Error::InvalidValue("ICC tag range"));
            }
            prev_tagstart = tagstart;
            prev_tagsize = tagsize;
            icc_write_entry(&mut profile, &mut write_pos, tag, tagstart, tagsize)?;
            if tagcode == 2 {
                icc_write_entry(&mut profile, &mut write_pos, *b"gTRC", tagstart, tagsize)?;
                icc_write_entry(&mut profile, &mut write_pos, *b"bTRC", tagstart, tagsize)?;
            } else if tagcode == 3 {
                icc_write_entry(
                    &mut profile,
                    &mut write_pos,
                    *b"gXYZ",
                    tagstart + tagsize,
                    tagsize,
                )?;
                icc_write_entry(
                    &mut profile,
                    &mut write_pos,
                    *b"bXYZ",
                    tagstart + tagsize * 2,
                    tagsize,
                )?;
            }
        }
    }
    // Tag data commands.
    while commands_cursor.remaining() > 0 {
        let command = commands_cursor.read_u8()?;
        icc_single_command(
            &mut stream,
            &mut commands_cursor,
            &mut profile,
            &mut write_pos,
            command,
        )?;
    }
    if write_pos != output_size as usize {
        // Trailing padding may remain unwritten; spec requires exact size.
        if write_pos > output_size as usize {
            return Err(Error::InvalidValue("ICC output size"));
        }
        profile.truncate(output_size as usize);
    }
    if stream.remaining() != 0 {
        return Err(Error::InvalidValue("ICC stream not fully consumed"));
    }
    Ok(profile)
}

fn icc_write_entry(
    profile: &mut [u8],
    wp: &mut usize,
    tag: [u8; 4],
    start: u32,
    size: u32,
) -> Result<()> {
    if *wp + 12 > profile.len() {
        return Err(Error::InvalidValue("ICC tag table overflow"));
    }
    profile[*wp..*wp + 4].copy_from_slice(&tag);
    profile[*wp + 4..*wp + 8].copy_from_slice(&start.to_be_bytes());
    profile[*wp + 8..*wp + 12].copy_from_slice(&size.to_be_bytes());
    *wp += 12;
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single spec command-dispatch procedure; splitting would obscure the command table"
)]
fn icc_single_command(
    stream: &mut ByteCursor<'_>,
    commands: &mut ByteCursor<'_>,
    profile: &mut [u8],
    write_pos: &mut usize,
    command: u8,
) -> Result<()> {
    const COMMON_DATA: [&[u8; 4]; 8] = [
        b"XYZ ", b"desc", b"text", b"mluc", b"para", b"curv", b"sf32", b"gbd ",
    ];
    match command {
        1 => {
            let num = usize::try_from(commands.read_varint()?).map_err(|_| Error::SizeOverflow)?;
            let bytes = stream.read_exact(num)?.to_vec();
            if write_pos
                .checked_add(num)
                .is_none_or(|end| end > profile.len())
            {
                return Err(Error::InvalidValue("ICC command overruns profile"));
            }
            profile[*write_pos..*write_pos + num].copy_from_slice(&bytes);
            *write_pos += num;
        }
        2 | 3 => {
            let num = usize::try_from(commands.read_varint()?).map_err(|_| Error::SizeOverflow)?;
            let bytes = stream.read_exact(num)?.to_vec();
            let bytes = if command == 2 {
                shuffle_w2(&bytes)
            } else {
                shuffle_w4(&bytes)
            };
            if write_pos
                .checked_add(num)
                .is_none_or(|end| end > profile.len())
            {
                return Err(Error::InvalidValue("ICC command overruns profile"));
            }
            profile[*write_pos..*write_pos + num].copy_from_slice(&bytes);
            *write_pos += num;
        }
        4 => {
            let flags = commands.read_u8()?;
            let width = ((flags & 3) + 1) as usize;
            let order = ((flags >> 2) & 3) as usize;
            if width == 3 || order == 3 {
                return Err(Error::InvalidValue("ICC predictor command"));
            }
            let stride = if flags & 16 == 0 {
                width
            } else {
                let stride =
                    usize::try_from(commands.read_varint()?).map_err(|_| Error::SizeOverflow)?;
                if stride < width {
                    return Err(Error::InvalidValue("ICC predictor stride"));
                }
                stride
            };
            if stride.saturating_mul(4) >= *write_pos {
                return Err(Error::InvalidValue("ICC predictor range"));
            }
            let num = usize::try_from(commands.read_varint()?).map_err(|_| Error::SizeOverflow)?;
            let bytes = stream.read_exact(num)?.to_vec();
            let bytes = match width {
                1 => bytes,
                2 => shuffle_w2(&bytes),
                _ => shuffle_w4(&bytes),
            };
            let mut i = 0usize;
            while i < num {
                let base_position = *write_pos;
                let mut prev = [0u32; 3];
                for (j, p) in prev.iter_mut().take(order + 1).enumerate() {
                    let offset = base_position - stride * (j + 1);
                    let mut p_bytes = [0u8; 4];
                    p_bytes[(4 - width)..].copy_from_slice(&profile[offset..offset + width]);
                    *p = u32::from_be_bytes(p_bytes);
                }
                let predicted = match order {
                    0 => prev[0],
                    1 => 2u32.wrapping_mul(prev[0]).wrapping_sub(prev[1]),
                    _ => 3u32
                        .wrapping_mul(prev[0].wrapping_sub(prev[1]))
                        .wrapping_add(prev[2]),
                };
                let take = width.min(num - i);
                for j in 0..take {
                    if *write_pos >= profile.len() {
                        return Err(Error::InvalidValue("ICC command overruns profile"));
                    }
                    let val =
                        u32::from(bytes[i + j]).wrapping_add(predicted >> (8 * (width - 1 - j)));
                    profile[*write_pos] = val as u8;
                    *write_pos += 1;
                }
                i += width;
            }
        }
        10 => {
            let start = *write_pos;
            if start + 20 > profile.len() {
                return Err(Error::InvalidValue("ICC command overruns profile"));
            }
            profile[start..start + 4].copy_from_slice(b"XYZ ");
            let rest = stream.read_exact(12)?.to_vec();
            profile[start + 8..start + 20].copy_from_slice(&rest);
            *write_pos += 20;
        }
        16..=23 => {
            let start = *write_pos;
            if start + 8 > profile.len() {
                return Err(Error::InvalidValue("ICC command overruns profile"));
            }
            profile[start..start + 4].copy_from_slice(COMMON_DATA[(command - 16) as usize]);
            *write_pos += 8;
        }
        _ => return Err(Error::InvalidValue("ICC command")),
    }
    Ok(())
}

fn icc_context(out_len: usize, prev1: u8, prev2: u8) -> usize {
    if out_len <= 128 {
        return 0;
    }
    let p1 = match prev1 {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=1 => 2,
        2..=15 => 4,
        241..=254 => 5,
        255 => 6,
        _ => 7,
    };
    let p2 = match prev2 {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=15 => 2,
        241..=255 => 3,
        _ => 4,
    };
    1 + p1 + 8 * p2
}

/// Reads and decompresses the compressed ICC profile following the file
/// header (the `want_icc` path).
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn read_icc_profile(
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<Vec<u8>> {
    let len = br.read_u64_varlen()?;
    if len > (1 << 24) {
        return Err(Error::LimitExceeded("ICC profile size"));
    }
    let len = len as usize;
    let histograms = Histograms::decode(41, br, true, lz77_window)?;
    let mut reader = SymbolReader::new(&histograms, br, None, lz77_window)?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| Error::SizeOverflow)?;
    let mut prev: [u8; 2] = [0, 0];
    for _ in 0..len {
        let ctx = icc_context(out.len(), prev[0], prev[1]);
        let sym = reader.read_unsigned(br, &histograms, ctx)?;
        if sym >= 256 {
            return Err(Error::InvalidValue("ICC stream symbol"));
        }
        out.push(sym as u8);
        prev = [sym as u8, prev[0]];
    }
    reader.reclaim_window(lz77_window);
    reader.check_final_state(&histograms)?;
    decompress_icc_inner(&out)
}

/// Parsed matrix-based ICC profile used for colour conversion.
pub(crate) struct IccMatrix {
    /// Columns are the XYZ of R, G, B primaries (D50 PCS); for grayscale
    /// profiles column 0 holds `kXYZ` and the other columns are zero.
    pub xyz_columns: [[f64; 3]; 3],
    /// Tone reproduction curves as (gamma, table-or-parametric) closures
    /// are represented functionally by `trc` evaluators below.
    pub trc_r: Trc,
    pub trc_g: Trc,
    pub trc_b: Trc,
}

#[derive(Clone, Debug)]
pub(crate) enum Trc {
    Identity,
    Gamma(f32),
    Table(Vec<f32>),
    /// ICC `para` function type (0..=4) and the seven s15Fixed16 parameters
    /// in the spec order `g, a, b, c, d, e, f` (unused slots are zero).
    Parametric(u16, [f32; 7]),
}

impl Trc {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); float casts are spec arithmetic on bounded samples/counts"
    )]
    #[allow(
        clippy::many_single_char_names,
        reason = "spec formula variables keep their conventional single-letter names"
    )]
    pub(crate) fn eval(&self, v: f32) -> f32 {
        match self {
            Trc::Identity => v,
            Trc::Gamma(g) => v.abs().powf(*g).copysign(v),
            Trc::Table(t) => {
                if t.is_empty() {
                    return v;
                }
                let x = v.clamp(0.0, 1.0) * (t.len() - 1) as f32;
                let i = x.floor() as usize;
                let frac = x - i as f32;
                let a = t[i];
                let b = t[(i + 1).min(t.len() - 1)];
                a + (b - a) * frac
            }
            Trc::Parametric(func, p) => {
                // ICC.1 parametricCurveType equations on the encoded domain [0, 1].
                let x = v.clamp(0.0, 1.0);
                let [g, a, b, c, d, e, f] = *p;
                match *func {
                    0 => x.powf(g),
                    1 => {
                        let t = a * x + b;
                        if t >= 0.0 { t.powf(g) } else { 0.0 }
                    }
                    2 => {
                        let t = a * x + b;
                        if t >= 0.0 { t.powf(g) + c } else { c }
                    }
                    3 => {
                        if x >= d {
                            (a * x + b).powf(g)
                        } else {
                            c * x
                        }
                    }
                    _ => {
                        if x >= d {
                            (a * x + b).powf(g) + e
                        } else {
                            c * x + f
                        }
                    }
                }
            }
        }
    }

    /// Inverse: encoded value -> linear (TRCs in ICC are device->PCS
    /// curves applied to encoded values, so `eval` above is the
    /// linearization direction used here).
    pub(crate) fn linearize(&self, v: f32) -> f32 {
        // 'curv'/'para' TRCs map device values to linear-light PCS
        // proportional values; evaluate directly with the parametric
        // formulas' linearizing forms handled in `eval`.
        self.eval(v)
    }
}

fn be_u32(data: &[u8], offset: usize) -> Result<u32> {
    let end = offset.checked_add(4).ok_or(Error::SizeOverflow)?;
    let bytes = data
        .get(offset..end)
        .ok_or(Error::InvalidValue("truncated ICC profile"))?;
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| Error::InvalidValue("truncated ICC profile"))?;
    Ok(u32::from_be_bytes(arr))
}

#[allow(
    clippy::cast_possible_wrap,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn s15fixed16(data: &[u8], offset: usize) -> Result<f64> {
    Ok(f64::from(be_u32(data, offset)? as i32) / 65536.0)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn parse_trc(data: &[u8], offset: usize) -> Result<Trc> {
    // Every tag body read below stays within offset+40 (largest parametric
    // curve); reject offsets whose additions could wrap on 32-bit targets.
    if offset.checked_add(40).is_none() {
        return Err(Error::SizeOverflow);
    }
    let sig = data
        .get(offset..offset + 4)
        .ok_or(Error::InvalidValue("truncated ICC tag"))?;
    match sig {
        b"curv" => {
            let count = be_u32(data, offset + 8)? as usize;
            if count == 0 {
                return Ok(Trc::Identity);
            }
            if count == 1 {
                let v = f32::from(be_u16(data, offset + 12)?) / 256.0;
                return Ok(Trc::Gamma(v));
            }
            // `count` is untrusted: never capacity-size from it before
            // proving the entries exist in the input slice.
            let avail_bytes = data.len().saturating_sub(offset + 12);
            if count > avail_bytes / 2 {
                return Err(Error::InvalidValue("truncated ICC tag"));
            }
            let mut table = Vec::new();
            table
                .try_reserve_exact(count)
                .map_err(|_| Error::SizeOverflow)?;
            for off in (offset + 12..offset + 12 + count * 2).step_by(2) {
                table.push(f32::from(be_u16(data, off)?) / 65535.0);
            }
            Ok(Trc::Table(table))
        }
        b"para" => {
            let func = be_u16(data, offset + 8)?;
            let nparams = match func {
                0 => 1,
                1 => 3,
                2 => 4,
                3 => 5,
                4 => 7,
                _ => return Err(Error::InvalidValue("ICC parametric curve type")),
            };
            let mut p = [0.0f32; 7];
            for (i, slot) in p.iter_mut().take(nparams).enumerate() {
                *slot = s15fixed16(data, offset + 12 + i * 4)? as f32;
            }
            Ok(Trc::Parametric(func, p))
        }
        _ => Err(Error::Unsupported("ICC TRC type")),
    }
}

fn be_u16(data: &[u8], offset: usize) -> Result<u16> {
    let end = offset.checked_add(2).ok_or(Error::SizeOverflow)?;
    let bytes = data
        .get(offset..end)
        .ok_or(Error::InvalidValue("truncated ICC profile"))?;
    let arr: [u8; 2] = bytes
        .try_into()
        .map_err(|_| Error::InvalidValue("truncated ICC profile"))?;
    Ok(u16::from_be_bytes(arr))
}

/// Parses a matrix-based ICC profile (XYZ primaries + TRCs). LUT-based
/// profiles (A2B0/B2A0 model) are rejected explicitly.
pub(crate) fn parse_icc_matrix(data: &[u8]) -> Result<IccMatrix> {
    let tag_count = be_u32(data, 128)? as usize;
    // Bound the tag index by the bytes actually present and reserve it
    // fallibly before filling: a reservation failure is an error, never
    // silently reported as missing tags.
    if tag_count > data.len().saturating_sub(132) / 12 + 1 {
        return Err(Error::InvalidValue("truncated ICC tag table"));
    }
    let mut tags: std::collections::HashMap<[u8; 4], u32> = std::collections::HashMap::new();
    tags.try_reserve(tag_count)
        .map_err(|_| Error::SizeOverflow)?;
    for i in 0..tag_count {
        let base = 132 + i * 12;
        let sigb = data
            .get(base..base + 4)
            .ok_or(Error::InvalidValue("truncated ICC tag table"))?;
        let mut sig = [0u8; 4];
        sig.copy_from_slice(sigb);
        tags.insert(sig, be_u32(data, base + 4)?);
    }
    let xyz_of = |data: &[u8], tag: &[u8; 4]| -> Result<[f64; 3]> {
        let off =
            tags.get(tag)
                .copied()
                .ok_or(Error::Unsupported("ICC profile without matrix tags"))? as usize;
        let comp = |add: usize| -> Result<f64> {
            let at = off.checked_add(add).ok_or(Error::SizeOverflow)?;
            s15fixed16(data, at)
        };
        Ok([comp(8)?, comp(12)?, comp(16)?])
    };
    let gray = data.get(16..20) == Some(b"GRAY");
    if gray {
        // Matrix/TRC gray profile: kTRC linearizes the single channel and
        // kXYZ is the D50 PCS XYZ of a unit gray sample. The remaining two
        // columns are zero so the RGB-shaped conversion helpers do not triple
        // the gray contribution when callers pass [gray, gray, gray].
        let ktrc_off = *tags
            .get(b"kTRC")
            .ok_or(Error::Unsupported("gray ICC without kTRC"))? as usize;
        let trc = parse_trc(data, ktrc_off)?;
        let kxyz = xyz_of(data, b"kXYZ")?;
        return Ok(IccMatrix {
            xyz_columns: [kxyz, [0.0; 3], [0.0; 3]],
            trc_r: trc,
            trc_g: Trc::Identity,
            trc_b: Trc::Identity,
        });
    }
    let columns = [
        xyz_of(data, b"rXYZ")?,
        xyz_of(data, b"gXYZ")?,
        xyz_of(data, b"bXYZ")?,
    ];
    let trc_of = |tag: &[u8; 4]| -> Result<Trc> {
        let off = tags
            .get(tag)
            .copied()
            .ok_or(Error::Unsupported("ICC profile without TRC"))? as usize;
        parse_trc(data, off)
    };
    Ok(IccMatrix {
        xyz_columns: columns,
        trc_r: trc_of(b"rTRC")?,
        trc_g: trc_of(b"gTRC")?,
        trc_b: trc_of(b"bTRC")?,
    })
}

/// XYZ in the ICC D50 PCS -> linear sRGB matrix. Equals
/// `mat_inv(primaries_to_xyz_d50(sRGB primaries, D65))` with Bradford
/// adaptation to D50, so a neutral D50 PCS white maps to (1, 1, 1).
const XYZ_D50_TO_LINEAR_SRGB: Mat3 = [
    [3.134_135_85, -1.617_386, -0.490_662_22],
    [-0.978_795_48, 1.916_254_38, 0.033_442_87],
    [0.071_955_39, -0.228_976_76, 1.405_386_04],
];

/// Linear RGB in ICC profile primaries -> linear sRGB (no TRC step).
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn icc_linear_to_srgb(icc: &IccMatrix, lin: [f32; 3]) -> [f32; 3] {
    let xyz_d50 = [
        icc.xyz_columns[0][0] * f64::from(lin[0])
            + icc.xyz_columns[1][0] * f64::from(lin[1])
            + icc.xyz_columns[2][0] * f64::from(lin[2]),
        icc.xyz_columns[0][1] * f64::from(lin[0])
            + icc.xyz_columns[1][1] * f64::from(lin[1])
            + icc.xyz_columns[2][1] * f64::from(lin[2]),
        icc.xyz_columns[0][2] * f64::from(lin[0])
            + icc.xyz_columns[1][2] * f64::from(lin[1])
            + icc.xyz_columns[2][2] * f64::from(lin[2]),
    ];
    let lin_srgb = apply_mat(&XYZ_D50_TO_LINEAR_SRGB, &xyz_d50);
    [lin_srgb[0] as f32, lin_srgb[1] as f32, lin_srgb[2] as f32]
}

/// Encoded RGB in ICC space -> linear sRGB.
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn icc_encoded_to_linear_srgb(icc: &IccMatrix, rgb: [f32; 3]) -> [f32; 3] {
    let lin = [
        icc.trc_r.linearize(rgb[0]),
        icc.trc_g.linearize(rgb[1]),
        icc.trc_b.linearize(rgb[2]),
    ];
    let xyz_d50 = [
        icc.xyz_columns[0][0] * f64::from(lin[0])
            + icc.xyz_columns[1][0] * f64::from(lin[1])
            + icc.xyz_columns[2][0] * f64::from(lin[2]),
        icc.xyz_columns[0][1] * f64::from(lin[0])
            + icc.xyz_columns[1][1] * f64::from(lin[1])
            + icc.xyz_columns[2][1] * f64::from(lin[2]),
        icc.xyz_columns[0][2] * f64::from(lin[0])
            + icc.xyz_columns[1][2] * f64::from(lin[1])
            + icc.xyz_columns[2][2] * f64::from(lin[2]),
    ];
    let lin_srgb = apply_mat(&XYZ_D50_TO_LINEAR_SRGB, &xyz_d50);
    [lin_srgb[0] as f32, lin_srgb[1] as f32, lin_srgb[2] as f32]
}

// ---------------------------------------------------------------------------
// Filters: chroma upsampling, Gaborish, EPF, upsampling, LF smoothing
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn clamp_idx(v: isize, max: usize) -> usize {
    v.clamp(0, max as isize - 1) as usize
}

/// Horizontal JPEG chroma upsampling (0.25/0.75 triangle) in place per row
/// is done by the caller producing a wider buffer; here we return the
/// upsampled channel.
pub(crate) fn h_chroma_upsample(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * 2 * h];
    for y in 0..h {
        for x in 0..w {
            let cur = data[y * w + x];
            let prev = data[y * w + x.saturating_sub(1)];
            let next = data[y * w + (x + 1).min(w - 1)];
            out[y * w * 2 + 2 * x] = 0.25 * prev + 0.75 * cur;
            out[y * w * 2 + 2 * x + 1] = 0.25 * next + 0.75 * cur;
        }
    }
    out
}

pub(crate) fn v_chroma_upsample(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h * 2];
    for y in 0..h {
        for x in 0..w {
            let cur = data[y * w + x];
            let prev = data[y.saturating_sub(1) * w + x];
            let next = data[(y + 1).min(h - 1) * w + x];
            out[(2 * y) * w + x] = 0.25 * prev + 0.75 * cur;
            out[(2 * y + 1) * w + x] = 0.25 * next + 0.75 * cur;
        }
    }
    out
}

pub(crate) fn gaborish_channel(data: &[f32], w: usize, h: usize, w1: f32, w2: f32) -> Vec<f32> {
    let total = 1.0 + 4.0 * w1 + 4.0 * w2;
    let w0 = 1.0 / total;
    let w1n = w1 / total;
    let w2n = w2 / total;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            let c = data[y * w + x];
            let side = data[y * w + xm] + data[y * w + xp] + data[ym * w + x] + data[yp * w + x];
            let corner =
                data[ym * w + xm] + data[ym * w + xp] + data[yp * w + xm] + data[yp * w + xp];
            out[y * w + x] = w0 * c + w1n * side + w2n * corner;
        }
    }
    out
}

/// 2x/4x/8x upsampling with the 5x5 spec kernel and min/max clamping.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "spec formula variables keep their conventional single-letter names"
)]
pub(crate) fn upsample_channel(
    data: &[f32],
    w: usize,
    h: usize,
    factor: usize,
    weights: &[f32],
) -> Vec<f32> {
    let n = factor;
    let half = n / 2;
    // Build kernel[oy][ox][ty][tx] per the spec mirroring scheme.
    // weights is the triangular-packed table for this factor.
    let mut kernels = vec![0.0f32; n * n * 25];
    for i in 0..5 * half {
        for j in 0..5 * half {
            let y = i.min(j) as isize;
            let x = i.max(j) as isize;
            let nn = half as isize;
            let index = (5 * nn * y - y * (y - 1) / 2 + x - y) as usize;
            let wt = weights[index];
            let oy = j / 5;
            let ox = i / 5;
            let ty = j % 5;
            let tx = i % 5;
            let set = |kernels: &mut [f32], oy: usize, ox: usize, ty: usize, tx: usize, v: f32| {
                kernels[((oy * n + ox) * 5 + ty) * 5 + tx] = v;
            };
            set(&mut kernels, oy, ox, ty, tx, wt);
            set(&mut kernels, (2 * half - 1) - oy, ox, 4 - ty, tx, wt);
            set(&mut kernels, oy, (2 * half - 1) - ox, ty, 4 - tx, wt);
            set(
                &mut kernels,
                (2 * half - 1) - oy,
                (2 * half - 1) - ox,
                4 - ty,
                4 - tx,
                wt,
            );
        }
    }
    let (ow, oh) = (w * n, h * n);
    let mut out = vec![0.0f32; ow * oh];
    for y in 0..h {
        for x in 0..w {
            // Neighbourhood min/max for clamping (5x5, edge-clamped).
            let mut minv = f32::INFINITY;
            let mut maxv = f32::NEG_INFINITY;
            for ty in 0..5isize {
                for tx in 0..5isize {
                    let nx = clamp_idx(x as isize + tx - 2, w);
                    let ny = clamp_idx(y as isize + ty - 2, h);
                    let v = data[ny * w + nx];
                    minv = minv.min(v);
                    maxv = maxv.max(v);
                }
            }
            for oy in 0..n {
                for ox in 0..n {
                    let mut acc = 0.0f32;
                    for ty in 0..5 {
                        for tx in 0..5 {
                            let nx = clamp_idx(x as isize + tx as isize - 2, w);
                            let ny = clamp_idx(y as isize + ty as isize - 2, h);
                            let kval = kernels[((oy * n + ox) * 5 + ty) * 5 + tx];
                            acc += data[ny * w + nx] * kval;
                        }
                    }
                    out[(y * n + oy) * ow + x * n + ox] = acc.clamp(minv, maxv);
                }
            }
        }
    }
    out
}

/// Adaptive LF smoothing weights.
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
)]
const LF_W_SIDE: f32 = 0.203_451_397_572_315_78;
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
)]
const LF_W_CORNER: f32 = 0.033_482_918_596_873_9;
const LF_W_CENTER: f32 = 1.0 - 4.0 * (LF_W_SIDE + LF_W_CORNER);

#[allow(
    clippy::too_many_arguments,
    reason = "arguments mirror the decoder state threaded through the spec procedure"
)]
fn lf_pixel(
    dc_factor: f32,
    gap: f32,
    tl: f32,
    tc: f32,
    tr: f32,
    ml: f32,
    mc: f32,
    mr: f32,
    bl: f32,
    bc: f32,
    br: f32,
) -> (f32, f32, f32) {
    let corner = tl + tr + bl + br;
    let side = ml + mr + tc + bc;
    let sm = corner * LF_W_CORNER + side * LF_W_SIDE + mc * LF_W_CENTER;
    (mc, sm, gap.max(((mc - sm) / dc_factor).abs()))
}

/// Applies adaptive LF smoothing in place on the LF channels.
/// For 4:4:4 the gap is shared across channels (max); otherwise per
/// channel. Neighbours are logical (the group-tiled storage of some
/// implementations is an equivalent re-indexing).
pub(crate) fn adaptive_lf_smoothing(
    lf_factors: [f32; 3],
    channels: &mut [Vec<f32>; 3],
    dims: &[(usize, usize); 3],
    is_444: bool,
) {
    let (width, height) = dims[0];
    if width <= 2 || height <= 2 {
        return;
    }
    let original = channels.clone();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let get = |c: usize, gx: usize, gy: usize| -> f32 {
                let (chan_w, chan_h) = dims[c];
                original[c][gy.min(chan_h - 1) * chan_w + gx.min(chan_w - 1)]
            };
            if is_444 {
                let mut gap = 0.5f32;
                let mut mc = [0.0f32; 3];
                let mut sm = [0.0f32; 3];
                for c in 0..3 {
                    let (m, s, g) = lf_pixel(
                        lf_factors[c],
                        gap,
                        get(c, x - 1, y - 1),
                        get(c, x, y - 1),
                        get(c, x + 1, y - 1),
                        get(c, x - 1, y),
                        get(c, x, y),
                        get(c, x + 1, y),
                        get(c, x - 1, y + 1),
                        get(c, x, y + 1),
                        get(c, x + 1, y + 1),
                    );
                    gap = g;
                    mc[c] = m;
                    sm[c] = s;
                }
                let factor = (3.0 - 4.0 * gap).max(0.0);
                for c in 0..3 {
                    channels[c][y * dims[c].0 + x] = (sm[c] - mc[c]) * factor + mc[c];
                }
            } else {
                for c in 0..3 {
                    let (cw, ch) = dims[c];
                    if x + 1 >= cw || y + 1 >= ch {
                        continue;
                    }
                    let (mc, sm, gap) = lf_pixel(
                        lf_factors[c],
                        0.5,
                        get(c, x - 1, y - 1),
                        get(c, x, y - 1),
                        get(c, x + 1, y - 1),
                        get(c, x - 1, y),
                        get(c, x, y),
                        get(c, x + 1, y),
                        get(c, x - 1, y + 1),
                        get(c, x, y + 1),
                        get(c, x + 1, y + 1),
                    );
                    let factor = (3.0 - 4.0 * gap).max(0.0);
                    channels[c][y * cw + x] = (sm - mc) * factor + mc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// EPF
// ---------------------------------------------------------------------------

#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
)]
const INV_SIGMA_NUM: f32 = -1.171_572_875_253_809_902_4;
#[allow(
    clippy::excessive_precision,
    reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
)]
const MIN_SIGMA: f32 = -3.905_242_917_512_699_674_655_408_505_268_68;

#[derive(Clone)]
pub(crate) struct EpfSigma {
    /// Per-block inverse sigma image (variable), or constant.
    pub variable: Option<Vec<f32>>,
    pub constant: f32,
    pub blocks_w: usize,
}

impl EpfSigma {
    #[allow(
        clippy::cast_precision_loss,
        reason = "f32/f64 spec arithmetic on bounded sample/count operands"
    )]
    pub(crate) fn for_vardct(
        header: &FrameHeader,
        lf_params: &crate::vardct::LfGlobalParams,
        hf_meta: &crate::vardct::HfMetadata,
        blocks_w: usize,
        blocks_h: usize,
    ) -> Self {
        let rf = &header.restoration;
        let quant_scale = 65536.0f32 / lf_params.quant_params.global_scale as f32;
        // inv_global_scale = 65536/global_scale; quant_scale here is its reciprocal.
        let quant_scale = 1.0 / quant_scale;
        let mut image = vec![0.0f32; blocks_w * blocks_h];
        for by in 0..blocks_h {
            for bx in 0..blocks_w {
                let raw_id = hf_meta.transform_map[by * blocks_w + bx];
                if raw_id < 128 {
                    continue;
                }
                let raw_quant = hf_meta.raw_quant[by * blocks_w + bx] as f32;
                let t = crate::transforms::TRANSFORM_LUT[(raw_id & 127) as usize];
                let cx = crate::transforms::covered_blocks_x(t) as usize;
                let cy = crate::transforms::covered_blocks_y(t) as usize;
                let sigma_quant = rf.epf_quant_mul / (quant_scale * raw_quant * INV_SIGMA_NUM);
                for iy in 0..cy {
                    for ix in 0..cx {
                        let sharpness = hf_meta.epf_map[(by + iy) * blocks_w + bx + ix] as usize;
                        let sigma = (sigma_quant * rf.epf_sharp_lut[sharpness]).min(-1e-4);
                        image[(by + iy) * blocks_w + bx + ix] = 1.0 / sigma;
                    }
                }
            }
        }
        Self {
            variable: Some(image),
            constant: INV_SIGMA_NUM / 2.0,
            blocks_w,
        }
    }

    pub(crate) fn for_modular(header: &FrameHeader) -> Self {
        Self {
            variable: None,
            constant: INV_SIGMA_NUM / header.restoration.epf_sigma_for_modular,
            blocks_w: 0,
        }
    }

    fn at(&self, x: usize, y: usize) -> f32 {
        match &self.variable {
            Some(img) => {
                let bx = (x / 8).min(self.blocks_w.saturating_sub(1));
                let by = y / 8;
                img.get(by * self.blocks_w + bx)
                    .copied()
                    .unwrap_or(self.constant)
            }
            None => self.constant,
        }
    }
}

#[allow(
    clippy::cast_possible_wrap,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "arguments mirror the decoder state threaded through the spec procedure"
)]
fn plus_sad_at(
    data: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    dr: isize,
    dc: isize,
    radius: usize,
) -> f32 {
    let get = |rx: isize, ry: isize| -> f32 {
        let gx = clamp_idx(x as isize + rx, w);
        let gy = clamp_idx(y as isize + ry, h);
        data[gy * w + gx]
    };
    let diff =
        |r1: isize, c1: isize, r2: isize, c2: isize| -> f32 { (get(c1, r1) - get(c2, r2)).abs() };
    let _ = radius;
    diff(dr, dc, 0, 0)
        + diff(dr - 1, dc, -1, 0)
        + diff(dr + 1, dc, 1, 0)
        + diff(dr, dc - 1, 0, -1)
        + diff(dr, dc + 1, 0, 1)
}

/// One EPF pass (step 0, 1 or 2) over the three XYB channels.
#[allow(
    clippy::cast_possible_wrap,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "arguments mirror the decoder state threaded through the spec procedure"
)]
pub(crate) fn epf_pass(
    channels: &mut [Vec<f32>; 3],
    w: usize,
    h: usize,
    step: u8,
    sigma_scale: f32,
    border_sad_mul: f32,
    channel_scale: [f32; 3],
    sigma: &EpfSigma,
) {
    let offsets: &[(isize, isize)] = match step {
        0 => &[
            (-1, 0),
            (1, 0),
            (-2, 0),
            (2, 0),
            (0, -1),
            (0, 1),
            (0, -2),
            (0, 2),
            (-1, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
        ],
        _ => &[(-1, 0), (1, 0), (0, -1), (0, 1)],
    };
    let sm = sigma_scale * 1.65;
    let bsm = sm * border_sad_mul;
    let original = channels.clone();
    for y in 0..h {
        for x in 0..w {
            let sig = sigma.at(x, y);
            if MIN_SIGMA > sig {
                continue;
            }
            let on_border = x % 8 == 0 || x % 8 == 7 || y % 8 == 0 || y % 8 == 7;
            let sad_mul = if on_border { bsm } else { sm };
            let inv_sigma = sig * sad_mul;
            let mut weights = [0.0f32; 12];
            let mut wsum = 1.0f32;
            for (i, &(dr, dc)) in offsets.iter().enumerate() {
                let mut sad = 0.0f32;
                for c in 0..3 {
                    let s = if step == 2 {
                        let cc = original[c][y * w + x];
                        let nx = clamp_idx(x as isize + dc, w);
                        let ny = clamp_idx(y as isize + dr, h);
                        (original[c][ny * w + nx] - cc).abs()
                    } else {
                        plus_sad_at(&original[c], w, h, x, y, dr, dc, 2)
                    };
                    sad += channel_scale[c] * s;
                }
                let weight = (1.0 + sad * inv_sigma).max(0.0);
                weights[i] = weight;
                wsum += weight;
            }
            let inv_w = 1.0 / wsum;
            for c in 0..3 {
                let mut acc = original[c][y * w + x];
                for (i, &(dr, dc)) in offsets.iter().enumerate() {
                    let nx = clamp_idx(x as isize + dc, w);
                    let ny = clamp_idx(y as isize + dr, h);
                    acc += weights[i] * original[c][ny * w + nx];
                }
                channels[c][y * w + x] = acc * inv_w;
            }
        }
    }
}
