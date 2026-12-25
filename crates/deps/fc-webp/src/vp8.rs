//! VP8 lossy intra-frame codec (RFC 6386): boolean entropy coder,
//! key-frame header parsing, macroblock prediction, coefficient token
//! decoding, inverse transforms, loop filtering, and a closed-loop
//! intra encoder (DC/V/H/TM macroblock modes plus `B_PRED` subblocks).
//!
//! Only key frames are supported, which is all the WebP container
//! carries. Interframes are rejected explicitly.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "dimensions are bounded by the format (14-bit VP8 frames, 8-bit channels, masked shifts); each cast site operates on a validated range"
)]
use crate::DecodeError;
use crate::tables::{
    AC_QLOOKUP, COEFF_UPDATE_PROBS, DC_QLOOKUP, DEFAULT_COEFF_PROBS, KF_BMODE_PROB,
};

type Result<T> = std::result::Result<T, DecodeError>;

fn invalid(msg: &'static str) -> DecodeError {
    DecodeError::Invalid(msg.to_owned())
}

pub(crate) struct DecodedYuv {
    pub(crate) y: Vec<u8>,
    pub(crate) u: Vec<u8>,
    pub(crate) v: Vec<u8>,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

// ---------------------------------------------------------------------------
// Boolean coder (RFC 6386 section 7).
// ---------------------------------------------------------------------------

struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u32,
    bit_count: u32,
    overread: bool,
}

impl<'a> BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let b0 = u32::from(data.first().copied().unwrap_or(0));
        let b1 = u32::from(data.get(1).copied().unwrap_or(0));
        Self {
            data,
            pos: 2,
            range: 255,
            value: (b0 << 8) | b1,
            bit_count: 0,
            overread: data.len() < 2,
        }
    }

    fn next_byte(&mut self) -> u32 {
        let Some(&byte) = self.data.get(self.pos) else {
            self.overread = true;
            return 0;
        };
        self.pos += 1;
        u32::from(byte)
    }

    fn read_bool(&mut self, prob: u32) -> u32 {
        let split = 1 + (((self.range - 1) * prob) >> 8);
        let split_shifted = split << 8;
        let retval = if self.value >= split_shifted {
            self.range -= split;
            self.value -= split_shifted;
            1
        } else {
            self.range = split;
            0
        };
        while self.range < 128 {
            self.value <<= 1;
            self.range <<= 1;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.bit_count = 0;
                self.value |= self.next_byte();
            }
        }
        retval
    }

    fn read_literal(&mut self, n: u32) -> u32 {
        let mut v = 0_u32;
        for _ in 0..n {
            v = (v << 1) + self.read_bool(128);
        }
        v
    }
}

struct BoolEncoder {
    out: Vec<u8>,
    range: u32,
    bottom: u32,
    bit_count: i32,
    failed: bool,
}

impl BoolEncoder {
    fn new(capacity: usize) -> std::result::Result<Self, crate::EncodeError> {
        let mut out = Vec::new();
        out.try_reserve_exact(capacity).map_err(|_| {
            crate::EncodeError::InvalidInput("vp8: bitstream allocation failed".to_owned())
        })?;
        Ok(Self {
            out,
            range: 255,
            bottom: 0,
            bit_count: 24,
            failed: false,
        })
    }

    fn push_byte(&mut self, byte: u8) {
        if self.failed {
            return;
        }
        if self.out.len() == self.out.capacity() {
            self.failed = true;
            return;
        }
        self.out.push(byte);
    }

    fn add_one_to_output(&mut self) {
        let mut i = self.out.len();
        while i > 0 {
            i -= 1;
            if self.out[i] == 255 {
                self.out[i] = 0;
            } else {
                self.out[i] += 1;
                return;
            }
        }
    }

    fn write_bool(&mut self, prob: u32, val: u32) {
        let split = 1 + (((self.range - 1) * prob) >> 8);
        if val != 0 {
            self.bottom += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            if self.bottom & (1 << 31) != 0 {
                self.add_one_to_output();
            }
            self.bottom <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                self.push_byte((self.bottom >> 24) as u8);
                self.bottom &= (1 << 24) - 1;
                self.bit_count = 8;
            }
        }
    }

    fn write_literal(&mut self, v: u32, n: u32) {
        if n == 0 {
            return;
        }
        for i in (0..n).rev() {
            self.write_bool(128, (v >> i) & 1);
        }
    }

    fn finish(mut self) -> std::result::Result<Vec<u8>, crate::EncodeError> {
        let mut c = self.bit_count;
        let mut v = self.bottom;
        if c < 32 && (v & (1_u32 << (32 - c))) != 0 {
            self.add_one_to_output();
        }
        v <<= (c & 7) as u32;
        c >>= 3;
        while c > 0 {
            v <<= 8;
            c -= 1;
        }
        for _ in 0..4 {
            self.push_byte((v >> 24) as u8);
            v <<= 8;
        }
        if self.failed {
            return Err(crate::EncodeError::InvalidInput(
                "vp8: bitstream allocation failed".to_owned(),
            ));
        }
        Ok(self.out)
    }
}

// Tree-coded values: even indices are interior nodes, non-positive
// entries are leaves holding the negated value.
fn treed_read(d: &mut BoolDecoder, tree: &[i32], probs: &[u8], start: i32) -> usize {
    let mut i = start;
    loop {
        let prob = probs.get((i >> 1) as usize).copied().unwrap_or(128);
        let bit = d.read_bool(u32::from(prob)) as i32;
        let idx = (i + bit) as usize;
        i = tree.get(idx).copied().unwrap_or(0);
        if i <= 0 {
            return (-i) as usize;
        }
        if i > 64 {
            return 0;
        }
    }
}

fn tree_contains(tree: &[i32], node: i32, value: usize) -> bool {
    let idx = node as usize;
    let Some(&left) = tree.get(idx) else {
        return false;
    };
    let Some(&right) = tree.get(idx + 1) else {
        return false;
    };
    for child in [left, right] {
        if child <= 0 {
            if (-child) as usize == value {
                return true;
            }
        } else if tree_contains(tree, child, value) {
            return true;
        }
    }
    false
}

fn treed_write(e: &mut BoolEncoder, tree: &[i32], probs: &[u8], value: usize, start: i32) {
    let mut i = start;
    loop {
        let prob = u32::from(probs.get((i >> 1) as usize).copied().unwrap_or(128));
        let idx = i as usize;
        let left = tree.get(idx).copied().unwrap_or(0);
        let right = tree.get(idx + 1).copied().unwrap_or(0);
        let go_left = if left <= 0 {
            (-left) as usize == value
        } else {
            tree_contains(tree, left, value)
        };
        if go_left {
            e.write_bool(prob, 0);
            if left <= 0 {
                return;
            }
            i = left;
        } else {
            e.write_bool(prob, 1);
            if right <= 0 {
                return;
            }
            i = right;
        }
    }
}

const KF_YMODE_TREE: [i32; 8] = [-4, 2, 4, 6, 0, -1, -2, -3];
const KF_YMODE_PROB: [u8; 4] = [145, 156, 163, 128];
const UV_MODE_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];
const KF_UV_PROB: [u8; 3] = [142, 114, 183];
const BMODE_TREE: [i32; 18] = [
    0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -5, -6, -4, 14, -7, 16, -8, -9,
];
const SEGMENT_TREE: [i32; 6] = [2, 4, 0, -1, -2, -3];
const COEFF_TREE: [i32; 22] = [
    -11, 2, 0, 4, -1, 6, 8, 12, -2, 10, -3, -4, 14, 16, -5, -6, 18, 20, -7, -8, -9, -10,
];

const COEFF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const CAT_BASE: [i32; 6] = [5, 7, 11, 19, 35, 67];
const CAT_PROBS: [&[u8]; 6] = [
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];

// ---------------------------------------------------------------------------
// Frame header.
// ---------------------------------------------------------------------------

fn clamp_qi(qi: i32) -> usize {
    usize::try_from(qi.clamp(0, 127)).unwrap_or(0)
}

#[derive(Clone, Copy)]
struct Quantizer {
    y_dc: i32,
    y_ac: i32,
    y2_dc: i32,
    y2_ac: i32,
    uv_dc: i32,
    uv_ac: i32,
}

#[derive(Clone, Copy)]
struct QuantDeltas {
    y_dc: i32,
    y2_dc: i32,
    y2_ac: i32,
    uv_dc: i32,
    uv_ac: i32,
}

fn quantizer_for(base_qi: i32, deltas: &QuantDeltas) -> Quantizer {
    let dc = |delta: i32| DC_QLOOKUP[clamp_qi(base_qi + delta)];
    let ac = |delta: i32| AC_QLOOKUP[clamp_qi(base_qi + delta)];
    let y2ac = (ac(deltas.y2_ac) * 101_581) >> 16;
    Quantizer {
        y_dc: dc(deltas.y_dc),
        y_ac: ac(0),
        y2_dc: dc(deltas.y2_dc) * 2,
        y2_ac: y2ac.max(8),
        uv_dc: dc(deltas.uv_dc).min(132),
        uv_ac: ac(deltas.uv_ac),
    }
}

#[derive(Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror the RFC 6386 frame-header syntax elements one-to-one"
)]
struct Header {
    filter_type: u32,
    lf_level: i32,
    sharpness: u32,
    partitions: usize,
    base_qi: i32,
    deltas: QuantDeltas,
    coeff_probs: [[[[u8; 11]; 3]; 8]; 4],
    mb_no_skip: bool,
    prob_skip_false: u8,
    seg_enabled: bool,
    seg_update_map: bool,
    seg_mode_absolute: bool,
    seg_quant: [i32; 4],
    seg_lf: [i32; 4],
    seg_probs: [u8; 3],
    lf_adj_enable: bool,
    ref_lf_delta: [i32; 4],
    mode_lf_delta: [i32; 4],
}

fn read_signed_mag(d: &mut BoolDecoder, mag_bits: u32) -> i32 {
    let mag = d.read_literal(mag_bits) as i32;
    let sign = d.read_literal(1);
    if sign == 1 { -mag } else { mag }
}

fn read_delta(d: &mut BoolDecoder) -> i32 {
    if d.read_literal(1) == 1 {
        read_signed_mag(d, 4)
    } else {
        0
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "header fields follow the RFC 6386 annex syntax order"
)]
fn parse_header(d: &mut BoolDecoder) -> Header {
    let _color_space = d.read_literal(1);
    let _clamping = d.read_literal(1);
    let mut header = Header {
        filter_type: 0,
        lf_level: 0,
        sharpness: 0,
        partitions: 1,
        base_qi: 0,
        deltas: QuantDeltas {
            y_dc: 0,
            y2_dc: 0,
            y2_ac: 0,
            uv_dc: 0,
            uv_ac: 0,
        },
        coeff_probs: DEFAULT_COEFF_PROBS,
        mb_no_skip: false,
        prob_skip_false: 255,
        seg_enabled: false,
        seg_update_map: false,
        seg_mode_absolute: true,
        seg_quant: [0; 4],
        seg_lf: [0; 4],
        seg_probs: [255; 3],
        lf_adj_enable: false,
        ref_lf_delta: [0; 4],
        mode_lf_delta: [0; 4],
    };
    header.seg_enabled = d.read_literal(1) == 1;
    if header.seg_enabled {
        header.seg_update_map = d.read_literal(1) == 1;
        let update_features = d.read_literal(1) == 1;
        if update_features {
            // Annex A: mode 0 = delta, 1 = absolute (the section 9.3
            // prose states the reverse; libwebp streams confirm the
            // annex reading, as segment quantizers then land near the
            // frame base index instead of doubling it).
            header.seg_mode_absolute = d.read_literal(1) == 1;
            for slot in &mut header.seg_quant {
                if d.read_literal(1) == 1 {
                    let v = read_signed_mag(d, 7);
                    if header.seg_mode_absolute {
                        *slot = v;
                    } else {
                        *slot += v;
                    }
                }
            }
            for slot in &mut header.seg_lf {
                if d.read_literal(1) == 1 {
                    let v = read_signed_mag(d, 6);
                    if header.seg_mode_absolute {
                        *slot = v;
                    } else {
                        *slot += v;
                    }
                }
            }
        }
        if header.seg_update_map {
            for slot in &mut header.seg_probs {
                if d.read_literal(1) == 1 {
                    *slot = d.read_literal(8) as u8;
                }
            }
        }
    }
    header.filter_type = d.read_literal(1);
    header.lf_level = d.read_literal(6) as i32;
    header.sharpness = d.read_literal(3);
    header.lf_adj_enable = d.read_literal(1) == 1;
    if header.lf_adj_enable && d.read_literal(1) == 1 {
        for slot in &mut header.ref_lf_delta {
            if d.read_literal(1) == 1 {
                *slot = read_signed_mag(d, 6);
            }
        }
        for slot in &mut header.mode_lf_delta {
            if d.read_literal(1) == 1 {
                *slot = read_signed_mag(d, 6);
            }
        }
    }
    header.partitions = 1_usize << d.read_literal(2);
    header.base_qi = d.read_literal(7) as i32;
    header.deltas.y_dc = read_delta(d);
    header.deltas.y2_dc = read_delta(d);
    header.deltas.y2_ac = read_delta(d);
    header.deltas.uv_dc = read_delta(d);
    header.deltas.uv_ac = read_delta(d);
    let _refresh_entropy = d.read_literal(1);
    // Token probability updates.
    for i in 0..4 {
        for j in 0..8 {
            for k in 0..3 {
                for t in 0..11 {
                    if d.read_bool(u32::from(COEFF_UPDATE_PROBS[i][j][k][t])) == 1 {
                        header.coeff_probs[i][j][k][t] = d.read_literal(8) as u8;
                    }
                }
            }
        }
    }
    header.mb_no_skip = d.read_literal(1) == 1;
    if header.mb_no_skip {
        header.prob_skip_false = d.read_literal(8) as u8;
    }
    header
}

fn write_header(e: &mut BoolEncoder, header: &Header) {
    e.write_literal(0, 1); // color space: YUV (BT.601)
    e.write_literal(0, 1); // clamping required
    e.write_literal(0, 1); // segmentation disabled
    e.write_literal(header.filter_type, 1);
    e.write_literal(header.lf_level as u32, 6);
    e.write_literal(header.sharpness, 3);
    e.write_literal(0, 1); // no mb lf adjustments
    e.write_literal(0, 2); // one token partition
    e.write_literal(header.base_qi as u32, 7);
    for _ in 0..5 {
        e.write_literal(0, 1); // no quantizer deltas
    }
    e.write_literal(1, 1); // refresh entropy probabilities
    for plane in &COEFF_UPDATE_PROBS {
        for band in plane {
            for row in band {
                for &prob in row {
                    e.write_bool(u32::from(prob), 0);
                }
            }
        }
    }
    e.write_literal(0, 1); // mb_no_skip_coeff disabled
}

// ---------------------------------------------------------------------------
// Frame tag.
// ---------------------------------------------------------------------------

pub(crate) fn frame_dimensions(data: &[u8]) -> Result<(u32, u32)> {
    if data.len() < 10 {
        return Err(invalid("vp8: frame too short"));
    }
    if data[0] & 1 != 0 {
        return Err(invalid("vp8: interframes are not supported"));
    }
    if (data[0] >> 1) & 0x7 > 3 {
        return Err(invalid("vp8: unsupported profile"));
    }
    if (data[0] >> 4) & 1 == 0 {
        return Err(invalid("vp8: frame is not displayable"));
    }
    if data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a {
        return Err(invalid("vp8: bad keyframe start code"));
    }
    let w = (u32::from(data[6]) | (u32::from(data[7]) << 8)) & 0x3fff;
    let h = (u32::from(data[8]) | (u32::from(data[9]) << 8)) & 0x3fff;
    if w == 0 || h == 0 {
        return Err(invalid("vp8: zero frame dimension"));
    }
    Ok((w, h))
}

// ---------------------------------------------------------------------------
// Prediction.
// ---------------------------------------------------------------------------

fn plane_get(plane: &[u8], stride: usize, x: isize, y: isize) -> i32 {
    if y < 0 {
        return 127;
    }
    if x < 0 {
        return 129;
    }
    if x >= stride as isize {
        return plane_get(plane, stride, stride as isize - 1, y);
    }
    let idx = (y as usize) * stride + x as usize;
    i32::from(plane.get(idx).copied().unwrap_or(127))
}

fn clamp255(v: i32) -> u8 {
    u8::try_from(v.clamp(0, 255)).unwrap_or(0)
}

fn alloc_plane(bytes: usize) -> Result<Vec<u8>> {
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(bytes)
        .map_err(|_| DecodeError::LimitExceeded("vp8: plane allocation failed".to_owned()))?;
    plane.resize(bytes, 128);
    Ok(plane)
}

fn alloc_init<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len).map_err(|_| {
        DecodeError::LimitExceeded("vp8: decoder state allocation failed".to_owned())
    })?;
    vec.resize(len, value);
    Ok(vec)
}

fn alloc_plane_enc(bytes: usize) -> std::result::Result<Vec<u8>, crate::EncodeError> {
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(bytes)
        .map_err(|_| crate::EncodeError::InvalidInput("vp8: plane allocation failed".to_owned()))?;
    plane.resize(bytes, 128);
    Ok(plane)
}

fn to_f32_plane(src: &[u8]) -> std::result::Result<Vec<f32>, crate::EncodeError> {
    let mut out = Vec::new();
    out.try_reserve_exact(src.len())
        .map_err(|_| crate::EncodeError::InvalidInput("vp8: plane allocation failed".to_owned()))?;
    out.extend(src.iter().map(|&v| f32::from(v)));
    Ok(out)
}

/// DC / V / H / TM prediction for a square block of `size` pixels.
fn predict_block(
    mode: usize,
    plane: &[u8],
    stride: usize,
    bx: isize,
    by: isize,
    size: usize,
    out: &mut [u8],
) {
    match mode {
        1 => {
            // V_PRED
            for r in 0..size {
                for c in 0..size {
                    out[r * size + c] = clamp255(plane_get(plane, stride, bx + c as isize, by - 1));
                }
            }
        }
        2 => {
            // H_PRED
            for r in 0..size {
                for c in 0..size {
                    out[r * size + c] = clamp255(plane_get(plane, stride, bx - 1, by + r as isize));
                }
            }
        }
        3 => {
            // TM_PRED
            let p = plane_get(plane, stride, bx - 1, by - 1);
            for r in 0..size {
                for c in 0..size {
                    let v = plane_get(plane, stride, bx - 1, by + r as isize)
                        + plane_get(plane, stride, bx + c as isize, by - 1)
                        - p;
                    out[r * size + c] = clamp255(v);
                }
            }
        }
        _ => {
            // DC_PRED
            let value: u8 = if bx == 0 && by == 0 {
                128
            } else if by == 0 {
                let sum: i32 = (0..size)
                    .map(|r| plane_get(plane, stride, bx - 1, by + r as isize))
                    .sum();
                let shf = match size {
                    16 => 4,
                    _ => 3,
                };
                clamp255((sum + (1 << (shf - 1))) >> shf)
            } else if bx == 0 {
                let sum: i32 = (0..size)
                    .map(|c| plane_get(plane, stride, bx + c as isize, by - 1))
                    .sum();
                let shf = match size {
                    16 => 4,
                    _ => 3,
                };
                clamp255((sum + (1 << (shf - 1))) >> shf)
            } else {
                let mut sum = 0_i32;
                for c in 0..size {
                    sum += plane_get(plane, stride, bx + c as isize, by - 1);
                    sum += plane_get(plane, stride, bx - 1, by + c as isize);
                }
                let shf = match size {
                    16 => 5,
                    _ => 4,
                };
                clamp255((sum + (1 << (shf - 1))) >> shf)
            };
            out.fill(value);
        }
    }
}

fn avg2v(x: i32, y: i32) -> i32 {
    (x + y + 1) >> 1
}

fn avg3v(x: i32, y: i32, z: i32) -> i32 {
    (x + y + y + z + 2) >> 2
}

/// 4x4 subblock prediction. `a` holds the 8 above pixels, `l` the 4
/// left pixels, `p` the corner pixel.
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "mode bodies follow the RFC 6386 section 12.3 assignment table; A/L/P/E mirror the spec's predictor notation"
)]
fn predict4(mode: usize, a: &[i32; 8], l: &[i32; 4], p: i32, out: &mut [u8; 16]) {
    let avg3p_a = |j: usize| -> i32 {
        let left = if j == 0 { p } else { a[j - 1] };
        let right = if j + 1 >= 8 { a[7] } else { a[j + 1] };
        avg3v(left, a[j], right)
    };
    // E array per RFC 6386 section 12.3.
    let e: [i32; 9] = [l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3]];
    let avg3p_e = |k: usize| -> i32 { avg3v(e[k - 1], e[k], e[k + 1]) };
    let avg2p_e = |k: usize| -> i32 { avg2v(e[k], e[k + 1]) };
    let set = |out: &mut [u8; 16], idxs: &[usize], v: i32| {
        let val = clamp255(v);
        for &i in idxs {
            out[i] = val;
        }
    };
    match mode {
        0 => {
            // B_DC_PRED; note the sum uses the four A and four L pixels.
            let mut v = 4_i32;
            for i in 0..4 {
                v += a[i] + l[i];
            }
            out.fill(clamp255(v >> 3));
        }
        1 => {
            // B_TM_PRED
            for r in 0..4 {
                for c in 0..4 {
                    out[r * 4 + c] = clamp255(l[r] + a[c] - p);
                }
            }
        }
        2 => {
            // B_VE_PRED
            for c in 0..4 {
                let v = avg3p_a(c);
                for r in 0..4 {
                    out[r * 4 + c] = clamp255(v);
                }
            }
        }
        3 => {
            // B_HE_PRED
            let smoothed = |r: usize| -> i32 {
                if r == 3 {
                    avg3v(l[2], l[3], l[3])
                } else if r == 0 {
                    avg3v(p, l[0], l[1])
                } else {
                    avg3v(l[r - 1], l[r], l[r + 1])
                }
            };
            for r in 0..4 {
                let v = clamp255(smoothed(r));
                for c in 0..4 {
                    out[r * 4 + c] = v;
                }
            }
        }
        4 => {
            // B_LD_PRED
            set(out, &[0], avg3p_a(1));
            set(out, &[1, 4], avg3p_a(2));
            set(out, &[2, 5, 8], avg3p_a(3));
            set(out, &[3, 6, 9, 12], avg3p_a(4));
            set(out, &[7, 10, 13], avg3p_a(5));
            set(out, &[11, 14], avg3p_a(6));
            set(out, &[15], avg3v(a[6], a[7], a[7]));
        }
        5 => {
            // B_RD_PRED
            set(out, &[12], avg3p_e(1));
            set(out, &[13, 8], avg3p_e(2));
            set(out, &[14, 9, 4], avg3p_e(3));
            set(out, &[15, 10, 5, 0], avg3p_e(4));
            set(out, &[11, 6, 1], avg3p_e(5));
            set(out, &[7, 2], avg3p_e(6));
            set(out, &[3], avg3p_e(7));
        }
        6 => {
            // B_VR_PRED
            set(out, &[12], avg3p_e(2));
            set(out, &[8], avg3p_e(3));
            set(out, &[13, 4], avg3p_e(4));
            set(out, &[9, 0], avg2p_e(4));
            set(out, &[14, 5], avg3p_e(5));
            set(out, &[10, 1], avg2p_e(5));
            set(out, &[15, 6], avg3p_e(6));
            set(out, &[11, 2], avg2p_e(6));
            set(out, &[7], avg3p_e(7));
            set(out, &[3], avg2p_e(7));
        }
        7 => {
            // B_VL_PRED
            set(out, &[0], avg2v(a[0], a[1]));
            set(out, &[4], avg3p_a(1));
            set(out, &[8, 1], avg2v(a[1], a[2]));
            set(out, &[5, 12], avg3p_a(2));
            set(out, &[9, 2], avg2v(a[2], a[3]));
            set(out, &[13, 6], avg3p_a(3));
            set(out, &[10, 3], avg2v(a[3], a[4]));
            set(out, &[14, 7], avg3p_a(4));
            set(out, &[11], avg3p_a(5));
            set(out, &[15], avg3p_a(6));
        }
        8 => {
            // B_HD_PRED
            set(out, &[12], avg2v(e[0], e[1]));
            set(out, &[13], avg3p_e(1));
            set(out, &[8, 14], avg2v(e[1], e[2]));
            set(out, &[9, 15], avg3p_e(2));
            set(out, &[10, 4], avg2v(e[2], e[3]));
            set(out, &[11, 5], avg3p_e(3));
            set(out, &[6, 0], avg2v(e[3], e[4]));
            set(out, &[7, 1], avg3p_e(4));
            set(out, &[2], avg3p_e(5));
            set(out, &[3], avg3p_e(6));
        }
        _ => {
            // B_HU_PRED
            set(out, &[0], avg2v(l[0], l[1]));
            set(out, &[1], avg3v(l[0], l[1], l[2]));
            set(out, &[2, 4], avg2v(l[1], l[2]));
            set(out, &[3, 5], avg3v(l[1], l[2], l[3]));
            set(out, &[6, 8], avg2v(l[2], l[3]));
            set(out, &[7, 9], avg3v(l[2], l[3], l[3]));
            set(out, &[10, 11, 12, 13, 14, 15], l[3]);
        }
    }
}

#[allow(
    clippy::many_single_char_names,
    reason = "coordinates and edge arrays mirror the RFC 6386 section 12.3 block geometry notation"
)]
fn gather4(
    plane: &[u8],
    stride: usize,
    x: isize,
    y: isize,
    mb_x: usize,
    mb_y: usize,
) -> ([i32; 8], [i32; 4], i32) {
    let p = plane_get(plane, stride, x - 1, y - 1);
    let mut a = [0_i32; 8];
    for (i, slot) in a.iter_mut().enumerate() {
        let (ax, ay) = if i < 4 {
            (x + i as isize, y - 1)
        } else if x == mb_x as isize + 12 {
            // RFC 6386 section 12.3: the four extra above-right pixels of
            // right-edge subblocks (3, 7, 11, 15) are those at
            // (-1, 16..=19) of the macroblock, i.e. the row above it;
            // `plane_get` clamps the rightmost macroblock to (-1, 15) and
            // the top row to 127.
            (mb_x as isize + 12 + i as isize, mb_y as isize - 1)
        } else {
            (x + i as isize, y - 1)
        };
        *slot = plane_get(plane, stride, ax, ay);
    }
    let mut l = [0_i32; 4];
    for (i, slot) in l.iter_mut().enumerate() {
        *slot = plane_get(plane, stride, x - 1, y + i as isize);
    }
    (a, l, p)
}

// ---------------------------------------------------------------------------
// Inverse transforms.
// ---------------------------------------------------------------------------

const SIN_PI8: i32 = 35468;
const COS_PI8_M1: i32 = 20091;

fn idct4x4(input: &[i32; 16]) -> [i32; 16] {
    let sin = i64::from(SIN_PI8);
    let cos = i64::from(COS_PI8_M1);
    let mut tmp = [0_i64; 16];
    for col in 0..4 {
        let c0 = i64::from(input[col]);
        let c1 = i64::from(input[4 + col]);
        let c2 = i64::from(input[8 + col]);
        let c3 = i64::from(input[12 + col]);
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let cc = ((c1 * sin) >> 16) - (c3 + ((c3 * cos) >> 16));
        let dd = (c1 + ((c1 * cos) >> 16)) + ((c3 * sin) >> 16);
        tmp[col] = a1 + dd;
        tmp[4 + col] = b1 + cc;
        tmp[8 + col] = b1 - cc;
        tmp[12 + col] = a1 - dd;
    }
    let mut out = [0_i32; 16];
    for row in 0..4 {
        let base = row * 4;
        let c0 = tmp[base];
        let c1 = tmp[base + 1];
        let c2 = tmp[base + 2];
        let c3 = tmp[base + 3];
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let cc = ((c1 * sin) >> 16) - (c3 + ((c3 * cos) >> 16));
        let dd = (c1 + ((c1 * cos) >> 16)) + ((c3 * sin) >> 16);
        out[base] = ((a1 + dd + 4) >> 3) as i32;
        out[base + 1] = ((b1 + cc + 4) >> 3) as i32;
        out[base + 2] = ((b1 - cc + 4) >> 3) as i32;
        out[base + 3] = ((a1 - dd + 4) >> 3) as i32;
    }
    out
}

fn iwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0_i32; 16];
    for col in 0..4 {
        let x0 = input[col];
        let x1 = input[4 + col];
        let x2 = input[8 + col];
        let x3 = input[12 + col];
        let a1 = x0 + x3;
        let b1 = x1 + x2;
        let c1 = x1 - x2;
        let d1 = x0 - x3;
        tmp[col] = a1 + b1;
        tmp[4 + col] = c1 + d1;
        tmp[8 + col] = a1 - b1;
        tmp[12 + col] = d1 - c1;
    }
    let mut out = [0_i32; 16];
    for row in 0..4 {
        let base = row * 4;
        let x0 = tmp[base];
        let x1 = tmp[base + 1];
        let x2 = tmp[base + 2];
        let x3 = tmp[base + 3];
        let a1 = x0 + x3;
        let b1 = x1 + x2;
        let c1 = x1 - x2;
        let d1 = x0 - x3;
        out[base] = (a1 + b1 + 3) >> 3;
        out[base + 1] = (c1 + d1 + 3) >> 3;
        out[base + 2] = (a1 - b1 + 3) >> 3;
        out[base + 3] = (d1 - c1 + 3) >> 3;
    }
    out
}

fn dequantize(coeffs: &[i32; 16], dc_factor: i32, ac_factor: i32) -> [i32; 16] {
    let mut out = [0_i32; 16];
    for (i, &c) in coeffs.iter().enumerate() {
        // RFC 6386 section 14.1 stores dequantized coefficients as signed
        // 16-bit values; match the reference wrap before the IDCT.
        let scaled = c * if i == 0 { dc_factor } else { ac_factor };
        out[i] = i32::from(scaled as i16);
    }
    out
}

// ---------------------------------------------------------------------------
// Coefficient tokens.
// ---------------------------------------------------------------------------

fn dc_extra(d: &mut BoolDecoder, token: usize) -> i32 {
    let probs = CAT_PROBS.get(token.wrapping_sub(5)).copied().unwrap_or(&[]);
    let mut v: i32 = 0;
    for &p in probs {
        v = v + v + d.read_bool(u32::from(p)) as i32;
    }
    v
}

fn token_value(d: &mut BoolDecoder, token: usize) -> i32 {
    match token {
        0 | 11.. => 0,
        1..=4 => token as i32,
        5..=10 => {
            let base = CAT_BASE[token - 5];
            base + dc_extra(d, token)
        }
    }
}

fn category_of(abs_value: i32) -> (usize, i32, usize) {
    // Returns (token, extra value, extra bit count).
    match abs_value {
        0..=4 => (abs_value as usize, 0, 0),
        5..=6 => (5, abs_value - 5, 1),
        7..=10 => (6, abs_value - 7, 2),
        11..=18 => (7, abs_value - 11, 3),
        19..=34 => (8, abs_value - 19, 4),
        35..=66 => (9, abs_value - 35, 5),
        v => (10, (v - 67).min(2047), 11),
    }
}

fn encode_token_extra(e: &mut BoolEncoder, token: usize, extra: i32, nbits: usize) {
    let probs = CAT_PROBS[token - 5];
    for i in 0..nbits {
        let bit = ((extra >> (nbits - 1 - i)) & 1) as u32;
        let p = probs.get(i).copied().unwrap_or(128);
        e.write_bool(u32::from(p), bit);
    }
}

struct BlockDecode {
    coeffs: [i32; 16],
    has_coeffs: bool,
}

fn decode_block(
    d: &mut BoolDecoder,
    probs: &[[[u8; 11]; 3]; 8],
    first_coeff: usize,
    initial_ctx3: usize,
) -> BlockDecode {
    let mut coeffs = [0_i32; 16];
    let mut ctx3 = initial_ctx3.min(2);
    let mut prev_zero = false;
    let mut has = false;
    for scan in first_coeff..16 {
        let band = COEFF_BANDS[scan];
        let ptab = &probs[band][ctx3];
        let token = if prev_zero {
            treed_read(d, &COEFF_TREE, ptab, 2)
        } else {
            treed_read(d, &COEFF_TREE, ptab, 0)
        };
        if token == 11 {
            break;
        }
        let mut value = token_value(d, token);
        if token != 0 {
            has = true;
            if d.read_bool(128) == 1 {
                value = -value;
            }
        }
        coeffs[ZIGZAG[scan]] = value;
        ctx3 = if value == 0 {
            0
        } else if value.unsigned_abs() == 1 {
            1
        } else {
            2
        };
        prev_zero = token == 0;
    }
    BlockDecode {
        coeffs,
        has_coeffs: has,
    }
}

fn encode_block(
    e: &mut BoolEncoder,
    probs: &[[[u8; 11]; 3]; 8],
    coeffs: &[i32; 16],
    first_coeff: usize,
    initial_ctx3: usize,
) -> bool {
    let mut ctx3 = initial_ctx3.min(2);
    let mut prev_zero = false;
    let mut has = false;
    for scan in first_coeff..16 {
        let value = coeffs[ZIGZAG[scan]];
        let remaining_nonzero = (scan..16).any(|s| coeffs[ZIGZAG[s]] != 0);
        let band = COEFF_BANDS[scan];
        let ptab = &probs[band][ctx3];
        if !remaining_nonzero && !prev_zero {
            treed_write(e, &COEFF_TREE, ptab, 11, 0);
            break;
        }
        let (token, extra, nbits) = category_of(value.unsigned_abs() as i32);
        treed_write(e, &COEFF_TREE, ptab, token, if prev_zero { 2 } else { 0 });
        if token != 0 {
            has = true;
            if token >= 5 {
                encode_token_extra(e, token, extra, nbits);
            }
            e.write_bool(128, u32::from(value < 0));
        }
        ctx3 = if value == 0 {
            0
        } else if value.unsigned_abs() == 1 {
            1
        } else {
            2
        };
        prev_zero = token == 0;
    }
    has
}

// ---------------------------------------------------------------------------
// Macroblock context tracking.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct MbHas {
    y: [bool; 16],
    u: [bool; 4],
    v: [bool; 4],
    y2: bool,
    has_y2_block: bool,
    any: bool,
}

fn uv_ctx3(
    is_u: bool,
    block: usize,
    cur: &MbHas,
    above: Option<&MbHas>,
    left: Option<&MbHas>,
) -> usize {
    let above_flag = if block < 2 {
        above.is_some_and(|m| if is_u { m.u[block + 2] } else { m.v[block + 2] })
    } else if is_u {
        cur.u[block - 2]
    } else {
        cur.v[block - 2]
    };
    let col = block % 2;
    let left_flag = if col > 0 {
        if is_u {
            cur.u[block - 1]
        } else {
            cur.v[block - 1]
        }
    } else {
        left.is_some_and(|m| if is_u { m.u[block + 1] } else { m.v[block + 1] })
    };
    usize::from(above_flag) + usize::from(left_flag)
}

fn y_ctx3(block: usize, cur: &MbHas, above: Option<&MbHas>, left: Option<&MbHas>) -> usize {
    let above_flag = if block < 4 {
        above.is_some_and(|m| m.y[block + 12])
    } else {
        cur.y[block - 4]
    };
    let left_flag = if block.is_multiple_of(4) {
        left.is_some_and(|m| m.y[block + 3])
    } else {
        cur.y[block - 1]
    };
    usize::from(above_flag) + usize::from(left_flag)
}

// ---------------------------------------------------------------------------
// Loop filter.
// ---------------------------------------------------------------------------

fn clamp_s8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

fn common_adjust(vals: &mut [i32; 8], use_outer: bool) -> i32 {
    // vals layout: [p3, p2, p1, p0, q0, q1, q2, q3] (signed pixels).
    let (p1, p0, q0, q1) = (vals[2], vals[3], vals[4], vals[5]);
    let outer = if use_outer { clamp_s8(p1 - q1) } else { 0 };
    let a = clamp_s8(outer + 3 * (q0 - p0));
    let b = clamp_s8(a + 3) >> 3;
    let adj = clamp_s8(a + 4) >> 3;
    vals[4] = clamp_s8(q0 - adj);
    vals[3] = clamp_s8(p0 + b);
    adj
}

fn filter_yes(vals: &[i32; 8], interior: i32, edge: i32) -> bool {
    let (p0, p1, q0, q1) = (vals[3], vals[2], vals[4], vals[5]);
    (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= edge
        && (vals[0] - vals[1]).abs() <= interior
        && (vals[1] - vals[2]).abs() <= interior
        && (vals[2] - vals[3]).abs() <= interior
        && (vals[7] - vals[6]).abs() <= interior
        && (vals[6] - vals[5]).abs() <= interior
        && (vals[5] - vals[4]).abs() <= interior
}

fn hev(vals: &[i32; 8], threshold: i32) -> bool {
    (vals[2] - vals[3]).abs() > threshold || (vals[4] - vals[5]).abs() > threshold
}

fn mb_filter_segment(vals: &mut [i32; 8], hev_threshold: i32, interior: i32, edge: i32) {
    if !filter_yes(vals, interior, edge) {
        return;
    }
    if hev(vals, hev_threshold) {
        common_adjust(vals, true);
        return;
    }
    let (p1, p0, q0, q1) = (vals[2], vals[3], vals[4], vals[5]);
    let w = clamp_s8(clamp_s8(p1 - q1) + 3 * (q0 - p0));
    let a0 = clamp_s8((27 * w + 63) >> 7);
    vals[4] = clamp_s8(vals[4] - a0);
    vals[3] = clamp_s8(vals[3] + a0);
    let a1 = clamp_s8((18 * w + 63) >> 7);
    vals[5] = clamp_s8(vals[5] - a1);
    vals[2] = clamp_s8(vals[2] + a1);
    let a2 = clamp_s8((9 * w + 63) >> 7);
    vals[6] = clamp_s8(vals[6] - a2);
    vals[1] = clamp_s8(vals[1] + a2);
}

fn subblock_filter_segment(vals: &mut [i32; 8], hev_threshold: i32, interior: i32, edge: i32) {
    if !filter_yes(vals, interior, edge) {
        return;
    }
    let hv = hev(vals, hev_threshold);
    let a = (common_adjust(vals, hv) + 1) >> 1;
    if !hv {
        vals[5] = clamp_s8(vals[5] - a);
        vals[2] = clamp_s8(vals[2] + a);
    }
}

fn simple_segment(vals: &mut [i32; 8], edge: i32) {
    let (p0, p1, q0, q1) = (vals[3], vals[2], vals[4], vals[5]);
    if (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= edge {
        common_adjust(vals, true);
    }
}

fn segment_values(plane: &[u8], stride: usize, idxs: [usize; 8]) -> [i32; 8] {
    let mut vals = [0_i32; 8];
    for (i, &idx) in idxs.iter().enumerate() {
        vals[i] = i32::from(plane.get(idx).copied().unwrap_or(128)) - 128;
    }
    let _ = stride;
    vals
}

fn store_segment(plane: &mut [u8], idxs: [usize; 8], vals: &[i32; 8]) {
    for (i, &idx) in idxs.iter().enumerate() {
        if let Some(slot) = plane.get_mut(idx) {
            *slot = u8::try_from(clamp_s8(vals[i]) + 128).unwrap_or(128);
        }
    }
}

struct LfParams {
    interior: i32,
    mb_edge: i32,
    sub_edge: i32,
    hev_threshold: i32,
}

fn lf_params(level: i32, sharpness: u32, keyframe: bool) -> LfParams {
    let mut interior = level;
    if sharpness > 0 {
        interior >>= if sharpness > 4 { 2 } else { 1 };
        let cap = 9_i32.saturating_sub(sharpness as i32);
        if interior > cap {
            interior = cap;
        }
    }
    if interior == 0 {
        interior = 1;
    }
    let hev_threshold = if keyframe {
        if level >= 40 {
            2
        } else {
            i32::from(level >= 15)
        }
    } else if level >= 40 {
        3
    } else if level >= 20 {
        2
    } else {
        i32::from(level >= 15)
    };
    LfParams {
        interior,
        mb_edge: (level + 2) * 2 + interior,
        sub_edge: level * 2 + interior,
        hev_threshold,
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "the four filter steps per macroblock follow RFC 6386 section 15.1 order"
)]
fn apply_loop_filter(
    planes: &mut [Vec<u8>],
    strides: [usize; 3],
    mb_w: usize,
    mb_h: usize,
    infos: &[(i32, bool)],
    header: &Header,
) {
    if header.lf_level == 0 {
        return;
    }
    for my in 0..mb_h {
        for mx in 0..mb_w {
            let (level, skip_sub) = infos[my * mb_w + mx];
            if level == 0 {
                continue;
            }
            let params = lf_params(level, header.sharpness, true);
            let simple = header.filter_type == 1;
            // (plane index, block size, mb pixel origin factor)
            for pi in 0..3 {
                let bs = if pi == 0 { 16_usize } else { 8 };
                let plane_w = strides[pi];
                let mbx = mx * bs;
                let mby = my * bs;
                let is_luma = pi == 0;
                if simple && !is_luma {
                    continue;
                }
                // 1. Vertical inter-MB edge at the left of this MB.
                if mx > 0 {
                    let ex = mbx;
                    for row in 0..bs {
                        let y = mby + row;
                        let idxs = [
                            y * plane_w + ex - 4,
                            y * plane_w + ex - 3,
                            y * plane_w + ex - 2,
                            y * plane_w + ex - 1,
                            y * plane_w + ex,
                            y * plane_w + ex + 1,
                            y * plane_w + ex + 2,
                            y * plane_w + ex + 3,
                        ];
                        let mut vals = segment_values(&planes[pi], plane_w, idxs);
                        if simple {
                            simple_segment(&mut vals, params.mb_edge);
                        } else {
                            mb_filter_segment(
                                &mut vals,
                                params.hev_threshold,
                                params.interior,
                                params.mb_edge,
                            );
                        }
                        store_segment(&mut planes[pi], idxs, &vals);
                    }
                }
                // 2. Vertical subblock edges.
                if !skip_sub {
                    let edges: &[usize] = if is_luma { &[4, 8, 12] } else { &[4] };
                    for &off in edges {
                        let ex = mbx + off;
                        for row in 0..bs {
                            let y = mby + row;
                            if ex < 4 || ex + 3 >= plane_w {
                                continue;
                            }
                            let idxs = [
                                y * plane_w + ex - 4,
                                y * plane_w + ex - 3,
                                y * plane_w + ex - 2,
                                y * plane_w + ex - 1,
                                y * plane_w + ex,
                                y * plane_w + ex + 1,
                                y * plane_w + ex + 2,
                                y * plane_w + ex + 3,
                            ];
                            let mut vals = segment_values(&planes[pi], plane_w, idxs);
                            if simple {
                                simple_segment(&mut vals, params.sub_edge);
                            } else {
                                subblock_filter_segment(
                                    &mut vals,
                                    params.hev_threshold,
                                    params.interior,
                                    params.sub_edge,
                                );
                            }
                            store_segment(&mut planes[pi], idxs, &vals);
                        }
                    }
                }
                // 3. Horizontal inter-MB edge at the top of this MB.
                if my > 0 {
                    let ey = mby;
                    for col in 0..bs {
                        let x = mbx + col;
                        let idxs = [
                            (ey - 4) * plane_w + x,
                            (ey - 3) * plane_w + x,
                            (ey - 2) * plane_w + x,
                            (ey - 1) * plane_w + x,
                            ey * plane_w + x,
                            (ey + 1) * plane_w + x,
                            (ey + 2) * plane_w + x,
                            (ey + 3) * plane_w + x,
                        ];
                        let mut vals = segment_values(&planes[pi], plane_w, idxs);
                        if simple {
                            simple_segment(&mut vals, params.mb_edge);
                        } else {
                            mb_filter_segment(
                                &mut vals,
                                params.hev_threshold,
                                params.interior,
                                params.mb_edge,
                            );
                        }
                        store_segment(&mut planes[pi], idxs, &vals);
                    }
                }
                // 4. Horizontal subblock edges.
                if !skip_sub {
                    let edges: &[usize] = if is_luma { &[4, 8, 12] } else { &[4] };
                    for &off in edges {
                        let ey = mby + off;
                        for col in 0..bs {
                            let x = mbx + col;
                            let idxs = [
                                (ey - 4) * plane_w + x,
                                (ey - 3) * plane_w + x,
                                (ey - 2) * plane_w + x,
                                (ey - 1) * plane_w + x,
                                ey * plane_w + x,
                                (ey + 1) * plane_w + x,
                                (ey + 2) * plane_w + x,
                                (ey + 3) * plane_w + x,
                            ];
                            let mut vals = segment_values(&planes[pi], plane_w, idxs);
                            if simple {
                                simple_segment(&mut vals, params.sub_edge);
                            } else {
                                subblock_filter_segment(
                                    &mut vals,
                                    params.hev_threshold,
                                    params.interior,
                                    params.sub_edge,
                                );
                            }
                            store_segment(&mut planes[pi], idxs, &vals);
                        }
                    }
                }
            }
        }
    }
}

fn mb_lf_level(header: &Header, segment_id: usize, y_mode: usize) -> i32 {
    let mut level = header.lf_level;
    if header.seg_enabled {
        let seg = header.seg_lf.get(segment_id % 4).copied().unwrap_or(0);
        if header.seg_mode_absolute {
            level = seg;
        } else {
            level += seg;
        }
    }
    level = level.clamp(0, 63);
    if header.lf_adj_enable {
        level += header.ref_lf_delta[0];
        if y_mode == 4 {
            level += header.mode_lf_delta[0];
        }
        level = level.clamp(0, 63);
    }
    level
}

// ---------------------------------------------------------------------------
// Key-frame decoding.
// ---------------------------------------------------------------------------

#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "raster-scan macroblock loop mirrors RFC 6386 sections 11-14; single-letter coordinates mirror the spec diagrams"
)]
pub(crate) fn decode_intra(data: &[u8], limit: usize) -> Result<DecodedYuv> {
    if data.len() < 10 {
        return Err(invalid("vp8: frame too short"));
    }
    let tmp = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
    if tmp & 1 != 0 {
        return Err(invalid("vp8: interframes are not supported"));
    }
    let first_part_size = ((tmp >> 5) & 0x7ffff) as usize;
    if data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a {
        return Err(invalid("vp8: bad keyframe start code"));
    }
    let (width, height) = frame_dimensions(data)?;
    let (w, h) = (width as usize, height as usize);
    let part1_start = 10_usize;
    let part1_end = part1_start
        .checked_add(first_part_size)
        .ok_or_else(|| invalid("vp8: first partition overflows"))?;
    if part1_end > data.len() {
        return Err(invalid("vp8: first partition overruns frame"));
    }
    if data.get(part1_start) == Some(&0xff) {
        return Err(invalid("vp8: invalid bool decoder start byte"));
    }
    let mut part1 = BoolDecoder::new(&data[part1_start..part1_end]);
    let header = parse_header(&mut part1);
    // Token partitions follow the (optional) raw partition sizes.
    let num_partitions = header.partitions.max(1);
    let sizes_end = part1_end
        .checked_add(3 * num_partitions.saturating_sub(1))
        .ok_or_else(|| invalid("vp8: partition sizes overflow"))?;
    if sizes_end > data.len() {
        return Err(invalid("vp8: partition sizes overrun frame"));
    }
    let mut token_datas: Vec<&[u8]> = Vec::new();
    let mut cursor = sizes_end;
    for pi in 0..num_partitions {
        if pi + 1 < num_partitions {
            let o = part1_end + pi * 3;
            let sz =
                data[o] as usize | ((data[o + 1] as usize) << 8) | ((data[o + 2] as usize) << 16);
            let end = cursor
                .checked_add(sz)
                .ok_or_else(|| invalid("vp8: token partition overflows"))?;
            if end > data.len() {
                return Err(invalid("vp8: token partition overruns frame"));
            }
            token_datas.push(&data[cursor..end]);
            cursor = end;
        } else {
            token_datas.push(&data[cursor..]);
        }
    }
    let mut token_decoders: Vec<BoolDecoder<'_>> = Vec::new();
    token_decoders
        .try_reserve_exact(token_datas.len())
        .map_err(|_| DecodeError::LimitExceeded("vp8: token decoders exceed memory".to_owned()))?;
    for d in &token_datas {
        if d.first() == Some(&0xff) {
            return Err(invalid("vp8: invalid bool decoder start byte"));
        }
        token_decoders.push(BoolDecoder::new(d));
    }

    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let y_stride = mb_w * 16;
    let c_stride = mb_w * 8;
    let y_size = y_stride * mb_h * 16;
    let c_size = c_stride * mb_h * 8;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let yuv_bytes = y_size
        .checked_add(2 * c_size)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8: frame size overflow".to_owned()))?;
    let out_bytes = w
        .checked_mul(h)
        .and_then(|n| n.checked_add(2 * cw * ch))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8: frame size overflow".to_owned()))?;
    let macroblocks = mb_w
        .checked_mul(mb_h)
        .ok_or_else(|| DecodeError::LimitExceeded("vp8: frame size overflow".to_owned()))?;
    let state_bytes = mb_w
        .checked_mul(std::mem::size_of::<MbHas>())
        .and_then(|n| n.checked_add(mb_w))
        .and_then(|n| n.checked_add(mb_w * 4))
        .and_then(|n| n.checked_add(macroblocks.checked_mul(std::mem::size_of::<(i32, bool)>())?))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8: frame size overflow".to_owned()))?;
    let peak = yuv_bytes
        .checked_add(out_bytes)
        .and_then(|n| n.checked_add(state_bytes))
        .ok_or_else(|| DecodeError::LimitExceeded("vp8: frame size overflow".to_owned()))?;
    if peak > limit {
        return Err(DecodeError::LimitExceeded(
            "vp8: decoded frame exceeds memory limit".to_owned(),
        ));
    }
    let mut planes: [Vec<u8>; 3] = [
        alloc_plane(y_size)?,
        alloc_plane(c_size)?,
        alloc_plane(c_size)?,
    ];
    let strides = [y_stride, c_stride, c_stride];

    let mut above_has: Vec<MbHas> = alloc_init(mb_w, MbHas::default())?;
    let mut above_y2: Vec<bool> = alloc_init(mb_w, false)?;
    let mut above_bmode: Vec<u8> = alloc_init(mb_w * 4, 0)?;
    let mut lf_infos: Vec<(i32, bool)> = Vec::new();
    lf_infos.try_reserve_exact(macroblocks).map_err(|_| {
        DecodeError::LimitExceeded("vp8: decoder state allocation failed".to_owned())
    })?;
    let base_quant = quantizer_for(header.base_qi, &header.deltas);

    for my in 0..mb_h {
        let mut left_has: Option<MbHas> = None;
        let mut left_y2 = false;
        let mut left_bmode = [0_u8; 4];
        for mx in 0..mb_w {
            // --- Header (partition 1) ---
            let segment_id = if header.seg_enabled && header.seg_update_map {
                treed_read(&mut part1, &SEGMENT_TREE, &header.seg_probs, 0)
            } else {
                0
            };
            let skip_coeff =
                header.mb_no_skip && part1.read_bool(u32::from(header.prob_skip_false)) == 1;
            let y_mode = treed_read(&mut part1, &KF_YMODE_TREE, &KF_YMODE_PROB, 0);
            let mut bmodes = [0_usize; 16];
            if y_mode == 4 {
                for j in 0..16 {
                    let (sx, sy) = (j % 4, j / 4);
                    let a_mode = if sy == 0 {
                        usize::from(above_bmode[mx * 4 + sx])
                    } else {
                        bmodes[j - 4]
                    };
                    let l_mode = if sx == 0 {
                        usize::from(left_bmode[sy])
                    } else {
                        bmodes[j - 1]
                    };
                    let probs: &[u8] = &KF_BMODE_PROB[a_mode.min(9)][l_mode.min(9)];
                    bmodes[j] = treed_read(&mut part1, &BMODE_TREE, probs, 0);
                }
            } else {
                let derived = match y_mode {
                    0 => 0,
                    1 => 2,
                    2 => 3,
                    _ => 1,
                };
                bmodes.fill(derived);
            }
            let uv_mode = treed_read(&mut part1, &UV_MODE_TREE, &KF_UV_PROB, 0);
            let lf_level = mb_lf_level(&header, segment_id, y_mode);
            let quant = if header.seg_enabled {
                let seg_value = header.seg_quant.get(segment_id % 4).copied().unwrap_or(0);
                let qi = if header.seg_mode_absolute {
                    seg_value
                } else {
                    header.base_qi + seg_value
                };
                quantizer_for(qi, &header.deltas)
            } else {
                base_quant
            };

            // --- Coefficients (token partition for this MB row) ---
            let plane_y = if y_mode == 4 { 3 } else { 0 };
            let mut cur_has = MbHas {
                has_y2_block: y_mode != 4,
                ..MbHas::default()
            };
            let above_mb = if my > 0 { Some(&above_has[mx]) } else { None };
            let mut y2_coeffs = [0_i32; 16];
            let mut luma_coeffs = [[0_i32; 16]; 16];
            let mut u_coeffs = [[0_i32; 16]; 4];
            let mut v_coeffs = [[0_i32; 16]; 4];
            if !skip_coeff {
                let td = &mut token_decoders[my % num_partitions];
                if y_mode != 4 {
                    let ctx = usize::from(above_y2[mx]) + usize::from(left_y2);
                    let blk = decode_block(td, &header.coeff_probs[1], 0, ctx);
                    y2_coeffs = blk.coeffs;
                    cur_has.y2 = blk.has_coeffs;
                }
                for j in 0..16 {
                    let ctx = y_ctx3(j, &cur_has, above_mb, left_has.as_ref());
                    let blk = decode_block(
                        td,
                        &header.coeff_probs[plane_y],
                        usize::from(y_mode != 4),
                        ctx,
                    );
                    luma_coeffs[j] = blk.coeffs;
                    cur_has.y[j] = blk.has_coeffs;
                }
                for k in 0..4 {
                    let ctx = uv_ctx3(true, k, &cur_has, above_mb, left_has.as_ref());
                    let blk = decode_block(td, &header.coeff_probs[2], 0, ctx);
                    u_coeffs[k] = blk.coeffs;
                    cur_has.u[k] = blk.has_coeffs;
                }
                for k in 0..4 {
                    let ctx = uv_ctx3(false, k, &cur_has, above_mb, left_has.as_ref());
                    let blk = decode_block(td, &header.coeff_probs[2], 0, ctx);
                    v_coeffs[k] = blk.coeffs;
                    cur_has.v[k] = blk.has_coeffs;
                }
            }
            cur_has.any = cur_has
                .y
                .iter()
                .chain(cur_has.u.iter())
                .chain(cur_has.v.iter())
                .chain(std::iter::once(&cur_has.y2))
                .any(|&b| b);
            lf_infos.push((lf_level, y_mode != 4 && !cur_has.any));

            // --- Reconstruction ---
            let mbx = mx * 16;
            let mby = my * 16;
            let mut y2_dc = [0_i32; 16];
            if y_mode != 4 {
                let dq = dequantize(&y2_coeffs, quant.y2_dc, quant.y2_ac);
                y2_dc = iwht4x4(&dq);
            }
            let mut pred16 = [0_u8; 256];
            if y_mode != 4 {
                predict_block(
                    y_mode,
                    &planes[0],
                    y_stride,
                    mbx as isize,
                    mby as isize,
                    16,
                    &mut pred16,
                );
            }
            for j in 0..16 {
                let (sx, sy) = (j % 4, j / 4);
                let bx = mbx + sx * 4;
                let by = mby + sy * 4;
                let mut dq = dequantize(&luma_coeffs[j], quant.y_dc, quant.y_ac);
                if y_mode != 4 {
                    dq[0] = y2_dc[j];
                }
                let resid = idct4x4(&dq);
                let mut pred4 = [0_u8; 16];
                if y_mode == 4 {
                    let (a, l, p) =
                        gather4(&planes[0], y_stride, bx as isize, by as isize, mbx, mby);
                    predict4(bmodes[j], &a, &l, p, &mut pred4);
                }
                for r in 0..4 {
                    for c in 0..4 {
                        let pred = if y_mode == 4 {
                            i32::from(pred4[r * 4 + c])
                        } else {
                            i32::from(pred16[(sy * 4 + r) * 16 + sx * 4 + c])
                        };
                        let idx = (by + r) * y_stride + bx + c;
                        planes[0][idx] = clamp255(pred + resid[r * 4 + c]);
                    }
                }
            }
            for plane_idx in [1_usize, 2] {
                let coeffs = if plane_idx == 1 { &u_coeffs } else { &v_coeffs };
                let chroma_stride = strides[plane_idx];
                let cbx = mx * 8;
                let cby = my * 8;
                let mut pred8 = [0_u8; 64];
                predict_block(
                    uv_mode,
                    &planes[plane_idx],
                    chroma_stride,
                    cbx as isize,
                    cby as isize,
                    8,
                    &mut pred8,
                );
                for (k, block_coeffs) in coeffs.iter().enumerate() {
                    let (sx, sy) = (k % 2, k / 2);
                    let dq = dequantize(block_coeffs, quant.uv_dc, quant.uv_ac);
                    let resid = idct4x4(&dq);
                    for r in 0..4 {
                        for c in 0..4 {
                            let pred = i32::from(pred8[(sy * 4 + r) * 8 + sx * 4 + c]);
                            let idx = (cby + sy * 4 + r) * chroma_stride + cbx + sx * 4 + c;
                            planes[plane_idx][idx] = clamp255(pred + resid[r * 4 + c]);
                        }
                    }
                }
            }

            // --- Context updates ---
            if cur_has.has_y2_block {
                above_y2[mx] = cur_has.y2;
                left_y2 = cur_has.y2;
            }
            for sx in 0..4 {
                above_bmode[mx * 4 + sx] = u8::try_from(bmodes[12 + sx]).unwrap_or(0);
                left_bmode[sx] = u8::try_from(bmodes[sx * 4 + 3]).unwrap_or(0);
            }
            above_has[mx] = cur_has;
            left_has = Some(cur_has);
        }
    }

    if part1.overread || token_decoders.iter().any(|d| d.overread) {
        return Err(invalid("vp8: truncated partition"));
    }

    apply_loop_filter(&mut planes, strides, mb_w, mb_h, &lf_infos, &header);

    let mut y_out = Vec::new();
    y_out
        .try_reserve_exact(w * h)
        .map_err(|_| DecodeError::LimitExceeded("vp8: output exceeds memory".to_owned()))?;
    for row in 0..h {
        y_out.extend_from_slice(&planes[0][row * y_stride..row * y_stride + w]);
    }
    let mut u_out = Vec::new();
    u_out
        .try_reserve_exact(cw * ch)
        .map_err(|_| DecodeError::LimitExceeded("vp8: output exceeds memory".to_owned()))?;
    let mut v_out = Vec::new();
    v_out
        .try_reserve_exact(cw * ch)
        .map_err(|_| DecodeError::LimitExceeded("vp8: output exceeds memory".to_owned()))?;
    for row in 0..ch {
        u_out.extend_from_slice(&planes[1][row * c_stride..row * c_stride + cw]);
        v_out.extend_from_slice(&planes[2][row * c_stride..row * c_stride + cw]);
    }
    Ok(DecodedYuv {
        y: y_out,
        u: u_out,
        v: v_out,
        width: w,
        height: h,
    })
}

// ---------------------------------------------------------------------------
// Encoder.
// ---------------------------------------------------------------------------

const INV_SIN: f32 = 35468.0 / 65536.0;
const INV_COS: f32 = 1.0 + 20091.0 / 65536.0;

fn forward_dct(resid: &[f32; 16]) -> [f32; 16] {
    // Inverse-transform matrix M (rows indexed by output position).
    let m: [[f32; 4]; 4] = [
        [1.0, INV_COS, 1.0, INV_SIN],
        [1.0, INV_SIN, -1.0, -INV_COS],
        [1.0, -INV_SIN, -1.0, INV_COS],
        [1.0, -INV_COS, 1.0, -INV_SIN],
    ];
    // C = 0.5 * M^T * R * M
    let mut tmp = [[0_f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0_f32;
            for k in 0..4 {
                acc += resid[i * 4 + k] * m[k][j];
            }
            tmp[i][j] = acc;
        }
    }
    let mut out = [0_f32; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0_f32;
            for k in 0..4 {
                acc += m[k][i] * tmp[k][j];
            }
            out[i * 4 + j] = 0.5 * acc;
        }
    }
    out
}

fn forward_wht(resid: &[f32; 16]) -> [f32; 16] {
    let wm: [[f32; 4]; 4] = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
    ];
    let mut tmp = [[0_f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0_f32;
            for k in 0..4 {
                acc += resid[i * 4 + k] * wm[k][j];
            }
            tmp[i][j] = acc;
        }
    }
    let mut out = [0_f32; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0_f32;
            for k in 0..4 {
                acc += wm[k][i] * tmp[k][j];
            }
            out[i * 4 + j] = 0.5 * acc;
        }
    }
    out
}

fn quantize_block(coeffs: &[f32; 16], dc_factor: i32, ac_factor: i32, skip_dc: bool) -> [i32; 16] {
    let mut out = [0_i32; 16];
    for (i, &c) in coeffs.iter().enumerate() {
        if i == 0 && skip_dc {
            continue;
        }
        let factor = if i == 0 { dc_factor } else { ac_factor } as f32;
        let q = (c.abs() / factor + 0.5).floor();
        let signed = if c < 0.0 { -q } else { q };
        let clamped = signed.clamp(-2114.0, 2114.0);
        out[i] = clamped as i32;
    }
    out
}

#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "closed-loop intra encode mirrors the decoder structure in RFC 6386 sections 11-14; plane names follow the spec"
)]
pub(crate) fn encode_intra(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    w: usize,
    h: usize,
    quality: f32,
    method: u8,
) -> std::result::Result<Vec<u8>, crate::EncodeError> {
    let qi = (((100.0 - quality) * 1.27).round() as i32).clamp(0, 127);
    let quant = quantizer_for(
        qi,
        &QuantDeltas {
            y_dc: 0,
            y2_dc: 0,
            y2_ac: 0,
            uv_dc: 0,
            uv_ac: 0,
        },
    );
    let lf_level = if qi == 0 { 0 } else { (qi / 3).clamp(0, 63) };
    let header = Header {
        filter_type: 0,
        lf_level,
        sharpness: 0,
        partitions: 1,
        base_qi: qi,
        deltas: QuantDeltas {
            y_dc: 0,
            y2_dc: 0,
            y2_ac: 0,
            uv_dc: 0,
            uv_ac: 0,
        },
        coeff_probs: DEFAULT_COEFF_PROBS,
        mb_no_skip: false,
        prob_skip_false: 255,
        seg_enabled: false,
        seg_update_map: false,
        seg_mode_absolute: true,
        seg_quant: [0; 4],
        seg_lf: [0; 4],
        seg_probs: [255; 3],
        lf_adj_enable: false,
        ref_lf_delta: [0; 4],
        mode_lf_delta: [0; 4],
    };
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let y_stride = mb_w * 16;
    let c_stride = mb_w * 8;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    // Padded source planes (edge replication) and reconstruction planes.
    let mut src_y = alloc_plane_enc(y_stride * mb_h * 16)?;
    let mut src_u = alloc_plane_enc(c_stride * mb_h * 8)?;
    let mut src_v = alloc_plane_enc(c_stride * mb_h * 8)?;
    for row in 0..mb_h * 16 {
        let sr = row.min(h - 1);
        for col in 0..y_stride {
            let sc = col.min(w - 1);
            src_y[row * y_stride + col] = y[sr * w + sc];
        }
    }
    for row in 0..mb_h * 8 {
        let sr = row.min(ch - 1);
        for col in 0..c_stride {
            let sc = col.min(cw - 1);
            src_u[row * c_stride + col] = u[sr * cw + sc];
            src_v[row * c_stride + col] = v[sr * cw + sc];
        }
    }
    let mut recon: [Vec<u8>; 3] = [
        alloc_plane_enc(y_stride * mb_h * 16)?,
        alloc_plane_enc(c_stride * mb_h * 8)?,
        alloc_plane_enc(c_stride * mb_h * 8)?,
    ];
    let src_f: Vec<f32> = to_f32_plane(&src_y)?;
    let u_f32: Vec<f32> = to_f32_plane(&src_u)?;
    let v_f32: Vec<f32> = to_f32_plane(&src_v)?;

    let macroblocks = mb_w.saturating_mul(mb_h);
    let mut part1_enc = BoolEncoder::new(macroblocks.saturating_mul(128).saturating_add(1024))?;
    write_header(&mut part1_enc, &header);
    let mut token_enc = BoolEncoder::new(macroblocks.saturating_mul(1024).saturating_add(4096))?;

    let mut above_has: Vec<MbHas> = Vec::new();
    above_has.try_reserve_exact(mb_w).map_err(|_| {
        crate::EncodeError::InvalidInput("vp8: encoder state allocation failed".to_owned())
    })?;
    above_has.resize(mb_w, MbHas::default());
    let mut above_y2: Vec<bool> = Vec::new();
    above_y2.try_reserve_exact(mb_w).map_err(|_| {
        crate::EncodeError::InvalidInput("vp8: encoder state allocation failed".to_owned())
    })?;
    above_y2.resize(mb_w, false);
    let mut above_bmode: Vec<u8> = Vec::new();
    above_bmode.try_reserve_exact(mb_w * 4).map_err(|_| {
        crate::EncodeError::InvalidInput("vp8: encoder state allocation failed".to_owned())
    })?;
    above_bmode.resize(mb_w * 4, 0);
    let try_bpred = method >= 4;

    for my in 0..mb_h {
        let mut left_has: Option<MbHas> = None;
        let mut left_y2 = false;
        let mut left_bmode = [0_u8; 4];
        for mx in 0..mb_w {
            let mbx = mx * 16;
            let mby = my * 16;
            // Choose luma mode by prediction SSE (plus B_PRED estimate).
            let mut best_mode = 0_usize;
            let mut best_sse = f64::MAX;
            let mut pred16 = [0_u8; 256];
            for mode in 0..4_usize {
                let mut candidate = [0_u8; 256];
                predict_block(
                    mode,
                    &recon[0],
                    y_stride,
                    mbx as isize,
                    mby as isize,
                    16,
                    &mut candidate,
                );
                let mut sse = 0_f64;
                for r in 0..16 {
                    for c in 0..16 {
                        let d = f64::from(src_f[(mby + r) * y_stride + mbx + c])
                            - f64::from(candidate[r * 16 + c]);
                        sse += d * d;
                    }
                }
                if sse < best_sse {
                    best_sse = sse;
                    best_mode = mode;
                    pred16 = candidate;
                }
            }
            let mut bmodes = [0_usize; 16];
            let mut use_bpred = false;
            if try_bpred {
                let mut b_sse = 0_f64;
                for (j, mode_slot) in bmodes.iter_mut().enumerate() {
                    let (sx, sy) = (j % 4, j / 4);
                    let bx = mbx + sx * 4;
                    let by = mby + sy * 4;
                    let mut sub_best = 0_usize;
                    let mut sub_sse = f64::MAX;
                    let mut sub_pred = [0_u8; 16];
                    for mode in 0..10_usize {
                        let (a, l, p) =
                            gather4(&recon[0], y_stride, bx as isize, by as isize, mbx, mby);
                        let mut pred4 = [0_u8; 16];
                        predict4(mode, &a, &l, p, &mut pred4);
                        let mut sse = 0_f64;
                        for r in 0..4 {
                            for c in 0..4 {
                                let d = f64::from(src_f[(by + r) * y_stride + bx + c])
                                    - f64::from(pred4[r * 4 + c]);
                                sse += d * d;
                            }
                        }
                        if sse < sub_sse {
                            sub_sse = sse;
                            sub_best = mode;
                            sub_pred = pred4;
                        }
                    }
                    *mode_slot = sub_best;
                    b_sse += sub_sse;
                    // Reconstruct this subblock immediately so the next
                    // subblock's prediction reads the real intra-MB
                    // neighbours instead of stale recon bytes.
                    let mut resid = [0_f32; 16];
                    for r in 0..4 {
                        for c in 0..4 {
                            resid[r * 4 + c] = src_f[(by + r) * y_stride + bx + c]
                                - f32::from(sub_pred[r * 4 + c]);
                        }
                    }
                    let coeffs = forward_dct(&resid);
                    let q = quantize_block(&coeffs, quant.y_dc, quant.y_ac, false);
                    let rec = idct4x4(&dequantize(&q, quant.y_dc, quant.y_ac));
                    for r in 0..4 {
                        for c in 0..4 {
                            recon[0][(by + r) * y_stride + bx + c] =
                                clamp255(i32::from(sub_pred[r * 4 + c]) + rec[r * 4 + c]);
                        }
                    }
                }
                if b_sse < best_sse {
                    use_bpred = true;
                }
            }
            let y_mode = if use_bpred { 4 } else { best_mode };
            if !use_bpred {
                let derived = match y_mode {
                    0 => 0,
                    1 => 2,
                    2 => 3,
                    _ => 1,
                };
                bmodes.fill(derived);
            }
            // Chroma mode by combined SSE.
            let mut best_uv = 0_usize;
            let mut best_uv_sse = f64::MAX;
            for mode in 0..4_usize {
                let mut sse = 0_f64;
                for (recon_plane, src_plane) in recon.iter().skip(1).zip([&u_f32, &v_f32].iter()) {
                    let src_plane: &[f32] = src_plane;
                    let mut candidate = [0_u8; 64];
                    predict_block(
                        mode,
                        recon_plane,
                        c_stride,
                        (mx * 8) as isize,
                        (my * 8) as isize,
                        8,
                        &mut candidate,
                    );
                    for r in 0..8 {
                        for c in 0..8 {
                            let d = f64::from(src_plane[(my * 8 + r) * c_stride + mx * 8 + c])
                                - f64::from(candidate[r * 8 + c]);
                            sse += d * d;
                        }
                    }
                }
                if sse < best_uv_sse {
                    best_uv_sse = sse;
                    best_uv = mode;
                }
            }

            // Residuals and quantization.
            let plane_y = if y_mode == 4 { 3 } else { 0 };
            let above_mb = if my > 0 { Some(&above_has[mx]) } else { None };
            let mut cur_has = MbHas {
                has_y2_block: y_mode != 4,
                ..MbHas::default()
            };
            let mut y2_coeffs = [0_i32; 16];
            let mut luma_coeffs = [[0_i32; 16]; 16];
            let mut u_coeffs = [[0_i32; 16]; 4];
            let mut v_coeffs = [[0_i32; 16]; 4];

            if y_mode == 4 {
                for j in 0..16 {
                    let (sx, sy) = (j % 4, j / 4);
                    let bx = mbx + sx * 4;
                    let by = mby + sy * 4;
                    let (a, l, p) =
                        gather4(&recon[0], y_stride, bx as isize, by as isize, mbx, mby);
                    let mut pred4 = [0_u8; 16];
                    predict4(bmodes[j], &a, &l, p, &mut pred4);
                    let mut resid = [0_f32; 16];
                    for r in 0..4 {
                        for c in 0..4 {
                            resid[r * 4 + c] =
                                src_f[(by + r) * y_stride + bx + c] - f32::from(pred4[r * 4 + c]);
                        }
                    }
                    let coeffs = forward_dct(&resid);
                    let q = quantize_block(&coeffs, quant.y_dc, quant.y_ac, false);
                    luma_coeffs[j] = q;
                    let rec = idct4x4(&dequantize(&q, quant.y_dc, quant.y_ac));
                    for r in 0..4 {
                        for c in 0..4 {
                            recon[0][(by + r) * y_stride + bx + c] =
                                clamp255(i32::from(pred4[r * 4 + c]) + rec[r * 4 + c]);
                        }
                    }
                }
            } else {
                // Forward DCTs, collect DCs into the Y2 block.
                let mut dc_block = [0_f32; 16];
                let mut ac_quantized = [[0_i32; 16]; 16];
                for j in 0..16 {
                    let (sx, sy) = (j % 4, j / 4);
                    let mut resid = [0_f32; 16];
                    for r in 0..4 {
                        for c in 0..4 {
                            resid[r * 4 + c] = src_f
                                [(mby + sy * 4 + r) * y_stride + mbx + sx * 4 + c]
                                - f32::from(pred16[(sy * 4 + r) * 16 + sx * 4 + c]);
                        }
                    }
                    let coeffs = forward_dct(&resid);
                    dc_block[j] = coeffs[0];
                    ac_quantized[j] = quantize_block(&coeffs, quant.y_dc, quant.y_ac, true);
                }
                let y2_forward = forward_wht(&dc_block);
                y2_coeffs = quantize_block(&y2_forward, quant.y2_dc, quant.y2_ac, false);
                // Reconstruction.
                let y2_dc = iwht4x4(&dequantize(&y2_coeffs, quant.y2_dc, quant.y2_ac));
                for j in 0..16 {
                    let (sx, sy) = (j % 4, j / 4);
                    let mut dq = [0_i32; 16];
                    for i in 0..16 {
                        dq[i] = ac_quantized[j][i] * if i == 0 { quant.y_dc } else { quant.y_ac };
                    }
                    dq[0] = y2_dc[j];
                    luma_coeffs[j] = ac_quantized[j];
                    let resid = idct4x4(&dq);
                    for r in 0..4 {
                        for c in 0..4 {
                            let pred = i32::from(pred16[(sy * 4 + r) * 16 + sx * 4 + c]);
                            recon[0][(mby + sy * 4 + r) * y_stride + mbx + sx * 4 + c] =
                                clamp255(pred + resid[r * 4 + c]);
                        }
                    }
                }
            }
            for (plane_offset, (recon_plane, src_plane)) in recon
                .iter_mut()
                .skip(1)
                .zip([&u_f32, &v_f32].iter())
                .enumerate()
            {
                let src_plane: &[f32] = src_plane;
                let cbx = mx * 8;
                let cby = my * 8;
                let mut pred8 = [0_u8; 64];
                predict_block(
                    best_uv,
                    recon_plane,
                    c_stride,
                    cbx as isize,
                    cby as isize,
                    8,
                    &mut pred8,
                );
                let target = if plane_offset == 0 {
                    &mut u_coeffs
                } else {
                    &mut v_coeffs
                };
                for (k, coeff_slot) in target.iter_mut().enumerate() {
                    let (sx, sy) = (k % 2, k / 2);
                    let mut resid = [0_f32; 16];
                    for r in 0..4 {
                        for c in 0..4 {
                            resid[r * 4 + c] = src_plane
                                [(cby + sy * 4 + r) * c_stride + cbx + sx * 4 + c]
                                - f32::from(pred8[(sy * 4 + r) * 8 + sx * 4 + c]);
                        }
                    }
                    let coeffs = forward_dct(&resid);
                    let q = quantize_block(&coeffs, quant.uv_dc, quant.uv_ac, false);
                    *coeff_slot = q;
                    let rec = idct4x4(&dequantize(&q, quant.uv_dc, quant.uv_ac));
                    for r in 0..4 {
                        for c in 0..4 {
                            recon_plane[(cby + sy * 4 + r) * c_stride + cbx + sx * 4 + c] =
                                clamp255(
                                    i32::from(pred8[(sy * 4 + r) * 8 + sx * 4 + c])
                                        + rec[r * 4 + c],
                                );
                        }
                    }
                }
            }

            // Header write (must precede token write; order between
            // partitions is independent, contexts tracked in parallel).
            treed_write(&mut part1_enc, &KF_YMODE_TREE, &KF_YMODE_PROB, y_mode, 0);
            if y_mode == 4 {
                for j in 0..16 {
                    let (sx, sy) = (j % 4, j / 4);
                    let a_mode = if sy == 0 {
                        usize::from(above_bmode[mx * 4 + sx])
                    } else {
                        bmodes[j - 4]
                    };
                    let l_mode = if sx == 0 {
                        usize::from(left_bmode[sy])
                    } else {
                        bmodes[j - 1]
                    };
                    let probs: &[u8] = &KF_BMODE_PROB[a_mode.min(9)][l_mode.min(9)];
                    treed_write(&mut part1_enc, &BMODE_TREE, probs, bmodes[j], 0);
                }
            }
            treed_write(&mut part1_enc, &UV_MODE_TREE, &KF_UV_PROB, best_uv, 0);

            // Token writes with decoder-mirroring contexts.
            if y_mode != 4 {
                let ctx = usize::from(above_y2[mx]) + usize::from(left_y2);
                cur_has.y2 =
                    encode_block(&mut token_enc, &header.coeff_probs[1], &y2_coeffs, 0, ctx);
            }
            for j in 0..16 {
                let ctx = y_ctx3(j, &cur_has, above_mb, left_has.as_ref());
                cur_has.y[j] = encode_block(
                    &mut token_enc,
                    &header.coeff_probs[plane_y],
                    &luma_coeffs[j],
                    usize::from(y_mode != 4),
                    ctx,
                );
            }
            for k in 0..4 {
                let ctx = uv_ctx3(true, k, &cur_has, above_mb, left_has.as_ref());
                cur_has.u[k] =
                    encode_block(&mut token_enc, &header.coeff_probs[2], &u_coeffs[k], 0, ctx);
            }
            for k in 0..4 {
                let ctx = uv_ctx3(false, k, &cur_has, above_mb, left_has.as_ref());
                cur_has.v[k] =
                    encode_block(&mut token_enc, &header.coeff_probs[2], &v_coeffs[k], 0, ctx);
            }
            cur_has.any = cur_has
                .y
                .iter()
                .chain(cur_has.u.iter())
                .chain(cur_has.v.iter())
                .chain(std::iter::once(&cur_has.y2))
                .any(|&b| b);

            if cur_has.has_y2_block {
                above_y2[mx] = cur_has.y2;
                left_y2 = cur_has.y2;
            }
            for sx in 0..4 {
                above_bmode[mx * 4 + sx] = u8::try_from(bmodes[12 + sx]).unwrap_or(0);
                left_bmode[sx] = u8::try_from(bmodes[sx * 4 + 3]).unwrap_or(0);
            }
            above_has[mx] = cur_has;
            left_has = Some(cur_has);
        }
    }

    let part1_bytes = part1_enc.finish()?;
    let token_bytes = token_enc.finish()?;
    if part1_bytes.len() > 0x7ffff {
        return Err(crate::EncodeError::InvalidInput(
            "vp8: first partition exceeds the 19-bit size field".to_owned(),
        ));
    }
    let w16 = u16::try_from(w).map_err(|_| {
        crate::EncodeError::InvalidInput("vp8: width exceeds 16-bit header field".to_owned())
    })?;
    let h16 = u16::try_from(h).map_err(|_| {
        crate::EncodeError::InvalidInput("vp8: height exceeds 16-bit header field".to_owned())
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(10 + part1_bytes.len() + token_bytes.len())
        .map_err(|_| {
            crate::EncodeError::InvalidInput("vp8: output allocation failed".to_owned())
        })?;
    let tag: u32 = (1_u32 << 4) | ((part1_bytes.len() as u32) << 5);
    out.extend_from_slice(&tag.to_le_bytes()[..3]);
    out.extend_from_slice(&[0x9d, 0x01, 0x2a]);
    out.extend_from_slice(&w16.to_le_bytes());
    out.extend_from_slice(&h16.to_le_bytes());
    out.extend_from_slice(&part1_bytes);
    out.extend_from_slice(&token_bytes);
    Ok(out)
}
