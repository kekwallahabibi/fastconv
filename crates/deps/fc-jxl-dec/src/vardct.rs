//! `VarDCT` reconstruction: LF (DC) dequantisation, HF metadata, coefficient
//! decoding, dequantisation and block transforms (ISO/IEC 18181-1).

use crate::bit_reader::BitReader;
use crate::entropy::{Histograms, SymbolReader};
use crate::error::{Error, Result};
use crate::frame_header::FrameHeader;
use crate::headers::{bits, bool_, unpack_signed};
use crate::modular::{Channel, ChannelInfo, Tree, decode_substream};
use crate::quant_library::library_encoding;
use crate::transforms::{
    HfTransformType, NUM_ORDERS, TRANSFORM_TYPE_LUT, block_shape_id, covered_blocks_x,
    covered_blocks_y, natural_coeff_order, transform_to_pixels,
};

// ---------------------------------------------------------------------------
// LF-global parameters
// ---------------------------------------------------------------------------

pub(crate) const GLOBAL_SCALE_DENOM: f32 = 65536.0;

#[derive(Clone, Copy, Debug)]
pub(crate) struct QuantizerParams {
    pub global_scale: u32,
    pub quant_lf: u32,
}

impl QuantizerParams {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let global_scale = match br.read(2)? {
            0 => br.read(11)? as u32 + 1,
            1 => br.read(11)? as u32 + 2049,
            2 => br.read(12)? as u32 + 4097,
            _ => br.read(16)? as u32 + 8193,
        };
        let quant_lf = match br.read(2)? {
            0 => 16,
            1 => br.read(5)? as u32 + 1,
            2 => br.read(8)? as u32 + 1,
            _ => br.read(16)? as u32 + 1,
        };
        Ok(Self {
            global_scale,
            quant_lf,
        })
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "f32/f64 spec arithmetic on bounded sample/count operands"
    )]
    pub(crate) fn inv_global_scale(self) -> f32 {
        GLOBAL_SCALE_DENOM / self.global_scale as f32
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "f32/f64 spec arithmetic on bounded sample/count operands"
    )]
    pub(crate) fn inv_quant_lf(self) -> f32 {
        self.inv_global_scale() / self.quant_lf as f32
    }
}

pub(crate) const NON_ZERO_BUCKETS: usize = 37;
pub(crate) const ZERO_DENSITY_CONTEXT_COUNT: usize = 458;
pub(crate) const ZERO_DENSITY_CONTEXT_LIMIT: usize = 474;

/// Spec context tables for HF coefficient decoding (pre-multiplied by 2).
pub(crate) const COEFF_FREQ_CONTEXT: [usize; 64] = [
    0xBAD, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 30, 32, 32, 34, 34, 36, 36,
    38, 38, 40, 40, 42, 42, 44, 44, 46, 46, 46, 46, 48, 48, 48, 48, 50, 50, 50, 50, 52, 52, 52, 52,
    54, 54, 54, 54, 56, 56, 56, 56, 58, 58, 58, 58, 60, 60, 60, 60,
];
pub(crate) const COEFF_NUM_NONZERO_CONTEXT: [usize; 64] = [
    0xBAD, 0, 62, 124, 124, 186, 186, 186, 186, 246, 246, 246, 246, 304, 304, 304, 304, 304, 304,
    304, 304, 360, 360, 360, 360, 360, 360, 360, 360, 360, 360, 360, 360, 412, 412, 412, 412, 412,
    412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412, 412,
    412, 412, 412, 412, 412, 412, 412,
];

#[derive(Clone, Debug)]
pub(crate) struct BlockContextMap {
    pub lf_thresholds: [Vec<i32>; 3],
    pub qf_thresholds: Vec<u32>,
    pub context_map: Vec<u8>,
    pub num_lf_contexts: usize,
    pub num_contexts: usize,
}

impl BlockContextMap {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(br: &mut BitReader<'_>, lz77_window: &mut Vec<u32>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self {
                lf_thresholds: [Vec::new(), Vec::new(), Vec::new()],
                qf_thresholds: Vec::new(),
                context_map: vec![
                    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14,
                    14, 14, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
                ],
                num_lf_contexts: 1,
                num_contexts: 15,
            });
        }
        let mut num_lf_contexts: usize = 1;
        let mut lf_thresholds: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for thr in &mut lf_thresholds {
            let count = bits(br, 4)? as usize;
            thr.try_reserve_exact(count)
                .map_err(|_| Error::SizeOverflow)?;
            for _ in 0..count {
                let uval = match br.read(2)? {
                    0 => br.read(4)?,
                    1 => br.read(8)? + 16,
                    2 => br.read(16)? + 272,
                    _ => br.read(32)? + 65_808,
                };
                thr.push(unpack_signed(uval as u32));
            }
            num_lf_contexts *= count + 1;
        }
        let num_qf = bits(br, 4)? as usize;
        let mut qf_thresholds: Vec<u32> = Vec::new();
        qf_thresholds
            .try_reserve_exact(num_qf)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..num_qf {
            let v = match br.read(2)? {
                0 => br.read(2)?,
                1 => br.read(3)? + 4,
                2 => br.read(5)? + 12,
                _ => br.read(8)? + 44,
            } as u32
                + 1;
            qf_thresholds.push(v);
        }
        if num_lf_contexts * (num_qf + 1) > 64 {
            return Err(Error::LimitExceeded("block context map size"));
        }
        let context_map_size = 3 * NUM_ORDERS * num_lf_contexts * (num_qf + 1);
        let context_map = crate::entropy::decode_context_map(context_map_size, br, lz77_window)?;
        let num_contexts = usize::from(*context_map.iter().max().unwrap_or(&0)) + 1;
        if num_contexts > 16 {
            return Err(Error::LimitExceeded("block contexts"));
        }
        Ok(Self {
            lf_thresholds,
            qf_thresholds,
            context_map,
            num_lf_contexts,
            num_contexts,
        })
    }

    pub(crate) fn num_ac_contexts(&self) -> usize {
        self.num_contexts * (NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT)
    }

    pub(crate) fn block_context(&self, lf_idx: usize, qf: u32, shape_id: usize, c: usize) -> usize {
        let mut qf_idx = 0usize;
        for t in &self.qf_thresholds {
            if qf > *t {
                qf_idx += 1;
            }
        }
        let mut idx = if c < 2 { c ^ 1 } else { 2 };
        idx = idx * NUM_ORDERS + shape_id;
        idx = idx * (self.qf_thresholds.len() + 1) + qf_idx;
        idx = idx * self.num_lf_contexts + lf_idx;
        self.context_map[idx] as usize
    }

    pub(crate) fn nonzero_context(&self, nonzeros: usize, block_context: usize) -> usize {
        let context = if nonzeros < 8 {
            nonzeros
        } else if nonzeros < 64 {
            4 + nonzeros / 2
        } else {
            36
        };
        context * self.num_contexts + block_context
    }

    pub(crate) fn zero_density_context_offset(&self, block_context: usize) -> usize {
        self.num_contexts * NON_ZERO_BUCKETS + ZERO_DENSITY_CONTEXT_COUNT * block_context
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ColorCorrelationParams {
    pub color_factor: u32,
    pub base_correlation_x: f32,
    pub base_correlation_b: f32,
    pub ytox_lf: i32,
    pub ytob_lf: i32,
}

impl Default for ColorCorrelationParams {
    fn default() -> Self {
        Self {
            color_factor: 84,
            base_correlation_x: 0.0,
            base_correlation_b: 1.0,
            ytox_lf: 0,
            ytob_lf: 0,
        }
    }
}

impl ColorCorrelationParams {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::similar_names,
        reason = "ytox_lf/ytob_lf mirror spec field names"
    )]
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let color_factor = match br.read(2)? {
            0 => 84,
            1 => 256,
            2 => br.read(8)? as u32 + 2,
            _ => br.read(16)? as u32 + 258,
        };
        let base_correlation_x = br.read_f32()?;
        let base_correlation_b = br.read_f32()?;
        if base_correlation_x.abs() > 4.0 || base_correlation_b.abs() > 4.0 {
            return Err(Error::InvalidValue("base color correlation"));
        }
        let ytox_lf = br.read(8)? as i32 - 128;
        let ytob_lf = br.read(8)? as i32 - 128;
        Ok(Self {
            color_factor,
            base_correlation_x,
            base_correlation_b,
            ytox_lf,
            ytob_lf,
        })
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "f32/f64 spec arithmetic on bounded sample/count operands"
    )]
    pub(crate) fn y_to_x(&self, factor: i32) -> f32 {
        self.base_correlation_x + factor as f32 / self.color_factor as f32
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "f32/f64 spec arithmetic on bounded sample/count operands"
    )]
    pub(crate) fn y_to_b(&self, factor: i32) -> f32 {
        self.base_correlation_b + factor as f32 / self.color_factor as f32
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LfGlobalParams {
    pub quant_params: QuantizerParams,
    pub block_context_map: BlockContextMap,
    pub color_correlation: ColorCorrelationParams,
}

impl LfGlobalParams {
    pub(crate) fn read(br: &mut BitReader<'_>, lz77_window: &mut Vec<u32>) -> Result<Self> {
        let quant_params = QuantizerParams::read(br)?;
        let block_context_map = BlockContextMap::read(br, lz77_window)?;
        let color_correlation = ColorCorrelationParams::read(br)?;
        Ok(Self {
            quant_params,
            block_context_map,
            color_correlation,
        })
    }
}

// ---------------------------------------------------------------------------
// Quantization weight encodings
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct DctQuantWeightParams {
    pub params: [[f32; 17]; 3],
    pub num_bands: usize,
}

impl DctQuantWeightParams {
    pub(crate) fn from_rows<const N: usize>(rows: [[f32; N]; 3]) -> Self {
        let mut params = [[0.0f32; 17]; 3];
        for (dst, src) in params.iter_mut().zip(rows.iter()) {
            dst[..N].copy_from_slice(src);
        }
        Self {
            params,
            num_bands: N,
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    fn decode(br: &mut BitReader<'_>) -> Result<Self> {
        const ALMOST_ZERO: f32 = 1e-8;
        let num_bands = br.read(4)? as usize + 1;
        let mut params = [[0.0f32; 17]; 3];
        for row in &mut params {
            for item in row.iter_mut().take(num_bands) {
                *item = br.read_f32()?;
            }
            if row[0] < ALMOST_ZERO {
                return Err(Error::InvalidValue("HF quant factor"));
            }
            row[0] *= 64.0;
        }
        Ok(Self { params, num_bands })
    }
}

#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "variant payloads mirror spec quantisation encodings; the enum is built once per frame"
)]
pub(crate) enum QuantEncoding {
    Library,
    Identity {
        xyb_weights: [[f32; 3]; 3],
    },
    Dct2 {
        xyb_weights: [[f32; 6]; 3],
    },
    Dct4 {
        params: DctQuantWeightParams,
        xyb_mul: [[f32; 2]; 3],
    },
    Dct4x8 {
        params: DctQuantWeightParams,
        xyb_mul: [f32; 3],
    },
    Afv {
        params4x8: DctQuantWeightParams,
        params4x4: DctQuantWeightParams,
        weights: [[f32; 9]; 3],
    },
    Dct {
        params: DctQuantWeightParams,
    },
    Raw {
        qtable: Box<[i32]>,
        qtable_den: f32,
    },
}

const ALMOST_ZERO: f32 = 1e-8;

pub(crate) const NUM_QUANT_TABLES: usize = 17;
pub(crate) const REQUIRED_SIZE_X: [usize; 17] =
    [1, 1, 1, 1, 2, 4, 1, 1, 2, 1, 1, 8, 4, 16, 8, 32, 16];
pub(crate) const REQUIRED_SIZE_Y: [usize; 17] =
    [1, 1, 1, 1, 2, 4, 2, 4, 4, 1, 1, 8, 8, 16, 16, 32, 32];

fn quant_table_for(t: HfTransformType) -> usize {
    match t {
        HfTransformType::Dct => 0,
        HfTransformType::Identity => 1,
        HfTransformType::Dct2x2 => 2,
        HfTransformType::Dct4x4 => 3,
        HfTransformType::Dct16x16 => 4,
        HfTransformType::Dct32x32 => 5,
        HfTransformType::Dct16x8 | HfTransformType::Dct8x16 => 6,
        HfTransformType::Dct32x8 | HfTransformType::Dct8x32 => 7,
        HfTransformType::Dct32x16 | HfTransformType::Dct16x32 => 8,
        HfTransformType::Dct4x8 | HfTransformType::Dct8x4 => 9,
        HfTransformType::Afv0
        | HfTransformType::Afv1
        | HfTransformType::Afv2
        | HfTransformType::Afv3 => 10,
        HfTransformType::Dct64x64 => 11,
        HfTransformType::Dct64x32 | HfTransformType::Dct32x64 => 12,
        HfTransformType::Dct128x128 => 13,
        HfTransformType::Dct128x64 | HfTransformType::Dct64x128 => 14,
        HfTransformType::Dct256x256 => 15,
        HfTransformType::Dct256x128 | HfTransformType::Dct128x256 => 16,
    }
}

fn read_f32_checked(br: &mut BitReader<'_>, scale64: bool) -> Result<f32> {
    let mut v = br.read_f32()?;
    if v.abs() < ALMOST_ZERO {
        return Err(Error::InvalidValue("HF quant factor"));
    }
    if scale64 {
        v *= 64.0;
    }
    Ok(v)
}

impl QuantEncoding {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    fn decode(
        required_blocks_x: usize,
        required_blocks_y: usize,
        index: usize,
        header: &FrameHeader,
        global_tree: Option<&Tree>,
        br: &mut BitReader<'_>,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        let required_size = required_blocks_x * required_blocks_y;
        let mode = br.read(3)? as u8;
        match mode {
            0 => Ok(QuantEncoding::Library),
            1 => {
                if required_size != 1 {
                    return Err(Error::InvalidValue("quant encoding mode"));
                }
                let mut xyb_weights = [[0.0f32; 3]; 3];
                for row in &mut xyb_weights {
                    for item in row {
                        *item = read_f32_checked(br, true)?;
                    }
                }
                Ok(QuantEncoding::Identity { xyb_weights })
            }
            2 => {
                if required_size != 1 {
                    return Err(Error::InvalidValue("quant encoding mode"));
                }
                let mut xyb_weights = [[0.0f32; 6]; 3];
                for row in &mut xyb_weights {
                    for item in row {
                        *item = read_f32_checked(br, true)?;
                    }
                }
                Ok(QuantEncoding::Dct2 { xyb_weights })
            }
            3 => {
                if required_size != 1 {
                    return Err(Error::InvalidValue("quant encoding mode"));
                }
                let mut xyb_mul = [[0.0f32; 2]; 3];
                for row in &mut xyb_mul {
                    for item in row {
                        *item = read_f32_checked(br, false)?;
                    }
                }
                let params = DctQuantWeightParams::decode(br)?;
                Ok(QuantEncoding::Dct4 { params, xyb_mul })
            }
            4 => {
                if required_size != 1 {
                    return Err(Error::InvalidValue("quant encoding mode"));
                }
                let mut xyb_mul = [0.0f32; 3];
                for item in &mut xyb_mul {
                    *item = read_f32_checked(br, false)?;
                }
                let params = DctQuantWeightParams::decode(br)?;
                Ok(QuantEncoding::Dct4x8 { params, xyb_mul })
            }
            5 => {
                if required_size != 1 {
                    return Err(Error::InvalidValue("quant encoding mode"));
                }
                let mut weights = [[0.0f32; 9]; 3];
                for row in &mut weights {
                    for item in &mut *row {
                        *item = br.read_f32()?;
                    }
                    for item in &mut row[..6] {
                        *item *= 64.0;
                    }
                }
                let params4x8 = DctQuantWeightParams::decode(br)?;
                let params4x4 = DctQuantWeightParams::decode(br)?;
                Ok(QuantEncoding::Afv {
                    params4x8,
                    params4x4,
                    weights,
                })
            }
            6 => {
                let params = DctQuantWeightParams::decode(br)?;
                Ok(QuantEncoding::Dct { params })
            }
            7 => {
                let qtable_den = br.read_f32()?;
                if qtable_den < ALMOST_ZERO {
                    return Err(Error::InvalidValue("raw quant table denominator"));
                }
                let qtable = decode_quant_table(
                    index,
                    header,
                    (required_blocks_x * 8, required_blocks_y * 8),
                    global_tree,
                    br,
                    lz77_window,
                )?;
                Ok(QuantEncoding::Raw {
                    qtable: qtable.into_boxed_slice(),
                    qtable_den,
                })
            }
            _ => Err(Error::InvalidValue("quant encoding mode")),
        }
    }
}

fn decode_quant_table(
    index: usize,
    header: &FrameHeader,
    required: (usize, usize),
    global_tree: Option<&Tree>,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<Vec<i32>> {
    let (req_x, req_y) = required;
    let mut buffers: Vec<Channel> = Vec::new();
    for _ in 0..3 {
        buffers.push(Channel::new(ChannelInfo {
            size: (req_x, req_y),
            shift: None,
            bit_depth: crate::headers::BitDepth {
                floating_point: false,
                bits_per_sample: 8,
                exponent_bits: 0,
            },
            output_idx: None,
            followed_by_palette: false,
        })?);
    }
    let targets: Vec<(usize, (usize, usize, usize, usize))> =
        (0..3).map(|i| (i, (0, 0, req_x, req_y))).collect();
    let stream_id = 1 + header.num_lf_groups() * 3 + index;
    decode_substream(
        &mut buffers,
        &targets,
        None,
        global_tree,
        br,
        stream_id,
        lz77_window,
    )?;
    let mut qtable = Vec::new();
    qtable
        .try_reserve_exact(3 * req_x * req_y)
        .map_err(|_| Error::SizeOverflow)?;
    for chan in &buffers {
        for &entry in &chan.data {
            if entry <= 0 {
                return Err(Error::InvalidValue("raw quant table entry"));
            }
            qtable.push(entry);
        }
    }
    Ok(qtable)
}

fn quant_mult(v: f32) -> f32 {
    if v > 0.0 { 1.0 + v } else { 1.0 / (1.0 - v) }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn interpolate_vec(scaled_pos: f32, array: &[f32]) -> f32 {
    let idxf = scaled_pos.floor();
    let frac = scaled_pos - idxf;
    let idx = idxf as usize;
    let a = array[idx];
    let b = array[idx + 1];
    (b / a).powf(frac) * a
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); float casts are spec arithmetic on bounded samples/counts"
)]
fn interpolate(pos: f32, max: f32, array: &[f32]) -> f32 {
    let scaled_pos = pos * (array.len() - 1) as f32 / max;
    let idx = scaled_pos as usize;
    let a = array[idx];
    let b = array[idx + 1];
    a * (b / a).powf(scaled_pos - idx as f32)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
fn get_quant_weights(
    rows: usize,
    cols: usize,
    distance_bands: &DctQuantWeightParams,
    out: &mut [f32],
) -> Result<()> {
    for c in 0..3 {
        let mut bands = [0.0f32; 17];
        bands[0] = distance_bands.params[c][0];
        if bands[0] < ALMOST_ZERO {
            return Err(Error::InvalidValue("distance band"));
        }
        for i in 1..distance_bands.num_bands {
            bands[i] = bands[i - 1] * quant_mult(distance_bands.params[c][i]);
            if bands[i] < ALMOST_ZERO {
                return Err(Error::InvalidValue("distance band"));
            }
        }
        if distance_bands.num_bands == 1 {
            // Constant weight.
            for y in 0..rows {
                for x in 0..cols {
                    out[c * rows * cols + y * cols + x] = bands[0];
                }
            }
            continue;
        }
        let scale = (distance_bands.num_bands - 1) as f32 / (core::f32::consts::SQRT_2 + 1e-6);
        let rcpcol = scale / (cols - 1) as f32;
        let rcprow = scale / (rows - 1) as f32;
        for y in 0..rows {
            let dy = y as f32 * rcprow;
            let dy2 = dy * dy;
            for x in 0..cols {
                let dx = x as f32 * rcpcol;
                let scaled_distance = (dx * dx + dy2).sqrt();
                out[c * cols * rows + y * cols + x] = interpolate_vec(scaled_distance, &bands);
            }
        }
    }
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
pub(crate) fn compute_quant_table(encoding: &QuantEncoding, table_idx: usize) -> Result<Vec<f32>> {
    let wrows = 8 * REQUIRED_SIZE_X[table_idx];
    let wcols = 8 * REQUIRED_SIZE_Y[table_idx];
    let num = wrows * wcols;
    let mut weights = vec![0.0f32; 3 * num];
    match encoding {
        QuantEncoding::Library => {
            return Err(Error::InvalidValue("library quant encoding unresolved"));
        }
        QuantEncoding::Identity { xyb_weights } => {
            for c in 0..3 {
                for i in 0..64 {
                    weights[64 * c + i] = xyb_weights[c][0];
                }
                weights[64 * c + 1] = xyb_weights[c][1];
                weights[64 * c + 8] = xyb_weights[c][1];
                weights[64 * c + 9] = xyb_weights[c][2];
            }
        }
        QuantEncoding::Dct2 { xyb_weights } => {
            for (c, xyb_weight) in xyb_weights.iter().enumerate() {
                let start = c * 64;
                weights[start] = 2989.0;
                weights[start + 1] = xyb_weight[0];
                weights[start + 8] = xyb_weight[0];
                weights[start + 9] = xyb_weight[1];
                for y in 0..2 {
                    for x in 0..2 {
                        weights[start + y * 8 + x + 2] = xyb_weight[2];
                        weights[start + (y + 2) * 8 + x] = xyb_weight[2];
                    }
                }
                for y in 0..2 {
                    for x in 0..2 {
                        weights[start + (y + 2) * 8 + x + 2] = xyb_weight[3];
                    }
                }
                for y in 0..4 {
                    for x in 0..4 {
                        weights[start + y * 8 + x + 4] = xyb_weight[4];
                        weights[start + (y + 4) * 8 + x] = xyb_weight[4];
                    }
                }
                for y in 0..4 {
                    for x in 0..4 {
                        weights[start + (y + 4) * 8 + x + 4] = xyb_weight[5];
                    }
                }
            }
        }
        QuantEncoding::Dct4 { params, xyb_mul } => {
            let mut weights4x4 = vec![0.0f32; 3 * 16];
            get_quant_weights(4, 4, params, &mut weights4x4)?;
            for c in 0..3 {
                for y in 0..8 {
                    for x in 0..8 {
                        weights[c * num + y * 8 + x] = weights4x4[c * 16 + (y / 2) * 4 + x / 2];
                    }
                }
                weights[c * num + 1] /= xyb_mul[c][0];
                weights[c * num + 8] /= xyb_mul[c][0];
                weights[c * num + 9] /= xyb_mul[c][1];
            }
        }
        QuantEncoding::Dct4x8 { params, xyb_mul } => {
            let mut weights4x8 = vec![0.0f32; 3 * 32];
            get_quant_weights(4, 8, params, &mut weights4x8)?;
            for c in 0..3 {
                for y in 0..8 {
                    for x in 0..8 {
                        weights[c * num + y * 8 + x] = weights4x8[c * 32 + (y / 2) * 8 + x];
                    }
                }
                weights[c * num + 8] /= xyb_mul[c];
            }
        }
        QuantEncoding::Dct { params } => {
            get_quant_weights(wrows, wcols, params, &mut weights)?;
        }
        QuantEncoding::Raw { qtable, qtable_den } => {
            if qtable.len() != 3 * num {
                return Err(Error::InvalidValue("raw quant table size"));
            }
            for i in 0..3 * num {
                weights[i] = 1.0 / (qtable_den * qtable[i] as f32);
            }
            // Raw tables are already reciprocals; skip the final inversion.
            return Ok(weights);
        }
        QuantEncoding::Afv {
            params4x8,
            params4x4,
            weights: afv_weights,
        } => {
            compute_afv_table(params4x8, params4x4, afv_weights, &mut weights, num)?;
        }
    }
    for weight in &mut weights {
        if !(ALMOST_ZERO..=(1.0 / ALMOST_ZERO)).contains(weight) {
            return Err(Error::InvalidValue("quantization table weight"));
        }
        *weight = 1.0 / *weight;
    }
    Ok(weights)
}

fn compute_afv_table(
    params4x8: &DctQuantWeightParams,
    params4x4: &DctQuantWeightParams,
    afv_weights: &[[f32; 9]; 3],
    weights: &mut [f32],
    num: usize,
) -> Result<()> {
    #[allow(
        clippy::excessive_precision,
        reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
    )]
    const FREQS: [f32; 16] = [
        2989.0,
        2989.0,
        0.851_777_889_032_429_6,
        5.377_784_365_068_04,
        2989.0,
        2989.0,
        4.734_747_904_497_923,
        5.449_245_381_693_219,
        1.659_827_026_747_933_1,
        4.0,
        7.275_749_096_817_861,
        10.423_227_632_456_525,
        2.662_932_286_148_962,
        7.630_657_783_650_829,
        8.962_388_608_184_032,
        12.971_662_025_702_35,
    ];
    #[allow(
        clippy::excessive_precision,
        reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
    )]
    const LO: f32 = 0.851_777_889_032_429_6;
    #[allow(
        clippy::excessive_precision,
        reason = "spec-mandated constants (ISO/IEC 18181-1) transcribed verbatim; f32 rounding is defined by the literal type"
    )]
    const HI: f32 = 12.971_662_025_702_35_f32 - LO + 1e-6f32;
    let mut weights4x8 = vec![0.0f32; 3 * 32];
    get_quant_weights(4, 8, params4x8, &mut weights4x8)?;
    let mut weights4x4 = vec![0.0f32; 3 * 16];
    get_quant_weights(4, 4, params4x4, &mut weights4x4)?;
    for c in 0..3 {
        let mut bands = [0.0f32; 4];
        bands[0] = afv_weights[c][5];
        if bands[0] < ALMOST_ZERO {
            return Err(Error::InvalidValue("AFV band"));
        }
        for i in 1..4 {
            bands[i] = bands[i - 1] * quant_mult(afv_weights[c][i + 5]);
            if bands[i] < ALMOST_ZERO {
                return Err(Error::InvalidValue("AFV band"));
            }
        }
        let start = c * 64;
        weights[start] = 1.0;
        weights[start + 8] = afv_weights[c][0];
        weights[start + 1] = afv_weights[c][1];
        weights[start + 16] = afv_weights[c][2];
        weights[start + 2] = afv_weights[c][3];
        weights[start + 18] = afv_weights[c][4];
        for y in 0..4 {
            for x in 0..4 {
                if x < 2 && y < 2 {
                    continue;
                }
                let val = interpolate(FREQS[y * 4 + x] - LO, HI, &bands);
                weights[start + (2 * y) * 8 + 2 * x] = val;
            }
        }
        for y in 0..4 {
            for x in 0..8 {
                if x == 0 && y == 0 {
                    continue;
                }
                weights[c * num + (2 * y + 1) * 8 + x] = weights4x8[c * 32 + y * 8 + x];
            }
        }
        for y in 0..4 {
            for x in 0..4 {
                if x == 0 && y == 0 {
                    continue;
                }
                weights[c * num + (2 * y) * 8 + 2 * x + 1] = weights4x4[c * 16 + y * 4 + x];
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct DequantMatrices {
    tables: Vec<Vec<f32>>,
}

impl DequantMatrices {
    pub(crate) fn decode(
        br: &mut BitReader<'_>,
        header: &FrameHeader,
        global_tree: Option<&Tree>,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        let all_default = bool_(br)?;
        let mut tables: Vec<Vec<f32>> = Vec::with_capacity(NUM_QUANT_TABLES);
        for i in 0..NUM_QUANT_TABLES {
            let encoding = if all_default {
                QuantEncoding::Library
            } else {
                QuantEncoding::decode(
                    REQUIRED_SIZE_X[i],
                    REQUIRED_SIZE_Y[i],
                    i,
                    header,
                    global_tree,
                    br,
                    lz77_window,
                )?
            };
            let encoding = match encoding {
                QuantEncoding::Library => library_encoding(i),
                other => other,
            };
            tables.push(compute_quant_table(&encoding, i)?);
        }
        Ok(Self { tables })
    }

    pub(crate) fn matrix(&self, t: HfTransformType, c: usize) -> &[f32] {
        let idx = quant_table_for(t);
        let num = REQUIRED_SIZE_X[idx] * REQUIRED_SIZE_Y[idx] * 64;
        &self.tables[idx][c * num..(c + 1) * num]
    }
}

// ---------------------------------------------------------------------------
// HF global state
// ---------------------------------------------------------------------------

pub(crate) struct PassState {
    pub coeff_orders: Vec<Vec<u32>>,
    pub histograms: Histograms,
}

pub(crate) struct HfGlobalState {
    pub num_histograms: u32,
    pub passes: Vec<PassState>,
    pub dequant: DequantMatrices,
}

fn ceil_log2_u32(x: u32) -> usize {
    if x <= 1 {
        0
    } else {
        (32 - (x - 1).leading_zeros()) as usize
    }
}

fn decode_coeff_orders(
    used_orders: u32,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<Vec<Vec<u32>>> {
    let mut permutations: Vec<Vec<u32>> = (0..3 * NUM_ORDERS)
        .map(|o| natural_coeff_order(o / 3))
        .collect();
    if used_orders == 0 {
        return Ok(permutations);
    }
    let histograms = Histograms::decode(8, br, true, lz77_window)?;
    let mut reader = SymbolReader::new(&histograms, br, None, lz77_window)?;
    for (ord, transform_type) in TRANSFORM_TYPE_LUT.iter().enumerate() {
        if used_orders & (1u32 << ord) == 0 {
            continue;
        }
        let num_blocks = covered_blocks_x(*transform_type) * covered_blocks_y(*transform_type);
        for c in 0..3 {
            let size = num_blocks * 64;
            let perm =
                crate::frame::decode_permutation(size, num_blocks, br, &histograms, &mut reader)?;
            // Compose: final[i] = natural[perm[i]].
            let index = 3 * ord + c;
            let natural = &permutations[index];
            let composed: Vec<u32> = perm.iter().map(|&p| natural[p as usize]).collect();
            permutations[index] = composed;
        }
    }
    reader.reclaim_window(lz77_window);
    reader.check_final_state(&histograms)?;
    Ok(permutations)
}

impl HfGlobalState {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(
        br: &mut BitReader<'_>,
        header: &FrameHeader,
        lf_global: &LfGlobalParams,
        global_tree: Option<&Tree>,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        let dequant = DequantMatrices::decode(br, header, global_tree, lz77_window)?;
        let num_histo_bits = crate::entropy::ceil_log2_usize(header.num_groups());
        let num_histograms = (br.read(num_histo_bits)? + 1) as u32;
        let mut passes: Vec<PassState> = Vec::new();
        for _ in 0..header.passes.num_passes {
            let used_orders = match br.read(2)? {
                0 => 0x5f,
                1 => 0x13,
                2 => 0,
                _ => br.read(NUM_ORDERS)? as u32,
            };
            let coeff_orders = decode_coeff_orders(used_orders, br, lz77_window)?;
            let num_contexts =
                num_histograms as usize * lf_global.block_context_map.num_ac_contexts();
            let mut histograms = Histograms::decode(num_contexts, br, true, lz77_window)?;
            // Pad the context map to avoid out-of-bounds in group decoding.
            let padding = ZERO_DENSITY_CONTEXT_LIMIT - ZERO_DENSITY_CONTEXT_COUNT;
            histograms.resize_context_map(num_contexts + padding);
            passes.push(PassState {
                coeff_orders,
                histograms,
            });
        }
        Ok(Self {
            num_histograms,
            passes,
            dequant,
        })
    }
}

// ---------------------------------------------------------------------------
// HF metadata (per LF group)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct HfMetadata {
    pub ytox: Vec<i8>,
    pub ytob: Vec<i8>,
    pub raw_quant: Vec<i32>,
    pub transform_map: Vec<u8>,
    pub epf_map: Vec<u8>,
    pub quant_lf: Vec<u8>,
}

impl HfMetadata {
    pub(crate) fn new(blocks_w: usize, blocks_h: usize) -> Self {
        let cmap_w = blocks_w.div_ceil(8);
        let cmap_h = blocks_h.div_ceil(8);
        Self {
            ytox: vec![0; cmap_w * cmap_h],
            ytob: vec![0; cmap_w * cmap_h],
            raw_quant: vec![0; blocks_w * blocks_h],
            transform_map: vec![27; blocks_w * blocks_h],
            epf_map: vec![0; blocks_w * blocks_h],
            quant_lf: vec![0; blocks_w * blocks_h],
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
#[allow(clippy::similar_names, reason = "gx/gy mirror spec block coordinates")]
pub(crate) fn decode_hf_metadata(
    group: usize,
    header: &FrameHeader,
    hf_meta: &mut HfMetadata,
    blocks_w: usize,
    global_tree: Option<&Tree>,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<()> {
    let (r_origin, r_size) = lf_group_rect(header, group);
    let upper_bound = r_size.0 * r_size.1;
    let count_num_bits = if upper_bound <= 1 {
        0
    } else {
        crate::entropy::ceil_log2_usize(upper_bound)
    };
    let count = bits(br, count_num_bits)? as usize + 1;
    let cr_size = (r_size.0.div_ceil(8), r_size.1.div_ceil(8));
    let depth8 = crate::headers::BitDepth {
        floating_point: false,
        bits_per_sample: 8,
        exponent_bits: 0,
    };
    let mut buffers: Vec<Channel> = Vec::new();
    for &(size, shift) in &[
        (cr_size, Some((3usize, 3usize))),
        (cr_size, Some((3usize, 3usize))),
        ((count, 2usize), None),
        (r_size, None),
    ] {
        buffers.push(Channel::new(ChannelInfo {
            size,
            shift,
            bit_depth: depth8,
            output_idx: None,
            followed_by_palette: false,
        })?);
    }
    let targets: Vec<(usize, (usize, usize, usize, usize))> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| (i, (0, 0, b.info.size.0, b.info.size.1)))
        .collect();
    let stream_id = 1 + header.num_lf_groups() * 2 + group;
    decode_substream(
        &mut buffers,
        &targets,
        None,
        global_tree,
        br,
        stream_id,
        lz77_window,
    )?;

    let cmap_w = blocks_w.div_ceil(8);
    let (ox, oy) = (r_origin.0 / 8, r_origin.1 / 8);
    let ytox_in = &buffers[0].data;
    let ytob_in = &buffers[1].data;
    for y in 0..cr_size.1 {
        for x in 0..cr_size.0 {
            hf_meta.ytox[(oy + y) * cmap_w + ox + x] =
                ytox_in[y * cr_size.0 + x].clamp(-128, 127) as i8;
            hf_meta.ytob[(oy + y) * cmap_w + ox + x] =
                ytob_in[y * cr_size.0 + x].clamp(-128, 127) as i8;
        }
    }
    let transform_data = &buffers[2].data;
    let epf_data = &buffers[3].data;
    let mut num = 0usize;
    for y in 0..r_size.1 {
        for x in 0..r_size.0 {
            let epf_val = epf_data[y * r_size.0 + x];
            if !(0..8).contains(&epf_val) {
                return Err(Error::InvalidValue("EPF map value"));
            }
            let gx = r_origin.0 + x;
            let gy = r_origin.1 + y;
            hf_meta.epf_map[gy * blocks_w + gx] = epf_val as u8;
            if hf_meta.transform_map[gy * blocks_w + gx] != 27 {
                continue;
            }
            if num >= count {
                return Err(Error::InvalidValue("HF transform map overflow"));
            }
            let raw_transform = transform_data[num];
            let raw_quant = 1 + transform_data[count + num].clamp(0, 255);
            let transform_type = crate::transforms::TRANSFORM_LUT
                .get(raw_transform as usize)
                .copied()
                .ok_or(Error::InvalidValue("HF transform id"))?;
            let cx = covered_blocks_x(transform_type) as usize;
            let cy = covered_blocks_y(transform_type) as usize;
            if (cx > 1 || cy > 1) && !header_is444(header) {
                return Err(Error::InvalidValue("HF block size with subsampling"));
            }
            let next_group = (((x / 32) + 1) * 32, ((y / 32) + 1) * 32);
            if x + cx > r_size.0.min(next_group.0) || y + cy > r_size.1.min(next_group.1) {
                return Err(Error::InvalidValue("HF block out of bounds"));
            }
            num += 1;
            for iy in 0..cy {
                for ix in 0..cx {
                    if hf_meta.transform_map[(gy + iy) * blocks_w + gx + ix] != 27 {
                        return Err(Error::InvalidValue("HF transform map overlap"));
                    }
                }
            }
            for iy in 0..cy {
                for ix in 0..cx {
                    let first = iy == 0 && ix == 0;
                    hf_meta.transform_map[(gy + iy) * blocks_w + gx + ix] =
                        (raw_transform as u8) | if first { 128 } else { 0 };
                    hf_meta.raw_quant[(gy + iy) * blocks_w + gx + ix] = raw_quant;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn header_is444(header: &FrameHeader) -> bool {
    header.hshift(0) == 0
        && header.vshift(0) == 0
        && header.hshift(1) == 0
        && header.vshift(1) == 0
        && header.hshift(2) == 0
        && header.vshift(2) == 0
}

pub(crate) fn lf_group_rect(
    header: &FrameHeader,
    group: usize,
) -> ((usize, usize), (usize, usize)) {
    let (lf_dims_x, _) = header.size_lf_groups();
    let block_dims = header.size_blocks();
    let gx = group % lf_dims_x.max(1);
    let gy = group / lf_dims_x.max(1);
    let origin = (gx * header.group_dim(), gy * header.group_dim());
    let size = (
        block_dims
            .0
            .saturating_sub(origin.0)
            .min(header.group_dim()),
        block_dims
            .1
            .saturating_sub(origin.1)
            .min(header.group_dim()),
    );
    (origin, size)
}

pub(crate) fn block_group_rect(
    header: &FrameHeader,
    group: usize,
) -> ((usize, usize), (usize, usize)) {
    let (group_dims_x, _) = header.size_groups();
    let block_dims = header.size_blocks();
    let gdib = header.group_dim() >> 3;
    let gx = group % group_dims_x.max(1);
    let gy = group / group_dims_x.max(1);
    let origin = (gx * gdib, gy * gdib);
    let size = (
        block_dims.0.saturating_sub(origin.0).min(gdib),
        block_dims.1.saturating_sub(origin.1).min(gdib),
    );
    (origin, size)
}

// ---------------------------------------------------------------------------
// LF (DC) group decoding
// ---------------------------------------------------------------------------

pub(crate) struct LfImage {
    /// Per-channel LF float images [X, Y, B], subsampled dims.
    pub channels: [Vec<f32>; 3],
    pub dims: [(usize, usize); 3],
}

impl LfImage {
    pub(crate) fn new(header: &FrameHeader) -> Self {
        let blocks = header.size_blocks();
        let mut dims = [(0usize, 0usize); 3];
        let mut channels: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for c in 0..3 {
            dims[c] = (blocks.0 >> header.hshift(c), blocks.1 >> header.vshift(c));
            channels[c] = vec![0.0f32; dims[c].0 * dims[c].1];
        }
        Self { channels, dims }
    }

    pub(crate) fn at(&self, c: usize, x: usize, y: usize) -> f32 {
        self.channels[c][y * self.dims[c].0 + x]
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); float casts are spec arithmetic on bounded samples/counts"
)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "spec-mirroring structure (see lint-specific notes in code)"
)]
pub(crate) fn decode_vardct_lf_group(
    group: usize,
    header: &FrameHeader,
    lf_params: &LfGlobalParams,
    quant_factors: [f32; 3],
    global_tree: Option<&Tree>,
    lf_image: &mut LfImage,
    quant_lf_map: &mut [u8],
    blocks_w: usize,
    br: &mut BitReader<'_>,
    lz77_window: &mut Vec<u32>,
) -> Result<()> {
    let extra_precision = br.read(2)?;
    let mul = 1.0f32 / (1u32 << extra_precision) as f32;
    let (r_origin, r_size) = lf_group_rect(header, group);
    // DC buffers in coded order [Y, X, B] (channel indices 1, 0, 2).
    let order = [1usize, 0, 2];
    let mut buffers: Vec<Channel> = Vec::new();
    for &c in &order {
        let size = (r_size.0 >> header.hshift(c), r_size.1 >> header.vshift(c));
        buffers.push(Channel::new(ChannelInfo {
            size,
            shift: Some((header.hshift(c), header.vshift(c))),
            bit_depth: crate::headers::BitDepth::default(),
            output_idx: None,
            followed_by_palette: false,
        })?);
    }
    let targets: Vec<(usize, (usize, usize, usize, usize))> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| (i, (0, 0, b.info.size.0, b.info.size.1)))
        .collect();
    let stream_id = 1 + group;
    decode_substream(
        &mut buffers,
        &targets,
        None,
        global_tree,
        br,
        stream_id,
        lz77_window,
    )?;

    // Dequantize LF.
    let inv_quant_lf = lf_params.quant_params.inv_quant_lf();
    let lf_factors = [
        quant_factors[0] * inv_quant_lf,
        quant_factors[1] * inv_quant_lf,
        quant_factors[2] * inv_quant_lf,
    ];
    // buffers[0]=Y(channel1), buffers[1]=X(channel0), buffers[2]=B(channel2)
    let ccp = &lf_params.color_correlation;
    if header_is444(header) {
        let fac_x = lf_factors[0] * mul;
        let fac_y = lf_factors[1] * mul;
        let fac_b = lf_factors[2] * mul;
        let cfl_x = ccp.y_to_x(ccp.ytox_lf);
        let cfl_b = ccp.y_to_b(ccp.ytob_lf);
        for y in 0..r_size.1 {
            let gy = r_origin.1 + y;
            for x in 0..r_size.0 {
                let gx = r_origin.0 + x;
                let in_x = buffers[1].data[y * r_size.0 + x] as f32 * fac_x;
                let in_y = buffers[0].data[y * r_size.0 + x] as f32 * fac_y;
                let in_b = buffers[2].data[y * r_size.0 + x] as f32 * fac_b;
                lf_image.channels[1][gy * lf_image.dims[1].0 + gx] = in_y;
                lf_image.channels[0][gy * lf_image.dims[0].0 + gx] = in_y * cfl_x + in_x;
                lf_image.channels[2][gy * lf_image.dims[2].0 + gx] = in_y * cfl_b + in_b;
            }
        }
    } else {
        for (bi, &c) in order.iter().enumerate() {
            let fac = lf_factors[c] * mul;
            let dims = lf_image.dims[c];
            let (w, h) = buffers[bi].info.size;
            for y in 0..h {
                let gy = (r_origin.1 >> header.vshift(c)) + y;
                for x in 0..w {
                    let gx = (r_origin.0 >> header.hshift(c)) + x;
                    lf_image.channels[c][gy * dims.0 + gx] =
                        buffers[bi].data[y * w + x] as f32 * fac;
                }
            }
        }
    }
    // quant_lf context buckets.
    let bctx = &lf_params.block_context_map;
    if bctx.num_lf_contexts <= 1 {
        for y in 0..r_size.1 {
            let gy = r_origin.1 + y;
            quant_lf_map[gy * blocks_w + r_origin.0..gy * blocks_w + r_origin.0 + r_size.0].fill(0);
        }
    } else {
        for y in 0..r_size.1 {
            let gy = r_origin.1 + y;
            for x in 0..r_size.0 {
                let gx = r_origin.0 + x;
                let qx = buffers[1].data
                    [(y >> header.vshift(0)) * buffers[1].info.size.0 + (x >> header.hshift(0))];
                let qy = buffers[0].data
                    [(y >> header.vshift(1)) * buffers[0].info.size.0 + (x >> header.hshift(1))];
                let qb = buffers[2].data
                    [(y >> header.vshift(2)) * buffers[2].info.size.0 + (x >> header.hshift(2))];
                let bucket_x = bctx.lf_thresholds[0].iter().filter(|&&t| qx > t).count();
                let bucket_y = bctx.lf_thresholds[1].iter().filter(|&&t| qy > t).count();
                let bucket_b = bctx.lf_thresholds[2].iter().filter(|&&t| qb > t).count();
                let mut bucket = bucket_x;
                bucket *= bctx.lf_thresholds[2].len() + 1;
                bucket += bucket_b;
                bucket *= bctx.lf_thresholds[1].len() + 1;
                bucket += bucket_y;
                quant_lf_map[gy * blocks_w + gx] = bucket as u8;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// HF group decoding
// ---------------------------------------------------------------------------

fn predict_num_nonzeros(nzeros_row: &[u8; 32], bx: usize, by: usize) -> usize {
    if bx == 0 {
        if by == 0 { 32 } else { nzeros_row[0] as usize }
    } else if by == 0 {
        nzeros_row[bx - 1] as usize
    } else {
        (nzeros_row[bx] as usize + nzeros_row[bx - 1] as usize).div_ceil(2)
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
fn adjust_quant_bias(quant: i32, bias_c: f32, bias_num: f32) -> f32 {
    let q = quant as f32;
    if quant.abs() > 2 {
        q - bias_num / q
    } else {
        q * bias_c
    }
}

/// Decodes one HF group (all passes) into `XYB` float pixels at coded size.
/// `pixels[c]` has dims `(blocks_w>>hshift)*8 x (blocks_h>>vshift)*8` and is
/// indexed in subsampled block coordinates scaled by 8.
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); float casts are spec arithmetic on bounded samples/counts"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
pub(crate) fn decode_hf_group(
    group: usize,
    header: &FrameHeader,
    lf_params: &LfGlobalParams,
    hf_global: &HfGlobalState,
    hf_meta: &HfMetadata,
    lf_image: &LfImage,
    quant_biases: [f32; 4],
    pixels: &mut [Vec<f32>; 3],
    pixel_dims: [(usize, usize); 3],
    blocks_w: usize,
    pass_readers: &mut [BitReader<'_>],
    lz77_window: &mut Vec<u32>,
) -> Result<()> {
    struct PassInfo<'x> {
        histogram_index: usize,
        reader: SymbolReader,
        shift: u32,
        num_nzeros: [[u8; 32]; 3],
        _marker: std::marker::PhantomData<&'x ()>,
    }
    let x_dm_multiplier = (1.0f32 / 1.25).powf(header.x_qm_scale as f32 - 2.0);
    let b_dm_multiplier = (1.0f32 / 1.25).powf(header.b_qm_scale as f32 - 2.0);
    let inv_global_scale = lf_params.quant_params.inv_global_scale();
    let (bg_origin, bg_size) = block_group_rect(header, group);
    let num_histo_bits = ceil_log2_u32(hf_global.num_histograms);
    let num_passes = header.passes.num_passes as usize;

    let mut pass_infos: Vec<PassInfo<'_>> = Vec::new();
    for (pass, br) in pass_readers.iter_mut().enumerate().take(num_passes) {
        let histogram_index = bits(br, num_histo_bits)? as usize;
        if histogram_index >= hf_global.num_histograms as usize {
            return Err(Error::InvalidValue("HF histogram index"));
        }
        let reader = SymbolReader::new(&hf_global.passes[pass].histograms, br, None, lz77_window)?;
        let shift = header.passes.shift.get(pass).copied().unwrap_or(0);
        pass_infos.push(PassInfo {
            histogram_index,
            reader,
            shift,
            num_nzeros: [[0; 32]; 3],
            _marker: std::marker::PhantomData,
        });
    }

    let bctx = &lf_params.block_context_map;
    let ccp = &lf_params.color_correlation;
    let cmap_w = blocks_w.div_ceil(8);

    for by in 0..bg_size.1 {
        let gby = bg_origin.1 + by;
        for bx in 0..bg_size.0 {
            let gbx = bg_origin.0 + bx;
            let raw_transform_id = hf_meta.transform_map[gby * blocks_w + gbx];
            let transform_id = raw_transform_id & 127;
            let is_first_block = raw_transform_id >= 128;
            if !is_first_block {
                continue;
            }
            let transform_type = crate::transforms::TRANSFORM_LUT
                .get(transform_id as usize)
                .copied()
                .ok_or(Error::InvalidValue("HF transform id"))?;
            let cx = covered_blocks_x(transform_type) as usize;
            let cy = covered_blocks_y(transform_type) as usize;
            let shape_id = block_shape_id(transform_type) as usize;
            let num_blocks = cx * cy;
            let num_coeffs = num_blocks * 64;
            let log_num_blocks = num_blocks.trailing_zeros() as usize;
            let raw_quant = hf_meta.raw_quant[gby * blocks_w + gbx] as u32;
            let quant_lf = hf_meta.quant_lf[gby * blocks_w + gbx] as usize;
            let tx = bx / 8;
            let ty = by / 8;
            let x_cc_mul = ccp.y_to_x(i32::from(
                hf_meta.ytox[(bg_origin.1 / 8 + ty) * cmap_w + bg_origin.0 / 8 + tx],
            ));
            let b_cc_mul = ccp.y_to_b(i32::from(
                hf_meta.ytob[(bg_origin.1 / 8 + ty) * cmap_w + bg_origin.0 / 8 + tx],
            ));

            let hshift = [header.hshift(0), header.hshift(1), header.hshift(2)];
            let vshift = [header.vshift(0), header.vshift(1), header.vshift(2)];
            let sbx = [bx >> hshift[0], bx >> hshift[1], bx >> hshift[2]];
            let sby = [by >> vshift[0], by >> vshift[1], by >> vshift[2]];
            let active = [
                (sbx[0] << hshift[0]) == bx && (sby[0] << vshift[0]) == by,
                (sbx[1] << hshift[1]) == bx && (sby[1] << vshift[1]) == by,
                (sbx[2] << hshift[2]) == bx && (sby[2] << vshift[2]) == by,
            ];

            let mut coeffs: [Vec<i32>; 3] = [
                vec![0; num_coeffs],
                vec![0; num_coeffs],
                vec![0; num_coeffs],
            ];
            let mut block_nonzeros = [0usize; 3];

            for (pass, pass_info) in pass_infos.iter_mut().enumerate() {
                let pass_state = &hf_global.passes[pass];
                let context_offset = pass_info.histogram_index * bctx.num_ac_contexts();
                let br = &mut pass_readers[pass];
                for &c in &[1usize, 0, 2] {
                    if !active[c] {
                        continue;
                    }
                    let predicted = predict_num_nonzeros(&pass_info.num_nzeros[c], sbx[c], sby[c]);
                    let block_context = bctx.block_context(quant_lf, raw_quant, shape_id, c);
                    let nonzero_ctx =
                        bctx.nonzero_context(predicted, block_context) + context_offset;
                    let mut nonzeros =
                        pass_info
                            .reader
                            .read_unsigned(br, &pass_state.histograms, nonzero_ctx)?
                            as usize;
                    if nonzeros + num_blocks > num_coeffs {
                        return Err(Error::InvalidValue("HF nonzero count"));
                    }
                    let val = nonzeros.div_ceil(1usize << log_num_blocks) as u8;
                    for slot in &mut pass_info.num_nzeros[c][sbx[c]..sbx[c] + cx] {
                        *slot = val;
                    }
                    if nonzeros == 0 {
                        continue;
                    }
                    block_nonzeros[c] += nonzeros;
                    let histo_offset =
                        bctx.zero_density_context_offset(block_context) + context_offset;
                    let permutation = &pass_state.coeff_orders[shape_id * 3 + c];
                    decode_coeffs_channel(
                        false,
                        cx * 8,
                        cy * 8,
                        &mut coeffs[c],
                        permutation,
                        num_blocks,
                        num_coeffs,
                        log_num_blocks,
                        histo_offset,
                        pass_info.shift,
                        &mut nonzeros,
                        &mut pass_info.reader,
                        &pass_state.histograms,
                        br,
                    )?;
                }
            }
            // Dequantize + inverse transform + add DC. The LF (DC) lookup
            // needs global subsampled block coordinates: `sbx`/`sby` are
            // group-local, so groups after the first would read DCs from
            // group 0's blocks.
            let gsx = [gbx >> hshift[0], gbx >> hshift[1], gbx >> hshift[2]];
            let gsy = [gby >> vshift[0], gby >> vshift[1], gby >> vshift[2]];
            dequant_and_transform_block(
                transform_type,
                header,
                lf_image,
                pixels,
                pixel_dims,
                &coeffs,
                block_nonzeros,
                active,
                raw_quant,
                inv_global_scale,
                x_dm_multiplier,
                b_dm_multiplier,
                x_cc_mul,
                b_cc_mul,
                quant_biases,
                hf_global,
                gbx,
                gby,
                gsx,
                gsy,
                num_blocks,
                num_coeffs,
            );
        }
    }
    for (pass, info) in pass_infos.iter().enumerate() {
        info.reader
            .check_final_state(&hf_global.passes[pass].histograms)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_coeffs_channel(
    transposed_placement: bool,
    tile_w: usize,
    tile_h: usize,
    coeffs: &mut [i32],
    permutation: &[u32],
    num_blocks: usize,
    num_coeffs: usize,
    log_num_blocks: usize,
    histo_offset: usize,
    shift: u32,
    nonzeros: &mut usize,
    reader: &mut SymbolReader,
    histograms: &Histograms,
    br: &mut BitReader<'_>,
) -> Result<()> {
    if *nonzeros == 0 {
        return Ok(());
    }
    let mut prev = usize::from(*nonzeros <= num_coeffs / 16);
    let nz_index = |nz: usize| -> usize {
        let idx = nz.div_ceil(1usize << log_num_blocks).min(63);
        COEFF_NUM_NONZERO_CONTEXT[idx]
    };
    let mut nz_ctx = histo_offset + nz_index(*nonzeros);
    for k in num_blocks..num_coeffs {
        let ctx = nz_ctx + COEFF_FREQ_CONTEXT[(k >> log_num_blocks) & 63] + prev;
        let uval = reader.read_unsigned(br, histograms, ctx)?;
        let coeff = crate::headers::unpack_signed(uval) << shift;
        if coeff == 0 {
            prev = 0;
            continue;
        }
        let perm_index = permutation[k] as usize;
        let coeff_index = if transposed_placement {
            (perm_index % tile_w) * tile_h + (perm_index / tile_w)
        } else {
            perm_index
        };
        coeffs[coeff_index] = coeffs[coeff_index].wrapping_add(coeff);
        *nonzeros -= 1;
        if *nonzeros == 0 {
            break;
        }
        prev = 1;
        nz_ctx = histo_offset + nz_index(*nonzeros);
    }
    if *nonzeros != 0 {
        return Err(Error::InvalidValue("HF coefficient residuals remain"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::cast_precision_loss,
    reason = "f32/f64 spec arithmetic on bounded sample/count operands"
)]
fn dequant_and_transform_block(
    transform_type: HfTransformType,
    header: &FrameHeader,
    lf_image: &LfImage,
    pixels: &mut [Vec<f32>; 3],
    pixel_dims: [(usize, usize); 3],
    coeffs: &[Vec<i32>; 3],
    nz: [usize; 3],
    active: [bool; 3],
    raw_quant: u32,
    inv_global_scale: f32,
    x_dm_multiplier: f32,
    b_dm_multiplier: f32,
    x_cc_mul: f32,
    b_cc_mul: f32,
    quant_biases: [f32; 4],
    hf_global: &HfGlobalState,
    bx: usize,
    by: usize,
    sbx: [usize; 3],
    sby: [usize; 3],
    num_blocks: usize,
    num_coeffs: usize,
) {
    let dc_only = [
        num_blocks == 1 && nz[0] == 0 && (nz[1] == 0 || x_cc_mul == 0.0),
        num_blocks == 1 && nz[1] == 0,
        num_blocks == 1 && nz[2] == 0 && (nz[1] == 0 || b_cc_mul == 0.0),
    ];
    let cx = covered_blocks_x(transform_type) as usize;
    let cy = covered_blocks_y(transform_type) as usize;
    let scaled_y = inv_global_scale / raw_quant.max(1) as f32;
    // Dequantized coefficient blocks per channel.
    let mut blocks: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for &c in &[1usize, 0, 2] {
        if !active[c] || dc_only[c] {
            continue;
        }
        blocks[c] = vec![0.0f32; num_coeffs];
        let matrix = hf_global.dequant.matrix(transform_type, c);
        let (scale, cc_mul) = match c {
            0 => (scaled_y * x_dm_multiplier, x_cc_mul),
            1 => (scaled_y, 0.0),
            _ => (scaled_y * b_dm_multiplier, b_cc_mul),
        };
        let has_cfl = c != 1 && nz[1] > 0 && cc_mul != 0.0;
        if nz[c] == 0 {
            if has_cfl {
                for k in 0..num_coeffs {
                    blocks[c][k] = cc_mul * blocks[1][k];
                }
            }
            continue;
        }
        for k in 0..num_coeffs {
            let q = adjust_quant_bias(coeffs[c][k], quant_biases[c], quant_biases[3]);
            let mut v = q * matrix[k] * scale;
            if has_cfl {
                v += cc_mul * blocks[1][k];
            }
            blocks[c][k] = v;
        }
    }
    let _ = cx;
    let _ = cy;
    for &c in &[1usize, 0, 2] {
        if !active[c] {
            continue;
        }
        let out_w = pixel_dims[c].0;
        let origin_x = (bx * 8) >> header.hshift(c);
        let origin_y = (by * 8) >> header.vshift(c);
        if dc_only[c] {
            let dc = lf_image.at(c, sbx[c], sby[c]);
            for dy in 0..8 {
                for dx in 0..8 {
                    let gx = origin_x + dx;
                    let gy = origin_y + dy;
                    if gx < pixel_dims[c].0 && gy < pixel_dims[c].1 {
                        pixels[c][gy * out_w + gx] = dc;
                    }
                }
            }
            continue;
        }
        // LF DCs for this tile, in subsampled sub-block order.
        let mut lf_dcs: Vec<f32> = Vec::with_capacity(num_blocks);
        for sub_y in 0..cy {
            for sub_x in 0..cx {
                lf_dcs.push(lf_image.at(c, sbx[c] + sub_x, sby[c] + sub_y));
            }
        }
        let mut tile = blocks[c].clone();
        transform_to_pixels(transform_type, &lf_dcs, &mut tile);
        let tile_w = cx * 8;
        let tile_h = cy * 8;
        for dy in 0..tile_h {
            for dx in 0..tile_w {
                let gx = origin_x + dx;
                let gy = origin_y + dy;
                if gx < pixel_dims[c].0 && gy < pixel_dims[c].1 {
                    pixels[c][gy * out_w + gx] = tile[dy * tile_w + dx];
                }
            }
        }
    }
}
