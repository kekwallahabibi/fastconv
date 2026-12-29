//! `VarDCT` lossy JPEG XL encoder (ISO/IEC 18181-1 Annexes B, F, G).
//!
//! Encodes `Gray8`, `GrayAlpha8`, `Rgb8`, and `Rgba8` via XYB conversion,
//! separable 8x8 DCT-II, adaptive block quantization, chroma-from-luma (`cfL`),
//! loop-filter metadata (Gaborish, EPF map, adaptive LF smoothing), single- and
//! multi-group (`256x256`) section assembly using global block coordinates,
//! ANS/Huffman AC zero-run coding, and lossy/lossless alpha extra channels.

use crate::api::{EncodeConfig, PixelFormat, Speed, validate_image_input};
use crate::bit_writer::{BitWriter, pack_signed};
use crate::color::{linear_rgb_to_xyb, srgb_u8_to_linear_lut};
use crate::entropy::{
    HybridUintConfig, PreparedAns, PreparedHuffman, Token, encode_tokens_ans, encode_tokens_huffman,
};
use crate::error::{EncodeError, Result, try_reserve_exact, try_vec_filled};
use crate::frame_header::{FrameHeader, RestorationFilter};
use crate::headers::{ImageMetadata, SizeHeader, write_file_header};
use crate::modular::{Neighbors, Predictor, clamped_gradient};
use crate::modular_transforms::GroupHeader;
use crate::toc::write_toc;
use crate::vardct_math::{
    COEFF_FREQ_CONTEXT, COEFF_NUM_NONZERO_CONTEXT, DEFAULT_B_QM_SCALE, DEFAULT_COLOR_FACTOR,
    DEFAULT_LF_QUANT_FACTORS, DEFAULT_X_QM_SCALE, NUM_ORDERS, ZERO_DENSITY_CONTEXT_COUNT,
    compute_cfl_maps, compute_epf_map, compute_raw_quant_map, forward_dct8x8,
    library_dct8_dequant_matrix, natural_coeff_order_8x8, nonzero_context, qm_multipliers,
    quant_params_from_distance, quantize_coeff, zero_density_context_offset,
};

const SKIP_ADAPTIVE_LF_SMOOTHING: u64 = 0x80;
const NUM_BLOCK_CONTEXTS: usize = 3; // 0 = Y, 1 = X, 2 = B
const NUM_AC_CONTEXTS: usize = NUM_BLOCK_CONTEXTS * (37 + ZERO_DENSITY_CONTEXT_COUNT);
const NUM_AC_CLUSTERS: usize = 7;
const MAX_AC_TOKENS_PER_BLOCK: usize = 3 * (1 + 63);
const AC_GROW_STEP_TOKENS: usize = (1024 * 1024) / std::mem::size_of::<Token>();
const ANS_TABLE_RETAINED_PER_CLUSTER: usize = 256 * 2 + 256 * 2 + 4096 * 2;
const ANS_TABLE_BUILD_SCRATCH_PER_CLUSTER: usize =
    256 * 8 + 256 * 8 + 256 * std::mem::size_of::<usize>() * 2 + 256 * 2;
const HUFFMAN_MAX_TOKEN_BOUND: usize = 128; // pack_signed(i32) with HybridUintConfig(4, 2, 0)
const HUFFMAN_RETAINED_PER_CLUSTER: usize = HUFFMAN_MAX_TOKEN_BOUND * 8;
const HUFFMAN_BUILD_SCRATCH_PER_CLUSTER: usize =
    HUFFMAN_MAX_TOKEN_BOUND * 8 + HUFFMAN_MAX_TOKEN_BOUND * 2 * std::mem::size_of::<usize>() + 1024;

/// Live working-memory accountant enforcing `EncodeConfig::max_working_bytes`
/// across coexisting planes, maps, token buffers, entropy tables, and sections.
pub(crate) struct WorkingBudget {
    limit: usize,
    used: usize,
}

impl WorkingBudget {
    pub(crate) const fn new(limit: usize) -> Self {
        Self { limit, used: 0 }
    }

    pub(crate) const fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.used)
    }

    fn charge(&mut self, bytes: usize, label: &'static str) -> Result<()> {
        let next = self
            .used
            .checked_add(bytes)
            .ok_or(EncodeError::SizeOverflow)?;
        if next > self.limit {
            return Err(EncodeError::LimitExceeded(label));
        }
        self.used = next;
        Ok(())
    }

    pub(crate) const fn release(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }

    fn cap_bytes<T>(vec: &Vec<T>) -> Result<usize> {
        vec.capacity()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(EncodeError::SizeOverflow)
    }

    fn reserve_exact<T>(
        &mut self,
        vec: &mut Vec<T>,
        additional: usize,
        label: &'static str,
    ) -> Result<()> {
        let old_cap = vec.capacity();
        let needed_len = vec
            .len()
            .checked_add(additional)
            .ok_or(EncodeError::SizeOverflow)?;
        if needed_len <= old_cap {
            return Ok(());
        }
        let add_bytes = (needed_len - old_cap)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(EncodeError::SizeOverflow)?;
        self.charge(add_bytes, label)?;
        if let Err(err) = try_reserve_exact(vec, additional, label) {
            self.release(add_bytes);
            return Err(err);
        }
        let new_cap = vec.capacity();
        if new_cap > needed_len {
            let extra = (new_cap - needed_len)
                .checked_mul(std::mem::size_of::<T>())
                .ok_or(EncodeError::SizeOverflow)?;
            self.charge(extra, label)?;
        }
        Ok(())
    }

    fn alloc_filled<T: Clone>(
        &mut self,
        len: usize,
        value: T,
        label: &'static str,
    ) -> Result<Vec<T>> {
        let req_bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(EncodeError::SizeOverflow)?;
        self.charge(req_bytes, label)?;
        let vec = match try_vec_filled(len, value, label) {
            Ok(v) => v,
            Err(err) => {
                self.release(req_bytes);
                return Err(err);
            }
        };
        let actual_bytes = Self::cap_bytes(&vec)?;
        if actual_bytes > req_bytes {
            self.charge(actual_bytes - req_bytes, label)?;
        }
        Ok(vec)
    }

    fn release_vec<T>(&mut self, vec: Vec<T>) {
        let bytes = vec.capacity().saturating_mul(std::mem::size_of::<T>());
        drop(vec);
        self.release(bytes);
    }

    fn release_vec_of_vecs<T>(&mut self, vecs: Vec<Vec<T>>) {
        let mut bytes = vecs
            .capacity()
            .saturating_mul(std::mem::size_of::<Vec<T>>());
        for inner in &vecs {
            bytes = bytes.saturating_add(inner.capacity().saturating_mul(std::mem::size_of::<T>()));
        }
        drop(vecs);
        self.release(bytes);
    }

    pub(crate) fn sync_bw(
        &mut self,
        bw: &BitWriter,
        charged: &mut usize,
        label: &'static str,
    ) -> Result<()> {
        let cap = bw.capacity();
        if cap > *charged {
            self.charge(cap - *charged, label)?;
            *charged = cap;
        } else if cap < *charged {
            self.release(*charged - cap);
            *charged = cap;
        }
        Ok(())
    }

    fn clamp_bw(&self, bw: &mut BitWriter, out_limit: usize, charged: usize) {
        bw.set_max_bytes(out_limit.min(charged.saturating_add(self.remaining())));
    }

    pub(crate) fn finalize_bw(
        &mut self,
        bw: BitWriter,
        charged: usize,
        label: &'static str,
    ) -> Result<(Vec<u8>, usize)> {
        let bytes = bw.into_bytes()?;
        let cap = Self::cap_bytes(&bytes)?;
        if cap > charged {
            self.charge(cap - charged, label)?;
        } else if cap < charged {
            self.release(charged - cap);
        }
        Ok((bytes, cap))
    }
}

fn entropy_header_bytes(use_ans: bool, num_clusters: usize) -> Result<(usize, usize)> {
    let (retained_per, scratch_per) = if use_ans {
        (
            ANS_TABLE_RETAINED_PER_CLUSTER,
            ANS_TABLE_BUILD_SCRATCH_PER_CLUSTER,
        )
    } else {
        (
            HUFFMAN_RETAINED_PER_CLUSTER,
            HUFFMAN_BUILD_SCRATCH_PER_CLUSTER,
        )
    };
    let retained = num_clusters
        .checked_mul(retained_per)
        .ok_or(EncodeError::SizeOverflow)?;
    let scratch = num_clusters
        .checked_mul(scratch_per)
        .ok_or(EncodeError::SizeOverflow)?;
    Ok((retained, scratch))
}

fn ans_chunks_scratch_bytes(token_count: usize) -> Result<usize> {
    token_count
        .checked_mul(2)
        .and_then(|n| n.checked_mul(std::mem::size_of::<(u32, u8)>()))
        .ok_or(EncodeError::SizeOverflow)
}

/// Explicit tuning flags for `VarDCT` encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "four independent VarDCT tuning toggles exposed directly to callers and oracle tests"
)]
pub struct VardctOptions {
    /// Use rANS (`true`) instead of canonical Huffman (`false`).
    pub use_ans: bool,
    /// Enable per-block adaptive quantization (`raw_quant` map).
    pub adaptive_quant: bool,
    /// Enable per-tile chroma-from-luma (`ytox`/`ytob` regression).
    pub use_cfl: bool,
    /// Enable EPF restoration filter metadata (`gab` stays disabled because
    /// inverse Gaborish pre-filtering is not applied before DCT).
    pub use_epf: bool,
    /// Optional explicit `global_scale` override (`1..=73728`).
    pub force_global_scale: Option<u32>,
    /// Optional override for alpha lossy quantization step (`1` = lossless).
    pub alpha_quant_step: Option<u32>,
}

impl VardctOptions {
    /// Derives default `VarDCT` options for the requested `Speed` and `distance`.
    #[must_use]
    pub const fn for_config(config: &EncodeConfig) -> Self {
        match config.speed {
            Speed::Fastest => Self {
                use_ans: false,
                adaptive_quant: false,
                use_cfl: false,
                use_epf: true,
                force_global_scale: None,
                alpha_quant_step: None,
            },
            Speed::Medium | Speed::Slow => Self {
                use_ans: true,
                adaptive_quant: true,
                use_cfl: true,
                use_epf: true,
                force_global_scale: None,
                alpha_quant_step: None,
            },
        }
    }
}

pub(crate) fn vardct_working_bytes(
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<usize> {
    let blocks_w = width.div_ceil(8);
    let blocks_h = height.div_ceil(8);
    let num_blocks = blocks_w
        .checked_mul(blocks_h)
        .ok_or(EncodeError::SizeOverflow)?;
    let padded_w = blocks_w.checked_mul(8).ok_or(EncodeError::SizeOverflow)?;
    let padded_h = blocks_h.checked_mul(8).ok_or(EncodeError::SizeOverflow)?;
    let padded_px = padded_w
        .checked_mul(padded_h)
        .ok_or(EncodeError::SizeOverflow)?;
    let cmap_len = blocks_w
        .div_ceil(8)
        .checked_mul(blocks_h.div_ceil(8))
        .ok_or(EncodeError::SizeOverflow)?;
    // Coexisting peak during DCT + map construction: XYB + DCT + optional alpha + raw_quant.
    let xyb_bytes = padded_px
        .checked_mul(3 * std::mem::size_of::<f32>())
        .ok_or(EncodeError::SizeOverflow)?;
    let dct_bytes = num_blocks
        .checked_mul(std::mem::size_of::<[[f32; 64]; 3]>())
        .ok_or(EncodeError::SizeOverflow)?;
    let alpha_bytes = if format.has_alpha() {
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(std::mem::size_of::<i32>()))
            .ok_or(EncodeError::SizeOverflow)?
    } else {
        0
    };
    // Maps + DC planes coexist with DCT before HF AC tokens drop DCT.
    let maps_and_dc = num_blocks
        .checked_mul(2 + 3 * std::mem::size_of::<i32>())
        .and_then(|n| n.checked_add(cmap_len.checked_mul(2)?))
        .ok_or(EncodeError::SizeOverflow)?;
    let peak_dct = xyb_bytes
        .checked_add(dct_bytes)
        .and_then(|n| n.checked_add(alpha_bytes))
        .and_then(|n| n.checked_add(num_blocks))
        .ok_or(EncodeError::SizeOverflow)?;
    let peak_maps = dct_bytes
        .checked_add(alpha_bytes)
        .and_then(|n| n.checked_add(maps_and_dc))
        .ok_or(EncodeError::SizeOverflow)?;
    Ok(peak_dct.max(peak_maps))
}

pub(crate) fn check_vardct_working_budget(
    width: usize,
    height: usize,
    format: PixelFormat,
    max_working_bytes: usize,
) -> Result<()> {
    if vardct_working_bytes(width, height, format)? > max_working_bytes {
        return Err(EncodeError::LimitExceeded(
            "VarDCT working buffers exceed max_working_bytes",
        ));
    }
    Ok(())
}

type XybAndAlpha = ([Vec<f32>; 3], Option<Vec<i32>>);

/// Converts packed 8-bit input pixels into edge-padded `[X, Y, B]` planes
/// plus an optional straight alpha plane.
fn build_padded_xyb_and_alpha(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    geom: &GroupGeom,
    alpha_quant: u32,
    budget: &mut WorkingBudget,
) -> Result<XybAndAlpha> {
    let pw = geom.blocks_w * 8;
    let ph = geom.blocks_h * 8;
    let p_len = pw.checked_mul(ph).ok_or(EncodeError::SizeOverflow)?;
    let mut x_plane = budget.alloc_filled(p_len, 0.0f32, "VarDCT X plane")?;
    let mut y_plane = budget.alloc_filled(p_len, 0.0f32, "VarDCT Y plane")?;
    let mut b_plane = budget.alloc_filled(p_len, 0.0f32, "VarDCT B plane")?;
    let mut alpha_plane = if format.has_alpha() {
        let len = width.checked_mul(height).ok_or(EncodeError::SizeOverflow)?;
        Some(budget.alloc_filled(len, 0i32, "VarDCT alpha plane")?)
    } else {
        None
    };

    let lut = srgb_u8_to_linear_lut();
    let ch = format.channels();
    for py in 0..ph {
        let sy = py.min(height - 1);
        for px in 0..pw {
            let sx = px.min(width - 1);
            let base = (sy * width + sx) * ch;
            let (r, g, b) = if format.is_gray() {
                let lum = lut[usize::from(pixels[base])];
                (lum, lum, lum)
            } else {
                (
                    lut[usize::from(pixels[base])],
                    lut[usize::from(pixels[base + 1])],
                    lut[usize::from(pixels[base + 2])],
                )
            };
            let xyb = linear_rgb_to_xyb(r, g, b);
            let dst = py * pw + px;
            x_plane[dst] = xyb[0];
            y_plane[dst] = xyb[1];
            b_plane[dst] = xyb[2];
        }
    }

    if let Some(alpha) = &mut alpha_plane {
        let step = i32::try_from(alpha_quant.max(1))
            .map_err(|_| EncodeError::UnrepresentableValue("alpha quant step"))?;
        let alpha_off = if format.is_gray() { 1 } else { 3 };
        for i in 0..width * height {
            let raw = i32::from(pixels[i * ch + alpha_off]);
            alpha[i] = if step <= 1 || raw == 0 || raw == 255 {
                // Keep exact transparent/opaque endpoints even when lossy.
                raw
            } else {
                let q = ((raw + step / 2) / step) * step;
                q.clamp(0, 255)
            };
        }
    }
    Ok(([x_plane, y_plane, b_plane], alpha_plane))
}

fn forward_dct_all_blocks(
    planes: &[Vec<f32>; 3],
    blocks_w: usize,
    blocks_h: usize,
    budget: &mut WorkingBudget,
) -> Result<Vec<[[f32; 64]; 3]>> {
    let num_blocks = blocks_w
        .checked_mul(blocks_h)
        .ok_or(EncodeError::SizeOverflow)?;
    let mut blocks = Vec::new();
    budget.reserve_exact(&mut blocks, num_blocks, "VarDCT block array")?;
    let pw = blocks_w * 8;
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let ox = bx * 8;
            let oy = by * 8;
            let mut ch_coeffs = [[0.0f32; 64]; 3];
            for c in 0..3 {
                let mut tile = [0.0f32; 64];
                for dy in 0..8 {
                    let row = (oy + dy) * pw + ox;
                    tile[dy * 8..(dy + 1) * 8].copy_from_slice(&planes[c][row..row + 8]);
                }
                // ISO/IEC 18181-1 DCT8x8 stores coefficients transposed (`coeffs[x*8 + y]`),
                // matching `fc-jxl-dec`'s `transposed[x*h + y] = coeffs[y*w + x]` before IDCT.
                let dct = forward_dct8x8(&tile);
                for fy in 0..8 {
                    for fx in 0..8 {
                        ch_coeffs[c][fx * 8 + fy] = dct[fy * 8 + fx];
                    }
                }
            }
            blocks.push(ch_coeffs);
        }
    }
    Ok(blocks)
}

/// Encodes quantized DC values with `cfL` subtraction on X and B.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "quantized DC values fit cleanly in i32"
)]
fn quantize_dc_planes(
    dct_blocks: &[[[f32; 64]; 3]],
    num_blocks: usize,
    global_scale: u32,
    quant_lf: u32,
    extra_precision: u32,
    budget: &mut WorkingBudget,
) -> Result<[Vec<i32>; 3]> {
    let mul = (1u32 << extra_precision) as f32;
    let inv_quant_lf = (65_536.0 / global_scale as f32) / quant_lf as f32;
    let fac = [
        DEFAULT_LF_QUANT_FACTORS[0] * inv_quant_lf / mul,
        DEFAULT_LF_QUANT_FACTORS[1] * inv_quant_lf / mul,
        DEFAULT_LF_QUANT_FACTORS[2] * inv_quant_lf / mul,
    ];
    let mut dc_y = budget.alloc_filled(num_blocks, 0i32, "DC Y")?;
    let mut dc_x = budget.alloc_filled(num_blocks, 0i32, "DC X")?;
    let mut dc_b = budget.alloc_filled(num_blocks, 0i32, "DC B")?;
    for i in 0..num_blocks {
        let qy = (dct_blocks[i][1][0] / fac[1])
            .round()
            .clamp(-1_048_576.0, 1_048_575.0) as i32;
        let rec_y = qy as f32 * fac[1];
        let qx = (dct_blocks[i][0][0] / fac[0])
            .round()
            .clamp(-1_048_576.0, 1_048_575.0) as i32;
        // Default ytob_lf = 0 with base_correlation_b = 1.0 -> subtract rec_y.
        let qb = ((dct_blocks[i][2][0] - rec_y) / fac[2])
            .round()
            .clamp(-1_048_576.0, 1_048_575.0) as i32;
        dc_y[i] = qy;
        dc_x[i] = qx;
        dc_b[i] = qb;
    }
    Ok([dc_y, dc_x, dc_b])
}

/// Writes `QuantizerParams`, custom 3-context `BlockContextMap`, and `ColorCorrelationParams`.
fn write_lf_global_vardct(global_scale: u32, quant_lf: u32, bw: &mut BitWriter) -> Result<()> {
    // QuantizerParams::global_scale
    if global_scale == 0 || global_scale > 73_728 {
        return Err(EncodeError::UnrepresentableValue("global_scale"));
    }
    if global_scale <= 2048 {
        bw.write_bits(0, 2);
        bw.write_bits(u64::from(global_scale - 1), 11);
    } else if global_scale <= 4096 {
        bw.write_bits(1, 2);
        bw.write_bits(u64::from(global_scale - 2049), 11);
    } else if global_scale <= 8192 {
        bw.write_bits(2, 2);
        bw.write_bits(u64::from(global_scale - 4097), 12);
    } else {
        bw.write_bits(3, 2);
        bw.write_bits(u64::from(global_scale - 8193), 16);
    }
    // QuantizerParams::quant_lf
    if quant_lf == 16 {
        bw.write_bits(0, 2);
    } else if quant_lf <= 32 {
        bw.write_bits(1, 2);
        bw.write_bits(u64::from(quant_lf - 1), 5);
    } else if quant_lf <= 256 {
        bw.write_bits(2, 2);
        bw.write_bits(u64::from(quant_lf - 1), 8);
    } else {
        bw.write_bits(3, 2);
        bw.write_bits(u64::from(quant_lf - 1), 16);
    }

    // Custom BlockContextMap: 0 LF thresholds, 0 QF thresholds, 39 entries.
    // Maps c=1 (Y) -> 0, c=0 (X) -> 1, c=2 (B) -> 2 (exact inverse of decoder's `c ^ 1`).
    bw.write_bool(false); // all_default = false
    for _ in 0..4 {
        bw.write_bits(0, 4); // 0 thresholds for X, Y, B, QF
    }
    bw.write_bool(true); // simple context map
    bw.write_bits(2, 2); // bits_per_entry = 2
    for c_idx in 0..3u64 {
        for _shape in 0..NUM_ORDERS {
            bw.write_bits(c_idx, 2);
        }
    }

    // ColorCorrelationParams: all_default = true (color_factor=84, base_x=0, base_b=1, lf=0).
    bw.write_bool(true);
    bw.check()
}

/// Writes a single-leaf global MA tree (`Gradient` or `West`, multiplier `1`)
/// for all Modular substreams inside a `VarDCT` frame.
fn write_vardct_global_tree_structure(
    use_ans: bool,
    predictor: Predictor,
    bw: &mut BitWriter,
    bw_charged: &mut usize,
    out_limit: usize,
    budget: &mut WorkingBudget,
) -> Result<()> {
    let tokens = [
        Token {
            context: 1,
            value: 0,
        },
        Token {
            context: 2,
            value: predictor as u32,
        },
        Token {
            context: 3,
            value: 0,
        },
        Token {
            context: 4,
            value: 0,
        },
        Token {
            context: 5,
            value: 0,
        },
    ];
    let uint_cfg = HybridUintConfig::default();
    let ctx_map = [0u8; 6];
    budget.sync_bw(bw, bw_charged, "VarDCT global tree buffer")?;
    let (retained, scratch) = entropy_header_bytes(use_ans, 1)?;
    let chunks = if use_ans {
        ans_chunks_scratch_bytes(tokens.len())?
    } else {
        0
    };
    let peak = retained
        .checked_add(scratch)
        .and_then(|n| n.checked_add(chunks))
        .ok_or(EncodeError::SizeOverflow)?;
    budget.charge(peak, "VarDCT global tree entropy")?;
    budget.clamp_bw(bw, out_limit, *bw_charged);
    let res = if use_ans {
        encode_tokens_ans(&tokens, 6, &ctx_map, &[uint_cfg], bw)
    } else {
        encode_tokens_huffman(&tokens, 6, &ctx_map, &[uint_cfg], bw)
    };
    let sync_res = budget.sync_bw(bw, bw_charged, "VarDCT global tree buffer");
    budget.release(peak);
    budget.clamp_bw(bw, out_limit, *bw_charged);
    res?;
    sync_res
}

/// Emits Modular tokens for a rectangular slice of a planar `i32` buffer.
fn push_modular_rect(
    data: &[i32],
    stride: usize,
    origin: (usize, usize),
    size: (usize, usize),
    predictor: Predictor,
    out: &mut Vec<Token>,
    budget: &mut WorkingBudget,
) -> Result<()> {
    let (ox, oy) = origin;
    let (rw, rh) = size;
    if rw == 0 || rh == 0 {
        return Ok(());
    }
    let count = rw.checked_mul(rh).ok_or(EncodeError::SizeOverflow)?;
    budget.reserve_exact(out, count, "vardct modular tokens")?;
    let mut local = Vec::new();
    budget.reserve_exact(&mut local, count, "vardct modular local")?;
    for ly in 0..rh {
        let row = (oy + ly) * stride + ox;
        for lx in 0..rw {
            let sample = data[row + lx];
            let nb = Neighbors::from_rect(&local, rw, lx, ly);
            let pred = match predictor {
                Predictor::Zero => 0,
                Predictor::West => i64::from(nb.left),
                _ => clamped_gradient(i64::from(nb.left), i64::from(nb.top), i64::from(nb.topleft)),
            };
            local.push(sample);
            let diff = i32::try_from(i64::from(sample) - pred)
                .map_err(|_| EncodeError::UnrepresentableValue("vardct modular residual"))?;
            out.push(Token {
                context: 0,
                value: pack_signed(diff),
            });
        }
    }
    budget.release_vec(local);
    Ok(())
}

/// Builds the compact 1,485-entry AC context map partitioning contexts into 7 clusters:
/// 0/1/2 = nonzero counts for Y/X/B, 3/4 = Y zero-density low/high, 5/6 = X/B zero-density low/high.
fn build_ac_context_map(budget: &mut WorkingBudget) -> Result<Vec<u8>> {
    const BUCKET_BASES: [usize; 8] = [0, 62, 124, 186, 246, 304, 360, 412];
    let mut map = budget.alloc_filled(NUM_AC_CONTEXTS, 0u8, "AC context map")?;
    for bc in 0..NUM_BLOCK_CONTEXTS {
        for nz in 0..37 {
            map[nz * NUM_BLOCK_CONTEXTS + bc] = u8::try_from(bc).unwrap_or(0);
        }
        let base = zero_density_context_offset(bc, NUM_BLOCK_CONTEXTS);
        for (bi, &start) in BUCKET_BASES.iter().enumerate() {
            let end = BUCKET_BASES
                .get(bi + 1)
                .copied()
                .unwrap_or(ZERO_DENSITY_CONTEXT_COUNT);
            let span = end - start;
            for off in 0..span {
                // Separate low-frequency offsets from high-frequency tail within each bucket.
                let high = off >= (span * 2) / 5;
                let cluster = match (bc, high) {
                    (0, false) => 3,
                    (0, true) => 4,
                    (_, false) => 5,
                    (_, true) => 6,
                };
                map[base + start + off] = cluster;
            }
        }
    }
    Ok(map)
}

#[derive(Clone)]
enum PreparedStream {
    Huffman(PreparedHuffman),
    Ans(PreparedAns),
}

impl PreparedStream {
    #[allow(clippy::too_many_arguments)]
    fn write_header_multi(
        use_ans: bool,
        token_slices: &[&[Token]],
        num_contexts: usize,
        ctx_map: &[u8],
        uint_configs: &[HybridUintConfig],
        bw: &mut BitWriter,
        bw_charged: &mut usize,
        out_limit: usize,
        budget: &mut WorkingBudget,
    ) -> Result<(Self, usize)> {
        budget.sync_bw(bw, bw_charged, "VarDCT section buffer")?;
        let (retained, scratch) = entropy_header_bytes(use_ans, uint_configs.len())?;
        budget.charge(retained, "entropy tables")?;
        if let Err(err) = budget.charge(scratch, "entropy header scratch") {
            budget.release(retained);
            return Err(err);
        }
        budget.clamp_bw(bw, out_limit, *bw_charged);
        let res = if use_ans {
            PreparedAns::write_header_multi(token_slices, num_contexts, ctx_map, uint_configs, bw)
                .map(Self::Ans)
        } else {
            PreparedHuffman::write_header_multi(
                token_slices,
                num_contexts,
                ctx_map,
                uint_configs,
                bw,
            )
            .map(Self::Huffman)
        };
        let sync_res = budget.sync_bw(bw, bw_charged, "VarDCT section buffer");
        budget.release(scratch);
        budget.clamp_bw(bw, out_limit, *bw_charged);
        match res {
            Ok(stream) => {
                if let Err(err) = sync_res {
                    budget.release(retained);
                    return Err(err);
                }
                Ok((stream, retained))
            }
            Err(err) => {
                budget.release(retained);
                Err(err)
            }
        }
    }

    fn write_tokens(
        &self,
        tokens: &[Token],
        bw: &mut BitWriter,
        bw_charged: &mut usize,
        out_limit: usize,
        budget: &mut WorkingBudget,
    ) -> Result<()> {
        budget.sync_bw(bw, bw_charged, "VarDCT section buffer")?;
        match self {
            Self::Huffman(h) => {
                budget.clamp_bw(bw, out_limit, *bw_charged);
                let res = h.write_tokens(tokens, bw);
                let sync_res = budget.sync_bw(bw, bw_charged, "VarDCT section buffer");
                res?;
                sync_res
            }
            Self::Ans(a) => {
                let scratch = ans_chunks_scratch_bytes(tokens.len())?;
                budget.charge(scratch, "ANS token chunks")?;
                budget.clamp_bw(bw, out_limit, *bw_charged);
                let res = a.write_tokens(tokens, bw);
                let sync_res = budget.sync_bw(bw, bw_charged, "VarDCT section buffer");
                budget.release(scratch);
                budget.clamp_bw(bw, out_limit, *bw_charged);
                res?;
                sync_res
            }
        }
    }
}

struct GroupGeom {
    blocks_w: usize,
    blocks_h: usize,
    group_cols: usize,
    group_rows: usize,
    lf_cols: usize,
    lf_rows: usize,
}

impl GroupGeom {
    fn new(width: usize, height: usize) -> Self {
        let blocks_w = width.div_ceil(8);
        let blocks_h = height.div_ceil(8);
        let group_cols = width.div_ceil(256);
        let group_rows = height.div_ceil(256);
        let lf_cols = blocks_w.div_ceil(256);
        let lf_rows = blocks_h.div_ceil(256);
        Self {
            blocks_w,
            blocks_h,
            group_cols,
            group_rows,
            lf_cols,
            lf_rows,
        }
    }

    fn lf_rect(&self, group: usize) -> ((usize, usize), (usize, usize)) {
        let gx = group % self.lf_cols;
        let gy = group / self.lf_cols;
        let ox = gx * 256;
        let oy = gy * 256;
        let rw = 256.min(self.blocks_w.saturating_sub(ox));
        let rh = 256.min(self.blocks_h.saturating_sub(oy));
        ((ox, oy), (rw, rh))
    }

    fn block_group_rect(&self, group: usize) -> ((usize, usize), (usize, usize)) {
        let gx = group % self.group_cols;
        let gy = group / self.group_cols;
        let ox = gx * 32;
        let oy = gy * 32;
        let rw = 32.min(self.blocks_w.saturating_sub(ox));
        let rh = 32.min(self.blocks_h.saturating_sub(oy));
        ((ox, oy), (rw, rh))
    }
}

#[allow(clippy::too_many_arguments)]
fn quantize_block_ac(
    coeffs: &[[f32; 64]; 3],
    dequant: &[[f32; 64]; 3],
    scaled_y: f32,
    x_dm: f32,
    b_dm: f32,
    x_cc: f32,
    b_cc: f32,
    dead_zone: f32,
) -> ([[i32; 64]; 3], [usize; 3]) {
    let mut q_coeffs = [[0i32; 64]; 3];
    let mut nonzeros = [0usize; 3];
    let mut y_rec_ac = [0.0f32; 64];
    for k in 1..64 {
        let step_y = dequant[1][k] * scaled_y;
        let qy = quantize_coeff(coeffs[1][k], step_y, dead_zone);
        q_coeffs[1][k] = qy;
        #[allow(
            clippy::cast_precision_loss,
            reason = "qy clamped in -32768..=32767, exact in f32"
        )]
        {
            y_rec_ac[k] = qy as f32 * step_y;
        }
        if qy != 0 {
            nonzeros[1] += 1;
        }
    }
    for &(c, scale, cc_mul) in &[
        (0usize, scaled_y * x_dm, x_cc),
        (2usize, scaled_y * b_dm, b_cc),
    ] {
        for k in 1..64 {
            let residual = coeffs[c][k] - cc_mul * y_rec_ac[k];
            let step = dequant[c][k] * scale;
            let qc = quantize_coeff(residual, step, dead_zone);
            q_coeffs[c][k] = qc;
            if qc != 0 {
                nonzeros[c] += 1;
            }
        }
    }
    (q_coeffs, nonzeros)
}

fn reserve_ac_block_tokens(
    tokens: &mut Vec<Token>,
    blocks_left: usize,
    budget: &mut WorkingBudget,
) -> Result<()> {
    if tokens.capacity() - tokens.len() >= MAX_AC_TOKENS_PER_BLOCK {
        return Ok(());
    }
    let max_needed = blocks_left
        .checked_mul(MAX_AC_TOKENS_PER_BLOCK)
        .ok_or(EncodeError::SizeOverflow)?;
    let old_cap = tokens.capacity();
    let step = old_cap.clamp(MAX_AC_TOKENS_PER_BLOCK, AC_GROW_STEP_TOKENS);
    let target_cap = old_cap
        .checked_add(step)
        .ok_or(EncodeError::SizeOverflow)?
        .min(
            tokens
                .len()
                .checked_add(max_needed)
                .ok_or(EncodeError::SizeOverflow)?,
        );
    let add = target_cap.saturating_sub(tokens.len());
    budget.reserve_exact(tokens, add, "HF AC tokens")
}

#[allow(clippy::too_many_arguments)]
fn encode_hf_group_ac_tokens(
    group: usize,
    geom: &GroupGeom,
    dct_blocks: &[[[f32; 64]; 3]],
    raw_quant: &[u8],
    cfl_x: &[i8],
    cfl_b: &[i8],
    dequant: &[[f32; 64]; 3],
    natural_order: &[usize; 64],
    global_scale: u32,
    distance: f32,
    budget: &mut WorkingBudget,
) -> Result<Vec<Token>> {
    let ((ox, oy), (rw, rh)) = geom.block_group_rect(group);
    let (x_dm, b_dm) = qm_multipliers(DEFAULT_X_QM_SCALE, DEFAULT_B_QM_SCALE);
    #[allow(
        clippy::cast_precision_loss,
        reason = "global_scale bounded in 1..=73728, exact in f32"
    )]
    let inv_global_scale = 65_536.0 / global_scale as f32;
    let cmap_w = geom.blocks_w.div_ceil(8);
    let dead_zone = if distance < 0.8 { 0.50 } else { 0.58 };
    let mut nzeros_row = [[0u8; 32]; 3];
    let mut tokens = Vec::new();
    let group_blocks = rw.checked_mul(rh).ok_or(EncodeError::SizeOverflow)?;
    let est = group_blocks.saturating_mul(24);
    budget.reserve_exact(&mut tokens, est, "HF AC tokens")?;

    for by in 0..rh {
        let gby = oy + by;
        for bx in 0..rw {
            let blocks_left = (rh - by)
                .checked_mul(rw)
                .and_then(|n| n.checked_sub(bx))
                .ok_or(EncodeError::SizeOverflow)?;
            reserve_ac_block_tokens(&mut tokens, blocks_left, budget)?;
            let gbx = ox + bx;
            let b_idx = gby * geom.blocks_w + gbx;
            let rq = f32::from(raw_quant[b_idx].max(1));
            let scaled_y = inv_global_scale / rq;
            let tile_idx = (oy / 8 + by / 8) * cmap_w + (ox / 8 + bx / 8);
            #[allow(
                clippy::cast_precision_loss,
                reason = "i8 factor / 84.0 fits accurately in f32"
            )]
            let x_cc = f32::from(cfl_x[tile_idx]) / DEFAULT_COLOR_FACTOR as f32;
            #[allow(
                clippy::cast_precision_loss,
                reason = "i8 factor / 84.0 fits accurately in f32"
            )]
            let b_cc = 1.0 + f32::from(cfl_b[tile_idx]) / DEFAULT_COLOR_FACTOR as f32;
            let (q_coeffs, nonzeros) = quantize_block_ac(
                &dct_blocks[b_idx],
                dequant,
                scaled_y,
                x_dm,
                b_dm,
                x_cc,
                b_cc,
                dead_zone,
            );

            // Emit in normative channel order [Y (1), X (0), B (2)].
            for &c in &[1usize, 0, 2] {
                let block_ctx = if c < 2 { c ^ 1 } else { 2 };
                let predicted = if bx == 0 {
                    if by == 0 {
                        32
                    } else {
                        usize::from(nzeros_row[c][0])
                    }
                } else if by == 0 {
                    usize::from(nzeros_row[c][bx - 1])
                } else {
                    (usize::from(nzeros_row[c][bx]) + usize::from(nzeros_row[c][bx - 1]))
                        .div_ceil(2)
                };
                let nz_ctx = nonzero_context(predicted, block_ctx, NUM_BLOCK_CONTEXTS);
                let mut nz_left = nonzeros[c];
                nzeros_row[c][bx] = u8::try_from(nz_left)
                    .map_err(|_| EncodeError::UnrepresentableValue("HF nonzeros > 63"))?;
                tokens.push(Token {
                    context: u16::try_from(nz_ctx)
                        .map_err(|_| EncodeError::UnrepresentableValue("nz ctx"))?,
                    value: u32::try_from(nz_left)
                        .map_err(|_| EncodeError::UnrepresentableValue("nz count"))?,
                });
                if nz_left == 0 {
                    continue;
                }
                let histo_off = zero_density_context_offset(block_ctx, NUM_BLOCK_CONTEXTS);
                let mut prev = usize::from(nz_left <= 4);
                let mut nz_part = COEFF_NUM_NONZERO_CONTEXT[nz_left.min(63)];
                for (k, &coeff_idx) in natural_order.iter().enumerate().skip(1) {
                    let coeff = q_coeffs[c][coeff_idx];
                    let ctx = histo_off + nz_part + COEFF_FREQ_CONTEXT[k] + prev;
                    tokens.push(Token {
                        context: u16::try_from(ctx)
                            .map_err(|_| EncodeError::UnrepresentableValue("ac ctx"))?,
                        value: pack_signed(coeff),
                    });
                    if coeff == 0 {
                        prev = 0;
                    } else {
                        nz_left -= 1;
                        if nz_left == 0 {
                            break;
                        }
                        prev = 1;
                        nz_part = COEFF_NUM_NONZERO_CONTEXT[nz_left.min(63)];
                    }
                }
            }
        }
    }
    Ok(tokens)
}

fn derive_alpha_quant(config: &EncodeConfig, options: VardctOptions) -> u32 {
    if let Some(step) = options.alpha_quant_step {
        return step.max(1);
    }
    if config.distance <= 0.5 {
        1
    } else {
        let s = (config.distance * 1.5).round().clamp(1.0, 16.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped in 1.0..=16.0"
        )]
        {
            s as u32
        }
    }
}

/// Encodes `pixels` as a lossy `VarDCT` JPEG XL codestream.
///
/// # Errors
/// Returns [`EncodeError`] on invalid input, violated budgets, or encoder failure.
pub fn encode_vardct(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
) -> Result<Vec<u8>> {
    encode_vardct_with_options(
        pixels,
        width,
        height,
        format,
        config,
        VardctOptions::for_config(config),
    )
}

/// Encodes one `VarDCT` frame (`FrameHeader` + TOC + sections) into `out`,
/// charging all transient buffers against `budget` and releasing them before
/// returning so consecutive animation frames do not accumulate working memory.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "single linear frame assembly guarantees section order matches ISO/IEC 18181-1 TOC"
)]
pub(crate) fn write_vardct_frame(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    options: VardctOptions,
    meta: &ImageMetadata,
    file_header_size: Option<SizeHeader>,
    duration: u32,
    is_last: bool,
    out: &mut BitWriter,
    out_charged: &mut usize,
    budget: &mut WorkingBudget,
) -> Result<()> {
    let geom = GroupGeom::new(width, height);
    let num_blocks = geom
        .blocks_w
        .checked_mul(geom.blocks_h)
        .ok_or(EncodeError::SizeOverflow)?;
    let num_groups = geom
        .group_cols
        .checked_mul(geom.group_rows)
        .ok_or(EncodeError::SizeOverflow)?;
    let num_lf_groups = geom
        .lf_cols
        .checked_mul(geom.lf_rows)
        .ok_or(EncodeError::SizeOverflow)?;
    let single = num_groups == 1;

    let alpha_quant = derive_alpha_quant(config, options);
    let (xyb_planes, mut alpha_plane) =
        build_padded_xyb_and_alpha(pixels, width, height, format, &geom, alpha_quant, budget)?;
    let dct_blocks = forward_dct_all_blocks(&xyb_planes, geom.blocks_w, geom.blocks_h, budget)?;
    budget.charge(num_blocks, "raw_quant map")?;
    let raw_quant = compute_raw_quant_map(
        &xyb_planes[1],
        geom.blocks_w,
        geom.blocks_h,
        options.adaptive_quant,
    )?;
    // Release the padded XYB planes before allocating DC, metadata, and AC token buffers.
    let [x_plane, y_plane, b_plane] = xyb_planes;
    budget.release_vec(x_plane);
    budget.release_vec(y_plane);
    budget.release_vec(b_plane);
    budget.charge(num_blocks, "epf map")?;
    let epf_map = compute_epf_map(&raw_quant, options.use_epf)?;
    let cmap_w = geom.blocks_w.div_ceil(8);
    let cmap_len = cmap_w
        .checked_mul(geom.blocks_h.div_ceil(8))
        .ok_or(EncodeError::SizeOverflow)?;
    budget.charge(
        cmap_len.checked_mul(2).ok_or(EncodeError::SizeOverflow)?,
        "cfL maps",
    )?;
    let (cfl_x, cfl_b) =
        compute_cfl_maps(&dct_blocks, geom.blocks_w, geom.blocks_h, options.use_cfl)?;
    let (global_scale, quant_lf) =
        quant_params_from_distance(config.distance, options.force_global_scale);
    let extra_precision = u32::from(config.speed == Speed::Slow && config.distance <= 2.0);
    let dc_planes = quantize_dc_planes(
        &dct_blocks,
        num_blocks,
        global_scale,
        quant_lf,
        extra_precision,
        budget,
    )?;
    let dequant = library_dct8_dequant_matrix();
    let natural_order = natural_coeff_order_8x8();

    // Collect Modular substream slices (alpha global, DC LF, HfMeta LF, alpha HF)
    // so one global tree + histogram header covers every Modular section without
    // materializing a concatenated token copy.
    let has_alpha = alpha_plane.is_some();
    let mod_pred = Predictor::Gradient;
    let mut alpha_global_tokens = Vec::new();
    if single && let Some(alpha) = &alpha_plane {
        push_modular_rect(
            alpha,
            width,
            (0, 0),
            (width, height),
            mod_pred,
            &mut alpha_global_tokens,
            budget,
        )?;
    }

    let mut lf_dc_tokens: Vec<Vec<Token>> = Vec::new();
    let mut lf_meta_tokens: Vec<Vec<Token>> = Vec::new();
    let mut lf_meta_counts: Vec<usize> = Vec::new();
    budget.reserve_exact(&mut lf_dc_tokens, num_lf_groups, "LF DC tokens")?;
    budget.reserve_exact(&mut lf_meta_tokens, num_lf_groups, "LF meta tokens")?;
    budget.reserve_exact(&mut lf_meta_counts, num_lf_groups, "LF meta counts")?;
    let mut x_corr_i32 = Vec::new();
    budget.reserve_exact(&mut x_corr_i32, cfl_x.len(), "ytox i32")?;
    x_corr_i32.extend(cfl_x.iter().map(|&v| i32::from(v)));
    let mut blue_corr_i32 = Vec::new();
    budget.reserve_exact(&mut blue_corr_i32, cfl_b.len(), "ytob i32")?;
    blue_corr_i32.extend(cfl_b.iter().map(|&v| i32::from(v)));
    let mut epf_i32 = Vec::new();
    budget.reserve_exact(&mut epf_i32, epf_map.len(), "epf i32")?;
    epf_i32.extend(epf_map.iter().map(|&v| i32::from(v)));

    for g in 0..num_lf_groups {
        let ((ox, oy), (rw, rh)) = geom.lf_rect(g);
        let mut dc_toks = Vec::new();
        // Normative DC order: [Y, X, B] (channels 1, 0, 2 -> dc_planes 0, 1, 2).
        for plane in &dc_planes {
            push_modular_rect(
                plane,
                geom.blocks_w,
                (ox, oy),
                (rw, rh),
                mod_pred,
                &mut dc_toks,
                budget,
            )?;
        }
        lf_dc_tokens.push(dc_toks);

        let cr_origin = (ox / 8, oy / 8);
        let cr_size = (rw.div_ceil(8), rh.div_ceil(8));
        let count = rw.checked_mul(rh).ok_or(EncodeError::SizeOverflow)?;
        let mut meta_toks = Vec::new();
        push_modular_rect(
            &x_corr_i32,
            cmap_w,
            cr_origin,
            cr_size,
            mod_pred,
            &mut meta_toks,
            budget,
        )?;
        push_modular_rect(
            &blue_corr_i32,
            cmap_w,
            cr_origin,
            cr_size,
            mod_pred,
            &mut meta_toks,
            budget,
        )?;
        // transform_and_quant channel: row 0 = transform_id 0 (DCT8x8), row 1 = raw_quant - 1.
        let tq_len = count.checked_mul(2).ok_or(EncodeError::SizeOverflow)?;
        let mut tq = budget.alloc_filled(tq_len, 0i32, "transform_and_quant")?;
        for ly in 0..rh {
            for lx in 0..rw {
                let rq = raw_quant[(oy + ly) * geom.blocks_w + (ox + lx)].clamp(1, 255);
                tq[count + ly * rw + lx] = i32::from(rq - 1);
            }
        }
        push_modular_rect(
            &tq,
            count,
            (0, 0),
            (count, 2),
            mod_pred,
            &mut meta_toks,
            budget,
        )?;
        budget.release_vec(tq);
        push_modular_rect(
            &epf_i32,
            geom.blocks_w,
            (ox, oy),
            (rw, rh),
            mod_pred,
            &mut meta_toks,
            budget,
        )?;
        lf_meta_tokens.push(meta_toks);
        lf_meta_counts.push(count);
    }
    let [dc_y, dc_x, dc_b] = dc_planes;
    budget.release_vec(dc_y);
    budget.release_vec(dc_x);
    budget.release_vec(dc_b);
    budget.release_vec(epf_map);
    budget.release_vec(epf_i32);
    budget.release_vec(x_corr_i32);
    budget.release_vec(blue_corr_i32);

    let mut alpha_hf_tokens: Vec<Vec<Token>> = Vec::new();
    if !single && let Some(alpha) = &alpha_plane {
        budget.reserve_exact(&mut alpha_hf_tokens, num_groups, "alpha HF tokens")?;
        for g in 0..num_groups {
            let gx = g % geom.group_cols;
            let gy = g / geom.group_cols;
            let ox = gx * 256;
            let oy = gy * 256;
            let rw = 256.min(width.saturating_sub(ox));
            let rh = 256.min(height.saturating_sub(oy));
            let mut toks = Vec::new();
            push_modular_rect(
                alpha,
                width,
                (ox, oy),
                (rw, rh),
                mod_pred,
                &mut toks,
                budget,
            )?;
            alpha_hf_tokens.push(toks);
        }
    }
    if let Some(alpha) = alpha_plane.take() {
        budget.release_vec(alpha);
    }

    // Collect HF AC tokens per group so the single shared histogram covers every
    // group without duplicating the token vectors.
    let mut hf_ac_groups: Vec<Vec<Token>> = Vec::new();
    budget.reserve_exact(&mut hf_ac_groups, num_groups, "HF AC groups")?;
    for g in 0..num_groups {
        let toks = encode_hf_group_ac_tokens(
            g,
            &geom,
            &dct_blocks,
            &raw_quant,
            &cfl_x,
            &cfl_b,
            &dequant,
            &natural_order,
            global_scale,
            config.distance,
            budget,
        )?;
        hf_ac_groups.push(toks);
    }
    budget.release_vec(dct_blocks);
    budget.release_vec(raw_quant);
    budget.release_vec(cfl_x);
    budget.release_vec(cfl_b);

    let mut mod_token_slices: Vec<&[Token]> = Vec::new();
    let mod_slice_count = usize::from(!alpha_global_tokens.is_empty())
        .saturating_add(lf_dc_tokens.len())
        .saturating_add(lf_meta_tokens.len())
        .saturating_add(alpha_hf_tokens.len());
    budget.reserve_exact(&mut mod_token_slices, mod_slice_count, "mod token slices")?;
    if !alpha_global_tokens.is_empty() {
        mod_token_slices.push(&alpha_global_tokens);
    }
    for (dc_toks, meta_toks) in lf_dc_tokens.iter().zip(lf_meta_tokens.iter()) {
        mod_token_slices.push(dc_toks);
        mod_token_slices.push(meta_toks);
    }
    for alpha_toks in &alpha_hf_tokens {
        mod_token_slices.push(alpha_toks);
    }

    let mut ac_token_slices: Vec<&[Token]> = Vec::new();
    budget.reserve_exact(&mut ac_token_slices, hf_ac_groups.len(), "AC token slices")?;
    for ac_toks in &hf_ac_groups {
        ac_token_slices.push(ac_toks);
    }

    let ac_ctx_map = build_ac_context_map(budget)?;
    let ac_uint_cfgs =
        budget.alloc_filled(NUM_AC_CLUSTERS, HybridUintConfig::default(), "AC uint cfgs")?;
    let mod_uint_cfg = [HybridUintConfig::default()];
    let restoration = if options.use_epf {
        let epf_iters = if config.distance < 0.5 {
            0
        } else if config.distance < 1.5 {
            1
        } else {
            2
        };
        // Signal gab=false because inverse Gaborish pre-filtering is not applied
        // before DCT; otherwise the decoder blurs uncompensated high-frequency detail.
        RestorationFilter {
            gab: false,
            epf_iters,
            epf_sigma_for_modular: 1.0,
        }
    } else {
        RestorationFilter::disabled()
    };
    let mut fh = FrameHeader::vardct_still(restoration);
    if config.distance < 0.7 {
        fh.flags |= SKIP_ADAPTIVE_LF_SMOOTHING;
    }
    fh.duration = duration;
    fh.is_last = is_last;

    let local_mod_hdr = GroupHeader::global_tree_only();
    let count_bits_for = |upper: usize| -> usize {
        if upper <= 1 {
            0
        } else {
            crate::entropy::ceil_log2(upper)
        }
    };

    budget.clamp_bw(out, config.max_output_bytes, *out_charged);
    if let Some(size) = file_header_size {
        write_file_header(size, meta, out)?;
    }
    fh.write(meta, out)?;
    budget.sync_bw(out, out_charged, "output bitstream")?;
    let out_used = out.total_bits().div_ceil(8);
    let frame_out_limit = config.max_output_bytes.saturating_sub(out_used);

    if single {
        let mut sec = BitWriter::new(frame_out_limit.min(budget.remaining()));
        let mut sec_charged = 0usize;
        // LfGlobal
        sec.write_bool(true); // lf_quant_factors default
        write_lf_global_vardct(global_scale, quant_lf, &mut sec)?;
        sec.write_bool(true); // has_global_tree
        write_vardct_global_tree_structure(
            options.use_ans,
            mod_pred,
            &mut sec,
            &mut sec_charged,
            frame_out_limit,
            budget,
        )?;
        let (mod_stream, mod_table_bytes) = PreparedStream::write_header_multi(
            options.use_ans,
            &mod_token_slices,
            1,
            &[0],
            &mod_uint_cfg,
            &mut sec,
            &mut sec_charged,
            frame_out_limit,
            budget,
        )?;
        if has_alpha {
            local_mod_hdr.write(&mut sec)?;
            mod_stream.write_tokens(
                &alpha_global_tokens,
                &mut sec,
                &mut sec_charged,
                frame_out_limit,
                budget,
            )?;
        }
        // Lf(0): DC + HfMeta
        sec.write_bits(u64::from(extra_precision), 2);
        local_mod_hdr.write(&mut sec)?;
        mod_stream.write_tokens(
            &lf_dc_tokens[0],
            &mut sec,
            &mut sec_charged,
            frame_out_limit,
            budget,
        )?;
        let ((_, _), (rw, rh)) = geom.lf_rect(0);
        let cbits = count_bits_for(rw * rh);
        sec.write_bits((lf_meta_counts[0] - 1) as u64, cbits);
        local_mod_hdr.write(&mut sec)?;
        mod_stream.write_tokens(
            &lf_meta_tokens[0],
            &mut sec,
            &mut sec_charged,
            frame_out_limit,
            budget,
        )?;
        budget.release_vec(mod_token_slices);
        budget.release_vec(alpha_global_tokens);
        budget.release_vec_of_vecs(lf_dc_tokens);
        budget.release_vec_of_vecs(lf_meta_tokens);
        budget.release_vec(lf_meta_counts);
        drop(mod_stream);
        budget.release(mod_table_bytes);
        budget.clamp_bw(&mut sec, frame_out_limit, sec_charged);
        // HfGlobal
        sec.write_bool(true); // dequant all_default
        // num_histograms = 1 -> 0 bits for single group
        sec.write_bits(2, 2); // used_orders = 0 (natural coeff order)
        let (ac_stream, ac_table_bytes) = PreparedStream::write_header_multi(
            options.use_ans,
            &ac_token_slices,
            NUM_AC_CONTEXTS,
            &ac_ctx_map,
            &ac_uint_cfgs,
            &mut sec,
            &mut sec_charged,
            frame_out_limit,
            budget,
        )?;
        // Hf(0)
        ac_stream.write_tokens(
            &hf_ac_groups[0],
            &mut sec,
            &mut sec_charged,
            frame_out_limit,
            budget,
        )?;
        budget.release_vec(ac_token_slices);
        budget.release_vec_of_vecs(hf_ac_groups);
        budget.release_vec(ac_ctx_map);
        budget.release_vec(ac_uint_cfgs);
        drop(ac_stream);
        budget.release(ac_table_bytes);
        budget.clamp_bw(&mut sec, frame_out_limit, sec_charged);
        let (sec_bytes, _) = budget.finalize_bw(sec, sec_charged, "VarDCT section buffer")?;
        budget.clamp_bw(out, config.max_output_bytes, *out_charged);
        write_toc(out, &[sec_bytes.len()])?;
        out.append_aligned_bytes(&sec_bytes);
        budget.sync_bw(out, out_charged, "output bitstream")?;
        budget.release_vec(sec_bytes);
        out.check()?;
        return Ok(());
    }

    // Multi-group VarDCT: sections = [LfGlobal, Lf(0..), HfGlobal, Hf(0..)].
    let mut lf_global_bw = BitWriter::new(frame_out_limit.min(budget.remaining()));
    let mut lf_global_charged = 0usize;
    lf_global_bw.write_bool(true); // lf_quant_factors default
    write_lf_global_vardct(global_scale, quant_lf, &mut lf_global_bw)?;
    lf_global_bw.write_bool(true); // has_global_tree
    write_vardct_global_tree_structure(
        options.use_ans,
        mod_pred,
        &mut lf_global_bw,
        &mut lf_global_charged,
        frame_out_limit,
        budget,
    )?;
    let (mod_stream, mod_table_bytes) = PreparedStream::write_header_multi(
        options.use_ans,
        &mod_token_slices,
        1,
        &[0],
        &mod_uint_cfg,
        &mut lf_global_bw,
        &mut lf_global_charged,
        frame_out_limit,
        budget,
    )?;
    budget.release_vec(mod_token_slices);
    budget.clamp_bw(&mut lf_global_bw, frame_out_limit, lf_global_charged);
    if has_alpha {
        local_mod_hdr.write(&mut lf_global_bw)?;
    }
    let (lf_global_bytes, _) =
        budget.finalize_bw(lf_global_bw, lf_global_charged, "LfGlobal section")?;
    let mut used = lf_global_bytes.len();

    let mut sections = Vec::new();
    budget.reserve_exact(
        &mut sections,
        2 + num_lf_groups + num_groups,
        "VarDCT sections",
    )?;
    sections.push(lf_global_bytes);

    for g in 0..num_lf_groups {
        let out_limit = frame_out_limit.saturating_sub(used);
        let mut bw = BitWriter::new(out_limit.min(budget.remaining()));
        let mut bw_charged = 0usize;
        bw.write_bits(u64::from(extra_precision), 2);
        local_mod_hdr.write(&mut bw)?;
        mod_stream.write_tokens(
            &lf_dc_tokens[g],
            &mut bw,
            &mut bw_charged,
            out_limit,
            budget,
        )?;
        let ((_, _), (rw, rh)) = geom.lf_rect(g);
        let cbits = count_bits_for(rw * rh);
        bw.write_bits((lf_meta_counts[g] - 1) as u64, cbits);
        local_mod_hdr.write(&mut bw)?;
        mod_stream.write_tokens(
            &lf_meta_tokens[g],
            &mut bw,
            &mut bw_charged,
            out_limit,
            budget,
        )?;
        let (bytes, _) = budget.finalize_bw(bw, bw_charged, "LF section")?;
        used = used
            .checked_add(bytes.len())
            .ok_or(EncodeError::SizeOverflow)?;
        sections.push(bytes);
    }
    budget.release_vec_of_vecs(lf_dc_tokens);
    budget.release_vec_of_vecs(lf_meta_tokens);
    budget.release_vec(lf_meta_counts);

    let hf_global_limit = frame_out_limit.saturating_sub(used);
    let mut hf_global_bw = BitWriter::new(hf_global_limit.min(budget.remaining()));
    let mut hf_global_charged = 0usize;
    hf_global_bw.write_bool(true); // dequant all_default
    let histo_bits = crate::entropy::ceil_log2(num_groups);
    hf_global_bw.write_bits(0, histo_bits); // num_histograms = 1
    hf_global_bw.write_bits(2, 2); // used_orders = 0 (natural coeff order)
    let (ac_stream, ac_table_bytes) = PreparedStream::write_header_multi(
        options.use_ans,
        &ac_token_slices,
        NUM_AC_CONTEXTS,
        &ac_ctx_map,
        &ac_uint_cfgs,
        &mut hf_global_bw,
        &mut hf_global_charged,
        hf_global_limit,
        budget,
    )?;
    budget.release_vec(ac_token_slices);
    budget.release_vec(ac_ctx_map);
    budget.release_vec(ac_uint_cfgs);
    budget.clamp_bw(&mut hf_global_bw, hf_global_limit, hf_global_charged);
    let (hf_global_bytes, _) =
        budget.finalize_bw(hf_global_bw, hf_global_charged, "HfGlobal section")?;
    used = used
        .checked_add(hf_global_bytes.len())
        .ok_or(EncodeError::SizeOverflow)?;
    sections.push(hf_global_bytes);

    for g in 0..num_groups {
        let out_limit = frame_out_limit.saturating_sub(used);
        let mut bw = BitWriter::new(out_limit.min(budget.remaining()));
        let mut bw_charged = 0usize;
        // num_histograms == 1 -> 0 bits histogram_index
        ac_stream.write_tokens(
            &hf_ac_groups[g],
            &mut bw,
            &mut bw_charged,
            out_limit,
            budget,
        )?;
        if has_alpha {
            local_mod_hdr.write(&mut bw)?;
            mod_stream.write_tokens(
                &alpha_hf_tokens[g],
                &mut bw,
                &mut bw_charged,
                out_limit,
                budget,
            )?;
        }
        let (bytes, _) = budget.finalize_bw(bw, bw_charged, "HF section")?;
        used = used
            .checked_add(bytes.len())
            .ok_or(EncodeError::SizeOverflow)?;
        sections.push(bytes);
    }
    budget.release_vec(alpha_global_tokens);
    budget.release_vec_of_vecs(hf_ac_groups);
    budget.release_vec_of_vecs(alpha_hf_tokens);
    drop(ac_stream);
    budget.release(ac_table_bytes);
    drop(mod_stream);
    budget.release(mod_table_bytes);

    let mut sizes = Vec::new();
    budget.reserve_exact(&mut sizes, sections.len(), "VarDCT TOC sizes")?;
    sizes.extend(sections.iter().map(Vec::len));
    budget.clamp_bw(out, config.max_output_bytes, *out_charged);
    write_toc(out, &sizes)?;
    budget.sync_bw(out, out_charged, "output bitstream")?;
    let sections_cap = sections
        .capacity()
        .saturating_mul(std::mem::size_of::<Vec<u8>>());
    for sec in sections {
        budget.clamp_bw(out, config.max_output_bytes, *out_charged);
        out.append_aligned_bytes(&sec);
        budget.sync_bw(out, out_charged, "output bitstream")?;
        budget.release_vec(sec);
    }
    budget.release(sections_cap);
    budget.release_vec(sizes);
    out.check()?;
    Ok(())
}

/// Encodes `pixels` as a lossy `VarDCT` JPEG XL codestream with explicit tuning options.
///
/// # Errors
/// Returns [`EncodeError`] on invalid input, violated budgets, or encoder failure.
pub fn encode_vardct_with_options(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    options: VardctOptions,
) -> Result<Vec<u8>> {
    if config.lossless {
        return Err(EncodeError::InvalidConfig(
            "VarDCT encoding is lossy; use encode_modular when lossless is true",
        ));
    }
    validate_image_input(pixels, width, height, format, config)?;
    check_vardct_working_budget(width, height, format, config.max_working_bytes)?;
    let mut budget = WorkingBudget::new(config.max_working_bytes);
    let size = SizeHeader {
        width: u32::try_from(width)
            .map_err(|_| EncodeError::InvalidDimensions { width, height })?,
        height: u32::try_from(height)
            .map_err(|_| EncodeError::InvalidDimensions { width, height })?,
    };
    let meta = ImageMetadata::still(format.is_gray(), format.has_alpha(), true);
    let mut out = BitWriter::new(config.max_output_bytes.min(budget.remaining()));
    let mut out_charged = 0usize;
    // Defer file-header allocation until frame assembly (after XYB/DCT buffers
    // are released) to preserve the still-image working-memory peak.
    write_vardct_frame(
        pixels,
        width,
        height,
        format,
        config,
        options,
        &meta,
        Some(size),
        0,
        true,
        &mut out,
        &mut out_charged,
        &mut budget,
    )?;
    let (encoded, encoded_cap) = budget.finalize_bw(out, out_charged, "output bitstream")?;
    budget.release(encoded_cap);
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_header_multi_rejects_overlap_peak_and_restores_clamp_after_release() -> Result<()> {
        let tokens = [
            Token {
                context: 0,
                value: 0,
            },
            Token {
                context: 0,
                value: 1,
            },
            Token {
                context: 0,
                value: 2,
            },
            Token {
                context: 0,
                value: 3,
            },
        ];
        let ctx_map = [0u8];
        let uint_cfgs = [HybridUintConfig::default()];
        let (retained, scratch) = entropy_header_bytes(true, uint_cfgs.len())?;
        let out_limit = 64 * 1024;

        // First measure actual section buffer capacity after writing the header.
        let mut measure_bw = BitWriter::new(out_limit);
        let mut measure_charged = 0usize;
        let mut measure_budget = WorkingBudget::new(out_limit);
        let _measured = PreparedStream::write_header_multi(
            true,
            &[&tokens],
            1,
            &ctx_map,
            &uint_cfgs,
            &mut measure_bw,
            &mut measure_charged,
            out_limit,
            &mut measure_budget,
        )?;
        let header_bw_cap = measure_bw.capacity();
        assert!(header_bw_cap > 0);

        // Overlap-peak test: section buffer and entropy table+scratch each fit
        // individually, yet their combined peak exceeds `max_working_bytes`.
        let prefill_bytes = 256usize;
        let peak_need = prefill_bytes + retained + scratch;
        let overlap_limit = peak_need - 1;
        assert!(prefill_bytes <= overlap_limit);
        assert!(retained + scratch <= overlap_limit);
        let mut overlap_bw = BitWriter::new(out_limit);
        let prefill = vec![0u8; prefill_bytes];
        overlap_bw.append_aligned_bytes(&prefill);
        let mut overlap_charged = 0usize;
        let mut overlap_budget = WorkingBudget::new(overlap_limit);
        let overlap_res = PreparedStream::write_header_multi(
            true,
            &[&tokens],
            1,
            &ctx_map,
            &uint_cfgs,
            &mut overlap_bw,
            &mut overlap_charged,
            out_limit,
            &mut overlap_budget,
        );
        assert!(matches!(overlap_res, Err(EncodeError::LimitExceeded(_))));

        // Exact post-release clamp test: leave exact room for `header_bw_cap +
        // retained + scratch` during the call, then grow `bw` to use the
        // headroom freed when `scratch` is released (without clamp restoration,
        // `bw` stays shrunk by `scratch` and fails at the boundary).
        let exact_limit = header_bw_cap + retained + scratch;
        let mut bw = BitWriter::new(out_limit);
        let mut bw_charged = 0usize;
        let mut budget = WorkingBudget::new(exact_limit);
        let (stream, mod_retained) = PreparedStream::write_header_multi(
            true,
            &[&tokens],
            1,
            &ctx_map,
            &uint_cfgs,
            &mut bw,
            &mut bw_charged,
            out_limit,
            &mut budget,
        )?;
        assert_eq!(mod_retained, retained);
        // After scratch release, remaining headroom exceeds `scratch`.
        let headroom = budget.remaining();
        assert!(headroom >= scratch && headroom > 1);
        let extra = vec![0u8; headroom];
        bw.append_aligned_bytes(&extra);
        bw.check()?;
        drop(stream);
        Ok(())
    }

    #[test]
    fn write_tokens_ans_restores_clamp_after_scratch_release() -> Result<()> {
        let tokens: Vec<Token> = (0..64)
            .map(|i| Token {
                context: 0,
                value: i % 5,
            })
            .collect();
        let ctx_map = [0u8];
        let uint_cfgs = [HybridUintConfig::default()];
        let (retained, scratch) = entropy_header_bytes(true, uint_cfgs.len())?;
        let chunk_scratch = ans_chunks_scratch_bytes(tokens.len())?;
        let out_limit = 64 * 1024;
        // Budget covers retained + header scratch + token chunk scratch + header/token bw growth.
        let mut bw = BitWriter::new(out_limit);
        let mut bw_charged = 0usize;
        let mut budget = WorkingBudget::new(retained + scratch + chunk_scratch + 1024);
        let (stream, _) = PreparedStream::write_header_multi(
            true,
            &[&tokens],
            1,
            &ctx_map,
            &uint_cfgs,
            &mut bw,
            &mut bw_charged,
            out_limit,
            &mut budget,
        )?;
        stream.write_tokens(&tokens, &mut bw, &mut bw_charged, out_limit, &mut budget)?;
        let headroom = budget.remaining();
        assert!(headroom >= chunk_scratch);
        let extra = vec![0u8; headroom];
        bw.append_aligned_bytes(&extra);
        bw.check()?;
        Ok(())
    }

    #[test]
    fn write_global_tree_structure_restores_clamp_after_release() -> Result<()> {
        let (retained, scratch) = entropy_header_bytes(true, 1)?;
        let chunks = ans_chunks_scratch_bytes(5)?;
        let peak = retained + scratch + chunks;
        let out_limit = 64 * 1024;

        let mut measure_bw = BitWriter::new(out_limit);
        let mut measure_charged = 0usize;
        let mut measure_budget = WorkingBudget::new(out_limit);
        write_vardct_global_tree_structure(
            true,
            Predictor::Gradient,
            &mut measure_bw,
            &mut measure_charged,
            out_limit,
            &mut measure_budget,
        )?;
        let bw_cap = measure_bw.capacity();
        assert!(bw_cap > 0);

        let mut bw = BitWriter::new(out_limit);
        let mut bw_charged = 0usize;
        let mut budget = WorkingBudget::new(bw_cap + peak);
        write_vardct_global_tree_structure(
            true,
            Predictor::Gradient,
            &mut bw,
            &mut bw_charged,
            out_limit,
            &mut budget,
        )?;
        let headroom = budget.remaining();
        assert!(headroom >= peak);
        let extra = vec![0u8; headroom];
        bw.append_aligned_bytes(&extra);
        bw.check()?;
        Ok(())
    }

    #[test]
    fn vardct_still_defers_header_allocation_past_dct_peak() -> Result<()> {
        // Exact boundary reproducer: reserving the 256-byte file-header buffer
        // before XYB/DCT buffers are freed caused LimitExceeded("raw_quant map")
        // at max_working_bytes = 1_573_888 for a constant-127 256x256 Rgb8 still.
        let pixels = vec![127u8; 256 * 256 * 3];
        let cfg = EncodeConfig {
            max_working_bytes: 1_573_888,
            ..EncodeConfig::default()
        };
        let encoded = encode_vardct(&pixels, 256, 256, PixelFormat::Rgb8, &cfg)?;
        assert_ne!(encoded, [] as [u8; 0]);
        Ok(())
    }
}
