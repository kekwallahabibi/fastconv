//! Core AV1 encoder context, recursive superblock partitioning, tile encoding,
//! bounded worker parallelism, and frame-level rate control.

use std::marker::PhantomData;
use std::thread;

use crate::bitwriter::{BitWriter, append_obu};
use crate::cdf::CdfContext;
use crate::coeffs::write_coeffs;
use crate::ec::EcWriter;
use crate::headers::{
    FrameHeaderParams, OBU_FRAME, OBU_SEQUENCE_HEADER, PRIMARY_REF_NONE, TileGrid, build_av1c,
    is_identity_rgb, write_frame_header, write_sequence_header,
};
use crate::inter::{
    GLOBALMV, INTRA_FRAME, LAST_FRAME, MiGrid, Mv, NEARESTMV, NEARMV, NEWMV, find_mv_stack,
    predict_inter, search_mv, write_mv_diff,
};
use crate::intra::{
    ALL_BASIC_INTRA_MODES, DC_PRED, FAST_INTRA_MODES, INTRA_MODE_CONTEXT, IntraEdges, block_sad,
    block_sse, predict_intra,
};
use crate::tx::{TxSize, TxType, ftx2d, itx2d, quantize_block};
use crate::types::color::{ChromaSampling, PixelRange};
use crate::types::{
    BlockSize, EncoderConfig, EncoderStatus, Frame, FrameType, InvalidConfig, MAX_FRAME_DIM,
    MAX_FRAME_PIXELS, Packet, Pixel, Plane,
};

/// Hard per-frame encoded output cap (64 MiB) to bound allocations on
/// pathological noise inputs.
const MAX_PACKET_BYTES: usize = 64 * 1024 * 1024;

/// Maximum worker threads spawned for parallel tile encoding.
const MAX_TILE_WORKERS: usize = 16;

#[derive(Clone)]
struct RawFrame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl RawFrame {
    fn new_fallible(y_len: usize, c_len: usize) -> Option<Self> {
        let mut y = Vec::new();
        y.try_reserve_exact(y_len).ok()?;
        y.resize(y_len, 128);
        let mut u = Vec::new();
        let mut v = Vec::new();
        if c_len > 0 {
            u.try_reserve_exact(c_len).ok()?;
            u.resize(c_len, 128);
            v.try_reserve_exact(c_len).ok()?;
            v.resize(c_len, 128);
        }
        Some(Self { y, u, v })
    }
}

/// Validates encoder configuration before any large allocation.
fn validate_config(cfg: &EncoderConfig) -> Result<(), InvalidConfig> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err(InvalidConfig::ZeroDimension);
    }
    if cfg.width > MAX_FRAME_DIM || cfg.height > MAX_FRAME_DIM {
        return Err(InvalidConfig::DimensionTooLarge);
    }
    if (cfg.width as u64).saturating_mul(cfg.height as u64) > MAX_FRAME_PIXELS {
        return Err(InvalidConfig::DimensionTooLarge);
    }
    if cfg.bit_depth != 8 {
        return Err(InvalidConfig::UnsupportedBitDepth(cfg.bit_depth));
    }
    if matches!(cfg.chroma_sampling, ChromaSampling::Cs422) {
        return Err(InvalidConfig::UnsupportedChromaSampling);
    }
    if cfg.quantizer > 255 {
        return Err(InvalidConfig::InvalidQuantizer(cfg.quantizer));
    }
    if cfg.error_resilient {
        return Err(InvalidConfig::UnsupportedErrorResilient);
    }
    if !cfg.chroma_sampling.is_monochrome()
        && cfg.color_description.is_some_and(is_identity_rgb)
        && (!matches!(cfg.chroma_sampling, ChromaSampling::Cs444)
            || !matches!(cfg.pixel_range, PixelRange::Full))
    {
        return Err(InvalidConfig::InvalidColorDescription);
    }
    if cfg.bitrate < 0 {
        return Err(InvalidConfig::InvalidBitrate(cfg.bitrate));
    }
    if cfg.time_base.num == 0 || cfg.time_base.den == 0 {
        return Err(InvalidConfig::InvalidTimeBase);
    }
    if cfg.max_key_frame_interval > 0 && cfg.min_key_frame_interval > cfg.max_key_frame_interval {
        return Err(InvalidConfig::InvalidKeyFrameInterval);
    }
    Ok(())
}

/// Replicated reusable scratch buffers per tile worker to avoid heap allocation
/// in the block coding loop and large stack frames on constrained targets.
struct TileScratch {
    pred: [u8; 64 * 64],
    best_pred: [u8; 64 * 64],
    res: Box<[i64]>,
    coeffs: [i64; 32 * 32],
    quant: [i32; 32 * 32],
    dequant: [i64; 32 * 32],
    recon_res: Box<[i64]>,
    tx_tmp: Box<[i64]>,
    inter_horiz: Box<[i32]>,
}

impl TileScratch {
    fn new() -> Self {
        Self {
            pred: [0; 64 * 64],
            best_pred: [0; 64 * 64],
            res: vec![0_i64; 64 * 64].into_boxed_slice(),
            coeffs: [0; 32 * 32],
            quant: [0; 32 * 32],
            dequant: [0; 32 * 32],
            recon_res: vec![0_i64; 64 * 64].into_boxed_slice(),
            tx_tmp: vec![0_i64; 64 * 64].into_boxed_slice(),
            inter_horiz: vec![0_i32; 71 * 64].into_boxed_slice(),
        }
    }
}

/// Immutable per-frame geometry shared across parallel tile workers.
struct FrameLayout {
    vis_w: usize,
    vis_h: usize,
    padded_w: usize,
    padded_h: usize,
    vis_cw: usize,
    vis_ch: usize,
    padded_cw: usize,
    padded_ch: usize,
    mi_cols: usize,
    mi_rows: usize,
    sb_cols: usize,
    sb_rows: usize,
    sub_x: usize,
    sub_y: usize,
    mono: bool,
}

impl FrameLayout {
    #[allow(
        clippy::similar_names,
        reason = "standard visible/padded luma and chroma width/height geometry names"
    )]
    fn from_config(cfg: &EncoderConfig) -> Option<Self> {
        let vis_w = cfg.width;
        let vis_h = cfg.height;
        let mi_cols = 2 * ((vis_w.checked_add(7)?) >> 3);
        let mi_rows = 2 * ((vis_h.checked_add(7)?) >> 3);
        let sb_cols = mi_cols.checked_add(15)? / 16;
        let sb_rows = mi_rows.checked_add(15)? / 16;
        let padded_w = sb_cols.checked_mul(64)?;
        let padded_h = sb_rows.checked_mul(64)?;
        let mono = cfg.chroma_sampling.is_monochrome();
        let (sub_x, sub_y) = cfg.chroma_sampling.get_decimation().unwrap_or((1, 1));
        let (vis_cw, vis_ch, padded_cw, padded_ch) = if mono {
            (0, 0, 0, 0)
        } else {
            let cw = vis_w.div_ceil(1 << sub_x);
            let ch = vis_h.div_ceil(1 << sub_y);
            let pcw = padded_w >> sub_x;
            let pch = padded_h >> sub_y;
            (cw, ch, pcw, pch)
        };
        Some(Self {
            vis_w,
            vis_h,
            padded_w,
            padded_h,
            vis_cw,
            vis_ch,
            padded_cw,
            padded_ch,
            mi_cols,
            mi_rows,
            sb_cols,
            sb_rows,
            sub_x,
            sub_y,
            mono,
        })
    }
}

/// Returns the block size (in pixels) floor honoring `min_bs` and `4:2:0`
/// grouping invariants (minimum `8x8` for `4:2:0` so every luma block maps to
/// its own `4x4` chroma block without sub-8x8 chroma pairing).
fn effective_min_dim(cfg: &EncoderConfig) -> usize {
    let raw = match cfg.speed_settings.partition.partition_range.min {
        BlockSize::BLOCK_4X4 => 4,
        BlockSize::BLOCK_8X8 => 8,
        BlockSize::BLOCK_16X16 => 16,
        BlockSize::BLOCK_32X32 => 32,
        BlockSize::BLOCK_64X64 | BlockSize::BLOCK_128X128 => 64,
    };
    if matches!(cfg.chroma_sampling, ChromaSampling::Cs420) {
        raw.max(8)
    } else {
        raw
    }
}

fn effective_max_dim(cfg: &EncoderConfig) -> usize {
    match cfg.speed_settings.partition.partition_range.max {
        BlockSize::BLOCK_4X4 => 4,
        BlockSize::BLOCK_8X8 => 8,
        BlockSize::BLOCK_16X16 => 16,
        BlockSize::BLOCK_32X32 => 32,
        BlockSize::BLOCK_64X64 | BlockSize::BLOCK_128X128 => 64,
    }
}

fn dim_to_mi_size_log2(dim: usize) -> u8 {
    match dim {
        4 => 0,
        8 => 1,
        16 => 2,
        32 => 3,
        _ => 4,
    }
}

/// AV1 `Size_Group[MiSize]` for square blocks (Spec §8.3.2).
fn size_group_for_dim(dim: usize) -> usize {
    match dim {
        4 => 0,
        8 => 1,
        16 => 2,
        _ => 3,
    }
}

/// Computes block luma sample variance scaled down for partition decisions.
fn block_variance(plane: &[u8], stride: usize, x: usize, y: usize, dim: usize) -> u64 {
    let mut sum = 0_u64;
    let mut sum_sq = 0_u64;
    for r in 0..dim {
        let row = &plane[(y + r) * stride + x..(y + r) * stride + x + dim];
        for &px in row {
            let v = u64::from(px);
            sum += v;
            sum_sq += v * v;
        }
    }
    let n = (dim * dim) as u64;
    let mean_sq = sum_sq / n;
    let sq_mean = (sum / n) * (sum / n);
    mean_sq.saturating_sub(sq_mean)
}

/// Writes `partition` symbol for square block width `dim` using only
/// `PARTITION_NONE (0)` and `PARTITION_SPLIT (3)`.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "AV1 §5.11.4 partition coding context parameters"
)]
fn write_partition(
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    disable_cdf_update: bool,
    grid: &MiGrid,
    mi_row: usize,
    mi_col: usize,
    tile_r0: usize,
    tile_c0: usize,
    dim: usize,
    split: bool,
) {
    let bsl = match dim {
        8 => 1_usize,
        16 => 2,
        32 => 3,
        _ => 4,
    };
    let above = mi_row > tile_r0
        && grid.decoded[grid.idx(mi_row - 1, mi_col)]
        && usize::from(grid.mi_size_log2[grid.idx(mi_row - 1, mi_col)]) < bsl;
    let left = mi_col > tile_c0
        && grid.decoded[grid.idx(mi_row, mi_col - 1)]
        && usize::from(grid.mi_size_log2[grid.idx(mi_row, mi_col - 1)]) < bsl;
    let ctx = usize::from(left) * 2 + usize::from(above);
    let sym = if split { 3 } else { 0 };
    match bsl {
        1 => ec.encode_symbol(sym, &mut cdf.partition_w8[ctx], disable_cdf_update),
        2 => ec.encode_symbol(sym, &mut cdf.partition_w16[ctx], disable_cdf_update),
        3 => ec.encode_symbol(sym, &mut cdf.partition_w32[ctx], disable_cdf_update),
        _ => ec.encode_symbol(sym, &mut cdf.partition_w64[ctx], disable_cdf_update),
    }
}

/// Encodes one tile's bitstream and updates its slice of `recon`.
struct TileTask<'a> {
    cfg: &'a EncoderConfig,
    layout: &'a FrameLayout,
    src: &'a RawFrame,
    ref_frame: Option<&'a RawFrame>,
    is_intra_frame: bool,
    base_q_idx: u8,
    reduced_tx_set: bool,
    disable_cdf_update: bool,
    sb_r0: usize,
    sb_r1: usize,
    sb_c0: usize,
    sb_c1: usize,
    min_dim: usize,
    max_dim: usize,
    initial_cdf: &'a CdfContext,
}

struct TileOutput {
    bytes: Vec<u8>,
    final_cdf: CdfContext,
    recon_y: Vec<u8>,
    recon_u: Vec<u8>,
    recon_v: Vec<u8>,
    y_x0: usize,
    y_y0: usize,
    y_w: usize,
    y_h: usize,
    c_x0: usize,
    c_y0: usize,
    c_w: usize,
    c_h: usize,
}

#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "per-tile buffer allocation, superblock loop, and tile finalization"
)]
fn encode_tile(task: &TileTask<'_>) -> Result<TileOutput, EncoderStatus> {
    let layout = task.layout;
    let tile_r0 = task.sb_r0 * 16;
    let tile_r1 = (task.sb_r1 * 16).min(layout.mi_rows);
    let tile_c0 = task.sb_c0 * 16;
    let tile_c1 = (task.sb_c1 * 16).min(layout.mi_cols);
    let tile_mi_w = tile_c1.saturating_sub(tile_c0);
    let tile_mi_h = tile_r1.saturating_sub(tile_r0);

    // Tile-local pixel buffers (luma + chroma) sized to tile dimensions rounded up to 64.
    let y_x0 = task.sb_c0 * 64;
    let y_y0 = task.sb_r0 * 64;
    let y_w = (task.sb_c1 - task.sb_c0) * 64;
    let y_h = (task.sb_r1 - task.sb_r0) * 64;
    let (c_x0, c_y0, c_w, c_h) = if layout.mono {
        (0, 0, 0, 0)
    } else {
        (
            y_x0 >> layout.sub_x,
            y_y0 >> layout.sub_y,
            y_w >> layout.sub_x,
            y_h >> layout.sub_y,
        )
    };

    let mut recon_y = Vec::new();
    let y_len = y_w.checked_mul(y_h).ok_or(EncoderStatus::Failure)?;
    recon_y
        .try_reserve_exact(y_len)
        .map_err(|_| EncoderStatus::Failure)?;
    recon_y.resize(y_len, 128);

    let c_len = c_w.checked_mul(c_h).ok_or(EncoderStatus::Failure)?;
    let mut recon_u = Vec::new();
    let mut recon_v = Vec::new();
    if c_len > 0 {
        recon_u
            .try_reserve_exact(c_len)
            .map_err(|_| EncoderStatus::Failure)?;
        recon_u.resize(c_len, 128);
        recon_v
            .try_reserve_exact(c_len)
            .map_err(|_| EncoderStatus::Failure)?;
        recon_v.resize(c_len, 128);
    }

    let mut grid = MiGrid::new_fallible(tile_mi_w, tile_mi_h).ok_or(EncoderStatus::Failure)?;
    let mut above_level = [
        vec![0_u8; tile_mi_w],
        vec![0_u8; tile_mi_w],
        vec![0_u8; tile_mi_w],
    ];
    let mut left_level = [
        vec![0_u8; tile_mi_h],
        vec![0_u8; tile_mi_h],
        vec![0_u8; tile_mi_h],
    ];
    let mut above_dc = [
        vec![0_u8; tile_mi_w],
        vec![0_u8; tile_mi_w],
        vec![0_u8; tile_mi_w],
    ];
    let mut left_dc = [
        vec![0_u8; tile_mi_h],
        vec![0_u8; tile_mi_h],
        vec![0_u8; tile_mi_h],
    ];

    let mut cdf = task.initial_cdf.clone();
    let mut ec = EcWriter::with_capacity(4096, MAX_PACKET_BYTES);
    let mut scratch = Box::new(TileScratch::new());
    let lossless = task.base_q_idx == 0;
    let modes = if task.cfg.speed_settings.preset >= 9 {
        FAST_INTRA_MODES
    } else {
        ALL_BASIC_INTRA_MODES
    };
    let var_threshold = u64::from(task.base_q_idx).saturating_mul(2) + 80;
    let search_range_pel: i16 = if task.cfg.speed_settings.preset >= 9 {
        16
    } else {
        32
    };

    let ctx = TileEncodeCtx {
        task,
        tile_mi_w,
        tile_mi_h,
        y_x0,
        y_y0,
        y_w,
        y_h,
        c_x0,
        c_y0,
        c_w,
        c_h,
        lossless,
        modes,
        var_threshold,
        search_range_pel,
    };

    for sb_r in task.sb_r0..task.sb_r1 {
        for sb_c in task.sb_c0..task.sb_c1 {
            let local_r = sb_r * 16 - tile_r0;
            let local_c = sb_c * 16 - tile_c0;
            encode_partition(
                &ctx,
                &mut ec,
                &mut cdf,
                &mut grid,
                &mut above_level,
                &mut left_level,
                &mut above_dc,
                &mut left_dc,
                &mut recon_y,
                &mut recon_u,
                &mut recon_v,
                &mut scratch,
                local_r,
                local_c,
                64,
            );
        }
    }

    let bytes = ec.finish().ok_or(EncoderStatus::Failure)?;
    Ok(TileOutput {
        bytes,
        final_cdf: cdf,
        recon_y,
        recon_u,
        recon_v,
        y_x0,
        y_y0,
        y_w,
        y_h,
        c_x0,
        c_y0,
        c_w,
        c_h,
    })
}

struct TileEncodeCtx<'a, 'b> {
    task: &'a TileTask<'b>,
    tile_mi_w: usize,
    tile_mi_h: usize,
    y_x0: usize,
    y_y0: usize,
    y_w: usize,
    y_h: usize,
    c_x0: usize,
    c_y0: usize,
    c_w: usize,
    c_h: usize,
    lossless: bool,
    modes: &'static [u8],
    var_threshold: u64,
    search_range_pel: i16,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn encode_partition(
    ctx: &TileEncodeCtx<'_, '_>,
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    grid: &mut MiGrid,
    above_level: &mut [Vec<u8>; 3],
    left_level: &mut [Vec<u8>; 3],
    above_dc: &mut [Vec<u8>; 3],
    left_dc: &mut [Vec<u8>; 3],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    scratch: &mut TileScratch,
    mi_r: usize,
    mi_c: usize,
    dim: usize,
) {
    if mi_r >= ctx.tile_mi_h || mi_c >= ctx.tile_mi_w {
        return;
    }
    let b4 = dim / 4;
    let hb4 = b4 / 2;
    let has_rows = mi_r + hb4 < ctx.tile_mi_h;
    let has_cols = mi_c + hb4 < ctx.tile_mi_w;

    if dim == 4 {
        encode_block(
            ctx,
            ec,
            cdf,
            grid,
            above_level,
            left_level,
            above_dc,
            left_dc,
            recon_y,
            recon_u,
            recon_v,
            scratch,
            mi_r,
            mi_c,
            4,
        );
        return;
    }

    let forced_split = !has_rows || !has_cols || dim > ctx.task.max_dim;
    let can_split = dim > ctx.task.min_dim && !(ctx.lossless && dim == 8);

    let split = if forced_split {
        true
    } else if !can_split {
        false
    } else {
        let gx = ctx.y_x0 + mi_c * 4;
        let gy = ctx.y_y0 + mi_r * 4;
        let var = block_variance(&ctx.task.src.y, ctx.task.layout.padded_w, gx, gy, dim);
        var > ctx.var_threshold
    };

    // Per AV1 Spec §5.11.4:
    // - has_rows && has_cols => `partition`
    // - has_cols && !has_rows => `split_or_horz` (0=HORZ, 1=SPLIT)
    // - has_rows && !has_cols => `split_or_vert` (0=VERT, 1=SPLIT)
    // - !has_rows && !has_cols => implicit PARTITION_SPLIT (no symbol)
    if has_rows && has_cols {
        write_partition(
            ec,
            cdf,
            ctx.task.disable_cdf_update,
            grid,
            mi_r,
            mi_c,
            0,
            0,
            dim,
            split,
        );
    } else if has_cols {
        write_edge_partition_split(
            ec,
            cdf,
            ctx.task.disable_cdf_update,
            grid,
            mi_r,
            mi_c,
            dim,
            false,
            split,
        );
    } else if has_rows {
        write_edge_partition_split(
            ec,
            cdf,
            ctx.task.disable_cdf_update,
            grid,
            mi_r,
            mi_c,
            dim,
            true,
            split,
        );
    }

    if split {
        let half = dim / 2;
        let hb4 = half / 4;
        encode_partition(
            ctx,
            ec,
            cdf,
            grid,
            above_level,
            left_level,
            above_dc,
            left_dc,
            recon_y,
            recon_u,
            recon_v,
            scratch,
            mi_r,
            mi_c,
            half,
        );
        encode_partition(
            ctx,
            ec,
            cdf,
            grid,
            above_level,
            left_level,
            above_dc,
            left_dc,
            recon_y,
            recon_u,
            recon_v,
            scratch,
            mi_r,
            mi_c + hb4,
            half,
        );
        encode_partition(
            ctx,
            ec,
            cdf,
            grid,
            above_level,
            left_level,
            above_dc,
            left_dc,
            recon_y,
            recon_u,
            recon_v,
            scratch,
            mi_r + hb4,
            mi_c,
            half,
        );
        encode_partition(
            ctx,
            ec,
            cdf,
            grid,
            above_level,
            left_level,
            above_dc,
            left_dc,
            recon_y,
            recon_u,
            recon_v,
            scratch,
            mi_r + hb4,
            mi_c + hb4,
            half,
        );
    } else {
        encode_block(
            ctx,
            ec,
            cdf,
            grid,
            above_level,
            left_level,
            above_dc,
            left_dc,
            recon_y,
            recon_u,
            recon_v,
            scratch,
            mi_r,
            mi_c,
            dim,
        );
    }
}

/// Binary edge partition syntax (`split_or_horz` when `!has_cols && has_rows`,
/// `split_or_vert` when `has_cols && !has_rows`), AV1 Spec §5.11.4.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "AV1 §5.11.4 edge partition split CDF context inputs"
)]
fn write_edge_partition_split(
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    disable_cdf_update: bool,
    grid: &MiGrid,
    mi_row: usize,
    mi_col: usize,
    dim: usize,
    is_right_edge: bool, // true => split_or_horz; false => split_or_vert
    split: bool,
) {
    let bsl = match dim {
        8 => 1_usize,
        16 => 2,
        32 => 3,
        _ => 4,
    };
    let above = mi_row > 0
        && grid.decoded[grid.idx(mi_row - 1, mi_col)]
        && usize::from(grid.mi_size_log2[grid.idx(mi_row - 1, mi_col)]) < bsl;
    let left = mi_col > 0
        && grid.decoded[grid.idx(mi_row, mi_col - 1)]
        && usize::from(grid.mi_size_log2[grid.idx(mi_row, mi_col - 1)]) < bsl;
    let ctx = usize::from(left) * 2 + usize::from(above);
    let pcdf: &[u16] = match bsl {
        1 => &cdf.partition_w8[ctx],
        2 => &cdf.partition_w16[ctx],
        3 => &cdf.partition_w32[ctx],
        _ => &cdf.partition_w64[ctx],
    };
    // Exact spec §5.11.4 psum calculation!
    let mut psum = 0_u32;
    let n = pcdf.len() - 1;
    let mut prev = 0_u32;
    for (i, &c_val) in pcdf[..n].iter().enumerate() {
        let cur = u32::from(c_val);
        let p = cur.saturating_sub(prev);
        prev = cur;
        // Partition enum values: 0=NONE, 1=HORZ, 2=VERT, 3=SPLIT, 4=HORZ_A, 5=HORZ_B, 6=VERT_A, 7=VERT_B, 8=HORZ_4, 9=VERT_4
        let is_split_side = if is_right_edge {
            // split_or_vert (has_rows && !has_cols)
            matches!(i, 1 | 3 | 4 | 5 | 6 | 8)
        } else {
            // split_or_horz (has_cols && !has_rows)
            matches!(i, 2 | 3 | 4 | 6 | 7 | 9)
        };
        if is_split_side {
            psum += p;
        }
    }
    let split_or_other_prob = (32768_u32.saturating_sub(psum)).min(32768) as u16;
    let binary_cdf = [split_or_other_prob, 32768, 0];
    // symbol 0 = HORZ/VERT (no split), symbol 1 = SPLIT.
    let _ = disable_cdf_update;
    ec.encode_symbol_no_update(usize::from(split), &binary_cdf);
}

#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "encodes one square transform block using tile-local scratch and CDF state"
)]
fn encode_transform_block(
    ctx: &TileEncodeCtx<'_, '_>,
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    above_level: &mut [u8],
    left_level: &mut [u8],
    above_dc: &mut [u8],
    left_dc: &mut [u8],
    plane_idx: usize,
    src_plane: &[u8],
    src_stride: usize,
    recon_plane: &mut [u8],
    recon_stride: usize,
    gx: usize,
    gy: usize,
    lx: usize,
    ly: usize,
    x4: usize,
    y4: usize,
    max_x4: usize,
    max_y4: usize,
    tx_sz: TxSize,
    tx_type: TxType,
    y_mode: usize,
    is_inter: bool,
    bw_eq_txw: bool,
    write_symbols: bool,
    scratch: &mut TileScratch,
) {
    let dim = tx_sz.dim();
    let eob_dim = tx_sz.eob_dim();
    let seg_eob = tx_sz.seg_eob();
    let scan = crate::coeffs::scan_for_tx_size(tx_sz);

    for r in 0..dim {
        let srow = &src_plane[(gy + r) * src_stride + gx..(gy + r) * src_stride + gx + dim];
        let prow = &scratch.pred[r * dim..(r + 1) * dim];
        let drow = &mut scratch.res[r * dim..(r + 1) * dim];
        for ((d, &s), &p) in drow.iter_mut().zip(srow.iter()).zip(prow.iter()) {
            *d = i64::from(s) - i64::from(p);
        }
    }

    ftx2d(
        &scratch.res[..dim * dim],
        tx_sz,
        tx_type,
        ctx.lossless,
        &mut scratch.tx_tmp[..dim * dim],
        &mut scratch.coeffs[..seg_eob],
    );
    let eob = quantize_block(
        &scratch.coeffs[..seg_eob],
        tx_sz,
        ctx.task.base_q_idx,
        scan,
        ctx.lossless,
        is_inter,
        &mut scratch.quant[..seg_eob],
        &mut scratch.dequant[..seg_eob],
    );

    if write_symbols {
        write_coeffs(
            ec,
            cdf,
            ctx.task.disable_cdf_update,
            plane_idx,
            x4,
            y4,
            max_x4,
            max_y4,
            bw_eq_txw,
            tx_sz,
            tx_type,
            y_mode,
            is_inter,
            ctx.task.reduced_tx_set,
            ctx.lossless,
            &scratch.quant[..seg_eob],
            eob,
            above_level,
            left_level,
            above_dc,
            left_dc,
        );
    }

    if eob > 0 {
        itx2d(
            &scratch.dequant[..eob_dim * eob_dim],
            tx_sz,
            tx_type,
            ctx.lossless,
            &mut scratch.recon_res[..dim * dim],
        );
        for r in 0..dim {
            let dst =
                &mut recon_plane[(ly + r) * recon_stride + lx..(ly + r) * recon_stride + lx + dim];
            let prow = &scratch.pred[r * dim..(r + 1) * dim];
            let rrow = &scratch.recon_res[r * dim..(r + 1) * dim];
            for ((out, &p), &rv) in dst.iter_mut().zip(prow.iter()).zip(rrow.iter()) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    *out = (i64::from(p) + rv).clamp(0, 255) as u8;
                }
            }
        }
    } else {
        for r in 0..dim {
            let dst =
                &mut recon_plane[(ly + r) * recon_stride + lx..(ly + r) * recon_stride + lx + dim];
            dst.copy_from_slice(&scratch.pred[r * dim..(r + 1) * dim]);
        }
    }
}

/// Normative AV1 Spec §5.11.40 `compute_tx_type` for chroma planes.
fn chroma_tx_type(tx_sz: TxSize, uv_mode: u8, is_inter: bool, lossless: bool) -> TxType {
    if lossless || is_inter || tx_sz >= TxSize::Tx32x32 {
        return TxType::DctDct;
    }
    match uv_mode {
        1 | 5 | 8 | 10 => TxType::AdstDct, // V, D113, D67, SMOOTH_V
        2 | 6 | 7 | 11 => TxType::DctAdst, // H, D157, D203, SMOOTH_H
        4 | 9 | 12 => TxType::AdstAdst,    // D135, SMOOTH, PAETH
        _ => TxType::DctDct,               // DC, D45, CFL
    }
}

/// Checks if a block skips all residual planes (returns `true` if skip=1).
#[allow(clippy::too_many_arguments)]
fn test_block_all_zero(
    ctx: &TileEncodeCtx<'_, '_>,
    tx_sz: TxSize,
    tx_type: TxType,
    src_y: &[u8],
    src_stride: usize,
    gx: usize,
    gy: usize,
    pred: &[u8],
    is_inter: bool,
    scratch: &mut TileScratch,
) -> bool {
    if ctx.lossless {
        return false;
    }
    let dim = tx_sz.dim();
    let seg_eob = tx_sz.seg_eob();
    let scan = crate::coeffs::scan_for_tx_size(tx_sz);
    for r in 0..dim {
        let srow = &src_y[(gy + r) * src_stride + gx..(gy + r) * src_stride + gx + dim];
        let prow = &pred[r * dim..(r + 1) * dim];
        let drow = &mut scratch.res[r * dim..(r + 1) * dim];
        for ((d, &s), &p) in drow.iter_mut().zip(srow.iter()).zip(prow.iter()) {
            *d = i64::from(s) - i64::from(p);
        }
    }
    ftx2d(
        &scratch.res[..dim * dim],
        tx_sz,
        tx_type,
        false,
        &mut scratch.tx_tmp[..dim * dim],
        &mut scratch.coeffs[..seg_eob],
    );
    let eob = quantize_block(
        &scratch.coeffs[..seg_eob],
        tx_sz,
        ctx.task.base_q_idx,
        scan,
        false,
        is_inter,
        &mut scratch.quant[..seg_eob],
        &mut scratch.dequant[..seg_eob],
    );
    eob == 0
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "encodes one intra/inter coding block with skip check and chroma transforms"
)]
fn encode_block(
    ctx: &TileEncodeCtx<'_, '_>,
    ec: &mut EcWriter,
    cdf: &mut CdfContext,
    grid: &mut MiGrid,
    above_level: &mut [Vec<u8>; 3],
    left_level: &mut [Vec<u8>; 3],
    above_dc: &mut [Vec<u8>; 3],
    left_dc: &mut [Vec<u8>; 3],
    recon_y: &mut [u8],
    recon_u: &mut [u8],
    recon_v: &mut [u8],
    scratch: &mut TileScratch,
    mi_r: usize,
    mi_c: usize,
    dim: usize,
) {
    let layout = ctx.task.layout;
    let b4 = dim / 4;
    let gx = ctx.y_x0 + mi_c * 4;
    let gy = ctx.y_y0 + mi_r * 4;
    let lx = mi_c * 4;
    let ly = mi_r * 4;
    let max_x = ctx.y_w.saturating_sub(1);
    let max_y = ctx.y_h.saturating_sub(1);
    let have_above = mi_r > 0;
    let have_left = mi_c > 0;
    let have_above_right =
        have_above && mi_c + b4 < ctx.tile_mi_w && grid.decoded[grid.idx(mi_r - 1, mi_c + b4)];
    let have_below_left =
        have_left && mi_r + b4 < ctx.tile_mi_h && grid.decoded[grid.idx(mi_r + b4, mi_c - 1)];

    // Select best basic intra mode by SSE.
    let y_edges = IntraEdges::from_plane(
        recon_y,
        ctx.y_w,
        max_x,
        max_y,
        lx,
        ly,
        dim,
        have_above,
        have_left,
        have_above_right,
        have_below_left,
    );
    let mut best_intra_mode = DC_PRED;
    let mut best_intra_sse = u64::MAX;
    for &m in ctx.modes {
        predict_intra(&y_edges, m, dim, &mut scratch.pred[..dim * dim]);
        let sse = block_sse(
            &ctx.task.src.y[gy * layout.padded_w + gx..],
            layout.padded_w,
            &scratch.pred[..dim * dim],
            dim,
        );
        if sse < best_intra_sse {
            best_intra_sse = sse;
            best_intra_mode = m;
        }
    }

    // Decide intra vs inter on inter frames.
    let mut is_inter = false;
    let mut inter_mode = GLOBALMV;
    let mut inter_mv: Mv = [0, 0];
    let mut chosen_ref_mv_idx = 0_usize;
    let mut mv_stack_opt = None;

    if !ctx.task.is_intra_frame
        && let Some(ref_f) = ctx.task.ref_frame
    {
        let mv_stack = find_mv_stack(
            grid,
            mi_r,
            mi_c,
            b4,
            0,
            ctx.tile_mi_h,
            0,
            ctx.tile_mi_w,
            ctx.task.sb_r0 * 16,
            ctx.task.sb_c0 * 16,
            layout.mi_rows,
            layout.mi_cols,
        );
        // Evaluate GLOBALMV=(0,0) first.
        predict_inter(
            &ref_f.y,
            layout.padded_w,
            layout.vis_w,
            layout.vis_h,
            gx,
            gy,
            dim,
            [0, 0],
            0,
            &mut scratch.inter_horiz,
            &mut scratch.pred[..dim * dim],
        );
        let zero_sse = block_sse(
            &ctx.task.src.y[gy * layout.padded_w + gx..],
            layout.padded_w,
            &scratch.pred[..dim * dim],
            dim,
        );
        let mut best_inter_sse = zero_sse;
        let mut best_imode = GLOBALMV;
        let mut best_mv: Mv = [0, 0];
        let mut best_drl = 0_usize;

        // Evaluate NEARESTMV if available and different from (0,0).
        if mv_stack.num_found > 0 && mv_stack.stack[0] != [0, 0] {
            let mv0 = mv_stack.stack[0];
            predict_inter(
                &ref_f.y,
                layout.padded_w,
                layout.vis_w,
                layout.vis_h,
                gx,
                gy,
                dim,
                mv0,
                0,
                &mut scratch.inter_horiz,
                &mut scratch.pred[..dim * dim],
            );
            let sse = block_sse(
                &ctx.task.src.y[gy * layout.padded_w + gx..],
                layout.padded_w,
                &scratch.pred[..dim * dim],
                dim,
            );
            if sse < best_inter_sse {
                best_inter_sse = sse;
                best_imode = NEARESTMV;
                best_mv = mv0;
                best_drl = 0;
            }
        }

        // Run diamond + half-pel motion search when zero/nearest residual is significant.
        let avg_sad_hint = block_sad(
            &ctx.task.src.y[gy * layout.padded_w + gx..],
            layout.padded_w,
            &scratch.pred[..dim * dim],
            dim,
        );
        if avg_sad_hint > (dim * dim) as u64 {
            let pred_mv = if mv_stack.num_found > 0 {
                mv_stack.stack[0]
            } else {
                [0, 0]
            };
            let (cand_mv, _) = search_mv(
                &ctx.task.src.y,
                layout.padded_w,
                &ref_f.y,
                layout.padded_w,
                layout.vis_w,
                layout.vis_h,
                gx,
                gy,
                dim,
                pred_mv,
                ctx.search_range_pel,
                &mut scratch.inter_horiz,
                &mut scratch.pred[..dim * dim],
            );
            if cand_mv != best_mv && cand_mv != pred_mv && (cand_mv[0] != 0 || cand_mv[1] != 0) {
                predict_inter(
                    &ref_f.y,
                    layout.padded_w,
                    layout.vis_w,
                    layout.vis_h,
                    gx,
                    gy,
                    dim,
                    cand_mv,
                    0,
                    &mut scratch.inter_horiz,
                    &mut scratch.pred[..dim * dim],
                );
                let sse = block_sse(
                    &ctx.task.src.y[gy * layout.padded_w + gx..],
                    layout.padded_w,
                    &scratch.pred[..dim * dim],
                    dim,
                );
                // Small penalty for signaling NEWMV bits.
                let penalty = (dim * dim) as u64 * 4;
                if sse.saturating_add(penalty) < best_inter_sse {
                    best_inter_sse = sse;
                    best_imode = NEWMV;
                    best_mv = cand_mv;
                    best_drl = 0;
                }
            }
        }

        if best_inter_sse <= best_intra_sse {
            is_inter = true;
            inter_mode = best_imode;
            inter_mv = best_mv;
            chosen_ref_mv_idx = best_drl;
        }
        mv_stack_opt = Some(mv_stack);
    }

    let y_tx_sz = if ctx.lossless {
        TxSize::Tx4x4
    } else {
        TxSize::from_log2(dim.trailing_zeros() as usize)
    };

    // Prepare luma prediction in `scratch.best_pred`.
    if is_inter {
        if let Some(ref_f) = ctx.task.ref_frame {
            predict_inter(
                &ref_f.y,
                layout.padded_w,
                layout.vis_w,
                layout.vis_h,
                gx,
                gy,
                dim,
                inter_mv,
                0,
                &mut scratch.inter_horiz,
                &mut scratch.best_pred[..dim * dim],
            );
        }
    } else {
        predict_intra(
            &y_edges,
            best_intra_mode,
            dim,
            &mut scratch.best_pred[..dim * dim],
        );
    }

    // Decide skip flag (for inter, check luma & chroma zero; for intra, check luma zero and chroma zero).
    let mut skip = if ctx.lossless {
        false
    } else {
        let dim_sq = dim * dim;
        let seg_eob = y_tx_sz.seg_eob();
        let scan = crate::coeffs::scan_for_tx_size(y_tx_sz);
        for r in 0..dim {
            let srow = &ctx.task.src.y
                [(gy + r) * layout.padded_w + gx..(gy + r) * layout.padded_w + gx + dim];
            let prow = &scratch.best_pred[r * dim..(r + 1) * dim];
            let drow = &mut scratch.res[r * dim..(r + 1) * dim];
            for ((d, &s), &p) in drow.iter_mut().zip(srow.iter()).zip(prow.iter()) {
                *d = i64::from(s) - i64::from(p);
            }
        }
        ftx2d(
            &scratch.res[..dim_sq],
            y_tx_sz,
            TxType::DctDct,
            false,
            &mut scratch.tx_tmp[..dim_sq],
            &mut scratch.coeffs[..seg_eob],
        );
        quantize_block(
            &scratch.coeffs[..seg_eob],
            y_tx_sz,
            ctx.task.base_q_idx,
            scan,
            false,
            is_inter,
            &mut scratch.quant[..seg_eob],
            &mut scratch.dequant[..seg_eob],
        ) == 0
    };
    // For simplicity and guaranteed zero-chroma match when skipping, also check chroma when !mono.
    if skip && !layout.mono {
        let c_dim = dim >> layout.sub_x;
        let c_gx = ctx.c_x0 + ((mi_c * 4) >> layout.sub_x);
        let c_gy = ctx.c_y0 + ((mi_r * 4) >> layout.sub_y);
        let c_lx = (mi_c * 4) >> layout.sub_x;
        let c_ly = (mi_r * 4) >> layout.sub_y;
        let c_tx_sz = if ctx.lossless {
            TxSize::Tx4x4
        } else {
            TxSize::from_log2(c_dim.trailing_zeros() as usize)
        };
        if c_dim <= 32 {
            let mut c_pred = [0_u8; 32 * 32];
            for (plane_idx, src_c, recon_c) in [
                (1_usize, &ctx.task.src.u, &recon_u[..]),
                (2_usize, &ctx.task.src.v, &recon_v[..]),
            ] {
                if is_inter {
                    if let Some(ref_f) = ctx.task.ref_frame {
                        let ref_c = if plane_idx == 1 { &ref_f.u } else { &ref_f.v };
                        predict_inter(
                            ref_c,
                            layout.padded_cw,
                            layout.vis_cw,
                            layout.vis_ch,
                            c_gx,
                            c_gy,
                            c_dim,
                            inter_mv,
                            u32::from(layout.sub_x != 0),
                            &mut scratch.inter_horiz,
                            &mut c_pred[..c_dim * c_dim],
                        );
                    }
                } else {
                    let c_edges = IntraEdges::from_plane(
                        recon_c,
                        ctx.c_w,
                        ctx.c_w.saturating_sub(1),
                        ctx.c_h.saturating_sub(1),
                        c_lx,
                        c_ly,
                        c_dim,
                        have_above,
                        have_left,
                        have_above_right,
                        have_below_left,
                    );
                    predict_intra(
                        &c_edges,
                        best_intra_mode,
                        c_dim,
                        &mut c_pred[..c_dim * c_dim],
                    );
                }
                let c_tx_type = chroma_tx_type(c_tx_sz, best_intra_mode, is_inter, ctx.lossless);
                if !test_block_all_zero(
                    ctx,
                    c_tx_sz,
                    c_tx_type,
                    src_c,
                    layout.padded_cw,
                    c_gx,
                    c_gy,
                    &c_pred[..c_dim * c_dim],
                    is_inter,
                    scratch,
                ) {
                    skip = false;
                    break;
                }
            }
        } else {
            // 64x64 chroma in 4:4:4: don't skip conservatively to stay exact.
            skip = false;
        }
    }

    // Write `skip` CDF symbol.
    let skip_ctx = usize::from(have_above && grid.skip[grid.idx(mi_r - 1, mi_c)] != 0)
        + usize::from(have_left && grid.skip[grid.idx(mi_r, mi_c - 1)] != 0);
    ec.encode_symbol(
        usize::from(skip),
        &mut cdf.skip[skip_ctx],
        ctx.task.disable_cdf_update,
    );

    let y_mode_stored: u8;
    let ref_stored: u8;
    let mv_stored: Mv;

    if ctx.task.is_intra_frame {
        // intra_frame_mode_info()
        let above_m = if have_above {
            grid.y_mode[grid.idx(mi_r - 1, mi_c)] as usize
        } else {
            DC_PRED as usize
        };
        let left_m = if have_left {
            grid.y_mode[grid.idx(mi_r, mi_c - 1)] as usize
        } else {
            DC_PRED as usize
        };
        let actx = INTRA_MODE_CONTEXT[above_m];
        let lctx = INTRA_MODE_CONTEXT[left_m];
        ec.encode_symbol(
            best_intra_mode as usize,
            &mut cdf.intra_frame_y_mode[actx][lctx],
            ctx.task.disable_cdf_update,
        );
        if dim >= 8 && crate::intra::is_directional(best_intra_mode) {
            ec.encode_symbol(
                3, // angle_delta = 0
                &mut cdf.angle_delta[best_intra_mode as usize - 1],
                ctx.task.disable_cdf_update,
            );
        }
        if !layout.mono {
            let cfl_allowed =
                (ctx.lossless && (dim >> layout.sub_x) == 4) || (!ctx.lossless && dim <= 32);
            if cfl_allowed {
                ec.encode_symbol(
                    best_intra_mode as usize,
                    &mut cdf.uv_mode_cfl_allowed[best_intra_mode as usize],
                    ctx.task.disable_cdf_update,
                );
            } else {
                ec.encode_symbol(
                    best_intra_mode as usize,
                    &mut cdf.uv_mode_cfl_not_allowed[best_intra_mode as usize],
                    ctx.task.disable_cdf_update,
                );
            }
            if dim >= 8 && crate::intra::is_directional(best_intra_mode) {
                ec.encode_symbol(
                    3,
                    &mut cdf.angle_delta[best_intra_mode as usize - 1],
                    ctx.task.disable_cdf_update,
                );
            }
        }
        y_mode_stored = best_intra_mode;
        ref_stored = INTRA_FRAME;
        mv_stored = [0, 0];
    } else {
        // inter_frame_mode_info()
        let above_intra = !have_above || grid.ref_frame[grid.idx(mi_r - 1, mi_c)] == INTRA_FRAME;
        let left_intra = !have_left || grid.ref_frame[grid.idx(mi_r, mi_c - 1)] == INTRA_FRAME;
        let is_inter_ctx = if have_above && have_left {
            if left_intra && above_intra {
                3
            } else {
                usize::from(left_intra || above_intra)
            }
        } else if have_above || have_left {
            2 * usize::from(if have_above { above_intra } else { left_intra })
        } else {
            0
        };
        ec.encode_symbol(
            usize::from(is_inter),
            &mut cdf.is_inter[is_inter_ctx],
            ctx.task.disable_cdf_update,
        );

        if is_inter {
            // read_ref_frames() for SINGLE_REFERENCE -> LAST_FRAME (p1=0, p3=0, p4=0).
            let fwd_cnt =
                u8::from(have_above && grid.ref_frame[grid.idx(mi_r - 1, mi_c)] == LAST_FRAME)
                    + u8::from(have_left && grid.ref_frame[grid.idx(mi_r, mi_c - 1)] == LAST_FRAME);
            let ref_ctx = if fwd_cnt > 0 { 2 } else { 1 };
            ec.encode_symbol(
                0,
                &mut cdf.single_ref[ref_ctx][0],
                ctx.task.disable_cdf_update,
            );
            ec.encode_symbol(
                0,
                &mut cdf.single_ref[ref_ctx][2],
                ctx.task.disable_cdf_update,
            );
            ec.encode_symbol(
                0,
                &mut cdf.single_ref[ref_ctx][3],
                ctx.task.disable_cdf_update,
            );

            let mv_stack = mv_stack_opt.unwrap_or(find_mv_stack(
                grid,
                mi_r,
                mi_c,
                b4,
                0,
                ctx.tile_mi_h,
                0,
                ctx.tile_mi_w,
                ctx.task.sb_r0 * 16,
                ctx.task.sb_c0 * 16,
                layout.mi_rows,
                layout.mi_cols,
            ));
            match inter_mode {
                NEWMV => {
                    ec.encode_symbol(
                        0,
                        &mut cdf.new_mv[mv_stack.new_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    if mv_stack.num_found > 1 {
                        ec.encode_symbol(
                            0,
                            &mut cdf.drl_mode[mv_stack.drl_ctx[0]],
                            ctx.task.disable_cdf_update,
                        );
                    }
                    let pred_mv = if mv_stack.num_found > 0 {
                        mv_stack.stack[0]
                    } else {
                        [0, 0]
                    };
                    let diff = [inter_mv[0] - pred_mv[0], inter_mv[1] - pred_mv[1]];
                    write_mv_diff(ec, cdf, ctx.task.disable_cdf_update, diff);
                }
                GLOBALMV => {
                    ec.encode_symbol(
                        1,
                        &mut cdf.new_mv[mv_stack.new_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    ec.encode_symbol(
                        0,
                        &mut cdf.zero_mv[mv_stack.zero_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                }
                NEARESTMV => {
                    ec.encode_symbol(
                        1,
                        &mut cdf.new_mv[mv_stack.new_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    ec.encode_symbol(
                        1,
                        &mut cdf.zero_mv[mv_stack.zero_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    ec.encode_symbol(
                        0,
                        &mut cdf.ref_mv[mv_stack.ref_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                }
                _ => {
                    // NEARMV fallback
                    let _ = chosen_ref_mv_idx;
                    ec.encode_symbol(
                        1,
                        &mut cdf.new_mv[mv_stack.new_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    ec.encode_symbol(
                        1,
                        &mut cdf.zero_mv[mv_stack.zero_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    ec.encode_symbol(
                        1,
                        &mut cdf.ref_mv[mv_stack.ref_mv_ctx],
                        ctx.task.disable_cdf_update,
                    );
                    if mv_stack.num_found > 2 {
                        ec.encode_symbol(
                            0,
                            &mut cdf.drl_mode[mv_stack.drl_ctx[1]],
                            ctx.task.disable_cdf_update,
                        );
                    }
                }
            }
            y_mode_stored = if inter_mode == NEARMV {
                NEARMV
            } else {
                inter_mode
            };
            ref_stored = LAST_FRAME;
            mv_stored = inter_mv;
        } else {
            // intra_block_mode_info()
            let sg = size_group_for_dim(dim);
            ec.encode_symbol(
                best_intra_mode as usize,
                &mut cdf.y_mode[sg],
                ctx.task.disable_cdf_update,
            );
            if dim >= 8 && crate::intra::is_directional(best_intra_mode) {
                ec.encode_symbol(
                    3,
                    &mut cdf.angle_delta[best_intra_mode as usize - 1],
                    ctx.task.disable_cdf_update,
                );
            }
            if !layout.mono {
                let cfl_allowed =
                    (ctx.lossless && (dim >> layout.sub_x) == 4) || (!ctx.lossless && dim <= 32);
                if cfl_allowed {
                    ec.encode_symbol(
                        best_intra_mode as usize,
                        &mut cdf.uv_mode_cfl_allowed[best_intra_mode as usize],
                        ctx.task.disable_cdf_update,
                    );
                } else {
                    ec.encode_symbol(
                        best_intra_mode as usize,
                        &mut cdf.uv_mode_cfl_not_allowed[best_intra_mode as usize],
                        ctx.task.disable_cdf_update,
                    );
                }
                if dim >= 8 && crate::intra::is_directional(best_intra_mode) {
                    ec.encode_symbol(
                        3,
                        &mut cdf.angle_delta[best_intra_mode as usize - 1],
                        ctx.task.disable_cdf_update,
                    );
                }
            }
            y_mode_stored = best_intra_mode;
            ref_stored = INTRA_FRAME;
            mv_stored = [0, 0];
        }
    }

    // Residual coding + reconstruction.
    if skip {
        // Copy prediction directly into recon planes and clear level/dc contexts.
        for r in 0..dim {
            recon_y[(ly + r) * ctx.y_w + lx..(ly + r) * ctx.y_w + lx + dim]
                .copy_from_slice(&scratch.best_pred[r * dim..(r + 1) * dim]);
        }
        for i in 0..b4 {
            if mi_c + i < above_level[0].len() {
                above_level[0][mi_c + i] = 0;
                above_dc[0][mi_c + i] = 0;
            }
            if mi_r + i < left_level[0].len() {
                left_level[0][mi_r + i] = 0;
                left_dc[0][mi_r + i] = 0;
            }
        }
        if !layout.mono {
            let c_dim = dim >> layout.sub_x;
            let c_lx = lx >> layout.sub_x;
            let c_ly = ly >> layout.sub_y;
            let cx4 = mi_c >> layout.sub_x;
            let cy4 = mi_r >> layout.sub_y;
            let cb4 = (b4 >> layout.sub_x).max(1);
            let c_gx = ctx.c_x0 + c_lx;
            let c_gy = ctx.c_y0 + c_ly;
            for plane_idx in 1..=2 {
                let recon_c = if plane_idx == 1 {
                    &mut *recon_u
                } else {
                    &mut *recon_v
                };
                if is_inter {
                    if let Some(ref_f) = ctx.task.ref_frame {
                        let ref_c = if plane_idx == 1 { &ref_f.u } else { &ref_f.v };
                        predict_inter(
                            ref_c,
                            layout.padded_cw,
                            layout.vis_cw,
                            layout.vis_ch,
                            c_gx,
                            c_gy,
                            c_dim,
                            inter_mv,
                            u32::from(layout.sub_x != 0),
                            &mut scratch.inter_horiz,
                            &mut scratch.pred[..c_dim * c_dim],
                        );
                    }
                } else {
                    let c_edges = IntraEdges::from_plane(
                        recon_c,
                        ctx.c_w,
                        ctx.c_w.saturating_sub(1),
                        ctx.c_h.saturating_sub(1),
                        c_lx,
                        c_ly,
                        c_dim,
                        have_above,
                        have_left,
                        have_above_right,
                        have_below_left,
                    );
                    predict_intra(
                        &c_edges,
                        best_intra_mode,
                        c_dim,
                        &mut scratch.pred[..c_dim * c_dim],
                    );
                }
                for r in 0..c_dim {
                    recon_c[(c_ly + r) * ctx.c_w + c_lx..(c_ly + r) * ctx.c_w + c_lx + c_dim]
                        .copy_from_slice(&scratch.pred[r * c_dim..(r + 1) * c_dim]);
                }
                for i in 0..cb4 {
                    if cx4 + i < above_level[plane_idx].len() {
                        above_level[plane_idx][cx4 + i] = 0;
                        above_dc[plane_idx][cx4 + i] = 0;
                    }
                    if cy4 + i < left_level[plane_idx].len() {
                        left_level[plane_idx][cy4 + i] = 0;
                        left_dc[plane_idx][cy4 + i] = 0;
                    }
                }
            }
        }
    } else {
        // Luma transform(s): 4x4 grid when lossless, else single block-sized transform.
        let y_tx_dim = y_tx_sz.dim();
        let bw_eq_y = y_tx_dim == dim;
        for ty in (0..dim).step_by(y_tx_dim) {
            for tx in (0..dim).step_by(y_tx_dim) {
                if bw_eq_y {
                    scratch.pred[..y_tx_dim * y_tx_dim]
                        .copy_from_slice(&scratch.best_pred[..y_tx_dim * y_tx_dim]);
                } else if is_inter {
                    if let Some(ref_f) = ctx.task.ref_frame {
                        predict_inter(
                            &ref_f.y,
                            layout.padded_w,
                            layout.vis_w,
                            layout.vis_h,
                            gx + tx,
                            gy + ty,
                            y_tx_dim,
                            inter_mv,
                            0,
                            &mut scratch.inter_horiz,
                            &mut scratch.pred[..y_tx_dim * y_tx_dim],
                        );
                    }
                } else {
                    let sub_edges = IntraEdges::from_plane(
                        recon_y,
                        ctx.y_w,
                        max_x,
                        max_y,
                        lx + tx,
                        ly + ty,
                        y_tx_dim,
                        ly + ty > 0,
                        lx + tx > 0,
                        false,
                        false,
                    );
                    predict_intra(
                        &sub_edges,
                        best_intra_mode,
                        y_tx_dim,
                        &mut scratch.pred[..y_tx_dim * y_tx_dim],
                    );
                }
                encode_transform_block(
                    ctx,
                    ec,
                    cdf,
                    &mut above_level[0],
                    &mut left_level[0],
                    &mut above_dc[0],
                    &mut left_dc[0],
                    0,
                    &ctx.task.src.y,
                    layout.padded_w,
                    recon_y,
                    ctx.y_w,
                    gx + tx,
                    gy + ty,
                    lx + tx,
                    ly + ty,
                    mi_c + tx / 4,
                    mi_r + ty / 4,
                    ctx.tile_mi_w,
                    ctx.tile_mi_h,
                    y_tx_sz,
                    TxType::DctDct,
                    y_mode_stored as usize,
                    is_inter,
                    bw_eq_y,
                    true,
                    scratch,
                );
            }
        }

        // Chroma transform(s).
        if !layout.mono {
            let c_dim = dim >> layout.sub_x;
            let c_lx = lx >> layout.sub_x;
            let c_ly = ly >> layout.sub_y;
            let c_gx = ctx.c_x0 + c_lx;
            let c_gy = ctx.c_y0 + c_ly;
            let cx4 = mi_c >> layout.sub_x;
            let cy4 = mi_r >> layout.sub_y;
            let c_max_x4 = ctx.tile_mi_w >> layout.sub_x;
            let c_max_y4 = ctx.tile_mi_h >> layout.sub_y;
            let c_tx_sz = if ctx.lossless {
                TxSize::Tx4x4
            } else {
                TxSize::from_log2(c_dim.trailing_zeros() as usize)
            };
            let c_tx_dim = c_tx_sz.dim();
            let bw_eq_c = c_tx_dim == c_dim;

            let c_tx_type = chroma_tx_type(c_tx_sz, best_intra_mode, is_inter, ctx.lossless);
            for plane_idx in 1..=2 {
                let src_c = if plane_idx == 1 {
                    &ctx.task.src.u
                } else {
                    &ctx.task.src.v
                };
                let recon_c = if plane_idx == 1 {
                    &mut *recon_u
                } else {
                    &mut *recon_v
                };
                for ty in (0..c_dim).step_by(c_tx_dim) {
                    for tx in (0..c_dim).step_by(c_tx_dim) {
                        if is_inter {
                            if let Some(ref_f) = ctx.task.ref_frame {
                                let ref_c = if plane_idx == 1 { &ref_f.u } else { &ref_f.v };
                                predict_inter(
                                    ref_c,
                                    layout.padded_cw,
                                    layout.vis_cw,
                                    layout.vis_ch,
                                    c_gx + tx,
                                    c_gy + ty,
                                    c_tx_dim,
                                    inter_mv,
                                    u32::from(layout.sub_x != 0),
                                    &mut scratch.inter_horiz,
                                    &mut scratch.pred[..c_tx_dim * c_tx_dim],
                                );
                            }
                        } else {
                            let c_edges = IntraEdges::from_plane(
                                recon_c,
                                ctx.c_w,
                                ctx.c_w.saturating_sub(1),
                                ctx.c_h.saturating_sub(1),
                                c_lx + tx,
                                c_ly + ty,
                                c_tx_dim,
                                c_ly + ty > 0,
                                c_lx + tx > 0,
                                bw_eq_c && have_above_right,
                                bw_eq_c && have_below_left,
                            );
                            predict_intra(
                                &c_edges,
                                best_intra_mode,
                                c_dim.min(c_tx_dim),
                                &mut scratch.pred[..c_tx_dim * c_tx_dim],
                            );
                        }
                        encode_transform_block(
                            ctx,
                            ec,
                            cdf,
                            &mut above_level[plane_idx],
                            &mut left_level[plane_idx],
                            &mut above_dc[plane_idx],
                            &mut left_dc[plane_idx],
                            plane_idx,
                            src_c,
                            layout.padded_cw,
                            recon_c,
                            ctx.c_w,
                            c_gx + tx,
                            c_gy + ty,
                            c_lx + tx,
                            c_ly + ty,
                            cx4 + tx / 4,
                            cy4 + ty / 4,
                            c_max_x4,
                            c_max_y4,
                            c_tx_sz,
                            c_tx_type,
                            y_mode_stored as usize,
                            is_inter,
                            bw_eq_c,
                            true,
                            scratch,
                        );
                    }
                }
            }
        }
    }

    grid.fill_block(
        mi_r,
        mi_c,
        b4,
        dim_to_mi_size_log2(dim),
        y_mode_stored,
        u8::from(skip),
        ref_stored,
        mv_stored,
    );
}

/// AV1 encoder context mirroring the `send_frame` / `flush` / `receive_packet`
/// streaming lifecycle.
pub struct Context<T: Pixel> {
    cfg: EncoderConfig,
    layout: FrameLayout,
    threads: usize,
    tiles: TileGrid,
    frame_no: u64,
    last_key_frame: u64,
    flushed: bool,
    pending_packet: Option<Packet<T>>,
    /// Saved CDF context for inter frame propagation (`primary_ref_frame = 0`).
    saved_cdf: Option<CdfContext>,
    /// Reconstructed reference frame for `LAST_FRAME` inter coding.
    ref_frame: Option<RawFrame>,
    /// Reusable frame-level padded source buffer (avoids per-frame allocation).
    src_buf: RawFrame,
    /// Reusable frame-level reconstructed buffer.
    recon_buf: RawFrame,
    /// Simple PI bitrate controller state.
    rc_bits_budget: f64,
    rc_bits_spent: f64,
    rc_q_idx: u8,
    _marker: PhantomData<T>,
}

impl<T: Pixel> Context<T> {
    pub(crate) fn new(cfg: EncoderConfig, threads: usize) -> Result<Self, InvalidConfig> {
        validate_config(&cfg)?;
        let layout = FrameLayout::from_config(&cfg).ok_or(InvalidConfig::DimensionTooLarge)?;
        let y_len = layout
            .padded_w
            .checked_mul(layout.padded_h)
            .ok_or(InvalidConfig::DimensionTooLarge)?;
        let c_len = layout
            .padded_cw
            .checked_mul(layout.padded_ch)
            .ok_or(InvalidConfig::DimensionTooLarge)?;
        let src_buf =
            RawFrame::new_fallible(y_len, c_len).ok_or(InvalidConfig::AllocationFailed)?;
        let recon_buf =
            RawFrame::new_fallible(y_len, c_len).ok_or(InvalidConfig::AllocationFailed)?;
        let tile_target = if cfg.tiles == 0 {
            threads.clamp(1, MAX_TILE_WORKERS)
        } else {
            cfg.tiles.clamp(1, MAX_TILE_WORKERS)
        };
        let tiles = TileGrid::compute(layout.sb_cols, layout.sb_rows, tile_target);
        let init_q = u8::try_from(cfg.quantizer).unwrap_or(100);
        Ok(Self {
            cfg,
            layout,
            threads: threads.clamp(1, MAX_TILE_WORKERS),
            tiles,
            frame_no: 0,
            last_key_frame: 0,
            flushed: false,
            pending_packet: None,
            saved_cdf: None,
            ref_frame: None,
            src_buf,
            recon_buf,
            rc_bits_budget: 0.0,
            rc_bits_spent: 0.0,
            rc_q_idx: init_q,
            _marker: PhantomData,
        })
    }

    /// Allocates a new input frame sized to the encoder geometry.
    ///
    /// On allocation failure returns empty planes, which [`Self::send_frame`]
    /// rejects cleanly with [`EncoderStatus::Failure`].
    #[must_use]
    pub fn new_frame(&self) -> Frame<T> {
        let l = &self.layout;
        let y_stride = l.vis_w.next_multiple_of(16);
        let y_h = l.vis_h.next_multiple_of(16);
        let y = Plane::new_fallible(l.vis_w, l.vis_h, 0, 0, y_stride, y_h)
            .unwrap_or_else(|| Plane::empty(0, 0));
        let (u, v) = if l.mono {
            (Plane::empty(1, 1), Plane::empty(1, 1))
        } else {
            let c_stride = l.vis_cw.next_multiple_of(16);
            let c_h = l.vis_ch.next_multiple_of(16);
            let u = Plane::new_fallible(l.vis_cw, l.vis_ch, l.sub_x, l.sub_y, c_stride, c_h)
                .unwrap_or_else(|| Plane::empty(l.sub_x, l.sub_y));
            let v = Plane::new_fallible(l.vis_cw, l.vis_ch, l.sub_x, l.sub_y, c_stride, c_h)
                .unwrap_or_else(|| Plane::empty(l.sub_x, l.sub_y));
            (u, v)
        };
        Frame { planes: [y, u, v] }
    }

    /// Returns the 4-byte `av1C` codec configuration payload matching the
    /// encoded sequence header.
    #[must_use]
    pub fn container_sequence_header(&self) -> Vec<u8> {
        build_av1c(&self.cfg)
    }

    /// Marks end of input stream.
    pub fn flush(&mut self) {
        self.flushed = true;
    }

    fn choose_frame_type(&self) -> FrameType {
        if self.cfg.still_picture || self.frame_no == 0 {
            return FrameType::KEY;
        }
        let max_kf = self.cfg.max_key_frame_interval;
        if max_kf > 0 && self.frame_no.saturating_sub(self.last_key_frame) >= max_kf {
            return FrameType::KEY;
        }
        FrameType::INTER
    }

    fn choose_quantizer(&self, frame_type: FrameType) -> u8 {
        if self.cfg.bitrate <= 0 {
            return u8::try_from(self.cfg.quantizer).unwrap_or(100);
        }
        let min_q = self.cfg.min_quantizer;
        let q = if matches!(frame_type, FrameType::KEY) && self.frame_no > 0 {
            self.rc_q_idx.saturating_sub(12)
        } else {
            self.rc_q_idx
        };
        q.clamp(min_q, 255)
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "PI bitrate controller operates in f64; frame rate and byte counts stay well below 2^52"
    )]
    fn update_rate_control(&mut self, packet_bytes: usize) {
        if self.cfg.bitrate <= 0 {
            return;
        }
        let fps = (self.cfg.time_base.den as f64) / (self.cfg.time_base.num.max(1) as f64);
        let target_bits = (f64::from(self.cfg.bitrate) / fps.max(0.001)).max(1.0);
        self.rc_bits_budget += target_bits;
        self.rc_bits_spent += (packet_bytes * 8) as f64;
        let err = (self.rc_bits_spent - self.rc_bits_budget) / target_bits;
        let delta = (err * 8.0).round().clamp(-16.0, 16.0);
        #[allow(clippy::cast_possible_truncation)]
        let next =
            (i32::from(self.rc_q_idx) + delta as i32).clamp(i32::from(self.cfg.min_quantizer), 255);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            self.rc_q_idx = next as u8;
        }
    }

    /// Accepts and encodes one frame immediately (low-latency).
    ///
    /// # Errors
    ///
    /// Returns [`EncoderStatus::EnoughData`] if a packet is waiting to be
    /// drained, [`EncoderStatus::LimitReached`] after [`Self::flush`], or
    /// [`EncoderStatus::Failure`] on invalid frame geometry or allocation error.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_pass_by_value,
        clippy::similar_names,
        reason = "matches rav1e Context::send_frame signature and low-latency OBU assembly"
    )]
    pub fn send_frame(&mut self, frame: Frame<T>) -> Result<(), EncoderStatus> {
        if self.flushed {
            return Err(EncoderStatus::LimitReached);
        }
        if self.pending_packet.is_some() {
            return Err(EncoderStatus::EnoughData);
        }
        let l = &self.layout;
        // Copy visible samples directly row-by-row with zero temporary allocation.
        let copy_plane = |plane: &Plane<T>,
                          vis_w: usize,
                          vis_h: usize,
                          dst: &mut [u8],
                          dst_stride: usize,
                          dst_h: usize|
         -> bool {
            let src_stride = plane.cfg.stride;
            if src_stride < vis_w
                || dst_stride < vis_w
                || dst_h < vis_h
                || plane.cfg.width < vis_w
                || plane.cfg.height < vis_h
            {
                return false;
            }
            let Some(src_len) = src_stride.checked_mul(vis_h) else {
                return false;
            };
            let Some(dst_len) = dst_stride.checked_mul(dst_h) else {
                return false;
            };
            if plane.data.len() < src_len || dst.len() < dst_len {
                return false;
            }
            for y in 0..vis_h {
                let srow = &plane.data[y * src_stride..y * src_stride + vis_w];
                let drow = &mut dst[y * dst_stride..(y + 1) * dst_stride];
                for (d, &s) in drow[..vis_w].iter_mut().zip(srow.iter()) {
                    *d = s.into_u8();
                }
                if dst_stride > vis_w {
                    let edge = drow[vis_w - 1];
                    drow[vis_w..].fill(edge);
                }
            }
            if dst_h > vis_h {
                let last_start = (vis_h - 1) * dst_stride;
                for y in vis_h..dst_h {
                    let (head, tail) = dst.split_at_mut(y * dst_stride);
                    tail[..dst_stride].copy_from_slice(&head[last_start..last_start + dst_stride]);
                }
            }
            true
        };

        if !copy_plane(
            &frame.planes[0],
            l.vis_w,
            l.vis_h,
            &mut self.src_buf.y,
            l.padded_w,
            l.padded_h,
        ) {
            return Err(EncoderStatus::Failure);
        }
        if !l.mono {
            if !copy_plane(
                &frame.planes[1],
                l.vis_cw,
                l.vis_ch,
                &mut self.src_buf.u,
                l.padded_cw,
                l.padded_ch,
            ) {
                return Err(EncoderStatus::Failure);
            }
            if !copy_plane(
                &frame.planes[2],
                l.vis_cw,
                l.vis_ch,
                &mut self.src_buf.v,
                l.padded_cw,
                l.padded_ch,
            ) {
                return Err(EncoderStatus::Failure);
            }
        }

        let frame_type = self.choose_frame_type();
        let is_key = matches!(frame_type, FrameType::KEY);
        let is_intra_frame = matches!(frame_type, FrameType::KEY | FrameType::INTRA_ONLY);
        let base_q_idx = self.choose_quantizer(frame_type);
        let reduced_tx_set = true;
        let disable_cdf_update = false;
        let can_load_prev = !is_intra_frame && self.saved_cdf.is_some();
        let primary_ref_frame = if can_load_prev { 0 } else { PRIMARY_REF_NONE };
        let disable_frame_end_update_cdf = self.cfg.still_picture;

        let initial_cdf = if can_load_prev {
            if let Some(mut saved) = self.saved_cdf.clone() {
                saved.reset_counts();
                saved
            } else {
                CdfContext::from_q_idx(base_q_idx)
            }
        } else {
            CdfContext::from_q_idx(base_q_idx)
        };

        let min_dim = effective_min_dim(&self.cfg);
        let max_dim = effective_max_dim(&self.cfg);
        let mut tasks = Vec::with_capacity(self.tiles.count());
        for tr in 0..self.tiles.rows {
            let (sb_r0, sb_r1) = self.tiles.row_range(l.sb_rows, tr);
            for tc in 0..self.tiles.cols {
                let (sb_c0, sb_c1) = self.tiles.col_range(l.sb_cols, tc);
                tasks.push(TileTask {
                    cfg: &self.cfg,
                    layout: l,
                    src: &self.src_buf,
                    ref_frame: if is_intra_frame {
                        None
                    } else {
                        self.ref_frame.as_ref()
                    },
                    is_intra_frame,
                    base_q_idx,
                    reduced_tx_set,
                    disable_cdf_update,
                    sb_r0,
                    sb_r1,
                    sb_c0,
                    sb_c1,
                    min_dim,
                    max_dim,
                    initial_cdf: &initial_cdf,
                });
            }
        }

        let tile_outputs = if self.threads > 1 && tasks.len() > 1 {
            encode_tiles_parallel(&tasks, self.threads)?
        } else {
            let mut outs = Vec::with_capacity(tasks.len());
            for task in &tasks {
                outs.push(encode_tile(task)?);
            }
            outs
        };

        // Stitch reconstructed tiles back into `recon_buf` and edge-pad for future inter refs.
        for to in &tile_outputs {
            for r in 0..to.y_h {
                let dst_y = (to.y_y0 + r) * l.padded_w + to.y_x0;
                self.recon_buf.y[dst_y..dst_y + to.y_w]
                    .copy_from_slice(&to.recon_y[r * to.y_w..(r + 1) * to.y_w]);
            }
            if !l.mono {
                for r in 0..to.c_h {
                    let dst_c = (to.c_y0 + r) * l.padded_cw + to.c_x0;
                    self.recon_buf.u[dst_c..dst_c + to.c_w]
                        .copy_from_slice(&to.recon_u[r * to.c_w..(r + 1) * to.c_w]);
                    self.recon_buf.v[dst_c..dst_c + to.c_w]
                        .copy_from_slice(&to.recon_v[r * to.c_w..(r + 1) * to.c_w]);
                }
            }
        }

        if !disable_frame_end_update_cdf && let Some(first) = tile_outputs.first() {
            self.saved_cdf = Some(first.final_cdf.clone());
        }

        // Save reference frame for next inter frame (only when not still picture).
        if !self.cfg.still_picture {
            if let Some(ref mut rf) = self.ref_frame {
                rf.y.copy_from_slice(&self.recon_buf.y);
                if !l.mono {
                    rf.u.copy_from_slice(&self.recon_buf.u);
                    rf.v.copy_from_slice(&self.recon_buf.v);
                }
            } else {
                let mut copy =
                    RawFrame::new_fallible(self.recon_buf.y.len(), self.recon_buf.u.len())
                        .ok_or(EncoderStatus::Failure)?;
                copy.y.copy_from_slice(&self.recon_buf.y);
                copy.u.copy_from_slice(&self.recon_buf.u);
                copy.v.copy_from_slice(&self.recon_buf.v);
                self.ref_frame = Some(copy);
            }
        }

        // Assemble OBU stream: sequence header (on KEY frames) + OBU_FRAME.
        let mut packet_bytes = Vec::new();
        if is_key {
            let seq = write_sequence_header(&self.cfg).map_err(|_| EncoderStatus::Failure)?;
            append_obu(
                &mut packet_bytes,
                OBU_SEQUENCE_HEADER,
                &seq,
                MAX_PACKET_BYTES,
            )
            .map_err(|_| EncoderStatus::Failure)?;
        }

        let mut frame_bw = BitWriter::with_capacity(4096, MAX_PACKET_BYTES);
        write_frame_header(
            &mut frame_bw,
            &self.cfg,
            &FrameHeaderParams {
                frame_type,
                base_q_idx,
                loop_filter_level: 0,
                reduced_tx_set,
                disable_cdf_update,
                disable_frame_end_update_cdf,
                primary_ref_frame,
                refresh_frame_flags: 0x01,
                ref_frame_idx: [0; 7],
                context_update_tile_id: 0,
                tiles: self.tiles,
            },
        );
        let tile_count = tile_outputs.len();
        if tile_count > 1 {
            // tile_group_obu(): tile_start_and_end_present_flag = 0 + 7 zero alignment bits.
            frame_bw.write_bytes(&[0x00]);
        }
        for (idx, to) in tile_outputs.iter().enumerate() {
            if tile_count > 1 && idx + 1 < tile_count {
                let sz_minus_1 = u32::try_from(
                    to.bytes
                        .len()
                        .checked_sub(1)
                        .ok_or(EncoderStatus::Failure)?,
                )
                .map_err(|_| EncoderStatus::Failure)?;
                frame_bw.write_bytes(&sz_minus_1.to_le_bytes());
            }
            frame_bw.write_bytes(&to.bytes);
        }
        let frame_payload = frame_bw.into_bytes().map_err(|_| EncoderStatus::Failure)?;
        append_obu(
            &mut packet_bytes,
            OBU_FRAME,
            &frame_payload,
            MAX_PACKET_BYTES,
        )
        .map_err(|_| EncoderStatus::Failure)?;

        self.update_rate_control(packet_bytes.len());
        let input_frameno = self.frame_no;
        if is_key {
            self.last_key_frame = input_frameno;
        }
        self.frame_no = self.frame_no.saturating_add(1);

        self.pending_packet = Some(Packet {
            data: packet_bytes,
            input_frameno,
            frame_type,
            _marker: PhantomData,
        });
        Ok(())
    }

    /// Retrieves the next encoded packet.
    ///
    /// # Errors
    ///
    /// Returns [`EncoderStatus::LimitReached`] once flushed and drained, or
    /// [`EncoderStatus::NeedMoreData`] when another frame must be submitted.
    pub fn receive_packet(&mut self) -> Result<Packet<T>, EncoderStatus> {
        if let Some(pkt) = self.pending_packet.take() {
            Ok(pkt)
        } else if self.flushed {
            Err(EncoderStatus::LimitReached)
        } else {
            Err(EncoderStatus::NeedMoreData)
        }
    }
}

/// Encodes independent AV1 tiles across bounded scoped worker threads
/// (R-CORE-02: `Builder::spawn_scoped`, clean error propagation).
fn encode_tiles_parallel(
    tasks: &[TileTask<'_>],
    max_threads: usize,
) -> Result<Vec<TileOutput>, EncoderStatus> {
    let worker_count = max_threads.min(tasks.len()).min(MAX_TILE_WORKERS);
    let results: Result<Vec<TileOutput>, EncoderStatus> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        let chunk_size = tasks.len().div_ceil(worker_count);
        for chunk in tasks.chunks(chunk_size) {
            let handle = thread::Builder::new()
                .name("fc-av1-tile".to_owned())
                .spawn_scoped(scope, move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for task in chunk {
                        out.push(encode_tile(task)?);
                    }
                    Ok::<Vec<TileOutput>, EncoderStatus>(out)
                })
                .map_err(|_| EncoderStatus::Failure)?;
            handles.push(handle);
        }
        let mut merged = Vec::with_capacity(tasks.len());
        let mut first_err: Option<EncoderStatus> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(mut chunk_out)) => merged.append(&mut chunk_out),
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(EncoderStatus::Failure);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(merged)
        }
    });
    results
}
