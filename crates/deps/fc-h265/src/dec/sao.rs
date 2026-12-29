//! HEVC Sample Adaptive Offset (SAO) syntax parsing (§7.3.8.3) and in-loop
//! sample filtering (§8.7.3).

use crate::dec::cabac::{CabacContexts, CabacDecoder};
use crate::dec::dpb::{DBF_NO_LOOP_FILTER, Picture, SaoComponent};
use crate::dec::slice::{SliceHeader, TileGrid};
use crate::dec::tables::ctx;
use crate::dec::{DecodeError, DecodeResult};
use crate::ps::{Pps, Sps};

/// Per-slice loop-filter parameters recorded for cross-slice boundary checks
/// during picture-level deblocking and SAO.
#[allow(
    clippy::struct_excessive_bools,
    reason = "exact §7.4.7.1 per-slice loop-filter header flags"
)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SliceFilterMeta {
    pub slice_addr: u32,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
}

/// Parses `sao(rx, ry)` for one CTB and writes the result into
/// `pic.sao[ctb_row * pic.ctb_w + ctb_col]` (§7.3.8.3).
///
/// # Errors
///
/// Propagates [`DecodeError::Truncated`] or [`DecodeError::Invalid`] on
/// malformed CABAC payloads.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single §7.3.8.3 sao() CABAC syntax decode sequence"
)]
pub fn parse_sao_ctb(
    cabac: &mut CabacDecoder<'_>,
    ctxs: &mut CabacContexts,
    sps: &Sps,
    sh: &SliceHeader,
    pic: &mut Picture,
    tile_grid: &TileGrid,
    ctb_col: usize,
    ctb_row: usize,
    slice_id: u32,
    tile_id: u32,
) -> DecodeResult<()> {
    let ctb_rs = ctb_row * pic.ctb_w + ctb_col;
    let ctb_size = usize::try_from(sps.ctb_size).unwrap_or(64);
    if ctb_rs >= pic.sao.len() {
        return Err(DecodeError::Invalid("SAO CTB index out of bounds"));
    }

    let left_avail = ctb_col > 0 && {
        let left_rs = ctb_row * pic.ctb_w + (ctb_col - 1);
        tile_grid.tile_id_for_rs(left_rs) == Some(tile_id)
            && pic
                .grid4_idx((ctb_col - 1) * ctb_size, ctb_row * ctb_size)
                .is_some_and(|i| pic.deblock[i].slice_addr == slice_id)
    };
    let merge_left = if left_avail {
        cabac.decode_bin(&mut ctxs.models[ctx::SAO_MERGE_FLAG])? != 0
    } else {
        false
    };
    if merge_left {
        pic.sao[ctb_rs] = pic.sao[ctb_rs - 1];
        return Ok(());
    }

    let up_avail = ctb_row > 0 && {
        let up_rs = (ctb_row - 1) * pic.ctb_w + ctb_col;
        tile_grid.tile_id_for_rs(up_rs) == Some(tile_id)
            && pic
                .grid4_idx(ctb_col * ctb_size, (ctb_row - 1) * ctb_size)
                .is_some_and(|i| pic.deblock[i].slice_addr == slice_id)
    };
    let merge_up = if up_avail {
        cabac.decode_bin(&mut ctxs.models[ctx::SAO_MERGE_FLAG])? != 0
    } else {
        false
    };
    if merge_up {
        pic.sao[ctb_rs] = pic.sao[ctb_rs - pic.ctb_w];
        return Ok(());
    }

    let mut params = pic.sao[ctb_rs];
    let mut shared_chroma_type = 0_u8;
    let mut shared_chroma_eo = 0_u8;
    for (c_idx, comp) in params.comp.iter_mut().enumerate() {
        let enabled = if c_idx == 0 {
            sh.slice_sao_luma
        } else {
            sh.slice_sao_chroma
        };
        if !enabled {
            *comp = SaoComponent::default();
            continue;
        }
        let type_idx = if c_idx == 2 {
            shared_chroma_type
        } else {
            let b0 = cabac.decode_bin(&mut ctxs.models[ctx::SAO_TYPE_IDX])?;
            let t = if b0 == 0 {
                0_u8
            } else {
                1_u8 + cabac.decode_bypass()?
            };
            if c_idx == 1 {
                shared_chroma_type = t;
            }
            t
        };
        comp.type_idx = type_idx;
        if type_idx == 0 {
            comp.offsets = [0; 4];
            comp.class_or_band = 0;
            continue;
        }
        let bit_depth = if c_idx == 0 {
            sps.bit_depth_luma
        } else {
            sps.bit_depth_chroma
        };
        let eff_bd = bit_depth.min(10);
        let c_max = (1_u32 << (eff_bd - 5)) - 1;
        let shift = bit_depth.saturating_sub(eff_bd);
        let mut raw_abs = [0_u32; 4];
        for slot in &mut raw_abs {
            *slot = cabac.decode_tu_bypass(c_max)?;
        }
        if type_idx == 1 {
            // Band offset (BO): explicit sign per non-zero offset + 5-bit band pos.
            for (dst, &abs) in comp.offsets.iter_mut().zip(&raw_abs) {
                let mag = i16::try_from(abs).unwrap_or(0) << shift;
                *dst = if abs != 0 && cabac.decode_bypass()? != 0 {
                    -mag
                } else {
                    mag
                };
            }
            let band = cabac.decode_bypass_bins(5)?;
            comp.class_or_band = u8::try_from(band).unwrap_or(0);
        } else {
            // Edge offset (EO): fixed signs [+, +, -, -]; class shared across Cb/Cr.
            comp.offsets[0] = i16::try_from(raw_abs[0]).unwrap_or(0) << shift;
            comp.offsets[1] = i16::try_from(raw_abs[1]).unwrap_or(0) << shift;
            comp.offsets[2] = -(i16::try_from(raw_abs[2]).unwrap_or(0) << shift);
            comp.offsets[3] = -(i16::try_from(raw_abs[3]).unwrap_or(0) << shift);
            if c_idx == 2 {
                comp.class_or_band = shared_chroma_eo;
            } else {
                let eo_class = cabac.decode_bypass_bins(2)?;
                let cls = u8::try_from(eo_class).unwrap_or(0);
                comp.class_or_band = cls;
                if c_idx == 1 {
                    shared_chroma_eo = cls;
                }
            }
        }
    }
    pic.sao[ctb_rs] = params;
    Ok(())
}

impl SliceFilterMeta {
    /// Looks up slice metadata by `slice_addr` in a slice sorted ascending by
    /// `slice_addr` (`O(1)` for single-slice pictures, `O(log S)` otherwise).
    #[must_use]
    pub fn lookup(slice_meta: &[Self], slice_addr: u32) -> Option<Self> {
        if let [only] = slice_meta {
            return (only.slice_addr == slice_addr).then_some(*only);
        }
        slice_meta
            .binary_search_by_key(&slice_addr, |m| m.slice_addr)
            .ok()
            .map(|i| slice_meta[i])
    }
}

/// Applies SAO in-loop filtering across all three planes of `pic` (§8.7.3).
/// Must run after deblocking completes. Expects `slice_meta` sorted ascending
/// by `slice_addr`.
///
/// Uses a 3-row sliding buffer per active plane instead of cloning the full
/// picture so peak scratch stays `3 * width * 2` bytes even at 4K/8K (R-MEM-01,
/// R-MEM-02).
///
/// # Errors
///
/// Returns [`DecodeError::Allocation`] if the 3-row scratch buffer cannot be
/// reserved.
#[allow(
    clippy::too_many_lines,
    reason = "single §8.7.3 picture-level BO/EO SAO pass over all planes"
)]
pub fn apply_sao_picture(
    pic: &mut Picture,
    sps: &Sps,
    pps: &Pps,
    slice_meta: &[SliceFilterMeta],
    rs_to_ts: &[usize],
) -> DecodeResult<()> {
    let any_sao = slice_meta.iter().any(|m| m.sao_luma || m.sao_chroma);
    if !any_sao {
        return Ok(());
    }
    let ctb_size = usize::try_from(sps.ctb_size).unwrap_or(64);
    let bit_depths = [
        sps.bit_depth_luma,
        sps.bit_depth_chroma,
        sps.bit_depth_chroma,
    ];
    let deblock = &pic.deblock;
    let sao_grid = &pic.sao;
    let grid_cols = pic.grid_w4;
    let grid_rows = pic.grid_h4;
    let across_tiles = pps.loop_filter_across_tiles_enabled;
    let ctb_w = pic.ctb_w;
    let ctb_h = pic.ctb_h;

    for (c_idx, dst) in pic.planes.iter_mut().enumerate() {
        let plane_active = (0..ctb_h)
            .flat_map(|r| (0..ctb_w).map(move |c| r * ctb_w + c))
            .any(|idx| sao_grid[idx].comp[c_idx].type_idx != 0);
        if !plane_active {
            continue;
        }
        let width = dst.width;
        let height = dst.height;
        if width == 0 || height == 0 {
            continue;
        }
        let stride = dst.stride;
        let sub = if c_idx == 0 { 1_usize } else { 2_usize };
        let ctb_c = ctb_size / sub;
        let bd = bit_depths[c_idx];
        let max_val = (1_i32 << bd) - 1;
        let bo_shift = bd.saturating_sub(5);
        let pw = isize::try_from(width).unwrap_or(0);
        let ph = isize::try_from(height).unwrap_or(0);

        let mut prev_row = Vec::new();
        let mut curr_row = Vec::new();
        let mut next_row = Vec::new();
        prev_row
            .try_reserve_exact(width)
            .map_err(|_| DecodeError::Allocation("SAO row buffer"))?;
        curr_row
            .try_reserve_exact(width)
            .map_err(|_| DecodeError::Allocation("SAO row buffer"))?;
        next_row
            .try_reserve_exact(width)
            .map_err(|_| DecodeError::Allocation("SAO row buffer"))?;
        prev_row.resize(width, 0);
        curr_row.resize(width, 0);
        next_row.resize(width, 0);

        curr_row.copy_from_slice(&dst.data[..width]);
        if height > 1 {
            next_row.copy_from_slice(&dst.data[stride..stride + width]);
        }

        for y in 0..height {
            let ctb_row = y / ctb_c;
            let row_off = y * stride;
            let yi = isize::try_from(y).unwrap_or(0);
            for ctb_col in 0..ctb_w {
                let sao = sao_grid[ctb_row * ctb_w + ctb_col].comp[c_idx];
                if sao.type_idx == 0 {
                    continue;
                }
                let x_start = ctb_col * ctb_c;
                let x_end = (x_start + ctb_c).min(width);

                if sao.type_idx == 1 {
                    let band_pos = sao.class_or_band;
                    for x in x_start..x_end {
                        if skip_loop_filter(deblock, grid_cols, x * sub, y * sub) {
                            continue;
                        }
                        let sample = curr_row[x];
                        let band = u8::try_from(sample >> bo_shift).unwrap_or(0);
                        let idx = band.wrapping_sub(band_pos) & 31;
                        if idx < 4 {
                            let v = (i32::from(sample) + i32::from(sao.offsets[usize::from(idx)]))
                                .clamp(0, max_val);
                            dst.data[row_off + x] = u16::try_from(v).unwrap_or(0);
                        }
                    }
                } else {
                    let (dx0, dy0, dx1, dy1): (isize, isize, isize, isize) = match sao.class_or_band
                    {
                        0 => (-1, 0, 1, 0),
                        1 => (0, -1, 0, 1),
                        2 => (-1, -1, 1, 1),
                        _ => (1, -1, -1, 1),
                    };
                    let row_a = match dy0 {
                        -1 => &prev_row,
                        0 => &curr_row,
                        _ => &next_row,
                    };
                    let row_b = match dy1 {
                        -1 => &prev_row,
                        0 => &curr_row,
                        _ => &next_row,
                    };
                    for x in x_start..x_end {
                        let lx = x * sub;
                        let ly = y * sub;
                        let bx4 = lx / 4;
                        let by4 = ly / 4;
                        if bx4 >= grid_cols || by4 >= grid_rows {
                            continue;
                        }
                        let cur_dbf = deblock[by4 * grid_cols + bx4];
                        if cur_dbf.has(DBF_NO_LOOP_FILTER) {
                            continue;
                        }
                        let xi = isize::try_from(x).unwrap_or(0);
                        let (ax, ay) = (xi + dx0, yi + dy0);
                        let (bx, by) = (xi + dx1, yi + dy1);
                        if ax < 0 || ay < 0 || ax >= pw || ay >= ph {
                            continue;
                        }
                        if bx < 0 || by < 0 || bx >= pw || by >= ph {
                            continue;
                        }
                        let (a_col, a_row) = (
                            usize::try_from(ax).unwrap_or(0),
                            usize::try_from(ay).unwrap_or(0),
                        );
                        let (b_col, b_row) = (
                            usize::try_from(bx).unwrap_or(0),
                            usize::try_from(by).unwrap_or(0),
                        );
                        if !neighbor_filterable(
                            deblock,
                            grid_cols,
                            cur_dbf.slice_addr,
                            cur_dbf.tile_id,
                            a_col * sub,
                            a_row * sub,
                            across_tiles,
                            slice_meta,
                            rs_to_ts,
                        ) || !neighbor_filterable(
                            deblock,
                            grid_cols,
                            cur_dbf.slice_addr,
                            cur_dbf.tile_id,
                            b_col * sub,
                            b_row * sub,
                            across_tiles,
                            slice_meta,
                            rs_to_ts,
                        ) {
                            continue;
                        }
                        let c = i32::from(curr_row[x]);
                        let a = i32::from(row_a[a_col]);
                        let b = i32::from(row_b[b_col]);
                        let edge_idx = 2 + (c - a).signum() + (c - b).signum();
                        let off = match edge_idx {
                            0 => sao.offsets[0],
                            1 => sao.offsets[1],
                            3 => sao.offsets[2],
                            4 => sao.offsets[3],
                            _ => 0,
                        };
                        if off != 0 {
                            let v = (c + i32::from(off)).clamp(0, max_val);
                            dst.data[row_off + x] = u16::try_from(v).unwrap_or(0);
                        }
                    }
                }
            }

            std::mem::swap(&mut prev_row, &mut curr_row);
            std::mem::swap(&mut curr_row, &mut next_row);
            if y + 2 < height {
                let next_off = (y + 2) * stride;
                next_row.copy_from_slice(&dst.data[next_off..next_off + width]);
            }
        }
    }
    Ok(())
}

fn skip_loop_filter(
    deblock: &[crate::dec::dpb::DeblockInfo],
    grid_w4: usize,
    lx: usize,
    ly: usize,
) -> bool {
    let idx = (ly / 4) * grid_w4 + (lx / 4);
    deblock.get(idx).is_none_or(|d| d.has(DBF_NO_LOOP_FILTER))
}

#[allow(clippy::too_many_arguments)]
fn neighbor_filterable(
    deblock: &[crate::dec::dpb::DeblockInfo],
    grid_w4: usize,
    cur_slice: u32,
    cur_tile: u32,
    nx: usize,
    ny: usize,
    across_tiles: bool,
    slice_meta: &[SliceFilterMeta],
    rs_to_ts: &[usize],
) -> bool {
    let idx = (ny / 4) * grid_w4 + (nx / 4);
    let Some(nd) = deblock.get(idx) else {
        return false;
    };
    if !across_tiles && nd.tile_id != cur_tile {
        return false;
    }
    if nd.slice_addr != cur_slice {
        // Cross-slice filtering follows the slice that is later in decoding
        // (tile-scan) order (§8.7.3.2).
        let cur_ts = usize::try_from(cur_slice)
            .ok()
            .and_then(|rs| rs_to_ts.get(rs).copied());
        let nd_ts = usize::try_from(nd.slice_addr)
            .ok()
            .and_then(|rs| rs_to_ts.get(rs).copied());
        let owner = match (cur_ts, nd_ts) {
            (Some(cur), Some(nbr)) if cur >= nbr => cur_slice,
            (Some(_), Some(_)) => nd.slice_addr,
            _ => cur_slice.max(nd.slice_addr),
        };
        let allowed =
            SliceFilterMeta::lookup(slice_meta, owner).is_none_or(|m| m.loop_filter_across_slices);
        if !allowed {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{SliceFilterMeta, neighbor_filterable};
    use crate::dec::dpb::DeblockInfo;

    #[test]
    fn cross_slice_owner_follows_tile_scan_decoding_order() {
        // Two tile columns over 4x2 CTBs: raster 4 maps to tile-scan 2 while
        // raster 2 maps to tile-scan 4, so slice 2 is decoded after slice 4.
        let rs_to_ts = [0, 1, 4, 5, 2, 3, 6, 7];
        let meta = [
            SliceFilterMeta {
                slice_addr: 2,
                loop_filter_across_slices: false,
                ..SliceFilterMeta::default()
            },
            SliceFilterMeta {
                slice_addr: 4,
                loop_filter_across_slices: true,
                ..SliceFilterMeta::default()
            },
        ];
        let deblock = [DeblockInfo {
            slice_addr: 2,
            tile_id: 1,
            ..DeblockInfo::default()
        }];
        assert!(!neighbor_filterable(
            &deblock, 1, 4, 0, 0, 0, true, &meta, &rs_to_ts
        ));
    }
}
