//! Parameter sets — VPS (§7.3.2.1), SPS (§7.3.2.2), PPS (§7.3.2.3),
//! `profile_tier_level` (§7.3.3), `scaling_list_data` (§7.3.4 syntax walk),
//! `st_ref_pic_set` (§7.3.7) and the VUI/HRD syntax (Annex E).
//!
//! Only the surface consumers actually read is retained: profile/tier/level
//! (byte-faithful, so `hvcC` generation never re-derives reserved bits),
//! picture geometry with conformance-window cropping, chroma format, bit
//! depths, sub-layer ordering, short-term reference picture sets, and the
//! VUI colour description. Scaling lists are walked exactly but not stored;
//! tile geometry derivation belongs to a future pixel decoder.

use crate::bits::BitReader;
use crate::{Error, Result};

/// `general_profile_idc` values (Annex A).
pub const PROFILE_MAIN: u8 = 1;
pub const PROFILE_MAIN10: u8 = 2;
pub const PROFILE_MAIN_STILL: u8 = 3;
pub const PROFILE_REXT: u8 = 4;

/// `profile_tier_level(general, maxNumSubLayersMinus1)` (§7.3.3), general
/// layer only. The three flag arrays are the raw bytes from the RBSP so
/// `hvcC` generation (ISO/IEC 14496-15 §8.3.3.1.2) can copy them verbatim.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileTierLevel {
    /// `profile_space(2) tier_flag(1) profile_idc(5)` — one raw byte.
    pub profile_space_tier_idc: u8,
    /// `general_profile_compatibility_flags[32]`.
    pub profile_compatibility_flags: [u8; 4],
    /// `general_constraint_indicator_flags[48]` (progressive/interlaced/
    /// non-packed/frame-only are the top four bits of byte 0).
    pub constraint_indicator_flags: [u8; 6],
    /// `general_level_idc`.
    pub level_idc: u8,
}

impl ProfileTierLevel {
    /// `general_profile_space`.
    #[must_use]
    pub const fn profile_space(&self) -> u8 {
        self.profile_space_tier_idc >> 6
    }

    /// `general_tier_flag`.
    #[must_use]
    pub const fn tier_flag(&self) -> bool {
        self.profile_space_tier_idc & 0x20 != 0
    }

    /// `general_profile_idc`.
    #[must_use]
    pub const fn profile_idc(&self) -> u8 {
        self.profile_space_tier_idc & 0x1F
    }

    /// `general_progressive_source_flag`.
    #[must_use]
    pub const fn progressive_source_flag(&self) -> bool {
        self.constraint_indicator_flags[0] & 0x80 != 0
    }

    /// `general_interlaced_source_flag`.
    #[must_use]
    pub const fn interlaced_source_flag(&self) -> bool {
        self.constraint_indicator_flags[0] & 0x40 != 0
    }

    /// Profile as decided by `general_profile_idc`, falling back to the
    /// compatibility flags for streams that signal only via those bits.
    #[must_use]
    pub fn profile(&self) -> u8 {
        let idc = self.profile_idc();
        if idc != 0 {
            return idc;
        }
        let flags = u32::from_be_bytes(self.profile_compatibility_flags);
        for p in [
            PROFILE_MAIN,
            PROFILE_MAIN10,
            PROFILE_MAIN_STILL,
            PROFILE_REXT,
        ] {
            if flags & (1_u32 << (31 - u32::from(p))) != 0 {
                return p;
            }
        }
        0
    }
}

fn parse_ptl(
    r: &mut BitReader<'_>,
    profile_present: bool,
    max_sub_layers_minus1: u32,
) -> Result<ProfileTierLevel> {
    let mut ptl = ProfileTierLevel::default();
    if profile_present {
        ptl.profile_space_tier_idc = read_u8(r)?;
        for slot in &mut ptl.profile_compatibility_flags {
            *slot = read_u8(r)?;
        }
        for slot in &mut ptl.constraint_indicator_flags {
            *slot = read_u8(r)?;
        }
    }
    ptl.level_idc = read_u8(r)?;
    let n = max_sub_layers_minus1 as usize;
    let mut sub_profile = [false; 8];
    let mut sub_level = [false; 8];
    for (i, (prof, lev)) in sub_profile.iter_mut().zip(&mut sub_level).enumerate() {
        if i < n {
            *prof = r.read_flag()?;
            *lev = r.read_flag()?;
        }
    }
    if n > 0 {
        for _ in n..8 {
            r.read_bits(2)?; // reserved_zero_2bits
        }
    }
    for i in 0..n {
        if sub_profile[i] {
            // sub_layer profile(8) + compatibility(32) + constraints(48).
            r.skip_bits(88)?;
        }
        if sub_level[i] {
            r.skip_bits(8)?;
        }
    }
    Ok(ptl)
}

fn read_u8(r: &mut BitReader<'_>) -> Result<u8> {
    u8::try_from(r.read_bits(8)?).map_err(|_| Error::Invalid("byte field overflow"))
}

/// Per-sub-layer ordering limits (§7.3.2.2 `sub_layer_ordering_info`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubLayerOrdering {
    pub max_dec_pic_buffering_minus1: u32,
    pub max_num_reorder_pics: u32,
    pub max_latency_increase_plus1: u32,
}

fn parse_sub_layer_ordering(
    r: &mut BitReader<'_>,
    max_sub_layers_minus1: u32,
) -> Result<[SubLayerOrdering; 8]> {
    let present = r.read_flag()?;
    let mut out = [SubLayerOrdering::default(); 8];
    let start = if present { 0 } else { max_sub_layers_minus1 };
    for slot in &mut out[start as usize..=max_sub_layers_minus1 as usize] {
        let buffering = r.read_ue_max(15)?;
        let reorder = r.read_ue_max(16)?;
        // §7.4.3.1/§7.4.3.2: reorder pics cannot exceed the DPB size.
        if reorder > buffering {
            return Err(Error::Invalid("max_num_reorder_pics exceeds buffering"));
        }
        *slot = SubLayerOrdering {
            max_dec_pic_buffering_minus1: buffering,
            max_num_reorder_pics: reorder,
            max_latency_increase_plus1: r.read_ue()?,
        };
    }
    if !present {
        let shared = out[max_sub_layers_minus1 as usize];
        for slot in &mut out[..max_sub_layers_minus1 as usize] {
            *slot = shared;
        }
    }
    Ok(out)
}

/// HRD presence flags carried across `hrd_parameters()` calls: with
/// `cprms_present_flag[i] == 0` (i > 0) the previous entry's flags persist
/// (Annex E.2.1), they are not reset.
#[derive(Default)]
struct HrdFlags {
    nal_hrd: bool,
    vcl_hrd: bool,
    sub_pic_params_present: bool,
}

/// `hrd_parameters(commonInfPresentFlag, maxNumSubLayersMinus1)` (Annex E) —
/// walked exactly, nothing retained.
fn skip_hrd_parameters(
    r: &mut BitReader<'_>,
    common_inf_present: bool,
    max_sub_layers_minus1: u32,
    flags: &mut HrdFlags,
) -> Result<()> {
    if common_inf_present {
        let nal_hrd = r.read_flag()?;
        let vcl_hrd = r.read_flag()?;
        let mut sub_pic_params_present = false;
        if nal_hrd || vcl_hrd {
            sub_pic_params_present = r.read_flag()?;
            if sub_pic_params_present {
                r.read_bits(8)?; // tick_divisor_minus2
                r.read_bits(5)?; // du_cpb_removal_delay_increment_length_minus1
                r.read_flag()?; // sub_pic_cpb_params_in_pic_timing_sei_flag
                r.read_bits(5)?; // dpb_output_delay_du_length_minus1
            }
            r.read_bits(4)?; // bit_rate_scale
            r.read_bits(4)?; // cpb_size_scale
            if sub_pic_params_present {
                r.read_bits(4)?; // cpb_size_du_scale
            }
            r.read_bits(5)?; // initial_cpb_removal_delay_length_minus1
            r.read_bits(5)?; // au_cpb_removal_delay_length_minus1
            r.read_bits(5)?; // dpb_output_delay_length_minus1
        }
        flags.nal_hrd = nal_hrd;
        flags.vcl_hrd = vcl_hrd;
        flags.sub_pic_params_present = sub_pic_params_present;
    }
    for _ in 0..=max_sub_layers_minus1 {
        let fixed_pic_rate_general = r.read_flag()?;
        let mut fixed_pic_rate_within_cvs = true;
        if !fixed_pic_rate_general {
            fixed_pic_rate_within_cvs = r.read_flag()?;
        }
        let mut low_delay = false;
        if fixed_pic_rate_within_cvs {
            r.read_ue()?; // elemental_duration_in_tc_minus1
        } else {
            low_delay = r.read_flag()?;
        }
        let mut cpb_cnt = 1_u32;
        if !low_delay {
            cpb_cnt = r.read_ue_max(31)? + 1;
        }
        if flags.nal_hrd {
            skip_sub_layer_hrd(r, cpb_cnt, flags.sub_pic_params_present)?;
        }
        if flags.vcl_hrd {
            skip_sub_layer_hrd(r, cpb_cnt, flags.sub_pic_params_present)?;
        }
    }
    Ok(())
}

fn skip_sub_layer_hrd(
    r: &mut BitReader<'_>,
    cpb_cnt: u32,
    sub_pic_params_present: bool,
) -> Result<()> {
    for _ in 0..cpb_cnt {
        r.read_ue()?; // bit_rate_value_minus1
        r.read_ue()?; // cpb_size_value_minus1
        if sub_pic_params_present {
            r.read_ue()?; // cpb_size_du_value_minus1
            r.read_ue()?; // bit_rate_du_value_minus1
        }
        r.read_flag()?; // cbr_flag
    }
    Ok(())
}

/// Quantization scaling lists (§7.3.4, §7.4.5), stored in raster order
/// `[y * width + x]` (4×4 = 16 coeffs, 8×8/16×16/32×32 = 64 coeffs with DC
/// coefficients for 16×16 and 32×32).
#[cfg(feature = "decoder")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingLists {
    /// `ScalingList[0][matrixId][0..16]` (4×4, matrixId 0..=5).
    pub list_4x4: [[u8; 16]; 6],
    /// `ScalingList[1][matrixId][0..64]` (8×8, matrixId 0..=5, raster `[y*8+x]`).
    pub list_8x8: [[u8; 64]; 6],
    /// `ScalingList[2][matrixId][0..64]` (16×16, matrixId 0..=5, raster `[y*8+x]`).
    pub list_16x16: [[u8; 64]; 6],
    /// `ScalingList[3][slot][0..64]` (32×32, slot 0 = intra Y / matrixId 0,
    /// slot 1 = inter Y / matrixId 3, raster `[y*8+x]`).
    pub list_32x32: [[u8; 64]; 2],
    /// `scaling_list_dc_coef_minus8[0][matrixId] + 8` (16×16, matrixId 0..=5).
    pub dc_16x16: [u8; 6],
    /// `scaling_list_dc_coef_minus8[1][slot] + 8` (32×32, slot 0 = intra, 1 = inter).
    pub dc_32x32: [u8; 2],
}

#[cfg(feature = "decoder")]
impl Default for ScalingLists {
    fn default() -> Self {
        use crate::dec::tables::{DEFAULT_SCALING_8X8_INTER, DEFAULT_SCALING_8X8_INTRA};
        Self {
            list_4x4: [[16; 16]; 6],
            list_8x8: [
                DEFAULT_SCALING_8X8_INTRA,
                DEFAULT_SCALING_8X8_INTRA,
                DEFAULT_SCALING_8X8_INTRA,
                DEFAULT_SCALING_8X8_INTER,
                DEFAULT_SCALING_8X8_INTER,
                DEFAULT_SCALING_8X8_INTER,
            ],
            list_16x16: [
                DEFAULT_SCALING_8X8_INTRA,
                DEFAULT_SCALING_8X8_INTRA,
                DEFAULT_SCALING_8X8_INTRA,
                DEFAULT_SCALING_8X8_INTER,
                DEFAULT_SCALING_8X8_INTER,
                DEFAULT_SCALING_8X8_INTER,
            ],
            list_32x32: [DEFAULT_SCALING_8X8_INTRA, DEFAULT_SCALING_8X8_INTER],
            dc_16x16: [16; 6],
            dc_32x32: [16; 2],
        }
    }
}

/// Parses `scaling_list_data()` (§7.3.4) and populates raster-ordered
/// [`ScalingLists`] using §7.4.5 default/prediction rules.
#[cfg(feature = "decoder")]
fn parse_scaling_list_data(r: &mut BitReader<'_>) -> Result<ScalingLists> {
    let mut sl = ScalingLists::default();
    for size_id in 0..4_usize {
        let step = if size_id == 3 { 3 } else { 1 };
        let coef_num = 64_usize.min(1_usize << (4 + (size_id << 1)));
        let mut matrix_id = 0_usize;
        while matrix_id < 6 {
            let slot = if size_id == 3 {
                matrix_id / 3
            } else {
                matrix_id
            };
            if r.read_flag()? {
                read_explicit_scaling_list(r, &mut sl, size_id, slot, coef_num)?;
            } else {
                let delta = r.read_ue_max(5)? as usize;
                if delta * step > matrix_id {
                    return Err(Error::Invalid("scaling_list_pred_matrix_id_delta"));
                }
                if delta == 0 {
                    apply_default_scaling_list(&mut sl, size_id, slot, matrix_id < 3);
                } else {
                    let ref_matrix = matrix_id - delta * step;
                    let ref_slot = if size_id == 3 {
                        ref_matrix / 3
                    } else {
                        ref_matrix
                    };
                    copy_scaling_list_slot(&mut sl, size_id, slot, ref_slot);
                }
            }
            matrix_id += step;
        }
    }
    Ok(sl)
}

#[cfg(feature = "decoder")]
fn read_explicit_scaling_list(
    r: &mut BitReader<'_>,
    sl: &mut ScalingLists,
    size_id: usize,
    slot: usize,
    coef_num: usize,
) -> Result<()> {
    use crate::dec::tables::{SCAN_DIAG_4X4, SCAN_DIAG_8X8};
    // Explicit coefficients in upright-diagonal scan order.
    let mut next_coef: i32 = 8;
    if size_id > 1 {
        let dc = r.read_se()?;
        if !(-7..=247).contains(&dc) {
            return Err(Error::Invalid("scaling_list_dc_coef_minus8"));
        }
        let dc_val = u8::try_from(dc + 8).map_err(|_| Error::Invalid("scaling_list_dc_coef"))?;
        next_coef = i32::from(dc_val);
        if size_id == 2 {
            sl.dc_16x16[slot] = dc_val;
        } else {
            sl.dc_32x32[slot] = dc_val;
        }
    }
    for i in 0..coef_num {
        let delta = r.read_se()?;
        if !(-128..=127).contains(&delta) {
            return Err(Error::Invalid("scaling_list_delta_coef"));
        }
        next_coef = (next_coef + delta + 256) & 0xFF;
        if next_coef == 0 {
            return Err(Error::Invalid("scaling_list_coef"));
        }
        let val = u8::try_from(next_coef).map_err(|_| Error::Invalid("scaling_list_coef"))?;
        if size_id == 0 {
            let (x, y) = SCAN_DIAG_4X4[i];
            sl.list_4x4[slot][usize::from(y) * 4 + usize::from(x)] = val;
        } else {
            let (x, y) = SCAN_DIAG_8X8[i];
            let idx = usize::from(y) * 8 + usize::from(x);
            match size_id {
                1 => sl.list_8x8[slot][idx] = val,
                2 => sl.list_16x16[slot][idx] = val,
                _ => sl.list_32x32[slot][idx] = val,
            }
        }
    }
    Ok(())
}

#[cfg(feature = "decoder")]
fn apply_default_scaling_list(sl: &mut ScalingLists, size_id: usize, slot: usize, is_intra: bool) {
    use crate::dec::tables::{DEFAULT_SCALING_8X8_INTER, DEFAULT_SCALING_8X8_INTRA};
    let table = if is_intra {
        DEFAULT_SCALING_8X8_INTRA
    } else {
        DEFAULT_SCALING_8X8_INTER
    };
    match size_id {
        0 => sl.list_4x4[slot] = [16; 16],
        1 => sl.list_8x8[slot] = table,
        2 => {
            sl.list_16x16[slot] = table;
            sl.dc_16x16[slot] = 16;
        }
        _ => {
            sl.list_32x32[slot] = table;
            sl.dc_32x32[slot] = 16;
        }
    }
}

#[cfg(feature = "decoder")]
fn copy_scaling_list_slot(sl: &mut ScalingLists, size_id: usize, dst: usize, src: usize) {
    match size_id {
        0 => sl.list_4x4[dst] = sl.list_4x4[src],
        1 => sl.list_8x8[dst] = sl.list_8x8[src],
        2 => {
            sl.list_16x16[dst] = sl.list_16x16[src];
            sl.dc_16x16[dst] = sl.dc_16x16[src];
        }
        _ => {
            sl.list_32x32[dst] = sl.list_32x32[src];
            sl.dc_32x32[dst] = sl.dc_32x32[src];
        }
    }
}

/// Walk of `scaling_list_data()` (§7.3.4). The coefficient values belong to
/// the pixel decoder; only the syntax positions matter here, including the
/// spec ranges that make malformed lists invalid.
#[cfg(not(feature = "decoder"))]
fn skip_scaling_list_data(r: &mut BitReader<'_>) -> Result<()> {
    for size_id in 0..4_u32 {
        let step = if size_id == 3 { 3 } else { 1 };
        let coef_num = 64_u32.min(1_u32 << (4 + (size_id << 1)));
        let mut matrix_id = 0_u32;
        while matrix_id < 6 {
            if r.read_flag()? {
                // scaling_list_pred_mode_flag: explicit coefficients follow.
                if size_id > 1 {
                    let dc = r.read_se()?;
                    if !(-7..=247).contains(&dc) {
                        return Err(Error::Invalid("scaling_list_dc_coef_minus8"));
                    }
                }
                for _ in 0..coef_num {
                    let delta = r.read_se()?;
                    if !(-128..=127).contains(&delta) {
                        return Err(Error::Invalid("scaling_list_delta_coef"));
                    }
                }
            } else {
                let delta = r.read_ue_max(5)?;
                if delta * step > matrix_id {
                    return Err(Error::Invalid("scaling_list_pred_matrix_id_delta"));
                }
            }
            matrix_id += step;
        }
    }
    Ok(())
}

/// A short-term reference picture set (§7.4.8), fully derived: negative
/// deltas descending (closest first) and positive deltas ascending, each
/// with its used-by-current-picture flag.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShortTermRps {
    pub neg: Vec<(i32, bool)>,
    pub pos: Vec<(i32, bool)>,
}

impl ShortTermRps {
    /// `NumDeltaPocs`.
    #[must_use]
    pub fn num_delta_pocs(&self) -> usize {
        self.neg.len() + self.pos.len()
    }
}

/// `st_ref_pic_set(stRpsIdx)` (§7.3.7). `sets` holds the sets parsed so far;
/// `in_slice_header` selects the delta-index field form.
pub(crate) fn parse_st_ref_pic_set(
    r: &mut BitReader<'_>,
    idx: usize,
    sets: &[ShortTermRps],
    in_slice_header: bool,
) -> Result<ShortTermRps> {
    let inter_rps_pred = idx != 0 && r.read_flag()?;
    let mut rps = ShortTermRps::default();
    if inter_rps_pred {
        let delta_idx_minus1 = if in_slice_header {
            if idx == 0 {
                return Err(Error::Invalid(
                    "st_ref_pic_set delta index without predecessor",
                ));
            }
            r.read_ue_max(u32::try_from(idx - 1).unwrap_or(u32::MAX))? as usize
        } else {
            0
        };
        let delta_rps_sign = r.read_flag()?;
        let abs_delta_rps_minus1 = r.read_ue_max(32767)?;
        let ref_idx = idx
            .checked_sub(delta_idx_minus1 + 1)
            .ok_or(Error::Invalid("st_ref_pic_set ref index"))?;
        let delta_magnitude = i32::try_from(abs_delta_rps_minus1)
            .map_err(|_| Error::Overflow("st_ref_pic_set delta overflow"))?
            + 1;
        let delta_rps = (1 - 2 * i32::from(delta_rps_sign)) * delta_magnitude;
        let reference = sets
            .get(ref_idx)
            .ok_or(Error::Invalid("st_ref_pic_set ref index"))?;
        let n = reference.num_delta_pocs();
        // used_by_curr_pic_flag / use_delta_flag pairs, j = 0..=NumDeltaPocs.
        let mut used = Vec::new();
        used.try_reserve(n + 1)
            .map_err(|_| Error::Allocation("st_ref_pic_set flags"))?;
        let mut use_delta = Vec::new();
        use_delta
            .try_reserve(n + 1)
            .map_err(|_| Error::Allocation("st_ref_pic_set flags"))?;
        for _ in 0..=n {
            let flag = r.read_flag()?;
            used.push(flag);
            use_delta.push(if flag { true } else { r.read_flag()? });
        }
        // Derivation (§7.4.8, equations 7-61/7-62).
        for j in (0..reference.pos.len()).rev() {
            let d = reference.pos[j].0 + delta_rps;
            let k = reference.neg.len() + j;
            if d < 0 && use_delta[k] {
                rps.neg.push((d, used[k]));
            }
        }
        if delta_rps < 0 && use_delta[n] {
            rps.neg.push((delta_rps, used[n]));
        }
        for j in 0..reference.neg.len() {
            let d = reference.neg[j].0 + delta_rps;
            if d < 0 && use_delta[j] {
                rps.neg.push((d, used[j]));
            }
        }
        for j in (0..reference.neg.len()).rev() {
            let d = reference.neg[j].0 + delta_rps;
            if d > 0 && use_delta[j] {
                rps.pos.push((d, used[j]));
            }
        }
        if delta_rps > 0 && use_delta[n] {
            rps.pos.push((delta_rps, used[n]));
        }
        for j in 0..reference.pos.len() {
            let d = reference.pos[j].0 + delta_rps;
            let k = reference.neg.len() + j;
            if d > 0 && use_delta[k] {
                rps.pos.push((d, used[k]));
            }
        }
    } else {
        let num_negative = r.read_ue_max(16)?;
        let num_positive = r.read_ue_max(16)?;
        let mut prev = 0_i32;
        for _ in 0..num_negative {
            let delta = i32::try_from(r.read_ue_max(32767)?)
                .map_err(|_| Error::Overflow("st_ref_pic_set delta overflow"))?
                + 1;
            let used_flag = r.read_flag()?;
            prev -= delta;
            rps.neg.push((prev, used_flag));
        }
        prev = 0;
        for _ in 0..num_positive {
            let delta = i32::try_from(r.read_ue_max(32767)?)
                .map_err(|_| Error::Overflow("st_ref_pic_set delta overflow"))?
                + 1;
            let used_flag = r.read_flag()?;
            prev += delta;
            rps.pos.push((prev, used_flag));
        }
    }
    if rps.num_delta_pocs() > 16 {
        return Err(Error::Invalid("st_ref_pic_set has more than 16 pictures"));
    }
    Ok(rps)
}

/// Video usability information (Annex E, `vui_parameters`). Colour fields
/// keep the legacy sentinel semantics: when `colour_description_present`
/// is false, `colour_primaries` / `transfer_characteristics` /
/// `matrix_coeffs` stay 0.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vui {
    pub sar_width: u16,
    pub sar_height: u16,
    pub video_format: u8,
    /// `video_full_range_flag` (false when no video signal type is signalled).
    pub video_full_range_flag: bool,
    pub colour_description_present_flag: bool,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coeffs: u8,
    pub timing_info_present: bool,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub min_spatial_segmentation_idc: u32,
    /// `default_display_window` offsets (left, right, top, bottom).
    pub def_disp_win: [u32; 4],
}

fn parse_vui(r: &mut BitReader<'_>, max_sub_layers_minus1: u32) -> Result<Vui> {
    let mut v = Vui::default();
    if r.read_flag()? {
        let aspect_ratio_idc = r.read_bits(8)?;
        if aspect_ratio_idc == 255 {
            v.sar_width = u16::try_from(r.read_bits(16)?)
                .map_err(|_| Error::Invalid("sar_width overflow"))?;
            v.sar_height = u16::try_from(r.read_bits(16)?)
                .map_err(|_| Error::Invalid("sar_height overflow"))?;
        }
    }
    if r.read_flag()? {
        r.read_flag()?; // overscan_appropriate_flag
    }
    if r.read_flag()? {
        v.video_format =
            u8::try_from(r.read_bits(3)?).map_err(|_| Error::Invalid("video_format overflow"))?;
        v.video_full_range_flag = r.read_flag()?;
        if r.read_flag()? {
            v.colour_description_present_flag = true;
            v.colour_primaries = read_u8(r)?;
            v.transfer_characteristics = read_u8(r)?;
            v.matrix_coeffs = read_u8(r)?;
        }
    }
    if r.read_flag()? {
        r.read_ue()?; // chroma_sample_loc_type_top_field
        r.read_ue()?; // chroma_sample_loc_type_bottom_field
    }
    r.read_flag()?; // neutral_chroma_indication_flag
    r.read_flag()?; // field_seq_flag
    r.read_flag()?; // frame_field_info_present_flag
    if r.read_flag()? {
        for offset in &mut v.def_disp_win {
            *offset = r.read_ue()?;
        }
    }
    v.timing_info_present = r.read_flag()?;
    if v.timing_info_present {
        v.num_units_in_tick = r.read_bits(32)?;
        v.time_scale = r.read_bits(32)?;
        if r.read_flag()? {
            r.read_ue()?; // vui_num_ticks_poc_diff_one_minus1
        }
        if r.read_flag()? {
            skip_hrd_parameters(r, true, max_sub_layers_minus1, &mut HrdFlags::default())?;
        }
    }
    if r.read_flag()? {
        // bitstream_restriction_flag payload.
        r.read_flag()?; // tiles_fixed_structure_flag
        r.read_flag()?; // motion_vectors_over_pic_boundaries_flag
        r.read_flag()?; // restricted_ref_pic_lists_flag
        v.min_spatial_segmentation_idc = r.read_ue()?;
        r.read_ue()?; // max_bytes_per_pic_denom
        r.read_ue()?; // max_bits_per_min_cu_denom
        r.read_ue()?; // log2_max_mv_length_horizontal
        r.read_ue()?; // log2_max_mv_length_vertical
    }
    Ok(v)
}

/// Video parameter set (§7.3.2.1).
#[derive(Debug, Clone, Default)]
pub struct Vps {
    pub id: u8,
    pub max_layers_minus1: u8,
    pub max_sub_layers_minus1: u8,
    pub temporal_id_nesting_flag: bool,
    pub ptl: ProfileTierLevel,
    pub ordering: [SubLayerOrdering; 8],
    pub max_layer_id: u8,
    pub num_layer_sets_minus1: u32,
    pub timing_info_present: bool,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
}

/// Parses a VPS RBSP.
/// # Errors
///
/// Returns [`Error::Truncated`] when the RBSP ends mid-field and
/// [`Error::Invalid`] when a field is outside its spec range.
pub fn parse_vps(rbsp: &[u8]) -> Result<Vps> {
    let mut r = BitReader::new(rbsp);
    let mut v = Vps {
        id: u8::try_from(r.read_bits(4)?).map_err(|_| Error::Invalid("vps id overflow"))?,
        ..Vps::default()
    };
    r.read_bits(2)?; // base_layer_internal_flag + base_layer_available_flag
    v.max_layers_minus1 =
        u8::try_from(r.read_bits(6)?).map_err(|_| Error::Invalid("vps max layers overflow"))?;
    v.max_sub_layers_minus1 =
        u8::try_from(r.read_bits(3)?).map_err(|_| Error::Invalid("vps max sub layers overflow"))?;
    if v.max_sub_layers_minus1 > 6 {
        return Err(Error::Invalid("vps_max_sub_layers_minus1 > 6"));
    }
    v.temporal_id_nesting_flag = r.read_flag()?;
    if r.read_bits(16)? != 0xFFFF {
        return Err(Error::Invalid("vps_reserved_0xffff_16bits"));
    }
    v.ptl = parse_ptl(&mut r, true, u32::from(v.max_sub_layers_minus1))?;
    v.ordering = parse_sub_layer_ordering(&mut r, u32::from(v.max_sub_layers_minus1))?;
    v.max_layer_id =
        u8::try_from(r.read_bits(6)?).map_err(|_| Error::Invalid("vps max layer id overflow"))?;
    v.num_layer_sets_minus1 = r.read_ue_max(1023)?;
    for _ in 0..v.num_layer_sets_minus1 {
        for _ in 0..=v.max_layer_id {
            r.read_flag()?; // layer_id_included_flag
        }
    }
    v.timing_info_present = r.read_flag()?;
    if v.timing_info_present {
        v.num_units_in_tick = r.read_bits(32)?;
        v.time_scale = r.read_bits(32)?;
        if r.read_flag()? {
            r.read_ue()?; // vps_num_ticks_poc_diff_one_minus1
        }
        let num_hrd = r.read_ue_max(1024)?;
        let mut hrd_flags = HrdFlags::default();
        for i in 0..num_hrd {
            r.read_ue()?; // hrd_layer_set_idx
            let cprms_present = if i > 0 { r.read_flag()? } else { true };
            skip_hrd_parameters(
                &mut r,
                cprms_present,
                u32::from(v.max_sub_layers_minus1),
                &mut hrd_flags,
            )?;
        }
    }
    // vps_extension_flag and extensions beyond this slice are not read.
    Ok(v)
}

/// SPS prefix through `bit_depth_chroma_minus8` (§7.3.2.2) — everything
/// `hvcC` generation and dimension readers need. Range validation beyond
/// structural completeness is left to callers (the strict full
/// [`parse_sps`] applies the spec maxima).
#[derive(Debug, Clone, Default)]
pub struct SpsHeader {
    pub vps_id: u8,
    pub max_sub_layers_minus1: u8,
    pub temporal_id_nesting_flag: bool,
    pub ptl: ProfileTierLevel,
    pub id: u32,
    pub chroma_format_idc: u32,
    pub separate_colour_plane_flag: bool,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    /// `conf_win_*_offset` (left, right, top, bottom) in chroma-sample units.
    pub conformance_window: [u32; 4],
    pub bit_depth_luma_minus8: u32,
    pub bit_depth_chroma_minus8: u32,
}

impl SpsHeader {
    /// Cropped output size in luma samples, or `None` when the conformance
    /// window is not smaller than the coded picture. Subsampling follows the
    /// `SubWidthC`/`SubHeightC` derivation (§7.4.3.2.1).
    #[must_use]
    pub fn output_size(&self) -> Option<(u32, u32)> {
        let sub_width = u32::from(matches!(self.chroma_format_idc, 1 | 2)) + 1;
        let sub_height = u32::from(self.chroma_format_idc == 1) + 1;
        let width = self
            .pic_width_in_luma_samples
            .checked_sub(sub_width.checked_mul(
                self.conformance_window[0].checked_add(self.conformance_window[1])?,
            )?)?;
        let height = self
            .pic_height_in_luma_samples
            .checked_sub(sub_height.checked_mul(
                self.conformance_window[2].checked_add(self.conformance_window[3])?,
            )?)?;
        if width == 0 || height == 0 {
            return None;
        }
        Some((width, height))
    }
}

/// Parses the SPS header prefix of an RBSP (see [`SpsHeader`]).
/// # Errors
///
/// Returns [`Error::Truncated`] when the RBSP ends mid-field and
/// [`Error::Invalid`] when a field is outside its spec range.
pub fn parse_sps_header(rbsp: &[u8]) -> Result<SpsHeader> {
    let mut r = BitReader::new(rbsp);
    parse_sps_header_bits(&mut r, false)
}

fn parse_sps_header_bits(r: &mut BitReader<'_>, strict: bool) -> Result<SpsHeader> {
    let mut h = parse_sps_geometry_bits(r, strict)?;
    h.bit_depth_luma_minus8 = if strict {
        r.read_ue_max(8)?
    } else {
        r.read_ue()?
    };
    h.bit_depth_chroma_minus8 = if strict {
        r.read_ue_max(8)?
    } else {
        r.read_ue()?
    };
    Ok(h)
}

/// SPS prefix through the conformance window — everything dimension readers
/// need, stopping before the bit-depth fields.
fn parse_sps_geometry_bits(r: &mut BitReader<'_>, strict: bool) -> Result<SpsHeader> {
    let mut h = SpsHeader {
        vps_id: u8::try_from(r.read_bits(4)?).map_err(|_| Error::Invalid("sps vps id overflow"))?,
        ..SpsHeader::default()
    };
    h.max_sub_layers_minus1 =
        u8::try_from(r.read_bits(3)?).map_err(|_| Error::Invalid("sps max sub layers overflow"))?;
    if strict && h.max_sub_layers_minus1 > 6 {
        return Err(Error::Invalid("sps_max_sub_layers_minus1 > 6"));
    }
    h.temporal_id_nesting_flag = r.read_flag()?;
    h.ptl = parse_ptl(r, true, u32::from(h.max_sub_layers_minus1))?;
    h.id = if strict {
        r.read_ue_max(15)?
    } else {
        r.read_ue()?
    };
    h.chroma_format_idc = if strict {
        r.read_ue_max(3)?
    } else {
        r.read_ue()?
    };
    if h.chroma_format_idc == 3 {
        h.separate_colour_plane_flag = r.read_flag()?;
    }
    h.pic_width_in_luma_samples = if strict {
        r.read_ue_max(16888)?
    } else {
        r.read_ue()?
    };
    h.pic_height_in_luma_samples = if strict {
        r.read_ue_max(16888)?
    } else {
        r.read_ue()?
    };
    if strict && (h.pic_width_in_luma_samples == 0 || h.pic_height_in_luma_samples == 0) {
        return Err(Error::Invalid("zero picture size"));
    }
    if r.read_flag()? {
        for offset in &mut h.conformance_window {
            *offset = if strict {
                r.read_ue_max(16888)?
            } else {
                r.read_ue()?
            };
        }
    }
    Ok(h)
}

/// Cropped output dimensions from an SPS RBSP, reading only through the
/// conformance window. This preserves the historical dimension-reader
/// contract: an SPS truncated right after the crop fields still yields its
/// dimensions, while truncated fields inside the prefix are errors.
/// # Errors
///
/// Returns [`Error::Truncated`] when the prefix ends mid-field and
/// [`Error::Invalid`] when the conformance window covers the picture.
pub fn sps_output_dimensions(rbsp: &[u8]) -> Result<(u32, u32)> {
    let mut r = BitReader::new(rbsp);
    let header = parse_sps_geometry_bits(&mut r, false)?;
    header
        .output_size()
        .ok_or(Error::Invalid("conformance window larger than the picture"))
}

/// `sps_range_extension()` (§7.3.2.2.2) flags; all false when absent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors the nine §7.3.2.2.2 syntax flags one-to-one"
)]
pub struct SpsRangeExt {
    pub transform_skip_rotation: bool,
    pub transform_skip_context: bool,
    pub implicit_rdpcm: bool,
    pub explicit_rdpcm: bool,
    pub extended_precision_processing: bool,
    pub intra_smoothing_disabled: bool,
    pub high_precision_offsets: bool,
    pub persistent_rice_adaptation: bool,
    pub cabac_bypass_alignment: bool,
}

/// Sequence parameter set (§7.3.2.2) with derived variables (§7.4.3.2).
#[derive(Debug, Clone, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors the §7.3.2.2 syntax fields one-to-one"
)]
pub struct Sps {
    pub vps_id: u8,
    pub id: u8,
    pub max_sub_layers_minus1: u8,
    pub temporal_id_nesting_flag: bool,
    pub ptl: ProfileTierLevel,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: bool,
    pub width: u32,
    pub height: u32,
    /// `conf_win_*_offset` (left, right, top, bottom).
    pub conf_win: [u32; 4],
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub log2_max_poc_lsb: u8,
    pub ordering: [SubLayerOrdering; 8],
    pub log2_min_cb_size: u8,
    pub log2_ctb_size: u8,
    pub log2_min_tb_size: u8,
    pub log2_max_tb_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled: bool,
    #[cfg(feature = "decoder")]
    pub scaling_lists: Option<ScalingLists>,
    pub amp_enabled: bool,
    pub sao_enabled: bool,
    pub pcm_enabled: bool,
    pub pcm_bit_depth_luma: u8,
    pub pcm_bit_depth_chroma: u8,
    pub log2_min_pcm_cb_size: u8,
    pub log2_max_pcm_cb_size: u8,
    pub pcm_loop_filter_disabled: bool,
    pub st_rps: Vec<ShortTermRps>,
    pub long_term_ref_pics_present: bool,
    /// `(lt_ref_pic_poc_lsb_sps, used_by_curr_pic_lt_sps_flag)`.
    pub lt_ref_pics: Vec<(u32, bool)>,
    pub temporal_mvp_enabled: bool,
    pub strong_intra_smoothing_enabled: bool,
    pub vui: Option<Vui>,
    pub range_extension: bool,
    pub rext: SpsRangeExt,
    pub multilayer_extension: bool,
    pub ext_3d: bool,
    pub scc_extension: bool,
    /// `ChromaArrayType`.
    pub chroma_array_type: u8,
    pub sub_width_c: u8,
    pub sub_height_c: u8,
    pub ctb_size: u32,
    pub pic_width_in_ctbs: u32,
    pub pic_height_in_ctbs: u32,
    pub pic_size_in_ctbs: u32,
    pub min_cb_size: u32,
    pub pic_width_in_min_cbs: u32,
    pub pic_height_in_min_cbs: u32,
    /// `QpBdOffsetY` / `QpBdOffsetC`.
    pub qp_bd_offset_y: i32,
    pub qp_bd_offset_c: i32,
}

impl Sps {
    /// Cropped output width / height in luma samples.
    #[must_use]
    pub fn output_size(&self) -> (u32, u32) {
        let header = self.header();
        header.output_size().unwrap_or((self.width, self.height))
    }

    /// The [`SpsHeader`] prefix of this SPS (for `hvcC` generation).
    #[must_use]
    pub fn header(&self) -> SpsHeader {
        SpsHeader {
            vps_id: self.vps_id,
            max_sub_layers_minus1: self.max_sub_layers_minus1,
            temporal_id_nesting_flag: self.temporal_id_nesting_flag,
            ptl: self.ptl.clone(),
            id: u32::from(self.id),
            chroma_format_idc: u32::from(self.chroma_format_idc),
            separate_colour_plane_flag: self.separate_colour_plane_flag,
            pic_width_in_luma_samples: self.width,
            pic_height_in_luma_samples: self.height,
            conformance_window: self.conf_win,
            bit_depth_luma_minus8: u32::from(self.bit_depth_luma).saturating_sub(8),
            bit_depth_chroma_minus8: u32::from(self.bit_depth_chroma).saturating_sub(8),
        }
    }
}

/// Parses an SPS RBSP strictly (spec maxima and derived-geometry checks).
/// # Errors
///
/// Returns [`Error::Truncated`] when the RBSP ends mid-field and
/// [`Error::Invalid`] when a field is outside its spec range.
#[allow(
    clippy::too_many_lines,
    reason = "one linear §7.3.2.2 syntax walk; splitting would scatter the RBSP field order"
)]
pub fn parse_sps(rbsp: &[u8]) -> Result<Sps> {
    let mut r = BitReader::new(rbsp);
    let header = parse_sps_header_bits(&mut r, true)?;
    let mut s = Sps {
        vps_id: header.vps_id,
        id: u8::try_from(header.id).map_err(|_| Error::Invalid("sps id overflow"))?,
        max_sub_layers_minus1: header.max_sub_layers_minus1,
        temporal_id_nesting_flag: header.temporal_id_nesting_flag,
        ptl: header.ptl.clone(),
        chroma_format_idc: u8::try_from(header.chroma_format_idc)
            .map_err(|_| Error::Invalid("chroma_format_idc overflow"))?,
        separate_colour_plane_flag: header.separate_colour_plane_flag,
        width: header.pic_width_in_luma_samples,
        height: header.pic_height_in_luma_samples,
        conf_win: header.conformance_window,
        bit_depth_luma: u8::try_from(header.bit_depth_luma_minus8 + 8)
            .map_err(|_| Error::Invalid("bit_depth_luma overflow"))?,
        bit_depth_chroma: u8::try_from(header.bit_depth_chroma_minus8 + 8)
            .map_err(|_| Error::Invalid("bit_depth_chroma overflow"))?,
        ..Sps::default()
    };
    s.log2_max_poc_lsb = u8::try_from(r.read_ue_max(12)? + 4)
        .map_err(|_| Error::Invalid("log2_max_poc_lsb overflow"))?;
    s.ordering = parse_sub_layer_ordering(&mut r, u32::from(s.max_sub_layers_minus1))?;
    s.log2_min_cb_size = u8::try_from(r.read_ue_max(3)? + 3)
        .map_err(|_| Error::Invalid("log2_min_cb_size overflow"))?;
    s.log2_ctb_size = s.log2_min_cb_size
        + u8::try_from(r.read_ue_max(3)?).map_err(|_| Error::Invalid("log2 ctb diff overflow"))?;
    if !(4..=6).contains(&s.log2_ctb_size) {
        return Err(Error::Invalid("CtbLog2SizeY outside 4..=6"));
    }
    s.log2_min_tb_size = u8::try_from(r.read_ue_max(3)? + 2)
        .map_err(|_| Error::Invalid("log2_min_tb_size overflow"))?;
    s.log2_max_tb_size = s.log2_min_tb_size
        + u8::try_from(r.read_ue_max(3)?).map_err(|_| Error::Invalid("log2 tb diff overflow"))?;
    if s.log2_max_tb_size > 5
        || s.log2_max_tb_size > s.log2_ctb_size
        || s.log2_min_tb_size >= s.log2_min_cb_size
    {
        return Err(Error::Invalid("transform block size constraints"));
    }
    // §7.4.3.2.1: hierarchy depths are at most CtbLog2SizeY - MinTbLog2SizeY.
    let max_transform_depth = u32::from(s.log2_ctb_size - s.log2_min_tb_size);
    s.max_transform_hierarchy_depth_inter = u8::try_from(r.read_ue_max(max_transform_depth)?)
        .map_err(|_| Error::Invalid("max transform depth overflow"))?;
    s.max_transform_hierarchy_depth_intra = u8::try_from(r.read_ue_max(max_transform_depth)?)
        .map_err(|_| Error::Invalid("max transform depth overflow"))?;
    s.scaling_list_enabled = r.read_flag()?;
    if s.scaling_list_enabled && r.read_flag()? {
        #[cfg(feature = "decoder")]
        {
            s.scaling_lists = Some(parse_scaling_list_data(&mut r)?);
        }
        #[cfg(not(feature = "decoder"))]
        {
            skip_scaling_list_data(&mut r)?;
        }
    }
    s.amp_enabled = r.read_flag()?;
    s.sao_enabled = r.read_flag()?;
    s.pcm_enabled = r.read_flag()?;
    if s.pcm_enabled {
        s.pcm_bit_depth_luma = u8::try_from(r.read_bits(4)? + 1)
            .map_err(|_| Error::Invalid("pcm bit depth overflow"))?;
        s.pcm_bit_depth_chroma = u8::try_from(r.read_bits(4)? + 1)
            .map_err(|_| Error::Invalid("pcm bit depth overflow"))?;
        s.log2_min_pcm_cb_size = u8::try_from(r.read_ue_max(3)? + 3)
            .map_err(|_| Error::Invalid("pcm cb size overflow"))?;
        s.log2_max_pcm_cb_size = s.log2_min_pcm_cb_size
            + u8::try_from(r.read_ue_max(3)?)
                .map_err(|_| Error::Invalid("pcm cb diff overflow"))?;
        s.pcm_loop_filter_disabled = r.read_flag()?;
        if s.pcm_bit_depth_luma > s.bit_depth_luma
            || s.pcm_bit_depth_chroma > s.bit_depth_chroma
            || s.log2_max_pcm_cb_size > 5.min(s.log2_ctb_size)
        {
            return Err(Error::Invalid("pcm parameters"));
        }
    }
    let num_st_rps = r.read_ue_max(64)? as usize;
    for idx in 0..num_st_rps {
        let set = parse_st_ref_pic_set(&mut r, idx, &s.st_rps, false)?;
        s.st_rps.push(set);
    }
    s.long_term_ref_pics_present = r.read_flag()?;
    if s.long_term_ref_pics_present {
        let n = r.read_ue_max(32)?;
        for _ in 0..n {
            let lsb = r.read_bits(u32::from(s.log2_max_poc_lsb))?;
            let used = r.read_flag()?;
            s.lt_ref_pics.push((lsb, used));
        }
    }
    s.temporal_mvp_enabled = r.read_flag()?;
    s.strong_intra_smoothing_enabled = r.read_flag()?;
    if r.read_flag()? {
        s.vui = Some(parse_vui(&mut r, u32::from(s.max_sub_layers_minus1))?);
    }
    if r.read_flag()? {
        s.range_extension = r.read_flag()?;
        s.multilayer_extension = r.read_flag()?;
        s.ext_3d = r.read_flag()?;
        s.scc_extension = r.read_flag()?;
        r.read_bits(4)?; // sps_extension_4bits
        if s.range_extension {
            s.rext = SpsRangeExt {
                transform_skip_rotation: r.read_flag()?,
                transform_skip_context: r.read_flag()?,
                implicit_rdpcm: r.read_flag()?,
                explicit_rdpcm: r.read_flag()?,
                extended_precision_processing: r.read_flag()?,
                intra_smoothing_disabled: r.read_flag()?,
                high_precision_offsets: r.read_flag()?,
                persistent_rice_adaptation: r.read_flag()?,
                cabac_bypass_alignment: r.read_flag()?,
            };
        }
    }

    // Derived variables (§7.4.3.2.1).
    s.chroma_array_type = if s.separate_colour_plane_flag {
        0
    } else {
        s.chroma_format_idc
    };
    (s.sub_width_c, s.sub_height_c) = match s.chroma_format_idc {
        1 => (2, 2),
        2 => (2, 1),
        _ => (1, 1),
    };
    s.ctb_size = 1 << s.log2_ctb_size;
    s.pic_width_in_ctbs = s.width.div_ceil(s.ctb_size);
    s.pic_height_in_ctbs = s.height.div_ceil(s.ctb_size);
    s.pic_size_in_ctbs = s
        .pic_width_in_ctbs
        .checked_mul(s.pic_height_in_ctbs)
        .ok_or(Error::Overflow("picture size in CTBs overflow"))?;
    s.min_cb_size = 1 << s.log2_min_cb_size;
    if !s.width.is_multiple_of(s.min_cb_size) || !s.height.is_multiple_of(s.min_cb_size) {
        return Err(Error::Invalid("picture size not a multiple of MinCbSizeY"));
    }
    s.pic_width_in_min_cbs = s.width / s.min_cb_size;
    s.pic_height_in_min_cbs = s.height / s.min_cb_size;
    s.qp_bd_offset_y = 6 * (i32::from(s.bit_depth_luma) - 8);
    s.qp_bd_offset_c = 6 * (i32::from(s.bit_depth_chroma) - 8);
    let crop_w = u32::from(s.sub_width_c)
        .checked_mul(
            s.conf_win[0]
                .checked_add(s.conf_win[1])
                .ok_or(Error::Overflow("conformance window overflow"))?,
        )
        .ok_or(Error::Overflow("conformance window overflow"))?;
    let crop_h = u32::from(s.sub_height_c)
        .checked_mul(
            s.conf_win[2]
                .checked_add(s.conf_win[3])
                .ok_or(Error::Overflow("conformance window overflow"))?,
        )
        .ok_or(Error::Overflow("conformance window overflow"))?;
    if crop_w >= s.width || crop_h >= s.height {
        return Err(Error::Invalid("conformance window larger than the picture"));
    }
    Ok(s)
}

/// Picture parameter set (§7.3.2.3), scalar fields.
#[derive(Debug, Clone, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors the §7.3.2.3 syntax fields one-to-one"
)]
pub struct Pps {
    pub id: u8,
    pub sps_id: u8,
    pub dependent_slice_segments_enabled: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled: bool,
    pub cabac_init_present: bool,
    pub num_ref_idx_l0_default_active: u8,
    pub num_ref_idx_l1_default_active: u8,
    pub init_qp: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip_enabled: bool,
    pub cu_qp_delta_enabled: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets_present: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass_enabled: bool,
    pub tiles_enabled: bool,
    pub entropy_coding_sync_enabled: bool,
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    pub uniform_spacing: bool,
    /// Explicit `column_width_minus1 + 1` values (all but the last column).
    pub column_widths: Vec<u32>,
    pub row_heights: Vec<u32>,
    pub loop_filter_across_tiles_enabled: bool,
    pub loop_filter_across_slices_enabled: bool,
    pub deblocking_filter_control_present: bool,
    pub deblocking_filter_override_enabled: bool,
    pub deblocking_filter_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    #[cfg(feature = "decoder")]
    pub scaling_lists: Option<ScalingLists>,
    pub lists_modification_present: bool,
    pub log2_parallel_merge_level: u8,
    pub slice_segment_header_extension_present: bool,
    pub range_extension: bool,
    pub multilayer_extension: bool,
    pub ext_3d: bool,
    pub scc_extension: bool,
    /// `pps_range_extension()` (§7.3.2.3.2); range-neutral defaults when absent.
    pub log2_max_transform_skip_block_size: u8,
    pub cross_component_prediction_enabled: bool,
    pub chroma_qp_offset_list_enabled: bool,
    pub diff_cu_chroma_qp_offset_depth: u8,
    pub cb_qp_offset_list: Vec<i32>,
    pub cr_qp_offset_list: Vec<i32>,
    pub log2_sao_offset_scale_luma: u8,
    pub log2_sao_offset_scale_chroma: u8,
}

/// Parses a PPS RBSP.
/// # Errors
///
/// Returns [`Error::Truncated`] when the RBSP ends mid-field and
/// [`Error::Invalid`] when a field is outside its spec range.
#[allow(
    clippy::too_many_lines,
    reason = "one linear §7.3.2.3 syntax walk; splitting would scatter the RBSP field order"
)]
pub fn parse_pps(rbsp: &[u8]) -> Result<Pps> {
    let mut r = BitReader::new(rbsp);
    let mut p = Pps {
        id: u8::try_from(r.read_ue_max(63)?).map_err(|_| Error::Invalid("pps id overflow"))?,
        sps_id: u8::try_from(r.read_ue_max(15)?)
            .map_err(|_| Error::Invalid("pps sps id overflow"))?,
        ..Pps::default()
    };
    p.dependent_slice_segments_enabled = r.read_flag()?;
    p.output_flag_present = r.read_flag()?;
    p.num_extra_slice_header_bits =
        u8::try_from(r.read_bits(3)?).map_err(|_| Error::Invalid("extra slice bits overflow"))?;
    p.sign_data_hiding_enabled = r.read_flag()?;
    p.cabac_init_present = r.read_flag()?;
    p.num_ref_idx_l0_default_active =
        u8::try_from(r.read_ue_max(14)? + 1).map_err(|_| Error::Invalid("ref idx overflow"))?;
    p.num_ref_idx_l1_default_active =
        u8::try_from(r.read_ue_max(14)? + 1).map_err(|_| Error::Invalid("ref idx overflow"))?;
    // Range-check the se value before adding: a crafted codeword can decode
    // to i32::MAX, and `26 + i32::MAX` would overflow.
    let init_qp_minus26 = r.read_se()?;
    if !(-74..=25).contains(&init_qp_minus26) {
        return Err(Error::Invalid("init_qp_minus26"));
    }
    p.init_qp = 26 + init_qp_minus26;
    p.constrained_intra_pred = r.read_flag()?;
    p.transform_skip_enabled = r.read_flag()?;
    p.cu_qp_delta_enabled = r.read_flag()?;
    if p.cu_qp_delta_enabled {
        p.diff_cu_qp_delta_depth = u8::try_from(r.read_ue_max(3)?)
            .map_err(|_| Error::Invalid("diff qp depth overflow"))?;
    }
    p.cb_qp_offset = r.read_se()?;
    p.cr_qp_offset = r.read_se()?;
    if !(-12..=12).contains(&p.cb_qp_offset) || !(-12..=12).contains(&p.cr_qp_offset) {
        return Err(Error::Invalid("pps_cb/cr_qp_offset"));
    }
    p.slice_chroma_qp_offsets_present = r.read_flag()?;
    p.weighted_pred = r.read_flag()?;
    p.weighted_bipred = r.read_flag()?;
    p.transquant_bypass_enabled = r.read_flag()?;
    p.tiles_enabled = r.read_flag()?;
    p.entropy_coding_sync_enabled = r.read_flag()?;
    p.num_tile_columns = 1;
    p.num_tile_rows = 1;
    p.loop_filter_across_tiles_enabled = true;
    if p.tiles_enabled {
        p.num_tile_columns = r.read_ue_max(19)? + 1;
        p.num_tile_rows = r.read_ue_max(21)? + 1;
        p.uniform_spacing = r.read_flag()?;
        if !p.uniform_spacing {
            // Each entry costs at least one RBSP bit: reject counts the
            // remaining RBSP cannot contain, then reserve fallibly. The
            // 1055 bound is Level 6.2's max (16888 samples / 16px CTB - 1).
            let columns = p.num_tile_columns - 1;
            let rows = p.num_tile_rows - 1;
            if usize::try_from(columns).unwrap_or(usize::MAX) > r.remaining_bits()
                || usize::try_from(rows).unwrap_or(usize::MAX) > r.remaining_bits()
            {
                return Err(Error::Truncated("tile table exceeds RBSP"));
            }
            p.column_widths
                .try_reserve_exact(usize::try_from(columns).unwrap_or(0))
                .map_err(|_| Error::Allocation("tile column widths"))?;
            p.row_heights
                .try_reserve_exact(usize::try_from(rows).unwrap_or(0))
                .map_err(|_| Error::Allocation("tile row heights"))?;
            for _ in 1..p.num_tile_columns {
                p.column_widths.push(r.read_ue_max(1055)? + 1);
            }
            for _ in 1..p.num_tile_rows {
                p.row_heights.push(r.read_ue_max(1055)? + 1);
            }
        }
        p.loop_filter_across_tiles_enabled = r.read_flag()?;
    }
    p.loop_filter_across_slices_enabled = r.read_flag()?;
    p.deblocking_filter_control_present = r.read_flag()?;
    if p.deblocking_filter_control_present {
        p.deblocking_filter_override_enabled = r.read_flag()?;
        p.deblocking_filter_disabled = r.read_flag()?;
        if !p.deblocking_filter_disabled {
            p.beta_offset_div2 = r.read_se()?;
            p.tc_offset_div2 = r.read_se()?;
            if !(-6..=6).contains(&p.beta_offset_div2) || !(-6..=6).contains(&p.tc_offset_div2) {
                return Err(Error::Invalid("pps beta/tc offset"));
            }
        }
    }
    if r.read_flag()? {
        #[cfg(feature = "decoder")]
        {
            p.scaling_lists = Some(parse_scaling_list_data(&mut r)?);
        }
        #[cfg(not(feature = "decoder"))]
        {
            skip_scaling_list_data(&mut r)?;
        }
    }
    p.lists_modification_present = r.read_flag()?;
    p.log2_parallel_merge_level = u8::try_from(r.read_ue_max(4)? + 2)
        .map_err(|_| Error::Invalid("log2 parallel merge overflow"))?;
    p.slice_segment_header_extension_present = r.read_flag()?;
    p.log2_max_transform_skip_block_size = 2;
    if r.read_flag()? {
        p.range_extension = r.read_flag()?;
        p.multilayer_extension = r.read_flag()?;
        p.ext_3d = r.read_flag()?;
        p.scc_extension = r.read_flag()?;
        r.read_bits(4)?; // pps_extension_4bits
        if p.range_extension {
            if p.transform_skip_enabled {
                p.log2_max_transform_skip_block_size = u8::try_from(r.read_ue_max(3)? + 2)
                    .map_err(|_| Error::Invalid("transform skip size overflow"))?;
            }
            p.cross_component_prediction_enabled = r.read_flag()?;
            p.chroma_qp_offset_list_enabled = r.read_flag()?;
            if p.chroma_qp_offset_list_enabled {
                p.diff_cu_chroma_qp_offset_depth = u8::try_from(r.read_ue_max(3)?)
                    .map_err(|_| Error::Invalid("chroma qp depth overflow"))?;
                let n = r.read_ue_max(5)? + 1;
                for _ in 0..n {
                    let cb = r.read_se()?;
                    let cr = r.read_se()?;
                    if !(-12..=12).contains(&cb) || !(-12..=12).contains(&cr) {
                        return Err(Error::Invalid("cb/cr_qp_offset_list"));
                    }
                    p.cb_qp_offset_list.push(cb);
                    p.cr_qp_offset_list.push(cr);
                }
            }
            p.log2_sao_offset_scale_luma = u8::try_from(r.read_ue_max(6)?)
                .map_err(|_| Error::Invalid("sao scale overflow"))?;
            p.log2_sao_offset_scale_chroma = u8::try_from(r.read_ue_max(6)?)
                .map_err(|_| Error::Invalid("sao scale overflow"))?;
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::{BitReader, Error, parse_pps, parse_sps, parse_sps_header, parse_st_ref_pic_set};

    struct BitWriter {
        bytes: Vec<u8>,
        bit: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit: 0,
            }
        }
        fn write(&mut self, value: u32, count: usize) {
            for shift in (0..count).rev() {
                let index = self.bit / 8;
                if index == self.bytes.len() {
                    self.bytes.push(0);
                }
                if shift < 32 && (value >> shift.min(31)) & 1 == 1 {
                    self.bytes[index] |= 1 << (7 - (self.bit % 8));
                }
                self.bit += 1;
            }
        }
        fn ue(&mut self, value: u32) {
            let code = value.saturating_add(1);
            let width = 32_u32.saturating_sub(code.leading_zeros()) as usize;
            self.write(0, width.saturating_sub(1));
            self.write(code, width);
        }
        fn se(&mut self, value: i32) {
            // §9.3: positive v maps to codeNum 2*v-1, zero/negative to -2*v.
            let code = if value <= 0 {
                u32::try_from(value.checked_mul(-2).unwrap_or(0)).unwrap_or(0)
            } else {
                u32::try_from(
                    value
                        .checked_mul(2)
                        .and_then(|v| v.checked_sub(1))
                        .unwrap_or(0),
                )
                .unwrap_or(0)
            };
            self.ue(code);
        }
    }

    fn ptl(bits: &mut BitWriter, max_sub: u32) {
        bits.write(0x01, 8); // profile_space=0 tier=0 profile_idc=1
        bits.write(0x6000_0000, 32); // compatibility flags
        bits.write(0, 48); // constraint flags
        bits.write(120, 8); // level_idc
        if max_sub > 0 {
            for _ in 0..max_sub {
                bits.write(0, 1);
                bits.write(0, 1);
            }
            bits.write(0, 2 * (8 - max_sub) as usize);
        }
    }

    /// Full SPS: 1920x1088 coded, bottom crop 2 (SubHeightC=2 -> 1084),
    /// 8-bit, VUI `bt2020` full-range, matrix 9.
    fn full_sps_rbsp() -> Vec<u8> {
        let mut b = BitWriter::new();
        b.write(0, 4); // vps id
        b.write(0, 3); // max_sub_layers_minus1
        b.write(1, 1); // temporal nesting
        ptl(&mut b, 0);
        b.ue(0); // sps id
        b.ue(1); // chroma 4:2:0
        b.ue(1920);
        b.ue(1088);
        b.write(1, 1); // conformance window
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(2);
        b.ue(0); // bit_depth_luma_minus8
        b.ue(0); // bit_depth_chroma_minus8
        b.ue(0); // log2_max_poc_lsb_minus4
        b.write(1, 1); // sub_layer_ordering_info_present
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(0); // log2_min_cb_size_minus3
        b.ue(2); // log2_diff_cb_ctb -> ctb 32
        b.ue(0); // log2_min_tb_size_minus2
        b.ue(1); // log2_diff_tb -> max_tb 8
        b.ue(0); // hierarchy depth inter
        b.ue(0); // intra
        b.write(0, 1); // scaling_list_enabled
        b.write(0, 1); // amp
        b.write(0, 1); // sao
        b.write(0, 1); // pcm
        b.ue(0); // num_short_term_ref_pic_sets
        b.write(0, 1); // long_term_ref_pics_present
        b.write(0, 1); // temporal_mvp
        b.write(0, 1); // strong_intra_smoothing
        b.write(1, 1); // vui present
        b.write(0, 1); // aspect ratio present
        b.write(0, 1); // overscan present
        b.write(1, 1); // video signal type present
        b.write(5, 3); // video_format
        b.write(1, 1); // full range
        b.write(1, 1); // colour description present
        b.write(9, 8); // primaries bt2020
        b.write(16, 8); // transfer bt2020-10bit
        b.write(9, 8); // matrix bt2020
        b.write(0, 1); // chroma loc present
        b.write(0, 1); // neutral chroma
        b.write(0, 1); // field_seq
        b.write(0, 1); // frame_field_info
        b.write(0, 1); // default display window
        b.write(0, 1); // timing info
        b.write(0, 1); // bitstream restriction
        b.write(0, 1); // sps_extension_present
        b.bytes
    }

    #[test]
    fn full_sps_yields_geometry_chroma_bitdepth_and_vui() -> Result<(), Error> {
        let sps = parse_sps(&full_sps_rbsp())?;
        assert_eq!(sps.width, 1920);
        assert_eq!(sps.height, 1088);
        assert_eq!(sps.output_size(), (1920, 1084));
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.chroma_array_type, 1);
        assert_eq!((sps.sub_width_c, sps.sub_height_c), (2, 2));
        assert_eq!((sps.bit_depth_luma, sps.bit_depth_chroma), (8, 8));
        assert_eq!(sps.ptl.profile_idc(), 1);
        assert_eq!(sps.ptl.profile(), 1);
        assert_eq!(sps.ptl.level_idc, 120);
        assert_eq!(sps.ptl.profile_compatibility_flags, [0x60, 0, 0, 0]);
        let vui = sps.vui.as_ref().ok_or(Error::Invalid("vui expected"))?;
        assert!(vui.video_full_range_flag);
        assert!(vui.colour_description_present_flag);
        assert_eq!(
            (
                vui.colour_primaries,
                vui.transfer_characteristics,
                vui.matrix_coeffs
            ),
            (9, 16, 9)
        );
        assert_eq!(sps.ctb_size, 32);
        assert_eq!(sps.pic_width_in_ctbs, 60);
        assert_eq!(sps.pic_height_in_ctbs, 34);
        Ok(())
    }

    #[test]
    fn header_prefix_stops_after_bit_depth() -> Result<(), Error> {
        // RBSP ending right after bit_depth_chroma parses as a header but
        // must fail the strict full parse.
        let mut b = BitWriter::new();
        b.write(0, 4);
        b.write(0, 3);
        b.write(1, 1);
        ptl(&mut b, 0);
        b.ue(0);
        b.ue(1);
        b.ue(256);
        b.ue(256);
        b.write(0, 1); // no conformance window
        b.ue(2); // 10-bit luma
        b.ue(2); // 10-bit chroma
        let header = parse_sps_header(&b.bytes)?;
        assert_eq!(header.output_size(), Some((256, 256)));
        assert_eq!(
            (header.bit_depth_luma_minus8, header.bit_depth_chroma_minus8),
            (2, 2)
        );
        assert!(parse_sps(&b.bytes).is_err());
        Ok(())
    }

    #[test]
    fn sub_layer_flags_precede_all_payloads() -> Result<(), Error> {
        // max_sub=2; sub0 profile-only, sub1 level-only, both orders must
        // land on the same sps_id/dimensions.
        let build = |sub0: (u32, u32), sub1: (u32, u32), swap: bool| {
            let mut b = BitWriter::new();
            b.write(0, 4);
            b.write(2, 3);
            b.write(1, 1);
            b.write(1, 8);
            b.write(0, 32);
            b.write(0, 48);
            b.write(120, 8);
            b.write(sub0.0, 1);
            b.write(sub0.1, 1);
            b.write(sub1.0, 1);
            b.write(sub1.1, 1);
            b.write(0, 12); // reserved for sublayers 2..8
            let profile_payload = |b: &mut BitWriter| {
                b.write(2, 8);
                b.write(0, 32);
                b.write(0, 32);
                b.write(0, 16);
            };
            let level_payload = |b: &mut BitWriter| b.write(123, 8);
            if swap {
                level_payload(&mut b);
                profile_payload(&mut b);
            } else {
                profile_payload(&mut b);
                level_payload(&mut b);
            }
            b.ue(0);
            b.ue(1);
            b.ue(1920);
            b.ue(1080);
            b.write(0, 1);
            b.ue(0);
            b.ue(0);
            b.bytes
        };
        let a = parse_sps_header(&build((1, 0), (0, 1), false))?;
        let other = parse_sps_header(&build((0, 1), (1, 0), true))?;
        assert_eq!(a.output_size(), Some((1920, 1080)));
        assert_eq!(other.output_size(), Some((1920, 1080)));
        assert_eq!(a.max_sub_layers_minus1, 2);
        Ok(())
    }

    #[test]
    fn vui_without_colour_description_keeps_zero_matrix() -> Result<(), Error> {
        // Rebuild full SPS but with colour_description absent and limited
        // range: matrix_coeffs must stay 0 (legacy sentinel) while the
        // header-level parse still succeeds.
        let mut b = BitWriter::new();
        b.write(0, 4);
        b.write(0, 3);
        b.write(1, 1);
        ptl(&mut b, 0);
        b.ue(0);
        b.ue(1);
        b.ue(64);
        b.ue(64);
        b.write(0, 1);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.write(1, 1);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(0); // log2_min_cb_size_minus3
        b.ue(2); // log2_diff_cb_ctb -> ctb log2 = 5
        b.ue(0); // log2_min_tb_size_minus2
        b.ue(1); // log2_diff_tb
        b.ue(1); // hierarchy inter
        b.ue(0); // intra
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.ue(0);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(1, 1); // vui
        b.write(0, 1); // aspect
        b.write(0, 1); // overscan
        b.write(1, 1); // video signal
        b.write(5, 3);
        b.write(0, 1); // limited range
        b.write(0, 1); // no colour description
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 1); // extension
        let sps = parse_sps(&b.bytes)?;
        let vui = sps.vui.ok_or(Error::Invalid("vui expected"))?;
        assert_eq!(vui.matrix_coeffs, 0);
        assert!(!vui.colour_description_present_flag);
        assert!(!vui.video_full_range_flag);
        Ok(())
    }

    #[test]
    fn st_rps_explicit_and_predicted_derivations() -> Result<(), Error> {
        // Explicit set 0: num_neg=2 deltas(1,2), num_pos=1 delta(1), all used.
        let mut b = BitWriter::new();
        b.ue(2);
        b.ue(1);
        b.ue(0);
        b.write(1, 1);
        b.ue(1);
        b.write(1, 1);
        b.ue(0);
        b.write(1, 1);
        let mut r = BitReader::new(&b.bytes);
        let s0 = parse_st_ref_pic_set(&mut r, 0, &[], false)?;
        assert_eq!(s0.neg, [(-1, true), (-3, true)]);
        assert_eq!(s0.pos, [(1, true)]);
        // Predicted set 1 from set 0 with deltaRps=-1, all flags used.
        let mut b = BitWriter::new();
        b.write(1, 1); // inter_rps_pred_flag
        b.write(1, 1); // delta_rps_sign
        b.ue(0); // abs_delta_rps_minus1
        b.write(0xF, 4); // used flags for j=0..=3
        let mut r = BitReader::new(&b.bytes);
        let s1 = parse_st_ref_pic_set(&mut r, 1, std::slice::from_ref(&s0), false)?;
        assert_eq!(s1.neg, [(-1, true), (-2, true), (-4, true)]);
        assert_eq!(s1.pos, Vec::<(i32, bool)>::new());
        Ok(())
    }

    #[test]
    fn minimal_pps_parses_scalar_fields() -> Result<(), Error> {
        let mut b = BitWriter::new();
        b.ue(0); // pps id
        b.ue(0); // sps id
        b.write(0, 1); // dependent slice segments
        b.write(0, 1); // output flag present
        b.write(0, 3); // num_extra_slice_header_bits
        b.write(0, 1); // sign data hiding
        b.write(0, 1); // cabac init present
        b.ue(0); // ref l0 - 1
        b.ue(0); // ref l1 - 1
        b.se(0); // init_qp_minus26
        b.write(0, 1); // constrained intra
        b.write(0, 1); // transform skip
        b.write(0, 1); // cu qp delta
        b.se(0); // cb offset
        b.se(0); // cr offset
        b.write(0, 1); // slice chroma qp offsets present
        b.write(0, 1); // weighted pred
        b.write(0, 1); // weighted bipred
        b.write(0, 1); // transquant bypass
        b.write(0, 1); // tiles enabled
        b.write(0, 1); // entropy sync
        b.write(1, 1); // loop filter across slices
        b.write(0, 1); // deblocking control present
        b.write(0, 1); // scaling list data present
        b.write(0, 1); // lists modification present
        b.ue(0); // log2_parallel_merge_level_minus2
        b.write(0, 1); // slice segment header extension present
        b.write(0, 1); // pps extension present
        let pps = parse_pps(&b.bytes)?;
        assert_eq!(pps.init_qp, 26);
        assert_eq!(
            (
                pps.num_ref_idx_l0_default_active,
                pps.num_ref_idx_l1_default_active
            ),
            (1, 1)
        );
        assert_eq!(pps.log2_parallel_merge_level, 2);
        assert_eq!(pps.log2_max_transform_skip_block_size, 2);
        assert!(!pps.tiles_enabled);
        Ok(())
    }

    #[test]
    fn dimensions_stop_at_conformance_window() -> Result<(), Error> {
        // Historical dimension-reader contract: an SPS ending right after
        // the conformance window still yields cropped dimensions, even
        // though the bit-depth fields (and thus the header) are missing.
        let mut b = BitWriter::new();
        b.write(0, 4);
        b.write(0, 3);
        b.write(1, 1);
        ptl(&mut b, 0);
        b.ue(0);
        b.ue(1);
        b.ue(1920);
        b.ue(1088);
        b.write(1, 1);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(2); // bottom crop: 2 * SubHeightC(2) = 4 -> 1084
        assert_eq!(super::sps_output_dimensions(&b.bytes)?, (1920, 1084));
        assert!(parse_sps_header(&b.bytes).is_err());
        Ok(())
    }

    #[test]
    fn truncated_rbsp_is_an_error_not_zero_padding() {
        assert!(parse_sps(&[0x01, 0x01]).is_err());
        assert!(parse_sps_header(&[]).is_err());
    }

    #[test]
    fn pps_init_qp_maximal_se_is_invalid_not_overflow() {
        // Minimal PPS prefix up to init_qp_minus26, encoded as the maximal
        // se codeword (codeNum 0xFFFFFFFD -> i32::MAX): must be a clean
        // Invalid error, never an arithmetic panic.
        let mut b = BitWriter::new();
        b.ue(0);
        b.ue(0);
        b.write(0, 1);
        b.write(0, 1);
        b.write(0, 3);
        b.write(0, 1);
        b.write(0, 1);
        b.ue(0);
        b.ue(0);
        b.ue(0xFFFF_FFFD);
        assert!(matches!(
            parse_pps(&b.bytes),
            Err(Error::Invalid("init_qp_minus26"))
        ));
    }
}
