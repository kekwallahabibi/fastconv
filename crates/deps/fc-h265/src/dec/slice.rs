//! HEVC NAL-unit classification, `slice_segment_header()` parsing (§7.3.6.1),
//! weighted prediction tables (§7.3.6.3), POC derivation (§8.3.1), RPS
//! derivation (§8.3.2), reference picture list construction (§8.3.4), and
//! tile-grid derivation (§6.5.1).

use crate::bits::BitReader;
use crate::dec::dpb::{Dpb, Picture, RefStatus};
use crate::dec::{DecodeError, DecodeResult};
use crate::ps::{Pps, ShortTermRps, Sps, parse_st_ref_pic_set};

/// HEVC VCL and non-VCL NAL unit types (§7.4.2.2, Table 7-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NalUnitType {
    TrailN,
    TrailR,
    TsaN,
    TsaR,
    StsaN,
    StsaR,
    RadlN,
    RadlR,
    RaslN,
    RaslR,
    BlaWLp,
    BlaWRadl,
    BlaNLp,
    IdrWRadl,
    IdrNLp,
    CraNut,
    VpsNut,
    SpsNut,
    PpsNut,
    AudNut,
    EosNut,
    EobNut,
    FdNut,
    PrefixSeiNut,
    SuffixSeiNut,
    Other(u8),
}

impl NalUnitType {
    /// Classifies a 6-bit `nal_unit_type` value.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::TrailN,
            1 => Self::TrailR,
            2 => Self::TsaN,
            3 => Self::TsaR,
            4 => Self::StsaN,
            5 => Self::StsaR,
            6 => Self::RadlN,
            7 => Self::RadlR,
            8 => Self::RaslN,
            9 => Self::RaslR,
            16 => Self::BlaWLp,
            17 => Self::BlaWRadl,
            18 => Self::BlaNLp,
            19 => Self::IdrWRadl,
            20 => Self::IdrNLp,
            21 => Self::CraNut,
            32 => Self::VpsNut,
            33 => Self::SpsNut,
            34 => Self::PpsNut,
            35 => Self::AudNut,
            36 => Self::EosNut,
            37 => Self::EobNut,
            38 => Self::FdNut,
            39 => Self::PrefixSeiNut,
            40 => Self::SuffixSeiNut,
            other => Self::Other(other),
        }
    }

    /// Raw 6-bit `nal_unit_type`.
    #[must_use]
    pub const fn raw(self) -> u8 {
        match self {
            Self::TrailN => 0,
            Self::TrailR => 1,
            Self::TsaN => 2,
            Self::TsaR => 3,
            Self::StsaN => 4,
            Self::StsaR => 5,
            Self::RadlN => 6,
            Self::RadlR => 7,
            Self::RaslN => 8,
            Self::RaslR => 9,
            Self::BlaWLp => 16,
            Self::BlaWRadl => 17,
            Self::BlaNLp => 18,
            Self::IdrWRadl => 19,
            Self::IdrNLp => 20,
            Self::CraNut => 21,
            Self::VpsNut => 32,
            Self::SpsNut => 33,
            Self::PpsNut => 34,
            Self::AudNut => 35,
            Self::EosNut => 36,
            Self::EobNut => 37,
            Self::FdNut => 38,
            Self::PrefixSeiNut => 39,
            Self::SuffixSeiNut => 40,
            Self::Other(v) => v,
        }
    }

    /// Whether this NAL carries a coded slice segment (VCL, types 0..=31).
    #[must_use]
    pub const fn is_vcl(self) -> bool {
        self.raw() < 32
    }

    /// Whether this is an IRAP picture (`BLA_W_LP..=RSV_IRAP_VCL23`, 16..=23).
    #[must_use]
    pub const fn is_irap(self) -> bool {
        let r = self.raw();
        r >= 16 && r <= 23
    }

    /// Whether this is an IDR picture (`IDR_W_RADL` or `IDR_N_LP`).
    #[must_use]
    pub const fn is_idr(self) -> bool {
        matches!(self, Self::IdrWRadl | Self::IdrNLp)
    }

    /// Whether this is a BLA picture (`16..=18`).
    #[must_use]
    pub const fn is_bla(self) -> bool {
        matches!(self, Self::BlaWLp | Self::BlaWRadl | Self::BlaNLp)
    }

    /// Whether this is a CRA picture (`21`).
    #[must_use]
    pub const fn is_cra(self) -> bool {
        matches!(self, Self::CraNut)
    }

    /// Whether this is a RASL picture (`RASL_N` or `RASL_R`).
    #[must_use]
    pub const fn is_rasl(self) -> bool {
        matches!(self, Self::RaslN | Self::RaslR)
    }

    /// Whether this is a sub-layer non-reference picture (`TRAIL_N`, `TSA_N`,
    /// `STSA_N`, `RADL_N`, `RASL_N`, or even reserved types 10/12/14).
    #[must_use]
    pub const fn is_non_ref(self) -> bool {
        let r = self.raw();
        r <= 14 && r.is_multiple_of(2)
    }
}

/// Parsed two-byte HEVC NAL unit header (§7.3.1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub nal_unit_type: NalUnitType,
    pub layer_id: u8,
    /// `nuh_temporal_id_plus1 - 1` (`0..=6`).
    pub temporal_id: u8,
}

impl NalHeader {
    /// Parses the 2-byte NAL header from a raw NAL unit (without start code).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Truncated`] when shorter than 2 bytes and
    /// [`DecodeError::Invalid`] when `forbidden_zero_bit != 0` or
    /// `nuh_temporal_id_plus1 == 0`.
    pub fn parse(nalu: &[u8]) -> DecodeResult<Self> {
        let b0 = *nalu
            .first()
            .ok_or(DecodeError::Truncated("NAL shorter than 2 bytes"))?;
        let b1 = *nalu
            .get(1)
            .ok_or(DecodeError::Truncated("NAL shorter than 2 bytes"))?;
        if b0 & 0x80 != 0 {
            return Err(DecodeError::Invalid("NAL forbidden_zero_bit set"));
        }
        let nal_unit_type = NalUnitType::from_u8((b0 >> 1) & 0x3F);
        let layer_id = ((b0 & 1) << 5) | (b1 >> 3);
        let tid_plus1 = b1 & 0x07;
        if tid_plus1 == 0 {
            return Err(DecodeError::Invalid("nuh_temporal_id_plus1 == 0"));
        }
        Ok(Self {
            nal_unit_type,
            layer_id,
            temporal_id: tid_plus1 - 1,
        })
    }
}

/// HEVC slice type (Table 7-7).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SliceType {
    /// Bi-predictive slice (0).
    B = 0,
    /// Predictive slice (1).
    P = 1,
    /// Intra slice (2).
    #[default]
    I = 2,
}

impl SliceType {
    /// `initType` for CABAC context initialization (§9.3.2.2, Table 9-3):
    /// `0 = I`, `1 = P`, `2 = B` (with `cabac_init_flag` swapping 1 and 2).
    #[must_use]
    pub const fn cabac_init_type(self, cabac_init_flag: bool) -> usize {
        match self {
            Self::I => 0,
            Self::P => {
                if cabac_init_flag {
                    2
                } else {
                    1
                }
            }
            Self::B => {
                if cabac_init_flag {
                    1
                } else {
                    2
                }
            }
        }
    }
}

/// Explicit weighted prediction table (§7.3.6.3) for L0 and L1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredWeightTable {
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    /// `[list 0..2][ref_idx 0..16]`.
    pub luma_weight: [[i32; 16]; 2],
    /// `[list 0..2][ref_idx 0..16]`.
    pub luma_offset: [[i32; 16]; 2],
    /// `[list 0..2][ref_idx 0..16][comp 0=Cb, 1=Cr]`.
    pub chroma_weight: [[[i32; 2]; 16]; 2],
    /// `[list 0..2][ref_idx 0..16][comp 0=Cb, 1=Cr]`.
    pub chroma_offset: [[[i32; 2]; 16]; 2],
}

impl Default for PredWeightTable {
    fn default() -> Self {
        Self {
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight: [[1; 16]; 2],
            luma_offset: [[0; 16]; 2],
            chroma_weight: [[[1; 2]; 16]; 2],
            chroma_offset: [[[0; 2]; 16]; 2],
        }
    }
}

/// Derived long-term reference entry signaled in the slice header.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LongTermRefEntry {
    pub poc_lsb: u32,
    pub used_by_curr_pic: bool,
    pub delta_poc_msb_present: bool,
    pub delta_poc_msb_cycle: u32,
}

/// Parsed `slice_segment_header()` (§7.3.6.1).
#[derive(Debug, Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors the §7.3.6.1 slice header flags one-to-one"
)]
pub struct SliceHeader {
    pub nal_unit_type: NalUnitType,
    pub temporal_id: u8,
    pub first_slice_segment_in_pic: bool,
    pub no_output_of_prior_pics: bool,
    pub pps_id: u8,
    pub dependent_slice_segment: bool,
    pub slice_segment_address: u32,
    pub slice_type: SliceType,
    pub pic_output_flag: bool,
    pub colour_plane_id: u8,
    pub slice_pic_order_cnt_lsb: u32,
    pub st_rps: ShortTermRps,
    pub lt_refs: Vec<LongTermRefEntry>,
    pub slice_temporal_mvp_enabled: bool,
    pub slice_sao_luma: bool,
    pub slice_sao_chroma: bool,
    pub num_ref_idx_l0_active: u8,
    pub num_ref_idx_l1_active: u8,
    pub ref_pic_list_mod_l0: Option<Vec<u8>>,
    pub ref_pic_list_mod_l1: Option<Vec<u8>>,
    pub mvd_l1_zero: bool,
    pub cabac_init_flag: bool,
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u8,
    pub pred_weight: Option<PredWeightTable>,
    pub max_num_merge_cand: u8,
    pub slice_qp_y: i32,
    pub slice_cb_qp_offset: i32,
    pub slice_cr_qp_offset: i32,
    pub cu_chroma_qp_offset_enabled: bool,
    pub deblocking_filter_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices_enabled: bool,
    /// `entry_point_offset_minus1[i] + 1` in bytes.
    pub entry_point_offsets: Vec<usize>,
    /// Byte offset inside the RBSP where `slice_segment_data()` begins.
    pub data_byte_offset: usize,
    /// Derived `PicOrderCntVal` (populated by [`derive_poc`]).
    pub poc: i32,
}

impl Default for SliceHeader {
    fn default() -> Self {
        Self {
            nal_unit_type: NalUnitType::IdrWRadl,
            temporal_id: 0,
            first_slice_segment_in_pic: true,
            no_output_of_prior_pics: false,
            pps_id: 0,
            dependent_slice_segment: false,
            slice_segment_address: 0,
            slice_type: SliceType::I,
            pic_output_flag: true,
            colour_plane_id: 0,
            slice_pic_order_cnt_lsb: 0,
            st_rps: ShortTermRps::default(),
            lt_refs: Vec::new(),
            slice_temporal_mvp_enabled: false,
            slice_sao_luma: false,
            slice_sao_chroma: false,
            num_ref_idx_l0_active: 0,
            num_ref_idx_l1_active: 0,
            ref_pic_list_mod_l0: None,
            ref_pic_list_mod_l1: None,
            mvd_l1_zero: false,
            cabac_init_flag: false,
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            pred_weight: None,
            max_num_merge_cand: 5,
            slice_qp_y: 26,
            slice_cb_qp_offset: 0,
            slice_cr_qp_offset: 0,
            cu_chroma_qp_offset_enabled: false,
            deblocking_filter_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            loop_filter_across_slices_enabled: true,
            entry_point_offsets: Vec::new(),
            data_byte_offset: 0,
            poc: 0,
        }
    }
}

/// Peeks `slice_pic_parameter_set_id` from the start of a slice segment RBSP
/// so callers can look up the active PPS/SPS before full header parsing.
///
/// # Errors
///
/// Returns [`DecodeError::Truncated`] or [`DecodeError::Invalid`] if the
/// prefix is malformed or `pps_id > 63`.
pub fn peek_slice_pps_id(rbsp: &[u8], nal_unit_type: NalUnitType) -> DecodeResult<u8> {
    let mut r = BitReader::new(rbsp);
    let _first = r.read_flag()?;
    if nal_unit_type.is_irap() {
        let _no_output = r.read_flag()?;
    }
    let pps_id = r.read_ue_max(63)?;
    u8::try_from(pps_id).map_err(|_| DecodeError::Invalid("pps_id overflow"))
}

/// Parses a complete `slice_segment_header()` (§7.3.6.1). When the slice is
/// dependent (`dependent_slice_segment_flag == 1`), `prev_header` supplies the
/// inherited independent slice-segment fields.
///
/// # Errors
///
/// Returns [`DecodeError`] on truncation, out-of-range fields, invalid
/// dependent slice without predecessor, or allocation failure.
#[allow(
    clippy::too_many_lines,
    reason = "single linear §7.3.6.1 syntax walk keeping RBSP bit order explicit"
)]
pub fn parse_slice_header(
    rbsp: &[u8],
    header: NalHeader,
    sps: &Sps,
    pps: &Pps,
    prev_header: Option<&SliceHeader>,
) -> DecodeResult<SliceHeader> {
    let mut r = BitReader::new(rbsp);
    let first_slice = r.read_flag()?;
    let no_output_of_prior_pics = if header.nal_unit_type.is_irap() {
        r.read_flag()?
    } else {
        false
    };
    let pps_id = u8::try_from(r.read_ue_max(63)?)
        .map_err(|_| DecodeError::Invalid("slice pps_id overflow"))?;

    let mut dependent = false;
    let mut slice_segment_address = 0_u32;
    if !first_slice {
        if pps.dependent_slice_segments_enabled {
            dependent = r.read_flag()?;
        }
        let addr_bits = ceil_log2(sps.pic_size_in_ctbs);
        if addr_bits > 0 {
            slice_segment_address = r.read_bits(addr_bits)?;
        }
        if slice_segment_address == 0 || slice_segment_address >= sps.pic_size_in_ctbs {
            return Err(DecodeError::Invalid("slice_segment_address out of range"));
        }
    }

    let mut sh = if dependent {
        let prev = prev_header.ok_or(DecodeError::Invalid(
            "dependent slice without preceding independent slice",
        ))?;
        if pps_id != prev.pps_id {
            return Err(DecodeError::Invalid(
                "dependent slice pps_id differs from preceding independent slice",
            ));
        }
        let mut cloned = prev.clone();
        cloned.nal_unit_type = header.nal_unit_type;
        cloned.temporal_id = header.temporal_id;
        cloned.first_slice_segment_in_pic = first_slice;
        cloned.no_output_of_prior_pics = no_output_of_prior_pics;
        cloned.pps_id = pps_id;
        cloned.dependent_slice_segment = true;
        cloned.slice_segment_address = slice_segment_address;
        cloned.entry_point_offsets.clear();
        cloned
    } else {
        let mut sh = SliceHeader {
            nal_unit_type: header.nal_unit_type,
            temporal_id: header.temporal_id,
            first_slice_segment_in_pic: first_slice,
            no_output_of_prior_pics,
            pps_id,
            dependent_slice_segment: false,
            slice_segment_address,
            ..SliceHeader::default()
        };
        for _ in 0..pps.num_extra_slice_header_bits {
            let _ = r.read_flag()?;
        }
        sh.slice_type = match r.read_ue_max(2)? {
            0 => SliceType::B,
            1 => SliceType::P,
            2 => SliceType::I,
            _ => return Err(DecodeError::Invalid("slice_type")),
        };
        if pps.output_flag_present {
            sh.pic_output_flag = r.read_flag()?;
        }
        if sps.separate_colour_plane_flag {
            sh.colour_plane_id = u8::try_from(r.read_bits(2)?)
                .map_err(|_| DecodeError::Invalid("colour_plane_id"))?;
            if sh.colour_plane_id > 2 {
                return Err(DecodeError::Invalid("colour_plane_id > 2"));
            }
        }
        if !header.nal_unit_type.is_idr() {
            sh.slice_pic_order_cnt_lsb = r.read_bits(u32::from(sps.log2_max_poc_lsb))?;
            let st_rps_sps_flag = r.read_flag()?;
            if st_rps_sps_flag {
                let num_st = u32::try_from(sps.st_rps.len()).unwrap_or(0);
                let idx = if num_st > 1 {
                    r.read_bits(ceil_log2(num_st))? as usize
                } else {
                    0
                };
                sh.st_rps = sps
                    .st_rps
                    .get(idx)
                    .cloned()
                    .ok_or(DecodeError::Invalid("short_term_ref_pic_set_idx"))?;
            } else {
                sh.st_rps = parse_st_ref_pic_set(&mut r, sps.st_rps.len(), &sps.st_rps, true)?;
            }
            if sps.long_term_ref_pics_present {
                let num_lt_sps = if sps.lt_ref_pics.is_empty() {
                    0_usize
                } else {
                    let max_lt_sps = u32::try_from(sps.lt_ref_pics.len()).unwrap_or(0);
                    r.read_ue_max(max_lt_sps)? as usize
                };
                let num_lt_pics = r.read_ue_max(16)? as usize;
                let total_lt = num_lt_sps
                    .checked_add(num_lt_pics)
                    .ok_or(DecodeError::Overflow("long-term reference count"))?;
                if total_lt > 16 || sh.st_rps.num_delta_pocs().saturating_add(total_lt) > 16 {
                    return Err(DecodeError::Invalid("too many reference pictures in RPS"));
                }
                sh.lt_refs
                    .try_reserve_exact(total_lt)
                    .map_err(|_| DecodeError::Allocation("slice long-term RPS"))?;
                let mut prev_msb_cycle = 0_u32;
                let max_msb_cycle = 1_u32
                    .checked_shl(32_u32.saturating_sub(u32::from(sps.log2_max_poc_lsb)))
                    .unwrap_or(u32::MAX);
                for i in 0..total_lt {
                    let (poc_lsb, used_by_curr_pic) = if i < num_lt_sps {
                        let idx = if sps.lt_ref_pics.len() > 1 {
                            let bits = ceil_log2(u32::try_from(sps.lt_ref_pics.len()).unwrap_or(1));
                            r.read_bits(bits)? as usize
                        } else {
                            0
                        };
                        sps.lt_ref_pics
                            .get(idx)
                            .copied()
                            .ok_or(DecodeError::Invalid("lt_idx_sps"))?
                    } else {
                        let lsb = r.read_bits(u32::from(sps.log2_max_poc_lsb))?;
                        let used = r.read_flag()?;
                        (lsb, used)
                    };
                    let delta_msb_present = r.read_flag()?;
                    let cycle = if delta_msb_present {
                        let raw = r.read_ue()?;
                        if raw > max_msb_cycle {
                            return Err(DecodeError::Invalid("delta_poc_msb_cycle_lt"));
                        }
                        raw
                    } else {
                        0
                    };
                    // §7.4.7.1 eq. (7-38): accumulate from previous entry except
                    // at i == 0 or i == num_lt_sps; absent delta implies 0.
                    let delta_msb_cycle = if i > 0 && i != num_lt_sps {
                        prev_msb_cycle
                            .checked_add(cycle)
                            .ok_or(DecodeError::Overflow("delta_poc_msb_cycle_lt"))?
                    } else {
                        cycle
                    };
                    prev_msb_cycle = delta_msb_cycle;
                    sh.lt_refs.push(LongTermRefEntry {
                        poc_lsb,
                        used_by_curr_pic,
                        delta_poc_msb_present: delta_msb_present,
                        delta_poc_msb_cycle: delta_msb_cycle,
                    });
                }
            }
            if sps.temporal_mvp_enabled {
                sh.slice_temporal_mvp_enabled = r.read_flag()?;
            }
        }
        if sps.sao_enabled {
            sh.slice_sao_luma = r.read_flag()?;
            if sps.chroma_array_type != 0 {
                sh.slice_sao_chroma = r.read_flag()?;
            }
        }
        if sh.slice_type != SliceType::I {
            let override_ref = r.read_flag()?;
            if override_ref {
                sh.num_ref_idx_l0_active = u8::try_from(r.read_ue_max(14)? + 1)
                    .map_err(|_| DecodeError::Invalid("num_ref_idx_l0_active"))?;
                if sh.slice_type == SliceType::B {
                    sh.num_ref_idx_l1_active = u8::try_from(r.read_ue_max(14)? + 1)
                        .map_err(|_| DecodeError::Invalid("num_ref_idx_l1_active"))?;
                }
            } else {
                sh.num_ref_idx_l0_active = pps.num_ref_idx_l0_default_active;
                if sh.slice_type == SliceType::B {
                    sh.num_ref_idx_l1_active = pps.num_ref_idx_l1_default_active;
                }
            }
            let num_poc_total_curr = count_num_poc_total_curr(&sh);
            if pps.lists_modification_present && num_poc_total_curr > 1 {
                let entry_bits = ceil_log2(u32::try_from(num_poc_total_curr).unwrap_or(1));
                if r.read_flag()? {
                    let count = usize::from(sh.num_ref_idx_l0_active);
                    let mut mods = Vec::new();
                    mods.try_reserve_exact(count)
                        .map_err(|_| DecodeError::Allocation("ref_pic_list_mod_l0"))?;
                    for _ in 0..count {
                        let e = r.read_bits(entry_bits)?;
                        if e as usize >= num_poc_total_curr {
                            return Err(DecodeError::Invalid("list_entry_l0 out of range"));
                        }
                        mods.push(
                            u8::try_from(e).map_err(|_| DecodeError::Invalid("list_entry_l0"))?,
                        );
                    }
                    sh.ref_pic_list_mod_l0 = Some(mods);
                }
                if sh.slice_type == SliceType::B && r.read_flag()? {
                    let count = usize::from(sh.num_ref_idx_l1_active);
                    let mut mods = Vec::new();
                    mods.try_reserve_exact(count)
                        .map_err(|_| DecodeError::Allocation("ref_pic_list_mod_l1"))?;
                    for _ in 0..count {
                        let e = r.read_bits(entry_bits)?;
                        if e as usize >= num_poc_total_curr {
                            return Err(DecodeError::Invalid("list_entry_l1 out of range"));
                        }
                        mods.push(
                            u8::try_from(e).map_err(|_| DecodeError::Invalid("list_entry_l1"))?,
                        );
                    }
                    sh.ref_pic_list_mod_l1 = Some(mods);
                }
            }
            if sh.slice_type == SliceType::B {
                sh.mvd_l1_zero = r.read_flag()?;
            }
            if pps.cabac_init_present {
                sh.cabac_init_flag = r.read_flag()?;
            }
            if sh.slice_temporal_mvp_enabled {
                sh.collocated_from_l0 = if sh.slice_type == SliceType::B {
                    r.read_flag()?
                } else {
                    true
                };
                let max_ref = if sh.collocated_from_l0 {
                    sh.num_ref_idx_l0_active
                } else {
                    sh.num_ref_idx_l1_active
                };
                if max_ref > 1 {
                    let idx = r.read_ue_max(u32::from(max_ref - 1))?;
                    sh.collocated_ref_idx = u8::try_from(idx)
                        .map_err(|_| DecodeError::Invalid("collocated_ref_idx"))?;
                }
            }
            if (pps.weighted_pred && sh.slice_type == SliceType::P)
                || (pps.weighted_bipred && sh.slice_type == SliceType::B)
            {
                sh.pred_weight = Some(parse_pred_weight_table(&mut r, sps, &sh)?);
            }
            let five_minus = r.read_ue_max(4)?;
            sh.max_num_merge_cand = u8::try_from(5 - five_minus)
                .map_err(|_| DecodeError::Invalid("max_num_merge_cand"))?;
        }
        let qp_delta = r.read_se()?;
        let slice_qp = pps
            .init_qp
            .checked_add(qp_delta)
            .ok_or(DecodeError::Invalid("slice_qp_delta overflow"))?;
        if slice_qp < -sps.qp_bd_offset_y || slice_qp > 51 {
            return Err(DecodeError::Invalid("SliceQpY out of range"));
        }
        sh.slice_qp_y = slice_qp;
        if pps.slice_chroma_qp_offsets_present {
            sh.slice_cb_qp_offset = r.read_se()?;
            sh.slice_cr_qp_offset = r.read_se()?;
            if !(-12..=12).contains(&sh.slice_cb_qp_offset)
                || !(-12..=12).contains(&sh.slice_cr_qp_offset)
            {
                return Err(DecodeError::Invalid("slice_cb/cr_qp_offset out of range"));
            }
        }
        if pps.chroma_qp_offset_list_enabled {
            sh.cu_chroma_qp_offset_enabled = r.read_flag()?;
        }
        let deblock_override = if pps.deblocking_filter_override_enabled {
            r.read_flag()?
        } else {
            false
        };
        if deblock_override {
            sh.deblocking_filter_disabled = r.read_flag()?;
            if !sh.deblocking_filter_disabled {
                sh.beta_offset_div2 = r.read_se()?;
                sh.tc_offset_div2 = r.read_se()?;
                if !(-6..=6).contains(&sh.beta_offset_div2)
                    || !(-6..=6).contains(&sh.tc_offset_div2)
                {
                    return Err(DecodeError::Invalid("slice beta/tc offset out of range"));
                }
            }
        } else {
            sh.deblocking_filter_disabled = pps.deblocking_filter_disabled;
            sh.beta_offset_div2 = pps.beta_offset_div2;
            sh.tc_offset_div2 = pps.tc_offset_div2;
        }
        sh.loop_filter_across_slices_enabled = if pps.loop_filter_across_slices_enabled
            && (sh.slice_sao_luma || sh.slice_sao_chroma || !sh.deblocking_filter_disabled)
        {
            r.read_flag()?
        } else {
            pps.loop_filter_across_slices_enabled
        };
        sh
    };

    if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
        let max_eps = sps
            .pic_size_in_ctbs
            .max(pps.num_tile_columns.saturating_mul(pps.num_tile_rows));
        let num_ep = r.read_ue_max(max_eps)? as usize;
        if num_ep > 0 {
            let offset_len_minus1 = r.read_ue_max(31)?;
            let bits = offset_len_minus1 + 1;
            let needed_bits = num_ep
                .checked_mul(bits as usize)
                .ok_or(DecodeError::Overflow("entry point bit count"))?;
            if needed_bits > r.remaining_bits() {
                return Err(DecodeError::Truncated("entry point offsets exceed RBSP"));
            }
            sh.entry_point_offsets
                .try_reserve_exact(num_ep)
                .map_err(|_| DecodeError::Allocation("entry point offsets"))?;
            for _ in 0..num_ep {
                let off_m1 = r.read_bits(bits)? as usize;
                let off = off_m1
                    .checked_add(1)
                    .ok_or(DecodeError::Overflow("entry point offset overflow"))?;
                sh.entry_point_offsets.push(off);
            }
        }
    }
    if pps.slice_segment_header_extension_present {
        let ext_len = r.read_ue_max(256)? as usize;
        r.skip_bits(ext_len.saturating_mul(8))?;
    }
    sh.data_byte_offset = r.read_byte_alignment()?;
    Ok(sh)
}

struct WeightScale {
    has_chroma: bool,
    chroma_denom: i32,
    luma_default: i32,
    chroma_default: i32,
    luma_off_shift: u32,
    chroma_off_shift: u32,
    luma_off_bounds: (i32, i32),
    chroma_delta_bounds: (i32, i32),
    chroma_half: i32,
}

fn parse_pred_weight_table(
    r: &mut BitReader<'_>,
    sps: &Sps,
    sh: &SliceHeader,
) -> DecodeResult<PredWeightTable> {
    let mut t = PredWeightTable::default();
    let luma_denom = r.read_ue_max(7)?;
    t.luma_log2_weight_denom =
        u8::try_from(luma_denom).map_err(|_| DecodeError::Invalid("luma_log2_weight_denom"))?;
    let has_chroma = sps.chroma_array_type != 0;
    let chroma_denom = if has_chroma {
        let delta = r.read_se()?;
        let denom = i32::try_from(luma_denom)
            .ok()
            .and_then(|d| d.checked_add(delta))
            .ok_or(DecodeError::Invalid("chroma_log2_weight_denom overflow"))?;
        if !(0..=7).contains(&denom) {
            return Err(DecodeError::Invalid(
                "chroma_log2_weight_denom out of 0..=7",
            ));
        }
        t.chroma_log2_weight_denom =
            u8::try_from(denom).map_err(|_| DecodeError::Invalid("chroma_log2_weight_denom"))?;
        denom
    } else {
        0
    };
    let luma_half = 1_i32 << sps.bit_depth_luma.saturating_sub(1);
    let chroma_half = 1_i32 << sps.bit_depth_chroma.saturating_sub(1);
    let high_prec = sps.rext.high_precision_offsets;
    let scale = WeightScale {
        has_chroma,
        chroma_denom,
        luma_default: 1_i32 << t.luma_log2_weight_denom,
        chroma_default: 1_i32 << t.chroma_log2_weight_denom,
        luma_off_shift: if high_prec {
            0
        } else {
            u32::from(sps.bit_depth_luma.saturating_sub(8))
        },
        chroma_off_shift: if high_prec {
            0
        } else {
            u32::from(sps.bit_depth_chroma.saturating_sub(8))
        },
        luma_off_bounds: if high_prec {
            (-luma_half, luma_half - 1)
        } else {
            (-128, 127)
        },
        chroma_delta_bounds: if high_prec {
            (-4 * chroma_half, 4 * chroma_half - 1)
        } else {
            (-512, 511)
        },
        chroma_half: if high_prec { chroma_half } else { 128 },
    };

    let num_lists = if sh.slice_type == SliceType::B { 2 } else { 1 };
    for list in 0..num_lists {
        let count = usize::from(if list == 0 {
            sh.num_ref_idx_l0_active
        } else {
            sh.num_ref_idx_l1_active
        })
        .min(16);
        parse_pred_weight_list(r, &scale, &mut t, list, count)?;
    }
    Ok(t)
}

fn parse_pred_weight_list(
    r: &mut BitReader<'_>,
    s: &WeightScale,
    t: &mut PredWeightTable,
    list: usize,
    count: usize,
) -> DecodeResult<()> {
    let mut luma_flag = [false; 16];
    let mut chroma_flag = [false; 16];
    for flag in &mut luma_flag[..count] {
        *flag = r.read_flag()?;
    }
    if s.has_chroma {
        for flag in &mut chroma_flag[..count] {
            *flag = r.read_flag()?;
        }
    }
    for i in 0..count {
        if luma_flag[i] {
            let dw = r.read_se()?;
            if !(-128..=127).contains(&dw) {
                return Err(DecodeError::Invalid("delta_luma_weight out of range"));
            }
            let off = r.read_se()?;
            if !(s.luma_off_bounds.0..=s.luma_off_bounds.1).contains(&off) {
                return Err(DecodeError::Invalid("luma_offset out of range"));
            }
            t.luma_weight[list][i] = s.luma_default + dw;
            t.luma_offset[list][i] = off
                .checked_mul(1_i32 << s.luma_off_shift)
                .ok_or(DecodeError::Overflow("luma_offset overflow"))?;
        } else {
            t.luma_weight[list][i] = s.luma_default;
            t.luma_offset[list][i] = 0;
        }
        if chroma_flag[i] {
            for j in 0..2 {
                let dw = r.read_se()?;
                if !(-128..=127).contains(&dw) {
                    return Err(DecodeError::Invalid("delta_chroma_weight out of range"));
                }
                let delta_off = r.read_se()?;
                if !(s.chroma_delta_bounds.0..=s.chroma_delta_bounds.1).contains(&delta_off) {
                    return Err(DecodeError::Invalid("delta_chroma_offset out of range"));
                }
                let weight = s.chroma_default + dw;
                // Per §7.4.7.3 eq. (7-55): for non-high-precision offsets, predict
                // and clamp in the 8-bit domain (half=128, [-128, 127]) BEFORE
                // shifting up by (BitDepthC - 8).
                let predicted = (i64::from(s.chroma_half) * i64::from(weight)) >> s.chroma_denom;
                let base_offset = (i64::from(s.chroma_half) + i64::from(delta_off) - predicted)
                    .clamp(i64::from(-s.chroma_half), i64::from(s.chroma_half - 1));
                let offset = base_offset * (1_i64 << s.chroma_off_shift);
                t.chroma_weight[list][i][j] = weight;
                t.chroma_offset[list][i][j] = i32::try_from(offset)
                    .map_err(|_| DecodeError::Overflow("chroma_offset overflow"))?;
            }
        } else {
            for j in 0..2 {
                t.chroma_weight[list][i][j] = s.chroma_default;
                t.chroma_offset[list][i][j] = 0;
            }
        }
    }
    Ok(())
}

/// Counts `NumPocTotalCurr` (§7.4.7.2) used by reference-list modification.
#[must_use]
pub fn count_num_poc_total_curr(sh: &SliceHeader) -> usize {
    let st_before = sh.st_rps.neg.iter().filter(|&&(_, used)| used).count();
    let st_after = sh.st_rps.pos.iter().filter(|&&(_, used)| used).count();
    let lt_curr = sh.lt_refs.iter().filter(|e| e.used_by_curr_pic).count();
    st_before + st_after + lt_curr
}

/// Derives `PicOrderCntVal` (§8.3.1) for a new picture and returns the updated
/// `(prev_tid0_poc_lsb, prev_tid0_poc_msb)`.
#[must_use]
pub fn derive_poc(
    nal_unit_type: NalUnitType,
    temporal_id: u8,
    slice_poc_lsb: u32,
    log2_max_poc_lsb: u8,
    prev_tid0_low: u32,
    prev_tid0_high: i32,
    no_rasl_output_flag: bool,
) -> (i32, u32, i32) {
    if nal_unit_type.is_idr() || (nal_unit_type.is_irap() && no_rasl_output_flag) {
        let poc = if nal_unit_type.is_idr() {
            0
        } else {
            // Non-IDR IRAP with NoRaslOutputFlag=1 still uses MSB=0 and its own LSB.
            i32::try_from(slice_poc_lsb).unwrap_or(0)
        };
        let new_lsb = if nal_unit_type.is_idr() {
            0
        } else {
            slice_poc_lsb
        };
        return (poc, new_lsb, 0);
    }
    let max_poc_lsb = 1_i32 << u32::from(log2_max_poc_lsb);
    let half_max = max_poc_lsb / 2;
    let lsb = i32::try_from(slice_poc_lsb).unwrap_or(0);
    let prev_lsb = i32::try_from(prev_tid0_low).unwrap_or(0);
    let msb = if lsb < prev_lsb && prev_lsb.wrapping_sub(lsb) >= half_max {
        prev_tid0_high.wrapping_add(max_poc_lsb)
    } else if lsb > prev_lsb && lsb.wrapping_sub(prev_lsb) > half_max {
        prev_tid0_high.wrapping_sub(max_poc_lsb)
    } else {
        prev_tid0_high
    };
    let poc = msb.wrapping_add(lsb);
    let is_rasl_radl_subnonref = nal_unit_type.is_non_ref()
        || matches!(
            nal_unit_type,
            NalUnitType::RaslN
                | NalUnitType::RaslR
                | NalUnitType::RadlN
                | NalUnitType::RadlR
                | NalUnitType::TrailN
                | NalUnitType::TsaN
                | NalUnitType::StsaN
        );
    if temporal_id == 0 && !is_rasl_radl_subnonref {
        (poc, slice_poc_lsb, msb)
    } else {
        (poc, prev_tid0_low, prev_tid0_high)
    }
}

/// Resolved Reference Picture Set (§8.3.2) POC lists.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefPicSet {
    pub st_curr_before: Vec<i32>,
    pub st_curr_after: Vec<i32>,
    pub st_foll: Vec<i32>,
    pub lt_curr: Vec<i32>,
    pub lt_foll: Vec<i32>,
}

impl RefPicSet {
    /// Retained heap bytes backing all five RPS POC vectors.
    #[must_use]
    pub fn byte_footprint(&self) -> Option<usize> {
        self.st_curr_before
            .capacity()
            .checked_add(self.st_curr_after.capacity())?
            .checked_add(self.st_foll.capacity())?
            .checked_add(self.lt_curr.capacity())?
            .checked_add(self.lt_foll.capacity())?
            .checked_mul(size_of::<i32>())
    }
}

/// Derives the five RPS POC sets (§8.3.2, equations 8-5..8-12) and updates
/// reference markings inside `dpb`.
///
/// For IDR pictures all prior references are marked unused/evicted and empty
/// sets are returned. For BLA pictures (which carry `NoRaslOutputFlag == 1`),
/// all prior references are cleared *before* resolving the signaled entries and
/// are never re-marked, preserving §8.3.2 "no reference picture" entries
/// without resurrecting pre-BLA pictures. Callers handling CRA pictures with
/// `NoRaslOutputFlag == 1` must call [`Dpb::handle_irap_reset`] first.
pub fn apply_rps(sh: &SliceHeader, sps: &Sps, dpb: &mut Dpb) -> RefPicSet {
    let mut rps = RefPicSet::default();
    let is_bla = sh.nal_unit_type.is_bla();
    if sh.nal_unit_type.is_idr() {
        dpb.mark_references(&[], &[]);
        dpb.evict_unused();
        return rps;
    }
    if is_bla {
        dpb.mark_references(&[], &[]);
        dpb.evict_unused();
    }
    let poc = sh.poc;
    for &(delta, used) in &sh.st_rps.neg {
        let target = poc.wrapping_add(delta);
        if used {
            rps.st_curr_before.push(target);
        } else {
            rps.st_foll.push(target);
        }
    }
    for &(delta, used) in &sh.st_rps.pos {
        let target = poc.wrapping_add(delta);
        if used {
            rps.st_curr_after.push(target);
        } else {
            rps.st_foll.push(target);
        }
    }
    let max_poc_lsb = 1_i32 << u32::from(sps.log2_max_poc_lsb);
    for entry in &sh.lt_refs {
        let lsb = i32::try_from(entry.poc_lsb).unwrap_or(0);
        let target = if entry.delta_poc_msb_present {
            let max_poc_lsb_u32 = 1_u32 << u32::from(sps.log2_max_poc_lsb);
            let cycle_delta = i32::from_ne_bytes(
                entry
                    .delta_poc_msb_cycle
                    .wrapping_mul(max_poc_lsb_u32)
                    .to_ne_bytes(),
            );
            poc.wrapping_sub(cycle_delta)
                .wrapping_sub(poc.rem_euclid(max_poc_lsb).wrapping_sub(lsb))
        } else {
            dpb.find_lt_by_lsb(lsb, max_poc_lsb).map_or(lsb, |p| p.poc)
        };
        if entry.used_by_curr_pic {
            rps.lt_curr.push(target);
        } else {
            rps.lt_foll.push(target);
        }
    }
    if is_bla {
        return rps;
    }
    let mut st_keep = [0_i32; 16];
    let mut st_len = 0_usize;
    for &p in rps
        .st_curr_before
        .iter()
        .chain(&rps.st_curr_after)
        .chain(&rps.st_foll)
    {
        if st_len < st_keep.len() {
            st_keep[st_len] = p;
            st_len += 1;
        }
    }
    let mut lt_keep = [0_i32; 16];
    let mut lt_len = 0_usize;
    for &p in rps.lt_curr.iter().chain(&rps.lt_foll) {
        if lt_len < lt_keep.len() {
            lt_keep[lt_len] = p;
            lt_len += 1;
        }
    }
    dpb.mark_references(&st_keep[..st_len], &lt_keep[..lt_len]);
    dpb.evict_unused();
    rps
}

/// One resolved entry in `RefPicList0` or `RefPicList1`.
#[derive(Debug, Clone)]
pub struct RefPicListEntry {
    pub poc: i32,
    pub is_long_term: bool,
    pub pic: std::sync::Arc<Picture>,
}

/// Constructed `RefPicList0` and `RefPicList1` for one slice (§8.3.4).
#[derive(Debug, Clone, Default)]
pub struct RefPicLists {
    pub l0: Vec<RefPicListEntry>,
    pub l1: Vec<RefPicListEntry>,
}

impl RefPicLists {
    /// Retained heap bytes backing the `l0` and `l1` entry vectors.
    #[must_use]
    pub fn byte_footprint(&self) -> Option<usize> {
        self.l0
            .capacity()
            .checked_add(self.l1.capacity())?
            .checked_mul(size_of::<RefPicListEntry>())
    }
}

fn build_single_ref_list(
    first_st: &[i32],
    second_st: &[i32],
    lt_curr: &[i32],
    target_len: usize,
    mods: Option<&[u8]>,
    dpb: &Dpb,
    is_l1: bool,
) -> DecodeResult<Vec<RefPicListEntry>> {
    let rps_curr_count = first_st
        .len()
        .saturating_add(second_st.len())
        .saturating_add(lt_curr.len());
    let mod_len = mods.map_or(0, <[u8]>::len);
    let min_len = target_len.max(mod_len);
    let temp_cap = min_len
        .div_ceil(rps_curr_count)
        .checked_mul(rps_curr_count)
        .ok_or(DecodeError::Overflow(if is_l1 {
            "RefPicListTemp1 capacity overflow"
        } else {
            "RefPicListTemp0 capacity overflow"
        }))?;
    let mut temp = Vec::new();
    temp.try_reserve_exact(temp_cap).map_err(|_| {
        DecodeError::Allocation(if is_l1 {
            "RefPicListTemp1"
        } else {
            "RefPicListTemp0"
        })
    })?;
    let lookup = |poc: i32, is_lt: bool| -> DecodeResult<RefPicListEntry> {
        let (pic, status) = dpb
            .find_by_poc(poc)
            .ok_or(DecodeError::Invalid("missing reference picture in DPB"))?;
        Ok(RefPicListEntry {
            poc,
            is_long_term: is_lt || status == RefStatus::LongTerm,
            pic,
        })
    };
    while temp.len() < min_len {
        let before = temp.len();
        for &poc in first_st {
            temp.push(lookup(poc, false)?);
        }
        for &poc in second_st {
            temp.push(lookup(poc, false)?);
        }
        for &poc in lt_curr {
            temp.push(lookup(poc, true)?);
        }
        if temp.len() == before {
            return Err(DecodeError::Invalid(if is_l1 {
                "empty RefPicListTemp1 expansion"
            } else {
                "empty RefPicListTemp0 expansion"
            }));
        }
    }
    let mut out = Vec::new();
    out.try_reserve_exact(target_len)
        .map_err(|_| DecodeError::Allocation(if is_l1 { "RefPicList1" } else { "RefPicList0" }))?;
    if let Some(mod_indices) = mods {
        for &entry_idx in mod_indices {
            let entry = temp
                .get(usize::from(entry_idx))
                .ok_or(DecodeError::Invalid(if is_l1 {
                    "ref_pic_list_mod_l1 index"
                } else {
                    "ref_pic_list_mod_l0 index"
                }))?;
            out.push(entry.clone());
        }
    } else {
        out.extend(temp.into_iter().take(target_len));
    }
    Ok(out)
}

/// Builds `RefPicList0` and `RefPicList1` (§8.3.4) from `rps` and `dpb`.
///
/// # Errors
///
/// Returns [`DecodeError::Invalid`] if a required reference picture is missing
/// from the DPB or an inter slice has an empty reference list.
pub fn build_ref_pic_lists(
    sh: &SliceHeader,
    rps: &RefPicSet,
    dpb: &Dpb,
) -> DecodeResult<RefPicLists> {
    if sh.slice_type == SliceType::I {
        return Ok(RefPicLists::default());
    }
    let num_curr = count_num_poc_total_curr(sh);
    let rps_curr_count = rps
        .st_curr_before
        .len()
        .saturating_add(rps.st_curr_after.len())
        .saturating_add(rps.lt_curr.len());
    if num_curr == 0 || rps_curr_count == 0 || rps_curr_count != num_curr {
        return Err(DecodeError::Invalid(
            "inter slice with empty or inconsistent Curr RPS",
        ));
    }
    // RefPicListTemp0 = [StCurrBefore, StCurrAfter, LtCurr] repeated.
    let l0 = build_single_ref_list(
        &rps.st_curr_before,
        &rps.st_curr_after,
        &rps.lt_curr,
        usize::from(sh.num_ref_idx_l0_active),
        sh.ref_pic_list_mod_l0.as_deref(),
        dpb,
        false,
    )?;
    // RefPicListTemp1 = [StCurrAfter, StCurrBefore, LtCurr] repeated.
    let l1 = if sh.slice_type == SliceType::B {
        build_single_ref_list(
            &rps.st_curr_after,
            &rps.st_curr_before,
            &rps.lt_curr,
            usize::from(sh.num_ref_idx_l1_active),
            sh.ref_pic_list_mod_l1.as_deref(),
            dpb,
            true,
        )?
    } else {
        Vec::new()
    };
    Ok(RefPicLists { l0, l1 })
}

/// Precomputed CTB-to-tile-scan mapping and tile boundary coordinates (§6.5.1).
#[derive(Debug, Clone)]
pub struct TileGrid {
    pub num_cols: usize,
    pub num_rows: usize,
    pub pic_w_ctbs: usize,
    pub pic_h_ctbs: usize,
    /// `col_bd[0..=num_cols]` in CTB units.
    pub col_bd: Vec<usize>,
    /// `row_bd[0..=num_rows]` in CTB units.
    pub row_bd: Vec<usize>,
    /// Raster-scan CTB address -> tile-scan CTB address.
    pub rs_to_ts: Vec<usize>,
    /// Tile-scan CTB address -> raster-scan CTB address.
    pub ts_to_rs: Vec<usize>,
    /// Tile-scan CTB address -> `tile_id`.
    pub tile_id_by_ts: Vec<u32>,
}

impl TileGrid {
    /// Estimates the exact heap footprint in bytes of the boundary and CTB
    /// mapping arrays for `sps` and `pps` (including when tiles are disabled).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Invalid`] if the tile counts exceed the CTB grid
    /// or [`DecodeError::Overflow`] on size overflow.
    pub fn estimate_bytes(sps: &Sps, pps: &Pps) -> DecodeResult<usize> {
        let (_, _, total_ctbs, num_cols, num_rows) = tile_grid_dims(sps, pps)?;
        tile_grid_bytes(total_ctbs, num_cols, num_rows)
    }

    /// Exact heap footprint of this tile grid's allocated vectors in bytes.
    #[must_use]
    pub fn byte_footprint(&self) -> usize {
        self.col_bd
            .capacity()
            .saturating_add(self.row_bd.capacity())
            .saturating_add(self.rs_to_ts.capacity())
            .saturating_add(self.ts_to_rs.capacity())
            .saturating_mul(size_of::<usize>())
            .saturating_add(
                self.tile_id_by_ts
                    .capacity()
                    .saturating_mul(size_of::<u32>()),
            )
    }

    /// Derives the tile grid from `sps` and `pps` (§6.5.1) under
    /// [`crate::dec::dpb::DEFAULT_MEMORY_BUDGET_BYTES`]. Callers sharing one
    /// budget with decoded pictures should use [`Self::from_params_budgeted`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MemoryLimitExceeded`], [`DecodeError::Invalid`],
    /// [`DecodeError::Allocation`], or [`DecodeError::Overflow`].
    pub fn from_params(sps: &Sps, pps: &Pps) -> DecodeResult<Self> {
        Self::from_params_budgeted(sps, pps, crate::dec::dpb::DEFAULT_MEMORY_BUDGET_BYTES)
    }

    /// Derives the tile grid from `sps` and `pps` (§6.5.1) after charging its
    /// arrays (`col_bd`, `row_bd`, `rs_to_ts`, `ts_to_rs`, `tile_id_by_ts`)
    /// against `remaining_budget` (R-MEM-01).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MemoryLimitExceeded`] when `remaining_budget` is
    /// zero or smaller than the grid's footprint, [`DecodeError::Invalid`] if
    /// explicit tile dimensions do not fit within the CTB grid, or
    /// [`DecodeError::Allocation`] / [`DecodeError::Overflow`] on OOM /
    /// overflow.
    pub fn from_params_budgeted(
        sps: &Sps,
        pps: &Pps,
        remaining_budget: usize,
    ) -> DecodeResult<Self> {
        let (pic_w, pic_h, total_ctbs, num_cols, num_rows) = tile_grid_dims(sps, pps)?;
        let required = tile_grid_bytes(total_ctbs, num_cols, num_rows)?;
        if remaining_budget == 0 || required > remaining_budget {
            return Err(DecodeError::MemoryLimitExceeded);
        }
        let col_bd =
            derive_tile_boundaries(pic_w, num_cols, pps.uniform_spacing, &pps.column_widths)?;
        let row_bd =
            derive_tile_boundaries(pic_h, num_rows, pps.uniform_spacing, &pps.row_heights)?;

        let mut rs_to_ts = alloc_zero_vec(total_ctbs, "tile rs_to_ts")?;
        let mut ts_to_rs = alloc_zero_vec(total_ctbs, "tile ts_to_rs")?;
        let mut tile_id_by_ts = alloc_zero_u32_vec(total_ctbs, "tile_id_by_ts")?;

        let mut ts = 0_usize;
        let mut tid = 0_u32;
        for row_idx in 0..num_rows {
            for col_idx in 0..num_cols {
                for y in row_bd[row_idx]..row_bd[row_idx + 1] {
                    for x in col_bd[col_idx]..col_bd[col_idx + 1] {
                        let rs = y * pic_w + x;
                        rs_to_ts[rs] = ts;
                        ts_to_rs[ts] = rs;
                        tile_id_by_ts[ts] = tid;
                        ts += 1;
                    }
                }
                tid += 1;
            }
        }
        let grid = Self {
            num_cols,
            num_rows,
            pic_w_ctbs: pic_w,
            pic_h_ctbs: pic_h,
            col_bd,
            row_bd,
            rs_to_ts,
            ts_to_rs,
            tile_id_by_ts,
        };
        if grid.byte_footprint() > remaining_budget {
            return Err(DecodeError::MemoryLimitExceeded);
        }
        Ok(grid)
    }

    /// Tile id owning raster-scan CTB address `ctb_rs`.
    #[must_use]
    pub fn tile_id_for_rs(&self, ctb_rs: usize) -> Option<u32> {
        let &ts = self.rs_to_ts.get(ctb_rs)?;
        self.tile_id_by_ts.get(ts).copied()
    }
}

fn tile_grid_dims(sps: &Sps, pps: &Pps) -> DecodeResult<(usize, usize, usize, usize, usize)> {
    if pps.tiles_enabled && pps.entropy_coding_sync_enabled {
        return Err(DecodeError::Invalid(
            "tiles_enabled and entropy_coding_sync_enabled cannot both be set",
        ));
    }
    let pic_w = usize::try_from(sps.pic_width_in_ctbs)
        .map_err(|_| DecodeError::Overflow("pic_width_in_ctbs"))?;
    let pic_h = usize::try_from(sps.pic_height_in_ctbs)
        .map_err(|_| DecodeError::Overflow("pic_height_in_ctbs"))?;
    let total_ctbs = pic_w
        .checked_mul(pic_h)
        .ok_or(DecodeError::Overflow("pic_size_in_ctbs"))?;
    let num_cols = if pps.tiles_enabled {
        usize::try_from(pps.num_tile_columns)
            .map_err(|_| DecodeError::Overflow("num_tile_columns"))?
    } else {
        1
    };
    let num_rows = if pps.tiles_enabled {
        usize::try_from(pps.num_tile_rows).map_err(|_| DecodeError::Overflow("num_tile_rows"))?
    } else {
        1
    };
    if num_cols == 0 || num_rows == 0 || num_cols > pic_w || num_rows > pic_h {
        return Err(DecodeError::Invalid("tile count exceeds picture CTB grid"));
    }
    Ok((pic_w, pic_h, total_ctbs, num_cols, num_rows))
}

fn tile_grid_bytes(total_ctbs: usize, num_cols: usize, num_rows: usize) -> DecodeResult<usize> {
    let per_ctb = size_of::<usize>()
        .checked_mul(2)
        .and_then(|v| v.checked_add(size_of::<u32>()))
        .ok_or(DecodeError::Overflow("tile map element bytes"))?;
    let map_bytes = total_ctbs
        .checked_mul(per_ctb)
        .ok_or(DecodeError::Overflow("tile map bytes overflow"))?;
    let col_bytes = num_cols
        .checked_add(1)
        .and_then(|n| n.checked_mul(size_of::<usize>()))
        .ok_or(DecodeError::Overflow("tile col_bd bytes overflow"))?;
    let row_bytes = num_rows
        .checked_add(1)
        .and_then(|n| n.checked_mul(size_of::<usize>()))
        .ok_or(DecodeError::Overflow("tile row_bd bytes overflow"))?;
    map_bytes
        .checked_add(col_bytes)
        .and_then(|t| t.checked_add(row_bytes))
        .ok_or(DecodeError::Overflow("tile grid total bytes overflow"))
}

fn derive_tile_boundaries(
    extent: usize,
    count: usize,
    uniform: bool,
    explicit: &[u32],
) -> DecodeResult<Vec<usize>> {
    let mut bd = Vec::new();
    bd.try_reserve_exact(count + 1)
        .map_err(|_| DecodeError::Allocation("tile boundaries"))?;
    bd.push(0);
    if uniform || count == 1 {
        for i in 0..count {
            let next = i
                .checked_add(1)
                .and_then(|n| n.checked_mul(extent))
                .ok_or(DecodeError::Overflow("tile boundary product"))?
                / count;
            bd.push(next);
        }
    } else {
        if explicit.len() < count - 1 {
            return Err(DecodeError::Invalid("missing explicit tile dimensions"));
        }
        let mut acc = 0_usize;
        for &w in &explicit[..count - 1] {
            let w_usize = usize::try_from(w).map_err(|_| DecodeError::Invalid("tile width"))?;
            if w_usize == 0 {
                return Err(DecodeError::Invalid("zero tile width/height"));
            }
            acc = acc
                .checked_add(w_usize)
                .ok_or(DecodeError::Overflow("tile dimension sum overflow"))?;
            if acc >= extent {
                return Err(DecodeError::Invalid("explicit tile widths exceed picture"));
            }
            bd.push(acc);
        }
        bd.push(extent);
    }
    Ok(bd)
}

fn alloc_zero_vec(len: usize, what: &'static str) -> DecodeResult<Vec<usize>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| DecodeError::Allocation(what))?;
    out.resize(len, 0);
    Ok(out)
}

fn alloc_zero_u32_vec(len: usize, what: &'static str) -> DecodeResult<Vec<u32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| DecodeError::Allocation(what))?;
    out.resize(len, 0);
    Ok(out)
}

/// `Ceil(Log2(value))` for `value >= 1` (`0` for `value <= 1`).
#[must_use]
pub const fn ceil_log2(value: u32) -> u32 {
    if value <= 1 {
        0
    } else {
        32 - (value - 1).leading_zeros()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PredWeightTable, WeightScale, derive_tile_boundaries, parse_pred_weight_list,
        tile_grid_dims,
    };
    use crate::bits::BitReader;
    use crate::dec::DecodeError;
    use crate::ps::{Pps, Sps};

    #[test]
    fn uniform_tile_boundaries_reject_product_overflow() {
        assert_eq!(
            derive_tile_boundaries(usize::MAX, 2, true, &[]).err(),
            Some(DecodeError::Overflow("tile boundary product"))
        );
    }

    #[test]
    fn non_high_precision_chroma_offset_clamps_before_shift() -> crate::dec::DecodeResult<()> {
        // Packed bits: luma_flag[0]=0, chroma_flag[0]=1, then Cb dw=0 (se=1),
        // Cb delta=+128 (codeNum=255 -> 00000000 100000000), Cr dw=0 (se=1), Cr delta=0 (se=1).
        let bits: &[u8] = &[0b0110_0000, 0b0001_0000, 0b0000_1100];
        let mut r = BitReader::new(bits);
        let scale = WeightScale {
            has_chroma: true,
            chroma_denom: 0,
            luma_default: 1,
            chroma_default: 1,
            luma_off_shift: 2,
            chroma_off_shift: 2,
            luma_off_bounds: (-128, 127),
            chroma_delta_bounds: (-512, 511),
            chroma_half: 128,
        };
        let mut table = PredWeightTable::default();
        parse_pred_weight_list(&mut r, &scale, &mut table, 0, 1)?;
        assert_eq!(table.chroma_offset[0][0][0], 508);
        assert_eq!(table.chroma_offset[0][0][1], 0);
        Ok(())
    }

    #[test]
    fn rejects_tiles_and_wpp_enabled_together() {
        let sps = Sps {
            pic_width_in_ctbs: 4,
            pic_height_in_ctbs: 4,
            ..Sps::default()
        };
        let pps = Pps {
            tiles_enabled: true,
            entropy_coding_sync_enabled: true,
            num_tile_columns: 2,
            num_tile_rows: 1,
            ..Pps::default()
        };
        assert!(matches!(
            tile_grid_dims(&sps, &pps),
            Err(DecodeError::Invalid(_))
        ));
    }
}
