//! AV1 Section 8.2 range-entropy symbol decoder and CDF context storage.

use crate::bits::floor_log2_u32;
use crate::cdf_tables as dt;
use crate::managed::{Error, Result};

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

/// AV1 multi-symbol arithmetic coder (Section 8.2).
#[derive(Clone, Debug)]
pub(crate) struct SymbolDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
    symbol_range: u32,
    symbol_value: u32,
    symbol_max_bits: i64,
    pub(crate) disable_cdf_update: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// Section 8.2.1: `init_symbol(sz)`.
    pub(crate) fn new(data: &'a [u8], disable_cdf_update: bool) -> Result<Self> {
        let total_bits = data
            .len()
            .checked_mul(8)
            .ok_or_else(|| Error::limit("tile size overflows bit count"))?;
        let mut dec = Self {
            data,
            bit_pos: 0,
            total_bits,
            symbol_range: 1 << 15,
            symbol_value: 0,
            symbol_max_bits: i64::try_from(total_bits).unwrap_or(i64::MAX) - 15,
            disable_cdf_update,
        };
        let num_bits = total_bits.min(15);
        #[allow(clippy::cast_possible_truncation, reason = "num_bits <= 15")]
        let nb = num_bits as u8;
        let buf = dec.read_raw_bits(nb);
        let padded_buf = buf << (15 - nb);
        dec.symbol_value = ((1_u32 << 15) - 1) ^ padded_buf;
        Ok(dec)
    }

    fn read_raw_bits(&mut self, n: u8) -> u32 {
        let mut out = 0_u32;
        let mut left = usize::from(n);
        while left > 0 && self.bit_pos < self.total_bits {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let avail = 8 - bit_off;
            let take = avail.min(left);
            let mask = u8::try_from((1_u16 << take) - 1).unwrap_or(u8::MAX);
            let bits = (self.data[byte_idx] >> (avail - take)) & mask;
            out = (out << take) | u32::from(bits);
            self.bit_pos += take;
            left -= take;
        }
        out
    }

    /// Section 8.2.4: `read_symbol(cdf)` for a CDF slice of length `N + 1`.
    pub(crate) fn read_symbol(&mut self, cdf: &mut [u16]) -> Result<usize> {
        if cdf.len() < 3 {
            return Err(Error::invalid("CDF length < 3"));
        }
        let n = cdf.len() - 1;
        let mut cur = self.symbol_range;
        let mut symbol = 0_usize;
        let mut prev;
        loop {
            prev = cur;
            let f = (1_u32 << 15).saturating_sub(u32::from(cdf[symbol]));
            cur = ((self.symbol_range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            let rem = u32::try_from(n.saturating_sub(symbol).saturating_sub(1)).unwrap_or(0);
            cur = cur.saturating_add(EC_MIN_PROB * rem);
            if self.symbol_value >= cur || symbol + 1 >= n {
                break;
            }
            symbol += 1;
        }
        self.symbol_range = prev.saturating_sub(cur);
        self.symbol_value = self.symbol_value.saturating_sub(cur);

        // Renormalize
        if self.symbol_range == 0 {
            return Err(Error::invalid("symbol decoder range underflow"));
        }
        let bits = 15 - floor_log2_u32(self.symbol_range);
        self.symbol_range <<= bits;
        let max_avail = if self.symbol_max_bits > 0 {
            #[allow(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "clamped to <= bits <= 15"
            )]
            let avail = self.symbol_max_bits.min(i64::from(bits)) as u8;
            avail
        } else {
            0
        };
        let new_data = self.read_raw_bits(max_avail);
        let padded_data = new_data << (bits - max_avail);
        self.symbol_value =
            padded_data ^ ((self.symbol_value.wrapping_add(1) << bits).wrapping_sub(1));
        self.symbol_max_bits -= i64::from(bits);
        // `symbol_max_bits` only decreases; once below -14, `exit_symbol()` is
        // guaranteed to fail, so abort early instead of zero-decoding the tile.
        if self.symbol_max_bits < -14 {
            return Err(Error::invalid("symbol decoder overread past trailing bits"));
        }

        if !self.disable_cdf_update {
            let count = cdf[n];
            let n_log2 = u32::from(floor_log2_u32(u32::try_from(n).unwrap_or(2)).min(2));
            let rate = 3_u32 + u32::from(count > 15) + u32::from(count > 31) + n_log2;
            let mut tmp = 0_u32;
            for (i, slot) in cdf[..n - 1].iter_mut().enumerate() {
                if i == symbol {
                    tmp = 1 << 15;
                }
                let val = u32::from(*slot);
                let updated = if tmp < val {
                    val - ((val - tmp) >> rate)
                } else {
                    val + ((tmp - val) >> rate)
                };
                #[allow(clippy::cast_possible_truncation, reason = "updated <= 32768")]
                {
                    *slot = updated as u16;
                }
            }
            if count < 32 {
                cdf[n] = count + 1;
            }
        }
        Ok(symbol)
    }

    /// Reads a symbol using an immutable CDF slice (for `read_bool` without update).
    pub(crate) fn read_symbol_no_update(&mut self, cdf: &[u16]) -> Result<usize> {
        let mut cur = self.symbol_range;
        let n = cdf.len() - 1;
        let mut symbol = 0_usize;
        let mut prev;
        loop {
            prev = cur;
            let f = (1_u32 << 15).saturating_sub(u32::from(cdf[symbol]));
            cur = ((self.symbol_range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            let rem = u32::try_from(n.saturating_sub(symbol).saturating_sub(1)).unwrap_or(0);
            cur = cur.saturating_add(EC_MIN_PROB * rem);
            if self.symbol_value >= cur || symbol + 1 >= n {
                break;
            }
            symbol += 1;
        }
        self.symbol_range = prev.saturating_sub(cur);
        self.symbol_value = self.symbol_value.saturating_sub(cur);
        if self.symbol_range == 0 {
            return Err(Error::invalid("symbol decoder range underflow"));
        }
        let bits = 15 - floor_log2_u32(self.symbol_range);
        self.symbol_range <<= bits;
        let max_avail = if self.symbol_max_bits > 0 {
            #[allow(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "clamped to <= bits <= 15"
            )]
            let avail = self.symbol_max_bits.min(i64::from(bits)) as u8;
            avail
        } else {
            0
        };
        let new_data = self.read_raw_bits(max_avail);
        let padded_data = new_data << (bits - max_avail);
        self.symbol_value =
            padded_data ^ ((self.symbol_value.wrapping_add(1) << bits).wrapping_sub(1));
        self.symbol_max_bits -= i64::from(bits);
        if self.symbol_max_bits < -14 {
            return Err(Error::invalid("symbol decoder overread past trailing bits"));
        }
        Ok(symbol)
    }

    /// Section 8.2.2: `read_bool()`.
    pub(crate) fn read_bool(&mut self) -> Result<bool> {
        const BOOL_CDF: [u16; 3] = [1 << 14, 1 << 15, 0];
        Ok(self.read_symbol_no_update(&BOOL_CDF)? != 0)
    }

    /// Section 8.2.5: `read_literal(n)`.
    pub(crate) fn read_literal(&mut self, n: u8) -> Result<u32> {
        let mut x = 0_u32;
        for _ in 0..n {
            x = (x << 1) | u32::from(self.read_bool()?);
        }
        Ok(x)
    }

    /// Section 8.2.6 / 5.9.25: `decode_subexp(numSyms)`.
    pub(crate) fn read_subexp(&mut self, num_syms: i32) -> Result<i32> {
        let mut i = 0_i32;
        let mut mk = 0_i32;
        let k = 3_i32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1_i32 << b2;
            if num_syms <= mk + 3 * a {
                return Ok(self.read_ns(num_syms - mk)? + mk);
            }
            let subexp_more_bits = self.read_bool()?;
            if subexp_more_bits {
                i += 1;
                mk += a;
            } else {
                #[allow(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "b2 <= 20"
                )]
                let bits = self.read_literal(b2 as u8)?;
                #[allow(clippy::cast_possible_wrap, reason = "bits < 1<<20")]
                return Ok(bits as i32 + mk);
            }
        }
    }

    /// Section 5.9.25: `read_ns(n)` using `read_bool` (used by `decode_subexp`).
    pub(crate) fn read_ns(&mut self, n: i32) -> Result<i32> {
        if n <= 0 {
            return Err(Error::invalid("symbol read_ns(<=0)"));
        }
        if n == 1 {
            return Ok(0);
        }
        #[allow(clippy::cast_sign_loss, reason = "n >= 2")]
        let w = floor_log2_u32(n as u32) + 1;
        let m = (1_i32 << w) - n;
        let v = self.read_literal(w - 1)?;
        #[allow(clippy::cast_possible_wrap, reason = "v fits i32")]
        let vi = v as i32;
        if vi < m {
            return Ok(vi);
        }
        let extra = i32::from(self.read_bool()?);
        Ok((vi << 1) - m + extra)
    }

    /// Section 5.11.43: `decode_unsigned_subexp_with_ref(mx, r)`.
    pub(crate) fn decode_unsigned_subexp_with_ref(&mut self, mx: i32, r: i32) -> Result<i32> {
        let v = self.read_subexp(mx)?;
        if (r << 1) <= mx {
            Ok(inverse_recenter(r, v))
        } else {
            Ok(mx - 1 - inverse_recenter(mx - 1 - r, v))
        }
    }

    /// Section 5.11.43: `decode_signed_subexp_with_ref(low, high, r)`.
    pub(crate) fn decode_signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        r: i32,
    ) -> Result<i32> {
        let x = self.decode_unsigned_subexp_with_ref(high - low, r - low)?;
        Ok(x + low)
    }

    /// Section 8.2.3: `exit_symbol()`.
    pub(crate) fn exit_symbol(&self) -> Result<()> {
        if self.symbol_max_bits < -14 {
            return Err(Error::invalid("symbol decoder overread past trailing bits"));
        }
        Ok(())
    }
}

const fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if (v & 1) != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// Complete tile/saved CDF state for AV1 decoding.
/// Always heap-allocated (`Box<TileCdfs>`) to keep stack usage tiny.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MvCdfs {
    pub(crate) class0_hp: [[u16; 3]; 2],
    pub(crate) hp: [[u16; 3]; 2],
    pub(crate) sign: [[u16; 3]; 2],
    pub(crate) bit: [[[u16; 3]; 10]; 2],
    pub(crate) class0_bit: [[u16; 3]; 2],
    pub(crate) joint: [u16; 5],
    pub(crate) class: [[u16; 12]; 2],
    pub(crate) class0_fr: [[[u16; 5]; 2]; 2],
    pub(crate) fr: [[u16; 5]; 2],
}

impl MvCdfs {
    pub(crate) fn default_cdfs() -> Self {
        Self {
            class0_hp: [dt::DEFAULT_MV_CLASS0_HP_CDF; 2],
            hp: [dt::DEFAULT_MV_HP_CDF; 2],
            sign: [dt::DEFAULT_MV_SIGN_CDF; 2],
            bit: [dt::DEFAULT_MV_BIT_CDF; 2],
            class0_bit: [dt::DEFAULT_MV_CLASS0_BIT_CDF; 2],
            joint: dt::DEFAULT_MV_JOINT_CDF,
            class: dt::DEFAULT_MV_CLASS_CDF,
            class0_fr: dt::DEFAULT_MV_CLASS0_FR_CDF,
            fr: dt::DEFAULT_MV_FR_CDF,
        }
    }

    fn reset_counters(&mut self) {
        for r in &mut self.class0_hp {
            r[2] = 0;
        }
        for r in &mut self.hp {
            r[2] = 0;
        }
        for r in &mut self.sign {
            r[2] = 0;
        }
        for a in &mut self.bit {
            for r in a {
                r[2] = 0;
            }
        }
        for r in &mut self.class0_bit {
            r[2] = 0;
        }
        self.joint[4] = 0;
        for r in &mut self.class {
            r[11] = 0;
        }
        for a in &mut self.class0_fr {
            for r in a {
                r[4] = 0;
            }
        }
        for r in &mut self.fr {
            r[4] = 0;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TileCdfs {
    pub(crate) intra_frame_y_mode: [[[u16; 14]; 5]; 5],
    pub(crate) y_mode: [[u16; 14]; 4],
    pub(crate) uv_mode_cfl_not_allowed: [[u16; 14]; 13],
    pub(crate) uv_mode_cfl_allowed: [[u16; 15]; 13],
    pub(crate) angle_delta: [[u16; 8]; 8],
    pub(crate) intrabc: [u16; 3],
    pub(crate) partition_w8: [[u16; 5]; 4],
    pub(crate) partition_w16: [[u16; 11]; 4],
    pub(crate) partition_w32: [[u16; 11]; 4],
    pub(crate) partition_w64: [[u16; 11]; 4],
    pub(crate) partition_w128: [[u16; 9]; 4],
    pub(crate) tx_8x8: [[u16; 3]; 3],
    pub(crate) tx_16x16: [[u16; 4]; 3],
    pub(crate) tx_32x32: [[u16; 4]; 3],
    pub(crate) tx_64x64: [[u16; 4]; 3],
    pub(crate) txfm_split: [[u16; 3]; 21],
    pub(crate) filter_intra_mode: [u16; 6],
    pub(crate) filter_intra: [[u16; 3]; 22],
    pub(crate) segment_id: [[u16; 9]; 3],
    pub(crate) segment_id_predicted: [[u16; 3]; 3],
    pub(crate) mv: [MvCdfs; 2],
    pub(crate) new_mv: [[u16; 3]; 6],
    pub(crate) zero_mv: [[u16; 3]; 2],
    pub(crate) ref_mv: [[u16; 3]; 6],
    pub(crate) drl_mode: [[u16; 3]; 3],
    pub(crate) is_inter: [[u16; 3]; 4],
    pub(crate) comp_mode: [[u16; 3]; 5],
    pub(crate) skip_mode: [[u16; 3]; 3],
    pub(crate) skip: [[u16; 3]; 3],
    pub(crate) comp_ref: [[[u16; 3]; 3]; 3],
    pub(crate) comp_bwd_ref: [[[u16; 3]; 2]; 3],
    pub(crate) single_ref: [[[u16; 3]; 6]; 3],
    pub(crate) compound_mode: [[u16; 9]; 8],
    pub(crate) interp_filter: [[u16; 4]; 16],
    pub(crate) motion_mode: [[u16; 4]; 22],
    pub(crate) palette_y_size: [[u16; 8]; 7],
    pub(crate) palette_uv_size: [[u16; 8]; 7],
    pub(crate) palette_size_2_y_color: [[u16; 3]; 5],
    pub(crate) palette_size_3_y_color: [[u16; 4]; 5],
    pub(crate) palette_size_4_y_color: [[u16; 5]; 5],
    pub(crate) palette_size_5_y_color: [[u16; 6]; 5],
    pub(crate) palette_size_6_y_color: [[u16; 7]; 5],
    pub(crate) palette_size_7_y_color: [[u16; 8]; 5],
    pub(crate) palette_size_8_y_color: [[u16; 9]; 5],
    pub(crate) palette_size_2_uv_color: [[u16; 3]; 5],
    pub(crate) palette_size_3_uv_color: [[u16; 4]; 5],
    pub(crate) palette_size_4_uv_color: [[u16; 5]; 5],
    pub(crate) palette_size_5_uv_color: [[u16; 6]; 5],
    pub(crate) palette_size_6_uv_color: [[u16; 7]; 5],
    pub(crate) palette_size_7_uv_color: [[u16; 8]; 5],
    pub(crate) palette_size_8_uv_color: [[u16; 9]; 5],
    pub(crate) palette_y_mode: [[[u16; 3]; 3]; 7],
    pub(crate) palette_uv_mode: [[u16; 3]; 2],
    pub(crate) delta_q: [u16; 5],
    pub(crate) delta_lf: [u16; 5],
    pub(crate) delta_lf_multi: [[u16; 5]; 4],
    pub(crate) intra_tx_type_set1: [[[u16; 8]; 13]; 2],
    pub(crate) intra_tx_type_set2: [[[u16; 6]; 13]; 3],
    pub(crate) inter_tx_type_set1: [[u16; 17]; 2],
    pub(crate) inter_tx_type_set2: [u16; 13],
    pub(crate) inter_tx_type_set3: [[u16; 3]; 4],
    pub(crate) compound_idx: [[u16; 3]; 6],
    pub(crate) comp_group_idx: [[u16; 3]; 6],
    pub(crate) compound_type: [[u16; 3]; 22],
    pub(crate) inter_intra: [[u16; 3]; 3],
    pub(crate) inter_intra_mode: [[u16; 5]; 3],
    pub(crate) wedge_index: [[u16; 17]; 22],
    pub(crate) wedge_inter_intra: [[u16; 3]; 22],
    pub(crate) use_obmc: [[u16; 3]; 22],
    pub(crate) comp_ref_type: [[u16; 3]; 5],
    pub(crate) uni_comp_ref: [[[u16; 3]; 3]; 3],
    pub(crate) cfl_sign: [u16; 9],
    pub(crate) cfl_alpha: [[u16; 17]; 6],
    pub(crate) use_wiener: [u16; 3],
    pub(crate) use_sgrproj: [u16; 3],
    pub(crate) restoration_type: [u16; 4],
    pub(crate) txb_skip: [[[u16; 3]; 13]; 5],
    pub(crate) eob_pt_16: [[[u16; 6]; 2]; 2],
    pub(crate) eob_pt_32: [[[u16; 7]; 2]; 2],
    pub(crate) eob_pt_64: [[[u16; 8]; 2]; 2],
    pub(crate) eob_pt_128: [[[u16; 9]; 2]; 2],
    pub(crate) eob_pt_256: [[[u16; 10]; 2]; 2],
    pub(crate) eob_pt_512: [[u16; 11]; 2],
    pub(crate) eob_pt_1024: [[u16; 12]; 2],
    pub(crate) eob_extra: [[[[u16; 3]; 9]; 2]; 5],
    pub(crate) dc_sign: [[[u16; 3]; 3]; 2],
    pub(crate) coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
    pub(crate) coeff_base: [[[[u16; 5]; 42]; 2]; 5],
    pub(crate) coeff_br: [[[[u16; 5]; 21]; 2]; 5],
}

impl TileCdfs {
    /// Allocates a fresh CDF state initialized from defaults for `base_q_idx`.
    pub(crate) fn new_boxed(base_q_idx: u8) -> Box<Self> {
        let mut cdfs = Box::new(Self {
            intra_frame_y_mode: dt::DEFAULT_INTRA_FRAME_Y_MODE_CDF,
            y_mode: dt::DEFAULT_Y_MODE_CDF,
            uv_mode_cfl_not_allowed: dt::DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl_allowed: dt::DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: dt::DEFAULT_ANGLE_DELTA_CDF,
            intrabc: dt::DEFAULT_INTRABC_CDF,
            partition_w8: dt::DEFAULT_PARTITION_W8_CDF,
            partition_w16: dt::DEFAULT_PARTITION_W16_CDF,
            partition_w32: dt::DEFAULT_PARTITION_W32_CDF,
            partition_w64: dt::DEFAULT_PARTITION_W64_CDF,
            partition_w128: dt::DEFAULT_PARTITION_W128_CDF,
            tx_8x8: dt::DEFAULT_TX_8X8_CDF,
            tx_16x16: dt::DEFAULT_TX_16X16_CDF,
            tx_32x32: dt::DEFAULT_TX_32X32_CDF,
            tx_64x64: dt::DEFAULT_TX_64X64_CDF,
            txfm_split: dt::DEFAULT_TXFM_SPLIT_CDF,
            filter_intra_mode: dt::DEFAULT_FILTER_INTRA_MODE_CDF,
            filter_intra: dt::DEFAULT_FILTER_INTRA_CDF,
            segment_id: dt::DEFAULT_SEGMENT_ID_CDF,
            segment_id_predicted: dt::DEFAULT_SEGMENT_ID_PREDICTED_CDF,
            mv: [MvCdfs::default_cdfs(), MvCdfs::default_cdfs()],
            new_mv: dt::DEFAULT_NEW_MV_CDF,
            zero_mv: dt::DEFAULT_ZERO_MV_CDF,
            ref_mv: dt::DEFAULT_REF_MV_CDF,
            drl_mode: dt::DEFAULT_DRL_MODE_CDF,
            is_inter: dt::DEFAULT_IS_INTER_CDF,
            comp_mode: dt::DEFAULT_COMP_MODE_CDF,
            skip_mode: dt::DEFAULT_SKIP_MODE_CDF,
            skip: dt::DEFAULT_SKIP_CDF,
            comp_ref: dt::DEFAULT_COMP_REF_CDF,
            comp_bwd_ref: dt::DEFAULT_COMP_BWD_REF_CDF,
            single_ref: dt::DEFAULT_SINGLE_REF_CDF,
            compound_mode: dt::DEFAULT_COMPOUND_MODE_CDF,
            interp_filter: dt::DEFAULT_INTERP_FILTER_CDF,
            motion_mode: dt::DEFAULT_MOTION_MODE_CDF,
            palette_y_size: dt::DEFAULT_PALETTE_Y_SIZE_CDF,
            palette_uv_size: dt::DEFAULT_PALETTE_UV_SIZE_CDF,
            palette_size_2_y_color: dt::DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF,
            palette_size_3_y_color: dt::DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF,
            palette_size_4_y_color: dt::DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF,
            palette_size_5_y_color: dt::DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF,
            palette_size_6_y_color: dt::DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF,
            palette_size_7_y_color: dt::DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF,
            palette_size_8_y_color: dt::DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF,
            palette_size_2_uv_color: dt::DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF,
            palette_size_3_uv_color: dt::DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF,
            palette_size_4_uv_color: dt::DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF,
            palette_size_5_uv_color: dt::DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF,
            palette_size_6_uv_color: dt::DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF,
            palette_size_7_uv_color: dt::DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF,
            palette_size_8_uv_color: dt::DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF,
            palette_y_mode: dt::DEFAULT_PALETTE_Y_MODE_CDF,
            palette_uv_mode: dt::DEFAULT_PALETTE_UV_MODE_CDF,
            delta_q: dt::DEFAULT_DELTA_Q_CDF,
            delta_lf: dt::DEFAULT_DELTA_LF_CDF,
            delta_lf_multi: [dt::DEFAULT_DELTA_LF_CDF; 4],
            intra_tx_type_set1: dt::DEFAULT_INTRA_TX_TYPE_SET1_CDF,
            intra_tx_type_set2: dt::DEFAULT_INTRA_TX_TYPE_SET2_CDF,
            inter_tx_type_set1: dt::DEFAULT_INTER_TX_TYPE_SET1_CDF,
            inter_tx_type_set2: dt::DEFAULT_INTER_TX_TYPE_SET2_CDF,
            inter_tx_type_set3: dt::DEFAULT_INTER_TX_TYPE_SET3_CDF,
            compound_idx: dt::DEFAULT_COMPOUND_IDX_CDF,
            comp_group_idx: dt::DEFAULT_COMP_GROUP_IDX_CDF,
            compound_type: dt::DEFAULT_COMPOUND_TYPE_CDF,
            inter_intra: dt::DEFAULT_INTER_INTRA_CDF,
            inter_intra_mode: dt::DEFAULT_INTER_INTRA_MODE_CDF,
            wedge_index: dt::DEFAULT_WEDGE_INDEX_CDF,
            wedge_inter_intra: dt::DEFAULT_WEDGE_INTER_INTRA_CDF,
            use_obmc: dt::DEFAULT_USE_OBMC_CDF,
            comp_ref_type: dt::DEFAULT_COMP_REF_TYPE_CDF,
            uni_comp_ref: dt::DEFAULT_UNI_COMP_REF_CDF,
            cfl_sign: dt::DEFAULT_CFL_SIGN_CDF,
            cfl_alpha: dt::DEFAULT_CFL_ALPHA_CDF,
            use_wiener: dt::DEFAULT_USE_WIENER_CDF,
            use_sgrproj: dt::DEFAULT_USE_SGRPROJ_CDF,
            restoration_type: dt::DEFAULT_RESTORATION_TYPE_CDF,
            txb_skip: dt::DEFAULT_TXB_SKIP_CDF[0],
            eob_pt_16: dt::DEFAULT_EOB_PT_16_CDF[0],
            eob_pt_32: dt::DEFAULT_EOB_PT_32_CDF[0],
            eob_pt_64: dt::DEFAULT_EOB_PT_64_CDF[0],
            eob_pt_128: dt::DEFAULT_EOB_PT_128_CDF[0],
            eob_pt_256: dt::DEFAULT_EOB_PT_256_CDF[0],
            eob_pt_512: dt::DEFAULT_EOB_PT_512_CDF[0],
            eob_pt_1024: dt::DEFAULT_EOB_PT_1024_CDF[0],
            eob_extra: dt::DEFAULT_EOB_EXTRA_CDF[0],
            dc_sign: dt::DEFAULT_DC_SIGN_CDF[0],
            coeff_base_eob: dt::DEFAULT_COEFF_BASE_EOB_CDF[0],
            coeff_base: dt::DEFAULT_COEFF_BASE_CDF[0],
            coeff_br: dt::DEFAULT_COEFF_BR_CDF[0],
        });
        cdfs.init_coeff_cdfs(base_q_idx);
        cdfs
    }

    /// Resets `intra_frame_y_mode` per tile (Section 8.2.1).
    pub(crate) fn reset_intra_frame_y_mode(&mut self) {
        self.intra_frame_y_mode = dt::DEFAULT_INTRA_FRAME_Y_MODE_CDF;
    }

    /// Section 6.8.11 `init_coeff_cdfs()`.
    pub(crate) fn init_coeff_cdfs(&mut self, base_q_idx: u8) {
        let idx = if base_q_idx <= 20 {
            0
        } else if base_q_idx <= 60 {
            1
        } else if base_q_idx <= 120 {
            2
        } else {
            3
        };
        self.txb_skip = dt::DEFAULT_TXB_SKIP_CDF[idx];
        self.eob_pt_16 = dt::DEFAULT_EOB_PT_16_CDF[idx];
        self.eob_pt_32 = dt::DEFAULT_EOB_PT_32_CDF[idx];
        self.eob_pt_64 = dt::DEFAULT_EOB_PT_64_CDF[idx];
        self.eob_pt_128 = dt::DEFAULT_EOB_PT_128_CDF[idx];
        self.eob_pt_256 = dt::DEFAULT_EOB_PT_256_CDF[idx];
        self.eob_pt_512 = dt::DEFAULT_EOB_PT_512_CDF[idx];
        self.eob_pt_1024 = dt::DEFAULT_EOB_PT_1024_CDF[idx];
        self.eob_extra = dt::DEFAULT_EOB_EXTRA_CDF[idx];
        self.dc_sign = dt::DEFAULT_DC_SIGN_CDF[idx];
        self.coeff_base_eob = dt::DEFAULT_COEFF_BASE_EOB_CDF[idx];
        self.coeff_base = dt::DEFAULT_COEFF_BASE_CDF[idx];
        self.coeff_br = dt::DEFAULT_COEFF_BR_CDF[idx];
    }

    /// Section 6.8.11 `init_non_coeff_cdfs()`.
    pub(crate) fn init_non_coeff_cdfs(&mut self) {
        self.y_mode = dt::DEFAULT_Y_MODE_CDF;
        self.uv_mode_cfl_not_allowed = dt::DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF;
        self.uv_mode_cfl_allowed = dt::DEFAULT_UV_MODE_CFL_ALLOWED_CDF;
        self.angle_delta = dt::DEFAULT_ANGLE_DELTA_CDF;
        self.intrabc = dt::DEFAULT_INTRABC_CDF;
        self.partition_w8 = dt::DEFAULT_PARTITION_W8_CDF;
        self.partition_w16 = dt::DEFAULT_PARTITION_W16_CDF;
        self.partition_w32 = dt::DEFAULT_PARTITION_W32_CDF;
        self.partition_w64 = dt::DEFAULT_PARTITION_W64_CDF;
        self.partition_w128 = dt::DEFAULT_PARTITION_W128_CDF;
        self.tx_8x8 = dt::DEFAULT_TX_8X8_CDF;
        self.tx_16x16 = dt::DEFAULT_TX_16X16_CDF;
        self.tx_32x32 = dt::DEFAULT_TX_32X32_CDF;
        self.tx_64x64 = dt::DEFAULT_TX_64X64_CDF;
        self.txfm_split = dt::DEFAULT_TXFM_SPLIT_CDF;
        self.filter_intra_mode = dt::DEFAULT_FILTER_INTRA_MODE_CDF;
        self.filter_intra = dt::DEFAULT_FILTER_INTRA_CDF;
        self.segment_id = dt::DEFAULT_SEGMENT_ID_CDF;
        self.segment_id_predicted = dt::DEFAULT_SEGMENT_ID_PREDICTED_CDF;
        self.mv = [MvCdfs::default_cdfs(), MvCdfs::default_cdfs()];
        self.new_mv = dt::DEFAULT_NEW_MV_CDF;
        self.zero_mv = dt::DEFAULT_ZERO_MV_CDF;
        self.ref_mv = dt::DEFAULT_REF_MV_CDF;
        self.drl_mode = dt::DEFAULT_DRL_MODE_CDF;
        self.is_inter = dt::DEFAULT_IS_INTER_CDF;
        self.comp_mode = dt::DEFAULT_COMP_MODE_CDF;
        self.skip_mode = dt::DEFAULT_SKIP_MODE_CDF;
        self.skip = dt::DEFAULT_SKIP_CDF;
        self.comp_ref = dt::DEFAULT_COMP_REF_CDF;
        self.comp_bwd_ref = dt::DEFAULT_COMP_BWD_REF_CDF;
        self.single_ref = dt::DEFAULT_SINGLE_REF_CDF;
        self.compound_mode = dt::DEFAULT_COMPOUND_MODE_CDF;
        self.interp_filter = dt::DEFAULT_INTERP_FILTER_CDF;
        self.motion_mode = dt::DEFAULT_MOTION_MODE_CDF;
        self.palette_y_size = dt::DEFAULT_PALETTE_Y_SIZE_CDF;
        self.palette_uv_size = dt::DEFAULT_PALETTE_UV_SIZE_CDF;
        self.palette_size_2_y_color = dt::DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF;
        self.palette_size_3_y_color = dt::DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF;
        self.palette_size_4_y_color = dt::DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF;
        self.palette_size_5_y_color = dt::DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF;
        self.palette_size_6_y_color = dt::DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF;
        self.palette_size_7_y_color = dt::DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF;
        self.palette_size_8_y_color = dt::DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF;
        self.palette_size_2_uv_color = dt::DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF;
        self.palette_size_3_uv_color = dt::DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF;
        self.palette_size_4_uv_color = dt::DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF;
        self.palette_size_5_uv_color = dt::DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF;
        self.palette_size_6_uv_color = dt::DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF;
        self.palette_size_7_uv_color = dt::DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF;
        self.palette_size_8_uv_color = dt::DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF;
        self.palette_y_mode = dt::DEFAULT_PALETTE_Y_MODE_CDF;
        self.palette_uv_mode = dt::DEFAULT_PALETTE_UV_MODE_CDF;
        self.delta_q = dt::DEFAULT_DELTA_Q_CDF;
        self.delta_lf = dt::DEFAULT_DELTA_LF_CDF;
        self.delta_lf_multi = [dt::DEFAULT_DELTA_LF_CDF; 4];
        self.intra_tx_type_set1 = dt::DEFAULT_INTRA_TX_TYPE_SET1_CDF;
        self.intra_tx_type_set2 = dt::DEFAULT_INTRA_TX_TYPE_SET2_CDF;
        self.inter_tx_type_set1 = dt::DEFAULT_INTER_TX_TYPE_SET1_CDF;
        self.inter_tx_type_set2 = dt::DEFAULT_INTER_TX_TYPE_SET2_CDF;
        self.inter_tx_type_set3 = dt::DEFAULT_INTER_TX_TYPE_SET3_CDF;
        self.compound_idx = dt::DEFAULT_COMPOUND_IDX_CDF;
        self.comp_group_idx = dt::DEFAULT_COMP_GROUP_IDX_CDF;
        self.compound_type = dt::DEFAULT_COMPOUND_TYPE_CDF;
        self.inter_intra = dt::DEFAULT_INTER_INTRA_CDF;
        self.inter_intra_mode = dt::DEFAULT_INTER_INTRA_MODE_CDF;
        self.wedge_index = dt::DEFAULT_WEDGE_INDEX_CDF;
        self.wedge_inter_intra = dt::DEFAULT_WEDGE_INTER_INTRA_CDF;
        self.use_obmc = dt::DEFAULT_USE_OBMC_CDF;
        self.comp_ref_type = dt::DEFAULT_COMP_REF_TYPE_CDF;
        self.uni_comp_ref = dt::DEFAULT_UNI_COMP_REF_CDF;
        self.cfl_sign = dt::DEFAULT_CFL_SIGN_CDF;
        self.cfl_alpha = dt::DEFAULT_CFL_ALPHA_CDF;
        self.use_wiener = dt::DEFAULT_USE_WIENER_CDF;
        self.use_sgrproj = dt::DEFAULT_USE_SGRPROJ_CDF;
        self.restoration_type = dt::DEFAULT_RESTORATION_TYPE_CDF;
    }

    /// Zeroes trailing symbol-adaptation counts in every CDF array (Section 6.8.11 `load_cdfs`).
    pub(crate) fn reset_counters(&mut self) {
        #[inline]
        fn z1<const N: usize>(a: &mut [u16; N]) {
            a[N - 1] = 0;
        }
        #[inline]
        fn z2<const M: usize, const N: usize>(a: &mut [[u16; N]; M]) {
            for r in a {
                z1(r);
            }
        }
        #[inline]
        fn z3<const K: usize, const M: usize, const N: usize>(a: &mut [[[u16; N]; M]; K]) {
            for r in a {
                z2(r);
            }
        }
        #[inline]
        fn z4<const J: usize, const K: usize, const M: usize, const N: usize>(
            a: &mut [[[[u16; N]; M]; K]; J],
        ) {
            for r in a {
                z3(r);
            }
        }
        z3(&mut self.intra_frame_y_mode);
        z2(&mut self.y_mode);
        z2(&mut self.uv_mode_cfl_not_allowed);
        z2(&mut self.uv_mode_cfl_allowed);
        z2(&mut self.angle_delta);
        z1(&mut self.intrabc);
        z2(&mut self.partition_w8);
        z2(&mut self.partition_w16);
        z2(&mut self.partition_w32);
        z2(&mut self.partition_w64);
        z2(&mut self.partition_w128);
        z2(&mut self.tx_8x8);
        z2(&mut self.tx_16x16);
        z2(&mut self.tx_32x32);
        z2(&mut self.tx_64x64);
        z2(&mut self.txfm_split);
        z1(&mut self.filter_intra_mode);
        z2(&mut self.filter_intra);
        z2(&mut self.segment_id);
        z2(&mut self.segment_id_predicted);
        for mv in &mut self.mv {
            mv.reset_counters();
        }
        z2(&mut self.new_mv);
        z2(&mut self.zero_mv);
        z2(&mut self.ref_mv);
        z2(&mut self.drl_mode);
        z2(&mut self.is_inter);
        z2(&mut self.comp_mode);
        z2(&mut self.skip_mode);
        z2(&mut self.skip);
        z3(&mut self.comp_ref);
        z3(&mut self.comp_bwd_ref);
        z3(&mut self.single_ref);
        z2(&mut self.compound_mode);
        z2(&mut self.interp_filter);
        z2(&mut self.motion_mode);
        z2(&mut self.palette_y_size);
        z2(&mut self.palette_uv_size);
        z2(&mut self.palette_size_2_y_color);
        z2(&mut self.palette_size_3_y_color);
        z2(&mut self.palette_size_4_y_color);
        z2(&mut self.palette_size_5_y_color);
        z2(&mut self.palette_size_6_y_color);
        z2(&mut self.palette_size_7_y_color);
        z2(&mut self.palette_size_8_y_color);
        z2(&mut self.palette_size_2_uv_color);
        z2(&mut self.palette_size_3_uv_color);
        z2(&mut self.palette_size_4_uv_color);
        z2(&mut self.palette_size_5_uv_color);
        z2(&mut self.palette_size_6_uv_color);
        z2(&mut self.palette_size_7_uv_color);
        z2(&mut self.palette_size_8_uv_color);
        z3(&mut self.palette_y_mode);
        z2(&mut self.palette_uv_mode);
        z1(&mut self.delta_q);
        z1(&mut self.delta_lf);
        z2(&mut self.delta_lf_multi);
        z3(&mut self.intra_tx_type_set1);
        z3(&mut self.intra_tx_type_set2);
        z2(&mut self.inter_tx_type_set1);
        z1(&mut self.inter_tx_type_set2);
        z2(&mut self.inter_tx_type_set3);
        z2(&mut self.compound_idx);
        z2(&mut self.comp_group_idx);
        z2(&mut self.compound_type);
        z2(&mut self.inter_intra);
        z2(&mut self.inter_intra_mode);
        z2(&mut self.wedge_index);
        z2(&mut self.wedge_inter_intra);
        z2(&mut self.use_obmc);
        z2(&mut self.comp_ref_type);
        z3(&mut self.uni_comp_ref);
        z1(&mut self.cfl_sign);
        z2(&mut self.cfl_alpha);
        z1(&mut self.use_wiener);
        z1(&mut self.use_sgrproj);
        z1(&mut self.restoration_type);
        z3(&mut self.txb_skip);
        z3(&mut self.eob_pt_16);
        z3(&mut self.eob_pt_32);
        z3(&mut self.eob_pt_64);
        z3(&mut self.eob_pt_128);
        z3(&mut self.eob_pt_256);
        z2(&mut self.eob_pt_512);
        z2(&mut self.eob_pt_1024);
        z4(&mut self.eob_extra);
        z3(&mut self.dc_sign);
        z4(&mut self.coeff_base_eob);
        z4(&mut self.coeff_base);
        z4(&mut self.coeff_br);
    }

    /// Loads saved CDF arrays and resets trailing symbol-adaptation counts to 0 (Section 6.8.11 `load_cdfs`).
    pub(crate) fn copy_from(&mut self, src: &Self) {
        self.clone_from(src);
        self.reset_counters();
    }
}
