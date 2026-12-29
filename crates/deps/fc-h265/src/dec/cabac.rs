//! HEVC CABAC arithmetic decoding engine and context state management
//! (ITU-T H.265 §9.3.2.2, §9.3.4.3).
//!
//! Keeps the exact 9-bit `ivlCurrRange` / `ivlOffset` arithmetic of the spec
//! so renormalization, bypass coding, and terminating bins are trivially
//! auditable against §9.3.4.3.2–§9.3.4.3.5.

use crate::dec::tables::{INIT_VALUES, NUM_CABAC_CTX, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};
use crate::dec::{DecodeError, DecodeResult};

/// Maximum bits of virtual zero lookahead allowed past the end of a slice
/// segment RBSP during renormalization (at most the 9-bit `ivlOffset` preload
/// plus byte-alignment slack). Reads beyond this indicate a truncated slice.
const MAX_OVERREAD_BITS: usize = 16;

/// Packed CABAC context state: bits `1..=6` hold `pStateIdx` (`0..=63`) and
/// bit `0` holds `valMPS` (`0` or `1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CtxState(u8);

impl CtxState {
    /// Initializes a context variable from its normative `initValue` and
    /// `SliceQpY` (§9.3.2.2, equations 9-1..9-4).
    #[must_use]
    pub fn init(init_value: u8, qp: i32) -> Self {
        let slope_idx = i32::from(init_value >> 4);
        let offset_idx = i32::from(init_value & 0x0F);
        let m = slope_idx * 5 - 45;
        let n = (offset_idx << 3) - 16;
        let qp_clamped = qp.clamp(0, 51);
        let pre_ctx_state = (((m * qp_clamped) >> 4) + n).clamp(1, 126);
        let (val_mps, state_idx) = if pre_ctx_state <= 63 {
            (0_u8, 63 - pre_ctx_state)
        } else {
            (1_u8, pre_ctx_state - 64)
        };
        let state_u8 = u8::try_from(state_idx).unwrap_or(0);
        Self((state_u8 << 1) | val_mps)
    }

    /// Probability state index `pStateIdx` (`0..=63`).
    #[must_use]
    pub const fn state_idx(self) -> u8 {
        self.0 >> 1
    }

    /// Most probable symbol `valMPS` (`0` or `1`).
    #[must_use]
    pub const fn val_mps(self) -> u8 {
        self.0 & 1
    }

    const fn set_state_idx(&mut self, state_idx: u8) {
        self.0 = (state_idx << 1) | (self.0 & 1);
    }

    const fn toggle_mps(&mut self) {
        self.0 ^= 1;
    }
}

/// Complete HEVC Main / Main 10 CABAC context model set plus Rice adaptation
/// state.
#[derive(Debug, Clone)]
pub struct CabacContexts {
    /// Context models indexed by `ctx::*` constants from [`crate::dec::tables`].
    pub models: [CtxState; NUM_CABAC_CTX],
    /// Persistent Rice parameter statistics (`StatCoeff[0..4]`) for range ext.
    pub stat_coeff: [u8; 4],
}

impl Default for CabacContexts {
    fn default() -> Self {
        Self {
            models: [CtxState::default(); NUM_CABAC_CTX],
            stat_coeff: [0; 4],
        }
    }
}

impl CabacContexts {
    /// Initializes all context models for `init_type` (`0 = I`, `1 = P`, `2 = B`
    /// after applying `cabac_init_flag`, §9.3.2.2 Table 9-3) and `slice_qp_y`.
    #[must_use]
    pub fn init(init_type: usize, slice_qp_y: i32) -> Self {
        let clamped_type = init_type.min(2);
        let init_row = &INIT_VALUES[clamped_type];
        let mut models = [CtxState::default(); NUM_CABAC_CTX];
        for (dst, &init_val) in models.iter_mut().zip(init_row.iter()) {
            *dst = CtxState::init(init_val, slice_qp_y);
        }
        Self {
            models,
            stat_coeff: [0; 4],
        }
    }

    /// Re-initializes context models in place (used for dependent slices /
    /// tile starts / WPP row restarts).
    pub fn reinit(&mut self, init_type: usize, slice_qp_y: i32) {
        let clamped_type = init_type.min(2);
        let init_row = &INIT_VALUES[clamped_type];
        for (dst, &init_val) in self.models.iter_mut().zip(init_row.iter()) {
            *dst = CtxState::init(init_val, slice_qp_y);
        }
        self.stat_coeff = [0; 4];
    }
}

/// Binary arithmetic decoder over one slice-segment / tile / WPP substream
/// RBSP byte slice.
#[derive(Debug, Clone)]
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    /// Unconsumed bits currently held in the low bits of `cur_byte`.
    bits_left: u8,
    cur_byte: u8,
    /// Bits of virtual zero lookahead pulled past `data.len()`.
    overread_bits: usize,
    /// Current interval width `ivlCurrRange` (`256..=510` when normalized).
    range: u32,
    /// Current offset within the interval `ivlOffset` (`0..range`).
    offset: u32,
}

impl<'a> CabacDecoder<'a> {
    /// Initializes the arithmetic decoder (§9.3.4.3.1): `ivlCurrRange = 510`,
    /// `ivlOffset = read_bits(9)`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Truncated`] when `data` is empty (no slice data
    /// present) and [`DecodeError::Invalid`] when `ivlOffset >= 510`.
    pub fn new(data: &'a [u8]) -> DecodeResult<Self> {
        if data.is_empty() {
            return Err(DecodeError::Truncated("empty CABAC slice payload"));
        }
        let mut dec = Self {
            data,
            byte_pos: 0,
            bits_left: 0,
            cur_byte: 0,
            overread_bits: 0,
            range: 510,
            offset: 0,
        };
        let mut initial = 0_u32;
        for _ in 0..9 {
            initial = (initial << 1) | dec.next_bit()?;
        }
        if initial >= 510 {
            return Err(DecodeError::Invalid("CABAC ivlOffset >= 510"));
        }
        dec.offset = initial;
        Ok(dec)
    }

    /// Current interval width `ivlCurrRange` (exposed for invariant tests).
    #[must_use]
    pub const fn range(&self) -> u32 {
        self.range
    }

    /// Current interval offset `ivlOffset` (exposed for invariant tests).
    #[must_use]
    pub const fn offset(&self) -> u32 {
        self.offset
    }

    /// Number of input bytes already pulled from `data`.
    #[must_use]
    pub const fn byte_pos(&self) -> usize {
        self.byte_pos
    }

    /// Decodes one context-coded bin (§9.3.4.3.2).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Truncated`] if renormalization overreads past
    /// [`MAX_OVERREAD_BITS`].
    pub fn decode_bin(&mut self, ctx: &mut CtxState) -> DecodeResult<u8> {
        let state = ctx.state_idx();
        let q_range_idx = usize::try_from((self.range >> 6) & 3).unwrap_or(0);
        let range_lps = u32::from(RANGE_TAB_LPS[usize::from(state)][q_range_idx]);
        self.range = self.range.saturating_sub(range_lps);
        let val = if self.offset >= self.range {
            let out = 1 - ctx.val_mps();
            self.offset -= self.range;
            self.range = range_lps;
            if state == 0 {
                ctx.toggle_mps();
            }
            ctx.set_state_idx(TRANS_IDX_LPS[usize::from(state)]);
            out
        } else {
            let out = ctx.val_mps();
            ctx.set_state_idx(TRANS_IDX_MPS[usize::from(state)]);
            out
        };
        self.renorm()?;
        Ok(val)
    }

    /// Decodes one equiprobable bypass bin (§9.3.4.3.4).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Truncated`] if input overreads past
    /// [`MAX_OVERREAD_BITS`].
    pub fn decode_bypass(&mut self) -> DecodeResult<u8> {
        self.offset = (self.offset << 1) | self.next_bit()?;
        if self.offset >= self.range {
            self.offset -= self.range;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Decodes `count` (up to 32) equiprobable bypass bins MSB-first.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Invalid`] if `count > 32` or
    /// [`DecodeError::Truncated`] if input runs out.
    pub fn decode_bypass_bins(&mut self, count: u32) -> DecodeResult<u32> {
        if count > 32 {
            return Err(DecodeError::Invalid("bypass bin count > 32"));
        }
        let mut val = 0_u32;
        for _ in 0..count {
            val = (val << 1) | u32::from(self.decode_bypass()?);
        }
        Ok(val)
    }

    /// Decodes one terminating bin (`end_of_slice_segment_flag`, `pcm_flag`,
    /// `end_of_subset_one_bit`, §9.3.4.3.5).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Truncated`] if input overreads during renorm.
    pub fn decode_terminate(&mut self) -> DecodeResult<u8> {
        self.range = self.range.saturating_sub(2);
        if self.offset >= self.range {
            Ok(1)
        } else {
            self.renorm()?;
            Ok(0)
        }
    }

    /// Decodes a truncated unary binarization with context `ctx` up to `max`.
    ///
    /// # Errors
    ///
    /// Propagates [`DecodeError::Truncated`].
    pub fn decode_tu(&mut self, ctx: &mut CtxState, max: u32) -> DecodeResult<u32> {
        let mut val = 0_u32;
        while val < max && self.decode_bin(ctx)? != 0 {
            val += 1;
        }
        Ok(val)
    }

    /// Decodes a truncated unary bypass value up to `max`.
    ///
    /// # Errors
    ///
    /// Propagates [`DecodeError::Truncated`].
    pub fn decode_tu_bypass(&mut self, max: u32) -> DecodeResult<u32> {
        let mut val = 0_u32;
        while val < max && self.decode_bypass()? != 0 {
            val += 1;
        }
        Ok(val)
    }

    /// Aligns the raw bitstream cursor for `pcm_sample` (§9.3.4.3.5) and
    /// returns the byte-aligned slice starting right after `pcm_alignment_zero_bit`.
    ///
    /// Because `offset` prefetched `bits_prefetched` bits ahead of the exact
    /// arithmetic termination point, rewind by `bits_prefetched / 8` whole
    /// bytes before consuming raw PCM samples (and re-init afterwards).
    #[must_use]
    pub fn align_for_pcm(&self) -> usize {
        // Total bits pulled from `self.data` minus `self.bits_left` = bits
        // pulled into the arithmetic coder; 9 of those bits remain unconsumed
        // inside `offset` (actually wait: `pcm_flag == 1` just consumed the
        // termination range without shifting out the 9-bit lookahead).
        let pulled_bits = self
            .byte_pos
            .saturating_mul(8)
            .saturating_sub(usize::from(self.bits_left));
        let exact_bits = pulled_bits.saturating_sub(9);
        // Round up to the next byte boundary (pcm_alignment_zero_bit fills).
        exact_bits.div_ceil(8).min(self.data.len())
    }

    /// Restarts the arithmetic coder at byte offset `byte_offset` (used after
    /// `pcm_sample` data or at subset boundaries).
    ///
    /// # Errors
    ///
    /// Propagates [`Self::new`] errors.
    pub fn restart_at(&mut self, byte_offset: usize) -> DecodeResult<()> {
        let tail = self
            .data
            .get(byte_offset..)
            .ok_or(DecodeError::Truncated("CABAC restart past end"))?;
        *self = Self::new(tail)?;
        Ok(())
    }

    /// Returns the remaining raw bytes starting at `offset` (for callers that
    /// read fixed-width PCM samples directly from the aligned stream).
    #[must_use]
    pub fn raw_tail(&self, byte_offset: usize) -> &'a [u8] {
        self.data.get(byte_offset..).unwrap_or(&[])
    }

    fn renorm(&mut self) -> DecodeResult<()> {
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | self.next_bit()?;
        }
        Ok(())
    }

    fn next_bit(&mut self) -> DecodeResult<u32> {
        if self.bits_left == 0 {
            if let Some(&b) = self.data.get(self.byte_pos) {
                self.cur_byte = b;
                self.byte_pos += 1;
                self.bits_left = 8;
            } else {
                self.overread_bits += 1;
                if self.overread_bits > MAX_OVERREAD_BITS {
                    return Err(DecodeError::Truncated("CABAC bitstream truncated"));
                }
                return Ok(0);
            }
        }
        self.bits_left -= 1;
        Ok(u32::from((self.cur_byte >> self.bits_left) & 1))
    }
}

#[cfg(test)]
mod tests {
    use super::{CabacContexts, CabacDecoder, CtxState};
    use crate::dec::DecodeError;

    #[test]
    fn ctx_init_matches_spec_boundary_values() {
        // initValue = 153 -> slopeIdx=9 (m=0), offsetIdx=9 (n=56) -> pre=56 -> mps=0, state=7.
        let c = CtxState::init(153, 26);
        assert_eq!(c.val_mps(), 0);
        assert_eq!(c.state_idx(), 7);
        // initValue = 200 -> slopeIdx=12 (m=15), offsetIdx=8 (n=48).
        // qp=26 -> (15*26)>>4 + 48 = 24 + 48 = 72 -> mps=1, state=8.
        let c2 = CtxState::init(200, 26);
        assert_eq!(c2.val_mps(), 1);
        assert_eq!(c2.state_idx(), 8);
        // Extreme QP values clamp cleanly to pre_ctx_state in 1..=126.
        let lo = CtxState::init(0, 51);
        assert_eq!(lo.val_mps(), 0);
        assert_eq!(lo.state_idx(), 62);
        let hi = CtxState::init(255, 51);
        assert_eq!(hi.val_mps(), 1);
        assert_eq!(hi.state_idx(), 62);
    }

    #[test]
    fn init_rejects_empty_and_offset_ge_510() -> crate::dec::DecodeResult<()> {
        assert!(matches!(
            CabacDecoder::new(&[]),
            Err(DecodeError::Truncated(_))
        ));
        // 0xFF, 0x80 -> first 9 bits = 511 >= 510 -> Invalid.
        assert!(matches!(
            CabacDecoder::new(&[0xFF, 0x80]),
            Err(DecodeError::Invalid(_))
        ));
        // 0xFF, 0x00 -> first 9 bits = 510 >= 510 -> Invalid.
        assert!(matches!(
            CabacDecoder::new(&[0xFF, 0x00]),
            Err(DecodeError::Invalid(_))
        ));
        // 0xFE, 0x00 -> first 9 bits = 508 == range(510)-2 -> terminate returns 1!
        let mut dec = CabacDecoder::new(&[0xFE, 0x00])?;
        assert_eq!(dec.decode_terminate()?, 1);
        Ok(())
    }

    #[test]
    fn contexts_init_swap_p_and_b_cleanly() {
        // Use QP 32 where sao_type_idx (I=200, P=185, B=160) produce distinct states.
        let i_ctx = CabacContexts::init(0, 32);
        let p_ctx = CabacContexts::init(1, 32);
        let b_ctx = CabacContexts::init(2, 32);
        assert_eq!(i_ctx.models.len(), p_ctx.models.len());
        assert_eq!(p_ctx.models.len(), b_ctx.models.len());
        assert_ne!(i_ctx.models[1], p_ctx.models[1]);
        assert_ne!(p_ctx.models[1], b_ctx.models[1]);
    }
}
