//! Decoded-picture buffer, picture-order-count computation and reference
//! list construction (ITU-T H.264 §8.2.1, §8.4.1, Annex C).

use crate::DecodeError;

/// A stored picture (coded size, stride = coded width).
#[derive(Debug, Clone)]
pub(crate) struct Picture {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    /// Coded width in samples (macroblock aligned).
    pub coded_w: usize,
    pub coded_h: usize,
    pub stride: usize,
    pub stride_c: usize,
    pub poc: i32,
    pub frame_num: u32,
    pub is_ref: bool,
    pub is_long_term: bool,
    pub long_term_idx: u32,
    /// Non-reference: free after output.
    pub used_for_ref: bool,
    /// Stored motion fields for temporal direct derivation (4x4 grid).
    pub mv_l0: Vec<(i32, i32)>,
    pub mv_l1: Vec<(i32, i32)>,
    pub ref_l0: Vec<i8>,
    pub ref_l1: Vec<i8>,
    pub mb_is_intra: Vec<bool>,
    /// POCs of this picture's reference lists at decode time (for temporal
    /// direct mapping).
    pub ref_pocs_l0: Vec<i32>,
    pub ref_pocs_l1: Vec<i32>,
    /// Per-4x4-block reference POCs from each coding slice's own list
    /// (temporal-direct identity; see `MbState::ref0_pic`).
    pub ref_poc_blk_l0: Vec<i32>,
    pub ref_poc_blk_l1: Vec<i32>,
}

impl Picture {
    pub(crate) fn new(coded_w: usize, coded_h: usize) -> Result<Self, DecodeError> {
        let stride = coded_w;
        let stride_c = coded_w / 2;
        let y_len = coded_w
            .checked_mul(coded_h)
            .ok_or(DecodeError::Invalid("picture size"))?;
        let c_len = stride_c
            .checked_mul(coded_h / 2)
            .ok_or(DecodeError::Invalid("picture size"))?;
        let mut y = Vec::new();
        y.try_reserve_exact(y_len)
            .map_err(|_| DecodeError::Invalid("allocation"))?;
        y.resize(y_len, 0);
        let mut u = Vec::new();
        u.try_reserve_exact(c_len)
            .map_err(|_| DecodeError::Invalid("allocation"))?;
        u.resize(c_len, 128);
        let mut v = Vec::new();
        v.try_reserve_exact(c_len)
            .map_err(|_| DecodeError::Invalid("allocation"))?;
        v.resize(c_len, 128);
        Ok(Self {
            y,
            u,
            v,
            coded_w,
            coded_h,
            stride,
            stride_c,
            poc: 0,
            frame_num: 0,
            is_ref: false,
            is_long_term: false,
            long_term_idx: 0,
            used_for_ref: false,
            mv_l0: Vec::new(),
            mv_l1: Vec::new(),
            ref_l0: Vec::new(),
            ref_l1: Vec::new(),
            mb_is_intra: Vec::new(),
            ref_pocs_l0: Vec::new(),
            ref_pocs_l1: Vec::new(),
            ref_poc_blk_l0: Vec::new(),
            ref_poc_blk_l1: Vec::new(),
        })
    }

    pub(crate) fn luma(&self, x: usize, y: usize) -> u8 {
        let cx = x.min(self.coded_w.saturating_sub(1));
        let cy = y.min(self.coded_h.saturating_sub(1));
        self.y[cy * self.stride + cx]
    }

    pub(crate) fn chroma_u(&self, x: usize, y: usize) -> u8 {
        let cx = x.min(self.stride_c.saturating_sub(1));
        let cy = y.min((self.coded_h / 2).saturating_sub(1));
        self.u[cy * self.stride_c + cx]
    }

    pub(crate) fn chroma_v(&self, x: usize, y: usize) -> u8 {
        let cx = x.min(self.stride_c.saturating_sub(1));
        let cy = y.min((self.coded_h / 2).saturating_sub(1));
        self.v[cy * self.stride_c + cx]
    }
}

/// POC state across pictures (spec §8.2.1.1/8.2.1.2).
#[cfg(feature = "decoder")]
#[derive(Debug, Clone, Default)]
#[allow(
    clippy::struct_field_names,
    reason = "field names follow the spec prevPicOrderCnt* variables"
)]
pub(crate) struct PocState {
    pub prev_poc_lsb: i32,
    pub prev_poc_msb: i32,
    pub prev_frame_num: u32,
    pub prev_frame_num_offset: u32,
    pub prev_poc: i32,
}

#[cfg(feature = "decoder")]
impl PocState {
    /// Reset at IDR.
    pub(crate) fn reset_idr(&mut self) {
        self.prev_poc_lsb = 0;
        self.prev_poc_msb = 0;
        self.prev_frame_num = 0;
        self.prev_frame_num_offset = 0;
        self.prev_poc = 0;
    }

    /// POC type 0. `prev_poc_lsb/msb` advance only for reference pictures
    /// (spec §8.2.1.1); the POC value itself is computed for every picture.
    pub(crate) fn poc_type0(&mut self, lsb: u32, max_lsb: i32, is_ref: bool) -> i32 {
        let lsb = i32::try_from(lsb).unwrap_or(i32::MAX);
        let mut msb = self.prev_poc_msb;
        if lsb < self.prev_poc_lsb && (self.prev_poc_lsb - lsb) >= max_lsb / 2 {
            msb = self.prev_poc_msb.saturating_add(max_lsb);
        } else if lsb > self.prev_poc_lsb && (lsb - self.prev_poc_lsb) > max_lsb / 2 {
            msb = self.prev_poc_msb.saturating_sub(max_lsb);
        }
        if is_ref {
            self.prev_poc_lsb = lsb;
            self.prev_poc_msb = msb;
        }
        let poc = msb.saturating_add(lsb);
        self.prev_poc = poc;
        poc
    }

    /// POC type 1, frame pictures (spec §8.2.1.2). `delta0` is the
    /// signalled `delta_pic_order_cnt[0]`.
    #[allow(
        clippy::too_many_arguments,
        reason = "spec decoding-process inputs are passed explicitly (picture/state/context/coordinate arguments mirror the H.264 process variables)"
    )]
    pub(crate) fn poc_type1(
        &mut self,
        frame_num: u32,
        max_frame_num: u32,
        delta_always_zero: bool,
        offset_non_ref: i32,
        cycle: &[i32],
        delta0: i32,
        is_ref: bool,
    ) -> i32 {
        let frame_num_offset = if frame_num < self.prev_frame_num {
            self.prev_frame_num_offset.saturating_add(max_frame_num)
        } else {
            self.prev_frame_num_offset
        };
        // AbsFrameNum (spec §8.2.1.2): zero for an empty cycle, else
        // FrameNumOffset + frame_num, decremented for non-reference
        // pictures when positive. ExpectedPOC splits (AbsFrameNum − 1)
        // by the cycle length: full cycles × cycle sum plus the
        // inclusive prefix through the remainder — i.e. the cumulative
        // cycle steps. Accumulated in i64 against overflow.
        let abs_raw = i64::from(frame_num_offset).saturating_add(i64::from(frame_num));
        let abs_frame_num = if cycle.is_empty() {
            0
        } else if !is_ref && abs_raw > 0 {
            abs_raw - 1
        } else {
            abs_raw
        };
        let expected_poc: i64 = if abs_frame_num == 0 {
            0
        } else {
            let n = i64::try_from(cycle.len()).unwrap_or(1).max(1);
            let cycle_sum: i64 = cycle.iter().map(|&v| i64::from(v)).sum();
            let q = (abs_frame_num - 1) / n;
            let r = usize::try_from((abs_frame_num - 1) % n).unwrap_or(0);
            let prefix: i64 = cycle.iter().take(r + 1).map(|&v| i64::from(v)).sum();
            q.saturating_mul(cycle_sum).saturating_add(prefix)
        };
        // delta_pic_order_always_zero_flag only suppresses the signalled
        // delta; offset_for_non_ref_pic applies to every non-reference
        // picture regardless.
        let poc_i64 = expected_poc
            .saturating_add(if is_ref { 0 } else { i64::from(offset_non_ref) })
            .saturating_add(if delta_always_zero {
                0
            } else {
                i64::from(delta0)
            });
        let poc = i32::try_from(poc_i64).unwrap_or(if poc_i64 < 0 { i32::MIN } else { i32::MAX });
        self.prev_frame_num = frame_num;
        self.prev_poc = poc;
        self.prev_frame_num_offset = frame_num_offset;
        poc
    }

    /// POC type 2 (spec §8.2.1.4 equivalent form: POC = 2 x extended
    /// frame number, extended with wrap-aware deltas in decode order).
    pub(crate) fn poc_type2(&mut self, frame_num: u32, max_frame_num: u32, is_idr: bool) -> i32 {
        if is_idr {
            self.reset_idr();
            self.prev_frame_num = frame_num;
            self.prev_poc = 0;
            return 0;
        }
        let max = i64::from(max_frame_num.max(1));
        let mut delta = i64::from(frame_num) - i64::from(self.prev_frame_num);
        delta = delta.rem_euclid(max);
        if delta > max / 2 {
            delta -= max;
        }
        let ext = i64::from(self.prev_poc) / 2 + delta;
        let poc = i32::try_from(2 * ext).unwrap_or(i32::MAX);
        self.prev_frame_num = frame_num;
        self.prev_poc = poc;
        poc
    }
}

/// Reference-picture list entry: index into the DPB-independent snapshot.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RefEntry {
    pub dpb_index: usize,
    pub poc: i32,
    pub frame_num: u32,
    pub is_long_term: bool,
    pub long_term_idx: u32,
}

/// Build default reference lists (spec §8.4.1.1/8.4.1.2) before any
/// explicit modification. `dpb` holds pictures with their metadata.
pub(crate) fn default_ref_lists(
    dpb: &[Picture],
    cur_poc: i32,
    cur_frame_num: u32,
    max_frame_num: u32,
    slice_is_b: bool,
) -> (Vec<RefEntry>, Vec<RefEntry>) {
    let refs: Vec<RefEntry> = dpb
        .iter()
        .enumerate()
        .filter(|(_, p)| p.used_for_ref)
        .map(|(i, p)| RefEntry {
            dpb_index: i,
            poc: p.poc,
            frame_num: p.frame_num,
            is_long_term: p.is_long_term,
            long_term_idx: p.long_term_idx,
        })
        .collect();
    let short: Vec<RefEntry> = refs.iter().copied().filter(|r| !r.is_long_term).collect();
    let mut long: Vec<RefEntry> = refs.iter().copied().filter(|r| r.is_long_term).collect();
    long.sort_by_key(|r| r.long_term_idx);

    let mut l0: Vec<RefEntry> = Vec::new();
    let mut l1: Vec<RefEntry> = Vec::new();
    if slice_is_b {
        // B (spec §8.4.1.1): short-term ordered by POC relative to the
        // current picture — List0 leads with nearer past, List1 with
        // nearer future — then long-term by LongTermFrameIdx ascending.
        // Frame_num order differs from POC order under B-pyramid and
        // must not be used here.
        let mut less: Vec<RefEntry> = short.iter().copied().filter(|r| r.poc < cur_poc).collect();
        less.sort_by_key(|r| std::cmp::Reverse(r.poc));
        let mut greater: Vec<RefEntry> =
            short.iter().copied().filter(|r| r.poc > cur_poc).collect();
        greater.sort_by_key(|r| r.poc);
        l0.extend(less.iter().copied());
        l0.extend(greater.iter().copied());
        l0.extend(long.iter().copied());
        l1.extend(greater.iter().copied());
        l1.extend(less.iter().copied());
        l1.extend(long.iter().copied());
        // When all short-term refs lie on one side, both lists coincide;
        // List1 then swaps its first two entries (checked on the full
        // lists, before modification/truncation by the caller).
        if (less.is_empty() || greater.is_empty()) && l1.len() >= 2 {
            l1.swap(0, 1);
        }
    } else {
        // P/SI/SP, I: short-term by PicNum descending (wrapped against
        // the current frame_num), then long-term ascending.
        let pic_num = |fnum: u32| -> i64 {
            let f = i64::from(fnum);
            let curr = i64::from(cur_frame_num);
            let max = i64::from(max_frame_num.max(1));
            if f > curr { f - max } else { f }
        };
        let mut s = short;
        s.sort_by_key(|r| std::cmp::Reverse(pic_num(r.frame_num)));
        l0.extend(s);
        l0.extend(long);
    }
    (l0, l1)
}

#[cfg(all(test, feature = "decoder"))]
mod tests {
    use super::PocState;

    #[test]
    fn poc_type1_cycle_prefix_sums() {
        // Cycle [2,4]: reference frame_nums 1..=5 → 2,6,8,12,14.
        let mut st = PocState::default();
        let cycle = [2, 4];
        for (fn_, want) in [(1, 2), (2, 6), (3, 8), (4, 12), (5, 14)] {
            assert_eq!(st.poc_type1(fn_, 256, false, 0, &cycle, 0, true), want);
        }
    }

    #[test]
    fn poc_type1_nonref_decrement_and_offset() {
        // Refs fn1,2 then non-ref fn3 (offset −1, delta 0, cycle [2,4]) → 5.
        let mut st = PocState::default();
        let cycle = [2, 4];
        assert_eq!(st.poc_type1(1, 256, false, -1, &cycle, 0, true), 2);
        assert_eq!(st.poc_type1(2, 256, false, -1, &cycle, 0, true), 6);
        assert_eq!(st.poc_type1(3, 256, false, -1, &cycle, 0, false), 5);
        // delta_always_zero suppresses only the signalled delta.
        let mut st2 = PocState::default();
        assert_eq!(st2.poc_type1(3, 256, true, -1, &cycle, 99, false), 5);
    }

    #[test]
    fn poc_type1_empty_cycle() {
        // Empty cycle: AbsFrameNum = 0, POC = delta (or offset for non-ref).
        let mut st = PocState::default();
        assert_eq!(st.poc_type1(1, 256, false, -1, &[], 4, true), 4);
        assert_eq!(st.poc_type1(2, 256, false, -1, &[], 6, false), 5);
    }
}
