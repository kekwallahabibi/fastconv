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
}

impl Picture {
    pub(crate) fn new(coded_w: usize, coded_h: usize) -> Result<Self, DecodeError> {
        let stride = coded_w;
        let stride_c = coded_w / 2;
        let y_len = coded_w.checked_mul(coded_h).ok_or(DecodeError::Invalid("picture size"))?;
        let c_len = stride_c.checked_mul(coded_h / 2).ok_or(DecodeError::Invalid("picture size"))?;
        let mut y = Vec::new();
        y.try_reserve_exact(y_len).map_err(|_| DecodeError::Invalid("allocation"))?;
        y.resize(y_len, 0);
        let mut u = Vec::new();
        u.try_reserve_exact(c_len).map_err(|_| DecodeError::Invalid("allocation"))?;
        u.resize(c_len, 128);
        let mut v = Vec::new();
        v.try_reserve_exact(c_len).map_err(|_| DecodeError::Invalid("allocation"))?;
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
#[derive(Debug, Clone, Default)]
pub(crate) struct PocState {
    pub prev_poc_lsb: i32,
    pub prev_poc_msb: i32,
    pub prev_frame_num: u32,
    pub prev_frame_num_offset: u32,
    pub prev_poc: i32,
}

impl PocState {
    /// Reset at IDR.
    pub(crate) fn reset_idr(&mut self) {
        self.prev_poc_lsb = 0;
        self.prev_poc_msb = 0;
        self.prev_frame_num = 0;
        self.prev_frame_num_offset = 0;
        self.prev_poc = 0;
    }

    /// POC type 0.
    pub(crate) fn poc_type0(&mut self, lsb: u32, max_lsb: i32) -> i32 {
        let lsb = i32::try_from(lsb).unwrap_or(i32::MAX);
        let mut msb = self.prev_poc_msb;
        if lsb < self.prev_poc_lsb && (self.prev_poc_lsb - lsb) >= max_lsb / 2 {
            msb = self.prev_poc_msb.saturating_add(max_lsb);
        } else if lsb > self.prev_poc_lsb && (lsb - self.prev_poc_lsb) > max_lsb / 2 {
            msb = self.prev_poc_msb.saturating_sub(max_lsb);
        }
        self.prev_poc_lsb = lsb;
        self.prev_poc_msb = msb;
        let poc = msb.saturating_add(lsb);
        self.prev_poc = poc;
        poc
    }

    /// POC type 1, frame pictures (spec §8.2.1.2). `delta0` is the
    /// signalled `delta_pic_order_cnt[0]`.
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
        let expected_delta: i32 = if cycle.is_empty() {
            0
        } else {
            let n = (self.prev_frame_num_offset % u32::try_from(cycle.len()).unwrap_or(1)) as usize;
            cycle.iter().take(n).sum()
        };
        let expected_poc = if self.prev_frame_num == 0 && self.prev_frame_num_offset == 0 {
            0
        } else {
            2_i32.saturating_mul(
                i32::try_from(self.prev_frame_num_offset).unwrap_or(i32::MAX)
                    .saturating_add(i32::try_from(self.prev_frame_num).unwrap_or(i32::MAX)),
            )
            .saturating_sub(2)
            .saturating_sub(expected_delta)
        };
        let poc = if delta_always_zero {
            0
        } else if !is_ref && cycle.is_empty() {
            expected_poc.saturating_add(offset_non_ref)
        } else {
            expected_poc.saturating_add(delta0)
        };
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
}

/// Build default reference lists (spec §8.4.1.1/8.4.1.2) before any
/// explicit modification. `dpb` holds pictures with their metadata.
pub(crate) fn default_ref_lists(
    dpb: &[Picture],
    cur_poc: i32,
    slice_is_b: bool,
) -> (Vec<RefEntry>, Vec<RefEntry>) {
    let mut refs: Vec<RefEntry> = dpb
        .iter()
        .enumerate()
        .filter(|(_, p)| p.used_for_ref)
        .map(|(i, p)| RefEntry {
            dpb_index: i,
            poc: p.poc,
            frame_num: p.frame_num,
            is_long_term: p.is_long_term,
        })
        .collect();
    let short: Vec<RefEntry> = refs.iter().copied().filter(|r| !r.is_long_term).collect();
    let long: Vec<RefEntry> = refs.iter().copied().filter(|r| r.is_long_term).collect();
    let _ = &mut refs;

    let mut l0: Vec<RefEntry> = Vec::new();
    let mut l1: Vec<RefEntry> = Vec::new();
    if !slice_is_b {
        // P/SI/SP, I: short-term by frame_num descending, then long-term
        // by POC descending.
        let mut s = short;
        s.sort_by_key(|r| std::cmp::Reverse(r.frame_num));
        l0.extend(s);
        let mut l = long;
        l.sort_by_key(|r| std::cmp::Reverse(r.poc));
        l0.extend(l);
    } else {
        // B: list0 prefers past, list1 prefers future.
        let mut past0: Vec<RefEntry> = short.iter().copied().filter(|r| r.poc < cur_poc).collect();
        past0.sort_by_key(|r| std::cmp::Reverse(r.frame_num));
        let mut fut0: Vec<RefEntry> = short.iter().copied().filter(|r| r.poc > cur_poc).collect();
        fut0.sort_by_key(|r| r.frame_num);
        let mut fut1: Vec<RefEntry> = short.iter().copied().filter(|r| r.poc > cur_poc).collect();
        fut1.sort_by_key(|r| r.frame_num);
        let mut past1: Vec<RefEntry> = short.iter().copied().filter(|r| r.poc < cur_poc).collect();
        past1.sort_by_key(|r| std::cmp::Reverse(r.frame_num));
        l0.extend(past0);
        l0.extend(fut0);
        let mut ll0 = long;
        ll0.sort_by_key(|r| std::cmp::Reverse(r.poc));
        l0.extend(ll0.iter().copied().filter(|r| r.poc < cur_poc));
        l0.extend(ll0.iter().copied().filter(|r| r.poc >= cur_poc));
        l1.extend(fut1);
        l1.extend(past1);
        l1.extend(ll0.iter().copied().filter(|r| r.poc > cur_poc));
        l1.extend(ll0.iter().copied().filter(|r| r.poc <= cur_poc));
    }
    (l0, l1)
}

/// Errors for reference-list construction.
pub(crate) type RefResult<T> = Result<T, DecodeError>;
