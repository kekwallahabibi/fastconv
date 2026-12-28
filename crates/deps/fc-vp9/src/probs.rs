//! Probability tables, per-frame-context storage, and the backward
//! adaptation process (spec §8.3–§8.4). All probabilities are P(bit==0)*256
//! in 1..=255; coefficient probabilities are stored flat as
//! `[txSz][plane>0][is_inter][band][prev_ctx][node]`.

use crate::consts::{COEF_COUNT_SAT, COUNT_SAT, CoefProbs, MAX_UPDATE_FACTOR};
use crate::tables::{
    DEFAULT_COEF_PROBS, DEFAULT_COMP_MODE_PROB, DEFAULT_COMP_REF_PROB, DEFAULT_INTER_MODE_PROBS,
    DEFAULT_INTERP_FILTER_PROBS, DEFAULT_IS_INTER_PROB, DEFAULT_MV_BITS_PROB,
    DEFAULT_MV_CLASS_PROBS, DEFAULT_MV_CLASS0_BIT_PROB, DEFAULT_MV_CLASS0_FR_PROBS,
    DEFAULT_MV_CLASS0_HP_PROB, DEFAULT_MV_FR_PROBS, DEFAULT_MV_HP_PROB, DEFAULT_MV_JOINT_PROBS,
    DEFAULT_MV_SIGN_PROB, DEFAULT_PARTITION_PROBS, DEFAULT_SINGLE_REF_PROB, DEFAULT_SKIP_PROB,
    DEFAULT_TX_PROBS, DEFAULT_UV_MODE_PROBS, DEFAULT_Y_MODE_PROBS, KF_PARTITION_PROBS,
    KF_UV_MODE_PROBS, KF_Y_MODE_PROBS,
};

// Dimension constants (spec §3 constants table).
pub(crate) const TX_SIZE_CONTEXTS: usize = 2;
pub(crate) const INTERP_FILTER_CONTEXTS: usize = 4;
pub(crate) const SKIP_CONTEXTS: usize = 3;
pub(crate) const IS_INTER_CONTEXTS: usize = 4;
pub(crate) const REF_CONTEXTS: usize = 5;
pub(crate) const COMP_MODE_CONTEXTS: usize = 5;
pub(crate) const PARTITION_CONTEXTS: usize = 16;
pub(crate) const BLOCK_SIZE_GROUPS: usize = 4;
pub(crate) const INTRA_MODES: usize = 10;
pub(crate) const INTER_MODES: usize = 4;
pub(crate) const INTER_MODE_CONTEXTS: usize = 7;
pub(crate) const PARTITION_TYPES: usize = 4;
pub(crate) const MV_CLASSES: usize = 11;
pub(crate) const CLASS0_SIZE: usize = 2;
pub(crate) const MV_OFFSET_BITS: usize = 10;
pub(crate) const MV_FR_SIZE: usize = 4;
pub(crate) const SWITCHABLE_FILTERS: usize = 3;
pub(crate) const FRAME_CONTEXTS: usize = 4;
pub(crate) const COEF_BANDS: usize = 6;
pub(crate) const PREV_COEF_CONTEXTS: usize = 6;
pub(crate) const UNCONSTRAINED_NODES: usize = 3;

/// One saved frame-context probability set: everything except tx/skip probs
/// (`main`) and tx/skip probs (`tx_skip`), mirroring `load_probs/load_probs2`.
/// Token-count table shape mirroring [`CoefProbs`] with `u32` counters.
type CoefTokenCounts =
    [[[[[[u32; UNCONSTRAINED_NODES]; PREV_COEF_CONTEXTS]; COEF_BANDS]; 2]; 2]; 4];
/// "More coefficients" count table shape mirroring [`CoefProbs`].
type CoefMoreCounts = [[[[[[u32; 2]; PREV_COEF_CONTEXTS]; COEF_BANDS]; 2]; 2]; 4];

#[derive(Debug, Clone)]
pub(crate) struct ProbGroup {
    pub(crate) kf_y_mode: [[[u8; 9]; 10]; 10],
    pub(crate) kf_uv_mode: [[u8; 9]; 10],
    pub(crate) kf_partition: [[u8; 3]; 16],
    pub(crate) y_mode: [[u8; 9]; 4],
    pub(crate) uv_mode: [[u8; 9]; 10],
    pub(crate) partition: [[u8; 3]; 16],
    pub(crate) is_inter: [u8; 4],
    pub(crate) comp_mode: [u8; 5],
    pub(crate) comp_ref: [u8; 5],
    pub(crate) single_ref: [[u8; 2]; 5],
    pub(crate) inter_mode: [[u8; 3]; 7],
    pub(crate) interp_filter: [[u8; 2]; 4],
    pub(crate) mv_joint: [u8; 3],
    pub(crate) mv_sign: [u8; 2],
    pub(crate) mv_class: [[u8; 10]; 2],
    pub(crate) mv_class0_bit: [u8; 2],
    pub(crate) mv_bits: [[u8; 10]; 2],
    pub(crate) mv_class0_fr: [[[u8; 3]; 2]; 2],
    pub(crate) mv_class0_hp: [u8; 2],
    pub(crate) mv_fr: [[u8; 3]; 2],
    pub(crate) mv_hp: [u8; 2],
    pub(crate) coef: CoefProbs,
}

impl ProbGroup {
    pub(crate) fn defaults() -> Self {
        Self {
            kf_y_mode: KF_Y_MODE_PROBS,
            kf_uv_mode: KF_UV_MODE_PROBS,
            kf_partition: KF_PARTITION_PROBS,
            y_mode: DEFAULT_Y_MODE_PROBS,
            uv_mode: DEFAULT_UV_MODE_PROBS,
            partition: DEFAULT_PARTITION_PROBS,
            is_inter: DEFAULT_IS_INTER_PROB,
            comp_mode: DEFAULT_COMP_MODE_PROB,
            comp_ref: DEFAULT_COMP_REF_PROB,
            single_ref: DEFAULT_SINGLE_REF_PROB,
            inter_mode: DEFAULT_INTER_MODE_PROBS,
            interp_filter: DEFAULT_INTERP_FILTER_PROBS,
            mv_joint: DEFAULT_MV_JOINT_PROBS,
            mv_sign: DEFAULT_MV_SIGN_PROB,
            mv_class: DEFAULT_MV_CLASS_PROBS,
            mv_class0_bit: DEFAULT_MV_CLASS0_BIT_PROB,
            mv_bits: DEFAULT_MV_BITS_PROB,
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_PROBS,
            mv_class0_hp: DEFAULT_MV_CLASS0_HP_PROB,
            mv_fr: DEFAULT_MV_FR_PROBS,
            mv_hp: DEFAULT_MV_HP_PROB,
            coef: coef_from_flat(&DEFAULT_COEF_PROBS),
        }
    }
}

/// `tx_probs`[txSz][ctx][node] plus `skip_prob`: saved/loaded separately.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TxSkipProbs {
    pub(crate) tx: [[[u8; 3]; 2]; 4],
    pub(crate) skip: [u8; 3],
}

impl TxSkipProbs {
    pub(crate) fn defaults() -> Self {
        Self {
            tx: DEFAULT_TX_PROBS,
            skip: DEFAULT_SKIP_PROB,
        }
    }
}

#[must_use]
fn coef_from_flat(flat: &CoefProbs) -> CoefProbs {
    *flat
}

/// Full probability state including the four saved frame contexts.
#[derive(Debug, Clone)]
pub(crate) struct ProbTables {
    pub(crate) main: ProbGroup,
    pub(crate) tx_skip: TxSkipProbs,
    saved_main: [ProbGroup; 4],
    saved_tx_skip: [TxSkipProbs; 4],
    pub(crate) saved_init: [bool; 4],
}

impl Default for ProbTables {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbTables {
    pub(crate) fn new() -> Self {
        let group = ProbGroup::defaults();
        let tx_skip = TxSkipProbs::defaults();
        Self {
            main: group.clone(),
            tx_skip,
            saved_main: [group.clone(), group.clone(), group.clone(), group],
            saved_tx_skip: [tx_skip; 4],
            saved_init: [true; 4],
        }
    }

    /// `setup_past_independence`: reset everything to defaults.
    pub(crate) fn reset_defaults(&mut self) {
        self.main = ProbGroup::defaults();
        self.tx_skip = TxSkipProbs::defaults();
        for i in 0..FRAME_CONTEXTS {
            self.saved_main[i] = self.main.clone();
            self.saved_tx_skip[i] = self.tx_skip;
            self.saved_init[i] = true;
        }
    }

    /// `load_probs(ctx)`: reload main group from saved context.
    pub(crate) fn load_probs(&mut self, ctx: usize) {
        if let Some(g) = self.saved_main.get(ctx) {
            self.main.clone_from(g);
        }
    }

    /// `load_probs2(ctx)`: reload tx/skip group from saved context.
    pub(crate) fn load_probs2(&mut self, ctx: usize) {
        if let Some(g) = self.saved_tx_skip.get(ctx) {
            self.tx_skip = *g;
        }
    }

    /// `save_probs(ctx)`: save both groups.
    pub(crate) fn save_probs(&mut self, ctx: usize) {
        if let (Some(m), Some(t)) = (
            self.saved_main.get_mut(ctx),
            self.saved_tx_skip.get_mut(ctx),
        ) {
            m.clone_from(&self.main);
            *t = self.tx_skip;
            if let Some(init) = self.saved_init.get_mut(ctx) {
                *init = true;
            }
        }
    }
}

/// Per-frame symbol counts feeding backward adaptation (spec §8.3).
#[derive(Debug, Clone, Default)]
pub(crate) struct Counts {
    pub(crate) intra_mode: [[u32; INTRA_MODES]; BLOCK_SIZE_GROUPS],
    pub(crate) uv_mode: [[u32; INTRA_MODES]; INTRA_MODES],
    pub(crate) partition: [[u32; PARTITION_TYPES]; PARTITION_CONTEXTS],
    pub(crate) interp_filter: [[u32; SWITCHABLE_FILTERS]; INTERP_FILTER_CONTEXTS],
    pub(crate) inter_mode: [[u32; INTER_MODES]; INTER_MODE_CONTEXTS],
    pub(crate) tx_size: [[[u32; 4]; TX_SIZE_CONTEXTS]; 4],
    pub(crate) is_inter: [[u32; 2]; IS_INTER_CONTEXTS],
    pub(crate) comp_mode: [[u32; 2]; COMP_MODE_CONTEXTS],
    pub(crate) single_ref: [[[u32; 2]; 2]; REF_CONTEXTS],
    pub(crate) comp_ref: [[u32; 2]; REF_CONTEXTS],
    pub(crate) skip: [[u32; 2]; SKIP_CONTEXTS],
    pub(crate) mv_joint: [u32; 4],
    pub(crate) mv_sign: [[u32; 2]; 2],
    pub(crate) mv_class: [[u32; MV_CLASSES]; 2],
    pub(crate) mv_class0_bit: [[u32; CLASS0_SIZE]; 2],
    pub(crate) mv_class0_fr: [[[u32; MV_FR_SIZE]; CLASS0_SIZE]; 2],
    pub(crate) mv_class0_hp: [[u32; 2]; 2],
    pub(crate) mv_bits: [[[u32; 2]; MV_OFFSET_BITS]; 2],
    pub(crate) mv_fr: [[u32; MV_FR_SIZE]; 2],
    pub(crate) mv_hp: [[u32; 2]; 2],
    pub(crate) token: CoefTokenCounts,
    pub(crate) more_coefs: CoefMoreCounts,
}

fn round2(value: i32, shift: u32) -> i32 {
    // Spec Round2(v, n) = (v + (1 << (n-1))) >> n for n >= 1 (arithmetic).
    if shift == 0 {
        value
    } else {
        (value + (1 << (shift - 1))) >> shift
    }
}

fn clip3(min: i32, max: i32, v: i32) -> i32 {
    v.clamp(min, max)
}

/// `merge_prob` process (spec §8.4.1).
fn merge_prob(pre_prob: u8, ct0: u32, ct1: u32, count_sat: i32, max_factor: i32) -> u8 {
    let den = i64::from(ct0) + i64::from(ct1);
    let prob = if den == 0 {
        128
    } else {
        clip3(
            1,
            255,
            i32::try_from((i64::from(ct0) * 256 + (den >> 1)) / den).unwrap_or(255),
        )
    };
    let count = i32::try_from(den).unwrap_or(i32::MAX).min(count_sat);
    let factor = max_factor * count / count_sat;
    let out = round2(i32::from(pre_prob) * (256 - factor) + prob * factor, 8);
    u8::try_from(out.clamp(1, 255)).unwrap_or(255)
}

/// `merge_probs` process (spec §8.4.2): recursive tree walk updating probs[].
fn merge_probs(
    tree: &[i32],
    i: usize,
    probs: &mut [u8],
    counts: &[u32],
    count_sat: i32,
    max_factor: i32,
) -> u32 {
    let s = tree.get(i).copied().unwrap_or(0);
    let left = if s <= 0 {
        counts
            .get(usize::try_from(-s).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
    } else {
        merge_probs(
            tree,
            usize::try_from(s).unwrap_or(0),
            probs,
            counts,
            count_sat,
            max_factor,
        )
    };
    let r = tree.get(i + 1).copied().unwrap_or(0);
    let right = if r <= 0 {
        counts
            .get(usize::try_from(-r).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or(0)
    } else {
        merge_probs(
            tree,
            usize::try_from(r).unwrap_or(0),
            probs,
            counts,
            count_sat,
            max_factor,
        )
    };
    if let Some(slot) = probs.get_mut(i >> 1) {
        *slot = merge_prob(*slot, left, right, count_sat, max_factor);
    }
    left + right
}

fn adapt_prob(prob: u8, counts: [u32; 2]) -> u8 {
    merge_prob(prob, counts[0], counts[1], COUNT_SAT, MAX_UPDATE_FACTOR)
}

const INTERP_FILTER_TREE: [i32; 4] = [0, 2, -1, -2];
const INTER_MODE_TREE_ADAPT: [i32; 6] = [-2, 2, 0, 4, -1, -3];
const INTRA_MODE_TREE_ADAPT: [i32; 18] = [
    0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7,
];
const PARTITION_TREE_ADAPT: [i32; 6] = [0, 2, -1, 4, -2, -3];
const MV_JOINT_TREE_ADAPT: [i32; 6] = [0, 2, -1, 4, -2, -3];
const MV_CLASS_TREE_ADAPT: [i32; 20] = [
    0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10,
];
const MV_FR_TREE_ADAPT: [i32; 6] = [0, 2, -1, 4, -2, -3];
const SMALL_TOKEN_TREE_ADAPT: [i32; 6] = [0, 0, 0, 4, -1, -2];
const BINARY_TREE_ADAPT: [i32; 2] = [0, -1];
const TX_SIZE_8_TREE_ADAPT: [i32; 2] = [0, -1];
const TX_SIZE_16_TREE_ADAPT: [i32; 4] = [0, 2, -1, -2];
const TX_SIZE_32_TREE_ADAPT: [i32; 6] = [0, 2, -1, 4, -2, -3];

impl ProbTables {
    /// `adapt_coef_probs` (spec §8.4.3). `frame_is_intra` / `last_was_key`
    /// select the update factor.
    pub(crate) fn adapt_coef_probs(
        &mut self,
        counts: &Counts,
        frame_is_intra: bool,
        last_was_key: bool,
    ) {
        let update_factor = if frame_is_intra {
            112
        } else if last_was_key {
            128
        } else {
            112
        };
        for t in 0..4 {
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..6 {
                        let max_l = if k == 0 { 3 } else { 6 };
                        for l in 0..max_l {
                            let token_counts: [u32; 3] = counts.token[t][i][j][k][l];
                            let more_counts: [u32; 2] = counts.more_coefs[t][i][j][k][l];
                            if let Some(probs) = self
                                .main
                                .coef
                                .get_mut(t)
                                .and_then(|a| a.get_mut(i))
                                .and_then(|a| a.get_mut(j))
                                .and_then(|a| a.get_mut(k))
                                .and_then(|a| a.get_mut(l))
                            {
                                merge_probs(
                                    &SMALL_TOKEN_TREE_ADAPT,
                                    2,
                                    probs,
                                    &token_counts,
                                    COEF_COUNT_SAT,
                                    update_factor,
                                );
                                merge_probs(
                                    &BINARY_TREE_ADAPT,
                                    0,
                                    probs,
                                    &more_counts,
                                    COEF_COUNT_SAT,
                                    update_factor,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// `adapt_noncoef_probs` (spec §8.4.4).
    // Spec §8.4.4 adaptation walks every table in spec order; splitting
    // would obscure the normative sequence.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn adapt_noncoef_probs(
        &mut self,
        counts: &Counts,
        interpolation_switchable: bool,
        tx_mode_select: bool,
        allow_high_precision_mv: bool,
    ) {
        for i in 0..IS_INTER_CONTEXTS {
            self.main.is_inter[i] = adapt_prob(self.main.is_inter[i], counts.is_inter[i]);
        }
        for i in 0..COMP_MODE_CONTEXTS {
            self.main.comp_mode[i] = adapt_prob(self.main.comp_mode[i], counts.comp_mode[i]);
        }
        for i in 0..REF_CONTEXTS {
            self.main.comp_ref[i] = adapt_prob(self.main.comp_ref[i], counts.comp_ref[i]);
        }
        for i in 0..REF_CONTEXTS {
            for j in 0..2 {
                self.main.single_ref[i][j] =
                    adapt_prob(self.main.single_ref[i][j], counts.single_ref[i][j]);
            }
        }
        for i in 0..INTER_MODE_CONTEXTS {
            let c = counts.inter_mode[i];
            merge_probs(
                &INTER_MODE_TREE_ADAPT,
                0,
                &mut self.main.inter_mode[i],
                &c,
                COUNT_SAT,
                MAX_UPDATE_FACTOR,
            );
        }
        for i in 0..BLOCK_SIZE_GROUPS {
            let c = counts.intra_mode[i];
            merge_probs(
                &INTRA_MODE_TREE_ADAPT,
                0,
                &mut self.main.y_mode[i],
                &c,
                COUNT_SAT,
                MAX_UPDATE_FACTOR,
            );
        }
        for i in 0..INTRA_MODES {
            let c = counts.uv_mode[i];
            merge_probs(
                &INTRA_MODE_TREE_ADAPT,
                0,
                &mut self.main.uv_mode[i],
                &c,
                COUNT_SAT,
                MAX_UPDATE_FACTOR,
            );
        }
        for i in 0..PARTITION_CONTEXTS {
            let c = counts.partition[i];
            merge_probs(
                &PARTITION_TREE_ADAPT,
                0,
                &mut self.main.partition[i],
                &c,
                COUNT_SAT,
                MAX_UPDATE_FACTOR,
            );
        }
        for i in 0..SKIP_CONTEXTS {
            self.tx_skip.skip[i] = adapt_prob(self.tx_skip.skip[i], counts.skip[i]);
        }
        if interpolation_switchable {
            for i in 0..INTERP_FILTER_CONTEXTS {
                let c = counts.interp_filter[i];
                merge_probs(
                    &INTERP_FILTER_TREE,
                    0,
                    &mut self.main.interp_filter[i],
                    &c,
                    COUNT_SAT,
                    MAX_UPDATE_FACTOR,
                );
            }
        }
        if tx_mode_select {
            for i in 0..TX_SIZE_CONTEXTS {
                let c8 = counts.tx_size[1][i];
                merge_probs(
                    &TX_SIZE_8_TREE_ADAPT,
                    0,
                    &mut self.tx_skip.tx[1][i],
                    &c8,
                    COUNT_SAT,
                    MAX_UPDATE_FACTOR,
                );
                let c16 = counts.tx_size[2][i];
                merge_probs(
                    &TX_SIZE_16_TREE_ADAPT,
                    0,
                    &mut self.tx_skip.tx[2][i],
                    &c16,
                    COUNT_SAT,
                    MAX_UPDATE_FACTOR,
                );
                let c32 = counts.tx_size[3][i];
                merge_probs(
                    &TX_SIZE_32_TREE_ADAPT,
                    0,
                    &mut self.tx_skip.tx[3][i],
                    &c32,
                    COUNT_SAT,
                    MAX_UPDATE_FACTOR,
                );
            }
        }
        {
            let c = counts.mv_joint;
            merge_probs(
                &MV_JOINT_TREE_ADAPT,
                0,
                &mut self.main.mv_joint,
                &c,
                COUNT_SAT,
                MAX_UPDATE_FACTOR,
            );
        }
        for i in 0..2 {
            self.main.mv_sign[i] = adapt_prob(self.main.mv_sign[i], counts.mv_sign[i]);
            let cc = counts.mv_class[i];
            merge_probs(
                &MV_CLASS_TREE_ADAPT,
                0,
                &mut self.main.mv_class[i],
                &cc,
                COUNT_SAT,
                MAX_UPDATE_FACTOR,
            );
            self.main.mv_class0_bit[i] =
                adapt_prob(self.main.mv_class0_bit[i], counts.mv_class0_bit[i]);
            for j in 0..MV_OFFSET_BITS {
                self.main.mv_bits[i][j] = adapt_prob(self.main.mv_bits[i][j], counts.mv_bits[i][j]);
            }
            for j in 0..CLASS0_SIZE {
                let c = counts.mv_class0_fr[i][j];
                merge_probs(
                    &MV_FR_TREE_ADAPT,
                    0,
                    &mut self.main.mv_class0_fr[i][j],
                    &c,
                    COUNT_SAT,
                    MAX_UPDATE_FACTOR,
                );
            }
            {
                let c = counts.mv_fr[i];
                merge_probs(
                    &MV_FR_TREE_ADAPT,
                    0,
                    &mut self.main.mv_fr[i],
                    &c,
                    COUNT_SAT,
                    MAX_UPDATE_FACTOR,
                );
            }
            if allow_high_precision_mv {
                self.main.mv_class0_hp[i] =
                    adapt_prob(self.main.mv_class0_hp[i], counts.mv_class0_hp[i]);
                self.main.mv_hp[i] = adapt_prob(self.main.mv_hp[i], counts.mv_hp[i]);
            }
        }
    }
}
