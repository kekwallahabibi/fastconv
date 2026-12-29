//! Modular lossless and closed-loop quantized encoder (ISO/IEC 18181-1 Annex H).
//!
//! Supports `Gray8`, `GrayAlpha8`, `Rgb8`, and `Rgba8`, all 14 normative
//! predictors (including the weighted predictor), MA trees (`property = 0`
//! per-channel splits), RCT (`Identity`, `YCoCg-R`, green-subtract), palette
//! coding (`<= 256` unique tuples), smooth-tendency Haar squeeze, multi-group
//! frames (`> 256x256`) with bounded parallel group encoding, and both
//! canonical Huffman and rANS entropy backends.

use std::thread;

use crate::api::{EncodeConfig, PixelFormat, Speed, validate_image_input};
use crate::bit_writer::{BitWriter, pack_signed};
use crate::entropy::{
    HybridUintConfig, PreparedAns, PreparedHuffman, Token, encode_tokens_ans, encode_tokens_huffman,
};
use crate::error::{EncodeError, Result, try_reserve_exact, try_vec_filled};
use crate::frame_header::FrameHeader;
use crate::headers::{ImageMetadata, SizeHeader, write_file_header};
use crate::modular_transforms::{
    GroupHeader, MAX_PALETTE_COLORS, ModularChannel, RctType, TransformSpec, WeightedHeader,
    apply_rct_forward, apply_squeeze_forward, build_squeeze_steps, try_build_palette,
};
use crate::toc::write_toc;

/// ISO/IEC 18181-1 Modular predictors (`0..=13`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Predictor {
    Zero = 0,
    West = 1,
    North = 2,
    AverageWestAndNorth = 3,
    Select = 4,
    Gradient = 5,
    Weighted = 6,
    NorthEast = 7,
    NorthWest = 8,
    WestWest = 9,
    AverageWestAndNorthWest = 10,
    AverageNorthAndNorthWest = 11,
    AverageNorthAndNorthEast = 12,
    AverageAll = 13,
}

impl Predictor {
    /// All 14 predictors in normative order.
    pub const ALL: [Self; 14] = [
        Self::Zero,
        Self::West,
        Self::North,
        Self::AverageWestAndNorth,
        Self::Select,
        Self::Gradient,
        Self::Weighted,
        Self::NorthEast,
        Self::NorthWest,
        Self::WestWest,
        Self::AverageWestAndNorthWest,
        Self::AverageNorthAndNorthWest,
        Self::AverageNorthAndNorthEast,
        Self::AverageAll,
    ];

    const FAST: [Self; 3] = [Self::West, Self::North, Self::Gradient];

    const MEDIUM: [Self; 7] = [
        Self::Zero,
        Self::West,
        Self::North,
        Self::AverageWestAndNorth,
        Self::Select,
        Self::Gradient,
        Self::Weighted,
    ];

    #[allow(
        clippy::manual_midpoint,
        reason = "spec defines truncating (a+b)/2; midpoint differs on negative odd sums"
    )]
    fn predict_one(self, nb: &Neighbors, wp_pred: i64) -> i64 {
        match self {
            Self::Zero => 0,
            Self::West => i64::from(nb.left),
            Self::North => i64::from(nb.top),
            Self::Select => {
                let est = i64::from(nb.left) + i64::from(nb.top) - i64::from(nb.topleft);
                if (est - i64::from(nb.left)).abs() < (est - i64::from(nb.top)).abs() {
                    i64::from(nb.left)
                } else {
                    i64::from(nb.top)
                }
            }
            Self::Gradient => {
                clamped_gradient(i64::from(nb.left), i64::from(nb.top), i64::from(nb.topleft))
            }
            Self::Weighted => wp_pred,
            Self::NorthEast => i64::from(nb.topright),
            Self::NorthWest => i64::from(nb.topleft),
            Self::WestWest => i64::from(nb.leftleft),
            Self::AverageWestAndNorth => (i64::from(nb.top) + i64::from(nb.left)) / 2,
            Self::AverageWestAndNorthWest => (i64::from(nb.left) + i64::from(nb.topleft)) / 2,
            Self::AverageNorthAndNorthWest => (i64::from(nb.top) + i64::from(nb.topleft)) / 2,
            Self::AverageNorthAndNorthEast => (i64::from(nb.top) + i64::from(nb.topright)) / 2,
            Self::AverageAll => {
                (6 * i64::from(nb.top) - 2 * i64::from(nb.toptop)
                    + 7 * i64::from(nb.left)
                    + i64::from(nb.leftleft)
                    + i64::from(nb.toprightright)
                    + 3 * i64::from(nb.topright)
                    + 8)
                    / 16
            }
        }
    }
}

pub(crate) const fn clamped_gradient(left: i64, top: i64, topleft: i64) -> i64 {
    let min_v = if left < top { left } else { top };
    let max_v = if left > top { left } else { top };
    let grad = left + top - topleft;
    let hi_clamped = if topleft < min_v { max_v } else { grad };
    if topleft > max_v { min_v } else { hi_clamped }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Neighbors {
    pub(crate) left: i32,
    pub(crate) top: i32,
    toptop: i32,
    pub(crate) topleft: i32,
    topright: i32,
    leftleft: i32,
    toprightright: i32,
}

impl Neighbors {
    pub(crate) fn from_rect(buf: &[i32], width: usize, col: usize, row: usize) -> Self {
        let at = |cx: usize, cy: usize| buf[cy * width + cx];
        let left = if col > 0 {
            at(col - 1, row)
        } else if row > 0 {
            at(0, row - 1)
        } else {
            0
        };
        let top = if row > 0 { at(col, row - 1) } else { left };
        let topleft = if col > 0 && row > 0 {
            at(col - 1, row - 1)
        } else {
            left
        };
        let topright = if row > 0 && col + 1 < width {
            at(col + 1, row - 1)
        } else {
            top
        };
        let leftleft = if col > 1 { at(col - 2, row) } else { left };
        let toptop = if row > 1 { at(col, row - 2) } else { top };
        let toprightright = if row > 0 && col + 2 < width {
            at(col + 2, row - 1)
        } else {
            topright
        };
        Self {
            left,
            top,
            toptop,
            topleft,
            topright,
            leftleft,
            toprightright,
        }
    }
}

// ---------------------------------------------------------------------------
// Normative WeightedPredictor (FFV1-style, ISO/IEC 18181-1 Annex H.4)
// ---------------------------------------------------------------------------

const PRED_EXTRA_BITS: i32 = 3;
const PREDICTION_ROUND: i64 = ((1 << PRED_EXTRA_BITS) >> 1) - 1;
const DIVLOOKUP: [u32; 64] = [
    16_777_216, 8_388_608, 5_592_405, 4_194_304, 3_355_443, 2_796_202, 2_396_745, 2_097_152,
    1_864_135, 1_677_721, 1_525_201, 1_398_101, 1_290_555, 1_198_372, 1_118_481, 1_048_576,
    986_895, 932_067, 883_011, 838_860, 798_915, 762_600, 729_444, 699_050, 671_088, 645_277,
    621_378, 599_186, 578_524, 559_240, 541_200, 524_288, 508_400, 493_447, 479_349, 466_033,
    453_438, 441_505, 430_185, 419_430, 409_200, 399_457, 390_167, 381_300, 372_827, 364_722,
    356_962, 349_525, 342_392, 335_544, 328_965, 322_638, 316_551, 310_689, 305_040, 299_593,
    294_337, 289_262, 284_359, 279_620, 275_036, 270_600, 266_305, 262_144,
];

fn add_bits(val: i32) -> i64 {
    i64::from(val) << PRED_EXTRA_BITS
}

struct WeightedPredictor {
    prediction: [i64; 4],
    pred: i64,
    xsize: usize,
    pred_errors_buf: [Vec<[u32; 4]>; 2],
    error_buf: [Vec<i32>; 2],
    weights: [u32; 4],
    p1c: u32,
    p2c: u32,
    p3c: [u32; 5],
}

impl WeightedPredictor {
    fn new(header: WeightedHeader, xsize: usize) -> Result<Self> {
        let len = xsize.checked_add(2).ok_or(EncodeError::SizeOverflow)?;
        let pe0 = try_vec_filled(len, [0u32; 4], "wp errors 0")?;
        let pe1 = try_vec_filled(len, [0u32; 4], "wp errors 1")?;
        let eb0 = try_vec_filled(len, 0i32, "wp errbuf 0")?;
        let eb1 = try_vec_filled(len, 0i32, "wp errbuf 1")?;
        Ok(Self {
            prediction: [0; 4],
            pred: 0,
            xsize,
            pred_errors_buf: [pe0, pe1],
            error_buf: [eb0, eb1],
            weights: [header.w0, header.w1, header.w2, header.w3],
            p1c: header.p1c,
            p2c: header.p2c,
            p3c: [
                header.p3ca,
                header.p3cb,
                header.p3cc,
                header.p3cd,
                header.p3ce,
            ],
        })
    }

    const fn rows(row: usize) -> (usize, usize) {
        if row & 1 != 0 { (0, 1) } else { (1, 0) }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::similar_names,
        reason = "spec weighted-predictor arithmetic matches ISO/IEC 18181-1 Annex H.4 verbatim"
    )]
    fn predict(&mut self, col: usize, row: usize, nb: &Neighbors) -> i64 {
        let (cur, prev) = Self::rows(row);
        let pos_ne = if col + 1 < self.xsize { col + 1 } else { col };
        let pos_nw = col.saturating_sub(1);
        let err_n = self.pred_errors_buf[prev][col];
        let err_ne = self.pred_errors_buf[prev][pos_ne];
        let err_nw = self.pred_errors_buf[prev][pos_nw];

        let weight = |err: u32, base_w: u32| -> u32 {
            let shift_amt = (u64::from(err) + 1).ilog2().saturating_sub(5);
            let err_idx = (err >> shift_amt) as usize;
            let divisor = DIVLOOKUP[err_idx.min(63)];
            4 + ((u64::from(base_w) * u64::from(divisor)) >> shift_amt) as u32
        };
        let w0 = weight(
            err_n[0].wrapping_add(err_ne[0]).wrapping_add(err_nw[0]),
            self.weights[0],
        );
        let w1 = weight(
            err_n[1].wrapping_add(err_ne[1]).wrapping_add(err_nw[1]),
            self.weights[1],
        );
        let w2 = weight(
            err_n[2].wrapping_add(err_ne[2]).wrapping_add(err_nw[2]),
            self.weights[2],
        );
        let w3 = weight(
            err_n[3].wrapping_add(err_ne[3]).wrapping_add(err_nw[3]),
            self.weights[3],
        );

        let te_w = i64::from(self.error_buf[cur][col]);
        let te_n = i64::from(self.error_buf[prev][col + 1]);
        let te_nw = i64::from(self.error_buf[prev][pos_nw + 1]);
        let te_ne = i64::from(self.error_buf[prev][pos_ne + 1]);
        let sum_wn = te_n + te_w;

        let north = add_bits(nb.top);
        let west = add_bits(nb.left);
        let ne = add_bits(nb.topright);
        let nw = add_bits(nb.topleft);
        let nn = add_bits(nb.toptop);

        let p0 = west + ne - north;
        let p1 = north - (((sum_wn + te_ne) * i64::from(self.p1c)) >> 5);
        let p2 = west - (((sum_wn + te_nw) * i64::from(self.p2c)) >> 5);
        let p3 = north
            - ((te_nw * i64::from(self.p3c[0])
                + te_n * i64::from(self.p3c[1])
                + te_ne * i64::from(self.p3c[2])
                + (nn - north) * i64::from(self.p3c[3])
                + (nw - west) * i64::from(self.p3c[4]))
                >> 5);

        let log_weight = (u64::from(w0) + u64::from(w1) + u64::from(w2) + u64::from(w3)).ilog2();
        let shift = log_weight.saturating_sub(4);
        let w0s = i64::from(w0) >> shift;
        let w1s = i64::from(w1) >> shift;
        let w2s = i64::from(w2) >> shift;
        let w3s = i64::from(w3) >> shift;
        let weight_sum = w0s + w1s + w2s + w3s;
        let sum = (weight_sum >> 1) - 1 + w0s * p0 + w1s * p1 + w2s * p2 + w3s * p3;
        let mut pred = (sum * i64::from(DIVLOOKUP[(weight_sum - 1) as usize])) >> 24;
        if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            let max_nb = west.max(ne.max(north));
            let min_nb = west.min(ne.min(north));
            pred = min_nb.max(max_nb.min(pred));
        }
        self.prediction = [p0, p1, p2, p3];
        self.pred = pred;
        (pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "residual error magnitudes are bounded within u32/i32 sample range"
    )]
    fn update_errors(&mut self, correct: i32, col: usize, row: usize) {
        let (cur, prev) = Self::rows(row);
        let val = add_bits(correct);
        self.error_buf[cur][col + 1] = (self.pred - val) as i32;
        let mut errs = [0u32; 4];
        for (idx, err_slot) in errs.iter_mut().enumerate() {
            *err_slot =
                (((self.prediction[idx] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        }
        self.pred_errors_buf[cur][col] = errs;
        let prev_slot = &mut self.pred_errors_buf[prev][col + 1];
        for (slot, err) in prev_slot.iter_mut().zip(errs) {
            *slot = slot.wrapping_add(err);
        }
    }
}

// ---------------------------------------------------------------------------
// Public Modular options
// ---------------------------------------------------------------------------

/// Entropy coding backend selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EntropyMode {
    /// Choose automatically based on `Speed` (tries both on `Speed::Slow`).
    #[default]
    Auto,
    /// Canonical Huffman coding.
    Huffman,
    /// rANS coding with exact alias inverse tables.
    Ans,
}

/// Reversible colour transform selection for RGB/RGBA Modular frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RctChoice {
    /// Pick the lowest-energy RCT for the current `Speed` tier.
    #[default]
    Auto,
    /// No colour transform (`[R, G, B]`).
    Identity,
    /// Reversible YCoCg-R (`rct_type = 6`).
    YCoCgR,
    /// Green-subtract (`rct_type = 10`, `[G, B - G, R - G]`).
    GreenSub,
}

/// Fine-grained options for Modular encoding (used by tests and callers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModularOptions {
    pub rct: RctChoice,
    pub entropy: EntropyMode,
    /// `Some(true)` forces palette (when unique tuples `<= 256`), `Some(false)` disables it.
    pub use_palette: Option<bool>,
    /// Enables explicit Haar smooth-tendency squeeze steps when dimensions allow.
    pub force_squeeze: bool,
    /// Overrides predictor selection for every coded channel leaf.
    pub force_predictor: Option<Predictor>,
    /// Overrides closed-loop quantization multiplier (`>= 1`, `1` = lossless).
    pub quant_step: Option<u32>,
}

// ---------------------------------------------------------------------------
// MA tree representation (channel-split over property 0)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct LeafSpec {
    predictor: Predictor,
    multiplier: u32,
}

#[derive(Clone, Debug)]
struct MaTree {
    /// Leaves ordered for `chan = 0, 1, ..., leaves.len() - 1`.
    leaves: Vec<LeafSpec>,
}

impl MaTree {
    fn single(predictor: Predictor, multiplier: u32) -> Self {
        Self {
            leaves: vec![LeafSpec {
                predictor,
                multiplier: multiplier.max(1),
            }],
        }
    }

    fn leaf_for_channel(&self, chan: usize) -> (usize, LeafSpec) {
        let last = self.leaves.len() - 1;
        let idx = chan.min(last);
        // Decoder assigns leaf_id in preorder (left = `chan > val` first), so
        // channel `idx` maps to preorder leaf `last - idx`.
        (last - idx, self.leaves[idx])
    }

    fn num_contexts(&self) -> usize {
        self.leaves.len()
    }

    /// Emits a left-leaf split tree on `property = 0` (`chan`):
    /// decoder walks `left` (`chan > val`, read first) then `right` (`chan <= val`).
    fn build_tokens(&self) -> Result<Vec<Token>> {
        let mut tokens = Vec::new();
        let cap = self
            .leaves
            .len()
            .checked_mul(12)
            .ok_or(EncodeError::SizeOverflow)?;
        try_reserve_exact(&mut tokens, cap, "MA tree tokens")?;
        for idx in (1..self.leaves.len()).rev() {
            let split_val = i32::try_from(idx - 1)
                .map_err(|_| EncodeError::UnrepresentableValue("MA tree split val"))?;
            tokens.push(Token {
                context: 1,
                value: 1, // property 0 = channel index (encoded as prop + 1)
            });
            tokens.push(Token {
                context: 0,
                value: pack_signed(split_val),
            });
            // Left child (`chan > idx - 1`) is read first by the decoder.
            push_leaf_tokens(&mut tokens, self.leaves[idx]);
        }
        // Final right child (`chan <= 0`).
        push_leaf_tokens(&mut tokens, self.leaves[0]);
        Ok(tokens)
    }

    fn write_structure(&self, use_ans: bool, bw: &mut BitWriter) -> Result<()> {
        let tokens = self.build_tokens()?;
        let uint_cfg = HybridUintConfig::default();
        let ctx_map = [0u8; 6];
        if use_ans {
            encode_tokens_ans(&tokens, 6, &ctx_map, &[uint_cfg], bw)
        } else {
            encode_tokens_huffman(&tokens, 6, &ctx_map, &[uint_cfg], bw)
        }
    }
}

fn push_leaf_tokens(tokens: &mut Vec<Token>, leaf: LeafSpec) {
    let mult = leaf.multiplier.max(1);
    let mul_bits = mult - 1;
    tokens.push(Token {
        context: 1,
        value: 0, // leaf
    });
    tokens.push(Token {
        context: 2,
        value: leaf.predictor as u32,
    });
    tokens.push(Token {
        context: 3,
        value: 0, // offset = 0
    });
    tokens.push(Token {
        context: 4,
        value: 0, // mul_log = 0
    });
    tokens.push(Token {
        context: 5,
        value: mul_bits, // multiplier = (mul_bits + 1) << 0
    });
}

// ---------------------------------------------------------------------------
// Residual generation (closed-loop DPCM when multiplier > 1)
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_truncation,
    reason = "quantized residual quotients stay bounded by input pixel differences"
)]
fn round_div_i64(num: i64, den: i64) -> i32 {
    if den <= 1 {
        return num as i32;
    }
    let half = den / 2;
    let q = if num >= 0 {
        (num + half) / den
    } else {
        (num - half) / den
    };
    q as i32
}

fn encode_rect_tokens(
    channel: &ModularChannel,
    rect: (usize, usize, usize, usize),
    leaf_id: u16,
    leaf: LeafSpec,
    wp_header: WeightedHeader,
    out_tokens: &mut Vec<Token>,
    recon_scratch: &mut Vec<i32>,
) -> Result<()> {
    let (x0, y0, rw, rh) = rect;
    if rw == 0 || rh == 0 {
        return Ok(());
    }
    let count = rw.checked_mul(rh).ok_or(EncodeError::SizeOverflow)?;
    let mult = i64::from(leaf.multiplier.max(1));
    let use_wp = leaf.predictor == Predictor::Weighted;
    let mut wp = if use_wp {
        Some(WeightedPredictor::new(wp_header, rw)?)
    } else {
        None
    };

    recon_scratch.clear();
    // `len == 0` after clear, so reserve the full count (not count - capacity).
    try_reserve_exact(recon_scratch, count, "modular rect recon")?;
    try_reserve_exact(out_tokens, count, "modular rect tokens")?;

    for ly in 0..rh {
        let src_row = (y0 + ly) * channel.width + x0;
        for lx in 0..rw {
            let nb = Neighbors::from_rect(recon_scratch, rw, lx, ly);
            let wp_pred = match &mut wp {
                Some(state) => state.predict(lx, ly, &nb),
                None => 0,
            };
            let pred = leaf.predictor.predict_one(&nb, wp_pred);
            let sample = i64::from(channel.data[src_row + lx]);
            let diff = sample - pred;
            let (q, recon) = if mult <= 1 {
                let q_i32 =
                    i32::try_from(diff).map_err(|_| EncodeError::UnrepresentableValue("diff"))?;
                (q_i32, channel.data[src_row + lx])
            } else {
                let q_i32 = round_div_i64(diff, mult);
                let rec = pred + i64::from(q_i32) * mult;
                let rec_i32 =
                    i32::try_from(rec).map_err(|_| EncodeError::UnrepresentableValue("recon"))?;
                (q_i32, rec_i32)
            };
            recon_scratch.push(recon);
            if let Some(state) = &mut wp {
                state.update_errors(recon, lx, ly);
            }
            out_tokens.push(Token {
                context: leaf_id,
                value: pack_signed(q),
            });
        }
    }
    Ok(())
}

/// Estimates L1 residual energy on a sampled rect for fast predictor/RCT selection.
fn score_predictor(
    channel: &ModularChannel,
    predictor: Predictor,
    wp_header: WeightedHeader,
    max_rows: usize,
) -> Result<u64> {
    let rw = channel.width.min(64);
    let rh = channel.height.min(max_rows);
    if rw == 0 || rh == 0 {
        return Ok(0);
    }
    let count = rw.checked_mul(rh).ok_or(EncodeError::SizeOverflow)?;
    let mut scratch = try_vec_filled(count, 0i32, "predictor score scratch")?;
    let mut wp = if predictor == Predictor::Weighted {
        Some(WeightedPredictor::new(wp_header, rw)?)
    } else {
        None
    };
    let mut score = 0u64;
    for ly in 0..rh {
        let src_row = ly * channel.width;
        for lx in 0..rw {
            let sample = channel.data[src_row + lx];
            let nb = Neighbors::from_rect(&scratch, rw, lx, ly);
            let wp_pred = match &mut wp {
                Some(state) => state.predict(lx, ly, &nb),
                None => 0,
            };
            let pred = predictor.predict_one(&nb, wp_pred);
            let err = (i64::from(sample) - pred).unsigned_abs();
            // Approximate bit cost via log2(|err| + 1).
            score = score.saturating_add(u64::from((err + 1).ilog2()));
            scratch[ly * rw + lx] = sample;
            if let Some(state) = &mut wp {
                state.update_errors(sample, lx, ly);
            }
        }
    }
    Ok(score)
}

fn pick_best_predictor(
    channel: &ModularChannel,
    candidates: &[Predictor],
    wp_header: WeightedHeader,
) -> Result<Predictor> {
    let mut best = candidates[0];
    let mut best_score = u64::MAX;
    for &pred in candidates {
        let score = score_predictor(channel, pred, wp_header, 64)?;
        if score < best_score {
            best_score = score;
            best = pred;
        }
    }
    Ok(best)
}

fn channel_energy(channel: &ModularChannel) -> Result<u64> {
    score_predictor(channel, Predictor::Gradient, WeightedHeader::default(), 64)
}

// ---------------------------------------------------------------------------
// Section geometry & multi-group assembly
// ---------------------------------------------------------------------------

fn group_xy(gx_count: usize, group: usize) -> (usize, usize) {
    if gx_count == 0 {
        (0, 0)
    } else {
        (group % gx_count, group / gx_count)
    }
}

fn tile_rect(
    channel: &ModularChannel,
    group_xy: (usize, usize),
    tile_full: usize,
) -> (usize, usize, usize, usize) {
    let (hs, vs) = channel.shift.unwrap_or((0, 0));
    let tile_w = (tile_full >> hs).max(1);
    let tile_h = (tile_full >> vs).max(1);
    let x0 = group_xy.0 * tile_w;
    let y0 = group_xy.1 * tile_h;
    let w = tile_w.min(channel.width.saturating_sub(x0));
    let h = tile_h.min(channel.height.saturating_sub(y0));
    (x0, y0, w, h)
}

struct PreparedFrame {
    channels: Vec<ModularChannel>,
    transforms: Vec<TransformSpec>,
    has_palette: bool,
}

fn unpack_planar_channels(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<Vec<ModularChannel>> {
    let ch_count = format.channels();
    let mut channels = Vec::new();
    try_reserve_exact(&mut channels, ch_count, "planar channels")?;
    for _ in 0..ch_count {
        channels.push(ModularChannel::try_new(width, height, Some((0, 0)))?);
    }
    let count = width.checked_mul(height).ok_or(EncodeError::SizeOverflow)?;
    for idx in 0..count {
        let base = idx * ch_count;
        for (c, channel) in channels.iter_mut().enumerate() {
            channel.data[idx] = i32::from(pixels[base + c]);
        }
    }
    Ok(channels)
}

fn choose_best_rct(channels: &[ModularChannel]) -> Result<RctType> {
    let mut best_rct = RctType::YCoCgR;
    let mut best_energy = u64::MAX;
    // Score on a 64x64 top-left crop only; allocating three full-resolution
    // trial channels per candidate would dwarf the working budget.
    let crop_w = channels[0].width.min(64);
    let crop_h = channels[0].height.min(64);
    let mut trial: Vec<ModularChannel> = Vec::new();
    try_reserve_exact(&mut trial, 3, "RCT trial channels")?;
    for _ in 0..3 {
        trial.push(ModularChannel::try_new(crop_w, crop_h, None)?);
    }
    for rct in [RctType::Identity, RctType::YCoCgR, RctType::GreenSub] {
        for (dst, src) in trial.iter_mut().zip(channels[..3].iter()) {
            for y in 0..crop_h {
                let src_row = y * src.width;
                let dst_row = y * crop_w;
                dst.data[dst_row..dst_row + crop_w]
                    .copy_from_slice(&src.data[src_row..src_row + crop_w]);
            }
        }
        apply_rct_forward(&mut trial, rct)?;
        let mut total = 0u64;
        for ch in &trial {
            total = total.saturating_add(channel_energy(ch)?);
        }
        if total < best_energy {
            best_energy = total;
            best_rct = rct;
        }
    }
    Ok(best_rct)
}

struct PrepareInput<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &'a EncodeConfig,
    options: ModularOptions,
    enable_squeeze: bool,
    quant_color: u32,
}

fn prepare_modular_channels(input: &PrepareInput<'_>) -> Result<PreparedFrame> {
    let PrepareInput {
        pixels,
        width,
        height,
        format,
        config,
        options,
        enable_squeeze,
        quant_color,
    } = *input;
    let mut channels = unpack_planar_channels(pixels, width, height, format)?;
    let mut transforms = Vec::new();
    let mut has_palette = false;

    // Try palette only for lossless frames (indices cannot be quantized safely).
    let allow_palette = quant_color <= 1
        && match options.use_palette {
            Some(flag) => flag,
            None => matches!(config.speed, Speed::Medium | Speed::Slow) && !format.is_gray(),
        };
    if allow_palette
        && let Some((pal_channels, pal_spec)) = try_build_palette(
            &channels,
            format.channels(),
            MAX_PALETTE_COLORS,
            config.max_working_bytes,
        )?
    {
        // Heuristic: use palette automatically only when forced or clearly smaller than raw.
        let force = options.use_palette == Some(true);
        let raw_samples = width
            .saturating_mul(height)
            .saturating_mul(format.channels());
        let pal_samples = pal_channels[0].data.len() + pal_channels[1].data.len();
        let pal_wide = u128::try_from(pal_samples).unwrap_or(u128::MAX) * 5;
        let raw_wide = u128::try_from(raw_samples).unwrap_or(u128::MAX) * 4;
        if force || pal_wide < raw_wide {
            channels = pal_channels;
            transforms.push(pal_spec);
            has_palette = true;
        }
    }

    if !has_palette && !format.is_gray() {
        let rct = match options.rct {
            RctChoice::Identity => RctType::Identity,
            RctChoice::YCoCgR => RctType::YCoCgR,
            RctChoice::GreenSub => RctType::GreenSub,
            RctChoice::Auto => {
                if config.speed == Speed::Fastest {
                    RctType::YCoCgR
                } else {
                    choose_best_rct(&channels)?
                }
            }
        };
        if rct != RctType::Identity {
            apply_rct_forward(&mut channels, rct)?;
            transforms.push(TransformSpec::Rct {
                begin_channel: 0,
                rct_type: rct as u32,
            });
        }
    }

    if enable_squeeze && !has_palette && width >= 4 && height >= 4 {
        let max_pairs = if width >= 32 && height >= 32 { 2 } else { 1 };
        let steps = build_squeeze_steps(&channels, max_pairs);
        if !steps.is_empty() {
            let spec = apply_squeeze_forward(&mut channels, &steps)?;
            transforms.push(spec);
        }
    }

    Ok(PreparedFrame {
        channels,
        transforms,
        has_palette,
    })
}

fn build_ma_tree(
    frame: &PreparedFrame,
    format: PixelFormat,
    config: &EncodeConfig,
    options: ModularOptions,
    quant_color: u32,
    wp_header: WeightedHeader,
) -> Result<MaTree> {
    if frame.has_palette {
        let pred = options.force_predictor.unwrap_or(Predictor::Zero);
        return Ok(MaTree::single(pred, 1));
    }
    let candidates: &[Predictor] = match config.speed {
        Speed::Fastest => &Predictor::FAST,
        Speed::Medium => &Predictor::MEDIUM,
        Speed::Slow => &Predictor::ALL,
    };
    let num_ch = frame.channels.len();
    let (orig_ch, alpha_base) = if format.has_alpha() {
        // Alpha is the last original channel; uniform in-place squeeze keeps
        // every band of that original channel at indices `% orig_ch == base`.
        (format.channels(), if format.is_gray() { 1 } else { 3 })
    } else {
        (format.channels(), usize::MAX)
    };

    if config.speed == Speed::Fastest && options.force_predictor.is_none() && quant_color <= 1 {
        let best = pick_best_predictor(&frame.channels[0], candidates, wp_header)?;
        return Ok(MaTree::single(best, 1));
    }

    if num_ch == 1 {
        let pred = match options.force_predictor {
            Some(p) => p,
            None => pick_best_predictor(&frame.channels[0], candidates, wp_header)?,
        };
        return Ok(MaTree::single(pred, quant_color));
    }

    let mut leaves = Vec::new();
    try_reserve_exact(&mut leaves, num_ch, "MA tree leaves")?;
    for (idx, ch) in frame.channels.iter().enumerate() {
        let pred = match options.force_predictor {
            Some(p) => p,
            None => pick_best_predictor(ch, candidates, wp_header)?,
        };
        let is_alpha = format.has_alpha() && idx % orig_ch == alpha_base;
        let mult = if is_alpha && options.quant_step.is_none() {
            // Keep alpha edges lossless unless caller explicitly overrode quant_step.
            1
        } else {
            quant_color
        };
        leaves.push(LeafSpec {
            predictor: pred,
            multiplier: mult,
        });
    }
    Ok(MaTree { leaves })
}

struct GroupTokens {
    tokens: Vec<Token>,
}

type SubstreamTarget = (usize, (usize, usize, usize, usize));

fn collect_substream_tokens(
    channels: &[ModularChannel],
    targets: &[SubstreamTarget],
    tree: &MaTree,
    wp_header: WeightedHeader,
) -> Result<GroupTokens> {
    let mut tokens = Vec::new();
    let total: usize = targets
        .iter()
        .try_fold(0usize, |acc, &(_, rect)| {
            rect.2.checked_mul(rect.3).and_then(|n| acc.checked_add(n))
        })
        .ok_or(EncodeError::SizeOverflow)?;
    try_reserve_exact(&mut tokens, total, "modular substream tokens")?;
    let mut recon_scratch = Vec::new();
    for (pos, &(idx, rect)) in targets.iter().enumerate() {
        let (leaf_id, leaf) = tree.leaf_for_channel(pos);
        let leaf_u16 = u16::try_from(leaf_id)
            .map_err(|_| EncodeError::UnrepresentableValue("MA tree leaf id"))?;
        encode_rect_tokens(
            &channels[idx],
            rect,
            leaf_u16,
            leaf,
            wp_header,
            &mut tokens,
            &mut recon_scratch,
        )?;
    }
    Ok(GroupTokens { tokens })
}

fn run_groups_bounded(
    num_threads: usize,
    channels: &[ModularChannel],
    group_targets: &[Vec<SubstreamTarget>],
    tree: &MaTree,
    wp_header: WeightedHeader,
) -> Result<Vec<GroupTokens>> {
    let num_groups = group_targets.len();
    if num_groups <= 1 || num_threads <= 1 {
        let mut results = Vec::new();
        try_reserve_exact(&mut results, num_groups, "group tokens")?;
        for targets in group_targets {
            results.push(collect_substream_tokens(
                channels, targets, tree, wp_header,
            )?);
        }
        return Ok(results);
    }
    let parallelism = thread::available_parallelism().map_or(1, usize::from);
    let workers = num_threads.min(num_groups).min(parallelism).min(32);
    let chunk_size = num_groups.div_ceil(workers);
    let chunk_count = num_groups.div_ceil(chunk_size);
    let mut slots: Vec<Option<Result<Vec<GroupTokens>>>> = Vec::new();
    try_reserve_exact(&mut slots, chunk_count, "workers")?;
    slots.resize_with(chunk_count, || None);
    thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        try_reserve_exact(&mut handles, chunk_count, "modular worker handles")?;
        for (slot, chunk) in slots.iter_mut().zip(group_targets.chunks(chunk_size)) {
            let handle = thread::Builder::new()
                .spawn_scoped(scope, move || {
                    let mut out = Vec::new();
                    if let Err(err) = try_reserve_exact(&mut out, chunk.len(), "worker tokens") {
                        *slot = Some(Err(err));
                        return;
                    }
                    for targets in chunk {
                        match collect_substream_tokens(channels, targets, tree, wp_header) {
                            Ok(toks) => out.push(toks),
                            Err(err) => {
                                *slot = Some(Err(err));
                                return;
                            }
                        }
                    }
                    *slot = Some(Ok(out));
                })
                .map_err(|_| EncodeError::Unsupported("failed to spawn modular worker thread"));
            match handle {
                Ok(h) => handles.push(h),
                Err(err) => {
                    // Join every started worker before reporting, so no
                    // scoped thread outlives the error path.
                    let mut panicked = false;
                    for h in handles {
                        if h.join().is_err() {
                            panicked = true;
                        }
                    }
                    if panicked {
                        return Err(EncodeError::InvalidConfig("modular worker panicked"));
                    }
                    return Err(err);
                }
            }
        }
        for handle in handles {
            if handle.join().is_err() {
                return Err(EncodeError::InvalidConfig("modular worker panicked"));
            }
        }
        Ok(())
    })?;

    let mut merged = Vec::new();
    try_reserve_exact(&mut merged, num_groups, "merged group tokens")?;
    for slot in slots {
        let chunk_res =
            slot.ok_or(EncodeError::InvalidConfig("missing modular worker output"))??;
        merged.extend(chunk_res);
    }
    Ok(merged)
}

#[derive(Clone)]
enum PreparedEntropy {
    Huffman(PreparedHuffman),
    Ans(PreparedAns),
}

impl PreparedEntropy {
    fn write_header(
        use_ans: bool,
        token_slices: &[&[Token]],
        num_contexts: usize,
        ctx_map: &[u8],
        uint_configs: &[HybridUintConfig],
        bw: &mut BitWriter,
    ) -> Result<Self> {
        if use_ans {
            Ok(Self::Ans(PreparedAns::write_header_multi(
                token_slices,
                num_contexts,
                ctx_map,
                uint_configs,
                bw,
            )?))
        } else {
            Ok(Self::Huffman(PreparedHuffman::write_header_multi(
                token_slices,
                num_contexts,
                ctx_map,
                uint_configs,
                bw,
            )?))
        }
    }

    fn write_tokens(&self, tokens: &[Token], bw: &mut BitWriter) -> Result<()> {
        match self {
            Self::Huffman(h) => h.write_tokens(tokens, bw),
            Self::Ans(a) => a.write_tokens(tokens, bw),
        }
    }
}

/// Whether every rect is degenerate (zero width/height), in which case the
/// decoder reads an empty 0-byte section with no group header or checksum.
fn targets_all_empty(targets: &[SubstreamTarget]) -> bool {
    targets.iter().all(|&(_, (_, _, w, h))| w == 0 || h == 0)
}

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "single linear assembly pass guarantees TOC section sizes match coded bytes exactly"
)]
fn assemble_modular_bytes(
    size: SizeHeader,
    meta: &ImageMetadata,
    fh: &FrameHeader,
    config: &EncodeConfig,
    frame: &PreparedFrame,
    tree: &MaTree,
    use_ans: bool,
    include_file_header: bool,
) -> Result<Vec<u8>> {
    let group_dim = fh.group_dim();
    let lf_group_dim = group_dim * 8;
    let (group_cols, group_rows) = fh.size_groups(size);
    let num_groups = group_cols
        .checked_mul(group_rows)
        .ok_or(EncodeError::SizeOverflow)?;
    let (lf_cols, lf_rows) = fh.size_lf_groups(size);
    let num_lf_groups = lf_cols
        .checked_mul(lf_rows)
        .ok_or(EncodeError::SizeOverflow)?;
    let wp_header = WeightedHeader::default();

    let global_targets: Vec<SubstreamTarget> = frame
        .channels
        .iter()
        .enumerate()
        .filter(|(_, ch)| ch.is_meta_or_small(group_dim))
        .map(|(idx, ch)| (idx, (0, 0, ch.width, ch.height)))
        .collect();

    let mut lf_targets: Vec<Vec<SubstreamTarget>> = Vec::new();
    let mut hf_targets: Vec<Vec<SubstreamTarget>> = Vec::new();
    if num_groups > 1 {
        try_reserve_exact(&mut lf_targets, num_lf_groups, "LF targets")?;
        for g in 0..num_lf_groups {
            let gxy = group_xy(lf_cols, g);
            let mut list = Vec::new();
            for (idx, ch) in frame.channels.iter().enumerate() {
                if !ch.is_meta_or_small(group_dim) && ch.shift_min().is_some_and(|s| s >= 3) {
                    list.push((idx, tile_rect(ch, gxy, lf_group_dim)));
                }
            }
            lf_targets.push(list);
        }
        try_reserve_exact(&mut hf_targets, num_groups, "HF targets")?;
        for g in 0..num_groups {
            let gxy = group_xy(group_cols, g);
            let mut list = Vec::new();
            for (idx, ch) in frame.channels.iter().enumerate() {
                if !ch.is_meta_or_small(group_dim) && ch.shift_min().is_some_and(|s| s <= 2) {
                    list.push((idx, tile_rect(ch, gxy, group_dim)));
                }
            }
            hf_targets.push(list);
        }
    }

    // Collect tokens for global + LF + HF substreams so the single global
    // histogram covers every emitted symbol across all groups.
    let global_tokens =
        collect_substream_tokens(&frame.channels, &global_targets, tree, wp_header)?;
    let lf_group_tokens = run_groups_bounded(
        config.num_threads,
        &frame.channels,
        &lf_targets,
        tree,
        wp_header,
    )?;
    let hf_group_tokens = run_groups_bounded(
        config.num_threads,
        &frame.channels,
        &hf_targets,
        tree,
        wp_header,
    )?;

    // Histogram directly over the per-substream token slices; materialising
    // a concatenated copy would double the token footprint at peak.
    let mut token_slices: Vec<&[Token]> = Vec::new();
    try_reserve_exact(
        &mut token_slices,
        1 + lf_group_tokens.len() + hf_group_tokens.len(),
        "token slices",
    )?;
    token_slices.push(&global_tokens.tokens);
    for g in &lf_group_tokens {
        token_slices.push(&g.tokens);
    }
    for g in &hf_group_tokens {
        token_slices.push(&g.tokens);
    }

    let num_contexts = tree.num_contexts();
    let mut ctx_map: Vec<u8> = Vec::new();
    try_reserve_exact(&mut ctx_map, num_contexts, "context map")?;
    for i in 0..num_contexts {
        ctx_map.push(
            u8::try_from(i).map_err(|_| EncodeError::LimitExceeded("modular context count"))?,
        );
    }
    let uint_configs = try_vec_filled(num_contexts, HybridUintConfig::default(), "uint configs")?;

    let mut sec0 = BitWriter::new(config.max_output_bytes);
    sec0.write_bool(true); // lf_quant_factors all_default
    sec0.write_bool(true); // has_global_tree = true
    tree.write_structure(use_ans, &mut sec0)?;
    let prepared = PreparedEntropy::write_header(
        use_ans,
        &token_slices,
        num_contexts,
        &ctx_map,
        &uint_configs,
        &mut sec0,
    )?;

    let global_hdr = GroupHeader {
        use_global_tree: true,
        wp_header,
        transforms: frame.transforms.clone(),
    };
    global_hdr.write(&mut sec0)?;
    if !global_targets.is_empty() {
        prepared.write_tokens(&global_tokens.tokens, &mut sec0)?;
    }
    let sec0_bytes = sec0.into_bytes()?;

    let mut out = BitWriter::new(config.max_output_bytes);
    if include_file_header {
        write_file_header(size, meta, &mut out)?;
    }
    fh.write(meta, &mut out)?;

    if num_groups == 1 {
        write_toc(&mut out, &[sec0_bytes.len()])?;
        out.append_aligned_bytes(&sec0_bytes);
        return out.into_bytes();
    }

    let mut sections: Vec<Vec<u8>> = Vec::new();
    let num_toc = fh.num_toc_entries(size);
    try_reserve_exact(&mut sections, num_toc, "modular sections")?;
    sections.push(sec0_bytes);

    // TOC order is LfGlobal, LF groups, HfGlobal, HF groups.
    let mut used_bytes = sections[0].len();
    let local_hdr = GroupHeader::global_tree_only();
    for (targets, g_toks) in lf_targets.iter().zip(lf_group_tokens.iter()) {
        if targets_all_empty(targets) {
            sections.push(Vec::new());
            continue;
        }
        let rem = config.max_output_bytes.saturating_sub(used_bytes);
        let mut bw = BitWriter::new(rem);
        local_hdr.write(&mut bw)?;
        prepared.write_tokens(&g_toks.tokens, &mut bw)?;
        let bytes = bw.into_bytes()?;
        used_bytes = used_bytes
            .checked_add(bytes.len())
            .ok_or(EncodeError::SizeOverflow)?;
        sections.push(bytes);
    }
    sections.push(Vec::new()); // HfGlobal (empty for Modular)
    for (targets, g_toks) in hf_targets.iter().zip(hf_group_tokens.iter()) {
        if targets_all_empty(targets) {
            sections.push(Vec::new());
            continue;
        }
        let rem = config.max_output_bytes.saturating_sub(used_bytes);
        let mut bw = BitWriter::new(rem);
        local_hdr.write(&mut bw)?;
        prepared.write_tokens(&g_toks.tokens, &mut bw)?;
        let bytes = bw.into_bytes()?;
        used_bytes = used_bytes
            .checked_add(bytes.len())
            .ok_or(EncodeError::SizeOverflow)?;
        sections.push(bytes);
    }

    let sizes: Vec<usize> = sections.iter().map(Vec::len).collect();
    write_toc(&mut out, &sizes)?;
    for sec in sections {
        out.append_aligned_bytes(&sec);
    }
    out.into_bytes()
}

/// Fixed working-set overhead (bytes) charged on top of the per-sample peak:
/// weighted-predictor scoring buffers, entropy-code metadata, and misc
/// retained capacities that exist even for a 1x1 image.
pub const WORKING_FIXED_OVERHEAD_BYTES: usize = 64 * 1024;

/// Per-context working-set overhead (bytes): one ANS encoder table cluster
/// (padded distribution, cumulative starts, inverse-slot and alias tables
/// over 4096 slots) plus Huffman equivalents.
pub const WORKING_PER_CONTEXT_OVERHEAD_BYTES: usize = 48 * 1024;

pub(crate) fn modular_working_bytes(
    width: usize,
    height: usize,
    format: PixelFormat,
) -> Result<usize> {
    let pixels = width.checked_mul(height).ok_or(EncodeError::SizeOverflow)?;
    let samples = pixels
        .checked_mul(format.channels())
        .ok_or(EncodeError::SizeOverflow)?;
    // Peak simultaneously-live buffers per sample: planar i32 channels (4)
    // + recon scratch copy (4) + retained tokens (8)
    // + ANS chunk staging allowance (16, worst-case single section).
    let per_sample = std::mem::size_of::<i32>() * 2 + std::mem::size_of::<Token>() + 16;
    // Context count is bounded by channels after transforms (<= 5x the
    // original channel count under two squeeze pairs; palette uses one).
    let max_contexts = format
        .channels()
        .checked_mul(5)
        .ok_or(EncodeError::SizeOverflow)?;
    let overhead = WORKING_FIXED_OVERHEAD_BYTES
        .checked_add(
            max_contexts
                .checked_mul(WORKING_PER_CONTEXT_OVERHEAD_BYTES)
                .ok_or(EncodeError::SizeOverflow)?,
        )
        .ok_or(EncodeError::SizeOverflow)?;
    samples
        .checked_mul(per_sample)
        .ok_or(EncodeError::SizeOverflow)?
        .checked_add(overhead)
        .ok_or(EncodeError::SizeOverflow)
}

fn check_working_budget(
    width: usize,
    height: usize,
    format: PixelFormat,
    max_working_bytes: usize,
) -> Result<()> {
    let working = modular_working_bytes(width, height, format)?;
    if working > max_working_bytes {
        return Err(EncodeError::LimitExceeded(
            "modular working buffers exceed max_working_bytes",
        ));
    }
    Ok(())
}

fn derive_quant_step(config: &EncodeConfig, options: ModularOptions) -> Result<u32> {
    if let Some(step) = options.quant_step {
        if step == 0 {
            return Err(EncodeError::InvalidConfig("quant_step must be >= 1"));
        }
        if config.lossless && step > 1 {
            return Err(EncodeError::InvalidConfig(
                "quant_step > 1 contradicts lossless config",
            ));
        }
        return Ok(step);
    }
    if config.lossless || config.distance <= 0.0 {
        return Ok(1);
    }
    let scaled = (config.distance * 1.5).round().clamp(1.0, 48.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped strictly into 1.0..=48.0 before cast"
    )]
    let step = scaled as u32;
    Ok(step)
}

/// Encodes `pixels` as a Modular JPEG XL codestream using default heuristics.
///
/// # Errors
/// Returns [`EncodeError`] on invalid input, violated budgets, or encoder failure.
pub fn encode_modular(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
) -> Result<Vec<u8>> {
    encode_modular_with_options(
        pixels,
        width,
        height,
        format,
        config,
        ModularOptions::default(),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "frame assembly passes size, metadata, timing, config and options explicitly"
)]
fn encode_modular_core(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    options: ModularOptions,
    size: SizeHeader,
    meta: &ImageMetadata,
    fh: &FrameHeader,
    include_file_header: bool,
) -> Result<Vec<u8>> {
    check_working_budget(width, height, format, config.max_working_bytes)?;
    let quant_color = derive_quant_step(config, options)?;
    let wp_header = WeightedHeader::default();

    let squeeze_candidates: &[bool] = if options.force_squeeze {
        &[true]
    } else if config.speed == Speed::Slow && width >= 16 && height >= 16 && quant_color <= 1 {
        &[false, true]
    } else {
        &[false]
    };

    let entropy_candidates: &[bool] = match options.entropy {
        EntropyMode::Huffman => &[false],
        EntropyMode::Ans => &[true],
        EntropyMode::Auto => match config.speed {
            Speed::Fastest => &[false],
            Speed::Medium => &[true],
            Speed::Slow => &[false, true],
        },
    };

    let mut best: Option<Vec<u8>> = None;
    let mut first_limit_error: Option<EncodeError> = None;
    for &enable_squeeze in squeeze_candidates {
        let frame = prepare_modular_channels(&PrepareInput {
            pixels,
            width,
            height,
            format,
            config,
            options,
            enable_squeeze,
            quant_color,
        })?;
        let tree = build_ma_tree(&frame, format, config, options, quant_color, wp_header)?;
        for &use_ans in entropy_candidates {
            match assemble_modular_bytes(
                size,
                meta,
                fh,
                config,
                &frame,
                &tree,
                use_ans,
                include_file_header,
            ) {
                Ok(encoded) => {
                    if best.as_ref().is_none_or(|prev| encoded.len() < prev.len()) {
                        best = Some(encoded);
                    }
                }
                // A candidate that exceeds max_output_bytes must not abort
                // the search: a later candidate may fit the same cap.
                Err(e @ EncodeError::LimitExceeded(_)) => {
                    if first_limit_error.is_none() {
                        first_limit_error = Some(e);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    match best {
        Some(encoded) => Ok(encoded),
        None => Err(first_limit_error
            .unwrap_or(EncodeError::InvalidConfig("no modular encoding candidate"))),
    }
}

/// Encodes one Modular animation frame (`FrameHeader` + TOC + sections)
/// without emitting a codestream file header.
///
/// The caller must have already validated `pixels`, `width`, `height`,
/// `format`, and `config`, and deducted any live output buffer capacity from
/// `config.max_working_bytes` / `config.max_output_bytes`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal frame helper passes validated header, geometry and timing explicitly"
)]
pub(crate) fn encode_modular_frame_bytes(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    size: SizeHeader,
    meta: &ImageMetadata,
    duration: u32,
    is_last: bool,
) -> Result<Vec<u8>> {
    let mut fh = FrameHeader::modular_still();
    fh.duration = duration;
    fh.is_last = is_last;
    encode_modular_core(
        pixels,
        width,
        height,
        format,
        config,
        ModularOptions::default(),
        size,
        meta,
        &fh,
        false,
    )
}

/// Encodes `pixels` as a Modular JPEG XL codestream with explicit transform and
/// entropy-coding overrides.
///
/// # Errors
/// Returns [`EncodeError`] on invalid input, violated budgets, or encoder failure.
pub fn encode_modular_with_options(
    pixels: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    config: &EncodeConfig,
    options: ModularOptions,
) -> Result<Vec<u8>> {
    validate_image_input(pixels, width, height, format, config)?;
    let size = SizeHeader {
        width: u32::try_from(width)
            .map_err(|_| EncodeError::InvalidDimensions { width, height })?,
        height: u32::try_from(height)
            .map_err(|_| EncodeError::InvalidDimensions { width, height })?,
    };
    let meta = ImageMetadata::still(format.is_gray(), format.has_alpha(), false);
    let fh = FrameHeader::modular_still();
    encode_modular_core(
        pixels, width, height, format, config, options, size, &meta, &fh, true,
    )
}
