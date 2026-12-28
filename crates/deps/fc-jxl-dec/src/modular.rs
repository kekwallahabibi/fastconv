//! Modular decoding: MA trees, predictors (including the weighted
//! predictor), channel residuals and inverse transforms
//! (RCT / palette / squeeze), per ISO/IEC 18181-1 Annex H.

use crate::bit_reader::BitReader;
use crate::bit_reader::U2s;
use crate::entropy::{Histograms, SymbolReader};
use crate::error::{Error, Result};
use crate::headers::{BitDepth, bits, bool_, u2s};

// ---------------------------------------------------------------------------
// Group header syntax
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WeightedHeader {
    pub p1c: u32,
    pub p2c: u32,
    pub p3ca: u32,
    pub p3cb: u32,
    pub p3cc: u32,
    pub p3cd: u32,
    pub p3ce: u32,
    pub w0: u32,
    pub w1: u32,
    pub w2: u32,
    pub w3: u32,
}

impl Default for WeightedHeader {
    fn default() -> Self {
        Self {
            p1c: 16,
            p2c: 10,
            p3ca: 7,
            p3cb: 7,
            p3cc: 7,
            p3cd: 0,
            p3ce: 0,
            w0: 0xd,
            w1: 0xc,
            w2: 0xc,
            w3: 0xc,
        }
    }
}

impl WeightedHeader {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        Ok(Self {
            p1c: bits(br, 5)?,
            p2c: bits(br, 5)?,
            p3ca: bits(br, 5)?,
            p3cb: bits(br, 5)?,
            p3cc: bits(br, 5)?,
            p3cd: bits(br, 5)?,
            p3ce: bits(br, 5)?,
            w0: bits(br, 4)?,
            w1: bits(br, 4)?,
            w2: bits(br, 4)?,
            w3: bits(br, 4)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SqueezeParams {
    pub horizontal: bool,
    pub in_place: bool,
    pub begin_channel: u32,
    pub num_channels: u32,
}

impl SqueezeParams {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let horizontal = bool_(br)?;
        let in_place = bool_(br)?;
        let begin_channel = u2s(
            br,
            &[
                U2s::Bits(3),
                U2s::BitsOffset { n: 6, off: 8 },
                U2s::BitsOffset { n: 10, off: 72 },
                U2s::BitsOffset { n: 13, off: 1096 },
            ],
        )?;
        let num_channels = u2s(
            br,
            &[
                U2s::Val(1),
                U2s::Val(2),
                U2s::Val(3),
                U2s::BitsOffset { n: 4, off: 4 },
            ],
        )?;
        Ok(Self {
            horizontal,
            in_place,
            begin_channel,
            num_channels,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransformId {
    Rct = 0,
    Palette = 1,
    Squeeze = 2,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Transform {
    pub id: TransformId,
    pub begin_channel: u32,
    pub rct_type: u32,
    pub num_channels: u32,
    pub num_colors: u32,
    pub num_deltas: u32,
    pub predictor_id: u32,
    pub squeezes: Vec<SqueezeParams>,
}

impl Transform {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let id_raw = bits(br, 2)?;
        let id = match id_raw {
            0 => TransformId::Rct,
            1 => TransformId::Palette,
            2 => TransformId::Squeeze,
            _ => return Err(Error::InvalidTransform("transform id 3")),
        };
        let mut t = Transform {
            id,
            begin_channel: 0,
            rct_type: 6,
            num_channels: 3,
            num_colors: 256,
            num_deltas: 0,
            predictor_id: 0,
            squeezes: Vec::new(),
        };
        let channel_coder = [
            U2s::Bits(3),
            U2s::BitsOffset { n: 6, off: 8 },
            U2s::BitsOffset { n: 10, off: 72 },
            U2s::BitsOffset { n: 13, off: 1096 },
        ];
        if matches!(id, TransformId::Rct | TransformId::Palette) {
            t.begin_channel = u2s(br, &channel_coder)?;
        }
        if id == TransformId::Rct {
            t.rct_type = u2s(
                br,
                &[
                    U2s::Val(6),
                    U2s::Bits(2),
                    U2s::BitsOffset { n: 4, off: 2 },
                    U2s::BitsOffset { n: 6, off: 10 },
                ],
            )?;
            if t.rct_type >= 42 {
                return Err(Error::InvalidTransform("RCT type"));
            }
        }
        if id == TransformId::Palette {
            t.num_channels = u2s(
                br,
                &[
                    U2s::Val(1),
                    U2s::Val(3),
                    U2s::Val(4),
                    U2s::BitsOffset { n: 13, off: 1 },
                ],
            )?;
            t.num_colors = u2s(
                br,
                &[
                    U2s::Bits(8),
                    U2s::BitsOffset { n: 10, off: 256 },
                    U2s::BitsOffset { n: 12, off: 1280 },
                    U2s::BitsOffset { n: 16, off: 5376 },
                ],
            )?;
            t.num_deltas = u2s(
                br,
                &[
                    U2s::Val(0),
                    U2s::BitsOffset { n: 8, off: 1 },
                    U2s::BitsOffset { n: 10, off: 257 },
                    U2s::BitsOffset { n: 16, off: 1281 },
                ],
            )?;
            t.predictor_id = bits(br, 4)?;
            if t.predictor_id >= Predictor::NUM {
                return Err(Error::InvalidTransform("palette predictor"));
            }
        }
        if id == TransformId::Squeeze {
            let count = u2s(
                br,
                &[
                    U2s::Val(0),
                    U2s::BitsOffset { n: 4, off: 1 },
                    U2s::BitsOffset { n: 6, off: 9 },
                    U2s::BitsOffset { n: 8, off: 41 },
                ],
            )?;
            if count > 512 {
                return Err(Error::LimitExceeded("squeeze steps"));
            }
            t.squeezes
                .try_reserve_exact(count as usize)
                .map_err(|_| Error::SizeOverflow)?;
            for _ in 0..count {
                t.squeezes.push(SqueezeParams::read(br)?);
            }
        }
        Ok(t)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GroupHeader {
    pub use_global_tree: bool,
    pub wp_header: WeightedHeader,
    pub transforms: Vec<Transform>,
}

impl GroupHeader {
    pub(crate) fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let use_global_tree = bool_(br)?;
        let wp_header = WeightedHeader::read(br)?;
        let count = u2s(
            br,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::BitsOffset { n: 4, off: 2 },
                U2s::BitsOffset { n: 8, off: 18 },
            ],
        )?;
        if count > 512 {
            return Err(Error::LimitExceeded("modular transforms"));
        }
        let mut transforms = Vec::new();
        transforms
            .try_reserve_exact(count as usize)
            .map_err(|_| Error::SizeOverflow)?;
        for _ in 0..count {
            transforms.push(Transform::read(br)?);
        }
        Ok(Self {
            use_global_tree,
            wp_header,
            transforms,
        })
    }
}

// ---------------------------------------------------------------------------
// Channels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ChannelInfo {
    pub size: (usize, usize),
    /// Downsampling shift relative to full resolution; `None` for meta
    /// channels (palette tables and similar).
    pub shift: Option<(usize, usize)>,
    pub bit_depth: BitDepth,
    /// Index into the output channel list, when this is a pixel channel.
    pub output_idx: Option<usize>,
    pub followed_by_palette: bool,
}

impl ChannelInfo {
    pub(crate) fn is_meta(&self) -> bool {
        self.shift.is_none()
    }

    pub(crate) fn is_meta_or_small(&self, group_dim: usize) -> bool {
        self.is_meta() || (self.size.0 <= group_dim && self.size.1 <= group_dim)
    }

    pub(crate) fn is_equivalent(&self, other: &Self) -> bool {
        self.size == other.size && self.shift == other.shift && self.bit_depth == other.bit_depth
    }

    pub(crate) fn shift_min(&self) -> Option<usize> {
        self.shift.map(|(a, b)| a.min(b))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Channel {
    pub info: ChannelInfo,
    pub data: Vec<i32>,
}

impl Channel {
    pub(crate) fn new(info: ChannelInfo) -> Result<Self> {
        let len = info
            .size
            .0
            .checked_mul(info.size.1)
            .ok_or(Error::SizeOverflow)?;
        let mut data: Vec<i32> = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| Error::SizeOverflow)?;
        data.resize(len, 0);
        Ok(Self { info, data })
    }

    pub(crate) fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.info.size.0 + x]
    }
}

// ---------------------------------------------------------------------------
// Predictors
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Predictor {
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
    pub(crate) const NUM: u32 = 14;

    pub(crate) fn from_raw(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Predictor::Zero,
            1 => Predictor::West,
            2 => Predictor::North,
            3 => Predictor::AverageWestAndNorth,
            4 => Predictor::Select,
            5 => Predictor::Gradient,
            6 => Predictor::Weighted,
            7 => Predictor::NorthEast,
            8 => Predictor::NorthWest,
            9 => Predictor::WestWest,
            10 => Predictor::AverageWestAndNorthWest,
            11 => Predictor::AverageNorthAndNorthWest,
            12 => Predictor::AverageNorthAndNorthEast,
            13 => Predictor::AverageAll,
            _ => return Err(Error::InvalidTransform("predictor id")),
        })
    }

    #[allow(
        clippy::manual_midpoint,
        reason = "spec defines truncating (a+b)/2; midpoint rounding differs for negative odd sums"
    )]
    pub(crate) fn predict_one(self, d: &PredictionData, wp_pred: i64) -> i64 {
        match self {
            Predictor::Zero => 0,
            Predictor::West => i64::from(d.left),
            Predictor::North => i64::from(d.top),
            Predictor::Select => {
                let p = i64::from(d.left) + i64::from(d.top) - i64::from(d.topleft);
                if (p - i64::from(d.left)).abs() < (p - i64::from(d.top)).abs() {
                    i64::from(d.left)
                } else {
                    i64::from(d.top)
                }
            }
            Predictor::Gradient => {
                clamped_gradient(i64::from(d.left), i64::from(d.top), i64::from(d.topleft))
            }
            Predictor::Weighted => wp_pred,
            Predictor::WestWest => i64::from(d.leftleft),
            Predictor::NorthEast => i64::from(d.topright),
            Predictor::NorthWest => i64::from(d.topleft),
            Predictor::AverageWestAndNorth => (i64::from(d.top) + i64::from(d.left)) / 2,
            Predictor::AverageWestAndNorthWest => (i64::from(d.left) + i64::from(d.topleft)) / 2,
            Predictor::AverageNorthAndNorthWest => (i64::from(d.top) + i64::from(d.topleft)) / 2,
            Predictor::AverageNorthAndNorthEast => (i64::from(d.top) + i64::from(d.topright)) / 2,
            Predictor::AverageAll => {
                (6 * i64::from(d.top) - 2 * i64::from(d.toptop)
                    + 7 * i64::from(d.left)
                    + i64::from(d.leftleft)
                    + i64::from(d.toprightright)
                    + 3 * i64::from(d.topright)
                    + 8)
                    / 16
            }
        }
    }
}

pub(crate) fn clamped_gradient(left: i64, top: i64, topleft: i64) -> i64 {
    let min = left.min(top);
    let max = left.max(top);
    let grad = left + top - topleft;
    let grad_clamp_max = if topleft < min { max } else { grad };
    if topleft > max { min } else { grad_clamp_max }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PredictionData {
    pub left: i32,
    pub top: i32,
    pub toptop: i32,
    pub topleft: i32,
    pub topright: i32,
    pub leftleft: i32,
    pub toprightright: i32,
}

impl PredictionData {
    /// Neighbour values at local position (x, y) within a rect whose values
    /// are fetched through `value_at` in *rect-local* coordinates.
    /// `value_at` supplies `(local_x, local_y)` -> sample for already-decoded
    /// positions (current row left of x and rows above).
    fn from_values<F: Fn(usize, usize) -> i32>(
        x: usize,
        y: usize,
        width: usize,
        value_at: &F,
    ) -> Self {
        let left = if x > 0 {
            value_at(x - 1, y)
        } else if y > 0 {
            value_at(0, y - 1)
        } else {
            0
        };
        let top = if y > 0 { value_at(x, y - 1) } else { left };
        let topleft = if x > 0 && y > 0 {
            value_at(x - 1, y - 1)
        } else {
            left
        };
        let topright = if y > 0 && x + 1 < width {
            value_at(x + 1, y - 1)
        } else {
            top
        };
        let leftleft = if x > 1 { value_at(x - 2, y) } else { left };
        let toptop = if y > 1 { value_at(x, y - 2) } else { top };
        let toprightright = if y > 0 && x + 2 < width {
            value_at(x + 2, y - 1)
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
// Weighted predictor (FFV1-style, per spec)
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

fn add_bits(x: i32) -> i64 {
    i64::from(x) << PRED_EXTRA_BITS
}

/// Weighted-predictor error state for one rect row-band. Two alternating
/// row buffers mirror the reference state layout (current/previous rows
/// selected by row parity).
pub(crate) struct WeightedPredictor {
    prediction: [i64; 4],
    pred: i64,
    xsize: usize,
    /// Per-row `[4]u32` accumulated predictor errors, two row slots.
    pred_errors_buf: [Vec<[u32; 4]>; 2],
    /// Per-row prediction errors, two row slots (index x+1 holds pixel x).
    error_buf: [Vec<i32>; 2],
    w: [u32; 4],
    p1c: u32,
    p2c: u32,
    p3c: [u32; 5],
}

impl WeightedPredictor {
    pub(crate) fn new(header: &WeightedHeader, xsize: usize) -> Result<Self> {
        let len = xsize.checked_add(2).ok_or(Error::SizeOverflow)?;
        let mut pred_errors_buf = [Vec::new(), Vec::new()];
        let mut error_buf = [Vec::new(), Vec::new()];
        for slot in 0..2 {
            pred_errors_buf[slot]
                .try_reserve_exact(len)
                .map_err(|_| Error::SizeOverflow)?;
            pred_errors_buf[slot].resize(len, [0; 4]);
            error_buf[slot]
                .try_reserve_exact(len)
                .map_err(|_| Error::SizeOverflow)?;
            error_buf[slot].resize(len, 0);
        }
        Ok(Self {
            prediction: [0; 4],
            pred: 0,
            xsize,
            pred_errors_buf,
            error_buf,
            w: [header.w0, header.w1, header.w2, header.w3],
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

    fn rows(y: usize) -> (usize, usize) {
        // (current, previous) slot indices by row parity.
        if y & 1 != 0 { (0, 1) } else { (1, 0) }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::similar_names,
        reason = "names mirror the reference weighted-predictor notation (te_nw/te_ne, err0..3)"
    )]
    pub(crate) fn predict_and_property(
        &mut self,
        pos: (usize, usize),
        data: &PredictionData,
    ) -> (i64, i32) {
        let (cur, prev) = Self::rows(pos.1);
        let x = pos.0;
        let pos_ne = if x + 1 < self.xsize { x + 1 } else { x };
        let pos_nw = x.saturating_sub(1);
        let err_n = self.pred_errors_buf[prev][x];
        let err_ne = self.pred_errors_buf[prev][pos_ne];
        let err_nw = self.pred_errors_buf[prev][pos_nw];
        let err0 = err_n[0].wrapping_add(err_ne[0]).wrapping_add(err_nw[0]);
        let err1 = err_n[1].wrapping_add(err_ne[1]).wrapping_add(err_nw[1]);
        let err2 = err_n[2].wrapping_add(err_ne[2]).wrapping_add(err_nw[2]);
        let err3 = err_n[3].wrapping_add(err_ne[3]).wrapping_add(err_nw[3]);

        let weight = |err: u32, w: u32| -> u32 {
            let shift_amt = (u64::from(err) + 1).ilog2().saturating_sub(5);
            let err_idx = (err >> shift_amt) as usize;
            let divisor = DIVLOOKUP[err_idx.min(63)];
            4 + ((u64::from(w) * u64::from(divisor)) >> shift_amt) as u32
        };
        let w0 = weight(err0, self.w[0]);
        let w1 = weight(err1, self.w[1]);
        let w2 = weight(err2, self.w[2]);
        let w3 = weight(err3, self.w[3]);

        let te_w = i64::from(self.error_buf[cur][x]);
        let te_n = i64::from(self.error_buf[prev][x + 1]);
        let te_nw = i64::from(self.error_buf[prev][pos_nw + 1]);
        let te_ne = i64::from(self.error_buf[prev][pos_ne + 1]);
        let sum_wn = te_n + te_w;

        let mut p = te_w;
        if te_n.abs() > p.abs() {
            p = te_n;
        }
        if te_nw.abs() > p.abs() {
            p = te_nw;
        }
        if te_ne.abs() > p.abs() {
            p = te_ne;
        }

        let n = add_bits(data.top);
        let w = add_bits(data.left);
        let ne = add_bits(data.topright);
        let nw = add_bits(data.topleft);
        let nn = add_bits(data.toptop);

        let p0 = w + ne - n;
        let p1 = n - (((sum_wn + te_ne) * i64::from(self.p1c)) >> 5);
        let p2 = w - (((sum_wn + te_nw) * i64::from(self.p2c)) >> 5);
        let p3 = n
            - ((te_nw * i64::from(self.p3c[0])
                + te_n * i64::from(self.p3c[1])
                + te_ne * i64::from(self.p3c[2])
                + (nn - n) * i64::from(self.p3c[3])
                + (nw - w) * i64::from(self.p3c[4]))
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
            let mx = w.max(ne.max(n));
            let mn = w.min(ne.min(n));
            pred = mn.max(mx.min(pred));
        }
        self.prediction = [p0, p1, p2, p3];
        self.pred = pred;
        ((pred + PREDICTION_ROUND) >> PRED_EXTRA_BITS, p as i32)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn update_errors(&mut self, correct: i32, pos: (usize, usize)) {
        let (cur, prev) = Self::rows(pos.1);
        let x = pos.0;
        let val = add_bits(correct);
        self.error_buf[cur][x + 1] = (self.pred - val) as i32;
        let mut errs = [0u32; 4];
        for i in 0..4 {
            errs[i] =
                (((self.prediction[i] - val).abs() + PREDICTION_ROUND) >> PRED_EXTRA_BITS) as u32;
        }
        self.pred_errors_buf[cur][x] = errs;
        let prev_slot = &mut self.pred_errors_buf[prev][x + 1];
        for i in 0..4 {
            prev_slot[i] = prev_slot[i].wrapping_add(errs[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// MA tree
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) enum TreeNode {
    Split {
        property: u8,
        val: i32,
        left: usize,
        right: usize,
    },
    Leaf {
        predictor: Predictor,
        offset: i32,
        id: u32,
        multiplier: u32,
    },
}

const NUM_NONREF_PROPERTIES: usize = 16;
const PROPERTIES_PER_PREVCHANNEL: usize = 4;

pub(crate) struct Tree {
    pub nodes: Vec<TreeNode>,
    pub histograms: Histograms,
    pub num_properties: usize,
}

impl Tree {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn read(
        br: &mut BitReader<'_>,
        size_limit: usize,
        lz77_window: &mut Vec<u32>,
    ) -> Result<Self> {
        const SPLIT_VAL_CONTEXT: usize = 0;
        const PROPERTY_CONTEXT: usize = 1;
        const PREDICTOR_CONTEXT: usize = 2;
        const OFFSET_CONTEXT: usize = 3;
        const MULTIPLIER_LOG_CONTEXT: usize = 4;
        const MULTIPLIER_BITS_CONTEXT: usize = 5;

        let tree_histograms = Histograms::decode(6, br, true, lz77_window)?;
        let mut reader = SymbolReader::new(&tree_histograms, br, None, lz77_window)?;
        let mut nodes: Vec<TreeNode> = Vec::new();
        let mut to_decode: usize = 1;
        let mut leaf_id: u32 = 0;
        let mut max_property: u32 = 0;
        while to_decode > 0 {
            if nodes.len() > size_limit {
                return Err(Error::LimitExceeded("modular tree nodes"));
            }
            if nodes.len() >= nodes.capacity() {
                let grow = nodes.len() * 2 + 1;
                nodes
                    .try_reserve(grow.saturating_sub(nodes.len()))
                    .map_err(|_| Error::SizeOverflow)?;
            }
            to_decode -= 1;
            let property = reader.read_unsigned(br, &tree_histograms, PROPERTY_CONTEXT)?;
            if let Some(prop) = property.checked_sub(1) {
                if prop > 255 {
                    return Err(Error::InvalidTree("property index"));
                }
                max_property = max_property.max(prop);
                let splitval = reader.read_signed(br, &tree_histograms, SPLIT_VAL_CONTEXT)?;
                let left = nodes.len() + to_decode + 1;
                nodes.push(TreeNode::Split {
                    property: prop as u8,
                    val: splitval,
                    left,
                    right: left + 1,
                });
                to_decode += 2;
            } else {
                let predictor = Predictor::from_raw(reader.read_unsigned(
                    br,
                    &tree_histograms,
                    PREDICTOR_CONTEXT,
                )?)?;
                let offset = reader.read_signed(br, &tree_histograms, OFFSET_CONTEXT)?;
                let mul_log = reader.read_unsigned(br, &tree_histograms, MULTIPLIER_LOG_CONTEXT)?;
                if mul_log >= 31 {
                    return Err(Error::InvalidTree("multiplier log"));
                }
                let mul_bits =
                    reader.read_unsigned(br, &tree_histograms, MULTIPLIER_BITS_CONTEXT)?;
                let multiplier = (u64::from(mul_bits) + 1) << mul_log;
                if multiplier > u64::from(u32::MAX) {
                    return Err(Error::InvalidTree("multiplier overflow"));
                }
                nodes.push(TreeNode::Leaf {
                    predictor,
                    offset,
                    id: leaf_id,
                    multiplier: multiplier as u32,
                });
                leaf_id += 1;
            }
        }
        reader.reclaim_window(lz77_window);
        reader.check_final_state(&tree_histograms)?;
        let num_properties = max_property as usize + 1;
        validate_tree(&nodes, num_properties)?;
        let num_contexts = nodes.len().div_ceil(2).max(1);
        let histograms = Histograms::decode(num_contexts, br, true, lz77_window)?;
        Ok(Self {
            nodes,
            histograms,
            num_properties,
        })
    }

    pub(crate) fn walk(&self, properties: &[i32]) -> TreeNode {
        let mut idx = 0usize;
        loop {
            match self.nodes[idx] {
                TreeNode::Split {
                    property,
                    val,
                    left,
                    right,
                } => {
                    idx = if properties[property as usize] > val {
                        left
                    } else {
                        right
                    };
                }
                leaf @ TreeNode::Leaf { .. } => return leaf,
            }
        }
    }
}

/// Rejects trees whose split ranges become empty along any path (such trees
/// cannot be produced by a conforming encoder and usually indicate a
/// corrupted stream), and caps tree depth.
fn validate_tree(nodes: &[TreeNode], num_properties: usize) -> Result<()> {
    const MAX_DEPTH: usize = 2048;
    #[derive(Clone, Copy)]
    enum Stage {
        Enter,
        AfterLeft,
        AfterRight,
    }
    struct Frame {
        node: usize,
        depth: usize,
        stage: Stage,
        restore: Option<(usize, (i32, i32))>,
    }
    // Inclusive [lo, hi] ranges per property along the current path.
    let mut ranges: Vec<(i32, i32)> = vec![(i32::MIN, i32::MAX); num_properties];
    if nodes.is_empty() {
        return Ok(());
    }
    let mut stack = vec![Frame {
        node: 0,
        depth: 0,
        stage: Stage::Enter,
        restore: None,
    }];
    while let Some(mut frame) = stack.pop() {
        if frame.depth > MAX_DEPTH {
            return Err(Error::LimitExceeded("modular tree depth"));
        }
        match (frame.stage, nodes[frame.node]) {
            (Stage::Enter, TreeNode::Leaf { .. }) | (Stage::AfterRight, TreeNode::Split { .. }) => {
                if let Some((p, old)) = frame.restore {
                    ranges[p] = old;
                }
            }
            (
                Stage::Enter,
                TreeNode::Split {
                    property,
                    val,
                    left,
                    ..
                },
            ) => {
                let p = property as usize;
                if p >= num_properties {
                    return Err(Error::InvalidTree("property out of range"));
                }
                let (lo, hi) = ranges[p];
                if lo > val || hi <= val {
                    return Err(Error::InvalidValue("tree split on empty range"));
                }
                frame.stage = Stage::AfterLeft;
                let depth = frame.depth;
                stack.push(frame);
                let old = ranges[p];
                ranges[p] = (val.saturating_add(1), hi);
                stack.push(Frame {
                    node: left,
                    depth: depth + 1,
                    stage: Stage::Enter,
                    restore: Some((p, old)),
                });
            }
            (
                Stage::AfterLeft,
                TreeNode::Split {
                    property,
                    val,
                    right,
                    ..
                },
            ) => {
                let p = property as usize;
                let (lo, hi) = ranges[p];
                if lo > val || hi <= val {
                    return Err(Error::InvalidValue("tree split on empty range"));
                }
                frame.stage = Stage::AfterRight;
                let depth = frame.depth;
                stack.push(frame);
                let old = ranges[p];
                ranges[p] = (lo, val);
                stack.push(Frame {
                    node: right,
                    depth: depth + 1,
                    stage: Stage::Enter,
                    restore: Some((p, old)),
                });
            }
            _ => return Err(Error::InvalidTree("validation state")),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Inverse transform steps
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) enum TransformStep {
    Rct {
        out: [usize; 3],
        inp: [usize; 3],
        op: u32,
        perm: u32,
    },
    Palette {
        inp: usize,
        pal: usize,
        out: Vec<usize>,
        num_deltas: u32,
        predictor: Predictor,
        wp_header: WeightedHeader,
    },
    HSqueeze {
        inp: [usize; 2],
        out: usize,
    },
    VSqueeze {
        inp: [usize; 2],
        out: usize,
    },
}

fn check_equal_channels(infos: &[ChannelInfo], first: usize, num: usize) -> Result<()> {
    if first + num > infos.len() {
        return Err(Error::InvalidTransform("channel range"));
    }
    for inc in 1..num {
        if !infos[first].is_equivalent(&infos[first + inc]) {
            return Err(Error::InvalidTransform("channel mismatch"));
        }
    }
    Ok(())
}

/// Default squeeze steps used when a squeeze transform carries no explicit
/// parameters (spec default preview pyramid).
#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn default_squeeze(infos: &[ChannelInfo]) -> Vec<SqueezeParams> {
    const MAX_FIRST_PREVIEW_SIZE: usize = 8;
    let num_meta = infos.iter().take_while(|i| i.is_meta()).count();
    if num_meta >= infos.len() {
        return Vec::new();
    }
    let (mut w, mut h) = infos[num_meta].size;
    let nc = infos.len() - num_meta;
    let mut params = Vec::new();
    if nc > 2 && infos[num_meta + 1].size == (w, h) {
        let sp = SqueezeParams {
            horizontal: true,
            in_place: false,
            begin_channel: num_meta as u32 + 1,
            num_channels: 2,
        };
        if w > 1 {
            params.push(sp);
        }
        if h > 1 {
            params.push(SqueezeParams {
                horizontal: false,
                ..sp
            });
        }
    }
    let sp = SqueezeParams {
        begin_channel: num_meta as u32,
        num_channels: nc as u32,
        in_place: true,
        horizontal: false,
    };
    if w <= h && h > MAX_FIRST_PREVIEW_SIZE {
        params.push(SqueezeParams {
            horizontal: false,
            ..sp
        });
        h = h.div_ceil(2);
    }
    while w > MAX_FIRST_PREVIEW_SIZE || h > MAX_FIRST_PREVIEW_SIZE {
        if w > MAX_FIRST_PREVIEW_SIZE {
            params.push(SqueezeParams {
                horizontal: true,
                ..sp
            });
            w = w.div_ceil(2);
        }
        if h > MAX_FIRST_PREVIEW_SIZE {
            params.push(SqueezeParams {
                horizontal: false,
                ..sp
            });
            h = h.div_ceil(2);
        }
    }
    params
}

/// Applies the channel-list side of the given transforms.
///
/// `infos` is the evolving channel list (buffer index, info) pairs; new
/// buffers are appended to `pool_infos` by the caller-provided closure
/// semantics of `alloc` (returns the new buffer index). Returns the final
/// coded channel list (buffer indices in coded order) via `infos` on
/// return, plus the inverse steps to run after decoding.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
pub(crate) fn meta_apply(
    infos: &mut Vec<(usize, ChannelInfo)>,
    pool_infos: &mut Vec<ChannelInfo>,
    transforms: &[Transform],
    sample_limit: usize,
) -> Result<Vec<TransformStep>> {
    let mut steps: Vec<TransformStep> = Vec::new();
    // Every pool channel allocated by RCT/squeeze/palette transforms is
    // charged against the caller's one sample limit before it is pushed,
    // so a global header cannot stack unbounded full-size copies.
    let mut cumulative_transform_samples: usize = 0;
    for transform in transforms {
        match transform.id {
            TransformId::Rct => {
                let begin = transform.begin_channel as usize;
                check_equal_channels(&infos.iter().map(|(_, i)| *i).collect::<Vec<_>>(), begin, 3)
                    .map_err(|_| Error::InvalidTransform("RCT channels"))?;
                let mut buf_out = [0usize; 3];
                let mut buf_in = [0usize; 3];
                for i in 0..3 {
                    buf_out[i] = infos[begin + i].0;
                    let mut info = infos[begin + i].1;
                    info.output_idx = None;
                    cumulative_transform_samples = cumulative_transform_samples
                        .saturating_add(info.size.0.saturating_mul(info.size.1));
                    if cumulative_transform_samples > sample_limit {
                        return Err(Error::LimitExceeded("transform pool size"));
                    }
                    pool_infos.push(info);
                    let new_buf = pool_infos.len() - 1;
                    buf_in[i] = new_buf;
                    infos[begin + i] = (new_buf, info);
                }
                steps.push(TransformStep::Rct {
                    out: buf_out,
                    inp: buf_in,
                    op: transform.rct_type % 7,
                    perm: transform.rct_type / 7,
                });
            }
            TransformId::Squeeze => {
                let squeeze_params = if transform.squeezes.is_empty() {
                    default_squeeze(&infos.iter().map(|(_, i)| *i).collect::<Vec<_>>())
                } else {
                    transform.squeezes.clone()
                };
                for step in &squeeze_params {
                    let begin = step.begin_channel as usize;
                    let num = step.num_channels as usize;
                    if begin + num > infos.len() || num == 0 {
                        return Err(Error::InvalidTransform("squeeze range"));
                    }
                    let in_place = step.in_place;
                    let end_channel = begin + num;
                    let new_chan_offset = if in_place { end_channel } else { infos.len() };
                    for ic in 0..num {
                        let chan = infos[begin + ic].1;
                        if chan.size.0 == 0 || chan.size.1 == 0 {
                            return Err(Error::InvalidTransform("squeeze of empty channel"));
                        }
                        let new_shift = chan.shift.map(|(sx, sy)| {
                            if step.horizontal {
                                (sx + 1, sy)
                            } else {
                                (sx, sy + 1)
                            }
                        });
                        if new_shift.is_some_and(|(a, b)| a > 30 || b > 30) {
                            return Err(Error::InvalidTransform("too many squeezes"));
                        }
                        let (w, h) = chan.size;
                        let (size_first, size_second) = if step.horizontal {
                            ((w.div_ceil(2), h), (w - w.div_ceil(2), h))
                        } else {
                            ((w, h.div_ceil(2)), (w, h - h.div_ceil(2)))
                        };
                        let first_info = ChannelInfo {
                            size: size_first,
                            shift: new_shift,
                            bit_depth: chan.bit_depth,
                            output_idx: None,
                            followed_by_palette: chan.followed_by_palette,
                        };
                        let second_info = ChannelInfo {
                            size: size_second,
                            shift: new_shift,
                            bit_depth: chan.bit_depth,
                            output_idx: None,
                            followed_by_palette: chan.followed_by_palette,
                        };
                        cumulative_transform_samples = cumulative_transform_samples
                            .saturating_add(first_info.size.0.saturating_mul(first_info.size.1))
                            .saturating_add(second_info.size.0.saturating_mul(second_info.size.1));
                        if cumulative_transform_samples > sample_limit {
                            return Err(Error::LimitExceeded("transform pool size"));
                        }
                        pool_infos.push(first_info);
                        let buf_first = pool_infos.len() - 1;
                        pool_infos.push(second_info);
                        let buf_second = pool_infos.len() - 1;
                        let out_buf = infos[begin + ic].0;
                        if step.horizontal {
                            steps.push(TransformStep::HSqueeze {
                                inp: [buf_first, buf_second],
                                out: out_buf,
                            });
                        } else {
                            steps.push(TransformStep::VSqueeze {
                                inp: [buf_first, buf_second],
                                out: out_buf,
                            });
                        }
                        infos[begin + ic] = (buf_first, first_info);
                        let insert_at = new_chan_offset + ic;
                        if insert_at > infos.len() {
                            return Err(Error::InvalidTransform("squeeze insert"));
                        }
                        infos.insert(insert_at, (buf_second, second_info));
                        if infos.len() > 4096 {
                            return Err(Error::LimitExceeded("modular channels"));
                        }
                    }
                }
            }
            TransformId::Palette => {
                let begin = transform.begin_channel as usize;
                let num_ch = transform.num_channels as usize;
                let num_colors = transform.num_colors as usize;
                let num_deltas = transform.num_deltas as usize;
                check_equal_channels(
                    &infos.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
                    begin,
                    num_ch,
                )
                .map_err(|_| Error::InvalidTransform("palette channels"))?;
                cumulative_transform_samples = cumulative_transform_samples
                    .saturating_add(num_colors.saturating_add(num_deltas) * num_ch);
                if cumulative_transform_samples > sample_limit {
                    return Err(Error::LimitExceeded("palette size"));
                }
                let bit_depth = infos[begin].1.bit_depth;
                let pal_info = ChannelInfo {
                    size: (num_colors + num_deltas, num_ch),
                    shift: None,
                    bit_depth,
                    output_idx: None,
                    followed_by_palette: false,
                };
                pool_infos.push(pal_info);
                let pal_buf = pool_infos.len() - 1;
                let mut in_info = infos[begin].1;
                in_info.output_idx = None;
                in_info.followed_by_palette = true;
                cumulative_transform_samples = cumulative_transform_samples
                    .saturating_add(in_info.size.0.saturating_mul(in_info.size.1));
                if cumulative_transform_samples > sample_limit {
                    return Err(Error::LimitExceeded("transform pool size"));
                }
                pool_infos.push(in_info);
                let in_buf = pool_infos.len() - 1;
                let out: Vec<usize> = (begin..begin + num_ch).map(|i| infos[i].0).collect();
                steps.push(TransformStep::Palette {
                    inp: in_buf,
                    pal: pal_buf,
                    out,
                    num_deltas: transform.num_deltas,
                    predictor: Predictor::from_raw(transform.predictor_id)?,
                    wp_header: WeightedHeader::default(),
                });
                // Steps need the header's weighted params: patched by caller
                // via `steps` post-processing (palette_wp_header).
                infos.drain(begin + 1..begin + num_ch);
                infos[begin] = (in_buf, in_info);
                infos.insert(0, (pal_buf, pal_info));
            }
        }
    }
    Ok(steps)
}

/// Runs inverse transform steps in reverse order over a buffer pool.
pub(crate) fn run_inverse_steps(buffers: &mut [Channel], steps: &[TransformStep]) -> Result<()> {
    for step in steps.iter().rev() {
        match step {
            TransformStep::Rct { out, inp, op, perm } => {
                apply_rct(buffers, *inp, *out, *op, *perm)?;
            }
            TransformStep::Palette {
                inp,
                pal,
                out,
                num_deltas,
                predictor,
                wp_header,
            } => {
                apply_palette(buffers, *inp, *pal, out, *num_deltas, *predictor, wp_header)?;
            }
            TransformStep::HSqueeze { inp, out } => {
                apply_hsqueeze(buffers, *inp, *out);
            }
            TransformStep::VSqueeze { inp, out } => {
                apply_vsqueeze(buffers, *inp, *out);
            }
        }
    }
    Ok(())
}

#[allow(
    clippy::many_single_char_names,
    reason = "spec formula variables keep their conventional single-letter names"
)]
fn apply_rct(
    buffers: &mut [Channel],
    inp: [usize; 3],
    out: [usize; 3],
    op: u32,
    perm: u32,
) -> Result<()> {
    let (w, h) = buffers[inp[0]].info.size;
    let mut vals: Vec<[i32; 3]> = Vec::new();
    vals.try_reserve_exact(w * h)
        .map_err(|_| Error::SizeOverflow)?;
    for i in 0..w * h {
        let v0 = buffers[inp[0]].data[i];
        let v1 = buffers[inp[1]].data[i];
        let v2 = buffers[inp[2]].data[i];
        let (a, b, c) = rct_op(op, v0, v1, v2);
        // Permutation maps op outputs to channel positions.
        let mapped = match perm {
            0 => [a, b, c],
            1 => [c, a, b],
            2 => [b, c, a],
            3 => [a, c, b],
            4 => [b, a, c],
            _ => [c, b, a],
        };
        vals.push(mapped);
    }
    for ch in 0..3 {
        let target = &mut buffers[out[ch]];
        if target.data.len() != w * h {
            return Err(Error::InvalidTransform("RCT output size"));
        }
        for (i, v) in vals.iter().enumerate() {
            target.data[i] = v[ch];
        }
    }
    Ok(())
}

fn rct_op(op: u32, v0: i32, v1: i32, v2: i32) -> (i32, i32, i32) {
    match op {
        1 => (v0, v1, v2.wrapping_add(v0)),
        2 => (v0, v1.wrapping_add(v0), v2),
        3 => (v0, v1.wrapping_add(v0), v2.wrapping_add(v0)),
        4 => {
            let avg = (v0 >> 1).wrapping_add(v2 >> 1).wrapping_add(v0 & v2 & 1);
            (v0, v1.wrapping_add(avg), v2)
        }
        5 => {
            let v2s = v0.wrapping_add(v2);
            let avg = (v0 >> 1).wrapping_add(v2s >> 1).wrapping_add(v0 & v2s & 1);
            (v0, v1.wrapping_add(avg), v2s)
        }
        6 => {
            let y = v0 - (v2 >> 1);
            let g = v2.wrapping_add(y);
            let y2 = y - (v1 >> 1);
            let r = y2.wrapping_add(v1);
            (r, g, y2)
        }
        _ => (v0, v1, v2),
    }
}

fn smooth_tendency(b: i64, a: i64, n: i64) -> i64 {
    let mut diff: i64 = 0;
    if b >= a && a >= n {
        diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
    } else if b <= a && a <= n {
        diff = (4 * b - 3 * n - a - 6) / 12;
        // Negative `diff` flips which odd-rounding term (`diff +/- (diff & 1)`)
        // bounds `first` vs `second`; matching `djxl v0.13.0` keeps the clamp
        // anti-symmetric with the `b >= a >= n` branch.
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
    }
    diff
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn unsqueeze_scalar(avg: i32, res: i32, next_avg: i32, prev: i32) -> (i32, i32) {
    let tendency = smooth_tendency(i64::from(prev), i64::from(avg), i64::from(next_avg));
    let diff = i64::from(res) + tendency;
    let a = i64::from(avg) + diff / 2;
    let b = a - diff;
    (a as i32, b as i32)
}

fn apply_hsqueeze(buffers: &mut [Channel], inp: [usize; 2], out: usize) {
    let (avg_w, h) = buffers[inp[0]].info.size;
    let (res_w, _) = buffers[inp[1]].info.size;
    let has_tail = buffers[out].info.size.0 & 1 == 1;
    let has_next = avg_w > res_w;
    // Clone inputs to satisfy the borrow checker without extra passes.
    let avg_data = buffers[inp[0]].data.clone();
    let res_data = buffers[inp[1]].data.clone();
    let mut prev_b_row = vec![0i32; h];
    for y in 0..h {
        let _ = &mut prev_b_row;
        let avg_row = |x: usize| avg_data[y * avg_w + x];
        let res_row = |x: usize| res_data[y * res_w + x];
        let mut prev_b = avg_row(0);
        let x_end = if has_tail { res_w } else { res_w - 1 };
        for x in 0..x_end {
            let (a, b) = unsqueeze_scalar(avg_row(x), res_row(x), avg_row(x + 1), prev_b);
            buffers[out].data[y * buffers[out].info.size.0 + 2 * x] = a;
            buffers[out].data[y * buffers[out].info.size.0 + 2 * x + 1] = b;
            prev_b = b;
        }
        if has_tail {
            let ow = buffers[out].info.size.0;
            buffers[out].data[y * ow + 2 * res_w] = avg_row(res_w);
        } else {
            let last_avg = if has_next {
                avg_row(res_w)
            } else {
                avg_row(res_w - 1)
            };
            let (a, b) = unsqueeze_scalar(avg_row(res_w - 1), res_row(res_w - 1), last_avg, prev_b);
            let ow = buffers[out].info.size.0;
            buffers[out].data[y * ow + 2 * res_w - 2] = a;
            buffers[out].data[y * ow + 2 * res_w - 1] = b;
        }
    }
}

fn apply_vsqueeze(buffers: &mut [Channel], inp: [usize; 2], out: usize) {
    let (w, avg_h) = buffers[inp[0]].info.size;
    let (res_w, res_h) = buffers[inp[1]].info.size;
    let has_tail = buffers[out].info.size.1 & 1 == 1;
    let has_next = avg_h > res_h;
    let avg_data = buffers[inp[0]].data.clone();
    let res_data = buffers[inp[1]].data.clone();
    let ow = buffers[out].info.size.0;
    let _ = res_w;
    for y in 0..res_h {
        let (out_y0, out_y1) = (2 * y, 2 * y + 1);
        for x in 0..w {
            let avg = avg_data[y * w + x];
            let res = res_data[y * res_w + x];
            let next_avg = if has_tail || y + 1 < res_h {
                if y + 1 < avg_h {
                    avg_data[(y + 1) * w + x]
                } else {
                    avg
                }
            } else if has_next && y + 1 < avg_h {
                avg_data[(y + 1) * w + x]
            } else {
                avg
            };
            let prev_b = if y == 0 {
                avg
            } else {
                buffers[out].data[(2 * y - 1) * ow + x]
            };
            let (a, b) = unsqueeze_scalar(avg, res, next_avg, prev_b);
            buffers[out].data[out_y0 * ow + x] = a;
            if out_y1 < buffers[out].info.size.1 {
                buffers[out].data[out_y1 * ow + x] = b;
            }
        }
    }
    if has_tail {
        let y = res_h;
        for x in 0..w {
            buffers[out].data[2 * y * ow + x] = avg_data[y * w + x];
        }
    }
}

// Palette -------------------------------------------------------------------

const DELTA_PALETTE: [[i32; 3]; 72] = [
    [0, 0, 0],
    [4, 4, 4],
    [11, 0, 0],
    [0, 0, -13],
    [0, -12, 0],
    [-10, -10, -10],
    [-18, -18, -18],
    [-27, -27, -27],
    [-18, -18, 0],
    [0, 0, -32],
    [-32, 0, 0],
    [-37, -37, -37],
    [0, -32, -32],
    [24, 24, 45],
    [50, 50, 50],
    [-45, -24, -24],
    [-24, -45, -45],
    [0, -24, -24],
    [-34, -34, 0],
    [-24, 0, -24],
    [-45, -45, -24],
    [64, 64, 64],
    [-32, 0, -32],
    [0, -32, 0],
    [-32, 0, 32],
    [-24, -45, -24],
    [45, 24, 45],
    [24, -24, -45],
    [-45, -24, 24],
    [80, 80, 80],
    [64, 0, 0],
    [0, 0, -64],
    [0, -64, -64],
    [-24, -24, 45],
    [96, 96, 96],
    [64, 64, 0],
    [45, -24, -24],
    [34, -34, 0],
    [112, 112, 112],
    [24, -45, -45],
    [45, 45, -24],
    [0, -32, 32],
    [24, -24, 45],
    [0, 96, 96],
    [45, -24, 24],
    [24, -45, -24],
    [-24, -45, 24],
    [0, -64, 0],
    [96, 0, 0],
    [128, 128, 128],
    [64, 0, 64],
    [144, 144, 144],
    [96, 96, 0],
    [-36, -36, 36],
    [45, -24, -45],
    [45, -45, -24],
    [0, 0, -96],
    [0, 128, 128],
    [0, 96, 0],
    [45, 24, -45],
    [-128, 0, 0],
    [24, -45, 24],
    [-45, 24, -45],
    [64, 0, -64],
    [64, -64, -64],
    [96, 0, 96],
    [45, -45, 24],
    [24, 45, -45],
    [64, 64, -64],
    [128, 128, 0],
    [0, 0, -128],
    [-24, 45, -45],
];
const DELTA_PALETTE_ENTRIES: usize = 143;
const LARGE_CUBE: usize = 5;
const LARGE_CUBE_ENTRIES: usize = 125;
const SMALL_CUBE: usize = 4;
const LARGE_CUBE_OFFSET: usize = 64;

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn palette_get(pal: &Channel, channel_idx: usize, index: i32, bit_depth: u32) -> i32 {
    let explicit_len = pal.info.size.0 as i32;
    if index >= 0 && index < explicit_len {
        let w = pal.info.size.0;
        return pal.data[channel_idx * w + index as usize];
    }
    if channel_idx >= 3 {
        return 0;
    }
    let bd = bit_depth.min(24) as usize;
    if index < 0 {
        let idx = (-(index + 1) as usize) % DELTA_PALETTE_ENTRIES;
        let mult = if idx & 1 == 0 { -1 } else { 1 };
        let mut result = DELTA_PALETTE[(idx + 1) >> 1][channel_idx] * mult;
        if bd > 8 {
            result *= 1 << (bd - 8);
        }
        return result;
    }
    let cube_idx = index as usize - explicit_len as usize;
    let scale = |v: usize| -> i32 { ((v * ((1usize << bd) - 1)) / 4) as i32 };
    if cube_idx < LARGE_CUBE_OFFSET {
        let shifted = cube_idx >> (channel_idx * 2);
        return scale(shifted % SMALL_CUBE) + (1i32 << (bd.saturating_sub(3)));
    }
    let idx = (cube_idx - LARGE_CUBE_OFFSET) % LARGE_CUBE_ENTRIES;
    let val = match channel_idx {
        0 => idx,
        1 => idx / LARGE_CUBE,
        _ => idx / (LARGE_CUBE * LARGE_CUBE),
    };
    scale(val % LARGE_CUBE)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn apply_palette(
    buffers: &mut [Channel],
    inp: usize,
    pal: usize,
    out: &[usize],
    num_deltas: u32,
    predictor: Predictor,
    wp_header: &WeightedHeader,
) -> Result<()> {
    let (w, h) = buffers[inp].info.size;
    let index_data = buffers[inp].data.clone();
    // Palette snapshot is read-only during the loop; clone it once.
    let pal_snapshot = buffers[pal].clone();
    for (c, &out_buf) in out.iter().enumerate() {
        let bit_depth = buffers[out_buf].info.bit_depth.bits_per_sample;
        let mut wp = if predictor == Predictor::Weighted {
            Some(WeightedPredictor::new(wp_header, w)?)
        } else {
            None
        };
        for y in 0..h {
            for x in 0..w {
                let index = index_data[y * w + x];
                let entry = palette_get(&pal_snapshot, c, index, bit_depth);
                let val = if predictor == Predictor::Zero {
                    palette_get(&pal_snapshot, c, index.max(0), bit_depth)
                } else if i64::from(index) < i64::from(num_deltas) {
                    let data = PredictionData::from_values(
                        x,
                        y,
                        buffers[out_buf].info.size.0,
                        &|gx, gy| {
                            if gy < buffers[out_buf].info.size.1
                                && gx < buffers[out_buf].info.size.0
                            {
                                buffers[out_buf].data[gy * buffers[out_buf].info.size.0 + gx]
                            } else {
                                0
                            }
                        },
                    );
                    let pred = match &mut wp {
                        Some(state) => {
                            let (p, _) = state.predict_and_property((x, y), &data);
                            p
                        }
                        None => predictor.predict_one(&data, 0),
                    };
                    let v = (pred + i64::from(entry)) as i32;
                    if let Some(state) = &mut wp {
                        state.update_errors(v, (x, y));
                    }
                    v
                } else {
                    entry
                };
                buffers[out_buf].data[y * w + x] = val;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Channel residual decoding
// ---------------------------------------------------------------------------

struct References {
    data: Vec<i32>,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
fn precompute_references_row(
    prev_channels: &[&Channel],
    out: &mut [i32],
    num_ref_props: usize,
    rect: (usize, usize, usize, usize), // gx0, gy0, w, h
    y_local: usize,
) {
    if num_ref_props == 0 {
        return;
    }
    let (gx0, gy0, w, _h) = rect;
    let gy = gy0 + y_local;
    let mut offset = 0usize;
    for chan in prev_channels.iter().rev().copied() {
        if offset >= num_ref_props {
            break;
        }
        let chan_w = chan.info.size.0;
        if y_local == 0 && gy0 == 0 {
            // First row of the channel: diff vs left neighbour.
            let mut vleft: i64 = 0;
            for x in 0..w {
                let v = i64::from(chan.at(gx0 + x, gy));
                let diff = (v - vleft) as i32;
                let dst = &mut out[x * num_ref_props + offset..][..4];
                dst[0] = (v as i32).wrapping_abs();
                dst[1] = v as i32;
                dst[2] = diff.wrapping_abs();
                dst[3] = diff;
                vleft = v;
            }
        } else if gy == 0 {
            let mut vleft: i64 = 0;
            for x in 0..w {
                let v = i64::from(chan.at(gx0 + x, gy));
                let diff = (v - vleft) as i32;
                let dst = &mut out[x * num_ref_props + offset..][..4];
                dst[0] = (v as i32).wrapping_abs();
                dst[1] = v as i32;
                dst[2] = diff.wrapping_abs();
                dst[3] = diff;
                vleft = v;
            }
        } else {
            let mut vleft = i64::from(chan.at(gx0, gy));
            let mut vtopleft = i64::from(chan.at(gx0, gy - 1));
            {
                let v = vleft;
                let diff = (v - vtopleft) as i32;
                let dst = &mut out[offset..offset + 4];
                dst[0] = (v as i32).wrapping_abs();
                dst[1] = v as i32;
                dst[2] = diff.wrapping_abs();
                dst[3] = diff;
            }
            for x in 1..w {
                let gx = gx0 + x;
                let v = i64::from(chan.at(gx, gy));
                let vtop = i64::from(chan.at(gx, gy - 1));
                let vpredicted = clamped_gradient(vleft, vtop, vtopleft);
                let diff = (v - vpredicted) as i32;
                let dst = &mut out[x * num_ref_props + offset..][..4];
                dst[0] = (v as i32).wrapping_abs();
                dst[1] = v as i32;
                dst[2] = diff.wrapping_abs();
                dst[3] = diff;
                vleft = v;
                vtopleft = vtop;
            }
            let _ = chan_w;
        }
        offset += 4;
    }
}

/// Decodes one rect of one channel. `buffers` holds already-decoded
/// previous channels (references) plus the target channel; predictor
/// neighbours are strictly rect-local (matching upstream `get_rows`).
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
)]
pub(crate) fn decode_channel_rect(
    buffers: &[&Channel],
    chan: usize,
    rect: (usize, usize, usize, usize),
    stream_id: usize,
    header: &GroupHeader,
    tree: &Tree,
    reader: &mut SymbolReader,
    br: &mut BitReader<'_>,
    out: &mut [i32],
) -> Result<()> {
    let (_, _, w, h) = rect;
    if w == 0 || h == 0 {
        return Ok(());
    }
    let num_ref_props = tree
        .num_properties
        .saturating_sub(NUM_NONREF_PROPERTIES)
        .div_ceil(PROPERTIES_PER_PREVCHANNEL)
        * PROPERTIES_PER_PREVCHANNEL;
    let num_ref_props = num_ref_props.min(chan * PROPERTIES_PER_PREVCHANNEL);
    let mut references = References {
        data: vec![0; num_ref_props * w],
    };
    let mut wp = WeightedPredictor::new(&header.wp_header, w)?;
    let mut property_buffer = [0i32; 256];
    property_buffer[0] = chan as i32;
    property_buffer[1] = stream_id as i32;
    let target = &buffers[chan];
    let prev_channels: Vec<&Channel> = (0..chan)
        .filter(|&i| {
            buffers[i].info.size == target.info.size && buffers[i].info.shift == target.info.shift
        })
        .map(|i| buffers[i])
        .collect();
    for y in 0..h {
        precompute_references_row(&prev_channels, &mut references.data, num_ref_props, rect, y);
        property_buffer[9] = 0;
        for x in 0..w {
            let value_at = |vx: usize, vy: usize| -> i32 {
                if vy < y || (vy == y && vx < x) {
                    out[vy * w + vx]
                } else {
                    0
                }
            };
            let data = PredictionData::from_values(x, y, w, &value_at);
            // Properties (rect-local x/y and neighbour values).
            property_buffer[2] = y as i32;
            property_buffer[3] = x as i32;
            property_buffer[4] = data.top.wrapping_abs();
            property_buffer[5] = data.left.wrapping_abs();
            property_buffer[6] = data.top;
            property_buffer[7] = data.left;
            property_buffer[8] = data.left.wrapping_sub(property_buffer[9]);
            property_buffer[9] = data.left.wrapping_add(data.top).wrapping_sub(data.topleft);
            property_buffer[10] = data.left.wrapping_sub(data.topleft);
            property_buffer[11] = data.topleft.wrapping_sub(data.top);
            property_buffer[12] = data.top.wrapping_sub(data.topright);
            property_buffer[13] = data.top.wrapping_sub(data.toptop);
            property_buffer[14] = data.left.wrapping_sub(data.leftleft);
            let (wp_pred, wp_prop) = wp.predict_and_property((x, y), &data);
            property_buffer[15] = wp_prop;
            if num_ref_props > 0 {
                let src = &references.data[x * num_ref_props..][..num_ref_props];
                property_buffer[NUM_NONREF_PROPERTIES..NUM_NONREF_PROPERTIES + num_ref_props]
                    .copy_from_slice(src);
            }
            let TreeNode::Leaf {
                predictor,
                offset,
                id,
                multiplier,
            } = tree.walk(&property_buffer)
            else {
                return Err(Error::InvalidTree("walk did not end at leaf"));
            };
            let pred = predictor.predict_one(&data, wp_pred);
            let guess = pred + i64::from(offset);
            let dec = reader.read_signed(br, &tree.histograms, id as usize)?;
            let val = (guess + i64::from(multiplier) * i64::from(dec)) as i32;
            wp.update_errors(val, (x, y));
            out[y * w + x] = val;
        }
    }
    Ok(())
}

/// Decodes one modular sub-bitstream (a section0 stream or one group
/// stream) into the given target buffers.
///
/// `targets` are (buffer index into `buffers`, rect) pairs in coded order
/// *before* local transforms. `header` is `Some` for the section-0 stream
/// (global header already read; no local transforms) and `None` for group
/// streams, whose headers are read from the stream.
pub(crate) type TargetRect = (usize, (usize, usize, usize, usize));

#[allow(
    clippy::too_many_lines,
    reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
)]
pub(crate) fn decode_substream(
    buffers: &mut [Channel],
    targets: &[TargetRect],
    header_in: Option<GroupHeader>,
    global_tree: Option<&Tree>,
    br: &mut BitReader<'_>,
    stream_id: usize,
    lz77_window: &mut Vec<u32>,
) -> Result<()> {
    if targets.iter().all(|&(idx, rect)| {
        rect.2 == 0 || rect.3 == 0 || buffers[idx].info.size.0 == 0 || buffers[idx].info.size.1 == 0
    }) {
        return Ok(());
    }
    let header_in_present = header_in.is_some();
    let header = match header_in {
        Some(h) => h,
        None => GroupHeader::read(br)?,
    };
    // Local transforms (group streams only): build a temporary pool.
    let mut local_pool: Vec<Channel> = Vec::new();
    let mut local_steps: Vec<TransformStep> = Vec::new();
    let mut coded_targets: Vec<(usize, (usize, usize, usize, usize))> = Vec::new();
    let mut pool_buffers: Vec<Channel> = Vec::new();
    if !header_in_present && !header.transforms.is_empty() {
        // Pool starts with rect-sized copies of the targets.
        let mut infos: Vec<(usize, ChannelInfo)> = Vec::new();
        for &(idx, rect) in targets {
            let mut info = buffers[idx].info;
            info.size = (rect.2, rect.3);
            let chan = Channel::new(info)?;
            infos.push((pool_buffers.len(), chan.info));
            pool_buffers.push(chan);
        }
        let mut pool_infos: Vec<ChannelInfo> = pool_buffers.iter().map(|c| c.info).collect();
        // Local (per-group) transforms duplicate rect-sized targets; bound
        // the pool by a multiple of the already-allocated target samples
        // instead of leaving it unlimited.
        let target_samples: usize = targets
            .iter()
            .map(|&(_, rect)| rect.2.saturating_mul(rect.3))
            .fold(0usize, usize::saturating_add);
        let pool_limit = target_samples.saturating_mul(16).max(1);
        let coded = meta_apply(&mut infos, &mut pool_infos, &header.transforms, pool_limit)?;
        local_steps = coded;
        // Patch palette steps with this header's weighted params.
        for step in &mut local_steps {
            if let TransformStep::Palette { wp_header, .. } = step {
                *wp_header = header.wp_header;
            }
        }
        // Expand pool to match pool_infos (meta-apply appended infos).
        while pool_buffers.len() < pool_infos.len() {
            pool_buffers.push(Channel::new(pool_infos[pool_buffers.len()])?);
        }
        for &(buf_idx, info) in &infos {
            let _ = info;
            coded_targets.push((
                buf_idx,
                (
                    0,
                    0,
                    pool_buffers[buf_idx].info.size.0,
                    pool_buffers[buf_idx].info.size.1,
                ),
            ));
        }
        local_pool = pool_buffers;
    } else {
        coded_targets = targets.to_vec();
    }
    let tree_owned: Option<Tree>;
    let tree: &Tree = if header.use_global_tree {
        global_tree.ok_or(Error::InvalidTree("global tree missing"))?
    } else {
        let num_local_samples: usize = coded_targets
            .iter()
            .map(|&(idx, rect)| {
                let src = if !header_in_present && !header.transforms.is_empty() {
                    local_pool[idx].info.size
                } else {
                    (rect.2, rect.3)
                };
                src.0 * src.1
            })
            .sum();
        let size_limit = (1024 + num_local_samples).min(1 << 20);
        tree_owned = Some(Tree::read(br, size_limit, lz77_window)?);
        tree_owned
            .as_ref()
            .ok_or(Error::InvalidValue("global tree missing"))?
    };
    let image_width = coded_targets
        .iter()
        .map(|&(idx, rect)| {
            if !header_in_present && !header.transforms.is_empty() {
                local_pool[idx].info.size.0
            } else {
                rect.2
            }
        })
        .max()
        .unwrap_or(0);
    let mut reader = SymbolReader::new(&tree.histograms, br, Some(image_width), lz77_window)?;
    if !header_in_present && !header.transforms.is_empty() {
        // Decode against borrowed pool references: rect-local predictors
        // never read sibling groups, so cloning every target channel per
        // group (doubling peak memory) is unnecessary. The reference slice
        // is rebuilt per group so the write-back borrow can end.
        for (pos, &(idx, _rect)) in coded_targets.iter().enumerate() {
            let (w, h) = local_pool[idx].info.size;
            if w == 0 || h == 0 {
                continue;
            }
            let mut out = vec![0i32; w * h];
            {
                let refs: Vec<&Channel> =
                    coded_targets.iter().map(|&(i, _)| &local_pool[i]).collect();
                decode_channel_rect(
                    &refs,
                    pos,
                    (0, 0, w, h),
                    stream_id,
                    &header,
                    tree,
                    &mut reader,
                    br,
                    &mut out,
                )?;
            }
            local_pool[idx].data.copy_from_slice(&out);
        }
        reader.reclaim_window(lz77_window);
        reader.check_final_state(&tree.histograms)?;
        run_inverse_steps(&mut local_pool, &local_steps)?;
        // Copy target rects back into the main buffers.
        for (t, &(idx, rect)) in targets.iter().enumerate() {
            let src = &local_pool[t].data;
            let (gx0, gy0, w, h) = rect;
            let full_w = buffers[idx].info.size.0;
            for y in 0..h {
                buffers[idx].data[(gy0 + y) * full_w + gx0..(gy0 + y) * full_w + gx0 + w]
                    .copy_from_slice(&src[y * w..y * w + w]);
            }
        }
    } else {
        // No per-group clones: decode each rect through borrowed
        // references to the shared buffers (channel index/property 0 and
        // the reference-channel set are positions within `coded_targets`,
        // exactly like the previous cloned snapshot slice), then write
        // the rect back in place.
        for (pos, &(idx, rect)) in coded_targets.iter().enumerate() {
            let (gx0, gy0, w, h) = rect;
            if w == 0 || h == 0 {
                continue;
            }
            let mut out = vec![0i32; w * h];
            {
                let refs: Vec<&Channel> = coded_targets.iter().map(|&(i, _)| &buffers[i]).collect();
                decode_channel_rect(
                    &refs,
                    pos,
                    rect,
                    stream_id,
                    &header,
                    tree,
                    &mut reader,
                    br,
                    &mut out,
                )?;
            }
            let full_w = buffers[idx].info.size.0;
            for y in 0..h {
                buffers[idx].data[(gy0 + y) * full_w + gx0..(gy0 + y) * full_w + gx0 + w]
                    .copy_from_slice(&out[y * w..y * w + w]);
            }
        }
        reader.reclaim_window(lz77_window);
        reader.check_final_state(&tree.histograms)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::similar_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "golden-sequence test mirrors reference random draws (non-negative LCG outputs)"
)]
mod wp_tests {
    use super::*;

    /// Annex H.6.2 odd-rounding pin: `(b, a, n) = (0, 8, 9)` must clamp to
    /// `-2` (pre-fix returned `-3`, yielding `second = 10 > n = 9`), and the
    /// function must stay anti-symmetric under negation.
    #[test]
    fn smooth_tendency_increasing_odd_clamp_pinned() {
        assert_eq!(smooth_tendency(0, 8, 9), -2);
        for b in -16..=16 {
            for a in -16..=16 {
                for n in -16..=16 {
                    assert_eq!(
                        smooth_tendency(b, a, n),
                        -smooth_tendency(-b, -a, -n),
                        "anti-symmetry violated for ({b}, {a}, {n})"
                    );
                }
            }
        }
    }

    // Golden sequence from the reference weighted predictor (libjxl):
    // same random inputs must produce the same predictions/properties.
    #[test]
    fn weighted_predictor_golden_sequence() -> Result<()> {
        struct SimpleRandom {
            out: i64,
        }
        impl SimpleRandom {
            fn next(&mut self) -> i64 {
                self.out = self.out * 48271 % 0x7fff_ffff;
                self.out
            }
        }
        let mut rng = SimpleRandom { out: 1 };
        // Random header params drawn first, as in the reference test.
        let p1c = (rng.next() % 32) as u32;
        let p2c = (rng.next() % 32) as u32;
        let p3ca = (rng.next() % 32) as u32;
        let p3cb = (rng.next() % 32) as u32;
        let p3cc = (rng.next() % 32) as u32;
        let p3cd = (rng.next() % 32) as u32;
        let p3ce = (rng.next() % 32) as u32;
        let w0 = (rng.next() % 16) as u32;
        let w1 = (rng.next() % 16) as u32;
        let w2 = (rng.next() % 16) as u32;
        let w3 = (rng.next() % 16) as u32;
        let header = WeightedHeader {
            p1c,
            p2c,
            p3ca,
            p3cb,
            p3cc,
            p3cd,
            p3ce,
            w0,
            w1,
            w2,
            w3,
        };
        let mut state = WeightedPredictor::new(&header, 8)?;
        let step = |rng: &mut SimpleRandom, state: &mut WeightedPredictor| {
            let x = (rng.next() as usize) % 8;
            let y = (rng.next() as usize) % 8;
            let data = PredictionData {
                top: (rng.next() as i32) % 256,
                left: (rng.next() as i32) % 256,
                topright: (rng.next() as i32) % 256,
                topleft: (rng.next() as i32) % 256,
                toptop: (rng.next() as i32) % 256,
                ..PredictionData::default()
            };
            let res = state.predict_and_property((x, y), &data);
            state.update_errors((rng.next() % 256) as i32, (x, y));
            res
        };
        assert_eq!(step(&mut rng, &mut state), (135, 0));
        assert_eq!(step(&mut rng, &mut state), (110, -60));
        assert_eq!(step(&mut rng, &mut state), (165, 0));
        assert_eq!(step(&mut rng, &mut state), (153, -60));
        Ok(())
    }
}
