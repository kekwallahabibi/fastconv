//! Modular frame channel buffers, group headers, and forward transforms
//! (RCT, palette, and smooth-tendency Haar squeeze) per ISO/IEC 18181-1 Annex H.

use std::collections::HashMap;

use crate::bit_writer::{BitWriter, U2s};
use crate::error::{EncodeError, Result, try_clone_slice, try_reserve_exact, try_vec_filled};

/// Maximum number of unique colours encoded with a single palette transform.
pub const MAX_PALETTE_COLORS: usize = 256;

/// One planar Modular channel buffer stored row-major as `i32` samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModularChannel {
    pub width: usize,
    pub height: usize,
    /// `(hshift, vshift)` relative to full frame resolution, or `None` for meta channels.
    pub shift: Option<(usize, usize)>,
    pub data: Vec<i32>,
}

impl ModularChannel {
    /// Allocates a zeroed channel with checked sizing and fallible reservation.
    ///
    /// # Errors
    /// Returns [`EncodeError::SizeOverflow`] or [`EncodeError::OutOfMemory`].
    pub fn try_new(width: usize, height: usize, shift: Option<(usize, usize)>) -> Result<Self> {
        let len = width.checked_mul(height).ok_or(EncodeError::SizeOverflow)?;
        let data = try_vec_filled(len, 0i32, "modular channel")?;
        Ok(Self {
            width,
            height,
            shift,
            data,
        })
    }

    /// Whether this channel holds transform metadata (for example a palette table).
    #[must_use]
    pub const fn is_meta(&self) -> bool {
        self.shift.is_none()
    }

    /// Whether this channel is coded in section 0 (`LfGlobal`) instead of per-group streams.
    #[must_use]
    pub const fn is_meta_or_small(&self, group_dim: usize) -> bool {
        self.is_meta() || (self.width <= group_dim && self.height <= group_dim)
    }

    /// Minimum shift across axes for non-meta channels.
    #[must_use]
    pub const fn shift_min(&self) -> Option<usize> {
        match self.shift {
            Some((hs, vs)) => Some(if hs < vs { hs } else { vs }),
            None => None,
        }
    }

    /// Byte footprint of this channel's `i32` sample storage.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.data.len().saturating_mul(std::mem::size_of::<i32>())
    }
}

/// Weighted-predictor parameters serialized in Modular group headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightedHeader {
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
    fn write(self, bw: &mut BitWriter) -> Result<()> {
        // Fields are 5 bits (parameters) and 4 bits (weights); reject
        // out-of-range values instead of letting write_bits truncate them.
        let params = [
            self.p1c, self.p2c, self.p3ca, self.p3cb, self.p3cc, self.p3cd, self.p3ce,
        ];
        if params.iter().any(|&v| v > 31)
            || [self.w0, self.w1, self.w2, self.w3].iter().any(|&v| v > 15)
        {
            return Err(EncodeError::UnrepresentableValue(
                "weighted predictor parameter out of range",
            ));
        }
        if self == Self::default() {
            bw.write_bool(true);
            return bw.check();
        }
        bw.write_bool(false);
        for val in params {
            bw.write_bits(u64::from(val), 5);
        }
        for val in [self.w0, self.w1, self.w2, self.w3] {
            bw.write_bits(u64::from(val), 4);
        }
        bw.check()
    }
}

/// Parameters for one horizontal or vertical Haar squeeze step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SqueezeParams {
    pub horizontal: bool,
    pub in_place: bool,
    pub begin_channel: u32,
    pub num_channels: u32,
}

impl SqueezeParams {
    fn write(self, bw: &mut BitWriter) -> Result<()> {
        bw.write_bool(self.horizontal);
        bw.write_bool(self.in_place);
        bw.write_u2s(
            self.begin_channel,
            &[
                U2s::Bits(3),
                U2s::BitsOffset { n: 6, off: 8 },
                U2s::BitsOffset { n: 10, off: 72 },
                U2s::BitsOffset { n: 13, off: 1096 },
            ],
        )?;
        bw.write_u2s(
            self.num_channels,
            &[
                U2s::Val(1),
                U2s::Val(2),
                U2s::Val(3),
                U2s::BitsOffset { n: 4, off: 4 },
            ],
        )
    }
}

/// Modular transform descriptor matching ISO/IEC 18181-1 Annex H.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransformSpec {
    Rct {
        begin_channel: u32,
        rct_type: u32,
    },
    Palette {
        begin_channel: u32,
        num_channels: u32,
        num_colors: u32,
        num_deltas: u32,
        predictor_id: u32,
    },
    Squeeze {
        params: Vec<SqueezeParams>,
    },
}

impl TransformSpec {
    /// Serializes this transform entry inside a Modular `GroupHeader`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid transform parameters or writer limits.
    pub fn write(&self, bw: &mut BitWriter) -> Result<()> {
        let channel_coder = [
            U2s::Bits(3),
            U2s::BitsOffset { n: 6, off: 8 },
            U2s::BitsOffset { n: 10, off: 72 },
            U2s::BitsOffset { n: 13, off: 1096 },
        ];
        match self {
            Self::Rct {
                begin_channel,
                rct_type,
            } => {
                if *rct_type >= 42 {
                    return Err(EncodeError::UnrepresentableValue("RCT type >= 42"));
                }
                bw.write_bits(0, 2);
                bw.write_u2s(*begin_channel, &channel_coder)?;
                bw.write_u2s(
                    *rct_type,
                    &[
                        U2s::Val(6),
                        U2s::Bits(2),
                        U2s::BitsOffset { n: 4, off: 2 },
                        U2s::BitsOffset { n: 6, off: 10 },
                    ],
                )
            }
            Self::Palette {
                begin_channel,
                num_channels,
                num_colors,
                num_deltas,
                predictor_id,
            } => {
                if *predictor_id >= 14 {
                    return Err(EncodeError::UnrepresentableValue("palette predictor_id"));
                }
                bw.write_bits(1, 2);
                bw.write_u2s(*begin_channel, &channel_coder)?;
                bw.write_u2s(
                    *num_channels,
                    &[
                        U2s::Val(1),
                        U2s::Val(3),
                        U2s::Val(4),
                        U2s::BitsOffset { n: 13, off: 1 },
                    ],
                )?;
                bw.write_u2s(
                    *num_colors,
                    &[
                        U2s::Bits(8),
                        U2s::BitsOffset { n: 10, off: 256 },
                        U2s::BitsOffset { n: 12, off: 1280 },
                        U2s::BitsOffset { n: 16, off: 5376 },
                    ],
                )?;
                bw.write_u2s(
                    *num_deltas,
                    &[
                        U2s::Val(0),
                        U2s::BitsOffset { n: 8, off: 1 },
                        U2s::BitsOffset { n: 10, off: 257 },
                        U2s::BitsOffset { n: 16, off: 1281 },
                    ],
                )?;
                bw.write_bits(u64::from(*predictor_id), 4);
                bw.check()
            }
            Self::Squeeze { params } => {
                let count = u32::try_from(params.len())
                    .map_err(|_| EncodeError::UnrepresentableValue("squeeze count"))?;
                // u2S tiers represent at most 41 + 255 = 296.
                if count > 296 {
                    return Err(EncodeError::LimitExceeded("squeeze step count"));
                }
                bw.write_bits(2, 2);
                bw.write_u2s(
                    count,
                    &[
                        U2s::Val(0),
                        U2s::BitsOffset { n: 4, off: 1 },
                        U2s::BitsOffset { n: 6, off: 9 },
                        U2s::BitsOffset { n: 8, off: 41 },
                    ],
                )?;
                for step in params {
                    step.write(bw)?;
                }
                bw.check()
            }
        }
    }
}

/// Modular global or per-group header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupHeader {
    pub use_global_tree: bool,
    pub wp_header: WeightedHeader,
    pub transforms: Vec<TransformSpec>,
}

impl GroupHeader {
    /// Standard group header referencing the global MA tree with no local transforms.
    #[must_use]
    pub fn global_tree_only() -> Self {
        Self {
            use_global_tree: true,
            wp_header: WeightedHeader::default(),
            transforms: Vec::new(),
        }
    }

    /// Serializes this group header to `bw`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on invalid transform count/parameters or writer limits.
    pub fn write(&self, bw: &mut BitWriter) -> Result<()> {
        let count = u32::try_from(self.transforms.len())
            .map_err(|_| EncodeError::UnrepresentableValue("transform count"))?;
        if count > 512 {
            return Err(EncodeError::LimitExceeded("modular transform count"));
        }
        bw.write_bool(self.use_global_tree);
        self.wp_header.write(bw)?;
        bw.write_u2s(
            count,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::BitsOffset { n: 4, off: 2 },
                U2s::BitsOffset { n: 8, off: 18 },
            ],
        )?;
        for transform in &self.transforms {
            transform.write(bw)?;
        }
        bw.check()
    }
}

// ---------------------------------------------------------------------------
// Forward RCT (reversible colour transforms)
// ---------------------------------------------------------------------------

/// Supported fast forward RCT presets.
///
/// Discriminants match the exact ISO/IEC 18181-1 `rct_type` values:
/// - `Identity` = `0` (`op = 0, perm = 0`, coded `[R, G, B]`).
/// - `YCoCgR` = `6` (`op = 6, perm = 0`, coded `[Y, Co, Cg]`).
/// - `GreenSub` = `10` (`op = 3, perm = 1`, coded `[G, B - G, R - G]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RctType {
    Identity = 0,
    YCoCgR = 6,
    GreenSub = 10,
}

/// Applies the selected forward RCT in-place to `channels[0..3]`.
///
/// # Errors
/// Returns [`EncodeError`] if fewer than 3 channels exist or sizes differ.
pub fn apply_rct_forward(channels: &mut [ModularChannel], rct: RctType) -> Result<()> {
    if channels.len() < 3 {
        return Err(EncodeError::InvalidConfig("RCT requires 3 colour channels"));
    }
    let len = channels[0].data.len();
    if channels[1].data.len() != len || channels[2].data.len() != len {
        return Err(EncodeError::InvalidConfig("RCT channel size mismatch"));
    }
    if rct == RctType::Identity {
        return Ok(());
    }
    let [c0, c1, c2, ..] = channels else {
        return Err(EncodeError::InvalidConfig("RCT requires 3 colour channels"));
    };
    for i in 0..len {
        let red = c0.data[i];
        let green = c1.data[i];
        let blue = c2.data[i];
        let (out0, out1, out2) = match rct {
            RctType::Identity => (red, green, blue),
            RctType::YCoCgR => {
                // Exact inverse of decoder: y=v0-(v2>>1), g=v2+y, b=y-(v1>>1), r=v1+b.
                let co = red.wrapping_sub(blue);
                let tmp = blue.wrapping_add(co >> 1);
                let cg = green.wrapping_sub(tmp);
                let luma = tmp.wrapping_add(cg >> 1);
                (luma, co, cg)
            }
            RctType::GreenSub => {
                // Exact inverse of decoder op=3, perm=1: [v2+v0, v0, v1+v0] = [r, g, b].
                (green, blue.wrapping_sub(green), red.wrapping_sub(green))
            }
        };
        c0.data[i] = out0;
        c1.data[i] = out1;
        c2.data[i] = out2;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Forward Palette
// ---------------------------------------------------------------------------

/// Attempts to replace `channels[0..num_channels]` with a palette meta channel
/// (`num_colors x num_channels`, `shift = None`) followed by an index channel.
///
/// Returns `Ok(None)` when the image contains more than `max_colors` unique tuples
/// or when palette coding is not applicable.
///
/// # Errors
/// Returns [`EncodeError`] on allocation failure or size overflow.
pub fn try_build_palette(
    channels: &[ModularChannel],
    num_channels: usize,
    max_colors: usize,
    max_working_bytes: usize,
) -> Result<Option<(Vec<ModularChannel>, TransformSpec)>> {
    if num_channels == 0 || num_channels > 4 || channels.len() != num_channels {
        return Ok(None);
    }
    let width = channels[0].width;
    let height = channels[0].height;
    let count = width.checked_mul(height).ok_or(EncodeError::SizeOverflow)?;
    if count == 0
        || channels
            .iter()
            .any(|c| c.width != width || c.height != height)
    {
        return Ok(None);
    }
    let cap_colors = max_colors.min(MAX_PALETTE_COLORS);
    if cap_colors == 0 {
        return Ok(None);
    }
    // Palette is optional: shrink the colour cap to what fits the remaining
    // budget (caller-live channels + index buffer + per-colour allowance
    // covering the palette table, colour list, and both hash maps) instead
    // of failing the whole encode. Zero affordable colours means no palette.
    let channels_bytes = channels
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.byte_len()))
        .ok_or(EncodeError::SizeOverflow)?;
    let index_bytes = count
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or(EncodeError::SizeOverflow)?;
    let per_color = num_channels
        .checked_mul(std::mem::size_of::<i32>())
        .and_then(|n| n.checked_add(16 + 96))
        .ok_or(EncodeError::SizeOverflow)?;
    let Some(remaining) = max_working_bytes
        .checked_sub(channels_bytes)
        .and_then(|n| n.checked_sub(index_bytes))
    else {
        return Ok(None);
    };
    let cap_colors = cap_colors.min(remaining / per_color);
    if cap_colors == 0 {
        return Ok(None);
    }

    let mut map: HashMap<[i32; 4], usize> = HashMap::new();
    let mut colors: Vec<[i32; 4]> = Vec::new();
    for i in 0..count {
        let mut tuple = [0i32; 4];
        for (slot, channel) in tuple.iter_mut().zip(channels.iter().take(num_channels)) {
            *slot = channel.data[i];
        }
        if !map.contains_key(&tuple) {
            if colors.len() >= cap_colors {
                return Ok(None);
            }
            let idx = colors.len();
            map.try_reserve(1)
                .map_err(|_| EncodeError::OutOfMemory("palette map"))?;
            colors
                .try_reserve(1)
                .map_err(|_| EncodeError::OutOfMemory("palette table"))?;
            map.insert(tuple, idx);
            colors.push(tuple);
        }
    }

    // Sort palette entries by luminance-like order so row prediction in the
    // palette meta channel stays smooth.
    colors.sort_unstable_by_key(|c| (c[1], c[0], c[2], c[3]));
    let mut remap: HashMap<[i32; 4], i32> = HashMap::new();
    remap
        .try_reserve(colors.len())
        .map_err(|_| EncodeError::OutOfMemory("palette remap"))?;
    for (idx, &tuple) in colors.iter().enumerate() {
        let idx_i32 =
            i32::try_from(idx).map_err(|_| EncodeError::UnrepresentableValue("palette index"))?;
        remap.insert(tuple, idx_i32);
    }

    let num_colors = colors.len();
    let mut pal = ModularChannel::try_new(num_colors, num_channels, None)?;
    for (idx, tuple) in colors.iter().enumerate() {
        for (ch, &val) in tuple.iter().take(num_channels).enumerate() {
            pal.data[ch * num_colors + idx] = val;
        }
    }

    let mut indices = ModularChannel::try_new(width, height, Some((0, 0)))?;
    for i in 0..count {
        let mut tuple = [0i32; 4];
        for (slot, channel) in tuple.iter_mut().zip(channels.iter().take(num_channels)) {
            *slot = channel.data[i];
        }
        let idx = *remap
            .get(&tuple)
            .ok_or(EncodeError::InvalidConfig("palette remap missing entry"))?;
        indices.data[i] = idx;
    }

    let spec = TransformSpec::Palette {
        begin_channel: 0,
        num_channels: u32::try_from(num_channels)
            .map_err(|_| EncodeError::UnrepresentableValue("palette channel count"))?,
        num_colors: u32::try_from(num_colors)
            .map_err(|_| EncodeError::UnrepresentableValue("palette color count"))?,
        num_deltas: 0,
        predictor_id: 0,
    };
    Ok(Some((vec![pal, indices], spec)))
}

// ---------------------------------------------------------------------------
// Forward Haar smooth-tendency Squeeze
// ---------------------------------------------------------------------------

/// Spec smooth-tendency lifting correction (`b` = previous odd, `a` = avg, `n` = next avg).
const fn smooth_tendency(prev_b: i64, avg: i64, next_avg: i64) -> i64 {
    if prev_b >= avg && avg >= next_avg {
        let mut diff = (4 * prev_b - 3 * next_avg - avg + 6) / 12;
        if diff - (diff & 1) > 2 * (prev_b - avg) {
            diff = 2 * (prev_b - avg) + 1;
        }
        if diff + (diff & 1) > 2 * (avg - next_avg) {
            diff = 2 * (avg - next_avg);
        }
        diff
    } else if prev_b <= avg && avg <= next_avg {
        let mut diff = (4 * prev_b - 3 * next_avg - avg - 6) / 12;
        if diff + (diff & 1) < 2 * (prev_b - avg) {
            diff = 2 * (prev_b - avg) - 1;
        }
        if diff - (diff & 1) < 2 * (avg - next_avg) {
            diff = 2 * (avg - next_avg);
        }
        diff
    } else {
        0
    }
}

/// Exact forward inverse of `InvSqueeze` (`first = avg + diff / 2`).
#[allow(
    clippy::cast_possible_truncation,
    reason = "samples originate from bounded integer image channels"
)]
const fn squeeze_pair_avg_diff(even: i32, odd: i32) -> (i32, i64) {
    let diff = even as i64 - odd as i64;
    let avg = even as i64 - diff / 2;
    (avg as i32, diff)
}

/// Applies one horizontal squeeze step to `src`, returning `(avg, residual)`.
///
/// # Errors
/// Returns [`EncodeError`] on overflow or allocation failure.
pub fn hsqueeze_forward(src: &ModularChannel) -> Result<(ModularChannel, ModularChannel)> {
    let (w, h) = (src.width, src.height);
    let (hs, vs) = src.shift.unwrap_or((0, 0));
    let avg_w = w.div_ceil(2);
    let res_w = w / 2;
    let has_tail = (w & 1) == 1;
    let mut avg = ModularChannel::try_new(avg_w, h, Some((hs + 1, vs)))?;
    let mut res = ModularChannel::try_new(res_w, h, Some((hs + 1, vs)))?;
    let mut diffs = try_vec_filled(res_w, 0i64, "hsqueeze diffs")?;
    let mut odds = try_vec_filled(res_w, 0i64, "hsqueeze odds")?;
    for y in 0..h {
        for x in 0..res_w {
            let even = src.data[y * w + 2 * x];
            let odd = src.data[y * w + 2 * x + 1];
            let (a, d) = squeeze_pair_avg_diff(even, odd);
            avg.data[y * avg_w + x] = a;
            diffs[x] = d;
            odds[x] = i64::from(odd);
        }
        if has_tail {
            avg.data[y * avg_w + res_w] = src.data[y * w + 2 * res_w];
        }
        for x in 0..res_w {
            let next_avg = if x + 1 < avg_w {
                i64::from(avg.data[y * avg_w + x + 1])
            } else {
                i64::from(avg.data[y * avg_w + x])
            };
            let prev_b = if x == 0 {
                i64::from(avg.data[y * avg_w])
            } else {
                odds[x - 1]
            };
            let cur_avg = i64::from(avg.data[y * avg_w + x]);
            let r = diffs[x] - smooth_tendency(prev_b, cur_avg, next_avg);
            res.data[y * res_w + x] =
                i32::try_from(r).map_err(|_| EncodeError::UnrepresentableValue("hsqueeze res"))?;
        }
    }
    Ok((avg, res))
}

/// Applies one vertical squeeze step to `src`, returning `(avg, residual)`.
///
/// # Errors
/// Returns [`EncodeError`] on overflow or allocation failure.
pub fn vsqueeze_forward(src: &ModularChannel) -> Result<(ModularChannel, ModularChannel)> {
    let (w, h) = (src.width, src.height);
    let (hs, vs) = src.shift.unwrap_or((0, 0));
    let avg_h = h.div_ceil(2);
    let res_h = h / 2;
    let has_tail = (h & 1) == 1;
    let mut avg = ModularChannel::try_new(w, avg_h, Some((hs, vs + 1)))?;
    let mut res = ModularChannel::try_new(w, res_h, Some((hs, vs + 1)))?;
    let mut diffs = try_vec_filled(w, 0i64, "vsqueeze diffs")?;
    let mut prev_odds = try_vec_filled(w, 0i64, "vsqueeze prev_odds")?;
    for y in 0..res_h {
        for x in 0..w {
            let even = src.data[(2 * y) * w + x];
            let odd = src.data[(2 * y + 1) * w + x];
            let (a, _) = squeeze_pair_avg_diff(even, odd);
            avg.data[y * w + x] = a;
        }
    }
    if has_tail {
        for x in 0..w {
            avg.data[res_h * w + x] = src.data[(2 * res_h) * w + x];
        }
    }
    for y in 0..res_h {
        for x in 0..w {
            let even = src.data[(2 * y) * w + x];
            let odd = src.data[(2 * y + 1) * w + x];
            let (_, d) = squeeze_pair_avg_diff(even, odd);
            diffs[x] = d;
            let cur_avg = i64::from(avg.data[y * w + x]);
            let next_avg = if y + 1 < avg_h {
                i64::from(avg.data[(y + 1) * w + x])
            } else {
                cur_avg
            };
            let prev_b = if y == 0 { cur_avg } else { prev_odds[x] };
            let r = diffs[x] - smooth_tendency(prev_b, cur_avg, next_avg);
            res.data[y * w + x] =
                i32::try_from(r).map_err(|_| EncodeError::UnrepresentableValue("vsqueeze res"))?;
            prev_odds[x] = i64::from(odd);
        }
    }
    Ok((avg, res))
}

/// Applies explicit H/V squeeze steps in-place to `channels`, returning the
/// matching `TransformSpec::Squeeze`.
///
/// Matches the decoder's `meta_apply` insertion rules verbatim (`in_place = true`
/// places residual right after the squeezed channel span, `in_place = false`
/// appends residuals at the end).
///
/// # Errors
/// Returns [`EncodeError`] on invalid ranges, overflow, or allocation failure.
pub fn apply_squeeze_forward(
    channels: &mut Vec<ModularChannel>,
    steps: &[SqueezeParams],
) -> Result<TransformSpec> {
    if steps.len() > 296 {
        return Err(EncodeError::LimitExceeded("squeeze step count"));
    }
    for &step in steps {
        let begin = step.begin_channel as usize;
        let num = step.num_channels as usize;
        let end = begin.checked_add(num).ok_or(EncodeError::SizeOverflow)?;
        if end > channels.len() || num == 0 {
            return Err(EncodeError::InvalidConfig("squeeze channel range"));
        }
        // Validate every target before mutating any channel, so an error
        // never leaves a partially squeezed channel list behind.
        for channel in &channels[begin..end] {
            if step.horizontal && channel.width <= 1 {
                return Err(EncodeError::InvalidConfig("hsqueeze width <= 1"));
            }
            if !step.horizontal && channel.height <= 1 {
                return Err(EncodeError::InvalidConfig("vsqueeze height <= 1"));
            }
        }
        // Stage every (avg, residual) pair first; only commit once all
        // targets succeeded, so an UnrepresentableValue/OOM on a later
        // channel never loses earlier channels' original samples.
        let mut staged: Vec<(ModularChannel, ModularChannel)> = Vec::new();
        try_reserve_exact(&mut staged, num, "squeeze staged")?;
        for channel in &channels[begin..end] {
            let pair = if step.horizontal {
                hsqueeze_forward(channel)?
            } else {
                vsqueeze_forward(channel)?
            };
            staged.push(pair);
        }
        let mut residuals: Vec<ModularChannel> = Vec::new();
        try_reserve_exact(&mut residuals, num, "squeeze residuals")?;
        for (channel, (avg, res)) in channels[begin..end].iter_mut().zip(staged) {
            *channel = avg;
            residuals.push(res);
        }
        let insert_base = if step.in_place { end } else { channels.len() };
        for (offset, res) in residuals.into_iter().enumerate() {
            channels.insert(insert_base + offset, res);
        }
    }
    Ok(TransformSpec::Squeeze {
        params: try_clone_slice(steps, "squeeze params")?,
    })
}

/// Generates explicit multi-level H+V squeeze steps down to `min_shift` levels
/// (capped at `max_pairs` pairs), skipping axes already at size 1.
#[must_use]
pub fn build_squeeze_steps(channels: &[ModularChannel], max_pairs: usize) -> Vec<SqueezeParams> {
    let first_non_meta = channels.iter().position(|c| !c.is_meta());
    let Some(begin) = first_non_meta else {
        return Vec::new();
    };
    let num = channels.len() - begin;
    if num == 0 {
        return Vec::new();
    }
    let (mut w, mut h) = (channels[begin].width, channels[begin].height);
    if channels[begin..]
        .iter()
        .any(|c| c.width != w || c.height != h || c.is_meta())
    {
        return Vec::new();
    }
    let (Ok(begin_u32), Ok(num_u32)) = (u32::try_from(begin), u32::try_from(num)) else {
        return Vec::new();
    };
    let mut steps = Vec::new();
    for _ in 0..max_pairs {
        if w > 1 {
            steps.push(SqueezeParams {
                horizontal: true,
                in_place: true,
                begin_channel: begin_u32,
                num_channels: num_u32,
            });
            w = w.div_ceil(2);
        }
        if h > 1 {
            steps.push(SqueezeParams {
                horizontal: false,
                in_place: true,
                begin_channel: begin_u32,
                num_channels: num_u32,
            });
            h = h.div_ceil(2);
        }
    }
    steps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_header_rejects_out_of_range_fields() {
        let mut bw = BitWriter::new(1024);
        let bad = WeightedHeader {
            p1c: 32,
            ..WeightedHeader::default()
        };
        assert!(matches!(
            bad.write(&mut bw),
            Err(EncodeError::UnrepresentableValue(_))
        ));
        let bad_w = WeightedHeader {
            w0: 16,
            ..WeightedHeader::default()
        };
        assert!(matches!(
            bad_w.write(&mut bw),
            Err(EncodeError::UnrepresentableValue(_))
        ));
        assert!(WeightedHeader::default().write(&mut bw).is_ok());
    }

    #[test]
    fn squeeze_failure_leaves_channels_untouched() -> Result<()> {
        let mut first = ModularChannel::try_new(2, 1, Some((0, 0)))?;
        first.data = vec![2, 0];
        let mut second = ModularChannel::try_new(2, 1, Some((0, 0)))?;
        second.data = vec![i32::MAX, i32::MIN];
        let mut channels = vec![first, second];
        let steps = [SqueezeParams {
            horizontal: true,
            in_place: true,
            begin_channel: 0,
            num_channels: 2,
        }];
        assert!(apply_squeeze_forward(&mut channels, &steps).is_err());
        assert_eq!(channels[0].data, vec![2, 0]);
        assert_eq!(channels[1].data, vec![i32::MAX, i32::MIN]);
        assert_eq!(channels.len(), 2);
        Ok(())
    }
}
