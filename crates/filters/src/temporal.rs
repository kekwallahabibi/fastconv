//! Drift-free, allocation-free temporal frame clock for streaming video.
//!
//! All timeline arithmetic is exact rational (`u128`) so a long stream never
//! accumulates floating-point phase slip. The clock keeps only O(1) scalar
//! state per stream and each [`TemporalFrameClock::next_frame`] call emits a
//! small, copyable [`FrameEmission`] describing which output frames the caller
//! must produce (0 for a drop, `n > 1` for a duplication) and their exact
//! presentation timing.

use std::fmt;

use fastconv_domain::filters::TargetFps;
use fastconv_domain::{SpeedFactor, TemporalFilter};

/// Largest denominator accepted by the `f64`-to-rational converter. This is
/// deliberately generous so NTSC rates (`30000/1001`, `24000/1001`) and tiny
/// speeds (`1e-6`) convert exactly while keeping the arithmetic bounded.
pub const MAX_RATIONAL_DEN: u64 = 1_000_000;
/// Hard cap on frames duplicated from a single source frame.
pub const MAX_DUPLICATES_PER_FRAME: u32 = 10_000;
/// Hard cap on the total number of output frames of one stream.
pub const MAX_TOTAL_OUTPUT_FRAMES: u64 = 100_000_000;

/// Failure raised while constructing or advancing a temporal frame clock.
#[derive(Debug, Clone, PartialEq)]
pub enum TemporalError {
    /// An input rate was zero, negative or non-finite.
    InvalidRate { value: f64 },
    /// A rational had a zero denominator.
    ZeroDenominator,
    /// A rational numerator or denominator did not fit in `u32`.
    OutOfRange { value: String },
    /// An arithmetic intermediate overflowed `u128`.
    Overflow { reason: String },
    /// One source frame tried to produce more than [`MAX_DUPLICATES_PER_FRAME`]
    /// output frames (a hostile rate ratio, not a real filter).
    DuplicateCapExceeded { count: u128 },
    /// The stream exceeded [`MAX_TOTAL_OUTPUT_FRAMES`].
    TotalFramesCapExceeded { count: u64 },
}

impl fmt::Display for TemporalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRate { value } => {
                write!(f, "rate must be finite and positive, got {value}")
            }
            Self::ZeroDenominator => f.write_str("rational frame rate has a zero denominator"),
            Self::OutOfRange { value } => write!(f, "rational value '{value}' does not fit in u32"),
            Self::Overflow { reason } => write!(f, "temporal arithmetic overflow: {reason}"),
            Self::DuplicateCapExceeded { count } => write!(
                f,
                "temporal filter would emit {count} frames from one source frame (cap {MAX_DUPLICATES_PER_FRAME})"
            ),
            Self::TotalFramesCapExceeded { count } => write!(
                f,
                "temporal filter would emit more than {MAX_TOTAL_OUTPUT_FRAMES} frames (reached {count})"
            ),
        }
    }
}

impl std::error::Error for TemporalError {}

impl From<fastconv_domain::FilterError> for TemporalError {
    fn from(err: fastconv_domain::FilterError) -> Self {
        Self::OutOfRange {
            value: err.to_string(),
        }
    }
}

/// A validated, GCD-reduced positive rational frame rate (or speed factor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RationalFps {
    num: u32,
    den: u32,
}

impl RationalFps {
    /// Builds a reduced rational, rejecting zero/invalid components.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError::ZeroDenominator`] for `den == 0`,
    /// [`TemporalError::InvalidRate`] for `num == 0`, and
    /// [`TemporalError::OutOfRange`] when a component does not fit in `u32`.
    pub fn new(num: u32, den: u32) -> Result<Self, TemporalError> {
        if den == 0 {
            return Err(TemporalError::ZeroDenominator);
        }
        if num == 0 {
            return Err(TemporalError::InvalidRate { value: 0.0 });
        }
        let divisor = gcd(num, den);
        let num = num / divisor;
        let den = den / divisor;
        if num == 0 || den == 0 {
            return Err(TemporalError::OutOfRange {
                value: format!("{num}/{den}"),
            });
        }
        Ok(Self { num, den })
    }

    /// Converts a finite positive `f64` to the closest reduced rational whose
    /// denominator is at most [`MAX_RATIONAL_DEN`], using a bounded continued
    /// fraction. `29.97` becomes `2997/100`, `30000/1001` stays exact, and
    /// `1e-6` becomes `1/1000000`.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError::InvalidRate`] for non-finite or non-positive
    /// input and [`TemporalError::OutOfRange`] when no representable convergent
    /// can be found within the bounds.
    pub fn from_f64(value: f64) -> Result<Self, TemporalError> {
        if !value.is_finite() || value <= 0.0 {
            return Err(TemporalError::InvalidRate { value });
        }
        // Reject unrepresentable magnitudes instead of silently clamping them
        // to the largest u32; a clamped rate would change the timeline.
        let max_f64 = f64::from(u32::MAX);
        if value > max_f64 {
            return Err(TemporalError::OutOfRange {
                value: format!("{value}"),
            });
        }
        let max_num = u128::from(u32::MAX);
        let max_den = u128::from(MAX_RATIONAL_DEN);
        let mut h_prev = 1_u128; // h_{-1}
        let mut h_prevprev = 0_u128; // h_{-2}
        let mut k_prev = 0_u128; // k_{-1}
        let mut k_prevprev = 1_u128; // k_{-2}
        let mut x = value;
        let mut best_num = 0_u128;
        let mut best_den = 1_u128;
        for _ in 0..64 {
            let rounded = x.round();
            // A convergent term is almost always an integer; snapping a value
            // that is within a relative 1e-9 of one is what makes `1e-6`
            // resolve to exactly `1/1000000` instead of `1/999999`.
            let term_f = if (x - rounded).abs() <= (rounded.abs().max(1.0)) * 1e-9 {
                rounded
            } else {
                x.floor()
            };
            if !term_f.is_finite() || term_f < 0.0 {
                break;
            }
            if term_f > max_f64 {
                // A term above u32::MAX is either an unrepresentable rate or a
                // sub-precision residual after an exact convergent was found.
                // Only the former is an error; the latter just ends the search.
                if best_num == 0 || best_den == 0 {
                    return Err(TemporalError::OutOfRange {
                        value: format!("{term_f}"),
                    });
                }
                break;
            }
            let term = f64_to_u128(term_f).min(u128::from(u32::MAX));
            let Some(h) = term
                .checked_mul(h_prev)
                .and_then(|v| v.checked_add(h_prevprev))
            else {
                break;
            };
            let Some(k) = term
                .checked_mul(k_prev)
                .and_then(|v| v.checked_add(k_prevprev))
            else {
                break;
            };
            if h > max_num || k > max_den {
                // The next convergent is out of bounds, but an intermediate
                // fraction from this term may still represent `value` better
                // than anything seen so far (e.g. 1000001/1000000 for
                // 1 + 2^-20, whose next convergent is 1048577/1048576).
                if let Some((num, den)) = bounded_intermediate(
                    term, h_prev, h_prevprev, k_prev, k_prevprev, max_num, max_den,
                ) && is_closer_to(num, den, value, best_num, best_den)
                {
                    best_num = num;
                    best_den = den;
                }
                break;
            }
            best_num = h;
            best_den = k;
            h_prevprev = h_prev;
            h_prev = h;
            k_prevprev = k_prev;
            k_prev = k;
            let fraction = x - term_f;
            if fraction.abs() <= f64::EPSILON * x.abs().max(1.0) {
                break;
            }
            let next = 1.0 / fraction;
            if !next.is_finite() {
                break;
            }
            x = next;
        }
        if best_num == 0 || best_den == 0 {
            return Err(TemporalError::OutOfRange {
                value: format!("{value}"),
            });
        }
        let num = u32::try_from(best_num).map_err(|_| TemporalError::OutOfRange {
            value: format!("{best_num}"),
        })?;
        let den = u32::try_from(best_den).map_err(|_| TemporalError::OutOfRange {
            value: format!("{best_den}"),
        })?;
        Self::new(num, den)
    }

    /// Converts a validated domain FPS value.
    ///
    /// # Errors
    ///
    /// Propagates [`TemporalError`] when the value cannot be represented.
    pub fn from_target(fps: TargetFps) -> Result<Self, TemporalError> {
        Self::from_f64(fps.get())
    }

    /// Converts a validated speed factor.
    ///
    /// # Errors
    ///
    /// Propagates [`TemporalError`] when the value cannot be represented.
    pub fn from_speed(speed: SpeedFactor) -> Result<Self, TemporalError> {
        Self::from_f64(speed.get())
    }

    #[must_use]
    pub const fn numerator(self) -> u32 {
        self.num
    }

    #[must_use]
    pub const fn denominator(self) -> u32 {
        self.den
    }

    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// Microseconds spanned by one frame at this rate, rounded down but never
    /// below one microsecond.
    #[must_use]
    pub fn frame_duration_us(self) -> u64 {
        let numerator = u64::from(self.den).saturating_mul(1_000_000);
        (numerator / u64::from(self.num).max(1)).max(1)
    }

    /// Exact rational division of two rates (`lhs / rhs`).
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError::Overflow`] on `u128` overflow.
    pub fn divided_by(self, rhs: Self) -> Result<Self, TemporalError> {
        let num = u128::from(self.num)
            .checked_mul(u128::from(rhs.den))
            .ok_or_else(|| TemporalError::Overflow {
                reason: "rate division numerator".to_owned(),
            })?;
        let den = u128::from(self.den)
            .checked_mul(u128::from(rhs.num))
            .ok_or_else(|| TemporalError::Overflow {
                reason: "rate division denominator".to_owned(),
            })?;
        // Reduce before narrowing: e.g. (100001/100000)/(100001/100000)
        // has both products above u32::MAX but is exactly 1/1.
        let divisor = gcd_u128(num, den);
        let num = num / divisor;
        let den = den / divisor;
        let num = u32::try_from(num).map_err(|_| TemporalError::OutOfRange {
            value: format!("{num}"),
        })?;
        let den = u32::try_from(den).map_err(|_| TemporalError::OutOfRange {
            value: format!("{den}"),
        })?;
        Self::new(num, den)
    }

    /// Exact rational multiplication of two rates.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError::Overflow`] on `u128` overflow.
    pub fn multiplied_by(self, rhs: Self) -> Result<Self, TemporalError> {
        let num = u128::from(self.num)
            .checked_mul(u128::from(rhs.num))
            .ok_or_else(|| TemporalError::Overflow {
                reason: "rate multiplication numerator".to_owned(),
            })?;
        let den = u128::from(self.den)
            .checked_mul(u128::from(rhs.den))
            .ok_or_else(|| TemporalError::Overflow {
                reason: "rate multiplication denominator".to_owned(),
            })?;
        // A product of two reduced rates can exceed u32 while their ratio
        // stays representable; reduce first and only then reject a component
        // that still does not fit.
        let divisor = gcd_u128(num, den);
        let num = num / divisor;
        let den = den / divisor;
        let num = u32::try_from(num).map_err(|_| TemporalError::OutOfRange {
            value: format!("{num}"),
        })?;
        let den = u32::try_from(den).map_err(|_| TemporalError::OutOfRange {
            value: format!("{den}"),
        })?;
        Self::new(num, den)
    }
}

impl fmt::Display for RationalFps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl TryFrom<f64> for RationalFps {
    type Error = TemporalError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::from_f64(value)
    }
}

/// Saturating `f64`-to-`u128` conversion for already-validated, non-negative,
/// finite continued-fraction terms. Rust's float-to-int `as` saturates on both
/// overflow and NaN, so no branch is needed beyond the caller's checks.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the caller rejects negative and non-finite terms; saturation is the intended bound"
)]
fn f64_to_u128(value: f64) -> u128 {
    value as u128
}

/// Largest bounded intermediate fraction `m*h_prev + h_prevprev` /
/// `m*k_prev + k_prevprev` for `1 <= m <= term`, when the full convergent
/// overshoots `max_num`/`max_den`. Saturation keeps the search bounded even if
/// a preceding component were already at the limit.
fn bounded_intermediate(
    term: u128,
    h_prev: u128,
    h_prevprev: u128,
    k_prev: u128,
    k_prevprev: u128,
    max_num: u128,
    max_den: u128,
) -> Option<(u128, u128)> {
    let mut limit = term;
    if let Some(room) = max_num.saturating_sub(h_prevprev).checked_div(h_prev) {
        limit = limit.min(room);
    }
    if let Some(room) = max_den.saturating_sub(k_prevprev).checked_div(k_prev) {
        limit = limit.min(room);
    }
    if limit == 0 {
        return None;
    }
    let num = h_prev.checked_mul(limit)?.checked_add(h_prevprev)?;
    let den = k_prev.checked_mul(limit)?.checked_add(k_prevprev)?;
    (num > 0 && den > 0 && num <= max_num && den <= max_den).then_some((num, den))
}

/// True when `num/den` is strictly closer to `value` than `best_num/best_den`.
/// Both bounds fit in `u32`, so comparing `f64::from(u32)` values avoids
/// lossy integer-to-float casts.
fn is_closer_to(num: u128, den: u128, value: f64, best_num: u128, best_den: u128) -> bool {
    let (Some(num), Some(den)) = (u32::try_from(num).ok(), u32::try_from(den).ok()) else {
        return false;
    };
    let (Some(best_num), Some(best_den)) =
        (u32::try_from(best_num).ok(), u32::try_from(best_den).ok())
    else {
        return false;
    };
    if num == 0 || den == 0 || best_den == 0 {
        return false;
    }
    let error = (f64::from(num) / f64::from(den) - value).abs();
    let best_error = (f64::from(best_num) / f64::from(best_den) - value).abs();
    error < best_error
}

fn gcd(a: u32, b: u32) -> u32 {
    let mut a = a;
    let mut b = b;
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

/// Same reduction as [`gcd`], on the wide products of two rational rates.
fn gcd_u128(a: u128, b: u128) -> u128 {
    let mut a = a;
    let mut b = b;
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

/// Exact presentation timing of one output frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputTiming {
    /// Dense output-frame index.
    pub index: u64,
    /// Presentation time in microseconds, relative to the output timeline.
    pub pts_us: i64,
    /// Presentation duration in microseconds (never zero).
    pub duration_us: u64,
}

/// O(1) description of the frames one source frame produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameEmission {
    first_index: u64,
    count: u32,
    output_fps: RationalFps,
}

impl FrameEmission {
    /// Number of output frames to emit for this source frame (0 means drop).
    #[must_use]
    pub const fn count(self) -> u32 {
        self.count
    }

    /// True when the source frame is dropped.
    #[must_use]
    pub const fn is_dropped(self) -> bool {
        self.count == 0
    }

    /// Dense index of the first output frame in this emission.
    #[must_use]
    pub const fn first_index(self) -> u64 {
        self.first_index
    }

    /// Output frame rate used to derive all emitted timings.
    #[must_use]
    pub const fn output_fps(self) -> RationalFps {
        self.output_fps
    }

    /// Timing of output frame `offset` within this emission.
    ///
    /// `offset` is normally `< count()`; values beyond it are still computed
    /// from the same drift-free formula so iteration cannot panic.
    #[must_use]
    pub fn timing(self, offset: u32) -> OutputTiming {
        let index = self.first_index.saturating_add(u64::from(offset));
        let pts_us = output_pts_us(index, self.output_fps);
        let next_pts_us = output_pts_us(index.saturating_add(1), self.output_fps);
        let duration_us = u64::try_from(next_pts_us.saturating_sub(pts_us))
            .unwrap_or(u64::MAX)
            .max(1);
        OutputTiming {
            index,
            pts_us,
            duration_us,
        }
    }

    /// Iterates over all emitted frames in presentation order.
    #[must_use]
    pub const fn iter(self) -> FrameEmissionIter {
        FrameEmissionIter {
            emission: self,
            offset: 0,
        }
    }
}

/// Iterator returned by [`FrameEmission::iter`].
#[derive(Debug, Clone)]
pub struct FrameEmissionIter {
    emission: FrameEmission,
    offset: u32,
}

impl Iterator for FrameEmissionIter {
    type Item = OutputTiming;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.emission.count {
            return None;
        }
        let timing = self.emission.timing(self.offset);
        self.offset = self.offset.saturating_add(1);
        Some(timing)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.emission.count.saturating_sub(self.offset);
        let remaining = usize::try_from(remaining).unwrap_or(usize::MAX);
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for FrameEmissionIter {}

/// `pts_us(k) = ((k * out_den * 1_000_000 + out_num / 2) / out_num)`, with a
/// checked conversion to `i64` that saturates rather than wrapping.
fn output_pts_us(index: u64, fps: RationalFps) -> i64 {
    let numerator = u128::from(index)
        .checked_mul(u128::from(fps.denominator()))
        .and_then(|v| v.checked_mul(1_000_000))
        .and_then(|v| v.checked_add(u128::from(fps.numerator()) / 2))
        .unwrap_or(u128::MAX);
    let ticks = numerator / u128::from(fps.numerator()).max(1);
    i64::try_from(ticks).unwrap_or(i64::MAX)
}

/// Streaming temporal frame clock. The only state kept per stream is a handful
/// of scalar values; no buffer or allocation depends on the frame count.
#[derive(Debug, Clone)]
pub struct TemporalFrameClock {
    filter: TemporalFilter,
    src_fps: RationalFps,
    out_fps: RationalFps,
    speed: RationalFps,
    effective_speed: f64,
    default_src_frame_dur_us: u64,
    origin_pts_us: Option<i64>,
    cursor_end_us: u64,
    next_out_index: u64,
}

impl TemporalFrameClock {
    /// Builds a clock for `filter` over a source at `src_fps`.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError`] for an unrepresentable rate or an arithmetic
    /// overflow while deriving the output rate or playback speed.
    pub fn new(filter: TemporalFilter, src_fps: RationalFps) -> Result<Self, TemporalError> {
        if src_fps.numerator() == 0 {
            return Err(TemporalError::InvalidRate { value: 0.0 });
        }
        let (out_fps, speed, effective_speed) = match filter {
            TemporalFilter::ResampleFps { fps } => {
                let out = RationalFps::from_target(fps)?;
                let unity = RationalFps::new(1, 1)?;
                (out, unity, 1.0)
            }
            TemporalFilter::ConformFps { fps } => {
                let out = RationalFps::from_target(fps)?;
                let ratio = out.divided_by(src_fps)?;
                (out, ratio, ratio.as_f64())
            }
            TemporalFilter::Speed { speed, output_fps } => {
                let spd = RationalFps::from_speed(speed)?;
                let out = output_fps.map_or(Ok(src_fps), RationalFps::from_target)?;
                (out, spd, spd.as_f64())
            }
        };
        let default_src_frame_dur_us = src_fps.frame_duration_us().max(1);
        Ok(Self {
            filter,
            src_fps,
            out_fps,
            speed,
            effective_speed,
            default_src_frame_dur_us,
            origin_pts_us: None,
            cursor_end_us: 0,
            next_out_index: 0,
        })
    }

    /// Output frame rate this clock retimestamps frames to.
    #[must_use]
    pub const fn output_fps(&self) -> RationalFps {
        self.out_fps
    }

    /// Source frame rate supplied at construction.
    #[must_use]
    pub const fn source_fps(&self) -> RationalFps {
        self.src_fps
    }

    /// Playback speed multiplier (`1.0` means unchanged timing).
    #[must_use]
    pub fn effective_speed(&self) -> f64 {
        self.effective_speed
    }

    /// The validated filter driving this clock.
    #[must_use]
    pub const fn filter(&self) -> TemporalFilter {
        self.filter
    }

    /// Dense index the next emitted output frame will carry.
    #[must_use]
    pub const fn next_index(&self) -> u64 {
        self.next_out_index
    }

    /// Advances the clock with one decoded source frame and returns the frames
    /// the caller must produce. A dropped frame returns `count() == 0`; a
    /// duplicated frame returns `count() > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`TemporalError`] on `u128` overflow or when either `DoS` cap is
    /// exceeded.
    pub fn next_frame(
        &mut self,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<FrameEmission, TemporalError> {
        if matches!(self.filter, TemporalFilter::ConformFps { .. }) {
            let index = self.next_out_index;
            self.next_out_index = self.next_out_index.saturating_add(1);
            if self.next_out_index > MAX_TOTAL_OUTPUT_FRAMES {
                return Err(TemporalError::TotalFramesCapExceeded {
                    count: self.next_out_index,
                });
            }
            return Ok(FrameEmission {
                first_index: index,
                count: 1,
                output_fps: self.out_fps,
            });
        }

        let origin = *self.origin_pts_us.get_or_insert(pts_us);
        let effective_duration = if duration_us > 0 {
            duration_us
        } else {
            self.default_src_frame_dur_us.max(1)
        };
        let relative_start = u64::try_from(pts_us.saturating_sub(origin)).unwrap_or(0);
        let relative_end = relative_start
            .saturating_add(effective_duration)
            .max(self.cursor_end_us);
        self.cursor_end_us = relative_end;
        let tolerance = (effective_duration / 4).min(2);
        let cutoff_us = relative_end.saturating_sub(tolerance);

        let out_num = u128::from(self.out_fps.numerator());
        let out_den = u128::from(self.out_fps.denominator());
        let spd_num = u128::from(self.speed.numerator());
        let spd_den = u128::from(self.speed.denominator());
        // k * out_den * 1e6 * spd_num < cutoff_us * spd_den * out_num
        let step = out_den
            .checked_mul(1_000_000)
            .and_then(|v| v.checked_mul(spd_num))
            .ok_or_else(|| TemporalError::Overflow {
                reason: "output frame step".to_owned(),
            })?;
        let bound = u128::from(cutoff_us)
            .checked_mul(spd_den)
            .and_then(|v| v.checked_mul(out_num))
            .ok_or_else(|| TemporalError::Overflow {
                reason: "cutoff bound".to_owned(),
            })?;
        // Largest integer k with k * step < bound (strict inequality).
        let last_index = if bound == 0 {
            None
        } else {
            let quotient = bound / step.max(1);
            let remainder = bound % step.max(1);
            Some(if remainder == 0 {
                quotient.saturating_sub(1)
            } else {
                quotient
            })
        };

        let mut count = last_index.map_or(0, |last| {
            let first = u128::from(self.next_out_index);
            if last < first { 0 } else { last - first + 1 }
        });
        if self.next_out_index == 0 && count == 0 {
            // A valid non-empty source stream must always produce at least one
            // frame, even if the first packet carries no usable duration.
            count = 1;
        }
        if count > u128::from(MAX_DUPLICATES_PER_FRAME) {
            return Err(TemporalError::DuplicateCapExceeded { count });
        }
        let count_u32 =
            u32::try_from(count).map_err(|_| TemporalError::DuplicateCapExceeded { count })?;
        let total = self.next_out_index.saturating_add(u64::from(count_u32));
        if total > MAX_TOTAL_OUTPUT_FRAMES {
            return Err(TemporalError::TotalFramesCapExceeded { count: total });
        }
        let first_index = self.next_out_index;
        self.next_out_index = total;
        Ok(FrameEmission {
            first_index,
            count: count_u32,
            output_fps: self.out_fps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FrameEmission, MAX_TOTAL_OUTPUT_FRAMES, RationalFps, TemporalError, TemporalFrameClock,
    };
    use fastconv_domain::filters::TargetFps;
    use fastconv_domain::{FpsMode, SpeedFactor, TemporalFilter};

    fn fps(raw: &str) -> Result<TargetFps, TemporalError> {
        Ok(TargetFps::parse(raw)?)
    }

    fn speed(raw: &str) -> Result<SpeedFactor, TemporalError> {
        Ok(SpeedFactor::parse(raw)?)
    }

    fn clock(filter: TemporalFilter, src: &str) -> Result<TemporalFrameClock, TemporalError> {
        let src = RationalFps::from_target(fps(src)?)?;
        TemporalFrameClock::new(filter, src)
    }

    fn feed(
        clock: &mut TemporalFrameClock,
        frames: usize,
        step_us: u64,
    ) -> Result<Vec<FrameEmission>, TemporalError> {
        let mut emissions = Vec::with_capacity(frames);
        for index in 0..frames {
            let pts = i64::try_from((index as u64).saturating_mul(step_us)).unwrap_or(i64::MAX);
            emissions.push(clock.next_frame(pts, step_us)?);
        }
        Ok(emissions)
    }

    #[test]
    fn rationals_are_reduced_and_bounded() -> Result<(), TemporalError> {
        assert_eq!(RationalFps::new(60, 2)?, RationalFps::new(30, 1)?);
        assert_eq!(RationalFps::new(30000, 1001)?.numerator(), 30000);
        assert_eq!(RationalFps::new(30000, 1001)?.denominator(), 1001);
        assert!(matches!(
            RationalFps::new(1, 0),
            Err(TemporalError::ZeroDenominator)
        ));
        assert!(matches!(
            RationalFps::new(0, 1),
            Err(TemporalError::InvalidRate { .. })
        ));
        Ok(())
    }

    #[test]
    fn converts_common_rates_exactly() -> Result<(), TemporalError> {
        for (raw, num, den) in [
            ("60", 60, 1),
            ("30", 30, 1),
            ("24", 24, 1),
            ("29.97", 2997, 100),
            ("23.976", 2997, 125),
            ("0.5", 1, 2),
            ("0.0625", 1, 16),
            ("1e-6", 1, 1_000_000),
        ] {
            let parsed = RationalFps::from_f64(raw.parse::<f64>().unwrap_or(0.0))?;
            assert_eq!(
                (parsed.numerator(), parsed.denominator()),
                (num, den),
                "conversion of {raw}"
            );
        }
        assert_eq!(
            RationalFps::from_f64(30_000.0 / 1_001.0)?,
            RationalFps::new(30_000, 1_001)?
        );
        assert_eq!(
            RationalFps::from_f64(24_000.0 / 1_001.0)?,
            RationalFps::new(24_000, 1_001)?
        );
        assert!(matches!(
            RationalFps::from_f64(f64::NAN),
            Err(TemporalError::InvalidRate { .. })
        ));
        assert!(matches!(
            RationalFps::from_f64(1e20),
            Err(TemporalError::OutOfRange { .. })
        ));
        // A rate far above 1 MHz has a sub-microsecond frame duration; the
        // result must still be at least one microsecond, never zero.
        assert_eq!(RationalFps::new(2_000_000, 1)?.frame_duration_us(), 1);
        Ok(())
    }

    #[test]
    fn bounded_fraction_keeps_tiny_offset_from_unity() -> Result<(), TemporalError> {
        assert_eq!(
            RationalFps::from_f64(1.0 + 2f64.powi(-20))?,
            RationalFps::new(1_000_001, 1_000_000)?
        );
        Ok(())
    }

    #[test]
    fn rate_products_are_reduced_before_u32_conversion() -> Result<(), TemporalError> {
        let rate = RationalFps::new(100_001, 100_000)?;
        let unity = RationalFps::new(1, 1)?;
        assert_eq!(rate.divided_by(rate)?, unity);
        assert_eq!(
            rate.multiplied_by(RationalFps::new(100_000, 100_001)?)?,
            unity
        );
        // An irreducible product still exceeds u32 and must be rejected.
        assert!(matches!(
            rate.multiplied_by(rate),
            Err(TemporalError::OutOfRange { .. })
        ));
        Ok(())
    }

    #[test]
    fn resample_drops_frames_and_keeps_duration() -> Result<(), TemporalError> {
        let mut clock = clock(TemporalFilter::ResampleFps { fps: fps("24")? }, "30")?;
        assert_eq!(clock.effective_speed(), 1.0);
        let emissions = feed(&mut clock, 10, 33_333)?;
        let kept: u32 = emissions.iter().map(|emission| emission.count()).sum();
        assert_eq!(kept, 8);
        assert_eq!(clock.output_fps(), RationalFps::new(24, 1)?);
        let last = clock.next_frame(333_330, 33_333)?;
        assert!(last.count() <= 1);
        Ok(())
    }

    #[test]
    fn resample_duplicates_frames() -> Result<(), TemporalError> {
        let mut clock = clock(TemporalFilter::ResampleFps { fps: fps("60")? }, "30")?;
        let emissions = feed(&mut clock, 10, 33_333)?;
        let produced: u32 = emissions.iter().map(|emission| emission.count()).sum();
        assert_eq!(produced, 20);
        assert!(emissions.iter().any(|emission| emission.count() == 2));
        Ok(())
    }

    #[test]
    fn conform_keeps_every_frame_and_changes_speed() -> Result<(), TemporalError> {
        let mut clock = clock(TemporalFilter::ConformFps { fps: fps("24")? }, "30")?;
        assert!((clock.effective_speed() - 0.8).abs() < 1e-9);
        let emissions = feed(&mut clock, 300, 33_333)?;
        assert_eq!(emissions.len(), 300);
        assert!(emissions.iter().all(|emission| emission.count() == 1));
        let timing = emissions[299].timing(0);
        assert_eq!(timing.pts_us, 299 * 1_000_000 / 24);
        Ok(())
    }

    #[test]
    fn speed_drops_and_keeps_source_fps() -> Result<(), TemporalError> {
        let mut clock = clock(
            TemporalFilter::Speed {
                speed: speed("2")?,
                output_fps: None,
            },
            "30",
        )?;
        assert_eq!(clock.effective_speed(), 2.0);
        assert_eq!(clock.output_fps(), RationalFps::new(30, 1)?);
        let emissions = feed(&mut clock, 100, 33_333)?;
        let produced: u32 = emissions.iter().map(|emission| emission.count()).sum();
        assert!((50..=51).contains(&produced), "produced {produced}");
        Ok(())
    }

    #[test]
    fn speed_combines_with_fps_both_directions() -> Result<(), TemporalError> {
        let mut up = clock(
            TemporalFilter::Speed {
                speed: speed("2")?,
                output_fps: Some(fps("60")?),
            },
            "30",
        )?;
        let up_emissions = feed(&mut up, 100, 33_333)?;
        assert_eq!(
            up_emissions
                .iter()
                .map(|emission| emission.count())
                .sum::<u32>(),
            100
        );
        let mut down = clock(
            TemporalFilter::Speed {
                speed: speed("2")?,
                output_fps: Some(fps("15")?),
            },
            "30",
        )?;
        let down_emissions = feed(&mut down, 100, 33_333)?;
        assert_eq!(
            down_emissions
                .iter()
                .map(|emission| emission.count())
                .sum::<u32>(),
            25
        );
        Ok(())
    }

    #[test]
    fn quantized_cfr_has_no_phase_slip() -> Result<(), TemporalError> {
        // Timestamps follow the rounded 30 fps grid; each duration is the gap
        // to the next rounded timestamp, so a duplicate cannot cancel a drop.
        let mut clock = clock(TemporalFilter::ResampleFps { fps: fps("30")? }, "30")?;
        let pts = |index: u64| -> i64 {
            let rounded = index.saturating_mul(1_000_000).saturating_add(15) / 30;
            i64::try_from(rounded).unwrap_or(i64::MAX)
        };
        for index in 0..100_u64 {
            let start = pts(index);
            let duration = u64::try_from(pts(index + 1).saturating_sub(start)).unwrap_or(u64::MAX);
            let emission = clock.next_frame(start, duration)?;
            assert_eq!(emission.count(), 1, "frame {index} dropped or duplicated");
            assert_eq!(emission.first_index(), index, "frame {index} shifted phase");
        }
        Ok(())
    }

    #[test]
    fn output_timing_is_drift_free_and_iterable() -> Result<(), TemporalError> {
        let emission = FrameEmission {
            first_index: 1000,
            count: 3,
            output_fps: RationalFps::new(30_000, 1_001)?,
        };
        let timings: Vec<_> = emission.iter().collect();
        assert_eq!(timings.len(), 3);
        assert_eq!(timings[0].index, 1000);
        let expected = (1000_i64 * 1001 * 1_000_000 + 30_000 / 2) / 30_000;
        assert_eq!(timings[0].pts_us, expected);
        assert_eq!(
            timings[1].pts_us - timings[0].pts_us,
            i64::try_from(timings[0].duration_us).unwrap_or(i64::MAX)
        );
        assert!(timings.iter().all(|timing| timing.duration_us >= 1));
        assert_eq!(emission.timing(0).pts_us, timings[0].pts_us);
        Ok(())
    }

    #[test]
    fn duplicate_and_total_caps_are_enforced() -> Result<(), TemporalError> {
        // 0.0625x at 1000 fps from a 1 fps source emits 16,000 frames from a
        // single one-second frame: well past MAX_DUPLICATES_PER_FRAME.
        let mut hostile = clock(
            TemporalFilter::Speed {
                speed: speed("0.0625")?,
                output_fps: Some(fps("1000")?),
            },
            "1",
        )?;
        assert!(matches!(
            hostile.next_frame(0, 1_000_000),
            Err(TemporalError::DuplicateCapExceeded { .. })
        ));
        let mut conform = clock(TemporalFilter::ConformFps { fps: fps("1000")? }, "1e-6")?;
        conform.next_out_index = MAX_TOTAL_OUTPUT_FRAMES;
        assert!(matches!(
            conform.next_frame(0, 1),
            Err(TemporalError::TotalFramesCapExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn speed_and_conform_are_rejected_at_boundary() -> Result<(), TemporalError> {
        assert!(matches!(
            TemporalFilter::from_options(Some(speed("2")?), Some(fps("30")?), FpsMode::Conform),
            Err(fastconv_domain::FilterError::ConflictingSpeedAndConform)
        ));
        Ok(())
    }
}
