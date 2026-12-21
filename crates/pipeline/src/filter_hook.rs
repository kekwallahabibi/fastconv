//! Zero-cost spatial and temporal filter abstractions for pipeline backends.
//!
//! The pipeline never depends on a resize crate or on `fastconv-filters`:
//! callers (for example `fastconv-fx`) implement [`SpatialFilter`] and
//! [`VideoTemporalFilter`] and pass them to a `*_with_filters` entry point.
//! The historical `execute_*` functions pass the zero-sized no-op filters,
//! whose hooks are all guarded by `is_active()`, so the default path pays no
//! runtime cost. Callers gate source-rate estimation and temporal-state
//! initialization on `is_active()` as well: an inactive temporal filter keeps
//! the source's exact presentation timing and never allocates or sorts a
//! duration vector.

use std::fmt;

use crate::PipelineError;
use crate::video_container::ContainerPacket;

pub use crate::decode::DecodedPixelFormat;
pub use fastconv_domain::{ResourceBudget, TrimRange, YuvColor, YuvMatrix, YuvRange};

/// Public name for the packed 8-bit pixel layouts a spatial filter may see.
pub type PackedFormat = DecodedPixelFormat;

/// One packed pixel buffer offered to a spatial filter.
#[derive(Debug, Clone, Copy)]
pub struct PackedSource<'a> {
    /// Packed bytes, tightly rows of `width` pixels.
    pub pixels: &'a [u8],
    /// Source width in pixels.
    pub width: u32,
    /// Source height in pixels.
    pub height: u32,
    /// Pixel layout of `pixels`.
    pub format: PackedFormat,
}

/// Result of a packed spatial filter: dimensions and pixel layout of `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedFilterResult {
    /// Destination width in pixels.
    pub width: u32,
    /// Destination height in pixels.
    pub height: u32,
    /// Destination pixel layout.
    pub format: PackedFormat,
    /// Number of valid bytes in the destination buffer.
    pub byte_len: usize,
}

/// Planar YUV420 source planes offered to a spatial filter.
#[derive(Debug, Clone, Copy)]
pub struct Yuv420Source<'a> {
    /// Luma plane (`width * height`).
    pub y: &'a [u8],
    /// First chroma plane (`width/2 * height/2`).
    pub u: &'a [u8],
    /// Second chroma plane (`width/2 * height/2`).
    pub v: &'a [u8],
    /// Source width (even).
    pub width: u32,
    /// Source height (even).
    pub height: u32,
    /// Signalled source colour, used to convert pad colours.
    pub color: YuvColor,
}

/// Reusable destination for a planar YUV420 spatial filter.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Yuv420Destination {
    /// Destination width (even).
    pub width: u32,
    /// Destination height (even).
    pub height: u32,
    /// Luma plane.
    pub y: Vec<u8>,
    /// First chroma plane.
    pub u: Vec<u8>,
    /// Second chroma plane.
    pub v: Vec<u8>,
}

/// Interleaved NV12 source planes offered to a spatial filter.
#[derive(Debug, Clone, Copy)]
pub struct Nv12Source<'a> {
    /// Luma plane with byte pitch `y_pitch`.
    pub y: &'a [u8],
    /// Interleaved U/V plane with byte pitch `uv_pitch`.
    pub uv: &'a [u8],
    /// Source width (even).
    pub width: u32,
    /// Source height (even).
    pub height: u32,
    /// Byte stride of a luma row.
    pub y_pitch: usize,
    /// Byte stride of an interleaved chroma row.
    pub uv_pitch: usize,
    /// Signalled source colour, used to convert pad colours.
    pub color: YuvColor,
}

/// Reusable destination for an NV12 spatial filter.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Nv12Destination {
    /// Destination width (even).
    pub width: u32,
    /// Destination height (even).
    pub height: u32,
    /// Luma plane.
    pub y: Vec<u8>,
    /// Interleaved U/V plane.
    pub uv: Vec<u8>,
}

/// A caller-provided spatial filter with per-worker state.
///
/// Implementors keep all reusable resizers/scratch inside [`Self::State`] so a
/// worker processes a whole stream without per-frame heap allocation. Every
/// method is optional: a filter that only scales packed images can leave the
/// YUV/NV12 methods at their default implementations.
pub trait SpatialFilter: Send + Sync {
    /// Mutable state owned by one worker thread.
    type State: Send;

    /// Creates fresh state for one worker.
    fn new_state(&self) -> Self::State;

    /// Creates fresh state for one worker bounded by `max_scratch_bytes`.
    ///
    /// Defaults to [`Self::new_state`]; budget-aware adapters wrapping
    /// `fastconv_filters::SpatialProcessor::with_budget` override this so
    /// filter-internal scratch obeys the active [`ResourceBudget`].
    fn new_state_with_max_bytes(&self, _max_scratch_bytes: usize) -> Self::State {
        self.new_state()
    }

    /// Whether this filter performs any work. Inactive filters skip every hook.
    fn is_active(&self) -> bool;

    /// Resolves the dimensions this filter will produce for a given source.
    ///
    /// Backends that must size GPU sessions or reusable scratch before decoding
    /// use this method. The default is the identity transform. A filter that
    /// cannot resolve its target must return an error rather than silently
    /// falling back to the source geometry: callers use this to size GPU
    /// sessions and decoded-frame budgets before the `filter_*` hooks run.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the target cannot be
    /// resolved for the given source dimensions.
    fn target_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
        Ok((width, height))
    }

    /// Upper bound on scratch memory one worker's filter state may retain
    /// *outside* the pipeline's reusable destination buffer, in bytes.
    ///
    /// Extraction charges this per active worker in addition to the resolved
    /// destination so every allocation stays inside the single 256 MiB pixel
    /// budget. Filters that keep all scratch in their destination, and inactive
    /// filters, keep the zero default. Implementations must saturate rather
    /// than overflow when the geometry is extreme.
    ///
    /// This is an admission estimate for an empty worker: a backend sharing
    /// one cap with frame buffers and retained packets charges the actual
    /// figure through [`Self::retained_scratch_bytes`] once the worker runs.
    fn workspace_bytes(
        &self,
        _src_width: u32,
        _src_height: u32,
        _dst_width: u32,
        _dst_height: u32,
    ) -> u64 {
        0
    }

    /// Bytes this worker's filter state retains in scratch buffers right now,
    /// outside the reusable destination passed to a filter call.
    ///
    /// Backends that share one memory cap between filter memory, frame
    /// buffers and retained packets charge this live figure instead of the
    /// static [`Self::workspace_bytes`] estimate, which assumes an empty
    /// worker. Filters that keep no scratch outside the destination keep the
    /// zero default.
    fn retained_scratch_bytes(&self, _state: &Self::State) -> usize {
        0
    }

    /// Filters packed pixels into `dst` (a reusable worker buffer).
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable or the filter cannot perform this operation.
    fn filter_packed(
        &self,
        _state: &mut Self::State,
        _dst: &mut Vec<u8>,
        _src: PackedSource<'_>,
    ) -> Result<PackedFilterResult, PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter does not support packed pixels".to_owned(),
        })
    }

    /// Filters planar YUV420 into `dst` (a reusable worker destination).
    ///
    /// `dst` is reusable storage: when the resolved output fits its retained
    /// capacity, implementations must resize the existing planes in place
    /// instead of replacing them with fresh allocations. The streaming budget
    /// relies on that to charge the retained destination once rather than
    /// retained plus growth.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable or the filter cannot perform this operation.
    fn filter_yuv420(
        &self,
        _state: &mut Self::State,
        _dst: &mut Yuv420Destination,
        _src: Yuv420Source<'_>,
    ) -> Result<(), PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter does not support planar YUV420".to_owned(),
        })
    }

    /// Filters interleaved NV12 into `dst` (a reusable worker destination).
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable or the filter cannot perform this operation.
    fn filter_nv12(
        &self,
        _state: &mut Self::State,
        _dst: &mut Nv12Destination,
        _src: Nv12Source<'_>,
    ) -> Result<(), PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter does not support interleaved NV12".to_owned(),
        })
    }

    /// Filters interleaved NV12 into `dst` under a hard ceiling on this
    /// worker's retained scratch plus destination capacity.
    ///
    /// Backends that share one memory cap between filter memory, frame
    /// buffers and retained packets call this instead of [`Self::filter_nv12`]
    /// so the filter's internal growth is checked against the shared cap
    /// before it allocates. The default rejects the call: a filter that cannot
    /// enforce the ceiling must not silently overcommit it.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable, the filter cannot enforce the ceiling, or the call would
    /// exceed `max_bytes`.
    fn filter_nv12_within(
        &self,
        _state: &mut Self::State,
        _dst: &mut Nv12Destination,
        _src: Nv12Source<'_>,
        _max_bytes: usize,
    ) -> Result<(), PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter cannot enforce a caller memory cap".to_owned(),
        })
    }
}

/// The default, zero-sized spatial filter used by every historical entry point.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopSpatialFilter;

impl SpatialFilter for NoopSpatialFilter {
    type State = ();

    fn new_state(&self) -> Self::State {}

    fn is_active(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// Temporal filter hook
// ---------------------------------------------------------------------------

/// A validated, GCD-reduced positive rational frame rate, mirrored here so
/// `fastconv-pipeline` keeps its strict dependency on `fastconv-domain` only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RationalFps {
    num: u32,
    den: u32,
}

impl RationalFps {
    /// Builds a reduced rational, rejecting zero components.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::TemporalFilterFailed`] for invalid input.
    pub fn new(num: u32, den: u32) -> Result<Self, PipelineError> {
        if num == 0 || den == 0 {
            return Err(temporal_error(
                "frame rate needs a positive numerator and denominator",
            ));
        }
        let divisor = gcd_u32(num, den).max(1);
        Ok(Self {
            num: num / divisor,
            den: den / divisor,
        })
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

    /// Source frame duration implied by this rate, in microseconds.
    #[must_use]
    pub fn frame_duration_us(self) -> u64 {
        let numerator = u64::from(self.den).saturating_mul(1_000_000);
        (numerator / u64::from(self.num).max(1)).max(1)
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

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

fn temporal_error(reason: impl Into<String>) -> PipelineError {
    PipelineError::TemporalFilterFailed {
        reason: reason.into(),
    }
}

/// Exact presentation timing of one output frame produced by a temporal filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalFrameTiming {
    /// Dense output-frame index.
    pub index: u64,
    /// Presentation time in microseconds.
    pub pts_us: i64,
    /// Presentation duration in microseconds (never zero).
    pub duration_us: u64,
}

/// O(1) description of the output frames one decoded source frame produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemporalEmission {
    first_index: u64,
    count: u32,
    output_fps: RationalFps,
    /// Explicit timing of the first frame. The no-op filter uses it to preserve
    /// source timestamps exactly; duplicates are spaced from this same origin
    /// instead of switching to the absolute output clock.
    explicit_first: Option<(i64, u64)>,
    /// Optional exclusive end of the emitted window. A frame that would run
    /// past it keeps only its partial interval instead of being dropped.
    clip_end_us: Option<i64>,
}

impl TemporalEmission {
    /// Builds an emission whose timings are derived from `output_fps`.
    #[must_use]
    pub const fn new(first_index: u64, count: u32, output_fps: RationalFps) -> Self {
        Self {
            first_index,
            count,
            output_fps,
            explicit_first: None,
            clip_end_us: None,
        }
    }

    /// Builds an emission anchored to one source frame's exact timing. Used by
    /// the no-op filter so unfiltered paths never retimestamp anything. When
    /// `count > 1`, later frames keep the same origin and are spaced by the
    /// output rate's frame interval, preserving presentation order.
    #[must_use]
    pub const fn with_explicit(
        first_index: u64,
        count: u32,
        output_fps: RationalFps,
        pts_us: i64,
        duration_us: u64,
    ) -> Self {
        Self {
            first_index,
            count,
            output_fps,
            explicit_first: Some((pts_us, duration_us)),
            clip_end_us: None,
        }
    }

    /// Clips every emitted frame so it ends no later than `end_us` (exclusive).
    ///
    /// Used by a trimmed temporal filter: the final frame keeps its partial
    /// interval instead of being dropped or extending past the trim end, and
    /// frames that start at or after the boundary are excluded from the
    /// emission entirely.
    #[must_use]
    pub fn with_clip_end(mut self, end_us: i64) -> Self {
        self.clip_end_us = Some(end_us);
        // A frame starting at/after the exclusive end has an empty
        // intersection with the window; keep only the frames that start
        // inside it.
        let original_count = self.count;
        let mut kept = 0;
        for offset in 0..original_count {
            if self.timing(offset).pts_us < end_us {
                kept = offset.saturating_add(1);
            } else {
                break;
            }
        }
        self.count = kept;
        if kept == 1 && original_count > 1 {
            // The single remaining frame is one step of the multi-frame output
            // grid, not the whole source frame: use the output interval so the
            // duration is clipped to the boundary instead of the source length.
            let interval = u64::try_from(output_pts_us(1, self.output_fps))
                .unwrap_or(u64::MAX)
                .max(1);
            self.explicit_first = self.explicit_first.map(|(pts, _)| (pts, interval));
        }
        self
    }

    #[must_use]
    pub const fn count(self) -> u32 {
        self.count
    }

    #[must_use]
    pub const fn is_dropped(self) -> bool {
        self.count == 0
    }

    #[must_use]
    pub const fn first_index(self) -> u64 {
        self.first_index
    }

    #[must_use]
    pub const fn output_fps(self) -> RationalFps {
        self.output_fps
    }

    /// Timing of output frame `offset` within this emission.
    #[must_use]
    pub fn timing(self, offset: u32) -> TemporalFrameTiming {
        let index = self.first_index.saturating_add(u64::from(offset));
        let (pts_us, duration_us) =
            if let Some((first_pts_us, explicit_duration_us)) = self.explicit_first {
                // All duplicates share the explicit source PTS as their origin.
                // Deriving later offsets from the absolute output clock would use
                // a different origin and emit them out of presentation order.
                let interval_us = u64::try_from(output_pts_us(1, self.output_fps))
                    .unwrap_or(u64::MAX)
                    .max(1);
                let delta = u128::from(interval_us).saturating_mul(u128::from(offset));
                let pts_us = first_pts_us.saturating_add(i64::try_from(delta).unwrap_or(i64::MAX));
                let duration_us = if self.count == 1 {
                    explicit_duration_us.max(1)
                } else {
                    interval_us
                };
                (pts_us, duration_us)
            } else {
                let pts_us = output_pts_us(index, self.output_fps);
                let next_pts = output_pts_us(index.saturating_add(1), self.output_fps);
                let duration_us = u64::try_from(next_pts.saturating_sub(pts_us))
                    .unwrap_or(u64::MAX)
                    .max(1);
                (pts_us, duration_us)
            };
        // A clipped window keeps the partial final interval: the frame still
        // starts inside the trim but must not extend past its end.
        let duration_us = match self.clip_end_us {
            Some(end) => {
                let remaining = u64::try_from(end.saturating_sub(pts_us)).unwrap_or(0);
                duration_us.min(remaining.max(1))
            }
            None => duration_us,
        };
        TemporalFrameTiming {
            index,
            pts_us,
            duration_us,
        }
    }

    /// Iterates over every emitted frame in presentation order.
    pub fn iter(self) -> impl ExactSizeIterator<Item = TemporalFrameTiming> {
        (0..self.count).map(move |offset| self.timing(offset))
    }
}

fn output_pts_us(index: u64, fps: RationalFps) -> i64 {
    let numerator = u128::from(index)
        .checked_mul(u128::from(fps.denominator()))
        .and_then(|v| v.checked_mul(1_000_000))
        .and_then(|v| v.checked_add(u128::from(fps.numerator()) / 2))
        .unwrap_or(u128::MAX);
    let ticks = numerator / u128::from(fps.numerator()).max(1);
    i64::try_from(ticks).unwrap_or(i64::MAX)
}

/// Per-stream temporal cursor. Implementors may use it to hand out dense
/// output indices when their own clock only reports a per-frame count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TemporalStreamState {
    next_index: u64,
}

impl TemporalStreamState {
    #[must_use]
    pub const fn new() -> Self {
        Self { next_index: 0 }
    }

    /// Reserves `count` dense indices and returns the first one.
    pub fn reserve(&mut self, count: u32) -> u64 {
        let first = self.next_index;
        self.next_index = self.next_index.saturating_add(u64::from(count));
        first
    }

    #[must_use]
    pub const fn next_index(self) -> u64 {
        self.next_index
    }
}

/// A zero-cost temporal filter hook implemented by the caller (`fastconv-fx`)
/// and consumed by every video/animation backend.
pub trait VideoTemporalFilter: Send + Sync {
    /// Mutable state owned by one worker for the whole stream.
    type State: Send;

    /// Creates fully initialised state for a resolved source rate.
    ///
    /// There is deliberately no rate-free constructor: a temporal clock cannot
    /// exist before the source FPS is known, so no backend can accidentally run
    /// with an uninitialised clock.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::TemporalFilterFailed`] when the source rate
    /// cannot be represented by this filter.
    fn new_state_for_fps(&self, src_fps: RationalFps) -> Result<Self::State, PipelineError>;

    /// Whether this filter actually changes the timeline. Inactive filters let
    /// every backend keep its original, allocation-free path.
    fn is_active(&self) -> bool;

    /// Optional wall-clock trim applied before speed/FPS retiming.
    ///
    /// The default `None` keeps every historical path allocation-free. A
    /// caller that trims must also keep the audio track inside the same range;
    /// the pipeline derives both from this single value.
    fn trim(&self) -> Option<TrimRange> {
        None
    }

    /// Output frame rate the encoder and muxer must advertise for a source at
    /// `src_fps`.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::TemporalFilterFailed`] when the rate cannot be
    /// resolved.
    fn output_fps(&self, src_fps: RationalFps) -> Result<RationalFps, PipelineError>;

    /// Playback-speed multiplier for a source at `src_fps` (`1.0` keeps
    /// audio/video alignment).
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::TemporalFilterFailed`] when the source rate is
    /// not usable by this filter.
    fn effective_speed(&self, _src_fps: RationalFps) -> Result<f64, PipelineError> {
        Ok(1.0)
    }

    /// Decides how many output frames the source frame at `pts_us` produces.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::TemporalFilterFailed`] on overflow or cap
    /// violations in the caller's clock.
    fn next_frame(
        &self,
        state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, PipelineError>;
}

/// Default, zero-sized temporal filter used by every historical entry point.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopTemporalFilter;

impl VideoTemporalFilter for NoopTemporalFilter {
    type State = ();

    fn new_state_for_fps(&self, _src_fps: RationalFps) -> Result<Self::State, PipelineError> {
        Ok(())
    }

    fn is_active(&self) -> bool {
        false
    }

    fn output_fps(&self, src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
        Ok(src_fps)
    }

    fn next_frame(
        &self,
        _state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, PipelineError> {
        Ok(TemporalEmission::with_explicit(
            0,
            1,
            RationalFps::new(1, 1)?,
            pts_us,
            duration_us,
        ))
    }
}

/// Computes the exact rational frame rate from a track's packets.
///
/// Packet durations are µs-quantized, so `33_333` and `16_667` are snapped to
/// the standard CFR rate they belong to when the whole span agrees. A source
/// that does not match any standard rate falls back to the exact reduced
/// `1_000_000 / median_duration` rational.
#[must_use]
pub(crate) fn estimate_source_rational_fps(packets: &[ContainerPacket]) -> RationalFps {
    let standard: [(u32, u32); 11] = [
        (24, 1),
        (25, 1),
        (30, 1),
        (48, 1),
        (50, 1),
        (60, 1),
        (120, 1),
        (24_000, 1_001),
        (30_000, 1_001),
        (48_000, 1_001),
        (60_000, 1_001),
    ];
    let mut durations: Vec<u64> = packets
        .iter()
        .filter(|packet| packet.duration > 0)
        .map(|packet| packet.duration)
        .collect();
    let default_rate = 30;
    if durations.is_empty() {
        return RationalFps::new(default_rate, 1)
            .unwrap_or(RationalFps::new(30, 1).unwrap_or(RationalFps { num: 30, den: 1 }));
    }
    durations.sort_unstable();
    let median = durations[durations.len() / 2];
    let count = u64::try_from(packets.len()).unwrap_or(u64::MAX).max(1);
    let span = packets
        .iter()
        .map(|packet| packet.pts)
        .min()
        .and_then(|min| {
            packets
                .iter()
                .map(|packet| packet.pts)
                .max()
                .map(|max| (min, max))
        })
        .map_or(0, |(min, max)| {
            u64::try_from(max.saturating_sub(min)).unwrap_or(0)
        });
    for (num, den) in standard {
        let expected = u128::from(den)
            .saturating_mul(1_000_000)
            .saturating_add(u128::from(num) / 2)
            / u128::from(num).max(1);
        if median.abs_diff(u64::try_from(expected).unwrap_or(u64::MAX)) <= 1 {
            // The aggregate span is the tie-breaker against a misleading
            // median (for example a VFR stream with one long hold). Compute it
            // from the exact rate ratio and round once on the total: rounding
            // each frame first drifts (9 * 33_367 = 300_303 for a genuine
            // 30000/1001 span of 300_300).
            let exact_span = u128::from(count.saturating_sub(1))
                .saturating_mul(u128::from(den))
                .saturating_mul(1_000_000)
                .saturating_add(u128::from(num) / 2)
                / u128::from(num).max(1);
            if span == 0 || span.abs_diff(u64::try_from(exact_span).unwrap_or(u64::MAX)) <= 2 {
                return RationalFps::new(num, den).unwrap_or(RationalFps { num: 30, den: 1 });
            }
        }
    }
    // No standard rate matched. Keep the exact 1_000_000/median ratio as a
    // reduced rational instead of rounding it to an integer (a 7.5 FPS source
    // must not become 8 FPS for `--speed`).
    let raw_den = u128::from(median.max(1));
    let divisor = gcd_u128(1_000_000, raw_den).max(1);
    let num = 1_000_000_u128 / divisor;
    let den = raw_den / divisor;
    if let (Ok(num_u32), Ok(den_u32)) = (u32::try_from(num), u32::try_from(den)) {
        return RationalFps::new(num_u32, den_u32).unwrap_or(RationalFps { num: 30, den: 1 });
    }
    // Pathological durations (> u32::MAX µs) cannot hold both components.
    // Documented bound: keep the largest representable denominator and round
    // the matching numerator from the exact ratio, rather than collapsing to
    // an integer rate.
    let bounded_den = u128::from(u32::MAX);
    let bounded_num = (bounded_den
        .saturating_mul(1_000_000)
        .saturating_add(raw_den / 2)
        / raw_den)
        .clamp(1, u128::from(u32::MAX));
    RationalFps::new(u32::try_from(bounded_num).unwrap_or(u32::MAX), u32::MAX)
        .unwrap_or(RationalFps { num: 30, den: 1 })
}

// ---------------------------------------------------------------------------
// PCM audio filter hook
// ---------------------------------------------------------------------------

/// A caller-provided streaming filter over interleaved `f32` audio.
///
/// The pipeline never depends on a DSP crate: callers (for example
/// `fastconv-fx`) implement this trait and pass it to
/// `execute_audio_batch_with_filter` or
/// `execute_video_transcode_batch_with_all_filters`. The historical entry
/// points pass the zero-sized [`NoopAudioPcmFilter`], whose `is_active()`
/// guard is the only cost on the default path.
pub trait AudioPcmFilter: Send + Sync {
    /// Mutable state owned by one worker or one audio stream.
    type State: Send;

    /// Whether this filter actually changes samples. Inactive filters keep the
    /// exact original decode/encode path, including the direct WAV fast path.
    fn is_active(&self) -> bool;

    /// Optional wall-clock trim, shared with the video temporal filter.
    fn trim(&self) -> Option<TrimRange> {
        None
    }

    /// Trim window this filter selects internally, used only to size the
    /// filter output buffer. Unlike [`Self::trim`] it also reports a trim the
    /// filter applies inside `push` itself (standalone audio), so a short
    /// selection of a long file is not rejected for the untrimmed size.
    fn sizing_trim(&self) -> Option<TrimRange> {
        self.trim()
    }

    /// Whether the filter can retime audio to a caller-supplied speed itself.
    /// Video transcoding requires this when audio is kept and speed changes.
    fn supports_speed_sync(&self) -> bool {
        false
    }

    /// Speed factor this filter was configured with, or `1.0` when dynamic.
    fn speed_factor(&self) -> f64 {
        1.0
    }

    /// Upper bound on per-stream scratch memory, in bytes, used for buffer
    /// accounting. An inactive filter reports zero.
    fn scratch_bytes_upper_bound(&self, _sample_rate: u32, _channels: u16) -> usize {
        0
    }

    /// Upper bound, in frames, on the samples this filter appends to the
    /// caller's output buffer for one `push` of `input_frames` frames, and on
    /// what one `finish` flush appends; the larger of the two.
    ///
    /// The caller keeps that output buffer live while downstream stages run,
    /// so the bound is charged against the shared scratch budget before the
    /// downstream engine is admitted, and the caller enforces both the
    /// appended length and the buffer's retained capacity (at most twice
    /// this bound) at the output boundary — a filter must not reserve space
    /// in the caller's buffer beyond that. The default is the identity
    /// (trim/volume-only filters never expand); a filter that can expand its
    /// input or flush a buffered tail at `finish` must override this with a
    /// bound derived from its own stage geometry and the speed
    /// `new_state_with_max_bytes` will actually use (`speed_override` when
    /// given, otherwise the filter's configured speed).
    fn peak_output_upper_bound_frames(
        &self,
        input_frames: usize,
        _channels: u16,
        _speed_override: Option<f64>,
    ) -> usize {
        input_frames
    }

    /// Creates fresh state for one stream, optionally overriding the speed.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::AudioFilterFailed`] when the configuration is
    /// invalid or the filter cannot allocate its bounded working state.
    fn new_state(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
    ) -> Result<Self::State, PipelineError>;

    /// Creates fresh state for one stream bounded by `max_scratch_bytes`.
    ///
    /// Defaults to [`Self::new_state`]; budget-aware adapters wrapping
    /// `fastconv_filters::AudioSpeedProcessor::with_budget` override this so
    /// audio-speed scratch obeys the active [`ResourceBudget`].
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::AudioFilterFailed`] when the default
    /// [`Self::new_state`] rejects the configuration.
    fn new_state_with_max_bytes(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
        _max_scratch_bytes: usize,
    ) -> Result<Self::State, PipelineError> {
        self.new_state(sample_rate, channels, speed_override)
    }

    /// Feeds one frame-aligned interleaved block, appending produced output.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::AudioFilterFailed`] on invalid input.
    fn push(
        &self,
        state: &mut Self::State,
        pcm: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), PipelineError>;

    /// Flushes the filter tail into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::AudioFilterFailed`] on a filter failure.
    fn finish(&self, state: &mut Self::State, out: &mut Vec<f32>) -> Result<(), PipelineError>;
}

/// The default, zero-sized PCM filter used by every historical entry point.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopAudioPcmFilter;

impl AudioPcmFilter for NoopAudioPcmFilter {
    type State = ();

    fn is_active(&self) -> bool {
        false
    }

    fn new_state(
        &self,
        _sample_rate: u32,
        _channels: u16,
        _speed_override: Option<f64>,
    ) -> Result<Self::State, PipelineError> {
        Ok(())
    }

    fn push(
        &self,
        _state: &mut Self::State,
        _pcm: &[f32],
        _out: &mut Vec<f32>,
    ) -> Result<(), PipelineError> {
        Ok(())
    }

    fn finish(&self, _state: &mut Self::State, _out: &mut Vec<f32>) -> Result<(), PipelineError> {
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        AudioPcmFilter, NoopAudioPcmFilter, NoopSpatialFilter, Nv12Destination, Nv12Source,
        PackedFilterResult, PackedFormat, PackedSource, RationalFps, SpatialFilter,
        TemporalEmission, TemporalFrameTiming, Yuv420Destination, Yuv420Source, YuvColor,
        estimate_source_rational_fps, output_pts_us,
    };
    use crate::PipelineError;
    use crate::video_container::ContainerPacket;
    use fastconv_domain::{
        AnimationLoop, CompressionLevel, FrameSequencePlan, ImageBatchItem, ImageBatchPlan,
        ImageDimensions, ImageExecutionMode, ImageInputFormat, StackExecutionMode, StackFps,
        StackFrame, StackTargetFormat, VideoQuality,
    };
    use std::fs;
    use std::mem::size_of;
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};
    use std::process;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static PACKED_CALLS: AtomicUsize = AtomicUsize::new(0);
    static YUV_CALLS: AtomicUsize = AtomicUsize::new(0);
    static NV12_CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Nearest-neighbour test filter that always produces a fixed target size.
    pub(crate) struct TargetFilter {
        pub(crate) width: u32,
        pub(crate) height: u32,
    }

    impl SpatialFilter for TargetFilter {
        type State = ();

        fn new_state(&self) -> Self::State {}

        fn is_active(&self) -> bool {
            true
        }

        fn target_dimensions(
            &self,
            _width: u32,
            _height: u32,
        ) -> Result<(u32, u32), PipelineError> {
            Ok((self.width, self.height))
        }

        fn filter_packed(
            &self,
            _state: &mut Self::State,
            dst: &mut Vec<u8>,
            src: PackedSource<'_>,
        ) -> Result<PackedFilterResult, PipelineError> {
            PACKED_CALLS.fetch_add(1, Ordering::Relaxed);
            let channels = match src.format {
                PackedFormat::L8 => 1_usize,
                PackedFormat::La8 => 2,
                PackedFormat::Rgb8 => 3,
                PackedFormat::Rgba8 => 4,
            };
            let (sw, sh) = (
                usize::try_from(src.width).unwrap_or(0),
                usize::try_from(src.height).unwrap_or(0),
            );
            let (dw, dh) = (
                usize::try_from(self.width).unwrap_or(0),
                usize::try_from(self.height).unwrap_or(0),
            );
            let needed = dw * dh * channels;
            if dst.len() < needed {
                dst.try_reserve_exact(needed - dst.len()).map_err(|_| {
                    PipelineError::SpatialFilterFailed {
                        reason: "test filter allocation failed".to_owned(),
                    }
                })?;
            }
            dst.resize(needed, 0);
            for y in 0..dh {
                let sy = y * sh / dh.max(1);
                for x in 0..dw {
                    let sx = x * sw / dw.max(1);
                    let src_at = (sy * sw + sx) * channels;
                    let dst_at = (y * dw + x) * channels;
                    for c in 0..channels {
                        dst[dst_at + c] = src.pixels.get(src_at + c).copied().unwrap_or(0);
                    }
                }
            }
            Ok(PackedFilterResult {
                width: self.width,
                height: self.height,
                format: src.format,
                byte_len: needed,
            })
        }

        fn filter_yuv420(
            &self,
            _state: &mut Self::State,
            dst: &mut Yuv420Destination,
            src: Yuv420Source<'_>,
        ) -> Result<(), PipelineError> {
            YUV_CALLS.fetch_add(1, Ordering::Relaxed);
            let (dw, dh) = (self.width, self.height);
            let (sw, sh) = (src.width, src.height);
            let plane = |src: &[u8], w: u32, h: u32| -> Vec<u8> {
                let (usize_w, usize_h) = (
                    usize::try_from(w).unwrap_or(0),
                    usize::try_from(h).unwrap_or(0),
                );
                let (dw, dh) = (
                    usize::try_from(self.width).unwrap_or(0),
                    usize::try_from(self.height).unwrap_or(0),
                );
                (0..dh)
                    .flat_map(|y| {
                        let sy = y * usize_h / dh.max(1);
                        (0..dw).map(move |x| {
                            let sx = x * usize_w / dw.max(1);
                            src.get(sy * usize_w + sx).copied().unwrap_or(0)
                        })
                    })
                    .collect()
            };
            dst.y = plane(src.y, sw, sh);
            dst.u = plane(src.u, sw / 2, sh / 2);
            dst.v = plane(src.v, sw / 2, sh / 2);
            dst.width = dw;
            dst.height = dh;
            Ok(())
        }

        fn filter_nv12(
            &self,
            _state: &mut Self::State,
            dst: &mut Nv12Destination,
            src: Nv12Source<'_>,
        ) -> Result<(), PipelineError> {
            NV12_CALLS.fetch_add(1, Ordering::Relaxed);
            let data = self.filter_packed(
                &mut (),
                &mut dst.y,
                PackedSource {
                    pixels: src.y,
                    width: src.width,
                    height: src.height,
                    format: PackedFormat::L8,
                },
            )?;
            self.filter_packed(
                &mut (),
                &mut dst.uv,
                PackedSource {
                    pixels: src.uv,
                    width: src.width / 2,
                    height: src.height / 2,
                    format: PackedFormat::La8,
                },
            )?;
            dst.width = data.width;
            dst.height = data.height;
            Ok(())
        }
    }

    fn noop_filter_is_zero_sized_and_inactive() {
        assert_eq!(size_of::<NoopSpatialFilter>(), 0);
        let filter = NoopSpatialFilter;
        assert!(!filter.is_active());
        filter.new_state();
    }

    #[test]
    fn zero_sized_noop_and_test_filter_are_wired() {
        noop_filter_is_zero_sized_and_inactive();
        let filter = TargetFilter {
            width: 16,
            height: 12,
        };
        assert!(filter.is_active());
        assert_eq!(size_of::<<TargetFilter as SpatialFilter>::State>(), 0);
        // Neither the no-op filter nor the nearest-neighbour test filter keeps
        // scratch outside its destination, so both add zero per-worker charge.
        assert_eq!(filter.workspace_bytes(3840, 2160, 1920, 1080), 0);
        assert_eq!(NoopSpatialFilter.workspace_bytes(3840, 2160, 1920, 1080), 0);
    }

    fn temp_dir(label: &str) -> Result<PathBuf, PipelineError> {
        let dir = std::env::temp_dir().join(format!(
            "fastconv-filter-hook-{label}-{}-{}",
            process::id(),
            PACKED_CALLS.load(Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(dir)
    }

    fn write_png(path: &Path, width: u32, height: u32) -> Result<(), PipelineError> {
        let file = fs::File::create(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut encoder = fc_png::Encoder::new(std::io::BufWriter::new(file), width, height);
        encoder.set_color(fc_png::ColorType::Rgb);
        encoder.set_depth(fc_png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        let pixels = vec![96_u8; (width * height * 3) as usize];
        writer
            .write_image_data(&pixels)
            .map_err(|err| PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })
    }

    fn read_png_dimensions(path: &Path) -> Result<(u32, u32), PipelineError> {
        let decoder = fc_png::Decoder::new(std::io::BufReader::new(fs::File::open(path).map_err(
            |source| PipelineError::Io {
                path: path.to_path_buf(),
                source,
            },
        )?));
        let reader = decoder
            .read_info()
            .map_err(|err| PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        Ok((reader.info().width, reader.info().height))
    }

    #[test]
    fn image_batch_filter_scales_decoded_pixels() -> Result<(), PipelineError> {
        let root = temp_dir("image")?;
        let source = root.join("source.png");
        let target = root.join("out.png");
        write_png(&source, 32, 24)?;
        let item = ImageBatchItem::new(
            source,
            target.clone(),
            ImageInputFormat::Png,
            ImageDimensions::new(32, 24).map_err(|e| PipelineError::DecodeFailed {
                path: target.clone(),
                reason: e.to_string(),
            })?,
        )
        .map_err(|e| PipelineError::DecodeFailed {
            path: target.clone(),
            reason: e.to_string(),
        })?;
        let plan = ImageBatchPlan::new(
            vec![item],
            ImageExecutionMode::CpuPng {
                level: CompressionLevel::Fast,
            },
            NonZeroUsize::MIN,
        )
        .map_err(|e| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: e.to_string(),
        })?;
        let before = PACKED_CALLS.load(Ordering::Relaxed);
        let report = crate::execute_image_batch_with_filter(
            &plan,
            &TargetFilter {
                width: 16,
                height: 12,
            },
        )?;
        assert_eq!(report.files_converted().get(), 1);
        assert!(PACKED_CALLS.load(Ordering::Relaxed) > before);
        assert_eq!(read_png_dimensions(&target)?, (16, 12));
        fs::remove_dir_all(&root).map_err(|source| PipelineError::Io {
            path: root.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn mixed_resolution_stack_requires_and_invokes_filter() -> Result<(), PipelineError> {
        let root = temp_dir("stack")?;
        let (a, b, target) = (
            root.join("a.png"),
            root.join("b.png"),
            root.join("out.webp"),
        );
        write_png(&a, 32, 24)?;
        write_png(&b, 16, 12)?;
        let dim = |w, h| {
            ImageDimensions::new(w, h).map_err(|e| PipelineError::DecodeFailed {
                path: target.clone(),
                reason: e.to_string(),
            })
        };
        let frames = vec![
            StackFrame::with_dimensions(a.clone(), ImageInputFormat::Png, false, dim(32, 24)?)
                .map_err(|e| PipelineError::DecodeFailed {
                    path: a.clone(),
                    reason: e.to_string(),
                })?,
            StackFrame::with_dimensions(b.clone(), ImageInputFormat::Png, false, dim(16, 12)?)
                .map_err(|e| PipelineError::DecodeFailed {
                    path: b.clone(),
                    reason: e.to_string(),
                })?,
        ];
        let plan = FrameSequencePlan::new(
            frames,
            dim(16, 12)?,
            StackFps::DEFAULT,
            target.clone(),
            StackExecutionMode::animation(
                StackTargetFormat::Webp,
                VideoQuality::DEFAULT,
                AnimationLoop::Infinite,
            ),
            NonZeroUsize::MIN,
        )
        .map_err(|e| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: e.to_string(),
        })?;
        // Without a filter the mixed geometry is rejected at execution time.
        assert!(crate::execute_frame_sequence(&plan).is_err());
        let before = PACKED_CALLS.load(Ordering::Relaxed);
        let report = crate::execute_frame_sequence_with_filter(
            &plan,
            &TargetFilter {
                width: 16,
                height: 12,
            },
        )?;
        assert_eq!(report.frames_encoded().get(), 2);
        assert!(PACKED_CALLS.load(Ordering::Relaxed) >= before + 2);
        fs::remove_dir_all(&root).map_err(|source| PipelineError::Io {
            path: root.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn explicit_emission_keeps_duplicates_in_presentation_order() {
        let fps = RationalFps::new(25, 1).unwrap_or(RationalFps { num: 25, den: 1 });
        let emission = TemporalEmission::with_explicit(0, 2, fps, 1_000_000, 40_000);
        let timings: Vec<TemporalFrameTiming> = emission.iter().collect();
        assert_eq!(timings.len(), 2);
        assert_eq!(timings[0].pts_us, 1_000_000);
        assert_eq!(timings[1].pts_us, 1_040_000);
        assert!(timings[0].pts_us < timings[1].pts_us);
        assert!(timings.iter().all(|timing| timing.duration_us > 0));

        // One explicit frame is the no-op path: source timing stays exact.
        let single = TemporalEmission::with_explicit(7, 1, fps, 123_456, 78_900);
        assert_eq!(
            single.timing(0),
            TemporalFrameTiming {
                index: 7,
                pts_us: 123_456,
                duration_us: 78_900,
            }
        );
    }

    #[test]
    fn clipped_emission_excludes_frames_past_the_boundary_and_keeps_the_partial_interval() {
        let fps = RationalFps::new(10, 1).unwrap_or(RationalFps { num: 10, den: 1 });
        // Five 100 ms frames on the output grid, clipped at 450 ms: every frame
        // starts inside the window and the last keeps its 50 ms partial interval.
        let emission = TemporalEmission::new(0, 5, fps).with_clip_end(450_000);
        let timings: Vec<TemporalFrameTiming> = emission.iter().collect();
        assert_eq!(timings.len(), 5);
        assert_eq!(timings[4].pts_us, 400_000);
        assert_eq!(timings[4].duration_us, 50_000);

        // A frame starting at or after the exclusive boundary is not emitted.
        assert_eq!(
            TemporalEmission::new(0, 3, fps)
                .with_clip_end(250_000)
                .count(),
            3
        );
        assert_eq!(
            TemporalEmission::new(0, 3, fps)
                .with_clip_end(150_000)
                .count(),
            2
        );

        // When a multi-frame emission collapses to one frame, its duration is
        // the output interval clipped to the boundary, not the whole source
        // frame duration.
        let emission =
            TemporalEmission::with_explicit(0, 5, fps, 0, 1_000_000).with_clip_end(50_000);
        assert_eq!(emission.count(), 1);
        assert_eq!(emission.timing(0).duration_us, 50_000);
    }

    #[test]
    fn estimates_exact_30000_over_1001_from_cfr_span() {
        let fps = RationalFps::new(30_000, 1_001).unwrap_or(RationalFps { num: 30, den: 1 });
        let packets: Vec<ContainerPacket> = (0..10_u64)
            .map(|index| ContainerPacket {
                track: 0,
                pts: output_pts_us(index, fps),
                dts: 0,
                duration: 33_367,
                keyframe: index == 0,
                data: Vec::new(),
            })
            .collect();
        let estimated = estimate_source_rational_fps(&packets);
        assert_eq!(
            (estimated.numerator(), estimated.denominator()),
            (30_000, 1_001)
        );
    }

    #[test]
    fn fallback_keeps_fractional_source_rate() {
        let packets: Vec<ContainerPacket> = (0..4_u64)
            .map(|index| ContainerPacket {
                track: 0,
                pts: i64::try_from(index * 133_333).unwrap_or(i64::MAX),
                dts: 0,
                duration: 133_333,
                keyframe: index == 0,
                data: Vec::new(),
            })
            .collect();
        let estimated = estimate_source_rational_fps(&packets);
        assert_eq!(
            (estimated.numerator(), estimated.denominator()),
            (1_000_000, 133_333)
        );
        assert!((estimated.as_f64() - 7.5).abs() < 0.001);
        assert_ne!((estimated.numerator(), estimated.denominator()), (8, 1));
    }

    #[test]
    fn noop_audio_filter_is_a_zero_cost_zst() {
        let filter = NoopAudioPcmFilter;
        assert_eq!(std::mem::size_of_val(&filter), 0);
        assert!(!filter.is_active());
        assert!(!filter.supports_speed_sync());
        assert_eq!(filter.speed_factor(), 1.0);
        assert_eq!(filter.scratch_bytes_upper_bound(48_000, 8), 0);
        filter.new_state(48_000, 2, None).unwrap_or(());
        let mut out = Vec::new();
        filter.push(&mut (), &[0.5, -0.5], &mut out).unwrap_or(());
        filter.finish(&mut (), &mut out).unwrap_or(());
        assert_eq!(out, Vec::<f32>::new());
    }

    #[test]
    fn speed_scaled_shift_divides_the_lead_in_by_speed() {
        use crate::video_transcode::speed_scaled_shift;
        assert_eq!(speed_scaled_shift(3_000_000, 0, 2.0), 1_500_000);
        assert_eq!(speed_scaled_shift(3_000_000, 0, 0.5), 6_000_000);
        assert_eq!(speed_scaled_shift(4_000_000, 1_000_000, 1.5), 2_000_000);
        assert_eq!(speed_scaled_shift(0, 1_000_000, 2.0), -500_000);
    }

    #[test]
    fn capped_nv12_call_is_rejected_when_the_filter_cannot_enforce_it() {
        // A filter that only implements the unbounded hook must not silently
        // ignore a shared-cap ceiling.
        let filter = TargetFilter {
            width: 2,
            height: 2,
        };
        // `TargetFilter` keeps no state; the point is the default bounded hook.
        filter.new_state();
        let mut dst = Nv12Destination::default();
        let src = Nv12Source {
            y: &[0_u8; 4],
            uv: &[0_u8; 2],
            width: 2,
            height: 2,
            y_pitch: 2,
            uv_pitch: 2,
            color: YuvColor::default(),
        };
        assert!(matches!(
            filter.filter_nv12_within(&mut (), &mut dst, src, 1024),
            Err(crate::PipelineError::SpatialFilterFailed { .. })
        ));
        assert_eq!(filter.retained_scratch_bytes(&()), 0);
    }
}
