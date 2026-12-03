//! Bridges `fastconv-filters`' drift-free frame clock into the pipeline's
//! zero-cost [`VideoTemporalFilter`] hook. The pipeline never depends on the
//! filter crate; this adapter lives in the CLI exactly like `ScaleSpatialFilter`.

use fastconv_domain::filters::TargetFps;
use fastconv_domain::{
    FilterError, FpsMode, SpeedFactor, TemporalFilter, TrimRange, VideoFilterChain,
};
use fastconv_filters::{RationalFps as FilterRational, TemporalFrameClock};
use fastconv_pipeline::{PipelineError, RationalFps, TemporalEmission, VideoTemporalFilter};

/// CLI-collected temporal request shared by `fastconv-fx video`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TemporalArgs {
    pub(crate) speed: Option<SpeedFactor>,
    pub(crate) fps: Option<TargetFps>,
    pub(crate) mode: FpsMode,
}

impl Default for TemporalArgs {
    fn default() -> Self {
        Self {
            speed: None,
            fps: None,
            mode: FpsMode::Resample,
        }
    }
}

/// Consumes one `--speed`, `--fps` or `--fps-mode` flag in either
/// `--flag value` or `--flag=value` form. Returns the next argument index when
/// it matched.
///
/// # Errors
///
/// Returns a diagnostic for a duplicate flag, a missing value or an invalid
/// speed, rate or mode.
pub(crate) fn consume_temporal_flag(
    arg: &str,
    args: &[&str],
    index: usize,
    speed: &mut Option<SpeedFactor>,
    fps: &mut Option<TargetFps>,
    mode: &mut Option<FpsMode>,
) -> Result<Option<usize>, String> {
    if let Some(raw) = arg.strip_prefix("--speed=") {
        if speed.is_some() {
            return Err(crate::duplicate_flag("--speed"));
        }
        *speed = Some(parse_speed(raw)?);
        return Ok(Some(index + 1));
    }
    if let Some(raw) = arg.strip_prefix("--fps=") {
        if fps.is_some() {
            return Err(crate::duplicate_flag("--fps"));
        }
        *fps = Some(parse_fps(raw)?);
        return Ok(Some(index + 1));
    }
    if let Some(raw) = arg.strip_prefix("--fps-mode=") {
        if mode.is_some() {
            return Err(crate::duplicate_flag("--fps-mode"));
        }
        *mode = Some(parse_mode(raw)?);
        return Ok(Some(index + 1));
    }
    match arg {
        "--speed" => {
            if speed.is_some() {
                return Err(crate::duplicate_flag("--speed"));
            }
            *speed = Some(parse_speed(crate::flag_value(args, index, "--speed")?)?);
            Ok(Some(index + 2))
        }
        "--fps" => {
            if fps.is_some() {
                return Err(crate::duplicate_flag("--fps"));
            }
            *fps = Some(parse_fps(crate::flag_value(args, index, "--fps")?)?);
            Ok(Some(index + 2))
        }
        "--fps-mode" => {
            if mode.is_some() {
                return Err(crate::duplicate_flag("--fps-mode"));
            }
            *mode = Some(parse_mode(crate::flag_value(args, index, "--fps-mode")?)?);
            Ok(Some(index + 2))
        }
        _ => Ok(None),
    }
}

fn parse_speed(raw: &str) -> Result<SpeedFactor, String> {
    SpeedFactor::parse(raw).map_err(|err| err.to_string())
}

fn parse_fps(raw: &str) -> Result<TargetFps, String> {
    TargetFps::parse(raw).map_err(|err| err.to_string())
}

fn parse_mode(raw: &str) -> Result<FpsMode, String> {
    FpsMode::parse(raw).map_err(|err| err.to_string())
}

/// Validates the collected temporal flags after parsing.
///
/// # Errors
///
/// Returns an actionable diagnostic for an orphan `--fps-mode` or a
/// `--speed` combined with conform mode.
pub(crate) fn finish_temporal(
    speed: Option<SpeedFactor>,
    fps: Option<TargetFps>,
    mode: Option<FpsMode>,
) -> Result<TemporalArgs, String> {
    let mode = if let Some(explicit_mode) = mode {
        // An explicitly requested mode without a target rate has no timeline
        // to operate on. Never silently treat it as the resample default.
        if fps.is_none() {
            return Err(match explicit_mode {
                FpsMode::Conform => "--fps-mode conform requires --fps <rate>".to_owned(),
                FpsMode::Resample => "--fps-mode requires --fps <rate>".to_owned(),
            });
        }
        explicit_mode
    } else {
        FpsMode::default()
    };
    let args = TemporalArgs { speed, fps, mode };
    // `TemporalFilter::from_options` is the single canonical boundary validator.
    args.filter().map_err(|err| err.to_string())?;
    Ok(args)
}

/// Rejection message for commands with no video timeline path (`convert`,
/// `remux`, `audio`).
#[must_use]
pub(crate) fn temporal_flag_rejection(arg: &str, command: &str) -> Option<String> {
    let flag = if arg == "--speed" || arg.starts_with("--speed=") {
        Some("--speed")
    } else if arg == "--fps-mode" || arg.starts_with("--fps-mode=") {
        Some("--fps-mode")
    } else if arg == "--fps" || arg.starts_with("--fps=") {
        Some("--fps")
    } else {
        None
    }?;
    Some(format!(
        "{flag} is not supported for `{command}`; use `fastconv-fx video` to change video timing"
    ))
}

impl TemporalArgs {
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        self.speed.is_some() || self.fps.is_some()
    }

    /// Builds the single legal temporal filter, rejecting orphan modes and
    /// explicit speed combined with conform at the boundary.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] for an illegal combination.
    pub(crate) fn filter(self) -> Result<Option<TemporalFilter>, FilterError> {
        TemporalFilter::from_options(self.speed, self.fps, self.mode)
    }

    /// Inserts this request into a video filter chain.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] for an illegal combination.
    pub(crate) fn video_chain(
        self,
        chain: VideoFilterChain,
    ) -> Result<VideoFilterChain, FilterError> {
        let mut chained = chain;
        chained = chained.with_temporal(self.filter()?);
        Ok(chained)
    }
}

/// One worker's clock, always created with the exact source rate resolved by
/// the pipeline so a speed filter without `--fps` keeps the source rate.
pub(crate) struct TemporalState {
    clock: TemporalFrameClock,
    /// Effective source-to-output time ratio as an exact rational.
    speed_num: u64,
    speed_den: u64,
    /// Constant output-time shift for the first kept frame's offset from the
    /// trim start. The clock origins itself at the first frame it receives, so
    /// without this shift a trimmed speed/FPS stream starts at time zero.
    trim_shift_us: Option<i64>,
}

/// Zero-cost adapter from a validated domain filter to the pipeline hook.
pub(crate) struct TemporalFilterAdapter {
    filter: Option<TemporalFilter>,
    trim: Option<TrimRange>,
}

impl TemporalFilterAdapter {
    /// Builds an adapter, rejecting illegal option combinations.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when `args` cannot form a legal filter.
    pub(crate) fn new(args: TemporalArgs) -> Result<Self, FilterError> {
        Ok(Self {
            filter: Some(args.filter()?.ok_or(FilterError::ConformRequiresFps)?),
            trim: None,
        })
    }

    /// Builds an adapter that only applies a trim, with no rate change.
    #[must_use]
    pub(crate) fn trim_only(trim: TrimRange) -> Self {
        Self {
            filter: None,
            trim: Some(trim),
        }
    }

    /// Builds an adapter combining a temporal filter and a trim.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] for illegal option combinations.
    pub(crate) fn with_trim(args: TemporalArgs, trim: TrimRange) -> Result<Self, FilterError> {
        let mut adapter = Self::new(args)?;
        adapter.trim = Some(trim);
        Ok(adapter)
    }
}

/// Exact source-to-output time ratio, so a trim offset can be converted to
/// output presentation time without f64 rounding.
fn speed_ratio(filter: TemporalFilter, src: FilterRational) -> Result<(u64, u64), PipelineError> {
    let rational = match filter {
        TemporalFilter::ResampleFps { .. } => return Ok((1, 1)),
        TemporalFilter::Speed { speed, .. } => {
            FilterRational::from_speed(speed).map_err(|err| temporal_error(err.to_string()))?
        }
        TemporalFilter::ConformFps { fps } => {
            let out =
                FilterRational::from_target(fps).map_err(|err| temporal_error(err.to_string()))?;
            out.divided_by(src)
                .map_err(|err| temporal_error(err.to_string()))?
        }
    };
    Ok((
        u64::from(rational.numerator()),
        u64::from(rational.denominator()),
    ))
}

fn to_pipeline_fps(fps: FilterRational) -> Result<RationalFps, PipelineError> {
    RationalFps::new(fps.numerator(), fps.denominator())
}

fn to_filter_fps(fps: RationalFps) -> Result<FilterRational, PipelineError> {
    FilterRational::new(fps.numerator(), fps.denominator()).map_err(|err| {
        PipelineError::TemporalFilterFailed {
            reason: err.to_string(),
        }
    })
}

fn temporal_error(reason: impl Into<String>) -> PipelineError {
    PipelineError::TemporalFilterFailed {
        reason: reason.into(),
    }
}

impl VideoTemporalFilter for TemporalFilterAdapter {
    type State = TemporalState;

    fn new_state_for_fps(&self, src_fps: RationalFps) -> Result<Self::State, PipelineError> {
        let src = to_filter_fps(src_fps)?;
        let filter = self.filter.unwrap_or(TemporalFilter::ResampleFps {
            fps: TargetFps::new(src_fps.as_f64()).map_err(|err| temporal_error(err.to_string()))?,
        });
        let (speed_num, speed_den) = speed_ratio(filter, src)?;
        let clock =
            TemporalFrameClock::new(filter, src).map_err(|err| temporal_error(err.to_string()))?;
        Ok(TemporalState {
            clock,
            speed_num,
            speed_den,
            trim_shift_us: None,
        })
    }

    fn is_active(&self) -> bool {
        self.filter.is_some() || self.trim.is_some()
    }

    fn trim(&self) -> Option<TrimRange> {
        self.trim
    }

    fn output_fps(&self, src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
        let Some(filter) = self.filter else {
            return Ok(src_fps);
        };
        let src = to_filter_fps(src_fps)?;
        let clock =
            TemporalFrameClock::new(filter, src).map_err(|err| temporal_error(err.to_string()))?;
        to_pipeline_fps(clock.output_fps())
    }

    fn effective_speed(&self, src_fps: RationalFps) -> Result<f64, PipelineError> {
        let Some(filter) = self.filter else {
            return Ok(1.0);
        };
        filter
            .effective_speed(src_fps.as_f64())
            .map_err(|err| temporal_error(err.to_string()))
    }

    fn next_frame(
        &self,
        state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, PipelineError> {
        // Trim runs before the speed/FPS clock and rebases kept frames to the
        // start of the selected range, i.e. the shared file timeline origin.
        let (pts_us, keep) = match self.trim {
            Some(trim) if trim.contains(pts_us) => (
                pts_us.saturating_sub(i64::try_from(trim.start_us()).unwrap_or(i64::MAX)),
                true,
            ),
            Some(_) => (pts_us, false),
            None => (pts_us, true),
        };
        if !keep {
            return Ok(TemporalEmission::with_explicit(
                0,
                0,
                RationalFps::new(1, 1)?,
                pts_us,
                duration_us,
            ));
        }
        if self.filter.is_none() {
            return Ok(TemporalEmission::with_explicit(
                0,
                1,
                RationalFps::new(1, 1)?,
                pts_us,
                duration_us,
            ));
        }
        // The clock origins itself at the first frame it receives, which would
        // make a kept frame starting one second after the trim start play at
        // time zero. Offset every emission by that first frame's distance from
        // the trim start, converted to output time by the effective speed.
        if state.trim_shift_us.is_none() {
            // `pts_us` is already rebased to the trim start by the selection
            // above, so it is exactly the offset that must be preserved.
            let shift = self.trim.map_or(0, |_| {
                let scaled = (i128::from(pts_us) * i128::from(state.speed_den)
                    + i128::from(state.speed_num) / 2)
                    / i128::from(state.speed_num).max(1);
                i64::try_from(scaled).unwrap_or(i64::MAX)
            });
            state.trim_shift_us = Some(shift);
        }
        let emission = state
            .clock
            .next_frame(pts_us, duration_us)
            .map_err(|err| temporal_error(err.to_string()))?;
        let out_fps = to_pipeline_fps(emission.output_fps())?;
        let natural = TemporalEmission::new(emission.first_index(), emission.count(), out_fps);
        if let Some(shift) = state.trim_shift_us
            && shift != 0
            && emission.count() > 0
        {
            let timing = natural.timing(0);
            return Ok(TemporalEmission::with_explicit(
                emission.first_index(),
                emission.count(),
                out_fps,
                timing.pts_us.saturating_add(shift),
                timing.duration_us,
            ));
        }
        Ok(natural)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emitted_pts(
        adapter: &TemporalFilterAdapter,
        frames: &[(i64, u64)],
    ) -> Result<Vec<i64>, String> {
        let src_fps = RationalFps::new(10, 1).map_err(|err| err.to_string())?;
        let mut state = adapter
            .new_state_for_fps(src_fps)
            .map_err(|err| err.to_string())?;
        let mut pts = Vec::new();
        for &(frame_pts, duration_us) in frames {
            let emission = adapter
                .next_frame(&mut state, frame_pts, duration_us)
                .map_err(|err| err.to_string())?;
            if !emission.is_dropped() {
                pts.extend(emission.iter().map(|timing| timing.pts_us));
            }
        }
        Ok(pts)
    }

    #[test]
    fn trim_offset_is_preserved_with_speed_and_fps() -> Result<(), String> {
        // A non-zero trim start also guards against subtracting it twice.
        let trim = TrimRange::parse("1..4").map_err(|err| err.to_string())?;
        // Video begins one second after the trim start at 10 fps.
        let frames: Vec<(i64, u64)> = (0_i64..6)
            .map(|index| (2_000_000 + index * 100_000, 100_000))
            .collect();

        let trim_only = TemporalFilterAdapter::trim_only(trim);
        let trim_only_pts = emitted_pts(&trim_only, &frames)?;
        assert_eq!(trim_only_pts.first(), Some(&1_000_000));

        let speed = SpeedFactor::new(2.0).map_err(|err| err.to_string())?;
        let speed_adapter = TemporalFilterAdapter::with_trim(
            TemporalArgs {
                speed: Some(speed),
                ..TemporalArgs::default()
            },
            trim,
        )
        .map_err(|err| err.to_string())?;
        let speed_pts = emitted_pts(&speed_adapter, &frames)?;
        assert_eq!(
            speed_pts.first(),
            Some(&500_000),
            "a frame one second after trim start plays at 0.5 s at 2x"
        );
        // The clock keeps the source output rate, so it drops alternate frames
        // at 2x. What must match the trim-only path is the *start* offset, not
        // a frame-by-frame division of the slower timeline.
        assert_eq!(
            speed_pts.len(),
            3,
            "2x at 10 fps emits 3 frames: {speed_pts:?}"
        );
        assert_eq!(
            speed_pts,
            [500_000_i64, 600_000, 700_000],
            "speed timeline must start at trim offset / speed"
        );

        let fps = TargetFps::parse("20").map_err(|err| err.to_string())?;
        let fps_adapter = TemporalFilterAdapter::with_trim(
            TemporalArgs {
                fps: Some(fps),
                ..TemporalArgs::default()
            },
            trim,
        )
        .map_err(|err| err.to_string())?;
        let fps_pts = emitted_pts(&fps_adapter, &frames)?;
        assert_eq!(
            fps_pts.first(),
            trim_only_pts.first(),
            "FPS-only must preserve the trim offset: {fps_pts:?}"
        );
        Ok(())
    }

    #[test]
    fn rejects_orphan_fps_mode_without_fps() -> Result<(), String> {
        for (mode, fragment) in [
            (FpsMode::Resample, "--fps-mode requires --fps <rate>"),
            (FpsMode::Conform, "--fps-mode conform requires --fps <rate>"),
        ] {
            let error = finish_temporal(None, None, Some(mode))
                .err()
                .unwrap_or_default();
            assert_eq!(error, fragment, "orphan {mode}");
        }
        assert!(finish_temporal(None, None, None).is_ok());
        let fps = TargetFps::parse("24").map_err(|err| err.to_string())?;
        assert!(finish_temporal(None, Some(fps), Some(FpsMode::Resample)).is_ok());
        Ok(())
    }
}
