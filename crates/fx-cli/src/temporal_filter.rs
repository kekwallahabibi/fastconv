//! Bridges `fastconv-filters`' drift-free frame clock into the pipeline's
//! zero-cost [`VideoTemporalFilter`] hook. The pipeline never depends on the
//! filter crate; this adapter lives in the CLI exactly like `ScaleSpatialFilter`.

use fastconv_domain::filters::TargetFps;
use fastconv_domain::{FilterError, FpsMode, SpeedFactor, TemporalFilter, VideoFilterChain};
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
        Ok(VideoFilterChain::new(
            chain.scale(),
            chain.algorithm(),
            self.filter()?,
            chain.audio_speed_mode(),
        ))
    }
}

/// One worker's clock, always created with the exact source rate resolved by
/// the pipeline so a speed filter without `--fps` keeps the source rate.
pub(crate) struct TemporalState {
    clock: TemporalFrameClock,
}

/// Zero-cost adapter from a validated domain filter to the pipeline hook.
pub(crate) struct TemporalFilterAdapter {
    filter: TemporalFilter,
}

impl TemporalFilterAdapter {
    /// Builds an adapter, rejecting illegal option combinations.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when `args` cannot form a legal filter.
    pub(crate) fn new(args: TemporalArgs) -> Result<Self, FilterError> {
        Ok(Self {
            filter: args.filter()?.ok_or(FilterError::ConformRequiresFps)?,
        })
    }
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
        let clock = TemporalFrameClock::new(self.filter, src)
            .map_err(|err| temporal_error(err.to_string()))?;
        Ok(TemporalState { clock })
    }

    fn is_active(&self) -> bool {
        true
    }

    fn output_fps(&self, src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
        let src = to_filter_fps(src_fps)?;
        let clock = TemporalFrameClock::new(self.filter, src)
            .map_err(|err| temporal_error(err.to_string()))?;
        to_pipeline_fps(clock.output_fps())
    }

    fn effective_speed(&self, src_fps: RationalFps) -> Result<f64, PipelineError> {
        self.filter
            .effective_speed(src_fps.as_f64())
            .map_err(|err| temporal_error(err.to_string()))
    }

    fn next_frame(
        &self,
        state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, PipelineError> {
        let emission = state
            .clock
            .next_frame(pts_us, duration_us)
            .map_err(|err| temporal_error(err.to_string()))?;
        Ok(TemporalEmission::new(
            emission.first_index(),
            emission.count(),
            to_pipeline_fps(emission.output_fps())?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
