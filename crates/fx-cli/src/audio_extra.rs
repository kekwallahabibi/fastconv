//! Bridges streaming trim/volume flags into the pipeline's [`AudioPcmFilter`]
//! hook. Inactive chains keep the direct WAV fast path untouched.

use fastconv_domain::{SpeedFactor, TrimRange, VolumeGain};
use fastconv_filters::{
    AudioSpeedMode, AudioSpeedProcessor, DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES, MAX_AUDIO_CHANNELS,
    audio_speed_finish_output_upper_bound_frames, audio_speed_output_upper_bound_frames,
    audio_speed_workspace_upper_bound,
};
use fastconv_pipeline::{AudioPcmFilter, PipelineError};

use crate::{duplicate_flag, flag_value};

/// CLI-collected trim + volume request.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct AudioExtraArgs {
    pub(crate) trim: Option<TrimRange>,
    pub(crate) volume: Option<VolumeGain>,
}

impl AudioExtraArgs {
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        self.trim.is_some() || self.volume.is_some()
    }
}

/// Consumes `--trim` / `--volume` in either flag syntax.
///
/// # Errors
///
/// Returns a diagnostic for duplicates, missing values, or malformed values.
pub(crate) fn consume_extra_audio_flag(
    arg: &str,
    args: &[&str],
    index: usize,
    trim: &mut Option<TrimRange>,
    volume: &mut Option<VolumeGain>,
) -> Result<Option<usize>, String> {
    for (flag, is_trim) in [("--trim", true), ("--volume", false)] {
        let matched = arg == flag || arg.starts_with(&format!("{flag}="));
        if !matched {
            continue;
        }
        if (is_trim && trim.is_some()) || (!is_trim && volume.is_some()) {
            return Err(duplicate_flag(flag));
        }
        let value = if let Some(inline) = arg
            .strip_prefix(flag)
            .and_then(|rest| rest.strip_prefix('='))
        {
            if inline.is_empty() {
                return Err(format!("missing value for {flag}"));
            }
            inline
        } else {
            flag_value(args, index, flag)?
        };
        if is_trim {
            *trim = Some(TrimRange::parse(value).map_err(|err| err.to_string())?);
        } else {
            *volume = Some(VolumeGain::parse(value).map_err(|err| err.to_string())?);
        }
        return Ok(Some(if arg == flag { index + 2 } else { index + 1 }));
    }
    Ok(None)
}

/// Rejects trim/volume on commands that do not implement them.
pub(crate) fn extra_audio_flag_rejection(arg: &str, command: &str) -> Option<String> {
    for flag in ["--trim", "--volume"] {
        if arg == flag || arg.starts_with(&format!("{flag}=")) {
            return Some(format!(
                "{flag} is not supported for `{command}`; use `fastconv-fx audio` or `fastconv-fx video`"
            ));
        }
    }
    None
}

/// Per-stream state in mandatory execution order: trim, speed, volume.
///
/// `trimmed` and `sped` are reusable stage buffers; volume is applied to the
/// final samples as they are appended to the pipeline's output buffer.
pub(crate) struct State {
    trim: Option<TrimSelector>,
    speed: Option<AudioSpeedProcessor>,
    trimmed: Vec<f32>,
    sped: Vec<f32>,
}

/// Selects the trim window without touching sample amplitudes.
///
/// The shared `AudioTrimVolumeProcessor` clamps to `[-1.0, 1.0]` on every push,
/// even at unity gain; using it as an intermediate stage would flatten
/// over-range float PCM before the final volume stage could scale it.
struct TrimSelector {
    range: TrimRange,
    sample_rate: u32,
    channels: u16,
    next_frame: u64,
    kept_frames: u64,
}

impl TrimSelector {
    fn push(&mut self, pcm: &[f32], out: &mut Vec<f32>) -> Result<(), PipelineError> {
        let channels = usize::from(self.channels);
        if !pcm.len().is_multiple_of(channels) {
            return Err(AudioExtraFilterAdapter::error(format!(
                "audio block of {} samples is not aligned to {channels} channels",
                pcm.len()
            )));
        }
        let rate = u128::from(self.sample_rate);
        for frame in pcm.chunks_exact(channels) {
            let index = self.next_frame;
            self.next_frame = self.next_frame.saturating_add(1);
            let offset_us = u128::from(index).saturating_mul(1_000_000) / rate;
            let pts_us = i64::try_from(offset_us).unwrap_or(i64::MAX);
            if self.range.contains(pts_us) {
                // Copy verbatim: gain and clamping belong to the final stage.
                out.extend_from_slice(frame);
                self.kept_frames = self.kept_frames.saturating_add(1);
            }
        }
        Ok(())
    }
}

/// Frames in one pipeline PCM chunk; bounds both reusable stage buffers.
const STAGE_CHUNK_FRAMES: usize = 4096;

/// Streaming audio filter combining speed, trim and volume.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AudioExtraFilterAdapter {
    trim: Option<TrimRange>,
    volume: VolumeGain,
    /// When `true` the video pipeline owns trim selection and the adapter only
    /// applies volume; when `false` (standalone `audio`) the adapter trims.
    pipeline_trim: bool,
    video_dynamic: bool,
    speed: Option<f64>,
    speed_mode: AudioSpeedMode,
}

impl AudioExtraFilterAdapter {
    /// Builds an adapter for standalone audio, optionally with speed.
    #[must_use]
    pub(crate) fn new(args: AudioExtraArgs, speed: Option<f64>, mode: AudioSpeedMode) -> Self {
        Self {
            trim: args.trim,
            volume: args.volume.unwrap_or(VolumeGain::UNITY),
            pipeline_trim: false,
            video_dynamic: false,
            speed,
            speed_mode: mode,
        }
    }

    /// Builds an adapter for `video`, where trim is applied by the pipeline.
    #[must_use]
    pub(crate) fn for_video(
        args: AudioExtraArgs,
        speed: Option<f64>,
        mode: AudioSpeedMode,
    ) -> Self {
        let mut adapter = Self::new(args, speed, mode);
        adapter.pipeline_trim = true;
        adapter.video_dynamic = true;
        adapter
    }

    fn error(err: impl std::fmt::Display) -> PipelineError {
        PipelineError::AudioFilterFailed {
            reason: err.to_string(),
        }
    }

    /// Final stage: gain followed by the shared `[-1.0, 1.0]` clamp.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the value is clamped to [-1.0, 1.0] before narrowing to f32"
    )]
    fn apply_volume(&self, samples: &[f32], out: &mut Vec<f32>) {
        let gain = self.volume.get();
        for sample in samples {
            let scaled = f64::from(*sample) * gain;
            // Non-finite input must not poison the encoder: silence it.
            let finite = if scaled.is_finite() { scaled } else { 0.0 };
            out.push(finite.clamp(-1.0, 1.0) as f32);
        }
    }
}

impl AudioPcmFilter for AudioExtraFilterAdapter {
    type State = State;

    fn is_active(&self) -> bool {
        self.video_dynamic
            || self.trim.is_some()
            || !self.volume.is_unity()
            || self
                .speed
                .is_some_and(|speed| !fastconv_domain::SpeedFactor::is_unity_value(speed))
    }

    fn trim(&self) -> Option<TrimRange> {
        self.pipeline_trim.then_some(self.trim).flatten()
    }

    fn supports_speed_sync(&self) -> bool {
        self.video_dynamic || self.speed.is_none()
    }

    fn speed_factor(&self) -> f64 {
        self.speed.unwrap_or(1.0)
    }

    fn scratch_bytes_upper_bound(&self, _sample_rate: u32, channels: u16) -> usize {
        if !self.is_active() {
            return 0;
        }
        // The video path receives its speed from the temporal clock, so bound
        // the worst-case six-stage chain there instead of assuming 1x.
        let bound_speed = self
            .speed
            .or(self.video_dynamic.then_some(64.0))
            .filter(|value| !SpeedFactor::is_unity_value(*value));
        let workspace = bound_speed.map_or(0, |value| {
            audio_speed_workspace_upper_bound(channels, value, self.speed_mode)
        });
        // Reusable stage buffers: the trimmed piece (one PCM chunk) plus the
        // sped piece, whose peak is the speed processor's per-push output
        // bound for one chunk — a slowdown expands it well past one chunk.
        // Per-push output peaks at the slowest speed the clock can emit, so
        // a video job takes the maximum of both ends of the clock range.
        // Stage buffers are retained across pushes (`clear` keeps capacity),
        // and Vec growth can leave capacity at twice the peak length.
        let sped_frames = bound_speed.map_or(STAGE_CHUNK_FRAMES, |value| {
            let bound =
                audio_speed_output_upper_bound_frames(STAGE_CHUNK_FRAMES, value, self.speed_mode);
            if self.video_dynamic {
                bound.max(audio_speed_output_upper_bound_frames(
                    STAGE_CHUNK_FRAMES,
                    SpeedFactor::MIN,
                    self.speed_mode,
                ))
            } else {
                bound
            }
        });
        let stages = usize::from(channels.min(MAX_AUDIO_CHANNELS))
            .saturating_mul(STAGE_CHUNK_FRAMES.saturating_add(sped_frames))
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        workspace.saturating_add(stages)
    }

    fn peak_output_upper_bound_frames(
        &self,
        input_frames: usize,
        _channels: u16,
        speed_override: Option<f64>,
    ) -> usize {
        let speed = speed_override
            .or(self.speed)
            .filter(|value| !SpeedFactor::is_unity_value(*value));
        match speed {
            Some(value) => {
                audio_speed_output_upper_bound_frames(input_frames, value, self.speed_mode).max(
                    audio_speed_finish_output_upper_bound_frames(value, self.speed_mode),
                )
            }
            None => input_frames,
        }
    }

    fn new_state(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
    ) -> Result<Self::State, PipelineError> {
        self.new_state_with_max_bytes(
            sample_rate,
            channels,
            speed_override,
            DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES,
        )
    }

    fn new_state_with_max_bytes(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
        max_scratch_bytes: usize,
    ) -> Result<Self::State, PipelineError> {
        let speed = speed_override.or(self.speed);
        let speed_processor = speed
            .filter(|value| !SpeedFactor::is_unity_value(*value))
            .map(|value| {
                AudioSpeedProcessor::with_max_buffer_bytes(
                    sample_rate,
                    channels,
                    value,
                    self.speed_mode,
                    max_scratch_bytes,
                )
                .map_err(Self::error)
            })
            .transpose()?;
        // Standalone `audio` owns the trim; `video` selects frames in its
        // pipeline, so that adapter only applies volume at the final stage.
        let trim = if let (false, Some(range)) = (self.pipeline_trim, self.trim) {
            if sample_rate == 0 || channels == 0 {
                return Err(Self::error(format!(
                    "invalid audio format for trim/volume: {sample_rate} Hz, {channels} channels"
                )));
            }
            Some(TrimSelector {
                range,
                sample_rate,
                channels,
                next_frame: 0,
                kept_frames: 0,
            })
        } else {
            None
        };
        Ok(State {
            trim,
            speed: speed_processor,
            trimmed: Vec::new(),
            sped: Vec::new(),
        })
    }

    fn push(
        &self,
        state: &mut Self::State,
        pcm: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), PipelineError> {
        // 1. Trim selects the source window before any time stretching.
        let trimmed = if let Some(trim) = state.trim.as_mut() {
            state.trimmed.clear();
            trim.push(pcm, &mut state.trimmed).map_err(Self::error)?;
            state.trimmed.as_slice()
        } else {
            pcm
        };
        // 2. Speed stretches the already-trimmed samples.
        let sped = if let Some(speed) = state.speed.as_mut() {
            state.sped.clear();
            speed.push(trimmed, &mut state.sped).map_err(Self::error)?;
            state.sped.as_slice()
        } else {
            trimmed
        };
        // 3. Volume and clamp are always the final operation.
        self.apply_volume(sped, out);
        Ok(())
    }

    fn finish(&self, state: &mut Self::State, out: &mut Vec<f32>) -> Result<(), PipelineError> {
        if state
            .trim
            .as_ref()
            .is_some_and(|trim| trim.kept_frames == 0)
        {
            return Err(Self::error("trim selected no audio frames"));
        }
        let Some(speed) = state.speed.as_mut() else {
            return Ok(());
        };
        state.sped.clear();
        speed.finish(&mut state.sped).map_err(Self::error)?;
        self.apply_volume(&state.sped, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioExtraArgs, AudioExtraFilterAdapter, consume_extra_audio_flag};
    use fastconv_domain::{AudioSpeedMode, SpeedFactor, TrimRange, VolumeGain};
    use fastconv_pipeline::AudioPcmFilter;

    #[test]
    fn parses_both_extra_audio_flags() -> Result<(), String> {
        let mut trim = None;
        let mut volume = None;
        for arg in ["--trim=1..2", "--volume=-6dB"] {
            let args = [arg];
            assert!(consume_extra_audio_flag(arg, &args, 0, &mut trim, &mut volume)?.is_some());
        }
        assert_eq!(
            trim,
            Some(TrimRange::parse("1..2").map_err(|e| e.to_string())?)
        );
        assert!(volume.is_some());
        Ok(())
    }

    #[test]
    fn trim_runs_before_speed_and_volume() -> Result<(), String> {
        let trim = TrimRange::parse("0.5..1.5").map_err(|e| e.to_string())?;
        let volume = VolumeGain::new(0.5).map_err(|e| e.to_string())?;
        let speed = SpeedFactor::new(2.0).map_err(|e| e.to_string())?;
        // Two seconds of full-scale audio at 10 Hz: only 0.5..1.5 s is visible.
        let pcm = vec![1.0_f32; 20];
        let filter = |speed: Option<SpeedFactor>| -> Result<Vec<f32>, String> {
            let adapter = AudioExtraFilterAdapter::new(
                AudioExtraArgs {
                    trim: Some(trim),
                    volume: Some(volume),
                },
                speed.map(SpeedFactor::get),
                AudioSpeedMode::Resample,
            );
            let mut state = adapter.new_state(10, 1, None).map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            adapter
                .push(&mut state, &pcm, &mut out)
                .map_err(|e| e.to_string())?;
            adapter
                .finish(&mut state, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(out)
        };

        let trimmed_only = filter(None)?;
        assert_eq!(
            trimmed_only.len(),
            10,
            "trim must select exactly one second"
        );
        assert!(
            trimmed_only
                .iter()
                .all(|sample| (*sample - 0.5).abs() < 1e-4),
            "volume must be the final stage: {trimmed_only:?}"
        );

        let sped_output = filter(Some(speed))?;
        // The trim must run first: one selected second becomes ~0.5 s at 2x,
        // whereas speed-before-trim would yield two seconds of output.
        assert!(
            (4..=6).contains(&sped_output.len()),
            "expected about 5 output frames, got {}",
            sped_output.len()
        );
        assert!(
            sped_output
                .iter()
                .all(|sample| (0.0..=0.5).contains(sample)),
            "volume clamps the final output: {sped_output:?}"
        );
        Ok(())
    }

    #[test]
    fn trim_preserves_over_range_samples_for_final_volume() -> Result<(), String> {
        let trim = TrimRange::parse("0..2").map_err(|e| e.to_string())?;
        let volume = VolumeGain::new(0.5).map_err(|e| e.to_string())?;
        let adapter = AudioExtraFilterAdapter::new(
            AudioExtraArgs {
                trim: Some(trim),
                volume: Some(volume),
            },
            None,
            AudioSpeedMode::Resample,
        );
        let mut state = adapter.new_state(10, 1, None).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        // Both frames fall inside the trim window. The intermediate trim stage
        // must not clamp 1.5 to 1.0 before the final 0.5 gain is applied.
        adapter
            .push(&mut state, &[1.5, -1.5], &mut out)
            .map_err(|e| e.to_string())?;
        adapter
            .finish(&mut state, &mut out)
            .map_err(|e| e.to_string())?;
        assert_eq!(out, vec![0.75, -0.75]);
        Ok(())
    }

    #[test]
    fn adapter_is_active_only_when_a_filter_is_requested() -> Result<(), String> {
        let inactive = AudioExtraFilterAdapter::new(
            AudioExtraArgs::default(),
            Some(SpeedFactor::new(1.0).map_err(|e| e.to_string())?.get()),
            AudioSpeedMode::PreservePitch,
        );
        assert!(!inactive.is_active());
        let active = AudioExtraFilterAdapter::new(
            AudioExtraArgs {
                volume: Some(VolumeGain::new(2.0).map_err(|e| e.to_string())?),
                ..AudioExtraArgs::default()
            },
            None,
            AudioSpeedMode::PreservePitch,
        );
        assert!(active.is_active());
        Ok(())
    }
}
