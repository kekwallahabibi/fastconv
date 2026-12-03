//! Bridges `fastconv-filters`' streaming audio speed processor into the
//! pipeline's zero-cost [`AudioPcmFilter`] hook.

use crate::{duplicate_flag, flag_value};
use fastconv_domain::{AudioSpeedMode, SpeedFactor};
use fastconv_filters::{AudioSpeedProcessor, DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES};
use fastconv_pipeline::{AudioPcmFilter, PipelineError};

/// Consumes `--audio-speed value` or `--audio-speed=value` in either command.
pub(crate) fn consume_audio_speed_flag(
    arg: &str,
    args: &[&str],
    index: usize,
    mode: &mut Option<AudioSpeedMode>,
) -> Result<Option<usize>, String> {
    if arg != "--audio-speed" && !arg.starts_with("--audio-speed=") {
        return Ok(None);
    }
    if mode.is_some() {
        return Err(duplicate_flag("--audio-speed"));
    }
    let raw = if let Some(value) = arg.strip_prefix("--audio-speed=") {
        if value.is_empty() {
            return Err("missing value for --audio-speed".to_owned());
        }
        value
    } else {
        flag_value(args, index, "--audio-speed")?
    };
    *mode = Some(AudioSpeedMode::parse(raw).map_err(|err| err.to_string())?);
    Ok(Some(if arg.starts_with("--audio-speed=") {
        index + 1
    } else {
        index + 2
    }))
}

/// Rejects `--audio-speed` on commands that do not implement it.
pub(crate) fn audio_speed_flag_rejection(arg: &str, command: &str) -> Option<String> {
    if arg == "--audio-speed" || arg.starts_with("--audio-speed=") {
        Some(format!(
            "--audio-speed is not supported for `{command}`; use `fastconv-fx audio` or `fastconv-fx video` to change audio speed"
        ))
    } else {
        None
    }
}

/// Consumes audio-only `--speed` / `--audio-speed` flags.
pub(crate) fn consume_audio_speed_pair(
    arg: &str,
    args: &[&str],
    index: usize,
    speed: &mut Option<SpeedFactor>,
    mode: &mut Option<AudioSpeedMode>,
) -> Result<Option<usize>, String> {
    if let Some(next) = consume_audio_speed_flag(arg, args, index, mode)? {
        return Ok(Some(next));
    }
    if arg != "--speed" && !arg.starts_with("--speed=") {
        return Ok(None);
    }
    if speed.is_some() {
        return Err(duplicate_flag("--speed"));
    }
    let raw = if let Some(value) = arg.strip_prefix("--speed=") {
        if value.is_empty() {
            return Err("missing value for --speed".to_owned());
        }
        value
    } else {
        flag_value(args, index, "--speed")?
    };
    *speed = Some(SpeedFactor::parse(raw).map_err(|err| err.to_string())?);
    Ok(Some(if arg.starts_with("--speed=") {
        index + 1
    } else {
        index + 2
    }))
}

/// Per-stream state owned by one audio worker.
pub(crate) struct AudioSpeedState {
    processor: AudioSpeedProcessor,
}

/// Fixed speed for `fastconv-fx audio`, or dynamic speed supplied by the video
/// temporal clock for `fastconv-fx video --speed` / `--fps-mode conform`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AudioSpeedFilterAdapter {
    mode: AudioSpeedMode,
    fixed_speed: Option<f64>,
}

impl AudioSpeedFilterAdapter {
    pub(crate) fn fixed(speed: SpeedFactor, mode: AudioSpeedMode) -> Self {
        Self {
            mode,
            fixed_speed: Some(speed.get()),
        }
    }

    pub(crate) fn for_video(mode: AudioSpeedMode) -> Self {
        Self {
            mode,
            fixed_speed: None,
        }
    }

    fn configured_speed(&self, speed_override: Option<f64>) -> f64 {
        speed_override.or(self.fixed_speed).unwrap_or(1.0)
    }
}

impl AudioPcmFilter for AudioSpeedFilterAdapter {
    type State = AudioSpeedState;

    fn is_active(&self) -> bool {
        // The video adapter is always active so it can receive the clock's
        // speed override; a fixed near-unity speed is completely inactive.
        // Use the domain predicate so the CLI, DSP and pipeline agree exactly.
        self.fixed_speed
            .is_none_or(|speed| !SpeedFactor::is_unity_value(speed))
    }

    fn supports_speed_sync(&self) -> bool {
        self.fixed_speed.is_none()
    }

    fn speed_factor(&self) -> f64 {
        self.fixed_speed.unwrap_or(1.0)
    }

    fn scratch_bytes_upper_bound(&self, sample_rate: u32, channels: u16) -> usize {
        // A dynamic video adapter gets its real speed later as a clock
        // override in `new_state`; `speed_factor()` is the idle 1.0 and would
        // report zero scratch, undercounting the batch admission budget.
        // Budget the worst speed the domain actually permits instead.
        let speeds = [
            self.fixed_speed.unwrap_or(SpeedFactor::MIN),
            SpeedFactor::MIN,
            0.5,
            2.0,
            SpeedFactor::MAX,
        ];
        let candidates = if self.fixed_speed.is_some() {
            &speeds[..1]
        } else {
            &speeds[1..]
        };
        candidates
            .iter()
            .filter_map(|&speed| {
                AudioSpeedProcessor::new(sample_rate, channels, speed, self.mode)
                    .ok()
                    .map(|processor| processor.scratch_bytes())
            })
            .max()
            // A constructor failure must never undercount the budget: no
            // constructible processor can exceed the processor's byte cap.
            .unwrap_or(DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES)
    }

    fn new_state(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
    ) -> Result<Self::State, PipelineError> {
        let processor = AudioSpeedProcessor::new(
            sample_rate,
            channels,
            self.configured_speed(speed_override),
            self.mode,
        )
        .map_err(|err| PipelineError::AudioFilterFailed {
            reason: err.to_string(),
        })?;
        Ok(AudioSpeedState { processor })
    }

    fn push(
        &self,
        state: &mut Self::State,
        pcm: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), PipelineError> {
        state
            .processor
            .push(pcm, out)
            .map_err(|err| PipelineError::AudioFilterFailed {
                reason: err.to_string(),
            })
    }

    fn finish(&self, state: &mut Self::State, out: &mut Vec<f32>) -> Result<(), PipelineError> {
        state
            .processor
            .finish(out)
            .map_err(|err| PipelineError::AudioFilterFailed {
                reason: err.to_string(),
            })
    }
}
