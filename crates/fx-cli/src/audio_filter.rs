//! Shared audio speed flag parsing and rejection for commands where a speed
//! filter is not implemented. Speed execution lives in `audio_extra.rs`.

use crate::{duplicate_flag, flag_value};
use fastconv_domain::{AudioSpeedMode, SpeedFactor};

/// Consumes the audio-only `--speed` / `--audio-speed` pair.
///
/// # Errors
///
/// Returns a diagnostic for duplicate flags, missing values, or malformed
/// speed factors/modes.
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

/// Consumes `--audio-speed value` or `--audio-speed=value`.
///
/// # Errors
///
/// Returns a diagnostic for a duplicate flag, a missing value, or an invalid
/// audio speed mode.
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

#[cfg(test)]
mod tests {
    use super::{audio_speed_flag_rejection, consume_audio_speed_flag};
    use fastconv_domain::AudioSpeedMode;

    #[test]
    fn consumes_both_syntaxes() -> Result<(), String> {
        let mut mode = None;
        assert!(
            consume_audio_speed_flag(
                "--audio-speed",
                &["--audio-speed", "resample"],
                0,
                &mut mode
            )?
            .is_some()
        );
        assert_eq!(mode, Some(AudioSpeedMode::Resample));
        assert!(audio_speed_flag_rejection("--audio-speed", "convert").is_some());
        Ok(())
    }
}
