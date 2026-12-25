use std::num::NonZeroUsize;
use std::path::PathBuf;

use crate::{
    audio_extra::{AudioExtraArgs, AudioExtraFilterAdapter, consume_extra_audio_flag},
    audio_filter::consume_audio_speed_pair,
    duplicate_flag, flag_value, parse_threads,
    spatial_filter::spatial_flag_rejection,
};
use fastconv_domain::{
    AudioBitDepth, AudioFilterChain, AudioOptionChannels, AudioOptionSampleRate, AudioOutputFormat,
    AudioRateControl, AudioSpeedMode, AudioTargetCodec, HardwareBackend, SpeedFactor, TrimRange,
    VolumeGain, u64_to_f64,
};

pub(crate) const AUDIO_HELP: &str = r"fastconv-fx audio - convert audio files

Usage:
  fastconv-fx audio <source> <target> [--to <format>] [--codec <codec>]
                 [--bitrate <rate> | --quality <0..=100>] [--sample-rate <hz>]
                 [--channels <1..=8>] [--bit-depth <8|16|24|32|f32>]
                 [--track <N>] [--threads <N>] [--backend <name>]
                  [--speed <factor>] [--audio-speed <preserve-pitch|resample>]
                  [--trim <start..end>] [--volume <factor|+/-XdB>]

Arguments:
  <source>              Source audio file, video file, or directory
  <target>              Target file or directory

Options:
  --to <format>         Output format; directory batches default to flac, single
                        files infer it from the target extension: flac, wav,
                        opus, ogg, mp3, aac, m4a, alac, aiff
  --codec <codec>       Codec inside the container: vorbis, opus, flac, aac,
                        alac, pcm, mp3. Defaults follow the container:
                        ogg -> vorbis, m4a -> aac, and every other format has
                        a single codec. Valid pairs: ogg with vorbis/opus/flac,
                        m4a with aac/alac; all other formats accept only their
                        default. --codec must agree with --to and the target
                        extension; incompatible pairs are rejected.
  --bitrate <rate>      Lossy target bitrate: 128k, 192K, 320kbps, bare kbps
                        below 1000 (e.g. 192), or bare bps (e.g. 192000).
                        Ranges: mp3 32-320k, vorbis/aac 32-512k, opus 6-510k.
                        Mutually exclusive with --quality; rejected by
                        lossless codecs (pcm, flac, alac).
  --quality <0..=100>   Quality-based rate control, supported by mp3, vorbis
                        and opus (mp3 selects a constant bitrate per tier).
                        mutually exclusive with --bitrate; aac has no VBR quality
                        mode (use --bitrate) and lossless codecs reject it.
  --sample-rate <hz>    Resample output to this rate. Opus accepts only 48000;
                        mp3 and aac accept only their codec rate tables; alac
                        accepts 8000..=65535 (M4A stores a 16.16 fixed-point rate).
  --channels <1..=8>    Output channel count (mp3/opus 1-2, aac/vorbis 1-6
                        excluding 4, pcm/flac/alac 1-8). Remixing is deterministic.
  --bit-depth <...>     Lossless PCM depth: 8, 16, 24, 32 or f32. Accepted by
                        pcm; flac accepts 8/16/24 and alac accepts 16.
                        Rejected by all lossy codecs. Default follows the source
                        where the target stores it; otherwise float to flac gives
                        24-bit integer, and float or 8-bit input to alac gives
                        16-bit.
  --track <N>           Zero-based audio track to extract (default 0). Only
                        meaningful for video sources; out-of-range indices and
                        pure-audio files with --track 1 are rejected.
  --speed <factor>      Change playback speed without changing the sample rate
                         (range 0.0625x..=64x). With --audio-speed preserve-pitch
                         (default) the original pitch is kept with WSOLA; with
                         resample the pitch shifts with speed. --speed=2x and
                         --audio-speed=resample are also accepted.
   --audio-speed <mode>  preserve-pitch (default) or resample; requires --speed.
   --trim <start..end>   Keep only the given time range (seconds or
                         HH:MM:SS[.mmm]); applied before speed and volume
   --volume <gain>       Linear gain (>=0) or a signed dB value such as -6dB;
                         samples are clamped to [-1.0, 1.0] after scaling
   --threads <N>         Number of parallel workers
  --backend <name>      cpu (default). Audio runs on CPU only; GPU backends
                        nvenc, vaapi, qsv, amf, videotoolbox, vulkan,
                        mediacodec and v4l2 are rejected explicitly - no silent CPU fallback.
  -h, --help            Print this help

Supported input formats:
  wav, flac, mp3, ogg (Vorbis, Opus, Ogg FLAC), opus, aac (ADTS), m4a (AAC/ALAC), alac, aiff
  Opus input is CELT-only; other Opus modes are rejected.
  Video containers with an extractable audio track: mp4, mov, mkv, webm, avi, ts
  Output aliases: wave -> wav, oga -> ogg, aif/aifc -> aiff
  Lossless outputs: wav, flac, ogg (--codec flac), m4a (--codec alac), alac, aiff
  ALAC writes an M4A container; use a .m4a or .alac target extension.";

pub(crate) fn print_audio_help() {
    println!("{AUDIO_HELP}");
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AudioArgs {
    source: PathBuf,
    target: PathBuf,
    to: Option<AudioOutputFormat>,
    codec: Option<AudioTargetCodec>,
    rate_control: AudioRateControl,
    sample_rate: Option<AudioOptionSampleRate>,
    channels: Option<AudioOptionChannels>,
    bit_depth: Option<AudioBitDepth>,
    track: Option<usize>,
    threads: Option<NonZeroUsize>,
    backend: HardwareBackend,
    speed: Option<SpeedFactor>,
    audio_speed_mode: AudioSpeedMode,
    trim: Option<TrimRange>,
    volume: Option<VolumeGain>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AudioCommand {
    Help,
    Run(AudioArgs),
}

fn parse_target_format(value: &str) -> Result<AudioOutputFormat, String> {
    match value {
        "flac" => Ok(AudioOutputFormat::Flac),
        "wav" | "wave" => Ok(AudioOutputFormat::Wav),
        "opus" => Ok(AudioOutputFormat::Opus),
        "ogg" | "oga" => Ok(AudioOutputFormat::Ogg),
        "mp3" => Ok(AudioOutputFormat::Mp3),
        "aac" => Ok(AudioOutputFormat::Aac),
        "m4a" => Ok(AudioOutputFormat::M4a),
        "alac" => Ok(AudioOutputFormat::Alac),
        "aiff" | "aif" | "aifc" => Ok(AudioOutputFormat::Aiff),
        other => Err(format!(
            "unknown audio format '{other}' (expected flac, wav, opus, ogg, mp3, aac, m4a, alac, or aiff)"
        )),
    }
}

/// Raw encoding flag values collected at the CLI boundary.
///
/// Values are stored verbatim: parsing and validation happen exactly once, in
/// `fastconv-probe`'s `parse_audio_encoding_request`. This state only tracks flag
/// presence, duplicates, and missing values.
#[derive(Default)]
struct AudioOptionState {
    codec: Option<String>,
    bitrate: Option<String>,
    quality: Option<String>,
    sample_rate: Option<String>,
    channels: Option<String>,
    bit_depth: Option<String>,
    track: Option<String>,
}

impl AudioOptionState {
    /// Returns the next argument index when `flag` is an encoding flag.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for duplicate flags or missing values.
    fn parse(&mut self, flag: &str, args: &[&str], index: usize) -> Result<Option<usize>, String> {
        let slot = match flag {
            "--codec" => &mut self.codec,
            "--bitrate" => &mut self.bitrate,
            "--quality" => &mut self.quality,
            "--sample-rate" => &mut self.sample_rate,
            "--channels" => &mut self.channels,
            "--bit-depth" => &mut self.bit_depth,
            "--track" => &mut self.track,
            _ => return Ok(None),
        };
        if slot.is_some() {
            return Err(duplicate_flag(flag));
        }
        let raw = flag_value(args, index, flag)?;
        *slot = Some(raw.to_owned());
        Ok(Some(index + 2))
    }
}

/// Parses `fastconv-fx audio` arguments without touching the file system.
///
/// # Errors
///
/// Returns a diagnostic for missing positional arguments, duplicate flags, malformed values,
/// unknown flags, or combining `--bitrate` with `--quality`.
pub(crate) fn parse_audio_args(args: &[&str]) -> Result<AudioCommand, String> {
    let mut positional = Vec::new();
    let mut to = None;
    let mut options = AudioOptionState::default();
    let mut threads = None;
    let mut backend = None;
    let mut speed = None;
    let mut audio_speed_mode = None;
    let mut trim = None;
    let mut volume = None;
    let mut index = 0_usize;

    while let Some(&arg) = args.get(index) {
        if let Some(next) = options.parse(arg, args, index)? {
            index = next;
            continue;
        }
        if let Some(next) = consume_extra_audio_flag(arg, args, index, &mut trim, &mut volume)? {
            index = next;
            continue;
        }
        if let Some(next) =
            consume_audio_speed_pair(arg, args, index, &mut speed, &mut audio_speed_mode)?
        {
            index = next;
            continue;
        }
        match arg {
            "-h" | "--help" => return Ok(AudioCommand::Help),
            "--to" => {
                if to.is_some() {
                    return Err(duplicate_flag("--to"));
                }
                to = Some(parse_target_format(flag_value(args, index, "--to")?)?);
                index += 2;
            }
            "--threads" => {
                let (parsed, next) = parse_threads(args, index, threads.is_some())?;
                threads = Some(parsed);
                index = next;
            }
            "--backend" => {
                if backend.is_some() {
                    return Err(duplicate_flag("--backend"));
                }
                backend = Some(crate::parse_backend(flag_value(args, index, "--backend")?)?);
                index += 2;
            }
            flag if flag.starts_with('-') => {
                if let Some(message) = spatial_flag_rejection(flag, "audio") {
                    return Err(message);
                }
                return Err(format!("unknown flag '{flag}'"));
            }
            value => {
                positional.push(value);
                index += 1;
            }
        }
    }

    let [source, target] = positional.as_slice() else {
        return Err(
            "expected `fastconv-fx audio <source> <target> [--to <flac|wav|opus|ogg|mp3|aac|m4a|alac|aiff>] [--options]`".to_owned(),
        );
    };

    // Hand the raw encoding values to the boundary parser once, so validation of
    // external input lives in fastconv-probe and domain only ever sees valid types.
    let request = fastconv_probe::parse_audio_encoding_request(
        options.codec.as_deref(),
        options.bitrate.as_deref(),
        options.quality.as_deref(),
        options.sample_rate.as_deref(),
        options.channels.as_deref(),
        options.bit_depth.as_deref(),
    )?;

    let track = options
        .track
        .as_deref()
        .map(fastconv_probe::parse_audio_track)
        .transpose()
        .map_err(|err| err.to_string())?;
    if audio_speed_mode.is_some() && speed.is_none() {
        return Err("--audio-speed requires --speed".to_owned());
    }
    let audio_speed_mode = audio_speed_mode.unwrap_or_default();

    Ok(AudioCommand::Run(AudioArgs {
        source: PathBuf::from(*source),
        target: PathBuf::from(*target),
        to,
        codec: request.codec,
        rate_control: request.rate_control,
        sample_rate: request.sample_rate,
        channels: request.channels,
        bit_depth: request.bit_depth,
        track,
        threads,
        backend: backend.unwrap_or(HardwareBackend::Cpu),
        speed,
        audio_speed_mode,
        trim,
        volume,
    }))
}

/// Orchestrates probe → domain → pipeline for one audio file or a mixed audio batch.
///
/// # Errors
///
/// Returns a diagnostic if probing, planning, decoding, or encoding fails. GPU backends are
/// rejected by the domain layer without a silent CPU fallback.
pub(crate) fn run_audio(args: &AudioArgs) -> Result<(), String> {
    let plan = fastconv_probe::prepare_audio_batch(
        &args.source,
        &args.target,
        args.to,
        args.threads,
        args.backend,
        fastconv_probe::AudioEncodingRequest {
            codec: args.codec,
            rate_control: args.rate_control,
            sample_rate: args.sample_rate,
            channels: args.channels,
            bit_depth: args.bit_depth,
            track: args.track,
        },
    )
    .map_err(|err| err.to_string())?;

    let extra = AudioExtraArgs {
        trim: args.trim,
        volume: args.volume,
    };
    let mut audio_chain =
        AudioFilterChain::new(args.speed, args.audio_speed_mode).map_err(|err| err.to_string())?;
    if let Some(trim) = args.trim {
        audio_chain = audio_chain.with_trim(trim);
    }
    if let Some(volume) = args.volume {
        audio_chain = audio_chain.with_volume(volume);
    }
    fastconv_filters::validate_audio_batch_plan(&plan, &audio_chain)
        .map_err(|err| err.to_string())?;

    let report = if extra.is_active() || args.speed.is_some_and(|speed| !speed.is_unity()) {
        let speed = args
            .speed
            .filter(|speed| !speed.is_unity())
            .map(SpeedFactor::get);
        let filter = AudioExtraFilterAdapter::new(extra, speed, args.audio_speed_mode);
        fastconv_pipeline::execute_audio_batch_with_filter(&plan, &filter)
            .map_err(|err| err.to_string())?
    } else {
        fastconv_pipeline::execute_audio_batch(&plan).map_err(|err| err.to_string())?
    };
    println!(
        "converted {} audio file(s) [{} | {} thread(s)]: {:.2} MB -> {:.2} MB in {:.1} ms ({:.2} MB/s)",
        report.files_converted(),
        plan.mode(),
        report.worker_threads_used(),
        u64_to_f64(report.total_input_bytes().get()) / 1_000_000.0,
        u64_to_f64(report.total_output_bytes().get()) / 1_000_000.0,
        report.duration().as_secs_f64() * 1_000.0,
        report.megabytes_per_sec(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastconv_domain::{AudioOptionBitrate, AudioQuality, GpuBackend};

    #[test]
    fn help_documents_only_implemented_flags() {
        assert!(AUDIO_HELP.contains("Usage:\n  fastconv-fx audio <source> <target>"));
        for flag in [
            "--to",
            "--codec <codec>",
            "--bitrate <rate>",
            "--quality <0..=100>",
            "--sample-rate <hz>",
            "--channels <1..=8>",
            "--bit-depth <8|16|24|32|f32>",
            "--track <N>",
            "--threads",
            "--backend",
            "-h, --help",
        ] {
            assert!(AUDIO_HELP.contains(flag), "missing {flag} in audio help");
        }
        for format in [
            "flac", "wav", "opus", "ogg", "mp3", "aac", "m4a", "alac", "aiff",
        ] {
            assert!(
                AUDIO_HELP.contains(format),
                "missing {format} in audio help"
            );
        }
        assert!(AUDIO_HELP.contains("ogg -> vorbis"));
        assert!(AUDIO_HELP.contains("m4a -> aac"));
        assert!(AUDIO_HELP.contains("Ogg FLAC"));
        assert!(AUDIO_HELP.contains("vorbis/aac 32-512k"));
        assert!(AUDIO_HELP.contains("opus 6-510k"));
        assert!(AUDIO_HELP.contains("pcm/flac/alac 1-8"));
        assert!(AUDIO_HELP.contains("no silent CPU fallback"));
        assert!(AUDIO_HELP.contains("ALAC writes an M4A container"));
        assert!(AUDIO_HELP.contains("mp4, mov, mkv, webm, avi, ts"));
        assert!(AUDIO_HELP.contains("mutually exclusive with --bitrate"));
        assert!(AUDIO_HELP.contains("use --bitrate"));
        assert!(!AUDIO_HELP.contains("--lossless"));
        assert!(!AUDIO_HELP.contains("Commands:"));
    }

    #[test]
    fn parses_default_and_flagged_args() -> Result<(), String> {
        assert_eq!(parse_audio_args(&["--help"])?, AudioCommand::Help);
        let defaults = parse_audio_args(&["in.wav", "out.flac"])?;
        assert_eq!(
            defaults,
            AudioCommand::Run(AudioArgs {
                source: PathBuf::from("in.wav"),
                target: PathBuf::from("out.flac"),
                to: None,
                codec: None,
                rate_control: AudioRateControl::Default,
                sample_rate: None,
                channels: None,
                bit_depth: None,
                track: None,
                threads: None,
                backend: HardwareBackend::Cpu,
                speed: None,
                audio_speed_mode: AudioSpeedMode::PreservePitch,
                trim: None,
                volume: None,
            })
        );

        let AudioCommand::Run(flagged) = parse_audio_args(&[
            "in_dir",
            "out_dir",
            "--to",
            "opus",
            "--bitrate",
            "192k",
            "--sample-rate",
            "48000",
            "--channels",
            "2",
            "--bit-depth",
            "f32",
            "--threads",
            "4",
            "--backend",
            "nvenc",
        ])?
        else {
            return Err("expected audio run args".to_owned());
        };
        assert_eq!(flagged.to, Some(AudioOutputFormat::Opus));
        assert_eq!(
            flagged.rate_control,
            AudioRateControl::Bitrate(
                AudioOptionBitrate::new(192_000).map_err(|err| err.to_string())?
            )
        );
        assert_eq!(
            flagged.sample_rate,
            Some(AudioOptionSampleRate::new(48_000).map_err(|err| err.to_string())?)
        );
        assert_eq!(
            flagged.channels,
            Some(AudioOptionChannels::new(2).map_err(|err| err.to_string())?)
        );
        assert_eq!(flagged.bit_depth, Some(AudioBitDepth::Float32));
        assert_eq!(flagged.threads, NonZeroUsize::new(4));
        assert_eq!(flagged.backend, HardwareBackend::Gpu(GpuBackend::Nvenc));
        Ok(())
    }

    #[test]
    fn parses_every_target_format_and_alias() -> Result<(), String> {
        let expected = [
            ("flac", AudioOutputFormat::Flac),
            ("wav", AudioOutputFormat::Wav),
            ("wave", AudioOutputFormat::Wav),
            ("opus", AudioOutputFormat::Opus),
            ("ogg", AudioOutputFormat::Ogg),
            ("oga", AudioOutputFormat::Ogg),
            ("mp3", AudioOutputFormat::Mp3),
            ("aac", AudioOutputFormat::Aac),
            ("m4a", AudioOutputFormat::M4a),
            ("alac", AudioOutputFormat::Alac),
            ("aiff", AudioOutputFormat::Aiff),
            ("aif", AudioOutputFormat::Aiff),
            ("aifc", AudioOutputFormat::Aiff),
        ];
        for (name, format) in expected {
            let AudioCommand::Run(parsed) = parse_audio_args(&["a", "b", "--to", name])? else {
                return Err("expected audio run args".to_owned());
            };
            assert_eq!(parsed.to, Some(format), "wrong format for '--to {name}'");
        }
        Ok(())
    }

    #[test]
    fn parses_codec_values_through_the_probe_boundary() -> Result<(), String> {
        for (raw, expected) in [
            ("vorbis", AudioTargetCodec::Vorbis),
            (" Opus ", AudioTargetCodec::Opus),
            ("FLAC", AudioTargetCodec::Flac),
            ("aac", AudioTargetCodec::Aac),
            ("alac", AudioTargetCodec::Alac),
            ("pcm", AudioTargetCodec::Pcm),
            ("MP3", AudioTargetCodec::Mp3),
        ] {
            let AudioCommand::Run(parsed) = parse_audio_args(&["a.wav", "b.ogg", "--codec", raw])?
            else {
                return Err("expected audio run args".to_owned());
            };
            assert_eq!(parsed.codec, Some(expected), "--codec {raw}");
        }
        for args in [
            vec!["a", "b", "--codec", "wma"],
            vec!["a", "b", "--codec"],
            vec!["a", "b", "--codec", "flac", "--codec", "opus"],
        ] {
            assert!(
                parse_audio_args(&args).is_err(),
                "{args:?} must be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn parses_bitrate_and_quality_ladders() -> Result<(), String> {
        for (raw, bps) in [
            ("128k", 128_000),
            ("320kbps", 320_000),
            ("6", 6_000),
            ("128000", 128_000),
        ] {
            let AudioCommand::Run(parsed) = parse_audio_args(&["a", "b", "--bitrate", raw])? else {
                return Err("expected audio run args".to_owned());
            };
            assert_eq!(
                parsed.rate_control,
                AudioRateControl::Bitrate(
                    AudioOptionBitrate::new(bps).map_err(|err| err.to_string())?
                ),
                "--bitrate {raw}"
            );
        }
        let AudioCommand::Run(quality) = parse_audio_args(&["a", "b", "--quality", "85"])? else {
            return Err("expected audio run args".to_owned());
        };
        assert_eq!(
            quality.rate_control,
            AudioRateControl::Quality(AudioQuality::new(85).map_err(|err| err.to_string())?)
        );
        Ok(())
    }

    #[test]
    fn parses_audio_speed_flags_in_both_syntaxes() -> Result<(), String> {
        let AudioCommand::Run(parsed) =
            parse_audio_args(&["a", "b", "--speed", "2", "--audio-speed", "resample"])?
        else {
            return Err("expected a run command".to_owned());
        };
        assert_eq!(parsed.speed.map(SpeedFactor::get), Some(2.0));
        assert_eq!(parsed.audio_speed_mode, AudioSpeedMode::Resample);
        let AudioCommand::Run(parsed) =
            parse_audio_args(&["a", "b", "--speed=0.5", "--audio-speed=preserve-pitch"])?
        else {
            return Err("expected a run command".to_owned());
        };
        assert_eq!(parsed.speed.map(SpeedFactor::get), Some(0.5));
        assert_eq!(parsed.audio_speed_mode, AudioSpeedMode::PreservePitch);
        assert!(parse_audio_args(&["a", "b", "--audio-speed", "resample"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--speed", "2", "--speed", "3"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--speed", "2", "--audio-speed", "x"]).is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_audio_args() {
        assert!(parse_audio_args(&["only-source"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--to", "wma"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--to", "flac", "--to", "wav"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--threads", "0"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--backend", "magic"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--unknown"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bitrate", "128k", "--quality", "80"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--quality", "80", "--bitrate", "128k"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bitrate", "128k", "--bitrate", "192k"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--quality", "80", "--quality", "90"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--quality", "101"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--quality", "-1"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bitrate", "abc"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bitrate"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--quality"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--sample-rate"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--sample-rate", "0"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--sample-rate", "abc"]).is_err());
        assert!(
            parse_audio_args(&["a", "b", "--sample-rate", "48000", "--sample-rate", "44100"])
                .is_err()
        );
        assert!(parse_audio_args(&["a", "b", "--channels"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--channels", "0"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--channels", "9"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--channels", "abc"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--channels", "2", "--channels", "4"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bit-depth"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bit-depth", "64"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--bit-depth", "16", "--bit-depth", "32"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--track"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--track", "-1"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--track", "abc"]).is_err());
        assert!(parse_audio_args(&["a", "b", "--track", "1", "--track", "2"]).is_err());
    }

    #[test]
    fn rejects_scale_flags_with_actionable_message() {
        for args in [
            vec!["a.wav", "b.flac", "--scale", "16x12"],
            vec!["a.wav", "b.flac", "--scale=16x12"],
            vec!["a.wav", "b.flac", "--scale-algo", "bicubic"],
            vec!["a.wav", "b.flac", "--scale-algo=bicubic"],
        ] {
            let message = parse_audio_args(&args).err().unwrap_or_default();
            assert!(message.contains("--scale"), "{message}");
            assert!(message.contains("audio"), "{message}");
        }
        assert!(!AUDIO_HELP.contains("--scale"));
        assert!(!AUDIO_HELP.contains("--scale-algo"));
    }

    #[test]
    fn parses_track_flag_at_the_probe_boundary() -> Result<(), String> {
        let AudioCommand::Run(default) = parse_audio_args(&["a.mp4", "b.flac"])? else {
            return Err("expected audio run args".to_owned());
        };
        assert_eq!(default.track, None);
        let AudioCommand::Run(parsed) = parse_audio_args(&["a.mp4", "b.flac", "--track", "1"])?
        else {
            return Err("expected audio run args".to_owned());
        };
        assert_eq!(parsed.track, Some(1));
        let AudioCommand::Run(parsed) = parse_audio_args(&["a.mp4", "b.flac", "--track", "0"])?
        else {
            return Err("expected audio run args".to_owned());
        };
        assert_eq!(parsed.track, Some(0));
        Ok(())
    }

    #[test]
    fn parses_every_bit_depth_alias() -> Result<(), String> {
        for (raw, expected) in [
            ("8", AudioBitDepth::Int8),
            ("s8", AudioBitDepth::Int8),
            ("u8", AudioBitDepth::Int8),
            ("16", AudioBitDepth::Int16),
            ("s16", AudioBitDepth::Int16),
            ("24", AudioBitDepth::Int24),
            ("s24", AudioBitDepth::Int24),
            ("32", AudioBitDepth::Int32),
            ("s32", AudioBitDepth::Int32),
            ("f32", AudioBitDepth::Float32),
            ("float", AudioBitDepth::Float32),
            ("float32", AudioBitDepth::Float32),
        ] {
            let AudioCommand::Run(parsed) = parse_audio_args(&["a", "b", "--bit-depth", raw])?
            else {
                return Err("expected audio run args".to_owned());
            };
            assert_eq!(parsed.bit_depth, Some(expected), "--bit-depth {raw}");
        }
        Ok(())
    }
}
