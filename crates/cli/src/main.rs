mod audio;
mod frames;
mod image;
mod stack;
mod video;

use std::env;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;

use fastconv_domain::{GpuBackend, HardwareBackend, ImageOutputFormat};

use fastconv_probe::SmartConvertRoute;

// The image pipeline is implemented in its own module; `convert` dispatches to
// the same parser, which keeps the historical `convert` flags working.
#[cfg(test)]
pub(crate) use image::{
    ImageArgs as ConvertArgs, ImageCommand as ConvertCommand,
    parse_image_args as parse_convert_args,
};

const GLOBAL_HELP: &str = r"Usage:
  fastconv probe
  fastconv convert <sources...> <target> [options]
                 Smart dispatch: infers image, audio, video, frames or stack
                 from the source type, target path and --to. Options belong
                 to the resolved subcommand; see `fastconv convert --help`.
  fastconv image <source> <target> [--to <format>] [--quality <0..=100> | --lossless]
                 [--compression-level <fast|balanced|best>] [--tiff-compression <deflate|lzw|packbits|none>]
                 [--chroma <420|444>] [--threads <N>] [--backend <name>]
  fastconv audio <source> <target> [--to <format>] [--codec <codec>]
                 [--bitrate <rate> | --quality <0..=100>] [--sample-rate <hz>]
                 [--channels <1..=8>] [--bit-depth <8|16|24|32|f32>]
                 [--track <N>] [--threads <N>] [--backend <name>]
  --codec: vorbis, opus, flac, aac, alac, pcm, mp3; ogg defaults to vorbis
           (also accepts opus/flac), m4a defaults to aac (also accepts alac).
  audio sources: wav/flac/mp3/ogg/opus/aac/m4a/alac/aiff, or an audio track
           from mp4/mov/mkv/webm/avi/ts (--track <N>, zero-based, default 0).
  fastconv frames <source> <output-dir> [--to <png|jpeg|webp|qoi|bmp|tiff|jxl|avif|gif|ico|pnm|heic|heif>]
                  [--quality <0..=100> | --lossless] [--fps <N> | --every <N>]
                  [--start <N>] [--end <N>] [--threads <N>] [--backend <auto|cpu>]
  fastconv stack <image-dir | img1 img2 ...> <target>
                 [--fps <N>] [--to <gif|webp|apng|png|jxl|avif|heic|heif|mp4|mkv|webm|mov|avi|ts>]
                 [--vcodec <h264|hevc|av1|vp9|mjpeg|gif|webp|apng|png|jxl|avif|heic|heif>]
                 [--quality <0..=100> | --vbitrate <rate>]
                 [--loop <infinite|N>] [--threads <N>]
                 [--backend <auto|cpu|nvenc>]
  fastconv remux <source> <target> [--to <mp4|mkv|webm|mov|avi|ts>] [--threads <N>]
  fastconv video <source> <target> [--to <format>] [--vcodec <codec>]
                 [--acodec <codec>] [--quality <0..=100> | --vbitrate <rate>]
                 [--abitrate <rate>] [--asample-rate <Hz>] [--achannels <N>] [--add-audio <path>] [--replace-audio]
                 [--threads <N>] [--backend <name>] [--hwdecode <auto|cpu|nvdec|mediacodec|v4l2|videotoolbox>]
  fastconv help [command]
  fastconv -V, --version
  fastconv -h, --help

Commands:
  probe    Inspect CPU, GPU adapters, and GPU media backends
  convert  Smart dispatch to image/audio/video/frames/stack from source and target
  image    Convert still images (lossy/lossless; CPU or NVENC HEIC)
  frames   Extract still image frames from video or animated GIF/WebP/APNG/JXL/AVIF/HEIC
  stack    Encode a stack of still images into GIF/WebP/APNG/JXL/AVIF/HEIC or a video container
  audio    Convert audio files or extract audio tracks from video containers
  remux    Losslessly remux video containers (no re-encoding)
  video    Transcode audio/video tracks between containers
  help     Print this help or detailed help for one command

Options:
  -h, --help     Print this help
  -V, --version  Print version

Run `fastconv <command> --help` or `fastconv help <command>` for detailed help.";

const PROBE_HELP: &str = r"fastconv probe - inspect detected host hardware

Usage:
  fastconv probe
  fastconv probe -h | --help

Prints the hardware available to conversion pipelines:

  CPU        model, architecture, physical cores / logical threads, SIMD level,
             and total memory
  GPU        detected gpu adapters (name, vendor, device id, and kernel driver)
  GPU media  detected media backends with capability and device name: nvenc,
             vaapi, qsv, amf, videotoolbox, vulkan, mediacodec, v4l2

Options:
  -h, --help  Print this help";

const CONVERT_HELP: &str = r"fastconv convert - smart dispatch to an explicit conversion pipeline

Usage:
  fastconv convert <sources...> <target> [options]

  The source media, the target path and --to decide which pipeline runs:

    image   a still image (or an image directory) into an image file/directory
    audio   an audio file, or a video file with an audio target/--to
    video   a video or animated image into a video/animation file
    frames  a video or animated image into a directory of still frames
    stack   two or more still images (or an image directory) into one file

  Every flag belongs to the resolved subcommand. Both `--flag value` and
  `--flag=value` are accepted. Use `fastconv <subcommand> --help` for the full
  flag list of `image`, `audio`, `video`, `frames` or `stack`. An ambiguous or
  unsupported route fails with a diagnostic naming all six explicit commands
  (image, audio, video, remux, frames, stack); there is no silent fallback.

  Backwards compatibility: `fastconv convert <image> <image>` and
  `fastconv convert <image-dir> <out-dir> --to <fmt> --backend <name>`
  where <name> is any backend the resolved subcommand accepts (see its help)
  dispatch to `image` exactly as before.

Options:
  -h, --help  Print this help";

fn print_global_help() {
    println!("fastconv {}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("{GLOBAL_HELP}");
}

fn print_probe_help() {
    println!("{PROBE_HELP}");
}

fn print_convert_help() {
    println!("{CONVERT_HELP}");
}

#[must_use]
fn help_text(topic: &str) -> Option<&'static str> {
    match topic {
        "probe" => Some(PROBE_HELP),
        "convert" => Some(CONVERT_HELP),
        "image" => Some(image::IMAGE_HELP),
        "frames" => Some(frames::FRAMES_HELP),
        "stack" => Some(stack::STACK_HELP),
        "audio" => Some(audio::AUDIO_HELP),
        "remux" => Some(video::REMUX_HELP),
        "video" => Some(video::VIDEO_HELP),
        _ => None,
    }
}

/// Prints the dedicated help for one command and reports whether the topic exists.
fn print_help_topic(topic: &str) -> bool {
    match help_text(topic) {
        Some(text) => {
            println!("{text}");
            true
        }
        None => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeCommand {
    Help,
    Run,
}

/// Parses `fastconv probe` arguments without probing hardware.
///
/// # Errors
///
/// Returns a diagnostic for positional arguments or unknown flags.
pub(crate) fn parse_probe_args(args: &[&str]) -> Result<ProbeCommand, String> {
    match args {
        [] => Ok(ProbeCommand::Run),
        ["-h" | "--help"] => Ok(ProbeCommand::Help),
        ["-h" | "--help", ..] => Err("expected `fastconv probe`".to_owned()),
        [flag, ..] if flag.starts_with('-') => Err(format!("unknown flag '{flag}'")),
        _ => Err("expected `fastconv probe`".to_owned()),
    }
}

pub(crate) fn parse_backend(value: &str) -> Result<HardwareBackend, String> {
    match value {
        "cpu" => Ok(HardwareBackend::Cpu),
        "nvenc" => Ok(HardwareBackend::Gpu(GpuBackend::Nvenc)),
        "vaapi" => Ok(HardwareBackend::Gpu(GpuBackend::Vaapi)),
        "qsv" => Ok(HardwareBackend::Gpu(GpuBackend::Qsv)),
        "amf" => Ok(HardwareBackend::Gpu(GpuBackend::Amf)),
        "videotoolbox" => Ok(HardwareBackend::Gpu(GpuBackend::VideoToolbox)),
        "vulkan" => Ok(HardwareBackend::Gpu(GpuBackend::Vulkan)),
        "mediacodec" => Ok(HardwareBackend::Gpu(GpuBackend::MediaCodec)),
        "v4l2" => Ok(HardwareBackend::Gpu(GpuBackend::V4l2)),
        other => Err(format!(
            "unknown backend '{other}' (expected cpu, nvenc, vaapi, qsv, amf, videotoolbox, vulkan, mediacodec, or v4l2)"
        )),
    }
}

pub(crate) fn parse_target_format(value: &str) -> Result<ImageOutputFormat, String> {
    match value {
        "webp" => Ok(ImageOutputFormat::Webp),
        "heic" | "heif" => Ok(ImageOutputFormat::Heic),
        "jpeg" | "jpg" => Ok(ImageOutputFormat::Jpeg),
        "png" => Ok(ImageOutputFormat::Png),
        "bmp" => Ok(ImageOutputFormat::Bmp),
        "qoi" => Ok(ImageOutputFormat::Qoi),
        "tiff" | "tif" => Ok(ImageOutputFormat::Tiff),
        "jxl" => Ok(ImageOutputFormat::Jxl),
        "avif" => Ok(ImageOutputFormat::Avif),
        "gif" => Ok(ImageOutputFormat::Gif),
        "ico" => Ok(ImageOutputFormat::Ico),
        "pnm" | "ppm" | "pgm" | "pbm" | "pam" => Ok(ImageOutputFormat::Pnm),
        other => Err(format!(
            "unknown format '{other}' (expected webp, heic/heif, jpeg, png, bmp, qoi, tiff, jxl, avif, gif, ico, or pnm)"
        )),
    }
}

/// Shared next-argument lookup: every command reports a missing value identically.
pub(crate) fn flag_value<'a>(
    args: &'a [&str],
    index: usize,
    flag: &str,
) -> Result<&'a str, String> {
    args.get(index + 1)
        .copied()
        .ok_or_else(|| format!("missing value for {flag}"))
}

/// The same lookup plus the next index, for parsers that advance by two.
pub(crate) fn flag_value_with_next<'a>(
    args: &'a [&str],
    index: usize,
    flag: &str,
) -> Result<(&'a str, usize), String> {
    Ok((flag_value(args, index, flag)?, index + 2))
}

/// Rejects a repeated flag with the diagnostic used by every command.
pub(crate) fn duplicate_flag(flag: &str) -> String {
    format!("duplicate flag '{flag}'")
}

/// Parses `--threads <N>` with identical duplicate/missing/invalid diagnostics.
pub(crate) fn parse_threads(
    args: &[&str],
    index: usize,
    already_seen: bool,
) -> Result<(NonZeroUsize, usize), String> {
    if already_seen {
        return Err(duplicate_flag("--threads"));
    }
    let raw = flag_value(args, index, "--threads")?;
    let threads = raw
        .parse::<NonZeroUsize>()
        .map_err(|err| format!("invalid --threads '{raw}': {err}"))?;
    Ok((threads, index + 2))
}

fn run_probe() -> Result<(), String> {
    let hardware = fastconv_probe::detect_host_hardware().map_err(|err| err.to_string())?;
    let cpu = hardware.cpu();

    println!("CPU:");
    println!("  model        : {}", cpu.model_name());
    println!("  arch         : {}", cpu.architecture());
    println!(
        "  cores/threads: {} physical / {} logical",
        cpu.physical_cores(),
        cpu.logical_threads()
    );
    println!("  simd         : {}", cpu.simd_level());
    if let Some(mem_bytes) = cpu.total_memory_bytes() {
        let mib = mem_bytes.get() / (1024 * 1024);
        println!("  memory       : {mib} MiB");
    } else {
        println!("  memory       : unavailable");
    }

    println!("GPU Adapters ({}):", hardware.gpu_adapters().len());
    for adapter in hardware.gpu_adapters() {
        let driver = if adapter.driver_info().is_empty() {
            adapter.driver().to_owned()
        } else {
            format!("{} {}", adapter.driver(), adapter.driver_info())
        };
        println!(
            "  - {} [vendor={} device=0x{:04x} | driver={}]",
            adapter.name(),
            adapter.vendor(),
            adapter.device_id(),
            driver
        );
    }

    println!("GPU Media Backends ({}):", hardware.gpu_backends().len());
    for backend in hardware.gpu_backends() {
        println!(
            "  - {} [{}] on {} ({})",
            backend.backend(),
            backend.capability(),
            backend.device_name(),
            backend.evidence()
        );
    }
    #[cfg(not(target_os = "linux"))]
    println!(
        "  note: GPU adapter/media backend detection uses Linux DRM sysfs and NVIDIA procfs; \
         no adapters or backends are reported on this host"
    );

    Ok(())
}

fn fail(message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::FAILURE
}

fn fail_with_hint(message: &str, hint: &str) -> ExitCode {
    eprintln!("error: {message}");
    eprintln!("{hint}");
    ExitCode::FAILURE
}

fn run_with_failure(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => fail(&message),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvertFlagKind {
    Bool,
    Value,
}

/// Every flag accepted by any subcommand that `convert` can dispatch to.
/// Smart convert only needs to know whether a flag consumes a value; the
/// resolved subcommand still performs the authoritative parsing and validation.
fn convert_flag_kind(flag: &str) -> Option<ConvertFlagKind> {
    match flag {
        "-h" | "--help" | "--lossless" | "--replace-audio" => Some(ConvertFlagKind::Bool),
        "--to"
        | "--quality"
        | "--backend"
        | "--threads"
        | "--compression-level"
        | "--tiff-compression"
        | "--chroma"
        | "--codec"
        | "--bitrate"
        | "--sample-rate"
        | "--channels"
        | "--bit-depth"
        | "--track"
        | "--fps"
        | "--every"
        | "--start"
        | "--end"
        | "--vcodec"
        | "--vbitrate"
        | "--loop"
        | "--acodec"
        | "--abitrate"
        | "--asample-rate"
        | "--achannels"
        | "--add-audio"
        | "--hwdecode" => Some(ConvertFlagKind::Value),
        _ => None,
    }
}

/// Expands `--flag=value` into `--flag`, `value` before dispatching to the
/// subcommand parsers, which deliberately accept only the split spelling.
fn normalize_convert_args(args: &[&str]) -> Result<Vec<String>, String> {
    let mut normalized = Vec::with_capacity(args.len());
    for arg in args {
        if arg.starts_with("--") && arg.contains('=') {
            let (flag, value) = arg
                .split_once('=')
                .ok_or_else(|| format!("invalid flag '{arg}'"))?;
            match convert_flag_kind(flag) {
                Some(ConvertFlagKind::Value) => {
                    normalized.push(flag.to_owned());
                    normalized.push(value.to_owned());
                }
                Some(ConvertFlagKind::Bool) => {
                    return Err(format!("flag '{flag}' does not take a value"));
                }
                None => return Err(format!("unknown flag '{flag}'")),
            }
        } else {
            normalized.push((*arg).to_owned());
        }
    }
    Ok(normalized)
}

/// Extracts `sources... + target` and the raw `--to` value without touching the
/// filesystem; the probe boundary owns all media classification.
fn extract_convert_positionals(
    args: &[&str],
) -> Result<(Vec<PathBuf>, PathBuf, Option<String>), String> {
    let mut positional = Vec::new();
    let mut to = None;
    let mut index = 0_usize;
    while let Some(&arg) = args.get(index) {
        if arg.starts_with('-') {
            let kind = convert_flag_kind(arg).ok_or_else(|| format!("unknown flag '{arg}'"))?;
            if kind == ConvertFlagKind::Value {
                let value = flag_value(args, index, arg)?;
                if arg == "--to" {
                    if to.is_some() {
                        return Err(duplicate_flag("--to"));
                    }
                    to = Some((*value).to_owned());
                }
                index += 2;
            } else {
                index += 1;
            }
        } else {
            positional.push(PathBuf::from(arg));
            index += 1;
        }
    }
    if positional.len() < 2 {
        return Err("expected `fastconv convert <sources...> <target> [options]`".to_owned());
    }
    let target = positional
        .pop()
        .ok_or_else(|| "missing convert target".to_owned())?;
    Ok((positional, target, to))
}

fn route_context(route: SmartConvertRoute, error: &str) -> String {
    format!(
        "`convert` resolved to `{route}` (`{}`): {error}",
        route.cli_name()
    )
}

/// Hands the original (normalized) convert arguments to the resolved command's
/// parser and runner, so every flag is validated by exactly one implementation.
fn dispatch_smart_convert(route: SmartConvertRoute, args: &[&str]) -> Result<(), String> {
    match route {
        SmartConvertRoute::Image => match image::parse_image_args(args) {
            Ok(image::ImageCommand::Help) => {
                println!("{}", image::IMAGE_HELP);
                Ok(())
            }
            Ok(image::ImageCommand::Run(parsed)) => {
                image::run_image(&parsed).map_err(|err| route_context(route, &err))
            }
            Err(err) => Err(route_context(route, &err)),
        },
        SmartConvertRoute::Audio => match audio::parse_audio_args(args) {
            Ok(audio::AudioCommand::Help) => {
                audio::print_audio_help();
                Ok(())
            }
            Ok(audio::AudioCommand::Run(parsed)) => {
                audio::run_audio(&parsed).map_err(|err| route_context(route, &err))
            }
            Err(err) => Err(route_context(route, &err)),
        },
        SmartConvertRoute::Video => match video::parse_video_args(args) {
            Ok(video::VideoCommand::Help) => {
                println!("{}", video::VIDEO_HELP);
                Ok(())
            }
            Ok(video::VideoCommand::Run(parsed)) => {
                video::run_video(&parsed).map_err(|err| route_context(route, &err))
            }
            Err(err) => Err(route_context(route, &err)),
        },
        SmartConvertRoute::Frames => match frames::parse_frames_args(args) {
            Ok(frames::FramesCommand::Help) => {
                println!("{}", frames::FRAMES_HELP);
                Ok(())
            }
            Ok(frames::FramesCommand::Run(parsed)) => {
                frames::run_frames(&parsed).map_err(|err| route_context(route, &err))
            }
            Err(err) => Err(route_context(route, &err)),
        },
        SmartConvertRoute::Stack => match stack::parse_stack_args(args) {
            Ok(stack::StackCommand::Help) => {
                println!("{}", stack::STACK_HELP);
                Ok(())
            }
            Ok(stack::StackCommand::Run(parsed)) => {
                stack::run_stack(&parsed).map_err(|err| route_context(route, &err))
            }
            Err(err) => Err(route_context(route, &err)),
        },
    }
}

fn run_smart_convert(args: &[&str]) -> Result<(), String> {
    let normalized = normalize_convert_args(args)?;
    let refs = normalized.iter().map(String::as_str).collect::<Vec<_>>();
    let (sources, target, to) = extract_convert_positionals(&refs)?;
    let route = fastconv_probe::resolve_smart_convert_route(&sources, &target, to.as_deref())
        .map_err(|err| err.to_string())?;
    dispatch_smart_convert(route, &refs)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();

    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] | ["-h" | "--help" | "help"] | ["help", "-h" | "--help"] => {
            print_global_help();
            ExitCode::SUCCESS
        }
        ["help", topic] => {
            if print_help_topic(topic) {
                ExitCode::SUCCESS
            } else {
                fail_with_hint(
                    &format!("unknown help topic '{topic}'"),
                    "Run `fastconv help` to list commands.",
                )
            }
        }
        ["help", ..] => fail_with_hint(
            "expected at most one help topic",
            "Run `fastconv help` to list commands.",
        ),
        ["-V" | "--version"] => {
            println!("fastconv {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        ["probe", rest @ ..] => match parse_probe_args(rest) {
            Ok(ProbeCommand::Help) => {
                print_probe_help();
                ExitCode::SUCCESS
            }
            Ok(ProbeCommand::Run) => run_with_failure(run_probe()),
            Err(message) => fail(&message),
        },
        ["frames", rest @ ..] => match frames::parse_frames_args(rest) {
            Ok(frames::FramesCommand::Help) => {
                println!("{}", frames::FRAMES_HELP);
                ExitCode::SUCCESS
            }
            Ok(frames::FramesCommand::Run(parsed)) => run_with_failure(frames::run_frames(&parsed)),
            Err(message) => fail(&message),
        },
        ["stack", rest @ ..] => match stack::parse_stack_args(rest) {
            Ok(stack::StackCommand::Help) => {
                println!("{}", stack::STACK_HELP);
                ExitCode::SUCCESS
            }
            Ok(stack::StackCommand::Run(parsed)) => run_with_failure(stack::run_stack(&parsed)),
            Err(message) => fail(&message),
        },
        ["audio", rest @ ..] => match audio::parse_audio_args(rest) {
            Ok(audio::AudioCommand::Help) => {
                audio::print_audio_help();
                ExitCode::SUCCESS
            }
            Ok(audio::AudioCommand::Run(parsed)) => run_with_failure(audio::run_audio(&parsed)),
            Err(message) => fail(&message),
        },
        ["remux", rest @ ..] => match video::parse_remux_args(rest) {
            Ok(video::RemuxCommand::Help) => {
                video::print_remux_help();
                ExitCode::SUCCESS
            }
            Ok(video::RemuxCommand::Run(parsed)) => run_with_failure(video::run_remux(&parsed)),
            Err(message) => fail(&message),
        },
        ["video", rest @ ..] => match video::parse_video_args(rest) {
            Ok(video::VideoCommand::Help) => {
                video::print_video_help();
                ExitCode::SUCCESS
            }
            Ok(video::VideoCommand::Run(parsed)) => run_with_failure(video::run_video(&parsed)),
            Err(message) => fail(&message),
        },
        ["image", rest @ ..] => match image::parse_image_args(rest) {
            Ok(image::ImageCommand::Help) => {
                println!("{}", image::IMAGE_HELP);
                ExitCode::SUCCESS
            }
            Ok(image::ImageCommand::Run(parsed)) => run_with_failure(image::run_image(&parsed)),
            Err(message) => fail(&message),
        },
        ["convert", rest @ ..] => {
            if rest.iter().any(|arg| *arg == "-h" || *arg == "--help") {
                print_convert_help();
                ExitCode::SUCCESS
            } else {
                run_with_failure(run_smart_convert(rest))
            }
        }
        _ => fail_with_hint("invalid arguments", "Run `fastconv --help` for usage."),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConvertArgs, ConvertCommand, ProbeCommand, convert_flag_kind, extract_convert_positionals,
        help_text, normalize_convert_args, parse_backend, parse_convert_args, parse_probe_args,
    };
    use fastconv_domain::{
        ChromaSubsampling, CompressionLevel, GpuBackend, HardwareBackend, ImageCompression,
        ImageEncodeOptions, ImageOutputFormat, ImageQuality, TiffCompressionKind,
    };
    use std::num::NonZeroUsize;
    use std::path::PathBuf;

    #[test]
    fn parses_probe_args() -> Result<(), String> {
        assert_eq!(parse_probe_args(&[])?, ProbeCommand::Run);
        assert_eq!(parse_probe_args(&["-h"])?, ProbeCommand::Help);
        assert_eq!(parse_probe_args(&["--help"])?, ProbeCommand::Help);

        assert_eq!(
            parse_probe_args(&["magic"]),
            Err("expected `fastconv probe`".to_owned())
        );
        assert_eq!(
            parse_probe_args(&["--threads", "4"]),
            Err("unknown flag '--threads'".to_owned())
        );
        assert_eq!(
            parse_probe_args(&["--help", "extra"]),
            Err("expected `fastconv probe`".to_owned())
        );
        Ok(())
    }

    #[test]
    fn every_command_has_dedicated_help_text() -> Result<(), String> {
        for topic in [
            "probe", "convert", "image", "frames", "stack", "audio", "remux", "video",
        ] {
            let text = help_text(topic).ok_or_else(|| format!("missing help for {topic}"))?;
            assert!(text.contains("Usage:"), "missing usage for {topic}");
            assert!(
                !text.contains("Commands:"),
                "{topic} help fell back to global usage"
            );
        }
        assert_eq!(help_text("magic"), None);
        assert_eq!(help_text(""), None);
        Ok(())
    }

    #[test]
    fn parses_default_flagged_and_help_convert_arguments() -> Result<(), String> {
        assert_eq!(parse_convert_args(&["--help"])?, ConvertCommand::Help);
        assert_eq!(parse_convert_args(&["-h"])?, ConvertCommand::Help);

        let defaults = parse_convert_args(&["in.png", "out.webp"])?;
        assert_eq!(
            defaults,
            ConvertCommand::Run(ConvertArgs {
                source: PathBuf::from("in.png"),
                target: PathBuf::from("out.webp"),
                compression: None,
                options: ImageEncodeOptions::default(),
                to: None,
                threads: None,
                backend: HardwareBackend::Cpu,
            })
        );

        let ConvertCommand::Run(flagged) = parse_convert_args(&[
            "src_dir",
            "out_dir",
            "--quality",
            "85",
            "--to",
            "heic",
            "--threads",
            "4",
            "--backend",
            "nvenc",
        ])?
        else {
            return Err("expected ConvertCommand::Run".to_owned());
        };
        assert_eq!(
            flagged.compression,
            Some(ImageCompression::Lossy {
                quality: ImageQuality::new(85).map_err(|err| err.to_string())?
            })
        );
        assert_eq!(flagged.to, Some(ImageOutputFormat::Heic));
        assert_eq!(flagged.threads, NonZeroUsize::new(4));
        assert_eq!(flagged.backend, HardwareBackend::Gpu(GpuBackend::Nvenc));

        for (flag, expected) in [
            ("jpeg", ImageOutputFormat::Jpeg),
            ("jpg", ImageOutputFormat::Jpeg),
            ("png", ImageOutputFormat::Png),
            ("bmp", ImageOutputFormat::Bmp),
            ("qoi", ImageOutputFormat::Qoi),
            ("tiff", ImageOutputFormat::Tiff),
            ("tif", ImageOutputFormat::Tiff),
            ("jxl", ImageOutputFormat::Jxl),
            ("avif", ImageOutputFormat::Avif),
            ("gif", ImageOutputFormat::Gif),
            ("ico", ImageOutputFormat::Ico),
            ("pnm", ImageOutputFormat::Pnm),
            ("ppm", ImageOutputFormat::Pnm),
            ("pgm", ImageOutputFormat::Pnm),
            ("pbm", ImageOutputFormat::Pnm),
            ("pam", ImageOutputFormat::Pnm),
        ] {
            let ConvertCommand::Run(parsed) =
                parse_convert_args(&["src_dir", "out_dir", "--to", flag])?
            else {
                return Err("expected ConvertCommand::Run".to_owned());
            };
            assert_eq!(parsed.to, Some(expected));
            assert_eq!(parsed.compression, None);
        }

        let ConvertCommand::Run(vulkan_webp) =
            parse_convert_args(&["a.png", "b.webp", "--backend", "vulkan"])?
        else {
            return Err("expected ConvertCommand::Run".to_owned());
        };
        assert_eq!(
            vulkan_webp.backend,
            HardwareBackend::Gpu(GpuBackend::Vulkan)
        );
        Ok(())
    }

    #[test]
    fn parses_mediacodec_and_v4l2_backends() -> Result<(), String> {
        for (raw, expected) in [
            ("mediacodec", HardwareBackend::Gpu(GpuBackend::MediaCodec)),
            ("v4l2", HardwareBackend::Gpu(GpuBackend::V4l2)),
        ] {
            let ConvertCommand::Run(parsed) =
                parse_convert_args(&["a.png", "b.webp", "--backend", raw])?
            else {
                return Err("expected ConvertCommand::Run".to_owned());
            };
            assert_eq!(parsed.backend, expected, "--backend {raw}");
            assert_eq!(parse_backend(raw)?, expected);
        }
        let err = parse_backend("magic")
            .err()
            .ok_or("expected backend error")?;
        assert!(err.contains("mediacodec") && err.contains("v4l2"));
        Ok(())
    }

    #[test]
    fn rejects_invalid_and_duplicate_convert_arguments() {
        assert!(parse_convert_args(&["a.png"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--quality", "80", "--lossless"]).is_err());
        assert!(
            parse_convert_args(&["a.png", "b.webp", "--quality", "80", "--quality", "90"]).is_err()
        );
        assert!(parse_convert_args(&["a.png", "b.webp", "--lossless", "--lossless"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--to", "webp", "--to", "heic"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--to", "psd"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--format", "webp"]).is_err());
        assert!(
            parse_convert_args(&["a.png", "b.webp", "--threads", "2", "--threads", "4"]).is_err()
        );
        assert!(
            parse_convert_args(&["a.png", "b.webp", "--backend", "nvenc", "--backend", "cpu"])
                .is_err()
        );
        assert!(parse_convert_args(&["a.png", "b.webp", "--quality", "101"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--threads", "0"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--backend", "magic"]).is_err());
        assert!(parse_convert_args(&["a.png", "b.webp", "--unknown"]).is_err());
    }

    #[test]
    fn parses_encoder_control_flags() -> Result<(), String> {
        let ConvertCommand::Run(parsed) = parse_convert_args(&[
            "in.png",
            "out.tiff",
            "--compression-level",
            "best",
            "--tiff-compression",
            "lzw",
            "--chroma",
            "444",
        ])?
        else {
            return Err("expected ConvertCommand::Run".to_owned());
        };
        assert_eq!(
            parsed.options.compression_level,
            Some(CompressionLevel::Best)
        );
        assert_eq!(
            parsed.options.tiff_compression,
            Some(TiffCompressionKind::Lzw)
        );
        assert_eq!(parsed.options.chroma, Some(ChromaSubsampling::Yuv444));

        for (value, expected) in [
            ("fast", CompressionLevel::Fast),
            ("balanced", CompressionLevel::Balanced),
            ("best", CompressionLevel::Best),
        ] {
            let ConvertCommand::Run(level) =
                parse_convert_args(&["a.png", "b.png", "--compression-level", value])?
            else {
                return Err("expected ConvertCommand::Run".to_owned());
            };
            assert_eq!(level.options.compression_level, Some(expected));
        }
        for (value, expected) in [
            ("deflate", TiffCompressionKind::Deflate),
            ("lzw", TiffCompressionKind::Lzw),
            ("packbits", TiffCompressionKind::Packbits),
            ("none", TiffCompressionKind::None),
        ] {
            let ConvertCommand::Run(kind) =
                parse_convert_args(&["a.png", "b.tiff", "--tiff-compression", value])?
            else {
                return Err("expected ConvertCommand::Run".to_owned());
            };
            assert_eq!(kind.options.tiff_compression, Some(expected));
        }
        for (value, expected) in [
            ("420", ChromaSubsampling::Yuv420),
            ("444", ChromaSubsampling::Yuv444),
        ] {
            let ConvertCommand::Run(chroma) =
                parse_convert_args(&["a.png", "b.jpg", "--chroma", value])?
            else {
                return Err("expected ConvertCommand::Run".to_owned());
            };
            assert_eq!(chroma.options.chroma, Some(expected));
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_and_duplicate_encoder_control_flags() {
        for args in [
            &["a.png", "b.webp", "--compression-level"][..],
            &["a.png", "b.webp", "--tiff-compression"][..],
            &["a.png", "b.webp", "--chroma"][..],
            &["a.png", "b.webp", "--compression-level", "ultra"][..],
            &["a.png", "b.webp", "--tiff-compression", "jpeg"][..],
            &["a.png", "b.webp", "--chroma", "422"][..],
            &[
                "a.png",
                "b.webp",
                "--compression-level",
                "fast",
                "--compression-level",
                "best",
            ][..],
            &[
                "a.png",
                "b.tiff",
                "--tiff-compression",
                "lzw",
                "--tiff-compression",
                "none",
            ][..],
            &["a.png", "b.jpg", "--chroma", "420", "--chroma", "444"][..],
        ] {
            assert!(parse_convert_args(args).is_err(), "must reject {args:?}");
        }
    }

    #[test]
    fn normalizes_equals_syntax_and_extracts_convert_positionals() -> Result<(), String> {
        let normalized = normalize_convert_args(&[
            "a.png",
            "b.webp",
            "--to=webp",
            "--quality=85",
            "--backend=cpu",
            "--lossless",
        ])?;
        let refs = normalized.iter().map(String::as_str).collect::<Vec<_>>();
        assert_eq!(
            refs,
            [
                "a.png",
                "b.webp",
                "--to",
                "webp",
                "--quality",
                "85",
                "--backend",
                "cpu",
                "--lossless"
            ]
        );
        let (sources, target, to) = extract_convert_positionals(&refs)?;
        assert_eq!(sources, [PathBuf::from("a.png")]);
        assert_eq!(target, PathBuf::from("b.webp"));
        assert_eq!(to.as_deref(), Some("webp"));

        assert_eq!(
            convert_flag_kind("--replace-audio"),
            Some(super::ConvertFlagKind::Bool)
        );
        assert_eq!(
            convert_flag_kind("--vcodec"),
            Some(super::ConvertFlagKind::Value)
        );
        assert_eq!(convert_flag_kind("--unknown"), None);
        assert!(normalize_convert_args(&["a.png", "b.webp", "--lossless=1"]).is_err());
        assert!(normalize_convert_args(&["a.png", "b.webp", "--unknown=x"]).is_err());
        assert!(extract_convert_positionals(&["a.png", "--to"]).is_err());
        assert!(extract_convert_positionals(&["a.png", "--surprise", "b.webp"]).is_err());
        Ok(())
    }

    #[test]
    fn preserves_equals_syntax_through_the_image_parser() -> Result<(), String> {
        let normalized = normalize_convert_args(&[
            "in.png",
            "out.webp",
            "--to=webp",
            "--quality=80",
            "--backend=cpu",
        ])?;
        let refs = normalized.iter().map(String::as_str).collect::<Vec<_>>();
        let ConvertCommand::Run(parsed) = parse_convert_args(&refs)? else {
            return Err("expected ConvertCommand::Run".to_owned());
        };
        assert_eq!(parsed.to, Some(ImageOutputFormat::Webp));
        assert_eq!(parsed.backend, HardwareBackend::Cpu);
        assert_eq!(
            parsed.compression,
            Some(ImageCompression::Lossy {
                quality: ImageQuality::new(80).map_err(|err| err.to_string())?
            })
        );
        Ok(())
    }
}
