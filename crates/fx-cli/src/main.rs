#![forbid(unsafe_code)]

mod audio;
mod audio_extra;
mod audio_filter;
mod frames;
mod scale_filter;
mod spatial_filter;
mod stack;
mod temporal_filter;
mod video;

use std::env;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use fastconv_domain::{
    ChromaSubsampling, CompressionLevel, CropSpec, FlipAxis, GpuBackend, HardwareBackend,
    ImageCompression, ImageEncodeOptions, ImageOutputFormat, ImageQuality, PadSpec,
    ResizeAlgorithm, RotateAngle, ScaleSpec, TiffCompressionKind, u64_to_f64,
};
use spatial_filter::{ExtraSpatialFilter, SpatialArgs};

const GLOBAL_HELP: &str = r"Usage:
  fastconv-fx probe
  fastconv-fx convert <source> <target> [--to <format>] [--quality <0..=100> | --lossless]
                 [--compression-level <fast|balanced|best>] [--tiff-compression <deflate|lzw|packbits|none>]
                 [--chroma <420|444>] [--scale <WxH|Wx?|?xH|fit:WxH>]
                 [--scale-algo <bilinear|bicubic|lanczos3>] [--crop <WxH+X+Y>]
                 [--pad <WxH[:X:Y][:color]>] [--rotate <90|180|270>] [--flip <h|v>]
                 [--threads <N>] [--backend <name>]
  fastconv-fx audio <source> <target> [--to <format>] [--codec <codec>]
                 [--bitrate <rate> | --quality <0..=100>] [--sample-rate <hz>]
                 [--channels <1..=8>] [--bit-depth <8|16|24|32|f32>]
                 [--track <N>] [--threads <N>] [--backend <name>]
                 [--speed <factor>] [--audio-speed <preserve-pitch|resample>]
                 [--trim <start..end>] [--volume <factor|+/-XdB>]
  --codec: vorbis, opus, flac, aac, alac, pcm, mp3; ogg defaults to vorbis
           (also accepts opus/flac), m4a defaults to aac (also accepts alac).
  audio sources: wav/flac/mp3/ogg/opus/aac/m4a/alac/aiff, or an audio track
           from mp4/mov/mkv/webm/avi/ts (--track <N>, zero-based, default 0).
  fastconv-fx frames <source> <output-dir> [--to <png|jpeg|webp|qoi|bmp|tiff|jxl|avif|gif|ico|pnm|heic|heif>]
                  [--quality <0..=100> | --lossless] [--fps <N> | --every <N>]
                  [--start <N>] [--end <N>] [--scale <WxH|Wx?|?xH|fit:WxH>]
                  [--scale-algo <bilinear|bicubic|lanczos3>] [--crop <WxH+X+Y>]
                  [--pad <WxH[:X:Y][:color]>] [--rotate <90|180|270>] [--flip <h|v>]
                  [--threads <N>] [--backend <auto|cpu>]
  fastconv-fx stack <image-dir | img1 img2 ...> <target>
                 [--fps <N>] [--to <gif|webp|apng|png|jxl|avif|heic|heif|mp4|mkv|webm|mov|avi|ts>]
                 [--vcodec <h264|hevc|av1|vp9|mjpeg|gif|webp|apng|png|jxl|avif|heic|heif>]
                 [--quality <0..=100> | --vbitrate <rate>]
                 [--loop <infinite|N>] [--scale <WxH|Wx?|?xH|fit:WxH>]
                  [--scale-algo <bilinear|bicubic|lanczos3>] [--crop <WxH+X+Y>]
                  [--pad <WxH[:X:Y][:color]>] [--rotate <90|180|270>] [--flip <h|v>]
                 [--threads <N>] [--backend <auto|cpu|nvenc>]
  fastconv-fx remux <source> <target> [--to <mp4|mkv|webm|mov|avi|ts>] [--threads <N>]
  fastconv-fx video <source> <target> [--to <format>] [--vcodec <codec>]
                 [--acodec <codec>] [--quality <0..=100> | --vbitrate <rate>]
                 [--abitrate <rate>] [--asample-rate <Hz>] [--achannels <N>] [--add-audio <path>] [--replace-audio]
                 [--scale <WxH|Wx?|?xH|fit:WxH>] [--scale-algo <bilinear|bicubic|lanczos3>]
                 [--crop <WxH+X+Y>] [--pad <WxH[:X:Y][:color]>]
                 [--rotate <90|180|270>] [--flip <h|v>]
                 [--threads <N>] [--backend <name>] [--hwdecode <auto|cpu|nvdec>]
                    [--speed <factor>] [--fps <rate>] [--fps-mode <resample|conform>]
                     [--audio-speed <preserve-pitch|resample>]
                     [--trim <start..end>] [--volume <factor|+/-XdB>]
  fastconv-fx help [command]
  fastconv-fx -V, --version
  fastconv-fx -h, --help

Commands:
  probe    Inspect CPU, GPU adapters, and GPU media backends
  convert  Convert still images (lossy/lossless; CPU or NVENC HEIC)
  frames   Extract still image frames from video or animated GIF/WebP/APNG/JXL/AVIF/HEIC
  stack    Encode a stack of still images into GIF/WebP/APNG/JXL/AVIF/HEIC or a video container
  audio    Convert audio files or extract audio tracks from video containers
  remux    Losslessly remux video containers (no re-encoding)
  video    Transcode audio/video tracks between containers
  help     Print this help or detailed help for one command

Options:
  -h, --help     Print this help
  -V, --version  Print version

Run `fastconv-fx <command> --help` or `fastconv-fx help <command>` for detailed help.";

const PROBE_HELP: &str = r"fastconv-fx probe - inspect detected host hardware

Usage:
  fastconv-fx probe
  fastconv-fx probe -h | --help

Prints the hardware available to conversion pipelines:

  CPU        model, architecture, physical cores / logical threads, SIMD level,
             and total memory
  GPU        detected gpu adapters (name, vendor, device id, and kernel driver)
  GPU media  detected media backends with capability and device name: nvenc,
             vaapi, qsv, amf, videotoolbox, vulkan

Options:
  -h, --help  Print this help";

const CONVERT_HELP: &str = r"fastconv-fx convert - convert still images

Usage:
  fastconv-fx convert <source> <target> [--to <format>] [--quality <0..=100> | --lossless]
                 [--compression-level <fast|balanced|best>] [--tiff-compression <deflate|lzw|packbits|none>]
                 [--chroma <420|444>] [--scale <WxH|Wx?|?xH|fit:WxH>]
                 [--scale-algo <bilinear|bicubic|lanczos3>] [--crop <WxH+X+Y>]
                 [--pad <WxH[:X:Y][:color]>] [--rotate <90|180|270>] [--flip <h|v>]
                 [--threads <N>] [--backend <name>]

Arguments:
  <source>              Source image file or directory
  <target>              Target file or directory

Options:
  --to <format>         Output format; directory batches default to webp, single
                        files infer it from the target extension: webp, heic/heif,
                        jpeg, png, bmp, qoi, tiff, jxl, avif, gif, ico, pnm
  --quality <0..=100>   Lossy encoding quality (default 80); mutually exclusive
                        with --lossless. Supported: webp, jpeg, jxl, avif, heic.
                        Rejected: png, bmp, qoi, tiff, ico, pnm (lossless-only)
                        and gif.
  --lossless            Lossless encoding; mutually exclusive with --quality.
                        Supported: webp, jxl, and the lossless-only formats
                        png, bmp, qoi, tiff, ico, pnm (lossless by default).
                        Rejected: jpeg, avif, heic, gif.
  --compression-level <fast|balanced|best>
                        Effort/speed tradeoff (default: fast for png/tiff/jxl/avif,
                        balanced for webp). Supported: png, webp (lossy and
                        lossless), jxl (lossy and lossless), avif, and tiff with
                        --tiff-compression deflate (or no --tiff-compression).
                        Rejected: bmp, qoi, ico, pnm, jpeg, gif, heic, and tiff
                        with lzw/packbits/none; CPU only.
  --tiff-compression <deflate|lzw|packbits|none>
                        TIFF compression family (default: deflate level=fast).
                        Supported only for .tiff on the cpu backend; rejected for
                        every other format and on gpu backends. Combine with
                        --compression-level only for deflate.
  --chroma <420|444>    Chroma subsampling (default: 4:2:0 for jpeg quality <90
                        and avif, 4:4:4 for jpeg quality >=90). Supported only for
                        jpeg and avif on the cpu backend; rejected for webp, png,
                        bmp, qoi, tiff, jxl, gif, ico, pnm and heic.
  --scale <WxH|Wx?|?xH|fit:WxH>
                        Resize every source image before encoding. WxH sets both
                        axes; Wx? and ?xH derive the missing axis from the source
                        aspect ratio; fit:WxH fits inside the box. Post-scale
                        dimensions must respect the target format's own limits.
  --scale-algo <bilinear|bicubic|lanczos3>
                        Resize kernel (default: lanczos3). Requires --scale.
  --crop <WxH+X+Y>      Crop a rectangle before any other spatial stage.
                         All components must fit the source; YUV420 offsets and
                         sizes must be even.
   --pad <WxH[:X:Y][:color]>
                         Pad to a larger canvas after scaling, centred unless
                         X:Y is given. Colours: black, white, or #RRGGBB.
   --rotate <90|180|270> Rotate by a quarter turn multiple; 90/270 swap axes.
   --flip <h|v>          Mirror horizontally or vertically.
   --threads <N>         Number of parallel workers
  --backend <name>      cpu (default) uses the pure Rust HEVC-Intra encoder for
                        .heic (and the native encoders for every other format);
                        nvenc is GPU-accelerated HEIC only and requires NVIDIA
                        NVENC hardware. vaapi, qsv, amf, videotoolbox, and vulkan
                        are rejected explicitly - no silent CPU fallback when a
                        GPU backend is requested.
  -h, --help            Print this help

Supported input formats:
  png, jpeg, webp, bmp, qoi, tiff, jxl, avif, heic, gif, ico, pnm
  Aliases: jpg -> jpeg, tif -> tiff, heif -> heic, ppm/pgm/pbm/pam -> pnm
  GIF uses a fixed 256-color palette quantization and accepts neither --quality
  nor --lossless.";

fn print_global_help() {
    println!("fastconv-fx {}", env!("CARGO_PKG_VERSION"));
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConvertArgs {
    source: PathBuf,
    target: PathBuf,
    compression: Option<ImageCompression>,
    options: ImageEncodeOptions,
    to: Option<ImageOutputFormat>,
    threads: Option<NonZeroUsize>,
    backend: HardwareBackend,
    spatial: SpatialArgs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ConvertCommand {
    Help,
    Run(ConvertArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeCommand {
    Help,
    Run,
}

/// Parses `fastconv-fx probe` arguments without probing hardware.
///
/// # Errors
///
/// Returns a diagnostic for positional arguments or unknown flags.
pub(crate) fn parse_probe_args(args: &[&str]) -> Result<ProbeCommand, String> {
    match args {
        [] => Ok(ProbeCommand::Run),
        ["-h" | "--help"] => Ok(ProbeCommand::Help),
        ["-h" | "--help", ..] => Err("expected `fastconv-fx probe`".to_owned()),
        [flag, ..] if flag.starts_with('-') => {
            Err(audio_filter::audio_speed_flag_rejection(flag, "probe")
                .or_else(|| audio_extra::extra_audio_flag_rejection(flag, "probe"))
                .or_else(|| spatial_filter::spatial_flag_rejection(flag, "probe"))
                .unwrap_or_else(|| format!("unknown flag '{flag}'")))
        }
        _ => Err("expected `fastconv-fx probe`".to_owned()),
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
        other => Err(format!(
            "unknown backend '{other}' (expected cpu, nvenc, vaapi, qsv, amf, videotoolbox, or vulkan)"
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

fn parse_compression_level(value: &str) -> Result<CompressionLevel, String> {
    match value {
        "fast" => Ok(CompressionLevel::Fast),
        "balanced" => Ok(CompressionLevel::Balanced),
        "best" => Ok(CompressionLevel::Best),
        other => Err(format!(
            "invalid --compression-level '{other}' (expected fast, balanced, or best)"
        )),
    }
}

fn parse_tiff_compression(value: &str) -> Result<TiffCompressionKind, String> {
    match value {
        "deflate" => Ok(TiffCompressionKind::Deflate),
        "lzw" => Ok(TiffCompressionKind::Lzw),
        "packbits" => Ok(TiffCompressionKind::Packbits),
        "none" => Ok(TiffCompressionKind::None),
        other => Err(format!(
            "invalid --tiff-compression '{other}' (expected deflate, lzw, packbits, or none)"
        )),
    }
}

fn parse_chroma(value: &str) -> Result<ChromaSubsampling, String> {
    match value {
        "420" => Ok(ChromaSubsampling::Yuv420),
        "444" => Ok(ChromaSubsampling::Yuv444),
        other => Err(format!("invalid --chroma '{other}' (expected 420 or 444)")),
    }
}

#[derive(Default)]
struct ConvertParse<'a> {
    positional: Vec<&'a str>,
    quality_arg: Option<ImageQuality>,
    lossless: bool,
    to: Option<ImageOutputFormat>,
    threads: Option<NonZeroUsize>,
    backend: Option<HardwareBackend>,
    options: ImageEncodeOptions,
    scale: Option<ScaleSpec>,
    algorithm: Option<ResizeAlgorithm>,
    crop: Option<CropSpec>,
    pad: Option<PadSpec>,
    rotate: Option<RotateAngle>,
    flip: Option<FlipAxis>,
}

enum FlagStep {
    Help,
    Next(usize),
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

fn apply_core_flag<'a>(
    state: &mut ConvertParse<'a>,
    args: &'a [&'a str],
    i: usize,
) -> Result<FlagStep, String> {
    let next = match args[i] {
        "--lossless" => {
            if state.lossless {
                return Err("duplicate flag '--lossless'".to_owned());
            }
            if state.quality_arg.is_some() {
                return Err("cannot combine --lossless with --quality".to_owned());
            }
            state.lossless = true;
            i + 1
        }
        "--quality" => {
            if state.quality_arg.is_some() {
                return Err("duplicate flag '--quality'".to_owned());
            }
            if state.lossless {
                return Err("cannot combine --quality with --lossless".to_owned());
            }
            let (raw, next) = flag_value_with_next(args, i, "--quality")?;
            let parsed = raw
                .parse::<u8>()
                .map_err(|err| format!("invalid --quality '{raw}': {err}"))?;
            state.quality_arg = Some(ImageQuality::new(parsed).map_err(|err| err.to_string())?);
            next
        }
        "--to" => {
            if state.to.is_some() {
                return Err("duplicate flag '--to'".to_owned());
            }
            let (raw, next) = flag_value_with_next(args, i, "--to")?;
            state.to = Some(parse_target_format(raw)?);
            next
        }
        "--threads" => {
            let (threads, next) = parse_threads(args, i, state.threads.is_some())?;
            state.threads = Some(threads);
            next
        }
        _ => {
            if state.backend.is_some() {
                return Err("duplicate flag '--backend'".to_owned());
            }
            let (raw, next) = flag_value_with_next(args, i, "--backend")?;
            state.backend = Some(parse_backend(raw)?);
            next
        }
    };
    Ok(FlagStep::Next(next))
}

fn apply_encoder_flag<'a>(
    state: &mut ConvertParse<'a>,
    args: &'a [&'a str],
    i: usize,
) -> Result<FlagStep, String> {
    let next = match args[i] {
        "--compression-level" => {
            if state.options.compression_level.is_some() {
                return Err("duplicate flag '--compression-level'".to_owned());
            }
            let (raw, next) = flag_value_with_next(args, i, "--compression-level")?;
            state.options.compression_level = Some(parse_compression_level(raw)?);
            next
        }
        "--tiff-compression" => {
            if state.options.tiff_compression.is_some() {
                return Err("duplicate flag '--tiff-compression'".to_owned());
            }
            let (raw, next) = flag_value_with_next(args, i, "--tiff-compression")?;
            state.options.tiff_compression = Some(parse_tiff_compression(raw)?);
            next
        }
        _ => {
            if state.options.chroma.is_some() {
                return Err("duplicate flag '--chroma'".to_owned());
            }
            let (raw, next) = flag_value_with_next(args, i, "--chroma")?;
            state.options.chroma = Some(parse_chroma(raw)?);
            next
        }
    };
    Ok(FlagStep::Next(next))
}

fn apply_convert_flag<'a>(
    state: &mut ConvertParse<'a>,
    args: &'a [&'a str],
    i: usize,
) -> Result<FlagStep, String> {
    if let Some(next) = spatial_filter::consume_spatial_flag(
        args[i],
        args,
        i,
        &mut state.scale,
        &mut state.algorithm,
        &mut state.crop,
        &mut state.pad,
        &mut state.rotate,
        &mut state.flip,
    )? {
        return Ok(FlagStep::Next(next));
    }
    match args[i] {
        "-h" | "--help" => Ok(FlagStep::Help),
        "--lossless" | "--quality" | "--to" | "--threads" | "--backend" => {
            apply_core_flag(state, args, i)
        }
        "--compression-level" | "--tiff-compression" | "--chroma" => {
            apply_encoder_flag(state, args, i)
        }
        flag if flag.starts_with('-') => {
            if let Some(message) = temporal_filter::temporal_flag_rejection(flag, "convert") {
                return Err(message);
            }
            if let Some(message) = audio_filter::audio_speed_flag_rejection(flag, "convert") {
                return Err(message);
            }
            if let Some(message) = audio_extra::extra_audio_flag_rejection(flag, "convert") {
                return Err(message);
            }
            if let Some(message) = spatial_filter::spatial_flag_rejection(flag, "convert") {
                return Err(message);
            }
            Err(format!("unknown flag '{flag}'"))
        }
        value => {
            state.positional.push(value);
            Ok(FlagStep::Next(i + 1))
        }
    }
}

fn parse_convert_args(args: &[&str]) -> Result<ConvertCommand, String> {
    let mut state = ConvertParse::default();
    let mut i = 0_usize;
    while i < args.len() {
        match apply_convert_flag(&mut state, args, i)? {
            FlagStep::Help => return Ok(ConvertCommand::Help),
            FlagStep::Next(next) => i = next,
        }
    }

    let [source, target] = state.positional.as_slice() else {
        return Err("expected `fastconv-fx convert <source> <target> [options]`".to_owned());
    };
    let compression = if state.lossless {
        Some(ImageCompression::Lossless)
    } else {
        state
            .quality_arg
            .map(|quality| ImageCompression::Lossy { quality })
    };

    Ok(ConvertCommand::Run(ConvertArgs {
        source: PathBuf::from(source),
        target: PathBuf::from(target),
        compression,
        options: state.options,
        to: state.to,
        threads: state.threads,
        backend: state.backend.unwrap_or(HardwareBackend::Cpu),
        spatial: spatial_filter::finish_spatial(
            state.scale,
            state.algorithm,
            state.crop,
            state.pad,
            state.rotate,
            state.flip,
        )?,
    }))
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

fn run_convert(args: &ConvertArgs) -> Result<(), String> {
    let plan = fastconv_probe::prepare_image_batch_with_options(
        &args.source,
        &args.target,
        args.compression,
        args.options,
        args.to,
        args.threads,
        args.backend,
    )
    .map_err(|err| err.to_string())?;

    fastconv_filters::validate_image_batch_plan(&plan, &args.spatial.image_chain())
        .map_err(|err| err.to_string())?;

    let start = Instant::now();
    let report = if args.spatial.is_active() {
        let filter = ExtraSpatialFilter::dynamic(args.spatial, 1);
        fastconv_pipeline::execute_image_batch_with_filter(&plan, &filter)
            .map_err(|err| err.to_string())?
    } else {
        fastconv_pipeline::execute_image_batch(&plan).map_err(|err| err.to_string())?
    };
    let elapsed = start.elapsed();

    let secs = elapsed.as_secs_f64().max(1e-9);
    let ms = secs * 1_000.0;
    let in_mb = u64_to_f64(report.total_input_bytes().get()) / 1_000_000.0;
    let out_mb = u64_to_f64(report.total_output_bytes().get()) / 1_000_000.0;
    let throughput_mbps = in_mb / secs;

    let backend_desc = match report.hardware_device() {
        Some(device) => format!("{} on {device}", report.backend()),
        None => report.backend().to_string(),
    };

    println!(
        "converted {} image(s) [{backend_desc} | {} | {} thread(s)]: {:.2} MB -> {:.2} MB in {:.1} ms ({:.2} MB/s)",
        report.files_converted(),
        plan.mode(),
        report.worker_threads_used(),
        in_mb,
        out_mb,
        ms,
        throughput_mbps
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
                    "Run `fastconv-fx help` to list commands.",
                )
            }
        }
        ["help", ..] => fail_with_hint(
            "expected at most one help topic",
            "Run `fastconv-fx help` to list commands.",
        ),
        ["-V" | "--version"] => {
            println!("fastconv-fx {}", env!("CARGO_PKG_VERSION"));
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
        ["convert", rest @ ..] => match parse_convert_args(rest) {
            Ok(ConvertCommand::Help) => {
                print_convert_help();
                ExitCode::SUCCESS
            }
            Ok(ConvertCommand::Run(parsed)) => run_with_failure(run_convert(&parsed)),
            Err(message) => fail(&message),
        },
        _ => fail_with_hint("invalid arguments", "Run `fastconv-fx --help` for usage."),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConvertArgs, ConvertCommand, ProbeCommand, help_text, parse_convert_args, parse_probe_args,
    };
    use crate::spatial_filter::SpatialArgs;
    use fastconv_domain::{
        ChromaSubsampling, CompressionLevel, GpuBackend, HardwareBackend, ImageCompression,
        ImageEncodeOptions, ImageOutputFormat, ImageQuality, ResizeAlgorithm, ScaleSpec,
        TiffCompressionKind,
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
            Err("expected `fastconv-fx probe`".to_owned())
        );
        assert_eq!(
            parse_probe_args(&["--threads", "4"]),
            Err("unknown flag '--threads'".to_owned())
        );
        assert_eq!(
            parse_probe_args(&["--help", "extra"]),
            Err("expected `fastconv-fx probe`".to_owned())
        );
        Ok(())
    }

    #[test]
    fn every_command_has_dedicated_help_text() -> Result<(), String> {
        for topic in [
            "probe", "convert", "frames", "stack", "audio", "remux", "video",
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
                spatial: SpatialArgs::default(),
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
    fn parses_convert_scale_flags_in_both_syntaxes() -> Result<(), String> {
        for (form, expected) in [
            (
                "16x12",
                ScaleSpec::Exact {
                    width: nz(16),
                    height: nz(12),
                },
            ),
            ("16x?", ScaleSpec::FitWidth { width: nz(16) }),
            ("?x12", ScaleSpec::FitHeight { height: nz(12) }),
            (
                "fit:16x12",
                ScaleSpec::FitBox {
                    max_width: nz(16),
                    max_height: nz(12),
                },
            ),
        ] {
            for args in [
                vec!["a.png", "b.webp", "--scale", form],
                vec!["a.png", "b.webp", &format!("--scale={form}")],
            ] {
                let ConvertCommand::Run(parsed) = parse_convert_args(&args)? else {
                    return Err("expected ConvertCommand::Run".to_owned());
                };
                assert_eq!(parsed.spatial.scale, Some(expected), "{form}");
                assert_eq!(parsed.spatial.algorithm, ResizeAlgorithm::Lanczos3);
            }
        }
        for (raw, expected) in [
            ("bilinear", ResizeAlgorithm::Bilinear),
            ("bicubic", ResizeAlgorithm::Bicubic),
            ("lanczos3", ResizeAlgorithm::Lanczos3),
            ("LANCZOS", ResizeAlgorithm::Lanczos3),
        ] {
            for args in [
                vec!["a.png", "b.webp", "--scale", "16x12", "--scale-algo", raw],
                vec![
                    "a.png",
                    "b.webp",
                    "--scale=16x12",
                    &format!("--scale-algo={raw}"),
                ],
            ] {
                let ConvertCommand::Run(parsed) = parse_convert_args(&args)? else {
                    return Err("expected ConvertCommand::Run".to_owned());
                };
                assert_eq!(parsed.spatial.algorithm, expected, "--scale-algo {raw}");
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_convert_scale_flags() {
        for args in [
            &["a.png", "b.webp", "--scale-algo", "bicubic"][..],
            &["a.png", "b.webp", "--scale=0x0"][..],
            &["a.png", "b.webp", "--scale=?x?"][..],
            &["a.png", "b.webp", "--scale", "16x12", "--scale", "8x8"][..],
            &["a.png", "b.webp", "--scale=16x12", "--scale=8x8"][..],
            &[
                "a.png",
                "b.webp",
                "--scale",
                "16x12",
                "--scale-algo",
                "nearest",
            ][..],
            &[
                "a.png",
                "b.webp",
                "--scale",
                "16x12",
                "--scale-algo",
                "bilinear",
                "--scale-algo",
                "bicubic",
            ][..],
            &["a.png", "b.webp", "--scale"][..],
        ] {
            assert!(parse_convert_args(args).is_err(), "must reject {args:?}");
        }
    }

    fn nz(value: u32) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(value).unwrap_or(std::num::NonZeroU32::MIN)
    }
}
