//! `fastconv-fx image` argument parsing and execution.
//!
//! The explicit form of the still-image route. In addition to the base image
//! flags it accepts every spatial filter flag from `fastconv-fx convert`.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;

use fastconv_domain::{
    ChromaSubsampling, CompressionLevel, CropSpec, FlipAxis, HardwareBackend, ImageCompression,
    ImageEncodeOptions, ImageOutputFormat, ImageQuality, PadSpec, ResizeAlgorithm, RotateAngle,
    ScaleSpec, TiffCompressionKind, u64_to_f64,
};

use crate::spatial_filter::{
    ExtraSpatialFilter, SpatialArgs, consume_spatial_flag, finish_spatial, spatial_flag_rejection,
};
use crate::{
    audio_extra, audio_filter, duplicate_flag, flag_value_with_next, parse_backend,
    parse_target_format, parse_threads, temporal_filter,
};

pub(crate) const IMAGE_HELP: &str = r"fastconv-fx image - convert still images (or a batch of images)

Usage:
  fastconv-fx image <source> <target> [--to <format>] [--quality <0..=100> | --lossless]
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
                        with lzw/packbits/none; CPU only. For webp, fast uses
                        a reduced predictor set without B_PRED; balanced and
                        best share the full predictor search.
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
                        NVENC hardware; mediacodec is an Android NDK opt-in
                        (--features mediacodec, API >= 21; hardware codec
                        verification needs API >= 28): HEIF container writing
                        is not yet wired and the path fails explicitly. vaapi, qsv, amf, videotoolbox, vulkan and
                        v4l2 are rejected explicitly (v4l2 is not yet
                        implemented) - no silent CPU fallback when a GPU
                        backend is requested.
  -h, --help            Print this help

Supported input formats:
  png, jpeg, webp, bmp, qoi, tiff, jxl, avif, heic, gif, ico, pnm
  Aliases: jpg -> jpeg, tif -> tiff, heif -> heic, ppm/pgm/pbm/pam -> pnm
  GIF uses a fixed 256-color palette quantization and accepts neither --quality
  nor --lossless.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageArgs {
    pub(crate) source: PathBuf,
    pub(crate) target: PathBuf,
    pub(crate) compression: Option<ImageCompression>,
    pub(crate) options: ImageEncodeOptions,
    pub(crate) to: Option<ImageOutputFormat>,
    pub(crate) threads: Option<NonZeroUsize>,
    pub(crate) backend: HardwareBackend,
    pub(crate) spatial: SpatialArgs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImageCommand {
    Help,
    Run(ImageArgs),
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
struct ImageParse<'a> {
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

fn apply_core_flag<'a>(
    state: &mut ImageParse<'a>,
    args: &'a [&'a str],
    i: usize,
) -> Result<FlagStep, String> {
    let next = match args[i] {
        "--lossless" => {
            if state.lossless {
                return Err(duplicate_flag("--lossless"));
            }
            if state.quality_arg.is_some() {
                return Err("cannot combine --lossless with --quality".to_owned());
            }
            state.lossless = true;
            i + 1
        }
        "--quality" => {
            if state.quality_arg.is_some() {
                return Err(duplicate_flag("--quality"));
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
                return Err(duplicate_flag("--to"));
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
                return Err(duplicate_flag("--backend"));
            }
            let (raw, next) = flag_value_with_next(args, i, "--backend")?;
            state.backend = Some(parse_backend(raw)?);
            next
        }
    };
    Ok(FlagStep::Next(next))
}

fn apply_encoder_flag<'a>(
    state: &mut ImageParse<'a>,
    args: &'a [&'a str],
    i: usize,
) -> Result<FlagStep, String> {
    let next = match args[i] {
        "--compression-level" => {
            if state.options.compression_level.is_some() {
                return Err(duplicate_flag("--compression-level"));
            }
            let (raw, next) = flag_value_with_next(args, i, "--compression-level")?;
            state.options.compression_level = Some(parse_compression_level(raw)?);
            next
        }
        "--tiff-compression" => {
            if state.options.tiff_compression.is_some() {
                return Err(duplicate_flag("--tiff-compression"));
            }
            let (raw, next) = flag_value_with_next(args, i, "--tiff-compression")?;
            state.options.tiff_compression = Some(parse_tiff_compression(raw)?);
            next
        }
        _ => {
            if state.options.chroma.is_some() {
                return Err(duplicate_flag("--chroma"));
            }
            let (raw, next) = flag_value_with_next(args, i, "--chroma")?;
            state.options.chroma = Some(parse_chroma(raw)?);
            next
        }
    };
    Ok(FlagStep::Next(next))
}

fn apply_image_flag<'a>(
    state: &mut ImageParse<'a>,
    args: &'a [&'a str],
    i: usize,
) -> Result<FlagStep, String> {
    if let Some(next) = consume_spatial_flag(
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
            if let Some(message) = temporal_filter::temporal_flag_rejection(flag, "image") {
                return Err(message);
            }
            if let Some(message) = audio_filter::audio_speed_flag_rejection(flag, "image") {
                return Err(message);
            }
            if let Some(message) = audio_extra::extra_audio_flag_rejection(flag, "image") {
                return Err(message);
            }
            if let Some(message) = spatial_flag_rejection(flag, "image") {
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

/// Parses `fastconv-fx image` arguments without touching the filesystem.
///
/// # Errors
///
/// Returns a diagnostic for missing positionals, duplicate flags, malformed
/// values, spatial/temporal conflicts, or unknown flags.
pub(crate) fn parse_image_args(args: &[&str]) -> Result<ImageCommand, String> {
    let mut state = ImageParse::default();
    let mut i = 0_usize;
    while i < args.len() {
        match apply_image_flag(&mut state, args, i)? {
            FlagStep::Help => return Ok(ImageCommand::Help),
            FlagStep::Next(next) => i = next,
        }
    }

    let [source, target] = state.positional.as_slice() else {
        return Err("expected `fastconv-fx image <source> <target> [options]`".to_owned());
    };
    let compression = if state.lossless {
        Some(ImageCompression::Lossless)
    } else {
        state
            .quality_arg
            .map(|quality| ImageCompression::Lossy { quality })
    };

    Ok(ImageCommand::Run(ImageArgs {
        source: PathBuf::from(source),
        target: PathBuf::from(target),
        compression,
        options: state.options,
        to: state.to,
        threads: state.threads,
        backend: state.backend.unwrap_or(HardwareBackend::Cpu),
        spatial: finish_spatial(
            state.scale,
            state.algorithm,
            state.crop,
            state.pad,
            state.rotate,
            state.flip,
        )?,
    }))
}

/// Orchestrates probe -> domain -> pipeline for still images and spatial filters.
///
/// # Errors
///
/// Returns a diagnostic if probing, planning, filtering, decoding or encoding fails.
pub(crate) fn run_image(args: &ImageArgs) -> Result<(), String> {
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
        in_mb / secs
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ImageArgs, ImageCommand, parse_image_args};
    use crate::spatial_filter::SpatialArgs;
    use fastconv_domain::{HardwareBackend, ImageEncodeOptions};
    use std::path::PathBuf;

    #[test]
    fn parses_image_arguments_and_spatial_filters() -> Result<(), String> {
        assert_eq!(parse_image_args(&["--help"])?, ImageCommand::Help);
        assert_eq!(
            parse_image_args(&["in.png", "out.webp"])?,
            ImageCommand::Run(ImageArgs {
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
        let ImageCommand::Run(filtered) = parse_image_args(&[
            "in.png",
            "out.webp",
            "--scale",
            "8x8",
            "--scale-algo",
            "bilinear",
            "--flip",
            "h",
        ])?
        else {
            return Err("expected ImageCommand::Run".to_owned());
        };
        assert!(filtered.spatial.is_active());
        Ok(())
    }

    #[test]
    fn rejects_incompatible_flags() {
        assert!(parse_image_args(&["only.png"]).is_err());
        assert!(parse_image_args(&["a.png", "b.webp", "--vcodec", "h264"]).is_err());
        assert!(parse_image_args(&["a.png", "b.webp", "--speed", "1.5"]).is_err());
        assert!(parse_image_args(&["a.png", "b.webp", "--crop", "bad"]).is_err());
    }
}
