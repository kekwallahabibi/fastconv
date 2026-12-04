//! `fastconv-fx stack` argument parsing and execution.

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::time::Instant;

use fastconv_domain::{
    AnimationLoop, GpuBackend, HardwareBackend, ScaleSpec, StackBackendRequest, StackFps,
    TargetVideoCodec, VideoBitrate, VideoContainerFormat, VideoQuality, VideoRateControl,
    parse_animation_loop, u64_to_f64,
};

use crate::{
    audio_filter::audio_speed_flag_rejection,
    duplicate_flag, flag_value_with_next, parse_threads,
    spatial_filter::{
        ExtraSpatialFilter, SpatialArgs, consume_spatial_flag, finish_spatial,
        spatial_flag_rejection,
    },
};

pub(crate) const STACK_HELP: &str = r"fastconv-fx stack - encode a stack of still images into an animation or video

Usage:
  fastconv-fx stack <image-dir | img1 img2 ...> <target>
                  [--fps <N>] [--to <gif|webp|apng|png|jxl|avif|heic|heif|mp4|mkv|webm|mov|avi|ts>]
                  [--vcodec <h264|hevc|av1|vp9|mjpeg|gif|webp|apng|png|jxl|avif|heic|heif>]
                  [--quality <0..=100> | --vbitrate <rate>]
                  [--loop <infinite|N>] [--scale <WxH|Wx?|?xH|fit:WxH>]
                  [--scale-algo <bilinear|bicubic|lanczos3>] [--crop <WxH+X+Y>]
                   [--pad <WxH[:X:Y][:color]>] [--rotate <90|180|270>] [--flip <h|v>]
                   [--threads <N>]
                  [--backend <auto|cpu|nvenc>]

Arguments:
   <image-dir>           Directory of still images, scanned in natural numeric
                         order (frame_2 before frame_10); hidden entries and
                         subdirectories are skipped
   <img1 img2 ...>       Explicit ordered image list; duplicate paths are kept
                         in the order given
   <target>              Output file (must not alias a source image or the
                         source directory)

Options:
   --fps <N>             Frames per second (default 15); finite, strictly
                         positive and bounded to 1e-6..=1_000_000 so frame
                         timings neither round to zero nor overflow; fractional
                         rates are passed to NVENC as num/den; AVI targets
                         require a frame duration within its u32 microsecond
                         header (about >=0.000233 fps)
   --to <format>         Output container; inferred from the target extension
                         when omitted, and rejected if it conflicts with that
                         extension. Supports gif, webp, apng/png, jxl, avif,
                         heic/heif, mp4, mkv, webm, mov, avi and ts (m4v, qt, m2ts, mts aliases)
   --vcodec <codec>      Video codec: h264, hevc (h265), av1, vp9, mjpeg, gif,
                         webp, apng/png, jxl, avif, heic/heif. Defaults per container (mp4/mkv/mov/avi/ts:
                         h264; webm: vp9; animation containers: their animation codec).
                         'copy' is rejected: a stack has no source bitstream
   --quality <0..=100>   Encoding quality (default 80); mutually exclusive with
                         --vbitrate. MJPEG is quality-driven and accepts it
   --vbitrate <rate>     Target video bitrate (e.g. 500k, 2M); rejected for
                         animation formats and mjpeg, and mutually exclusive with
                         --quality
   --loop <infinite|N>   infinite (or 0) loops forever; 1..=65535 plays N times
                         (default: infinite). Animation containers only: a
                         loop count on a video container is rejected
   --scale <WxH|Wx?|?xH|fit:WxH>
                         Normalizes every input image to one target size before
                         encoding. WxH sets both axes; Wx? and ?xH derive the
                         missing axis from the first image's aspect ratio;
                         fit:WxH fits inside the box. Required for mixed-
                         resolution inputs: without it all images must already
                         share the same dimensions.
   --scale-algo <bilinear|bicubic|lanczos3>
                         Resize kernel (default: lanczos3). Requires --scale.
   --crop <WxH+X+Y>      Crop a rectangle before any other spatial stage
   --pad <WxH[:X:Y][:color]>
                          Pad to a larger canvas after scaling; black by default
   --rotate <90|180|270>  Rotate by a quarter turn multiple
   --flip <h|v>           Mirror horizontally or vertically
   --threads <N>         Number of parallel animation workers
   --backend <name>      auto: NVENC for h264 when an encode-capable GPU is
                         present, CPU otherwise; HEVC always requires NVENC.
                         cpu: native Rust CPU encoders. nvenc: GPU H.264/HEVC
                         (requires --features nvenc and a detected GPU).
                         vaapi, qsv, amf, videotoolbox, vulkan, mediacodec and
                         v4l2 are rejected explicitly - no silent CPU fallback
   -h, --help            Print this help";

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StackArgs {
    pub(crate) sources: Vec<PathBuf>,
    pub(crate) target: PathBuf,
    pub(crate) fps: StackFps,
    pub(crate) to: Option<VideoContainerFormat>,
    pub(crate) vcodec: Option<TargetVideoCodec>,
    pub(crate) rate_control: VideoRateControl,
    pub(crate) loop_count: Option<AnimationLoop>,
    pub(crate) threads: Option<NonZeroUsize>,
    pub(crate) backend: StackBackendRequest,
    pub(crate) scale: SpatialArgs,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StackCommand {
    Help,
    Run(StackArgs),
}

#[derive(Default)]
struct StackParse<'a> {
    positional: Vec<&'a str>,
    fps: Option<StackFps>,
    to: Option<VideoContainerFormat>,
    vcodec: Option<TargetVideoCodec>,
    quality: Option<VideoQuality>,
    vbitrate: Option<VideoBitrate>,
    loop_count: Option<AnimationLoop>,
    threads: Option<NonZeroUsize>,
    backend: Option<StackBackendRequest>,
    scale: Option<fastconv_domain::ScaleSpec>,
    algorithm: Option<fastconv_domain::ResizeAlgorithm>,
    crop: Option<fastconv_domain::CropSpec>,
    pad: Option<fastconv_domain::PadSpec>,
    rotate: Option<fastconv_domain::RotateAngle>,
    flip: Option<fastconv_domain::FlipAxis>,
}

fn parse_backend(value: &str) -> Result<StackBackendRequest, String> {
    StackBackendRequest::from_name(value).ok_or_else(|| {
        format!(
            "unknown backend '{value}' (expected auto, cpu, nvenc, vaapi, qsv, amf, videotoolbox, vulkan, mediacodec, or v4l2)"
        )
    })
}

fn reject_unsupported_gpu(backend: StackBackendRequest) -> Result<StackBackendRequest, String> {
    match backend {
        StackBackendRequest::Explicit(HardwareBackend::Gpu(gpu)) if gpu != GpuBackend::Nvenc => {
            Err(format!(
                "stack encoding does not support backend 'gpu:{gpu}'; use --backend cpu or nvenc (no silent CPU fallback)"
            ))
        }
        other => Ok(other),
    }
}

/// Parses `fastconv-fx stack` arguments without touching the filesystem.
///
/// # Errors
///
/// Returns a diagnostic for fewer than two positionals, unknown/duplicate
/// flags, mutually exclusive options, invalid values, or an unsupported GPU
/// backend.
#[allow(clippy::too_many_lines)] // Flat parser: one explicit match arm per CLI flag.
pub(crate) fn parse_stack_args(args: &[&str]) -> Result<StackCommand, String> {
    let mut state = StackParse::default();
    let mut i = 0_usize;
    while i < args.len() {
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
            i = next;
            continue;
        }
        match args[i] {
            "-h" | "--help" => return Ok(StackCommand::Help),
            "--fps" => {
                if state.fps.is_some() {
                    return Err(duplicate_flag("--fps"));
                }
                let (raw, next) = flag_value_with_next(args, i, "--fps")?;
                let fps = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --fps '{raw}' (expected a number)"))?;
                state.fps = Some(StackFps::new(fps).map_err(|err| err.to_string())?);
                i = next;
            }
            "--to" => {
                if state.to.is_some() {
                    return Err(duplicate_flag("--to"));
                }
                let (raw, next) = flag_value_with_next(args, i, "--to")?;
                let format = raw.trim();
                state.to = Some(
                    VideoContainerFormat::from_extension(format).ok_or_else(|| {
                        format!("unknown format '{raw}' (expected gif, webp, apng, png, jxl, avif, heic, mp4, mkv, webm, mov, avi, or ts)")
                    })?,
                );
                i = next;
            }
            "--vcodec" => {
                if state.vcodec.is_some() {
                    return Err(duplicate_flag("--vcodec"));
                }
                let (raw, next) = flag_value_with_next(args, i, "--vcodec")?;
                if raw.eq_ignore_ascii_case("copy") {
                    return Err(
                        "--vcodec copy is not supported for image stacks (no source bitstream)"
                            .to_owned(),
                    );
                }
                state.vcodec = Some(TargetVideoCodec::from_name(raw).ok_or_else(|| {
                    format!(
                        "unknown codec '{raw}' (expected h264, hevc, av1, vp9, mjpeg, gif, or webp)"
                    )
                })?);
                i = next;
            }
            "--quality" => {
                if state.quality.is_some() {
                    return Err(duplicate_flag("--quality"));
                }
                if state.vbitrate.is_some() {
                    return Err("cannot combine --quality with --vbitrate".to_owned());
                }
                let (raw, next) = flag_value_with_next(args, i, "--quality")?;
                let quality = raw
                    .parse::<u8>()
                    .map_err(|err| format!("invalid --quality '{raw}': {err}"))?;
                state.quality = Some(VideoQuality::new(quality).map_err(|err| err.to_string())?);
                i = next;
            }
            "--vbitrate" => {
                if state.vbitrate.is_some() {
                    return Err(duplicate_flag("--vbitrate"));
                }
                if state.quality.is_some() {
                    return Err("cannot combine --vbitrate with --quality".to_owned());
                }
                let (raw, next) = flag_value_with_next(args, i, "--vbitrate")?;
                state.vbitrate = Some(VideoBitrate::parse(raw).map_err(|err| err.to_string())?);
                i = next;
            }
            "--loop" => {
                if state.loop_count.is_some() {
                    return Err(duplicate_flag("--loop"));
                }
                let (raw, next) = flag_value_with_next(args, i, "--loop")?;
                state.loop_count = Some(parse_animation_loop(raw).map_err(|err| err.to_string())?);
                i = next;
            }
            "--threads" => {
                let (threads, next) = parse_threads(args, i, state.threads.is_some())?;
                state.threads = Some(threads);
                i = next;
            }
            "--backend" => {
                if state.backend.is_some() {
                    return Err(duplicate_flag("--backend"));
                }
                let (raw, next) = flag_value_with_next(args, i, "--backend")?;
                state.backend = Some(reject_unsupported_gpu(parse_backend(raw)?)?);
                i = next;
            }
            other if other.starts_with('-') => {
                return Err(audio_speed_flag_rejection(other, "stack")
                    .or_else(|| crate::audio_extra::extra_audio_flag_rejection(other, "stack"))
                    .or_else(|| spatial_flag_rejection(other, "stack"))
                    .unwrap_or_else(|| format!("unknown flag '{other}'")));
            }
            value => {
                state.positional.push(value);
                i += 1;
            }
        }
    }

    if state.positional.len() < 2 {
        return Err(
            "expected `fastconv-fx stack <image-dir | img1 img2 ...> <target> [options]`"
                .to_owned(),
        );
    }
    let target = state
        .positional
        .pop()
        .ok_or_else(|| "missing stack target".to_owned())?;
    let sources = state
        .positional
        .into_iter()
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let rate_control = match (state.quality, state.vbitrate) {
        (Some(quality), _) => VideoRateControl::Quality(quality),
        (None, Some(bitrate)) => VideoRateControl::Bitrate(bitrate),
        (None, None) => VideoRateControl::DEFAULT,
    };

    Ok(StackCommand::Run(StackArgs {
        sources,
        target: PathBuf::from(target),
        fps: state.fps.unwrap_or(StackFps::DEFAULT),
        to: state.to,
        vcodec: state.vcodec,
        rate_control,
        loop_count: state.loop_count,
        threads: state.threads,
        backend: state.backend.unwrap_or(StackBackendRequest::Auto),
        scale: finish_spatial(
            state.scale,
            state.algorithm,
            state.crop,
            state.pad,
            state.rotate,
            state.flip,
        )?,
    }))
}

fn print_report(report: &fastconv_domain::FrameSequenceReport, elapsed: std::time::Duration) {
    let secs = elapsed.as_secs_f64().max(1e-9);
    let fps = u64_to_f64(report.frames_encoded().get()) / secs;
    let mb = u64_to_f64(report.output_bytes().get()) / 1_000_000.0;
    let path = match (report.backend(), report.hardware_device()) {
        (HardwareBackend::Cpu, _) => "cpu".to_owned(),
        (backend, Some(device)) => format!("{backend} on {device}"),
        (backend, None) => backend.to_string(),
    };
    let threads = report
        .worker_threads()
        .map_or_else(String::new, |count| format!(" | {count} thread(s)"));
    println!(
        "encoded {} frame(s) [{}x{} | .{} | {} | {} fps | {}{}] into {}: {:.2} MB in {:.1} ms ({:.2} fps)",
        report.frames_encoded(),
        report.dimensions().width(),
        report.dimensions().height(),
        report.target_container().extension(),
        report.video_codec().cli_name(),
        report.fps(),
        path,
        threads,
        report.target_path().display(),
        mb,
        secs * 1_000.0,
        fps
    );
}

/// Geometry the spatial chain is authored against. `plan.dimensions()` may
/// already be the scaled/padded canvas, so resolving `crop` from it would apply
/// the rectangle in the wrong image space; the first frame records the probed
/// source geometry for exactly this purpose.
fn resolved_stack_source(plan: &fastconv_domain::FrameSequencePlan) -> (u32, u32) {
    let base = plan
        .frames()
        .first()
        .and_then(fastconv_domain::StackFrame::source_dimensions)
        .unwrap_or_else(|| plan.dimensions());
    (base.width().get(), base.height().get())
}

/// Resolves the canvas every source frame must be normalized to before the
/// spatial chain runs. Crop and a quarter turn change geometry even when no
/// `--scale`/`--pad` was given, so callers must pass probed source dimensions,
/// never the already-normalized plan dimensions.
fn resolved_stack_scale(args: &StackArgs, source: (u32, u32)) -> Result<Option<ScaleSpec>, String> {
    let (width, height) = args
        .scale
        .image_chain()
        .resolve_dimensions(source.0, source.1, 2)
        .map_err(|err| err.to_string())?;
    if (width, height) == source {
        return Ok(None);
    }
    let width =
        NonZeroU32::new(width).ok_or_else(|| "stack target width must be non-zero".to_owned())?;
    let height =
        NonZeroU32::new(height).ok_or_else(|| "stack target height must be non-zero".to_owned())?;
    Ok(Some(ScaleSpec::Exact { width, height }))
}

pub(crate) fn run_stack(args: &StackArgs) -> Result<(), String> {
    // A pad or an explicit scale already names the final canvas, so the first
    // probe can normalize mixed-resolution sources straight away. Crop/rotate
    // alone need the probed source dimensions to resolve their target; probe
    // once for those, then normalize to the canonical chain's final geometry.
    let pre_scale = match args.scale.pad {
        Some(pad) => {
            let width = NonZeroU32::new(pad.width)
                .ok_or_else(|| "pad width must be non-zero".to_owned())?;
            let height = NonZeroU32::new(pad.height)
                .ok_or_else(|| "pad height must be non-zero".to_owned())?;
            Some(ScaleSpec::Exact { width, height })
        }
        None => args.scale.scale,
    };
    let mut plan = fastconv_probe::prepare_frame_sequence_with_scale(
        &args.sources,
        &args.target,
        args.fps,
        args.to,
        args.rate_control,
        args.vcodec,
        args.loop_count,
        args.threads,
        args.backend,
        fastconv_pipeline::nvenc_compiled_in(),
        pre_scale,
    )
    .map_err(|err| err.to_string())?;
    let source = resolved_stack_source(&plan);
    if let Some(scale) = resolved_stack_scale(args, source)? {
        plan = fastconv_probe::prepare_frame_sequence_with_scale(
            &args.sources,
            &args.target,
            args.fps,
            args.to,
            args.rate_control,
            args.vcodec,
            args.loop_count,
            args.threads,
            args.backend,
            fastconv_pipeline::nvenc_compiled_in(),
            Some(scale),
        )
        .map_err(|err| err.to_string())?;
    }

    fastconv_filters::validate_frame_sequence_plan(&plan, &args.scale.image_chain())
        .map_err(|err| err.to_string())?;

    let started = Instant::now();
    let report = if args.scale.is_active() {
        let filter = ExtraSpatialFilter::fixed(args.scale, plan.dimensions(), 2);
        fastconv_pipeline::execute_frame_sequence_with_filter(&plan, &filter)
            .map_err(|err| err.to_string())?
    } else {
        fastconv_pipeline::execute_frame_sequence(&plan).map_err(|err| err.to_string())?
    };
    print_report(&report, started.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{StackCommand, parse_stack_args, resolved_stack_scale, resolved_stack_source};
    use crate::spatial_filter::SpatialArgs;
    use fastconv_domain::{
        AnimationLoop, FrameSequencePlan, HardwareBackend, ImageDimensions, ImageInputFormat,
        ScaleSpec, StackBackendRequest, StackExecutionMode, StackFps, StackFrame,
        StackTargetFormat, VideoContainerFormat, VideoQuality, VideoRateControl,
    };
    use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
    use std::path::PathBuf;

    #[test]
    fn parses_default_and_flagged_arguments() -> Result<(), String> {
        assert_eq!(parse_stack_args(&["--help"])?, StackCommand::Help);
        let StackCommand::Run(defaults) = parse_stack_args(&["frames", "out.gif"])? else {
            return Err("expected Run".to_owned());
        };
        assert_eq!(defaults.sources, vec![PathBuf::from("frames")]);
        assert_eq!(defaults.target, PathBuf::from("out.gif"));
        assert_eq!(defaults.fps, StackFps::DEFAULT);
        assert_eq!(defaults.to, None);
        assert_eq!(defaults.vcodec, None);
        assert_eq!(defaults.rate_control, VideoRateControl::DEFAULT);
        assert_eq!(defaults.loop_count, None);
        assert_eq!(defaults.backend, StackBackendRequest::Auto);
        assert_eq!(defaults.scale, SpatialArgs::default());

        let StackCommand::Run(flagged) = parse_stack_args(&[
            "b.png",
            "a.png",
            "b.png",
            "out.mp4",
            "--fps",
            "29.97",
            "--to",
            "mp4",
            "--vcodec",
            "h264",
            "--quality",
            "90",
            "--loop",
            "3",
            "--threads",
            "4",
            "--backend",
            "nvenc",
        ])?
        else {
            return Err("expected Run".to_owned());
        };
        assert_eq!(
            flagged.sources,
            vec![
                PathBuf::from("b.png"),
                PathBuf::from("a.png"),
                PathBuf::from("b.png")
            ]
        );
        assert_eq!(flagged.target, PathBuf::from("out.mp4"));
        assert_eq!(
            flagged.fps,
            StackFps::new(29.97).map_err(|err| err.to_string())?
        );
        assert_eq!(flagged.to, Some(VideoContainerFormat::Mp4));
        assert_eq!(
            flagged.rate_control,
            VideoRateControl::Quality(VideoQuality::new(90).map_err(|err| err.to_string())?)
        );
        assert_eq!(
            flagged.loop_count,
            Some(AnimationLoop::Times(
                NonZeroU16::new(3).unwrap_or(NonZeroU16::MIN)
            ))
        );
        assert_eq!(flagged.threads, NonZeroUsize::new(4));
        assert_eq!(
            flagged.backend,
            StackBackendRequest::Explicit(HardwareBackend::Gpu(fastconv_domain::GpuBackend::Nvenc))
        );
        Ok(())
    }

    #[test]
    fn parses_stack_scale_flags_and_rejects_invalid_forms() -> Result<(), String> {
        for (form, expected) in [
            (
                "16x12",
                fastconv_domain::ScaleSpec::Exact {
                    width: nz(16),
                    height: nz(12),
                },
            ),
            (
                "16x?",
                fastconv_domain::ScaleSpec::FitWidth { width: nz(16) },
            ),
            (
                "?x12",
                fastconv_domain::ScaleSpec::FitHeight { height: nz(12) },
            ),
            (
                "fit:16x12",
                fastconv_domain::ScaleSpec::FitBox {
                    max_width: nz(16),
                    max_height: nz(12),
                },
            ),
        ] {
            for args in [
                vec!["a.png", "b.png", "out.gif", "--scale", form],
                vec!["a.png", "b.png", "out.gif", &format!("--scale={form}")],
            ] {
                let StackCommand::Run(parsed) = parse_stack_args(&args)? else {
                    return Err("expected Run".to_owned());
                };
                assert_eq!(parsed.scale.scale, Some(expected), "{form}");
            }
        }
        let StackCommand::Run(parsed) = parse_stack_args(&[
            "a.png",
            "b.png",
            "out.gif",
            "--scale=16x12",
            "--scale-algo=bilinear",
        ])?
        else {
            return Err("expected Run".to_owned());
        };
        assert_eq!(
            parsed.scale.algorithm,
            fastconv_domain::ResizeAlgorithm::Bilinear
        );
        for args in [
            &["a.png", "b.png", "out.gif", "--scale-algo", "bicubic"][..],
            &["a.png", "b.png", "out.gif", "--scale", "0x0"][..],
            &[
                "a.png",
                "b.png",
                "out.gif",
                "--scale=16x12",
                "--scale",
                "8x8",
            ][..],
            &[
                "a.png",
                "b.png",
                "out.gif",
                "--scale",
                "16x12",
                "--scale-algo",
                "nearest",
            ][..],
        ] {
            assert!(parse_stack_args(args).is_err(), "must reject {args:?}");
        }
        Ok(())
    }

    fn nz(value: u32) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(value).unwrap_or(std::num::NonZeroU32::MIN)
    }

    #[test]
    fn rejects_invalid_stack_arguments() {
        for args in [
            &[][..],
            &["only-source"][..],
            &["a.png", "out.gif", "--fps", "0"][..],
            &["a.png", "out.gif", "--fps", "-1"][..],
            &["a.png", "out.gif", "--fps", "nan"][..],
            &["a.png", "out.gif", "--fps", "inf"][..],
            &["a.png", "out.gif", "--fps", "1e9"][..],
            &["a.png", "out.gif", "--loop", "-1"][..],
            &["a.png", "out.gif", "--loop", "65536"][..],
            &["a.png", "out.gif", "--loop", "many"][..],
            &["a.png", "out.gif", "--to", "bin"][..],
            &["a.png", "out.gif", "--backend", "vaapi"][..],
            &["a.png", "out.gif", "--backend", "vulkan"][..],
            &["a.png", "out.gif", "--threads", "0"][..],
            &["a.png", "out.gif", "--fps", "10", "--fps", "20"][..],
            &["a.png", "out.gif", "--to", "gif", "--to", "webp"][..],
            &["a.png", "out.gif", "--vcodec", "h264", "--vcodec", "av1"][..],
            &["a.png", "out.gif", "--quality", "101"][..],
            &["a.png", "out.gif", "--unknown"][..],
            &["a.png", "out.gif", "--vcodec", "copy"][..],
            &["a.png", "out.mp4", "--quality", "50", "--vbitrate", "1M"][..],
            &["a.png", "out.mp4", "--vbitrate", "1M", "--quality", "50"][..],
            &["a.png", "out.mp4", "--vbitrate", "1M", "--vbitrate", "2M"][..],
        ] {
            assert!(parse_stack_args(args).is_err(), "must reject {args:?}");
        }
    }

    #[test]
    fn rotate_90_and_crop_resolve_the_final_canvas() -> Result<(), String> {
        let exact = |width: u32, height: u32| ScaleSpec::Exact {
            width: NonZeroU32::new(width).unwrap_or(NonZeroU32::MIN),
            height: NonZeroU32::new(height).unwrap_or(NonZeroU32::MIN),
        };
        let StackCommand::Run(rotated) =
            parse_stack_args(&["frames", "out.gif", "--rotate", "90"])?
        else {
            return Err("expected Run".to_owned());
        };
        // A quarter turn must swap the probed source dimensions instead of
        // stretching the rotated image back to the unswapped source canvas.
        assert_eq!(resolved_stack_scale(&rotated, (8, 4))?, Some(exact(4, 8)));
        assert_eq!(resolved_stack_scale(&rotated, (4, 8))?, Some(exact(8, 4)));

        let StackCommand::Run(cropped) =
            parse_stack_args(&["frames", "out.gif", "--crop", "4x2+2+0"])?
        else {
            return Err("expected Run".to_owned());
        };
        assert_eq!(resolved_stack_scale(&cropped, (8, 4))?, Some(exact(4, 2)));

        let StackCommand::Run(plain) = parse_stack_args(&["frames", "out.gif"])? else {
            return Err("expected Run".to_owned());
        };
        assert_eq!(resolved_stack_scale(&plain, (8, 4))?, None);
        Ok(())
    }

    #[test]
    fn crop_resolves_against_probed_source_not_the_scaled_canvas() -> Result<(), String> {
        let canvas = ImageDimensions::new(24, 24).map_err(|err| err.to_string())?;
        let source = ImageDimensions::new(8, 4).map_err(|err| err.to_string())?;
        let mode = StackExecutionMode::cpu_animation(StackTargetFormat::Gif, VideoQuality::DEFAULT);
        let plan = |frame: StackFrame| {
            FrameSequencePlan::new(
                vec![frame],
                canvas,
                StackFps::DEFAULT,
                PathBuf::from("out.gif"),
                mode,
                NonZeroUsize::MIN,
            )
            .map_err(|err| err.to_string())
        };

        // A scaled plan records the original source on each frame.
        let scaled = plan(
            StackFrame::with_dimensions(
                PathBuf::from("a.png"),
                ImageInputFormat::Png,
                false,
                source,
            )
            .map_err(|err| err.to_string())?,
        )?;
        assert_eq!(resolved_stack_source(&scaled), (8, 4));

        let StackCommand::Run(cropped) =
            parse_stack_args(&["frames", "out.gif", "--crop", "4x2+2+0"])?
        else {
            return Err("expected Run".to_owned());
        };
        assert_eq!(
            resolved_stack_scale(&cropped, resolved_stack_source(&scaled))?,
            Some(ScaleSpec::Exact {
                width: nz(4),
                height: nz(2),
            })
        );

        // Without a recorded source the canonical plan size is the fallback.
        let unrecorded = plan(
            StackFrame::new(PathBuf::from("a.png"), ImageInputFormat::Png, false)
                .map_err(|err| err.to_string())?,
        )?;
        assert_eq!(resolved_stack_source(&unrecorded), (24, 24));
        Ok(())
    }
}
