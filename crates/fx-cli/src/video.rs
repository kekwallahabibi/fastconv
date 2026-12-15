use std::num::NonZeroUsize;
use std::path::PathBuf;

use crate::{
    audio_extra::{
        AudioExtraArgs, AudioExtraFilterAdapter, consume_extra_audio_flag,
        extra_audio_flag_rejection,
    },
    audio_filter::consume_audio_speed_flag,
    duplicate_flag, flag_value, parse_threads,
    scale_filter::video_geometry,
    spatial_filter::{
        ExtraSpatialFilter, SpatialArgs, consume_spatial_flag, finish_spatial,
        spatial_flag_rejection,
    },
    temporal_filter::{
        TemporalArgs, TemporalFilterAdapter, consume_temporal_flag, finish_temporal,
    },
};
use fastconv_domain::{
    AudioBitrate, AudioChannels, AudioEncodeOptions, AudioFilterChain, AudioSampleRate,
    AudioSpeedMode, ExternalAudioMode, HardwareBackend, HardwareDecodeBackend, TargetVideoCodec,
    TrimRange, VideoBitrate, VideoContainerFormat, VideoFilterChain, VideoQuality,
    VideoRateControl, VolumeGain, u64_to_f64,
};
use fastconv_probe::{
    RequestedVideoCodec, VideoTranscodeOptions, parse_requested_audio_codec,
    prepare_video_transcode_batch_with_options,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RemuxArgs {
    source: PathBuf,
    target: PathBuf,
    to: Option<VideoContainerFormat>,
    threads: Option<NonZeroUsize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RemuxCommand {
    Help,
    Run(RemuxArgs),
}

fn parse_target_format(value: &str) -> Result<VideoContainerFormat, String> {
    VideoContainerFormat::from_extension(value).ok_or_else(|| {
        format!("unknown video format '{value}' (expected mp4, mkv, webm, mov, avi, or ts; use `fastconv-fx video` for animation formats)")
    })
}

/// `fastconv-fx video` also accepts animation targets, unlike remux.
fn parse_video_target_format(value: &str) -> Result<VideoContainerFormat, String> {
    VideoContainerFormat::from_extension(value).ok_or_else(|| {
        format!(
            "unknown video format '{value}' (expected mp4, mkv, webm, mov, avi, ts, gif, webp, apng/png, jxl, avif, or heic/heif)"
        )
    })
}

pub(crate) const REMUX_HELP: &str = r"fastconv-fx remux - losslessly remux video containers

Usage:
  fastconv-fx remux <source> <target> [--to <mp4|mkv|webm|mov|avi|ts>] [--threads <N>]

Remux across MP4/MOV, MKV, WebM, AVI, and TS without re-encoding.

Arguments:
  <source>              Source video file or directory
  <target>              Target file or directory

Options:
  --to <mp4|mkv|webm|mov|avi|ts>  Output container (required for directory batches)
  --threads <N>         Number of parallel workers
  -h, --help            Print this help

Supported containers: mp4 (m4v), mkv, webm, mov (qt), avi, ts (m2ts, mts)
Animation containers (GIF, WebP, APNG, JXL, AVIF, HEIC) cannot be remuxed; use `fastconv-fx video` to encode them.";

pub(crate) fn print_remux_help() {
    println!("{REMUX_HELP}");
}

/// Parses `fastconv-fx remux` arguments without touching the file system.
///
/// # Errors
///
/// Returns a diagnostic for missing positional arguments, duplicate flags, malformed values,
/// or unknown flags.
pub(crate) fn parse_remux_args(args: &[&str]) -> Result<RemuxCommand, String> {
    let mut positional = Vec::new();
    let mut to = None;
    let mut threads = None;
    let mut index = 0_usize;

    while let Some(&arg) = args.get(index) {
        match arg {
            "-h" | "--help" => return Ok(RemuxCommand::Help),
            "--to" => {
                if to.is_some() {
                    return Err(duplicate_flag("--to"));
                }
                let raw = flag_value(args, index, "--to")?;
                let parsed = parse_target_format(raw)?;
                if !parsed.supports_remux() {
                    return Err(format!(
                        "format '{raw}' cannot be remuxed; use `fastconv-fx video` for animation formats"
                    ));
                }
                to = Some(parsed);
                index += 2;
            }
            "--threads" => {
                let (parsed, next) = parse_threads(args, index, threads.is_some())?;
                threads = Some(parsed);
                index = next;
            }
            flag if flag.starts_with('-') => {
                if let Some(message) = spatial_flag_rejection(flag, "remux") {
                    return Err(message);
                }
                if let Some(message) = extra_audio_flag_rejection(flag, "remux") {
                    return Err(message);
                }
                if let Some(message) =
                    crate::temporal_filter::temporal_flag_rejection(flag, "remux")
                {
                    return Err(message);
                }
                if let Some(message) =
                    crate::audio_filter::audio_speed_flag_rejection(flag, "remux")
                {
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
            "expected `fastconv-fx remux <source> <target> [--to <mp4|mkv|webm|mov|avi|ts>]`"
                .to_owned(),
        );
    };
    // Do not reject animation extensions from the positional target here: an
    // explicit `--to mkv` may name a directory whose path ends in `.gif`. The
    // probe layer rejects animation *file* targets after target resolution.

    Ok(RemuxCommand::Run(RemuxArgs {
        source: PathBuf::from(*source),
        target: PathBuf::from(*target),
        to,
        threads,
    }))
}

/// Orchestrates probe → domain → pipeline for a single file or a video batch.
///
/// # Errors
///
/// Returns a diagnostic if probing, planning, or packet copying fails. Unsupported codecs are
/// rejected by the boundary/domain layers before any file is written.
pub(crate) fn run_remux(args: &RemuxArgs) -> Result<(), String> {
    let plan =
        fastconv_probe::prepare_video_batch(&args.source, &args.target, args.to, args.threads)
            .map_err(|err| err.to_string())?;

    fastconv_filters::validate_video_remux_filters(
        &plan,
        &VideoFilterChain::default(),
        &AudioFilterChain::default(),
    )
    .map_err(|err| err.to_string())?;

    let report = fastconv_pipeline::execute_video_batch(&plan).map_err(|err| err.to_string())?;
    println!(
        "remuxed {} video file(s) [{} -> {} | {} thread(s)]: {:.2} MB -> {:.2} MB in {:.1} ms ({:.2} MB/s)",
        report.files_remuxed(),
        plan.items()
            .first()
            .map_or("?", |i| i.input_format().extension()),
        plan.output_format().extension(),
        report.worker_threads_used(),
        u64_to_f64(report.total_input_bytes().get()) / 1_000_000.0,
        u64_to_f64(report.total_output_bytes().get()) / 1_000_000.0,
        report.duration().as_secs_f64() * 1_000.0,
        report.megabytes_per_sec(),
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VideoArgs {
    source: PathBuf,
    target: PathBuf,
    to: Option<VideoContainerFormat>,
    video_codec: Option<RequestedVideoCodec>,
    /// Raw `--acodec` value. Codec parsing and combination validation belong
    /// to `fastconv-probe`, not this argument collector.
    audio_codec: Option<String>,
    quality: Option<VideoQuality>,
    vbitrate: Option<VideoBitrate>,
    abitrate: Option<AudioBitrate>,
    asample_rate: Option<AudioSampleRate>,
    achannels: Option<AudioChannels>,
    add_audio: Option<PathBuf>,
    replace_audio: bool,
    threads: Option<NonZeroUsize>,
    backend: HardwareBackend,
    decode_backend: HardwareDecodeBackend,
    scale: SpatialArgs,
    temporal: TemporalArgs,
    audio_speed_mode: AudioSpeedMode,
    trim: Option<TrimRange>,
    volume: Option<VolumeGain>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "the parsed video arguments are immutable CLI state; boxing them would add indirection to every dispatch"
)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum VideoCommand {
    Help,
    Run(VideoArgs),
}

pub(crate) const VIDEO_HELP: &str = r"fastconv-fx video - transcode audio/video tracks

Usage:
  fastconv-fx video <source> <target> [--to <format>] [--vcodec <codec>]
                 [--acodec <codec>] [--quality <0..=100> | --vbitrate <rate>]
                 [--abitrate <rate>] [--asample-rate <Hz>] [--achannels <N>]
                 [--add-audio <path>] [--replace-audio]
                 [--scale <WxH|Wx?|?xH|fit:WxH>] [--scale-algo <bilinear|bicubic|lanczos3>]
                  [--crop <WxH+X+Y>] [--pad <WxH[:X:Y][:color]>]
                  [--rotate <90|180|270>] [--flip <h|v>]
                 [--threads <N>] [--backend <name>] [--speed <factor>] [--fps <rate>] [--fps-mode <resample|conform>]
                 [--audio-speed <preserve-pitch|resample>] [--trim <start..end>]
                  [--volume <factor|+/-XdB>] [--hwdecode <auto|cpu|nvdec|mediacodec|v4l2|videotoolbox>]

Transcode audio/video tracks while converting between MP4/MOV, MKV, WebM, AVI,
TS, GIF, WebP, APNG, JXL, AVIF, and HEIC containers.

Arguments:
  <source>              Source video file or directory
  <target>              Target file or directory

Options:
  --to <format>         Output container (required for directory batches): mp4,
                        mkv, webm, mov, avi, ts, gif, webp, apng/png, jxl, avif,
                        heic/heif
  --vcodec <codec>      Video codec: h264, hevc (h265), av1, vp9, mjpeg (mjpg),
                        gif, webp, apng/png, jxl, avif, heic/heif, copy
  --acodec <codec>      Audio codec: aac, opus, mp3, vorbis, flac, pcm, none
                        (drop), copy. FLAC/PCM are lossless and reject --abitrate
  --quality <0..=100>   Encoding quality (default 80; mutually exclusive with
                        --vbitrate and --vcodec copy)
  --vbitrate <rate>     Target video bitrate, e.g. 500k, 2M, 2.5M or 2000000
                        (mutually exclusive with --quality and --vcodec copy;
                        rejected for animation formats and MJPEG)
  --abitrate <rate>     Audio bitrate, e.g. 128k or 192000 (requires audio
                        re-encoding: rejected with --acodec copy/none)
  --asample-rate <Hz>   Audio sample rate (requires audio re-encoding; codec-
                        specific limits apply)
  --achannels <N>       Audio channel count (requires audio re-encoding;
                        codec-specific limits apply)
  --add-audio <path>    Add an external audio file as an extra track. Single
                        video files only; supports WAV/FLAC/MP3/OGG/Opus/AAC/
                        M4A/ALAC/AIFF and audio tracks inside video containers.
                        Defaults to AAC in MP4/MOV/AVI/TS and Opus in MKV/WebM;
                        --acodec overrides the codec. Cannot be combined with
                        --acodec copy or none.
  --replace-audio       Drop the source video's audio tracks and keep only the
                        external track. Requires --add-audio.
  --threads <N>         Number of parallel workers
  --backend <name>      cpu (default: H.264/AV1/VP9/MJPEG/GIF/WebP/APNG/JXL/
                        AVIF/HEIC and copy), nvenc (H.264/HEVC only), or
                        mediacodec (Android NDK opt-in via --features
                        mediacodec, API >= 21; hardware encoder verification
                        needs API >= 28): encodes H.264/HEVC/AV1 into MP4/MKV/
                        MOV/AVI/TS (WebM for AV1) and fails explicitly on
                        non-Android hosts or without a verified hardware
                        encoder, never silently on CPU.
                        HEVC has no CPU encoder. v4l2 is not yet implemented;
                        v4l2 and videotoolbox are rejected explicitly - no
                        silent CPU fallback
  --scale <WxH|Wx?|?xH|fit:WxH>
                        Resize decoded frames before encoding. WxH sets both
                        axes; Wx? and ?xH derive the missing axis from the
                        source aspect ratio; fit:WxH fits inside the box.
                        Aspect-derived axes are rounded to the encoder's
                        alignment (even for H.264/HEVC/AV1/VP9/NVENC, odd
                        allowed for animations and MJPEG).
  --scale-algo <bilinear|bicubic|lanczos3>
                        Resize kernel (default: lanczos3). Requires --scale.
                        Pixel filters (--scale) cannot run on the NVDEC
                        zero-copy decode path: --hwdecode nvdec is rejected,
                        including the default --hwdecode auto when --backend
                        nvenc resolves to NVDEC for H.264/HEVC/VP9 sources.
                        Pass --hwdecode cpu to use --scale with NVENC
                        encoding.
  --speed <factor>      Playback speed multiplier, e.g. 2x or 0.5 (range
                        0.0625x..=64x). By default the source FPS is kept and
                        frames are dropped/duplicated to shorten/lengthen the
                        clip. Combine with --fps to pin the output rate.
  --fps <rate>          Target frame rate as a decimal (29.97) or rational
                        (30000/1001). With --fps-mode resample (default) the
                        duration is unchanged and frames are dropped/duplicated;
                        with conform every frame is kept and playback speed
                        becomes target/source FPS.
  --fps-mode <name>     resample (default) or conform. conform requires --fps
                        and cannot be combined with --speed.
  --audio-speed <mode>  preserve-pitch (default) or resample. Requires --speed
                        or --fps-mode conform. Encoded audio is automatically
                        retimed to the video speed; --audio-speed=resample is
                        accepted too.
  --crop <WxH+X+Y>      Crop a rectangle before rotate/flip, scale and pad.
   --pad <WxH[:X:Y][:color]>
                         Pad to a larger canvas after scaling; centred by
                         default, with black or #RRGGBB fill.
   --rotate <90|180|270> Rotate by a quarter turn multiple; 90/270 swap axes.
   --flip <h|v>          Mirror horizontally or vertically.
   --trim <start..end>   Keep only this time range (seconds or HH:MM:SS.mmm),
                         applied before speed/FPS and to the audio track too.
   --volume <gain>       Linear gain >=0 or signed dB (e.g. -6dB); samples are
                         clamped to [-1.0, 1.0] after scaling.
   --hwdecode <name>     auto (default), cpu, nvdec (NVDEC + NVENC zero-copy),
                        mediacodec (Surface zero-copy), v4l2, or videotoolbox.
                        Aliases: software -> cpu, cuda/gpu -> nvdec,
                        v4l2m2m -> v4l2, vt -> videotoolbox. Forced hardware
                        decode is a hard error, never a CPU fallback.
                        Temporal-only filters keep NVDEC VRAM zero-copy; pixel
                        filters still require --hwdecode cpu.
  -h, --help            Print this help

Filter order: --trim selects the time range; speed/FPS drops or duplicates
              frames before the spatial chain runs. Spatial filters always run
              crop -> rotate/flip -> scale -> pad; audio runs
              --trim -> speed -> --volume. Dropped frames are never filtered or
              resized; kept frames are scaled once and emitted with their new
              timestamps. NVDEC -> NVENC zero-copy keeps VRAM-only
              drops/duplicates without a host download.
Audio safety: --trim and --volume apply to audio as well. --speed and
              --fps-mode conform retime every kept encoded audio track (source
              and --add-audio) to the video speed. --audio-speed selects
              preserve-pitch (WSOLA, default) or resample (pitch shifts).
              --acodec none drops audio; --acodec copy is rejected because
              copied packets cannot follow a changed timeline. --fps resample
              and 1x speed do not change duration.

Backends: cpu encodes H.264/AV1/VP9/MJPEG/GIF/WebP/APNG/JXL/AVIF/HEIC and
          --vcodec copy; nvenc encodes H.264/HEVC only; mediacodec is an
          Android NDK opt-in (--features mediacodec, API >= 21; hardware encoder
          verification needs API >= 28) that encodes H.264/HEVC/AV1 into
          MP4/MKV/MOV/AVI/TS (WebM for AV1) and fails explicitly on non-Android
          hosts or without a verified hardware encoder, never silently on CPU.
          HEVC has no CPU encoder. VP9/MJPEG/animation formats
          require cpu. v4l2 is not yet implemented; v4l2 and videotoolbox
          fail explicitly, never a silent CPU fallback.
MJPEG: CPU-only, quality-driven (--vbitrate is rejected), and available in
       AVI, MOV and MKV only; every frame is an independent JPEG image.
Decode: --hwdecode auto uses NVDEC for H.264/HEVC/VP9 with --backend nvenc,
        or MediaCodec for H.264/HEVC/VP9/AV1 with --backend mediacodec;
        --hwdecode cpu forces CPU decode; --hwdecode nvdec requires --backend
        nvenc and --hwdecode mediacodec requires --backend mediacodec.
        --hwdecode v4l2 and --hwdecode videotoolbox are not implemented.
        Spatial and temporal filters (--scale/--crop/--trim/--speed/--fps) need
        --hwdecode cpu whenever the selected decoder is MediaCodec Surface
        (auto or forced); this changes the decoder, not the hardware encoder.
Animation encoding (GIF/WebP/APNG/JXL/AVIF/HEIC) runs on CPU only and drops
audio tracks by default.
Container aliases: m4v -> mp4, qt -> mov, m2ts/mts -> ts, png -> apng,
heif/heics/heifs -> heic";

pub(crate) fn print_video_help() {
    println!("{VIDEO_HELP}");
}

fn parse_video_codec(raw: &str) -> Result<RequestedVideoCodec, String> {
    if raw == "copy" {
        return Ok(RequestedVideoCodec::Copy);
    }
    let codec = TargetVideoCodec::from_name(raw).ok_or_else(|| {
        format!(
            "unknown video codec '{raw}' (expected h264, hevc (h265), av1, vp9, mjpeg (mjpg), gif, webp, apng/png, jxl, avif, heic/heif, or copy)"
        )
    })?;
    Ok(RequestedVideoCodec::Encode(codec))
}

/// Parses `fastconv-fx video` arguments without touching the file system.
///
/// # Errors
///
/// Returns a diagnostic for missing positional arguments, duplicate flags, malformed values,
/// unknown codecs/backends, or combinations with no implementation.
// Each flag is parsed and validated in one explicit branch at the CLI boundary;
// splitting it would hide the mapping from the user-facing error messages.
#[allow(clippy::too_many_lines)]
pub(crate) fn parse_video_args(args: &[&str]) -> Result<VideoCommand, String> {
    let mut positional = Vec::new();
    let mut to = None;
    let mut video_codec = None;
    let mut audio_codec = None;
    let mut quality = None;
    let mut vbitrate = None;
    let mut abitrate = None;
    let mut asample_rate = None;
    let mut achannels = None;
    let mut add_audio = None;
    let mut replace_audio = false;
    let mut threads = None;
    let mut backend = None;
    let mut decode_backend = None;
    let mut scale = None;
    let mut algorithm = None;
    let mut crop = None;
    let mut pad = None;
    let mut rotate = None;
    let mut flip = None;
    let mut trim = None;
    let mut volume = None;
    let mut speed = None;
    let mut fps = None;
    let mut fps_mode = None;
    let mut audio_speed_mode = None;
    let mut index = 0_usize;

    while let Some(&arg) = args.get(index) {
        if let Some(next) = consume_spatial_flag(
            arg,
            args,
            index,
            &mut scale,
            &mut algorithm,
            &mut crop,
            &mut pad,
            &mut rotate,
            &mut flip,
        )? {
            index = next;
            continue;
        }
        if let Some(next) = consume_extra_audio_flag(arg, args, index, &mut trim, &mut volume)? {
            index = next;
            continue;
        }
        if let Some(next) =
            consume_temporal_flag(arg, args, index, &mut speed, &mut fps, &mut fps_mode)?
        {
            index = next;
            continue;
        }
        if let Some(next) = consume_audio_speed_flag(arg, args, index, &mut audio_speed_mode)? {
            index = next;
            continue;
        }
        match arg {
            "-h" | "--help" => return Ok(VideoCommand::Help),
            "--to" => {
                if to.is_some() {
                    return Err(duplicate_flag("--to"));
                }
                to = Some(parse_video_target_format(flag_value(args, index, "--to")?)?);
                index += 2;
            }
            "--vcodec" => {
                if video_codec.is_some() {
                    return Err("duplicate flag '--vcodec'".to_owned());
                }
                let raw = flag_value(args, index, "--vcodec")?;
                if raw == "copy" && (quality.is_some() || vbitrate.is_some()) {
                    return Err(
                        "cannot combine --quality or --vbitrate with --vcodec copy".to_owned()
                    );
                }
                video_codec = Some(parse_video_codec(raw)?);
                index += 2;
            }
            "--acodec" => {
                if audio_codec.is_some() {
                    return Err("duplicate flag '--acodec'".to_owned());
                }
                // Parsing and codec/option compatibility are validated once at
                // the probe boundary; the CLI only collects the raw value.
                audio_codec = Some(flag_value(args, index, "--acodec")?.to_owned());
                index += 2;
            }
            "--quality" => {
                if quality.is_some() {
                    return Err("duplicate flag '--quality'".to_owned());
                }
                if vbitrate.is_some() {
                    return Err("cannot combine --quality with --vbitrate".to_owned());
                }
                if video_codec == Some(RequestedVideoCodec::Copy) {
                    return Err("cannot combine --quality with --vcodec copy".to_owned());
                }
                let raw = flag_value(args, index, "--quality")?;
                let parsed = raw
                    .parse::<u8>()
                    .map_err(|err| format!("invalid --quality '{raw}': {err}"))?;
                quality = Some(VideoQuality::new(parsed).map_err(|err| err.to_string())?);
                index += 2;
            }
            "--vbitrate" => {
                if vbitrate.is_some() {
                    return Err("duplicate flag '--vbitrate'".to_owned());
                }
                if quality.is_some() {
                    return Err("cannot combine --quality with --vbitrate".to_owned());
                }
                if video_codec == Some(RequestedVideoCodec::Copy) {
                    return Err("cannot combine --vbitrate with --vcodec copy".to_owned());
                }
                let raw = flag_value(args, index, "--vbitrate")?;
                vbitrate = Some(VideoBitrate::parse(raw).map_err(|err| err.to_string())?);
                index += 2;
            }
            "--abitrate" => {
                if abitrate.is_some() {
                    return Err("duplicate flag '--abitrate'".to_owned());
                }
                let raw = flag_value(args, index, "--abitrate")?;
                abitrate = Some(AudioBitrate::parse(raw).map_err(|err| err.to_string())?);
                index += 2;
            }
            "--asample-rate" => {
                if asample_rate.is_some() {
                    return Err("duplicate flag '--asample-rate'".to_owned());
                }
                let raw = flag_value(args, index, "--asample-rate")?;
                let hz = raw
                    .parse::<u32>()
                    .map_err(|err| format!("invalid --asample-rate '{raw}': {err}"))?;
                asample_rate = Some(AudioSampleRate::new(hz).map_err(|err| err.to_string())?);
                index += 2;
            }
            "--achannels" => {
                if achannels.is_some() {
                    return Err("duplicate flag '--achannels'".to_owned());
                }
                let raw = flag_value(args, index, "--achannels")?;
                let count = raw
                    .parse::<u16>()
                    .map_err(|err| format!("invalid --achannels '{raw}': {err}"))?;
                achannels = Some(AudioChannels::new(count).map_err(|err| err.to_string())?);
                index += 2;
            }
            "--add-audio" => {
                if add_audio.is_some() {
                    return Err(duplicate_flag("--add-audio"));
                }
                let raw = flag_value(args, index, "--add-audio")?;
                if raw.is_empty() {
                    return Err("--add-audio requires a non-empty path".to_owned());
                }
                add_audio = Some(PathBuf::from(raw));
                index += 2;
            }
            "--replace-audio" => {
                if replace_audio {
                    return Err(duplicate_flag("--replace-audio"));
                }
                replace_audio = true;
                index += 1;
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
            "--hwdecode" => {
                if decode_backend.is_some() {
                    return Err("duplicate flag '--hwdecode'".to_owned());
                }
                let raw = flag_value(args, index, "--hwdecode")?;
                decode_backend = Some(HardwareDecodeBackend::from_name(raw).ok_or_else(|| {
                    format!("unknown decode backend '{raw}' (expected auto, cpu, nvdec, mediacodec, v4l2, or videotoolbox)")
                })?);
                index += 2;
            }
            flag if flag.starts_with('-') => {
                if let Some(message) = extra_audio_flag_rejection(flag, "video") {
                    return Err(message);
                }
                if let Some(message) = spatial_flag_rejection(flag, "video") {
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
            "expected `fastconv-fx video <source> <target> [--to <mp4|mkv|webm|mov|avi|ts|gif|webp>] [options]`"
                .to_owned(),
        );
    };
    if replace_audio && add_audio.is_none() {
        return Err("--replace-audio requires --add-audio".to_owned());
    }
    if audio_speed_mode.is_some()
        && speed.is_none()
        && fps_mode != Some(fastconv_domain::FpsMode::Conform)
    {
        return Err("--audio-speed requires --speed or --fps-mode conform".to_owned());
    }
    let audio_speed_mode = audio_speed_mode.unwrap_or_default();

    Ok(VideoCommand::Run(VideoArgs {
        source: PathBuf::from(*source),
        target: PathBuf::from(*target),
        to,
        video_codec,
        audio_codec,
        quality,
        vbitrate,
        abitrate,
        asample_rate,
        achannels,
        add_audio,
        replace_audio,
        threads,
        backend: backend.unwrap_or(HardwareBackend::Cpu),
        decode_backend: decode_backend.unwrap_or(HardwareDecodeBackend::Auto),
        scale: finish_spatial(scale, algorithm, crop, pad, rotate, flip)?,
        temporal: finish_temporal(speed, fps, fps_mode)?,
        audio_speed_mode,
        trim,
        volume,
    }))
}

/// Orchestrates probe → domain → pipeline for a single video file or a video batch.
///
/// # Errors
///
/// Returns a diagnostic if probing, planning, decoding, encoding, or muxing fails. Unsupported
/// codec/container pairs and backend combinations are rejected before any file is written.
#[allow(
    clippy::too_many_lines,
    reason = "probe options, filter wiring and the throughput report share one orchestration path"
)]
pub(crate) fn run_video(args: &VideoArgs) -> Result<(), String> {
    // Reject a forced NVDEC + pixel-filter combination before any hardware is
    // probed, so a host without NVDEC fails with the same deterministic error.
    let base = VideoFilterChain::new(
        None,
        fastconv_domain::ResizeAlgorithm::Lanczos3,
        None,
        args.audio_speed_mode,
    );
    let mut video_chain = args
        .temporal
        .video_chain(args.scale.video_chain(base))
        .map_err(|err| err.to_string())?;
    if let Some(trim) = args.trim {
        video_chain = video_chain.with_trim(trim);
    }
    if let Some(volume) = args.volume {
        video_chain = video_chain.with_volume(volume);
    }
    fastconv_filters::validate_forced_nvdec(args.decode_backend, &video_chain, &args.target)
        .map_err(|err| err.to_string())?;

    let rate_control = match (args.quality, args.vbitrate) {
        (Some(quality), _) => Some(VideoRateControl::Quality(quality)),
        (None, Some(bitrate)) => Some(VideoRateControl::Bitrate(bitrate)),
        (None, None) => None,
    };
    let audio_options = AudioEncodeOptions::new(args.abitrate, args.asample_rate, args.achannels);
    // `--acodec` is parsed once at the probe boundary, together with the
    // codec/option compatibility checks, never in this argument collector.
    let audio_codec = args
        .audio_codec
        .as_deref()
        .map(parse_requested_audio_codec)
        .transpose()
        .map_err(|err| err.to_string())?;
    let mut options = VideoTranscodeOptions::new(rate_control, audio_options);
    if let Some(path) = &args.add_audio {
        let mode = if args.replace_audio {
            ExternalAudioMode::Replace
        } else {
            ExternalAudioMode::Append
        };
        options = options.with_external_audio(path.clone(), mode);
    }
    let plan = prepare_video_transcode_batch_with_options(
        &args.source,
        &args.target,
        args.to,
        args.video_codec,
        audio_codec,
        options,
        args.backend,
        args.decode_backend,
        args.threads,
    )
    .map_err(|err| err.to_string())?;

    fastconv_filters::validate_video_transcode_plan(
        &plan,
        &video_chain,
        &AudioFilterChain::default(),
    )
    .map_err(|err| err.to_string())?;

    // Any audio filter (trim, speed or volume) must run; without one the
    // zero-cost no-op keeps the historical decode/resample/encode path.
    let extra = AudioExtraArgs {
        trim: args.trim,
        volume: args.volume,
    };
    let audio_filter = if args.temporal.is_active() || extra.is_active() {
        Some(AudioExtraFilterAdapter::for_video(
            extra,
            None,
            args.audio_speed_mode,
        ))
    } else {
        None
    };
    let noop_audio_filter = fastconv_pipeline::NoopAudioPcmFilter;
    let temporal_active = args.temporal.is_active() || args.trim.is_some();
    let report = if temporal_active {
        let audio_filter = audio_filter.as_ref().ok_or_else(|| {
            "internal error: active temporal filter has no audio adapter".to_owned()
        })?;
        let (alignment, _max_dim) = video_geometry(&plan);
        let temporal = match args.trim {
            Some(trim) if args.temporal.is_active() => {
                TemporalFilterAdapter::with_trim(args.temporal, trim)
                    .map_err(|err| err.to_string())?
            }
            Some(trim) => TemporalFilterAdapter::trim_only(trim),
            None => TemporalFilterAdapter::new(args.temporal).map_err(|err| err.to_string())?,
        };
        if args.scale.is_active() {
            let filter = ExtraSpatialFilter::dynamic(args.scale, alignment);
            fastconv_pipeline::execute_video_transcode_batch_with_all_filters(
                &plan,
                &filter,
                &temporal,
                audio_filter,
            )
            .map_err(|err| err.to_string())?
        } else {
            let filter = fastconv_pipeline::NoopSpatialFilter;
            fastconv_pipeline::execute_video_transcode_batch_with_all_filters(
                &plan,
                &filter,
                &temporal,
                audio_filter,
            )
            .map_err(|err| err.to_string())?
        }
    } else if args.scale.is_active() {
        let (alignment, _max_dim) = video_geometry(&plan);
        let filter = ExtraSpatialFilter::dynamic(args.scale, alignment);
        match audio_filter.as_ref() {
            Some(active) => fastconv_pipeline::execute_video_transcode_batch_with_all_filters(
                &plan,
                &filter,
                &fastconv_pipeline::NoopTemporalFilter,
                active,
            )
            .map_err(|err| err.to_string())?,
            None => fastconv_pipeline::execute_video_transcode_batch_with_all_filters(
                &plan,
                &filter,
                &fastconv_pipeline::NoopTemporalFilter,
                &noop_audio_filter,
            )
            .map_err(|err| err.to_string())?,
        }
    } else {
        match audio_filter.as_ref() {
            Some(active) => fastconv_pipeline::execute_video_transcode_batch_with_all_filters(
                &plan,
                &fastconv_pipeline::NoopSpatialFilter,
                &fastconv_pipeline::NoopTemporalFilter,
                active,
            )
            .map_err(|err| err.to_string())?,
            None => fastconv_pipeline::execute_video_transcode_batch_with_all_filters(
                &plan,
                &fastconv_pipeline::NoopSpatialFilter,
                &fastconv_pipeline::NoopTemporalFilter,
                &noop_audio_filter,
            )
            .map_err(|err| err.to_string())?,
        }
    };

    let backend_desc = match report.hardware_device() {
        Some(device) => format!("{} on {device}", report.decode_path()),
        None => report.decode_path().to_owned(),
    };
    let first = plan.items().first();
    let mut input_formats: Vec<&str> = plan
        .items()
        .iter()
        .map(|item| item.input_format().extension())
        .collect();
    input_formats.sort_unstable();
    input_formats.dedup();
    let input_format = match input_formats.as_slice() {
        [] => "?".to_owned(),
        [only] => (*only).to_owned(),
        many => format!("mixed({})", many.join(", ")),
    };
    let video_action = first.map_or_else(|| "?".to_owned(), |item| item.video_action().to_string());
    let audio_action = first.map_or_else(|| "?".to_owned(), |item| item.audio_action().to_string());
    // The sizes below are decimal MB, so throughput must use the same unit;
    // the report's megabytes_per_sec() is MiB/s and would overstate the rate.
    let secs = report.duration().as_secs_f64();
    let mb_per_sec = if secs == 0.0 {
        0.0
    } else {
        u64_to_f64(report.total_input_bytes().get()) / 1_000_000.0 / secs
    };

    println!(
        "converted {} video file(s) [{backend_desc} | {input_format} -> {} | video: {video_action} | audio: {audio_action} | {} frame(s) at {:.1} FPS | {} thread(s)]: {:.2} MB -> {:.2} MB in {:.1} ms ({:.2} MB/s)",
        report.files_converted(),
        plan.output_format().extension(),
        report.frames_processed(),
        report.fps(),
        report.worker_threads_used(),
        u64_to_f64(report.total_input_bytes().get()) / 1_000_000.0,
        u64_to_f64(report.total_output_bytes().get()) / 1_000_000.0,
        report.duration().as_secs_f64() * 1_000.0,
        mb_per_sec,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastconv_domain::{FpsMode, GpuBackend, SpeedFactor};

    #[test]
    fn remux_and_video_help_use_uniform_layout() {
        for (text, flags) in [
            (REMUX_HELP, &["--to", "--threads", "-h, --help"][..]),
            (
                VIDEO_HELP,
                &[
                    "--to",
                    "--vcodec",
                    "--acodec",
                    "--quality",
                    "--vbitrate",
                    "--abitrate",
                    "--asample-rate",
                    "--achannels",
                    "--add-audio",
                    "--replace-audio",
                    "--threads",
                    "--backend",
                    "--hwdecode",
                    "-h, --help",
                ][..],
            ),
        ] {
            assert!(text.contains("Arguments:"));
            assert!(text.contains("Options:"));
            assert!(text.contains("Usage:\n  fastconv-fx "));
            assert!(!text.contains("Commands:"));
            for flag in flags {
                assert!(text.contains(flag), "missing {flag} in help");
            }
        }
        assert!(REMUX_HELP.contains("Animation containers"));
        assert!(REMUX_HELP.contains("cannot be remuxed"));
        assert!(REMUX_HELP.contains("use `fastconv-fx video` to encode them"));
        assert!(VIDEO_HELP.contains("default 80"));
        assert!(VIDEO_HELP.contains("software -> cpu"));
        assert!(VIDEO_HELP.contains("cuda/gpu -> nvdec"));
    }

    #[test]
    fn video_help_documents_scale_rejection_on_nvdec_zero_copy() {
        let scale_help = VIDEO_HELP
            .split("\n  --scale-algo <bilinear|bicubic|lanczos3>\n")
            .nth(1)
            .unwrap_or("")
            .split("\n  --hwdecode <name>")
            .next()
            .unwrap_or("");
        for expected in [
            "Pixel filters (--scale) cannot run",
            "--hwdecode nvdec is rejected",
            "--hwdecode auto",
            "--backend",
            "NVDEC for H.264/HEVC/VP9",
            "Pass --hwdecode cpu to use --scale with NVENC",
        ] {
            assert!(
                scale_help.contains(expected),
                "missing '{expected}' in --scale-algo help"
            );
        }
    }

    #[test]
    fn parses_default_and_flagged_args() -> Result<(), String> {
        assert_eq!(parse_remux_args(&["--help"])?, RemuxCommand::Help);
        assert_eq!(
            parse_remux_args(&["in.mp4", "out.mkv"])?,
            RemuxCommand::Run(RemuxArgs {
                source: PathBuf::from("in.mp4"),
                target: PathBuf::from("out.mkv"),
                to: None,
                threads: None,
            })
        );

        let RemuxCommand::Run(flagged) =
            parse_remux_args(&["in_dir", "out_dir", "--to", "mkv", "--threads", "4"])?
        else {
            return Err("expected remux run args".to_owned());
        };
        assert_eq!(flagged.to, Some(VideoContainerFormat::Mkv));
        assert_eq!(flagged.threads, NonZeroUsize::new(4));
        Ok(())
    }

    #[test]
    fn parses_all_remux_containers_and_aliases() -> Result<(), String> {
        for (raw, expected) in [
            ("mp4", VideoContainerFormat::Mp4),
            ("mkv", VideoContainerFormat::Mkv),
            ("webm", VideoContainerFormat::Webm),
            ("mov", VideoContainerFormat::Mov),
            ("avi", VideoContainerFormat::Avi),
            ("ts", VideoContainerFormat::Ts),
            ("m4v", VideoContainerFormat::Mp4),
            ("qt", VideoContainerFormat::Mov),
            ("m2ts", VideoContainerFormat::Ts),
            ("mts", VideoContainerFormat::Ts),
        ] {
            let RemuxCommand::Run(parsed) = parse_remux_args(&["in.mp4", "out.x", "--to", raw])?
            else {
                return Err("expected remux run args".to_owned());
            };
            assert_eq!(parsed.to, Some(expected), "remux --to {raw}");
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_remux_args() {
        assert!(parse_remux_args(&["only-source"]).is_err());
        assert!(parse_remux_args(&["a", "b", "--to", "flv"]).is_err());
        assert!(parse_remux_args(&["a", "b", "--to", "mp4", "--to", "mkv"]).is_err());
        assert!(parse_remux_args(&["a", "b", "--threads", "0"]).is_err());
        assert!(parse_remux_args(&["a", "b", "--unknown"]).is_err());
    }

    #[test]
    fn rejects_explicit_animation_remux_targets_but_accepts_positional_paths() -> Result<(), String>
    {
        assert!(parse_remux_args(&["clip.mp4", "out.gif", "--to", "gif"]).is_err());
        assert!(parse_remux_args(&["clip.mp4", "out.webp", "--to", "webp"]).is_err());
        let RemuxCommand::Run(gif_target) = parse_remux_args(&["clip.mp4", "out.gif"])? else {
            return Err("expected remux run args".to_owned());
        };
        assert_eq!(gif_target.target, PathBuf::from("out.gif"));
        // A directory target merely named `archive.gif` is valid when `--to`
        // selects a remuxable container; rejection happens after resolution.
        let RemuxCommand::Run(dir_target) =
            parse_remux_args(&["clips", "archive.gif", "--to", "mkv"])?
        else {
            return Err("expected remux run args".to_owned());
        };
        assert_eq!(dir_target.to, Some(VideoContainerFormat::Mkv));
        Ok(())
    }

    #[test]
    fn parses_video_help_and_defaults() -> Result<(), String> {
        assert_eq!(parse_video_args(&["-h"])?, VideoCommand::Help);
        assert_eq!(parse_video_args(&["--help"])?, VideoCommand::Help);
        assert_eq!(
            parse_video_args(&["in.mp4", "out.webm"])?,
            VideoCommand::Run(VideoArgs {
                source: PathBuf::from("in.mp4"),
                target: PathBuf::from("out.webm"),
                to: None,
                video_codec: None,
                audio_codec: None,
                quality: None,
                vbitrate: None,
                abitrate: None,
                asample_rate: None,
                achannels: None,
                add_audio: None,
                replace_audio: false,
                threads: None,
                backend: HardwareBackend::Cpu,
                decode_backend: HardwareDecodeBackend::Auto,
                scale: crate::spatial_filter::SpatialArgs::default(),
                temporal: TemporalArgs::default(),
                audio_speed_mode: AudioSpeedMode::PreservePitch,
                trim: None,
                volume: None,
            })
        );
        Ok(())
    }

    #[test]
    fn parses_all_video_flags() -> Result<(), String> {
        let VideoCommand::Run(flagged) = parse_video_args(&[
            "in.mp4",
            "out.webm",
            "--to",
            "webm",
            "--vcodec",
            "av1",
            "--acodec",
            "opus",
            "--quality",
            "75",
            "--threads",
            "4",
            "--backend",
            "nvenc",
        ])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(flagged.source, PathBuf::from("in.mp4"));
        assert_eq!(flagged.target, PathBuf::from("out.webm"));
        assert_eq!(flagged.to, Some(VideoContainerFormat::Webm));
        assert_eq!(
            flagged.video_codec,
            Some(RequestedVideoCodec::Encode(TargetVideoCodec::Av1))
        );
        assert_eq!(flagged.audio_codec, Some("opus".to_owned()));
        assert_eq!(flagged.quality, VideoQuality::new(75).ok());
        assert_eq!(flagged.threads, NonZeroUsize::new(4));
        assert_eq!(flagged.backend, HardwareBackend::Gpu(GpuBackend::Nvenc));
        assert_eq!(flagged.decode_backend, HardwareDecodeBackend::Auto);
        Ok(())
    }

    #[test]
    fn parses_hwdecode_values_and_rejects_invalid_input() -> Result<(), String> {
        for raw in [
            "auto",
            "cpu",
            "nvdec",
            "NVDEC",
            "cuda",
            "mediacodec",
            "v4l2",
            "v4l2m2m",
            "videotoolbox",
            "vt",
        ] {
            let VideoCommand::Run(flagged) =
                parse_video_args(&["in.mp4", "out.mp4", "--hwdecode", raw])?
            else {
                return Err("expected video run args".to_owned());
            };
            let expected = HardwareDecodeBackend::from_name(raw)
                .ok_or_else(|| format!("test case {raw} must parse"))?;
            assert_eq!(flagged.decode_backend, expected, "--hwdecode {raw}");
        }
        assert!(parse_video_args(&["in.mp4", "out.mp4", "--hwdecode", "magic"]).is_err());
        assert!(
            parse_video_args(&[
                "in.mp4",
                "out.mp4",
                "--hwdecode",
                "cpu",
                "--hwdecode",
                "nvdec"
            ])
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn parses_all_video_formats_and_aliases() -> Result<(), String> {
        for (raw, expected) in [
            ("mp4", VideoContainerFormat::Mp4),
            ("mkv", VideoContainerFormat::Mkv),
            ("webm", VideoContainerFormat::Webm),
            ("mov", VideoContainerFormat::Mov),
            ("avi", VideoContainerFormat::Avi),
            ("ts", VideoContainerFormat::Ts),
            ("m4v", VideoContainerFormat::Mp4),
            ("qt", VideoContainerFormat::Mov),
            ("m2ts", VideoContainerFormat::Ts),
            ("mts", VideoContainerFormat::Ts),
            ("gif", VideoContainerFormat::Gif),
            ("webp", VideoContainerFormat::Webp),
            ("apng", VideoContainerFormat::Apng),
            ("png", VideoContainerFormat::Apng),
            ("jxl", VideoContainerFormat::Jxl),
            ("avif", VideoContainerFormat::Avif),
            ("heic", VideoContainerFormat::Heic),
            ("heif", VideoContainerFormat::Heic),
            ("heics", VideoContainerFormat::Heic),
            ("heifs", VideoContainerFormat::Heic),
            ("WEBM", VideoContainerFormat::Webm),
            ("GIF", VideoContainerFormat::Gif),
            ("WEBP", VideoContainerFormat::Webp),
        ] {
            let VideoCommand::Run(parsed) = parse_video_args(&["in.mp4", "out.x", "--to", raw])?
            else {
                return Err("expected video run args".to_owned());
            };
            assert_eq!(parsed.to, Some(expected), "video --to {raw}");
        }
        Ok(())
    }

    #[test]
    fn parses_all_video_codec_names_and_copy() -> Result<(), String> {
        for (raw, expected) in [
            ("h264", TargetVideoCodec::H264),
            ("hevc", TargetVideoCodec::Hevc),
            ("h265", TargetVideoCodec::Hevc),
            ("av1", TargetVideoCodec::Av1),
            ("vp9", TargetVideoCodec::Vp9),
            ("mjpeg", TargetVideoCodec::Mjpeg),
            ("MJPG", TargetVideoCodec::Mjpeg),
            ("gif", TargetVideoCodec::Gif),
            ("webp", TargetVideoCodec::Webp),
            ("apng", TargetVideoCodec::Apng),
            ("png", TargetVideoCodec::Apng),
            ("jxl", TargetVideoCodec::Jxl),
            ("avif", TargetVideoCodec::Avif),
            ("heic", TargetVideoCodec::Heic),
            ("heif", TargetVideoCodec::Heic),
        ] {
            let VideoCommand::Run(parsed) =
                parse_video_args(&["in.mp4", "out.x", "--vcodec", raw])?
            else {
                return Err("expected video run args".to_owned());
            };
            assert_eq!(
                parsed.video_codec,
                Some(RequestedVideoCodec::Encode(expected)),
                "video --vcodec {raw}"
            );
        }
        let VideoCommand::Run(copied) = parse_video_args(&["in.mp4", "out.x", "--vcodec", "copy"])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(copied.video_codec, Some(RequestedVideoCodec::Copy));

        // The CLI collects raw values; codec meaning is resolved by probe.
        for raw in [
            "aac", "opus", "mp3", "vorbis", "flac", "pcm", "copy", "none",
        ] {
            let VideoCommand::Run(parsed) =
                parse_video_args(&["in.mp4", "out.x", "--acodec", raw])?
            else {
                return Err("expected video run args".to_owned());
            };
            assert_eq!(
                parsed.audio_codec,
                Some(raw.to_owned()),
                "video --acodec {raw}"
            );
        }
        Ok(())
    }

    #[test]
    fn parses_all_video_backends() -> Result<(), String> {
        for (raw, expected) in [
            ("cpu", HardwareBackend::Cpu),
            ("nvenc", HardwareBackend::Gpu(GpuBackend::Nvenc)),
            ("vaapi", HardwareBackend::Gpu(GpuBackend::Vaapi)),
            ("qsv", HardwareBackend::Gpu(GpuBackend::Qsv)),
            ("amf", HardwareBackend::Gpu(GpuBackend::Amf)),
            (
                "videotoolbox",
                HardwareBackend::Gpu(GpuBackend::VideoToolbox),
            ),
            ("vulkan", HardwareBackend::Gpu(GpuBackend::Vulkan)),
            ("mediacodec", HardwareBackend::Gpu(GpuBackend::MediaCodec)),
            ("v4l2", HardwareBackend::Gpu(GpuBackend::V4l2)),
        ] {
            let VideoCommand::Run(parsed) =
                parse_video_args(&["in.mp4", "out.x", "--backend", raw])?
            else {
                return Err("expected video run args".to_owned());
            };
            assert_eq!(parsed.backend, expected, "video --backend {raw}");
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_video_args() {
        assert!(parse_video_args(&[]).is_err());
        assert!(parse_video_args(&["only-source"]).is_err());
        assert!(parse_video_args(&["a", "b", "c"]).is_err());
        assert!(parse_video_args(&["a", "b", "--to", "flv"]).is_err());
        assert!(parse_video_args(&["a", "b", "--vcodec", "vp8"]).is_err());
        // Codec-name validity is checked by probe, not by the CLI collector.
        assert!(parse_video_args(&["a", "b", "--acodec", "flac"]).is_ok());
        assert!(parse_video_args(&["a", "b", "--acodec", "pcm"]).is_ok());
        assert!(parse_video_args(&["a", "b", "--backend", "magic"]).is_err());
        assert!(parse_video_args(&["a", "b", "--quality", "101"]).is_err());
        assert!(parse_video_args(&["a", "b", "--quality", "abc"]).is_err());
        assert!(parse_video_args(&["a", "b", "--quality", "-1"]).is_err());
        assert!(parse_video_args(&["a", "b", "--threads", "0"]).is_err());
        assert!(parse_video_args(&["a", "b", "--threads", "many"]).is_err());
        assert!(parse_video_args(&["a", "b", "--unknown"]).is_err());
    }

    #[test]
    fn rejects_duplicate_video_flags() {
        for flag in [
            "--to",
            "--vcodec",
            "--acodec",
            "--quality",
            "--threads",
            "--backend",
        ] {
            let duplicated = match flag {
                "--to" => vec!["a", "b", "--to", "mp4", "--to", "mkv"],
                "--vcodec" => vec!["a", "b", "--vcodec", "h264", "--vcodec", "av1"],
                "--acodec" => vec!["a", "b", "--acodec", "aac", "--acodec", "opus"],
                "--quality" => vec!["a", "b", "--quality", "50", "--quality", "60"],
                "--threads" => vec!["a", "b", "--threads", "2", "--threads", "4"],
                _ => vec!["a", "b", "--backend", "cpu", "--backend", "nvenc"],
            };
            assert!(parse_video_args(&duplicated).is_err(), "duplicate {flag}");
        }
    }

    #[test]
    fn rejects_quality_with_video_copy() {
        assert!(parse_video_args(&["a", "b", "--vcodec", "copy", "--quality", "50"]).is_err());
        assert!(parse_video_args(&["a", "b", "--quality", "50", "--vcodec", "copy"]).is_err());
    }

    #[test]
    fn rejects_missing_video_flag_values() {
        for flag in [
            "--to",
            "--vcodec",
            "--acodec",
            "--quality",
            "--threads",
            "--backend",
        ] {
            assert!(
                parse_video_args(&["a", "b", flag]).is_err(),
                "missing {flag}"
            );
        }
    }

    #[test]
    fn parses_animation_and_dropped_audio_flags() -> Result<(), String> {
        for (to, container, vcodec) in [
            ("gif", VideoContainerFormat::Gif, TargetVideoCodec::Gif),
            ("webp", VideoContainerFormat::Webp, TargetVideoCodec::Webp),
            ("apng", VideoContainerFormat::Apng, TargetVideoCodec::Apng),
            ("png", VideoContainerFormat::Apng, TargetVideoCodec::Apng),
            ("jxl", VideoContainerFormat::Jxl, TargetVideoCodec::Jxl),
            ("avif", VideoContainerFormat::Avif, TargetVideoCodec::Avif),
            ("heic", VideoContainerFormat::Heic, TargetVideoCodec::Heic),
            ("heif", VideoContainerFormat::Heic, TargetVideoCodec::Heic),
        ] {
            let VideoCommand::Run(parsed) = parse_video_args(&[
                "in.mp4",
                "out.x",
                "--to",
                to,
                "--vcodec",
                to,
                "--acodec",
                "none",
                "--backend",
                "cpu",
            ])?
            else {
                return Err("expected video run args".to_owned());
            };
            assert_eq!(parsed.to, Some(container), "video --to {to}");
            assert_eq!(
                parsed.video_codec,
                Some(RequestedVideoCodec::Encode(vcodec)),
                "video --vcodec {to}"
            );
            assert_eq!(parsed.audio_codec, Some("none".to_owned()));
        }
        Ok(())
    }

    #[test]
    fn accepts_acodec_copy_with_vcodec_copy() -> Result<(), String> {
        let VideoCommand::Run(parsed) =
            parse_video_args(&["in.mp4", "out.mkv", "--vcodec", "copy", "--acodec", "copy"])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(parsed.video_codec, Some(RequestedVideoCodec::Copy));
        assert_eq!(parsed.audio_codec, Some("copy".to_owned()));
        assert_eq!(parsed.quality, None);
        Ok(())
    }

    #[test]
    fn parses_rate_control_and_audio_encoding_flags() -> Result<(), String> {
        let VideoCommand::Run(flagged) = parse_video_args(&[
            "in.mp4",
            "out.mp4",
            "--vbitrate",
            "2M",
            "--abitrate",
            "192k",
            "--asample-rate",
            "48000",
            "--achannels",
            "1",
        ])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(flagged.vbitrate.map(VideoBitrate::bps), Some(2_000_000));
        assert_eq!(flagged.abitrate.map(AudioBitrate::bps), Some(192_000));
        assert_eq!(flagged.asample_rate.map(AudioSampleRate::hz), Some(48_000));
        assert_eq!(flagged.achannels.map(AudioChannels::count), Some(1));
        assert_eq!(flagged.quality, None);
        Ok(())
    }

    #[test]
    fn rejects_conflicting_rate_control_and_audio_flags() {
        assert!(parse_video_args(&["a", "b", "--quality", "70", "--vbitrate", "1M"]).is_err());
        assert!(parse_video_args(&["a", "b", "--vbitrate", "1M", "--quality", "70"]).is_err());
        assert!(parse_video_args(&["a", "b", "--vcodec", "copy", "--vbitrate", "1M"]).is_err());
        assert!(parse_video_args(&["a", "b", "--vbitrate", "1M", "--vcodec", "copy"]).is_err());

        // Compatibility between --acodec and rate/format flags is decided by
        // the probe boundary, so the CLI must accept the combination here.
        for flag in ["--abitrate", "--asample-rate", "--achannels"] {
            let value = match flag {
                "--abitrate" => "128k",
                "--asample-rate" => "48000",
                _ => "2",
            };
            for codec in ["copy", "none", "flac", "pcm"] {
                assert!(
                    parse_video_args(&["a", "b", "--acodec", codec, flag, value]).is_ok(),
                    "{flag} with --acodec {codec}"
                );
            }
        }
    }

    #[test]
    fn parses_add_audio_and_replace_audio_flags() -> Result<(), String> {
        let VideoCommand::Run(append) =
            parse_video_args(&["in.mp4", "out.mp4", "--add-audio", "song.wav"])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(append.add_audio, Some(PathBuf::from("song.wav")));
        assert!(!append.replace_audio);

        let VideoCommand::Run(replace) = parse_video_args(&[
            "in.mp4",
            "out.mp4",
            "--add-audio",
            "song.wav",
            "--replace-audio",
            "--acodec",
            "opus",
        ])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(replace.add_audio, Some(PathBuf::from("song.wav")));
        assert!(replace.replace_audio);
        assert_eq!(replace.audio_codec.as_deref(), Some("opus"));
        Ok(())
    }

    #[test]
    fn rejects_invalid_external_audio_flags() {
        for args in [
            vec!["in.mp4", "out.mp4", "--replace-audio"],
            vec![
                "in.mp4",
                "out.mp4",
                "--add-audio",
                "a.wav",
                "--add-audio",
                "b.wav",
            ],
            vec!["in.mp4", "out.mp4", "--add-audio"],
            vec!["in.mp4", "out.mp4", "--add-audio", ""],
            vec![
                "in.mp4",
                "out.mp4",
                "--replace-audio",
                "--add-audio",
                "a.wav",
                "--replace-audio",
            ],
        ] {
            assert!(parse_video_args(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn parses_video_scale_flags_in_both_syntaxes() -> Result<(), String> {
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
                vec!["in.mp4", "out.mp4", "--scale", form],
                vec!["in.mp4", "out.mp4", &format!("--scale={form}")],
            ] {
                let VideoCommand::Run(parsed) = parse_video_args(&args)? else {
                    return Err("expected video run args".to_owned());
                };
                assert_eq!(parsed.scale.scale, Some(expected), "{form}");
            }
        }
        for (raw, expected) in [
            ("bilinear", fastconv_domain::ResizeAlgorithm::Bilinear),
            ("bicubic", fastconv_domain::ResizeAlgorithm::Bicubic),
            ("lanczos3", fastconv_domain::ResizeAlgorithm::Lanczos3),
        ] {
            for args in [
                vec!["in.mp4", "out.mp4", "--scale", "16x12", "--scale-algo", raw],
                vec![
                    "in.mp4",
                    "out.mp4",
                    "--scale=16x12",
                    &format!("--scale-algo={raw}"),
                ],
            ] {
                let VideoCommand::Run(parsed) = parse_video_args(&args)? else {
                    return Err("expected video run args".to_owned());
                };
                assert_eq!(parsed.scale.algorithm, expected, "--scale-algo {raw}");
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_video_scale_flags() {
        for args in [
            &["in.mp4", "out.mp4", "--scale-algo", "bicubic"][..],
            &["in.mp4", "out.mp4", "--scale", "0x0"][..],
            &["in.mp4", "out.mp4", "--scale=16x12", "--scale", "8x8"][..],
            &[
                "in.mp4",
                "out.mp4",
                "--scale",
                "16x12",
                "--scale-algo",
                "nearest",
            ][..],
            &[
                "in.mp4",
                "out.mp4",
                "--scale",
                "16x12",
                "--scale-algo",
                "bicubic",
                "--scale-algo",
                "lanczos3",
            ][..],
        ] {
            assert!(parse_video_args(args).is_err(), "must reject {args:?}");
        }
    }

    #[test]
    fn rejects_scale_flags_on_remux_with_actionable_message() {
        for args in [
            vec!["in.mp4", "out.mkv", "--scale", "16x12"],
            vec!["in.mp4", "out.mkv", "--scale=16x12"],
            vec!["in.mp4", "out.mkv", "--scale-algo", "bicubic"],
            vec!["in.mp4", "out.mkv", "--scale-algo=bicubic"],
        ] {
            let message = parse_remux_args(&args).err().unwrap_or_default();
            assert!(message.contains("--scale"), "{message}");
            assert!(message.contains("remux"), "{message}");
        }
    }

    fn nz(value: u32) -> std::num::NonZeroU32 {
        std::num::NonZeroU32::new(value).unwrap_or(std::num::NonZeroU32::MIN)
    }

    #[test]
    fn rejects_invalid_rate_control_and_audio_values() {
        for args in [
            vec!["a", "b", "--vbitrate", "0"],
            vec!["a", "b", "--vbitrate", "abc"],
            vec!["a", "b", "--vbitrate", "1G"],
            vec!["a", "b", "--abitrate", "0"],
            vec!["a", "b", "--asample-rate", "0"],
            vec!["a", "b", "--asample-rate", "abc"],
            vec!["a", "b", "--achannels", "0"],
            vec!["a", "b", "--achannels", "abc"],
            vec!["a", "b", "--vbitrate", "1M", "--vbitrate", "2M"],
            vec!["a", "b", "--abitrate", "128k", "--abitrate", "192k"],
            vec![
                "a",
                "b",
                "--asample-rate",
                "48000",
                "--asample-rate",
                "44100",
            ],
            vec!["a", "b", "--achannels", "1", "--achannels", "2"],
        ] {
            assert!(parse_video_args(&args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn parses_audio_speed_flags_in_both_syntaxes() -> Result<(), String> {
        let VideoCommand::Run(parsed) = parse_video_args(&[
            "in.mp4",
            "out.mp4",
            "--speed",
            "2",
            "--audio-speed",
            "resample",
        ])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(parsed.audio_speed_mode, AudioSpeedMode::Resample);
        let VideoCommand::Run(parsed) = parse_video_args(&[
            "in.mp4",
            "out.mp4",
            "--fps",
            "60",
            "--fps-mode=conform",
            "--audio-speed=preserve-pitch",
        ])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(parsed.audio_speed_mode, AudioSpeedMode::PreservePitch);
        assert!(parse_video_args(&["in.mp4", "out.mp4", "--audio-speed", "resample"]).is_err());
        assert!(
            parse_video_args(&[
                "in.mp4",
                "out.mp4",
                "--speed",
                "2",
                "--audio-speed",
                "resample",
                "--audio-speed",
                "preserve-pitch"
            ])
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn parses_temporal_flags_in_both_syntaxes() -> Result<(), String> {
        let VideoCommand::Run(parsed) = parse_video_args(&[
            "in.mp4",
            "out.mp4",
            "--speed",
            "2x",
            "--fps",
            "30000/1001",
            "--fps-mode",
            "resample",
        ])?
        else {
            return Err("expected video run args".to_owned());
        };
        assert_eq!(parsed.temporal.speed.map(SpeedFactor::get), Some(2.0));
        assert_eq!(
            parsed
                .temporal
                .fps
                .map(fastconv_domain::filters::TargetFps::get),
            Some(30_000.0 / 1_001.0)
        );
        assert_eq!(parsed.temporal.mode, FpsMode::Resample);

        for args in [
            vec!["in.mp4", "out.mp4", "--speed=0.5", "--fps=60"],
            vec![
                "in.mp4",
                "out.mp4",
                "--speed=0.5",
                "--fps=60",
                "--fps-mode=resample",
            ],
        ] {
            let VideoCommand::Run(parsed) = parse_video_args(&args)? else {
                return Err("expected video run args".to_owned());
            };
            assert_eq!(parsed.temporal.speed.map(SpeedFactor::get), Some(0.5));
            assert_eq!(
                parsed
                    .temporal
                    .fps
                    .map(fastconv_domain::filters::TargetFps::get),
                Some(60.0)
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_temporal_flag_combinations() {
        for args in [
            vec!["a", "b", "--fps-mode", "conform"],
            vec!["a", "b", "--fps-mode=conform"],
            vec![
                "a",
                "b",
                "--fps",
                "30",
                "--fps-mode",
                "conform",
                "--speed",
                "2",
            ],
            vec!["a", "b", "--speed", "2", "--speed", "3"],
            vec!["a", "b", "--fps", "30", "--fps", "60"],
            vec!["a", "b", "--fps-mode", "resample", "--fps-mode", "conform"],
            vec!["a", "b", "--fps"],
            vec!["a", "b", "--speed"],
            vec!["a", "b", "--speed", "100"],
            vec!["a", "b", "--fps", "0"],
            vec!["a", "b", "--fps-mode", "magic"],
        ] {
            assert!(parse_video_args(&args).is_err(), "must reject {args:?}");
        }
    }

    #[test]
    fn rejects_temporal_flags_on_remux_with_actionable_message() {
        for args in [
            vec!["in.mp4", "out.mkv", "--speed", "2"],
            vec!["in.mp4", "out.mkv", "--fps=30"],
            vec!["in.mp4", "out.mkv", "--fps-mode", "conform"],
        ] {
            let message = parse_remux_args(&args).err().unwrap_or_default();
            assert!(message.contains("fastconv-fx video"), "{message}");
        }
    }
}
