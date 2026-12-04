use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_fastconv");

fn run(args: &[&str]) -> Result<Output, String> {
    Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv: {err}"))
}

fn stdout(args: &[&str]) -> Result<String, String> {
    let output = run(args)?;
    if !output.status.success() {
        return Err(format!(
            "fastconv {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    String::from_utf8(output.stdout).map_err(|err| format!("stdout is not UTF-8: {err}"))
}

fn failure(args: &[&str]) -> Result<String, String> {
    let output = run(args)?;
    if output.status.success() {
        return Err(format!(
            "fastconv {} unexpectedly succeeded",
            args.join(" ")
        ));
    }
    String::from_utf8(output.stderr).map_err(|err| format!("stderr is not UTF-8: {err}"))
}

#[test]
fn global_help_is_available_through_all_entry_points() -> Result<(), String> {
    let baseline = stdout(&["--help"])?;
    let variants: [&[&str]; 5] = [
        &[],
        &["-h"],
        &["help"],
        &["help", "-h"],
        &["help", "--help"],
    ];
    for args in variants {
        assert_eq!(stdout(args)?, baseline, "help differs for {args:?}");
    }
    for needle in [
        "Commands:",
        "probe ",
        "convert ",
        "image ",
        "frames ",
        "stack ",
        "audio ",
        "remux ",
        "video ",
        "help ",
        "-h, --help",
        "-V, --version",
        "--hwdecode <auto|cpu|nvdec|mediacodec|v4l2|videotoolbox>",
        "--add-audio <path>",
        "--replace-audio",
        "[--fps <N> | --every <N>]",
        "[--start <N>] [--end <N>]",
        "--compression-level <fast|balanced|best>",
        "--tiff-compression <deflate|lzw|packbits|none>",
        "--chroma <420|444>",
        "--bit-depth <8|16|24|32|f32>",
        "--track <N>",
        "fastconv <command> --help",
        "fastconv help <command>",
        "--to <gif|webp|apng|png|jxl|avif|heic|heif|mp4|mkv|webm|mov|avi|ts>",
        "--vcodec <h264|hevc|av1|vp9|mjpeg|gif|webp|apng|png|jxl|avif|heic|heif>",
    ] {
        assert!(baseline.contains(needle), "global help missing '{needle}'");
    }
    Ok(())
}

#[test]
fn version_flag_reports_version() -> Result<(), String> {
    let expected = format!("fastconv {}", env!("CARGO_PKG_VERSION"));
    for args in [&["-V"][..], &["--version"][..]] {
        assert_eq!(stdout(args)?.trim(), expected);
    }
    Ok(())
}

#[test]
fn every_subcommand_has_dedicated_help() -> Result<(), String> {
    let global = stdout(&["--help"])?;
    for command in [
        "probe", "convert", "image", "frames", "stack", "audio", "remux", "video",
    ] {
        let by_flag = stdout(&[command, "--help"])?;
        assert_eq!(stdout(&[command, "-h"])?, by_flag, "{command} -h differs");
        assert_eq!(
            stdout(&["help", command])?,
            by_flag,
            "help {command} differs"
        );
        assert!(
            by_flag.contains("Usage:\n  fastconv"),
            "{command} lacks usage"
        );
        assert!(
            !by_flag.contains("Commands:\n"),
            "{command} fell back to global help"
        );
        assert_ne!(by_flag, global, "{command} printed global help");
    }
    Ok(())
}

#[test]
fn probe_help_documents_detected_hardware() -> Result<(), String> {
    let text = stdout(&["probe", "--help"])?;
    for needle in [
        "model",
        "architecture",
        "physical cores",
        "logical threads",
        "SIMD",
        "memory",
        "gpu adapter",
        "nvenc",
        "vaapi",
        "qsv",
        "amf",
        "videotoolbox",
        "vulkan",
        "mediacodec",
        "v4l2",
        "-h, --help",
    ] {
        assert!(text.contains(needle), "probe help missing '{needle}'");
    }
    Ok(())
}

#[test]
fn convert_help_documents_smart_dispatch() -> Result<(), String> {
    let text = stdout(&["convert", "--help"])?;
    for needle in [
        "<sources...> <target>",
        "image",
        "audio",
        "video",
        "frames",
        "stack",
        "remux",
        "--flag=value",
        "resolved subcommand",
        "no silent fallback",
        "Backwards compatibility",
        "-h, --help",
    ] {
        assert!(text.contains(needle), "convert help missing '{needle}'");
    }
    assert!(
        !text.contains("Commands:\n"),
        "convert help fell back to global help"
    );
    Ok(())
}

#[test]
fn image_help_documents_accepted_flags_and_rules() -> Result<(), String> {
    let text = stdout(&["image", "--help"])?;
    for needle in [
        "fastconv image <source> <target>",
        "[--compression-level <fast|balanced|best>]",
        "[--tiff-compression <deflate|lzw|packbits|none>]",
        "[--chroma <420|444>]",
        "<source>",
        "<target>",
        "--to <format>",
        "--quality <0..=100>",
        "--lossless",
        "--threads <N>",
        "--backend <name>",
        "-h, --help",
        "webp",
        "heic",
        "jpeg",
        "png",
        "bmp",
        "qoi",
        "tiff",
        "jxl",
        "avif",
        "gif",
        "ico",
        "pnm",
        "default 80",
        "mutually exclusive",
        "jpg -> jpeg",
        "tif -> tiff",
        "heif -> heic",
        "ppm/pgm/pbm/pam -> pnm",
        "png, jpeg, webp, bmp, qoi, tiff, jxl, avif, heic, gif, ico, pnm",
        "256-color",
        "HEIC",
        "pure Rust HEVC-Intra encoder",
        "GPU-accelerated HEIC only",
        "no silent CPU fallback",
        "directory batches default to webp",
        "vaapi",
        "qsv",
        "amf",
        "videotoolbox",
        "vulkan",
        "default: fast for png/tiff/jxl/avif",
        "balanced for webp",
        "Supported only for .tiff on the cpu backend",
        "Rejected: bmp, qoi, ico, pnm, jpeg, gif, heic",
        "with lzw/packbits/none",
        "jpeg and avif on the cpu backend",
        "bmp, qoi, tiff, jxl, gif, ico, pnm and heic",
    ] {
        assert!(text.contains(needle), "image help missing '{needle}'");
    }
    assert!(
        !text.contains("required for directory batches"),
        "image --to is optional for directory batches (defaults to webp)"
    );
    assert!(
        !text.contains("CPU has no native HEIC encoder"),
        "image help must not claim the CPU backend lacks a HEIC encoder"
    );
    Ok(())
}

#[test]
fn frames_help_documents_selection_and_backend_rules() -> Result<(), String> {
    let text = stdout(&["frames", "--help"])?;
    for needle in [
        "fastconv frames <source> <output-dir>",
        "[--to <format>]",
        "[--quality <0..=100> | --lossless]",
        "[--fps <N> | --every <N>]",
        "[--start <N>] [--end <N>]",
        "[--threads <N>] [--backend <auto|cpu>]",
        "--to <format>",
        "--quality <0..=100>",
        "--lossless",
        "--fps <N>",
        "--every <N>",
        "--start <N>",
        "--end <N>",
        "--threads <N>",
        "--backend <auto|cpu>",
        "-h, --help",
        "frame_000001",
        "animated GIF/WebP/APNG/JXL/AVIF/HEIC",
        "heic/heif",
        "default: png",
        "mutually exclusive",
        "no silent CPU fallback",
        "nvenc",
        "vaapi",
        "qsv",
        "amf",
        "videotoolbox",
        "vulkan",
    ] {
        assert!(text.contains(needle), "frames help missing '{needle}'");
    }
    Ok(())
}

#[test]
fn stack_help_documents_flags_and_backend_rules() -> Result<(), String> {
    let text = stdout(&["stack", "--help"])?;
    for needle in [
        "fastconv stack <image-dir | img1 img2 ...> <target>",
        "[--fps <N>] [--to <gif|webp|apng|png|jxl|avif|heic|heif|mp4|mkv|webm|mov|avi|ts>]",
        "[--vcodec <h264|hevc|av1|vp9|mjpeg|gif|webp|apng|png|jxl|avif|heic|heif>]",
        "[--quality <0..=100> | --vbitrate <rate>]",
        "[--loop <infinite|N>] [--threads <N>]",
        "--fps <N>",
        "--to <format>",
        "--vcodec <codec>",
        "--vbitrate <rate>",
        "--quality <0..=100>",
        "--loop <infinite|N>",
        "--threads <N>",
        "--backend <auto|cpu|nvenc>",
        "-h, --help",
        "frame_2 before frame_10",
        "duplicate paths are kept",
        "default 15",
        "1e-6..=1_000_000",
        "default 80",
        "1..=65535",
        "no silent CPU fallback",
        "gif, webp, apng/png, jxl, avif,",
        "heic/heif, mp4, mkv, webm, mov, avi and ts",
        "copy",
        "nvenc",
        "vulkan",
    ] {
        assert!(text.contains(needle), "stack help missing '{needle}'");
    }
    Ok(())
}

#[test]
fn audio_help_documents_all_encoding_flags_and_rules() -> Result<(), String> {
    let text = stdout(&["audio", "--help"])?;
    for needle in [
        "fastconv audio <source> <target> [--to <format>] [--codec <codec>]",
        "[--bitrate <rate> | --quality <0..=100>] [--sample-rate <hz>]",
        "[--channels <1..=8>] [--bit-depth <8|16|24|32|f32>]",
        "[--threads <N>] [--backend <name>]",
        "<source>",
        "<target>",
        "--to <format>",
        "--codec <codec>",
        "ogg -> vorbis",
        "m4a -> aac",
        "Ogg FLAC",
        "--bitrate <rate>",
        "--quality <0..=100>",
        "--sample-rate <hz>",
        "--channels <1..=8>",
        "--bit-depth <8|16|24|32|f32>",
        "--track <N>",
        "mp4, mov, mkv, webm, avi, ts",
        "--threads <N>",
        "--backend <name>",
        "-h, --help",
        "flac",
        "wav",
        "opus",
        "ogg",
        "mp3",
        "aac",
        "m4a",
        "alac",
        "aiff",
        "wave -> wav",
        "oga -> ogg",
        "aif/aifc -> aiff",
        "Lossless outputs: wav, flac",
        "ALAC writes an M4A container",
        ".m4a",
        ".alac",
        "CPU only",
        "no silent CPU fallback",
        "directory batches default to flac",
        "mutually exclusive with --bitrate",
        "use --bitrate",
        "Opus accepts only 48000",
        "excluding 4",
        "nvenc",
        "vaapi",
        "qsv",
        "amf",
        "videotoolbox",
        "vulkan",
    ] {
        assert!(text.contains(needle), "audio help missing '{needle}'");
    }
    assert!(
        !text.contains("--lossless"),
        "audio help must not claim --lossless"
    );
    assert!(
        !text.contains("required for directory batches"),
        "audio --to is optional for directory batches (defaults to flac)"
    );
    Ok(())
}

#[test]
fn remux_and_video_help_cover_their_constraints() -> Result<(), String> {
    let remux = stdout(&["remux", "--help"])?;
    for needle in [
        "--to <mp4|mkv|webm|mov|avi|ts>",
        "--threads <N>",
        "-h, --help",
        "mp4 (m4v)",
        "qt",
        "m2ts",
        "Animation containers (GIF, WebP, APNG, JXL, AVIF, HEIC) cannot be remuxed",
        "fastconv video",
    ] {
        assert!(remux.contains(needle), "remux help missing '{needle}'");
    }

    let video = stdout(&["video", "--help"])?;
    for needle in [
        "--hwdecode <auto|cpu|nvdec|mediacodec|v4l2|videotoolbox>",
        "--add-audio <path>",
        "--replace-audio",
        "--vcodec",
        "--acodec",
        "--quality <0..=100>",
        "--vbitrate <rate>",
        "--abitrate <rate>",
        "--asample-rate <Hz>",
        "--achannels <N>",
        "default 80",
        "software -> cpu",
        "cuda/gpu -> nvdec",
        "hard error",
        "mediacodec",
        "v4l2m2m -> v4l2",
        "vt -> videotoolbox",
        "--add-audio <path>",
        "--replace-audio",
        "GIF",
        "webp",
        "apng/png",
        "jxl",
        "avif",
        "heic/heif",
        "mjpeg (mjpg)",
        "MJPEG: CPU-only",
        "HEVC has no CPU encoder",
        "Animation encoding (GIF/WebP/APNG/JXL/AVIF/HEIC) runs on CPU only",
    ] {
        assert!(video.contains(needle), "video help missing '{needle}'");
    }
    assert!(
        !video.contains("all codecs") && !video.contains("every codec"),
        "video help must not claim the CPU backend supports HEVC"
    );
    Ok(())
}

#[test]
fn invalid_help_topics_and_extra_arguments_fail() -> Result<(), String> {
    let cases: [&[&str]; 3] = [
        &["help", "magic"],
        &["help", "probe", "extra"],
        &["help", "--to"],
    ];
    for args in cases {
        let stderr = failure(args)?;
        assert!(stderr.contains("error:"), "no error for {args:?}");
    }
    Ok(())
}

#[test]
fn invalid_probe_arguments_fail() -> Result<(), String> {
    let cases: [&[&str]; 3] = [
        &["probe", "magic"],
        &["probe", "--threads", "4"],
        &["probe", "--help", "extra"],
    ];
    for args in cases {
        let stderr = failure(args)?;
        assert!(stderr.contains("error:"), "no error for {args:?}");
    }
    assert!(failure(&["probe", "magic"])?.contains("expected `fastconv probe`"));
    assert!(failure(&["probe", "--verbose"])?.contains("unknown flag '--verbose'"));
    Ok(())
}

#[test]
fn invalid_audio_encoding_flags_fail_before_io() -> Result<(), String> {
    let cases: [(&[&str], &str); 11] = [
        (
            &[
                "audio",
                "in.wav",
                "out.flac",
                "--bitrate",
                "128k",
                "--quality",
                "80",
            ],
            "cannot combine --bitrate with --quality",
        ),
        (
            &[
                "audio",
                "in.wav",
                "out.mp3",
                "--bitrate",
                "128k",
                "--bitrate",
                "192k",
            ],
            "duplicate flag",
        ),
        (
            &[
                "audio",
                "in.wav",
                "out.mp3",
                "--quality",
                "40",
                "--quality",
                "60",
            ],
            "duplicate flag",
        ),
        (
            &["audio", "in.wav", "out.mp3", "--bitrate"],
            "missing value",
        ),
        (
            &["audio", "in.wav", "out.mp3", "--bitrate", "abc"],
            "invalid audio bitrate",
        ),
        (
            &["audio", "in.wav", "out.mp3", "--quality", "101"],
            "invalid --quality",
        ),
        (
            &["audio", "in.wav", "out.mp3", "--sample-rate", "0"],
            "invalid --sample-rate",
        ),
        (
            &[
                "audio",
                "in.wav",
                "out.mp3",
                "--sample-rate",
                "44100",
                "--sample-rate",
                "48000",
            ],
            "duplicate flag",
        ),
        (
            &["audio", "in.wav", "out.mp3", "--channels", "0"],
            "invalid --channels",
        ),
        (
            &["audio", "in.wav", "out.mp3", "--channels", "9"],
            "invalid --channels",
        ),
        (
            &[
                "audio",
                "in.wav",
                "out.mp3",
                "--channels",
                "2",
                "--channels",
                "1",
            ],
            "duplicate flag",
        ),
    ];
    for (args, expected) in cases {
        let stderr = failure(args)?;
        assert!(
            stderr.contains(expected),
            "expected '{expected}' for {args:?}, got: {stderr}"
        );
    }
    Ok(())
}

#[test]
fn invalid_audio_bit_depth_flags_fail_before_io() -> Result<(), String> {
    let cases: [(&[&str], &str); 3] = [
        (
            &["audio", "in.wav", "out.wav", "--bit-depth"],
            "missing value",
        ),
        (
            &["audio", "in.wav", "out.wav", "--bit-depth", "64"],
            "invalid audio bit depth",
        ),
        (
            &[
                "audio",
                "in.wav",
                "out.wav",
                "--bit-depth",
                "16",
                "--bit-depth",
                "32",
            ],
            "duplicate flag",
        ),
    ];
    for (args, expected) in cases {
        let stderr = failure(args)?;
        assert!(
            stderr.contains(expected),
            "expected '{expected}' for {args:?}, got: {stderr}"
        );
    }
    Ok(())
}
