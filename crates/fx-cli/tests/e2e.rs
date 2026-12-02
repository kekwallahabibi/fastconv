//! Real `fastconv-fx` runs on generated fixtures: every pixel goes through
//! probe → domain → pipeline with no `ffmpeg`/`ffprobe` in the test process.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use fastconv_domain::ScaleSpec;

const BIN: &str = env!("CARGO_BIN_EXE_fastconv-fx");
const FORMS: [&str; 4] = ["16x12", "16x?", "?x12", "fit:16x16"];
const ALGOS: [&str; 3] = ["bilinear", "bicubic", "lanczos3"];

fn run(args: &[&str]) -> Result<String, String> {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "fastconv-fx {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn run_failure(args: &[&str]) -> Result<String, String> {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .map_err(|err| format!("failed to run fastconv-fx: {err}"))?;
    if output.status.success() {
        return Err(format!(
            "fastconv-fx {} unexpectedly succeeded: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stderr).into_owned())
}

fn as_str(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("non-UTF-8 path: {}", path.display()))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Result<Self, String> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fastconv-fx-scale-e2e-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).map_err(|err| format!("cannot create temp dir: {err}"))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.path).ok();
    }
}

fn write_png(path: &Path, width: u32, height: u32, alpha: bool) -> Result<(), String> {
    let file = File::create(path).map_err(|err| format!("cannot create PNG: {err}"))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    if alpha {
        encoder.set_color(png::ColorType::Rgba);
    } else {
        encoder.set_color(png::ColorType::Rgb);
    }
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|err| format!("cannot write PNG header: {err}"))?;
    let channels = if alpha { 4_usize } else { 3 };
    let count = (u64::from(width) * u64::from(height) * channels as u64)
        .try_into()
        .map_err(|_| "PNG buffer too large".to_owned())?;
    let mut pixels = Vec::with_capacity(count);
    for y in 0..height {
        for x in 0..width {
            let red = u8::try_from((x * 17 + y * 3) % 256).unwrap_or(0);
            let green = u8::try_from((x * 5 + y * 11) % 256).unwrap_or(0);
            let blue = u8::try_from((x * 31 + y * 7) % 256).unwrap_or(0);
            pixels.push(red);
            pixels.push(green);
            pixels.push(blue);
            if alpha {
                // A visible opaque half and a fully transparent half make alpha
                // loss easy to detect after a resize.
                pixels.push(if x * 2 < width { 255 } else { 0 });
            }
        }
    }
    writer
        .write_image_data(&pixels)
        .map_err(|err| format!("cannot write PNG pixels: {err}"))
}

fn png_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let decoder = png::Decoder::new(BufReader::new(
        File::open(path).map_err(|err| format!("cannot open PNG: {err}"))?,
    ));
    let reader = decoder
        .read_info()
        .map_err(|err| format!("cannot read PNG header: {err}"))?;
    Ok((reader.info().width, reader.info().height))
}

fn png_has_opaque_and_transparent(path: &Path) -> Result<bool, String> {
    let decoder = png::Decoder::new(BufReader::new(
        File::open(path).map_err(|err| format!("cannot open PNG: {err}"))?,
    ));
    let mut reader = decoder
        .read_info()
        .map_err(|err| format!("cannot read PNG header: {err}"))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| "cannot size PNG buffer".to_owned())?;
    let mut buffer = vec![0_u8; size];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|err| format!("cannot decode PNG: {err}"))?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Ok(false);
    }
    let mut saw_opaque = false;
    let mut saw_transparent = false;
    for pixel in buffer[..info.buffer_size()].as_chunks::<4>().0 {
        match pixel[3] {
            0 => saw_transparent = true,
            255 => saw_opaque = true,
            _ => {}
        }
    }
    Ok(saw_opaque && saw_transparent)
}

fn probe_image_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let probed = fastconv_probe::probe_image(path).map_err(|err| err.to_string())?;
    Ok((
        probed.dimensions.width().get(),
        probed.dimensions.height().get(),
    ))
}

/// The still-image probe deliberately rejects animated GIFs, so read the
/// logical-screen descriptor directly for animation outputs.
fn gif_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let bytes = fs::read(path).map_err(|err| format!("cannot open GIF: {err}"))?;
    let signature = bytes
        .get(..6)
        .ok_or_else(|| "GIF header is too short".to_owned())?;
    if signature != b"GIF87a" && signature != b"GIF89a" {
        return Err(format!("{} is not a GIF", path.display()));
    }
    let width = u16::from_le_bytes([bytes[6], bytes[7]]);
    let height = u16::from_le_bytes([bytes[8], bytes[9]]);
    Ok((u32::from(width), u32::from(height)))
}

fn probe_video_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let probed = fastconv_probe::probe_video(path).map_err(|err| err.to_string())?;
    probed
        .streams
        .iter()
        .find_map(|stream| {
            stream
                .width()
                .zip(stream.height())
                .map(|(width, height)| (width.get(), height.get()))
        })
        .ok_or_else(|| format!("no video stream with dimensions in {}", path.display()))
}

fn expected_dimensions(form: &str, width: u32, height: u32) -> Result<(u32, u32), String> {
    let scale = ScaleSpec::parse(form).map_err(|err| err.to_string())?;
    let resolved = scale
        .resolve(width, height, 1, u32::MAX)
        .map_err(|err| err.to_string())?;
    Ok((resolved.width().get(), resolved.height().get()))
}

fn generate_video(dir: &TempDir, name: &str, width: u32, height: u32) -> Result<PathBuf, String> {
    let first = dir.path().join("source-a.png");
    let second = dir.path().join("source-b.png");
    write_png(&first, width, height, false)?;
    write_png(&second, width, height, false)?;
    let target = dir.path().join(name);
    let extension = target
        .extension()
        .and_then(|ext| ext.to_str())
        .ok_or_else(|| "video fixture needs an extension".to_owned())?;
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&target)?,
        "--to",
        extension,
        "--backend",
        "cpu",
    ])?;
    Ok(target)
}

#[test]
fn probe_and_convert_a_real_png() -> Result<(), String> {
    let dir = TempDir::new("plain")?;
    let source = dir.path().join("input.png");
    let target = dir.path().join("output.png");
    write_png(&source, 4, 4, true)?;

    let probe = run(&["probe"])?;
    assert!(
        probe.contains("CPU:"),
        "probe output lacks CPU section: {probe}"
    );
    assert!(
        probe.contains("GPU Adapters"),
        "probe output lacks GPU section: {probe}"
    );

    let convert = run(&["convert", as_str(&source)?, as_str(&target)?])?;
    assert!(
        convert.contains("converted 1 image"),
        "unexpected convert output: {convert}"
    );
    assert!(target.is_file(), "convert did not write the target PNG");
    assert!(
        fs::metadata(&target)
            .map_err(|err| format!("cannot stat output: {err}"))?
            .len()
            > 0,
        "convert produced an empty PNG"
    );
    Ok(())
}

#[test]
fn convert_scales_png_with_every_form_and_algorithm_preserving_alpha() -> Result<(), String> {
    let dir = TempDir::new("convert-png")?;
    let source = dir.path().join("source.png");
    write_png(&source, 32, 24, true)?;
    for form in FORMS {
        for algo in ALGOS {
            let target = dir
                .path()
                .join(format!("scaled-{form}-{algo}.png").replace(':', "_"));
            run(&[
                "convert",
                as_str(&source)?,
                as_str(&target)?,
                "--scale",
                form,
                "--scale-algo",
                algo,
            ])?;
            assert_eq!(
                png_dimensions(&target)?,
                expected_dimensions(form, 32, 24)?,
                "convert --scale {form} --scale-algo {algo}"
            );
            assert!(
                png_has_opaque_and_transparent(&target)?,
                "alpha was lost for {form}/{algo}"
            );
        }
    }
    // `--flag=value` syntax must be equivalent to the spaced form.
    let inline = dir.path().join("inline.png");
    run(&[
        "convert",
        as_str(&source)?,
        as_str(&inline)?,
        &format!("--scale={}", FORMS[0]),
        "--scale-algo=bicubic",
    ])?;
    assert_eq!(
        png_dimensions(&inline)?,
        expected_dimensions(FORMS[0], 32, 24)?
    );
    Ok(())
}

#[test]
fn convert_scales_webp_and_rejects_format_dimension_limits() -> Result<(), String> {
    let dir = TempDir::new("convert-limits")?;
    let source = dir.path().join("source.png");
    write_png(&source, 32, 24, false)?;

    let webp = dir.path().join("scaled.webp");
    run(&[
        "convert",
        as_str(&source)?,
        as_str(&webp)?,
        "--scale",
        "16x12",
    ])?;
    assert_eq!(probe_image_dimensions(&webp)?, (16, 12));

    for (form, extension, limit) in [
        ("16384x10", "webp", "16383"),
        ("65536x10", "gif", "65535"),
        ("300x300", "ico", "256"),
    ] {
        let target = dir.path().join(format!("too-big-{limit}.{extension}"));
        let message = run_failure(&[
            "convert",
            as_str(&source)?,
            as_str(&target)?,
            "--scale",
            form,
        ])?;
        assert!(
            message.contains(limit),
            "missing {limit} limit in diagnostic: {message}"
        );
        assert!(
            !target.exists(),
            "validation failure still created {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn convert_rejects_invalid_scale_requests_without_writing_output() -> Result<(), String> {
    let dir = TempDir::new("convert-errors")?;
    let source = dir.path().join("source.png");
    write_png(&source, 32, 24, false)?;
    for args in [
        vec!["--scale-algo", "bicubic"],
        vec!["--scale", "0x0"],
        vec!["--scale", "16x12", "--scale", "8x6"],
        vec!["--scale=16x12", "--scale-algo", "nearest"],
    ] {
        let target = dir.path().join(format!("bad-{}.png", args.len()));
        let mut full = vec!["convert", as_str(&source)?, as_str(&target)?];
        full.extend(args.iter().copied());
        let message = run_failure(&full)?;
        assert!(!message.is_empty(), "missing diagnostic for {args:?}");
        assert!(
            !target.exists(),
            "invalid request created {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn stack_normalizes_mixed_resolution_images_to_gif_and_apng() -> Result<(), String> {
    let dir = TempDir::new("stack-anim")?;
    let first = dir.path().join("a.png");
    let second = dir.path().join("b.png");
    write_png(&first, 32, 24, false)?;
    write_png(&second, 16, 12, true)?;

    let gif = dir.path().join("mixed.gif");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&gif)?,
        "--scale",
        "16x12",
        "--backend",
        "cpu",
    ])?;
    assert_eq!(gif_dimensions(&gif)?, (16, 12));

    let apng = dir.path().join("mixed.png");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&apng)?,
        "--to",
        "apng",
        "--scale=16x12",
        "--scale-algo=bicubic",
        "--backend",
        "cpu",
    ])?;
    assert_eq!(png_dimensions(&apng)?, (16, 12));
    Ok(())
}

#[test]
fn stack_without_scale_rejects_mixed_resolution_inputs() -> Result<(), String> {
    let dir = TempDir::new("stack-mismatch")?;
    let first = dir.path().join("a.png");
    let second = dir.path().join("b.png");
    write_png(&first, 32, 24, false)?;
    write_png(&second, 16, 12, true)?;
    let target = dir.path().join("unscaled.gif");

    let message = run_failure(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&target)?,
        "--backend",
        "cpu",
    ])?;
    assert!(
        message.contains("stack frame") || message.contains("dimension"),
        "missing mismatch diagnostic: {message}"
    );
    assert!(
        !target.exists(),
        "failed stack still created {}",
        target.display()
    );
    Ok(())
}

#[test]
fn stack_normalizes_mixed_resolution_images_to_mp4_and_mkv() -> Result<(), String> {
    let dir = TempDir::new("stack-video")?;
    let first = dir.path().join("a.png");
    let second = dir.path().join("b.png");
    write_png(&first, 64, 48, false)?;
    write_png(&second, 32, 24, true)?;
    for (name, form, expected) in [
        ("mixed.mp4", "32x24", (32, 24)),
        ("mixed.mkv", "fit:32x32", (32, 24)),
    ] {
        let target = dir.path().join(name);
        run(&[
            "stack",
            as_str(&first)?,
            as_str(&second)?,
            as_str(&target)?,
            "--scale",
            form,
            "--backend",
            "cpu",
        ])?;
        assert_eq!(probe_video_dimensions(&target)?, expected, "stack {form}");
    }
    Ok(())
}

#[test]
fn video_scales_mp4_and_mkv_from_generated_stack_input() -> Result<(), String> {
    let dir = TempDir::new("video-scale")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    for (name, form, expected) in [
        ("exact.mp4", "32x24", (32, 24)),
        ("width.mp4", "32x?", (32, 24)),
        ("fit.mp4", "fit:48x48", (48, 36)),
        ("height.mkv", "?x24", (32, 24)),
    ] {
        let target = dir.path().join(name);
        run(&[
            "video",
            as_str(&source)?,
            as_str(&target)?,
            "--scale",
            form,
            "--acodec",
            "none",
        ])?;
        assert_eq!(
            probe_video_dimensions(&target)?,
            expected,
            "video --scale {form}"
        );
    }
    Ok(())
}

#[test]
fn video_scaling_rejections_leave_no_output_file() -> Result<(), String> {
    let dir = TempDir::new("video-errors")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    for (name, extra, fragment) in [
        (
            "odd.mp4",
            vec!["--scale", "15x24", "--acodec", "none"],
            "aligned",
        ),
        (
            "copy.mp4",
            vec!["--vcodec", "copy", "--scale", "32x24"],
            "stream-copied",
        ),
        (
            "nvdec.mp4",
            vec![
                "--hwdecode",
                "nvdec",
                "--scale",
                "32x24",
                "--acodec",
                "none",
            ],
            "--hwdecode cpu",
        ),
    ] {
        let target = dir.path().join(name);
        let mut args = vec!["video", as_str(&source)?, as_str(&target)?];
        args.extend(extra);
        let message = run_failure(&args)?;
        assert!(
            message.contains(fragment),
            "missing '{fragment}' in diagnostic: {message}"
        );
        assert!(
            !target.exists(),
            "rejected video request created {}",
            target.display()
        );
    }
    Ok(())
}

#[test]
fn video_to_animation_and_animation_to_video_scaling() -> Result<(), String> {
    let dir = TempDir::new("video-anim")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;

    let animation = dir.path().join("scaled.gif");
    run(&[
        "video",
        as_str(&source)?,
        as_str(&animation)?,
        "--scale",
        "32x24",
        "--acodec",
        "none",
    ])?;
    assert_eq!(gif_dimensions(&animation)?, (32, 24));

    let first = dir.path().join("anim-a.png");
    let second = dir.path().join("anim-b.png");
    write_png(&first, 64, 48, false)?;
    write_png(&second, 64, 48, false)?;
    let anim_source = dir.path().join("source.gif");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&anim_source)?,
        "--backend",
        "cpu",
    ])?;
    let from_anim = dir.path().join("from-anim.mp4");
    run(&[
        "video",
        as_str(&anim_source)?,
        as_str(&from_anim)?,
        "--scale",
        "32x24",
        "--acodec",
        "none",
    ])?;
    assert_eq!(probe_video_dimensions(&from_anim)?, (32, 24));
    Ok(())
}

#[test]
fn frames_extraction_scales_video_and_gif_sources() -> Result<(), String> {
    let dir = TempDir::new("frames-scale")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    let output = dir.path().join("frames");
    run(&[
        "frames",
        as_str(&source)?,
        as_str(&output)?,
        "--to",
        "png",
        "--scale",
        "32x24",
    ])?;
    let first_frame = output.join("frame_000001.png");
    assert!(first_frame.is_file(), "no frame was extracted");
    assert_eq!(png_dimensions(&first_frame)?, (32, 24));

    let first = dir.path().join("anim-a.png");
    let second = dir.path().join("anim-b.png");
    write_png(&first, 64, 48, false)?;
    write_png(&second, 64, 48, false)?;
    let gif = dir.path().join("source.gif");
    run(&[
        "stack",
        as_str(&first)?,
        as_str(&second)?,
        as_str(&gif)?,
        "--backend",
        "cpu",
    ])?;
    let gif_frames = dir.path().join("gif-frames");
    run(&[
        "frames",
        as_str(&gif)?,
        as_str(&gif_frames)?,
        "--to",
        "png",
        "--scale=16x12",
        "--scale-algo=bilinear",
    ])?;
    assert_eq!(
        png_dimensions(&gif_frames.join("frame_000001.png"))?,
        (16, 12)
    );
    Ok(())
}

#[test]
fn frames_webp_dimension_limit_leaves_no_output_directory() -> Result<(), String> {
    let dir = TempDir::new("frames-limit")?;
    let source = generate_video(&dir, "source.mp4", 64, 48)?;
    let output = dir.path().join("frames");
    let message = run_failure(&[
        "frames",
        as_str(&source)?,
        as_str(&output)?,
        "--to",
        "webp",
        "--scale",
        "16384x10",
    ])?;
    assert!(message.contains("16383"), "missing WebP limit: {message}");
    assert!(
        !output.exists(),
        "failed extraction created the output directory"
    );
    Ok(())
}

#[test]
fn remux_and_audio_reject_scale_flags_e2e() -> Result<(), String> {
    let dir = TempDir::new("no-scale")?;
    let video = generate_video(&dir, "source.mp4", 32, 24)?;
    let audio_source = dir.path().join("tone.wav");
    // A minimal valid PCM WAV header with no samples is enough: flag rejection
    // happens before any file is probed.
    let wav_header = [
        b'R', b'I', b'F', b'F', 36, 0, 0, 0, b'W', b'A', b'V', b'E', b'f', b'm', b't', b' ', 16, 0,
        0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 8, 0, b'd', b'a', b't', b'a', 0, 0, 0, 0,
    ];
    fs::write(&audio_source, wav_header).map_err(|err| format!("cannot write WAV: {err}"))?;

    let remux_target = dir.path().join("out.mkv");
    let audio_target = dir.path().join("out.flac");
    for (command, source, target) in [
        ("remux", as_str(&video)?, as_str(&remux_target)?),
        ("audio", as_str(&audio_source)?, as_str(&audio_target)?),
    ] {
        for flag in ["--scale", "--scale-algo"] {
            let message = run_failure(&[command, source, target, flag, "16x12"])?;
            assert!(
                message.contains("--scale"),
                "{command} {flag} diagnostic: {message}"
            );
            assert!(
                message.contains(command),
                "{command} {flag} diagnostic: {message}"
            );
        }
    }
    Ok(())
}
