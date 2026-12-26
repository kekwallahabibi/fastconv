use std::fs;
use std::fs::File;
use std::io::Read;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::json::{FromJson, JsonValue, JsonValueAccess as _, ToJson};
use fastconv_domain::{
    BenchmarkMetrics, BenchmarkSample, HostHardware, MediaKind, PeakMemory, WorkloadUnit,
};
use fc_audio_demux::{AudioBuffer, AudioCodec, make_audio_decoder, open_with_extension};

use crate::bench::format_baseline_table;
use crate::fixtures::{self, VIDEO_FPS, audio_batch_inputs, audio_wav_path, video_mp4_path};

const REPETITIONS: usize = 3;
const EXPECTED_DURATION_TOLERANCE: f64 = 0.2;
/// Slack for both stream agreement and expected retimed durations: one 60 fps frame is ~16.7 ms
/// and one AAC frame ~21 ms, so 0.3 s absorbs frame/codec boundary rounding without hiding a
/// missed retime (e.g. a 5 s clip left untouched instead of 3.33 s at `--speed 1.5`).
const AV_SYNC_TOLERANCE: f64 = 0.3;
/// Length of the lossless clip used by the A/V-sync rows (see `derive_av_sync_clip`).
const AV_SYNC_CLIP_SECS: u32 = 5;
const SPEED_FACTORS: [f64; 3] = [0.5, 1.5, 2.0];

#[derive(Clone, Debug)]
struct ContentCheck {
    check: String,
    detail: String,
    passed: bool,
}

struct AudioBenchReport {
    schema_version: u32,
    ffmpeg_version: String,
    hardware: HostHardware,
    results: Vec<BenchmarkMetrics>,
    validation: Vec<AudioValidation>,
    content_checks: Vec<ContentCheck>,
}

#[derive(Debug, Clone)]
struct AudioValidation {
    workload: String,
    tool: String,
    codec: String,
    sample_rate: u32,
    channels: u32,
    duration_secs: f64,
}

struct AudioSpeedReport {
    schema_version: u32,
    ffmpeg_version: String,
    hardware: HostHardware,
    results: Vec<BenchmarkMetrics>,
    validation: Vec<AudioValidation>,
    sync_validation: Vec<AvSyncValidation>,
    content_checks: Vec<ContentCheck>,
}

#[derive(Debug, Clone)]
struct AvSyncValidation {
    workload: String,
    tool: String,
    video_codec: String,
    audio_codec: String,
    video_duration_secs: f64,
    audio_duration_secs: f64,
    delta_secs: f64,
    passed: bool,
}

struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

struct SyncProbeOutput {
    streams: Vec<SyncProbeStream>,
    format: Option<FfprobeFormat>,
}

struct SyncProbeStream {
    codec_type: String,
    codec_name: String,
    duration: Option<String>,
    nb_frames: Option<String>,
    avg_frame_rate: Option<String>,
}

struct FfprobeFormat {
    duration: Option<String>,
}

struct FfprobeStream {
    codec_name: String,
    sample_rate: Option<String>,
    channels: Option<u32>,
    duration: Option<String>,
}

#[derive(Clone, Copy)]
enum ContentKind {
    BitExact,
    Lossy { max_lag_frames: usize },
}

/// One head-to-head format workload. `ffmpeg_codec_args` are the encoder flags appended after
/// `-i <wav>`; both tools therefore receive the same bitrate/quality class.
struct AudioWorkload<'a> {
    name: &'a str,
    fastconv_format: &'a str,
    fastconv_label: &'a str,
    output_file: &'a str,
    codec: &'a str,
    ffmpeg_codec_args: &'a [&'a str],
    content: ContentKind,
    content_label: &'a str,
}

/// Shared, immutable inputs for the single-file head-to-head workloads.
struct WorkloadEnv<'a> {
    wav: &'a Path,
    wav_bytes: NonZeroU64,
    fastconv: &'a Path,
    threads: usize,
    tmp: &'a Path,
}

/// Shared, immutable inputs for the audio-speed and A/V-sync workloads.
struct SpeedEnv<'a> {
    wav: &'a Path,
    wav_bytes: NonZeroU64,
    video: PathBuf,
    video_bytes: NonZeroU64,
    fx: &'a Path,
    tmp: &'a Path,
    input_duration: f64,
    sample_rate: u32,
    channels: u32,
}

/// Measures `fastconv` and `ffmpeg` on the same 60 s WAV, then validates each output's container,
/// codec, rate, channels, duration and signal fidelity.
fn run_audio_workload(
    env: &WorkloadEnv<'_>,
    spec: &AudioWorkload<'_>,
    results: &mut Vec<BenchmarkMetrics>,
    validation: &mut Vec<AudioValidation>,
    content_checks: &mut Vec<ContentCheck>,
) -> Result<(), String> {
    let output = env.tmp.join(spec.output_file);
    let fastconv_args = vec![
        "audio".to_owned(),
        path_str(env.wav)?,
        path_str(&output)?,
        "--to".to_owned(),
        spec.fastconv_format.to_owned(),
        "--threads".to_owned(),
        env.threads.to_string(),
    ];
    results.push(measure_workload(
        spec.name,
        &format!("fastconv ({})", spec.fastconv_label),
        env.fastconv,
        &fastconv_args,
        env.wav_bytes,
        &output,
    )?);
    validation.push(validate(
        &output, spec.name, "fastconv", spec.codec, 48_000, 2, 60.0,
    )?);
    // Check the native output before ffmpeg overwrites the same path.
    match spec.content {
        ContentKind::BitExact => content_checks.push(check_lossless_roundtrip(
            env.wav,
            &output,
            spec.content_label,
        )?),
        ContentKind::Lossy { max_lag_frames } => content_checks.push(check_lossy_signal(
            env.wav,
            &output,
            spec.content_label,
            max_lag_frames,
        )?),
    }

    let mut ffmpeg_args = vec!["-i".to_owned(), path_str(env.wav)?];
    ffmpeg_args.extend(spec.ffmpeg_codec_args.iter().map(|arg| (*arg).to_owned()));
    ffmpeg_args.push(path_str(&output)?);
    results.push(measure_workload(
        spec.name,
        &format!("ffmpeg ({})", spec.ffmpeg_codec_args.join(" ")),
        Path::new("ffmpeg"),
        &ffmpeg_args,
        env.wav_bytes,
        &output,
    )?);
    validation.push(validate(
        &output, spec.name, "ffmpeg", spec.codec, 48_000, 2, 60.0,
    )?);
    Ok(())
}

/// Runs the native fastconv audio encoders head-to-head against the `FFmpeg` baseline.
///
/// # Errors
///
/// Returns a diagnostic when fixtures are missing, `FFmpeg` is unavailable, the release CLI cannot
/// be built, a conversion fails, or an output fails format/duration validation.
// The benchmark orchestration is deliberately linear: build, measure each workload, validate,
// then report. Splitting it would obscure the measurement order that makes results reproducible.
#[allow(
    clippy::too_many_lines,
    reason = "The benchmark must build, measure and validate in one fixed order so head-to-head results stay reproducible"
)]
pub fn run(root: &Path) -> Result<(), String> {
    let hardware = fastconv_probe::detect_host_hardware()
        .map_err(|err| format!("failed to probe host hardware: {err}"))?;
    let ffmpeg_version = ffmpeg_version()?;
    let threads = thread::available_parallelism()
        .map_err(|err| format!("failed to determine CPU parallelism: {err}"))?;

    let wav = audio_wav_path(root);
    let batch_inputs = audio_batch_inputs(root);
    for path in std::iter::once(&wav).chain(batch_inputs.iter()) {
        if !fixtures::is_non_empty_file(path) {
            return Err(format!(
                "missing or empty audio fixture '{}'; run `cargo xtask gen-fixtures` first",
                path.display()
            ));
        }
    }
    let fastconv = build_fastconv(root)?;

    let bench_dir = root.join("bench-output");
    let run_id = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let tmp = bench_dir.join(format!("tmp_audio_{run_id}"));
    fs::create_dir_all(&bench_dir)
        .map_err(|err| format!("failed to create '{}': {err}", bench_dir.display()))?;
    if tmp.exists() {
        fs::remove_dir_all(&tmp)
            .map_err(|err| format!("failed to clean '{}': {err}", tmp.display()))?;
    }
    fs::create_dir_all(&tmp)
        .map_err(|err| format!("failed to create '{}': {err}", tmp.display()))?;

    println!("ffmpeg        : {ffmpeg_version}");
    println!("fastconv      : {}", fastconv.display());
    println!("CPU threads   : {threads}");

    let wav_bytes = file_size(&wav)?;
    let mut batch_total = 0_u64;
    for path in &batch_inputs {
        batch_total = batch_total
            .checked_add(file_size(path)?.get())
            .ok_or_else(|| "audio batch input size overflow".to_owned())?;
    }
    let batch_bytes = batch_total;
    let batch_bytes =
        NonZeroU64::new(batch_bytes).ok_or_else(|| "audio batch inputs are empty".to_owned())?;

    let batch_out = tmp.join("batch");
    fs::create_dir_all(&batch_out)
        .map_err(|err| format!("failed to create '{}': {err}", batch_out.display()))?;
    let controlled_inputs = tmp.join("batch_inputs");
    fs::create_dir_all(&controlled_inputs)
        .map_err(|err| format!("failed to create '{}': {err}", controlled_inputs.display()))?;
    for source in &batch_inputs {
        let name = source
            .file_name()
            .ok_or_else(|| "audio fixture has no file name".to_owned())?;
        let linked = controlled_inputs.join(name);
        fs::hard_link(source, &linked).map_err(|err| {
            format!(
                "failed to link '{}' into '{}': {err}",
                source.display(),
                linked.display()
            )
        })?;
    }

    let mut results = Vec::new();
    let mut validation = Vec::new();
    let mut content_checks = Vec::new();

    // Both sides use the same bitrate/quality class for every lossy format (Rule 9): 128 kbps
    // Opus/AAC/M4A, 192 kbps MP3, Vorbis q=4 (quality 0.4); lossless targets use PCM/FLAC -5.
    let workloads = [
        AudioWorkload {
            name: "audio_60s_wav_to_flac",
            fastconv_format: "flac",
            fastconv_label: "fc-flac pure rust",
            output_file: "wav_to_flac.flac",
            codec: "flac",
            ffmpeg_codec_args: &["-c:a", "flac", "-compression_level", "5"],
            content: ContentKind::BitExact,
            content_label: "wav->flac->wav",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_aiff",
            fastconv_format: "aiff",
            fastconv_label: "native pcm_s16be",
            output_file: "wav_to_aiff.aiff",
            codec: "pcm_s16be",
            ffmpeg_codec_args: &["-c:a", "pcm_s16be"],
            content: ContentKind::BitExact,
            content_label: "wav->aiff->wav",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_alac",
            fastconv_format: "alac",
            fastconv_label: "fc-alac m4a",
            output_file: "wav_to_alac.m4a",
            codec: "alac",
            ffmpeg_codec_args: &["-c:a", "alac"],
            content: ContentKind::BitExact,
            content_label: "wav->alac->wav",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_opus",
            fastconv_format: "opus",
            fastconv_label: "fc-opus",
            output_file: "wav_to_opus.opus",
            codec: "opus",
            ffmpeg_codec_args: &["-c:a", "libopus", "-b:a", "128k", "-vbr", "constrained"],
            content: ContentKind::Lossy {
                max_lag_frames: 2048,
            },
            content_label: "wav->opus",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_ogg",
            fastconv_format: "ogg",
            fastconv_label: "fc-vorbis q4",
            output_file: "wav_to_ogg.ogg",
            codec: "vorbis",
            ffmpeg_codec_args: &["-c:a", "libvorbis", "-q:a", "4"],
            content: ContentKind::Lossy {
                max_lag_frames: 2048,
            },
            content_label: "wav->ogg",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_mp3",
            fastconv_format: "mp3",
            fastconv_label: "fc-mp3 192k",
            output_file: "wav_to_mp3.mp3",
            codec: "mp3",
            ffmpeg_codec_args: &["-c:a", "libmp3lame", "-b:a", "192k"],
            content: ContentKind::Lossy {
                max_lag_frames: 2048,
            },
            content_label: "wav->mp3",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_aac",
            fastconv_format: "aac",
            fastconv_label: "fc-aac 128k",
            output_file: "wav_to_aac.aac",
            codec: "aac",
            ffmpeg_codec_args: &["-c:a", "aac", "-b:a", "128k"],
            // Raw ADTS has no container priming metadata, so ffmpeg retains leading silence.
            content: ContentKind::Lossy {
                max_lag_frames: 2500,
            },
            content_label: "wav->aac",
        },
        AudioWorkload {
            name: "audio_60s_wav_to_m4a",
            fastconv_format: "m4a",
            fastconv_label: "fc-aac 128k muxed",
            output_file: "wav_to_m4a.m4a",
            codec: "aac",
            ffmpeg_codec_args: &["-c:a", "aac", "-b:a", "128k"],
            content: ContentKind::Lossy {
                max_lag_frames: 2048,
            },
            content_label: "wav->m4a",
        },
    ];
    let env = WorkloadEnv {
        wav: &wav,
        wav_bytes,
        fastconv: &fastconv,
        threads: threads.get(),
        tmp: &tmp,
    };
    content_checks.push(ContentCheck {
        check: "opus complexity".to_owned(),
        detail: "fc-opus default complexity=9; libopus default complexity=10 (both 128 kbps, CVBR)"
            .to_owned(),
        passed: true,
    });
    for spec in &workloads {
        run_audio_workload(
            &env,
            spec,
            &mut results,
            &mut validation,
            &mut content_checks,
        )?;
    }

    let fastconv_batch_args = vec![
        "audio".to_owned(),
        path_str(&controlled_inputs)?,
        path_str(&batch_out)?,
        "--to".to_owned(),
        "flac".to_owned(),
        "--threads".to_owned(),
        threads.to_string(),
    ];
    results.push(measure_batch(
        "audio_batch_mixed_to_flac",
        &format!("fastconv (parallel, {} inputs)", batch_inputs.len()),
        &fastconv,
        &fastconv_batch_args,
        batch_bytes,
        &batch_inputs,
        &batch_out,
    )?);
    for source in &batch_inputs {
        let stem = source
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| "audio batch input has no UTF-8 stem".to_owned())?;
        let output = batch_out.join(format!("{stem}.flac"));
        validation.push(validate(
            &output,
            "audio_batch_mixed_to_flac",
            "fastconv",
            "flac",
            48_000,
            2,
            f64::from(fixtures::AUDIO_BATCH_SECS),
        )?);
        content_checks.push(check_batch_samples(source, &output, stem)?);
    }

    results.push(measure_batch(
        "audio_batch_mixed_to_flac",
        &format!("ffmpeg (sequential, {} inputs)", batch_inputs.len()),
        Path::new("ffmpeg"),
        &[],
        batch_bytes,
        &batch_inputs,
        &batch_out,
    )?);
    for source in &batch_inputs {
        let stem = source
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| "audio batch input has no UTF-8 stem".to_owned())?;
        validation.push(validate(
            &batch_out.join(format!("{stem}.flac")),
            "audio_batch_mixed_to_flac",
            "ffmpeg",
            "flac",
            48_000,
            2,
            f64::from(fixtures::AUDIO_BATCH_SECS),
        )?);
    }

    println!();
    print!("{}", format_baseline_table(&results));
    println!("Automatic output validation (decoded with FFmpeg, inspected with ffprobe):");
    for entry in &validation {
        println!(
            "  {:<30} {:<28} codec={:<5} rate={} Hz channels={} duration={:.3}s",
            entry.workload,
            entry.tool,
            entry.codec,
            entry.sample_rate,
            entry.channels,
            entry.duration_secs
        );
    }
    println!("Audio content checks (native fc-audio-demux decode):");
    for check in &content_checks {
        println!(
            "  [{}] {:<28} {}",
            if check.passed { "PASS" } else { "FAIL" },
            check.check,
            check.detail
        );
    }

    let report = AudioBenchReport {
        schema_version: 2,
        ffmpeg_version,
        hardware,
        results,
        validation,
        content_checks,
    };
    let json = crate::json::to_string_pretty(
        &report
            .to_json()
            .map_err(|err| format!("failed to serialize audio benchmark: {err}"))?,
    )?;
    let json_path = bench_dir.join("audio-head-to-head.json");
    fs::write(&json_path, format!("{json}\n"))
        .map_err(|err| format!("failed to write '{}': {err}", json_path.display()))?;
    println!();
    println!("audio benchmark saved: {}", json_path.display());

    let _ = fs::remove_dir_all(&tmp);
    Ok(())
}

fn decode_i16(path: &Path) -> Result<Vec<i16>, String> {
    let file =
        File::open(path).map_err(|err| format!("failed to open '{}': {err}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str());
    let mut reader = open_with_extension(file, ext)
        .map_err(|err| format!("failed to probe '{}': {err}", path.display()))?;
    let track = reader
        .default_audio_track()
        .ok_or_else(|| format!("no audio track in '{}'", path.display()))?
        .clone();
    let track_id = track.id;
    let is_vorbis = track.params.codec == AudioCodec::Vorbis;
    let channels = usize::from(track.params.channels.unwrap_or(0));
    let total_frames = track.num_frames;
    let mut decoder = make_audio_decoder(&track.params)
        .map_err(|err| format!("failed to create decoder for '{}': {err}", path.display()))?;
    let mut samples = Vec::new();
    let mut frame = AudioBuffer::new();
    loop {
        let packet = match reader.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(err) => {
                return Err(format!(
                    "failed to read packet from '{}': {err}",
                    path.display()
                ));
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        decoder
            .decode_packet(&packet.data, &mut frame)
            .map_err(|err| format!("failed to decode '{}': {err}", path.display()))?;
        let count = frame.samples_interleaved();
        if count > 0 {
            let start = samples.len();
            samples
                .try_reserve(count)
                .map_err(|_| format!("failed to reserve decoded PCM for '{}'", path.display()))?;
            samples.resize(start.saturating_add(count), 0);
            if let Some(slot) = samples.get_mut(start..start.saturating_add(count)) {
                frame.copy_to_i16(slot);
            }
        }
    }
    decoder
        .flush(&mut frame)
        .map_err(|err| format!("failed to flush '{}': {err}", path.display()))?;
    let count = frame.samples_interleaved();
    if count > 0 {
        let start = samples.len();
        samples
            .try_reserve(count)
            .map_err(|_| format!("failed to reserve decoded PCM for '{}'", path.display()))?;
        samples.resize(start.saturating_add(count), 0);
        if let Some(slot) = samples.get_mut(start..start.saturating_add(count)) {
            frame.copy_to_i16(slot);
        }
    }
    if is_vorbis
        && let Some(frames) = total_frames
        && let Ok(limit) = usize::try_from(frames.saturating_mul(channels as u64))
    {
        samples.truncate(limit);
    }
    if samples.is_empty() {
        return Err(format!(
            "decoded sample stream is empty in '{}'",
            path.display()
        ));
    }
    Ok(samples)
}

fn decode_via_ffmpeg_i16(path: &Path) -> Result<Vec<i16>, String> {
    let output = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args([
            "-v",
            "error",
            "-nostdin",
            "-i",
            &path_str(path)?,
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-",
        ])
        .output()
        .map_err(|err| format!("failed to decode '{}' with ffmpeg: {err}", path.display()))?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg failed to decode '{}': {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(output
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn check_lossless_roundtrip(
    source: &Path,
    encoded: &Path,
    label: &str,
) -> Result<ContentCheck, String> {
    let original = decode_i16(source)?;
    let roundtrip = decode_i16(encoded)?;
    if original != roundtrip {
        let first = original
            .iter()
            .zip(roundtrip.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(original.len().min(roundtrip.len()));
        return Err(format!(
            "{label} is not bit-identical: {} vs {} samples, first difference at {first}",
            original.len(),
            roundtrip.len()
        ));
    }
    Ok(ContentCheck {
        check: format!("{label} bit-exact"),
        detail: format!("{} samples identical", original.len()),
        passed: true,
    })
}

fn signal_snr(reference: &[i16], decoded: &[i16]) -> (f64, usize, i32) {
    let count = reference.len().min(decoded.len());
    let mut signal_energy = 0_f64;
    let mut error_energy = 0_f64;
    let mut peak = 0_i32;
    for index in 0..count {
        let a = i32::from(reference[index]);
        let b = i32::from(decoded[index]);
        signal_energy += f64::from(a.saturating_mul(a));
        error_energy += f64::from(a.saturating_sub(b).saturating_mul(a.saturating_sub(b)));
        peak = peak.max(a.abs());
    }
    let snr = if error_energy == 0.0 {
        120.0
    } else {
        10.0 * (signal_energy / error_energy).log10()
    };
    (snr, count, peak)
}

/// Finds the integer frame lag maximizing SNR over a short prefix window. Raw ADTS AAC has no
/// container priming metadata, so ffmpeg keeps leading silence that must be skipped for a fair
/// comparison; containerized lossy codecs only need a small margin for decoder priming drift.
fn best_alignment_lag(
    reference: &[i16],
    decoded: &[i16],
    channels: usize,
    max_lag_frames: usize,
    window_samples: usize,
) -> (usize, f64) {
    let Some(prefix) = reference.get(..window_samples.min(reference.len())) else {
        return (0, f64::NEG_INFINITY);
    };
    let mut best_lag = 0_usize;
    let mut best_snr = f64::NEG_INFINITY;
    for lag in 0..=max_lag_frames {
        let start = lag.saturating_mul(channels);
        let Some(candidate) = decoded.get(start..start.saturating_add(prefix.len())) else {
            continue;
        };
        let (snr, _, _) = signal_snr(prefix, candidate);
        if snr > best_snr {
            best_snr = snr;
            best_lag = lag;
        }
    }
    (best_lag, best_snr)
}

fn check_lossy_signal(
    source: &Path,
    encoded: &Path,
    label: &str,
    max_lag_frames: usize,
) -> Result<ContentCheck, String> {
    let reference = decode_via_ffmpeg_i16(source)?;
    let decoded = decode_via_ffmpeg_i16(encoded)?;
    let channels = usize::from(fixtures::AUDIO_CHANNELS);
    // Tolerate codec padding/framing at the tail (up to 4096 stereo frames).
    let allowed_delta = 4096_usize.saturating_mul(channels);
    if decoded.len().saturating_add(allowed_delta) < reference.len()
        || reference.len().saturating_add(allowed_delta) < decoded.len()
    {
        return Err(format!(
            "{label} output lost/added too many samples: {} vs {}",
            decoded.len(),
            reference.len()
        ));
    }
    let (lag, _) = best_alignment_lag(&reference, &decoded, channels, max_lag_frames, 24_000);
    let offset = lag.saturating_mul(channels);
    let aligned = decoded.get(offset..).unwrap_or(&[]);
    let (snr, count, peak) = signal_snr(&reference, aligned);
    let passed = snr >= 18.0 && peak > 0;
    let check = ContentCheck {
        check: format!("{label} SNR"),
        detail: format!("{snr:.1} dB over {count} samples (peak {peak}, lag {lag} frames)"),
        passed,
    };
    if passed {
        Ok(check)
    } else {
        Err(format!("{label} signal check failed: {}", check.detail))
    }
}

fn check_batch_samples(source: &Path, output: &Path, label: &str) -> Result<ContentCheck, String> {
    let extension = source
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let lossless = matches!(
        extension.as_str(),
        "wav" | "wave" | "flac" | "aiff" | "aif" | "aifc"
    ) || label.starts_with("alac");
    // FFmpeg handles decoder priming for lossy containers; fc-audio-demux is the in-tree reference
    // for the lossless inputs (including our own ALAC muxer).
    let source_samples = if lossless {
        decode_i16(source)?
    } else {
        decode_via_ffmpeg_i16(source)?
    };
    let output_samples = decode_i16(output)?;
    let (detail, passed) = if lossless {
        let identical = source_samples == output_samples;
        (
            format!(
                "{} samples {}",
                source_samples.len(),
                if identical {
                    "bit-identical"
                } else {
                    "changed"
                }
            ),
            identical,
        )
    } else {
        let channels = usize::from(fixtures::AUDIO_CHANNELS);
        let allowed_delta = 4096_usize.saturating_mul(channels);
        if output_samples.len().saturating_add(allowed_delta) < source_samples.len()
            || source_samples.len().saturating_add(allowed_delta) < output_samples.len()
        {
            return Err(format!(
                "batch {label} sample count mismatch: {} source samples vs {} decoded FLAC samples",
                source_samples.len(),
                output_samples.len()
            ));
        }
        let (lag, _) = best_alignment_lag(&source_samples, &output_samples, channels, 4096, 24_000);
        let aligned = output_samples
            .get(lag.saturating_mul(channels)..)
            .unwrap_or(&[]);
        let (snr, count, peak) = signal_snr(&source_samples, aligned);
        (
            format!("{snr:.1} dB over {count} samples (peak {peak}, lag {lag} frames)"),
            snr >= 20.0 && peak > 0,
        )
    };
    let check = ContentCheck {
        check: format!("batch {label} PCM"),
        detail,
        passed,
    };
    if passed {
        Ok(check)
    } else {
        Err(format!("Batch content check failed: {}", check.detail))
    }
}

fn path_str(path: &Path) -> Result<String, String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("path '{}' is not valid UTF-8", path.display()))
}

fn ffmpeg_version() -> Result<String, String> {
    let output = Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map_err(|err| format!("failed to run `ffmpeg -version`: {err}"))?;
    if !output.status.success() {
        return Err("`ffmpeg -version` failed".to_owned());
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .unwrap_or("unknown ffmpeg")
        .trim()
        .to_owned())
}

fn build_fastconv(root: &Path) -> Result<PathBuf, String> {
    println!("==> cargo build --release -p fastconv-cli");
    let output = Command::new(crate::cargo_bin())
        .current_dir(root)
        .args([
            "build",
            "--release",
            "-p",
            "fastconv-cli",
            "--message-format=json",
        ])
        .output()
        .map_err(|err| format!("failed to build fastconv release binary: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "fastconv release build failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let Ok(message) = crate::json::from_str(line) else {
            continue;
        };
        if message.get("reason").and_then(|v| v.as_str()) != Some("compiler-artifact") {
            continue;
        }
        if message
            .get("target")
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            != Some("fastconv")
        {
            continue;
        }
        if let Some(executable) = message.get("executable").and_then(|v| v.as_str()) {
            return Ok(PathBuf::from(executable));
        }
    }
    Err("cargo did not report a fastconv executable artifact".to_owned())
}

fn build_fastconv_fx(root: &Path) -> Result<PathBuf, String> {
    println!("==> cargo build --release --bin fastconv-fx -p fastconv-fx");
    let output = Command::new(crate::cargo_bin())
        .current_dir(root)
        .args([
            "build",
            "--release",
            "--bin",
            "fastconv-fx",
            "-p",
            "fastconv-fx",
            "--message-format=json",
        ])
        .output()
        .map_err(|err| format!("failed to build fastconv-fx release binary: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "fastconv-fx release build failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let Ok(message) = crate::json::from_str(line) else {
            continue;
        };
        if message.get("reason").and_then(|v| v.as_str()) != Some("compiler-artifact") {
            continue;
        }
        if message
            .get("target")
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            != Some("fastconv-fx")
        {
            continue;
        }
        if let Some(executable) = message.get("executable").and_then(|v| v.as_str()) {
            let binary = PathBuf::from(executable);
            if !binary.is_file() {
                return Err(format!(
                    "fastconv-fx executable reported by cargo not found at '{}'",
                    binary.display()
                ));
            }
            return Ok(binary);
        }
    }
    Err("cargo did not report a fastconv-fx executable artifact".to_owned())
}

fn file_size(path: &Path) -> Result<NonZeroU64, String> {
    let meta =
        fs::metadata(path).map_err(|err| format!("missing file '{}': {err}", path.display()))?;
    NonZeroU64::new(meta.len())
        .ok_or_else(|| format!("file '{}' must not be empty", path.display()))
}

fn measure_workload(
    workload: &str,
    tool: &str,
    program: &Path,
    args: &[String],
    input: NonZeroU64,
    output: &Path,
) -> Result<BenchmarkMetrics, String> {
    measure_workload_kind(
        workload,
        tool,
        program,
        args,
        input,
        output,
        MediaKind::Audio,
    )
}

fn measure_workload_kind(
    workload: &str,
    tool: &str,
    program: &Path,
    args: &[String],
    input: NonZeroU64,
    output: &Path,
    kind: MediaKind,
) -> Result<BenchmarkMetrics, String> {
    println!("==> {workload} [{tool}]");
    let mut durations = Vec::with_capacity(REPETITIONS);
    let mut peak = 0_u64;
    for _ in 0..REPETITIONS {
        let (duration, memory) = run_timed(program, args)?;
        durations.push(duration);
        if let PeakMemory::MeasuredBytes(bytes) = memory {
            peak = peak.max(bytes.get());
        }
    }
    durations.sort();
    let duration = durations[durations.len() / 2];
    let output_bytes = file_size(output)?;
    BenchmarkMetrics::new(
        workload,
        kind,
        tool,
        BenchmarkSample {
            duration,
            input_bytes: input,
            output_bytes,
            unit: WorkloadUnit::Bytes,
            peak_memory: NonZeroU64::new(peak)
                .map_or(PeakMemory::Unavailable, PeakMemory::MeasuredBytes),
        },
    )
    .map_err(|err| err.to_string())
}

fn measure_batch(
    workload: &str,
    tool: &str,
    program: &Path,
    args: &[String],
    input: NonZeroU64,
    inputs: &[PathBuf],
    out_dir: &Path,
) -> Result<BenchmarkMetrics, String> {
    println!("==> {workload} [{tool}]");
    let mut durations = Vec::with_capacity(REPETITIONS);
    let mut peak = 0_u64;
    for _ in 0..REPETITIONS {
        let started = Instant::now();
        if program == Path::new("ffmpeg") {
            for source in inputs {
                let name = source
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| "audio input has no UTF-8 stem".to_owned())?;
                let out = path_str(&out_dir.join(format!("{name}.flac")))?;
                let in_path = path_str(source)?;
                let (_, memory) = run_timed(
                    Path::new("ffmpeg"),
                    &[
                        "-i".to_owned(),
                        in_path,
                        "-c:a".to_owned(),
                        "flac".to_owned(),
                        "-compression_level".to_owned(),
                        "5".to_owned(),
                        "-sample_fmt".to_owned(),
                        "s16".to_owned(),
                        out,
                    ],
                )?;
                if let PeakMemory::MeasuredBytes(bytes) = memory {
                    peak = peak.max(bytes.get());
                }
            }
        } else {
            let (_, memory) = run_timed(program, args)?;
            if let PeakMemory::MeasuredBytes(bytes) = memory {
                peak = peak.max(bytes.get());
            }
        }
        durations.push(started.elapsed());
    }
    durations.sort();
    let duration = durations[durations.len() / 2];
    let mut output_total = 0_u64;
    for source in inputs {
        let name = source
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| "audio input has no UTF-8 stem".to_owned())?;
        output_total = output_total
            .checked_add(file_size(&out_dir.join(format!("{name}.flac")))?.get())
            .ok_or_else(|| "batch output byte size overflow".to_owned())?;
    }
    let output_bytes =
        NonZeroU64::new(output_total).ok_or_else(|| "batch produced no output bytes".to_owned())?;
    BenchmarkMetrics::new(
        workload,
        MediaKind::Audio,
        tool,
        BenchmarkSample {
            duration,
            input_bytes: input,
            output_bytes,
            unit: WorkloadUnit::Bytes,
            peak_memory: NonZeroU64::new(peak)
                .map_or(PeakMemory::Unavailable, PeakMemory::MeasuredBytes),
        },
    )
    .map_err(|err| err.to_string())
}

fn run_timed(program: &Path, args: &[String]) -> Result<(Duration, PeakMemory), String> {
    let started = Instant::now();
    let prefix: &[&str] = if program == Path::new("ffmpeg") {
        &["-nostdin", "-y", "-hide_banner", "-loglevel", "error"]
    } else {
        &[]
    };
    let mut child = Command::new(program)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .args(prefix)
        .args(args)
        .spawn()
        .map_err(|err| format!("failed to launch '{}': {err}", program.display()))?;
    let pid = child.id();
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| "failed to capture stderr pipe".to_owned())?;

    let (status, peak, stderr) = thread::scope(|scope| {
        let reader = scope.spawn(move || -> Result<String, String> {
            let mut buf = String::new();
            let mut pipe = stderr_pipe;
            pipe.read_to_string(&mut buf)
                .map_err(|err| format!("failed to read stderr: {err}"))?;
            Ok(buf)
        });
        let mut peak = 0_u64;
        let status = loop {
            if let Some(bytes) = sample_peak_rss(pid) {
                peak = peak.max(bytes);
            }
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => thread::sleep(Duration::from_millis(2)),
                Err(err) => break Err(format!("failed while waiting for process: {err}")),
            }
        };
        (status, peak, reader.join())
    });

    let duration = started.elapsed();
    let status = status?;
    let stderr = stderr.unwrap_or_else(|_| Err("stderr reader thread panicked".to_owned()))?;
    if !status.success() {
        return Err(format!(
            "'{}' failed with {status}: {}",
            program.display(),
            stderr.trim()
        ));
    }
    Ok((
        duration,
        NonZeroU64::new(peak).map_or(PeakMemory::Unavailable, PeakMemory::MeasuredBytes),
    ))
}

#[cfg(target_os = "linux")]
fn sample_peak_rss(pid: u32) -> Option<u64> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|kb| kb.parse::<u64>().ok())
                .and_then(|kb| kb.checked_mul(1024));
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn sample_peak_rss(_pid: u32) -> Option<u64> {
    None
}

/// Resolves an exact duration: ffprobe's stream duration when trustworthy, otherwise the decoded
/// sample count. Raw ADTS AAC only carries a bitrate-based estimate and some muxers omit the
/// per-stream duration entirely, so counting frames is the reliable measurement in those cases.
fn exact_duration(
    output: &Path,
    stream: &FfprobeStream,
    format: Option<&FfprobeFormat>,
    rate: u32,
    channels: u32,
) -> Result<f64, String> {
    let stream_duration = stream
        .duration
        .as_deref()
        .and_then(|v| v.parse::<f64>().ok());
    let raw_adts_aac = output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("aac"));
    if !raw_adts_aac && stream_duration.is_some() {
        return Ok(stream_duration.unwrap_or(0.0));
    }
    let samples = decode_via_ffmpeg_i16(output)?;
    let decoded = f64::from(u32::try_from(samples.len()).unwrap_or(u32::MAX))
        / (f64::from(rate) * f64::from(channels));
    if decoded > 0.0 {
        Ok(decoded)
    } else {
        Ok(format
            .and_then(|entry| entry.duration.as_deref())
            .and_then(|v| v.parse::<f64>().ok())
            .or(stream_duration)
            .unwrap_or(0.0))
    }
}

fn validate(
    output: &Path,
    workload: &str,
    tool: &str,
    codec: &str,
    rate: u32,
    channels: u32,
    duration: f64,
) -> Result<AudioValidation, String> {
    let decode = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args([
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            &path_str(output)?,
            "-f",
            "null",
            "-",
        ])
        .output()
        .map_err(|err| format!("failed to decode '{}': {err}", output.display()))?;
    if !decode.status.success() {
        return Err(format!(
            "output '{}' is not decodable: {}",
            output.display(),
            String::from_utf8_lossy(&decode.stderr).trim()
        ));
    }

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,duration:format=duration",
            "-of",
            "json",
            &path_str(output)?,
        ])
        .output()
        .map_err(|err| format!("failed to run ffprobe on '{}': {err}", output.display()))?;
    if !probe.status.success() {
        return Err(format!(
            "ffprobe failed for '{}': {}",
            output.display(),
            String::from_utf8_lossy(&probe.stderr).trim()
        ));
    }
    let parsed: FfprobeOutput = crate::json::parse(&probe.stdout)
        .map_err(|err| format!("invalid ffprobe JSON for '{}': {err}", output.display()))?;
    let stream = parsed
        .streams
        .first()
        .ok_or_else(|| format!("no audio stream in '{}'", output.display()))?;
    let actual_rate = stream
        .sample_rate
        .as_deref()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    let actual_channels = stream.channels.unwrap_or(0);
    let actual_duration = exact_duration(
        output,
        stream,
        parsed.format.as_ref(),
        actual_rate,
        actual_channels,
    )?;

    if stream.codec_name != codec {
        return Err(format!(
            "unexpected codec '{}' in '{}' (expected {codec})",
            stream.codec_name,
            output.display()
        ));
    }
    if actual_rate != rate {
        return Err(format!(
            "unexpected sample rate {actual_rate} Hz in '{}' (expected {rate})",
            output.display()
        ));
    }
    if actual_channels != channels {
        return Err(format!(
            "unexpected channel count {actual_channels} in '{}' (expected {channels})",
            output.display()
        ));
    }
    if (actual_duration - duration).abs() > EXPECTED_DURATION_TOLERANCE {
        return Err(format!(
            "unexpected duration {actual_duration:.3}s in '{}' (expected {duration:.3}s)",
            output.display()
        ));
    }

    Ok(AudioValidation {
        workload: workload.to_owned(),
        tool: tool.to_owned(),
        codec: stream.codec_name.clone(),
        sample_rate: actual_rate,
        channels: actual_channels,
        duration_secs: actual_duration,
    })
}

fn factor_label(factor: f64) -> String {
    format!("{factor:.1}").replace('.', "_")
}

fn check_non_silent(output: &Path, label: &str) -> Result<ContentCheck, String> {
    let samples = decode_via_ffmpeg_i16(output)?;
    let peak = samples
        .iter()
        .map(|sample| i32::from(*sample).abs())
        .max()
        .unwrap_or(0);
    let passed = peak > 0;
    let check = ContentCheck {
        check: format!("{label} non-silent"),
        detail: format!("peak {peak} across {} decoded samples", samples.len()),
        passed,
    };
    if passed {
        Ok(check)
    } else {
        Err(format!("{} failed: {}", check.check, check.detail))
    }
}

fn parse_frame_rate(rate: &str) -> f64 {
    let (numerator, denominator) = rate.split_once('/').unwrap_or((rate, "1"));
    let numerator = numerator.parse::<f64>().unwrap_or(0.0);
    let denominator = denominator.parse::<f64>().unwrap_or(0.0);
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

fn sync_stream_duration(
    stream: &SyncProbeStream,
    format: Option<&FfprobeFormat>,
) -> Result<f64, String> {
    if let Some(secs) = stream
        .duration
        .as_deref()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|secs| *secs > 0.0)
    {
        return Ok(secs);
    }
    if let (Some(frames), Some(rate)) = (
        stream
            .nb_frames
            .as_deref()
            .and_then(|value| value.parse::<f64>().ok()),
        stream.avg_frame_rate.as_deref(),
    ) {
        let fps = parse_frame_rate(rate);
        if fps > 0.0 && frames > 0.0 {
            return Ok(frames / fps);
        }
    }
    format
        .and_then(|entry| entry.duration.as_deref())
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|secs| *secs > 0.0)
        .ok_or_else(|| {
            format!(
                "ffprobe did not report a usable duration for the {} stream",
                stream.codec_type
            )
        })
}

/// Decodes the whole output with `FFmpeg` and checks that `ffprobe` sees both a video and an audio
/// stream whose durations agree with each other, and whose durations both match the expected
/// retimed duration, within [`AV_SYNC_TOLERANCE`].
fn validate_av_sync(
    output: &Path,
    workload: &str,
    tool: &str,
    expected_duration: f64,
) -> Result<AvSyncValidation, String> {
    let decode = Command::new("ffmpeg")
        .stdin(Stdio::null())
        .args([
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            &path_str(output)?,
            "-f",
            "null",
            "-",
        ])
        .output()
        .map_err(|err| format!("failed to decode '{}': {err}", output.display()))?;
    if !decode.status.success() {
        return Err(format!(
            "output '{}' is not decodable: {}",
            output.display(),
            String::from_utf8_lossy(&decode.stderr).trim()
        ));
    }

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,duration,nb_frames,avg_frame_rate:format=duration",
            "-of",
            "json",
            &path_str(output)?,
        ])
        .output()
        .map_err(|err| format!("failed to run ffprobe on '{}': {err}", output.display()))?;
    if !probe.status.success() {
        return Err(format!(
            "ffprobe failed for '{}': {}",
            output.display(),
            String::from_utf8_lossy(&probe.stderr).trim()
        ));
    }
    let parsed: SyncProbeOutput = crate::json::parse(&probe.stdout)
        .map_err(|err| format!("invalid ffprobe JSON for '{}': {err}", output.display()))?;
    let video = parsed
        .streams
        .iter()
        .find(|stream| stream.codec_type == "video")
        .ok_or_else(|| format!("no video stream in '{}'", output.display()))?;
    let audio = parsed
        .streams
        .iter()
        .find(|stream| stream.codec_type == "audio")
        .ok_or_else(|| format!("no audio stream in '{}'", output.display()))?;
    let video_duration = sync_stream_duration(video, parsed.format.as_ref())?;
    let audio_duration = sync_stream_duration(audio, parsed.format.as_ref())?;
    let delta = (video_duration - audio_duration).abs();
    if delta > AV_SYNC_TOLERANCE {
        return Err(format!(
            "A/V duration mismatch in '{}': video {video_duration:.3}s vs audio {audio_duration:.3}s (delta {delta:.3}s > {AV_SYNC_TOLERANCE}s)",
            output.display()
        ));
    }
    if (video_duration - expected_duration).abs() > AV_SYNC_TOLERANCE {
        return Err(format!(
            "unexpected retimed video duration {video_duration:.3}s in '{}' (expected {expected_duration:.3}s)",
            output.display()
        ));
    }
    if (audio_duration - expected_duration).abs() > AV_SYNC_TOLERANCE {
        return Err(format!(
            "unexpected retimed audio duration {audio_duration:.3}s in '{}' (expected {expected_duration:.3}s)",
            output.display()
        ));
    }
    Ok(AvSyncValidation {
        workload: workload.to_owned(),
        tool: tool.to_owned(),
        video_codec: video.codec_name.clone(),
        audio_codec: audio.codec_name.clone(),
        video_duration_secs: video_duration,
        audio_duration_secs: audio_duration,
        delta_secs: delta,
        passed: true,
    })
}

/// One preserve-pitch speed row: `fastconv-fx audio --speed --audio-speed preserve-pitch` against
/// the `ffmpeg -af atempo` reference. Both sides get the same input and the same WAV/PCM class.
fn run_preserve_pitch_pair(
    env: &SpeedEnv<'_>,
    factor: f64,
    results: &mut Vec<BenchmarkMetrics>,
    validation: &mut Vec<AudioValidation>,
    content_checks: &mut Vec<ContentCheck>,
) -> Result<(), String> {
    let tag = factor_label(factor);
    let workload = format!("audio_speed_{tag}_preserve_pitch");
    let expected_duration = env.input_duration / factor;

    let fastconv_out = env.tmp.join(format!("speed_{tag}_fastconv.wav"));
    let fastconv_args = vec![
        "audio".to_owned(),
        path_str(env.wav)?,
        path_str(&fastconv_out)?,
        "--speed".to_owned(),
        factor.to_string(),
        "--to".to_owned(),
        "wav".to_owned(),
        "--audio-speed".to_owned(),
        "preserve-pitch".to_owned(),
    ];
    results.push(measure_workload(
        &workload,
        "fastconv-fx (wsola preserve-pitch)",
        env.fx,
        &fastconv_args,
        env.wav_bytes,
        &fastconv_out,
    )?);
    validation.push(validate(
        &fastconv_out,
        &workload,
        "fastconv-fx",
        "pcm_s16le",
        env.sample_rate,
        env.channels,
        expected_duration,
    )?);
    content_checks.push(check_non_silent(
        &fastconv_out,
        "fastconv-fx preserve-pitch",
    )?);

    let ffmpeg_out = env.tmp.join(format!("speed_{tag}_ffmpeg.wav"));
    let ffmpeg_args = vec![
        "-i".to_owned(),
        path_str(env.wav)?,
        "-af".to_owned(),
        format!("atempo={factor}"),
        path_str(&ffmpeg_out)?,
    ];
    results.push(measure_workload(
        &workload,
        &format!("ffmpeg (atempo={factor})"),
        Path::new("ffmpeg"),
        &ffmpeg_args,
        env.wav_bytes,
        &ffmpeg_out,
    )?);
    validation.push(validate(
        &ffmpeg_out,
        &workload,
        "ffmpeg",
        "pcm_s16le",
        env.sample_rate,
        env.channels,
        expected_duration,
    )?);
    content_checks.push(check_non_silent(&ffmpeg_out, "ffmpeg atempo")?);
    Ok(())
}

/// Additional fastconv-only row for the pitch-shifting `resample` audio-speed mode.
fn run_resample_row(
    env: &SpeedEnv<'_>,
    results: &mut Vec<BenchmarkMetrics>,
    validation: &mut Vec<AudioValidation>,
    content_checks: &mut Vec<ContentCheck>,
) -> Result<(), String> {
    let factor = 1.5_f64;
    let workload = "audio_speed_1_5_resample";
    let output = env.tmp.join("speed_1_5_resample_fastconv.wav");
    let args = vec![
        "audio".to_owned(),
        path_str(env.wav)?,
        path_str(&output)?,
        "--speed".to_owned(),
        factor.to_string(),
        "--to".to_owned(),
        "wav".to_owned(),
        "--audio-speed".to_owned(),
        "resample".to_owned(),
    ];
    results.push(measure_workload(
        workload,
        "fastconv-fx (resample)",
        env.fx,
        &args,
        env.wav_bytes,
        &output,
    )?);
    validation.push(validate(
        &output,
        workload,
        "fastconv-fx",
        "pcm_s16le",
        env.sample_rate,
        env.channels,
        env.input_duration / factor,
    )?);
    content_checks.push(check_non_silent(&output, "fastconv-fx resample")?);
    Ok(())
}

fn run_av_sync_rows(
    env: &SpeedEnv<'_>,
    results: &mut Vec<BenchmarkMetrics>,
    sync_validation: &mut Vec<AvSyncValidation>,
) -> Result<(), String> {
    let speed_workload = "av_sync_video_speed_1_5";
    let speed_out = env.tmp.join("video_speed_1_5.mp4");
    let speed_factor = 1.5_f64;
    let speed_args = vec![
        "video".to_owned(),
        path_str(&env.video)?,
        path_str(&speed_out)?,
        "--speed".to_owned(),
        speed_factor.to_string(),
    ];
    results.push(measure_workload_kind(
        speed_workload,
        "fastconv-fx (video --speed 1.5)",
        env.fx,
        &speed_args,
        env.video_bytes,
        &speed_out,
        MediaKind::Video,
    )?);
    sync_validation.push(validate_av_sync(
        &speed_out,
        speed_workload,
        "fastconv-fx (video --speed 1.5)",
        f64::from(AV_SYNC_CLIP_SECS) / speed_factor,
    )?);

    let conform_workload = "av_sync_video_conform";
    let conform_out = env.tmp.join("video_conform_60fps.mp4");
    let conform_args = vec![
        "video".to_owned(),
        path_str(&env.video)?,
        path_str(&conform_out)?,
        "--fps-mode".to_owned(),
        "conform".to_owned(),
        "--fps".to_owned(),
        VIDEO_FPS.to_string(),
    ];
    results.push(measure_workload_kind(
        conform_workload,
        "fastconv-fx (video --fps-mode conform)",
        env.fx,
        &conform_args,
        env.video_bytes,
        &conform_out,
        MediaKind::Video,
    )?);
    // Conform keeps every frame and retimes it to the target rate. The fixture and the target are
    // both VIDEO_FPS, so clip_frames / VIDEO_FPS == AV_SYNC_CLIP_SECS.
    let conform_expected = f64::from(AV_SYNC_CLIP_SECS);
    sync_validation.push(validate_av_sync(
        &conform_out,
        conform_workload,
        "fastconv-fx (video --fps-mode conform)",
        conform_expected,
    )?);
    Ok(())
}

/// Derives a lossless 5-second clip: the full 600-frame CPU decode exceeds the pipeline's 1 GiB
/// per-track budget before A/V-sync retiming can run. `-c copy` keeps the exact H.264/AAC payloads,
/// so both the speed and conform rows receive the same streams the fixture provides.
fn derive_av_sync_clip(source: &Path, tmp: &Path) -> Result<PathBuf, String> {
    let clip = tmp.join("video_av_sync_5s.mp4");
    let clip_secs = AV_SYNC_CLIP_SECS.to_string();
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-t", clip_secs.as_str()])
        .arg("-i")
        .arg(source)
        .args(["-c", "copy"])
        .arg(&clip)
        .status()
        .map_err(|err| format!("failed to derive A/V-sync clip: {err}"))?;
    if !status.success() {
        return Err(format!("failed to derive A/V-sync clip with {status}"));
    }
    Ok(clip)
}

/// Runs the audio-speed head-to-head (`fastconv-fx audio --speed --audio-speed` vs. `ffmpeg
/// -af atempo`) plus decoded-duration, non-silence and A/V-sync validation on the existing
/// fixtures.
///
/// # Errors
///
/// Returns a diagnostic when fixtures are missing, `ffmpeg`/`ffprobe` is unavailable, the
/// `fastconv-fx` release binary cannot be built, a conversion fails, or an output fails
/// duration/codec/A/V-sync validation.
// Deliberately linear: build, measure each workload, validate, then report. Splitting it would
// obscure the measurement order that makes the results reproducible.
#[allow(
    clippy::too_many_lines,
    reason = "The audio-speed benchmark must build, measure and validate in one fixed order so results stay reproducible"
)]
pub fn run_audio_speed(root: &Path) -> Result<(), String> {
    let hardware = fastconv_probe::detect_host_hardware()
        .map_err(|err| format!("failed to probe host hardware: {err}"))?;
    let ffmpeg_version = ffmpeg_version()?;
    let wav = audio_wav_path(root);
    let video = video_mp4_path(root);
    for path in [&wav, &video] {
        if !fixtures::is_non_empty_file(path) {
            return Err(format!(
                "missing or empty fixture '{}'; run `cargo xtask gen-fixtures` first",
                path.display()
            ));
        }
    }
    let fx = build_fastconv_fx(root)?;

    let bench_dir = root.join("bench-output");
    let run_id = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos())
    );
    let tmp = bench_dir.join(format!("tmp_audio_speed_{run_id}"));
    fs::create_dir_all(&bench_dir)
        .map_err(|err| format!("failed to create '{}': {err}", bench_dir.display()))?;
    if tmp.exists() {
        fs::remove_dir_all(&tmp)
            .map_err(|err| format!("failed to clean '{}': {err}", tmp.display()))?;
    }
    fs::create_dir_all(&tmp)
        .map_err(|err| format!("failed to create '{}': {err}", tmp.display()))?;

    let av_sync_video = derive_av_sync_clip(&video, &tmp)?;
    let av_sync_video_bytes = file_size(&av_sync_video)?;

    println!("ffmpeg        : {ffmpeg_version}");
    println!("fastconv-fx   : {}", fx.display());
    println!("A/V sync clip : {}", av_sync_video.display());

    let env = SpeedEnv {
        wav: &wav,
        wav_bytes: file_size(&wav)?,
        video: av_sync_video,
        video_bytes: av_sync_video_bytes,
        fx: &fx,
        tmp: &tmp,
        input_duration: f64::from(fixtures::AUDIO_DURATION_SECS),
        sample_rate: fixtures::AUDIO_SAMPLE_RATE,
        channels: u32::from(fixtures::AUDIO_CHANNELS),
    };

    let mut results = Vec::new();
    let mut validation = Vec::new();
    let mut content_checks = Vec::new();
    let mut sync_validation = Vec::new();

    for factor in SPEED_FACTORS {
        run_preserve_pitch_pair(
            &env,
            factor,
            &mut results,
            &mut validation,
            &mut content_checks,
        )?;
    }
    run_resample_row(&env, &mut results, &mut validation, &mut content_checks)?;
    run_av_sync_rows(&env, &mut results, &mut sync_validation)?;

    println!();
    print!("{}", format_baseline_table(&results));
    println!("Audio speed output validation (decoded with FFmpeg, inspected with ffprobe):");
    for entry in &validation {
        println!(
            "  {:<34} {:<26} codec={:<10} rate={} Hz channels={} duration={:.3}s",
            entry.workload,
            entry.tool,
            entry.codec,
            entry.sample_rate,
            entry.channels,
            entry.duration_secs
        );
    }
    println!("A/V sync validation (ffprobe stream durations):");
    for entry in &sync_validation {
        println!(
            "  [{}] {:<30} video={} {:.3}s audio={} {:.3}s delta={:.3}s",
            if entry.passed { "PASS" } else { "FAIL" },
            entry.workload,
            entry.video_codec,
            entry.video_duration_secs,
            entry.audio_codec,
            entry.audio_duration_secs,
            entry.delta_secs
        );
    }
    println!("Audio speed content checks (decoded with FFmpeg):");
    for check in &content_checks {
        println!(
            "  [{}] {:<36} {}",
            if check.passed { "PASS" } else { "FAIL" },
            check.check,
            check.detail
        );
    }

    let report = AudioSpeedReport {
        schema_version: 1,
        ffmpeg_version,
        hardware,
        results,
        validation,
        sync_validation,
        content_checks,
    };
    let json = crate::json::to_string_pretty(
        &report
            .to_json()
            .map_err(|err| format!("failed to serialize audio speed benchmark: {err}"))?,
    )?;
    let json_path = bench_dir.join("audio-speed-head-to-head.json");
    fs::write(&json_path, format!("{json}\n"))
        .map_err(|err| format!("failed to write '{}': {err}", json_path.display()))?;
    println!();
    println!("audio speed benchmark saved: {}", json_path.display());

    fs::remove_dir_all(&tmp)
        .map_err(|err| format!("failed to clean '{}': {err}", tmp.display()))?;
    Ok(())
}

impl ToJson for ContentCheck {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("check", self.check.to_json()?),
            ("detail", self.detail.to_json()?),
            ("passed", self.passed.to_json()?),
        ]))
    }
}

impl ToJson for AudioBenchReport {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("schema_version", self.schema_version.to_json()?),
            ("ffmpeg_version", self.ffmpeg_version.to_json()?),
            ("hardware", self.hardware.to_json()?),
            ("results", self.results.to_json()?),
            ("validation", self.validation.to_json()?),
            ("content_checks", self.content_checks.to_json()?),
        ]))
    }
}

impl ToJson for AudioValidation {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("workload", self.workload.to_json()?),
            ("tool", self.tool.to_json()?),
            ("codec", self.codec.to_json()?),
            ("sample_rate", self.sample_rate.to_json()?),
            ("channels", self.channels.to_json()?),
            ("duration_secs", self.duration_secs.to_json()?),
        ]))
    }
}

impl ToJson for AudioSpeedReport {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("schema_version", self.schema_version.to_json()?),
            ("ffmpeg_version", self.ffmpeg_version.to_json()?),
            ("hardware", self.hardware.to_json()?),
            ("results", self.results.to_json()?),
            ("validation", self.validation.to_json()?),
            ("sync_validation", self.sync_validation.to_json()?),
            ("content_checks", self.content_checks.to_json()?),
        ]))
    }
}

impl ToJson for AvSyncValidation {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("workload", self.workload.to_json()?),
            ("tool", self.tool.to_json()?),
            ("video_codec", self.video_codec.to_json()?),
            ("audio_codec", self.audio_codec.to_json()?),
            ("video_duration_secs", self.video_duration_secs.to_json()?),
            ("audio_duration_secs", self.audio_duration_secs.to_json()?),
            ("delta_secs", self.delta_secs.to_json()?),
            ("passed", self.passed.to_json()?),
        ]))
    }
}

impl FromJson for FfprobeOutput {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            streams: crate::json::required(fields, "streams")?,
            format: crate::json::optional(fields, "format")?,
        })
    }
}

impl FromJson for SyncProbeOutput {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            streams: crate::json::required(fields, "streams")?,
            format: crate::json::optional(fields, "format")?,
        })
    }
}

impl FromJson for SyncProbeStream {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            codec_type: crate::json::required(fields, "codec_type")?,
            codec_name: crate::json::required(fields, "codec_name")?,
            duration: crate::json::optional(fields, "duration")?,
            nb_frames: crate::json::optional(fields, "nb_frames")?,
            avg_frame_rate: crate::json::optional(fields, "avg_frame_rate")?,
        })
    }
}

impl FromJson for FfprobeFormat {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            duration: crate::json::optional(fields, "duration")?,
        })
    }
}

impl FromJson for FfprobeStream {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let fields = crate::json::as_object(value)?;
        Ok(Self {
            codec_name: crate::json::required(fields, "codec_name")?,
            sample_rate: crate::json::optional(fields, "sample_rate")?,
            channels: crate::json::optional(fields, "channels")?,
            duration: crate::json::optional(fields, "duration")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{factor_label, parse_frame_rate};

    #[test]
    fn derives_speed_labels_from_factors() {
        assert_eq!(factor_label(0.5), "0_5");
        assert_eq!(factor_label(1.5), "1_5");
        assert_eq!(factor_label(2.0), "2_0");
    }

    #[test]
    fn parses_frame_rates() {
        assert_eq!(parse_frame_rate("60/1"), 60.0);
        assert_eq!(parse_frame_rate("30000/1001"), 30000.0 / 1001.0);
        assert_eq!(parse_frame_rate("24"), 24.0);
        assert_eq!(parse_frame_rate("0/0"), 0.0);
    }

    #[test]
    fn derives_batch_output_names_from_input_stems() {
        let names = ["track.wav", "track.flac", "track.mp3", "track.ogg"];
        let outputs: Vec<String> = names
            .iter()
            .map(|name| {
                let stem = name.rsplit_once('.').map_or(*name, |(stem, _)| stem);
                format!("{stem}.flac")
            })
            .collect();
        assert_eq!(outputs, ["track.flac"; 4]);
    }

    #[test]
    fn parses_ffprobe_audio_json() -> Result<(), String> {
        let sample = r#"{"streams":[{"codec_name":"aac","sample_rate":"48000","channels":2,"duration":"3.5"}],"format":{"duration":"3.5"}}"#;
        let parsed: super::FfprobeOutput = crate::json::parse_str(sample)?;
        assert_eq!(parsed.streams[0].codec_name, "aac");
        assert_eq!(parsed.streams[0].sample_rate.as_deref(), Some("48000"));
        assert_eq!(parsed.streams[0].channels, Some(2));
        assert_eq!(parsed.streams[0].duration.as_deref(), Some("3.5"));
        assert_eq!(
            parsed.format.and_then(|format| format.duration).as_deref(),
            Some("3.5")
        );
        Ok(())
    }

    #[test]
    fn prints_audio_report_shape_subset() -> Result<(), String> {
        use crate::json::{JsonValue, ToJson};

        let validation = super::AudioValidation {
            workload: "wav".to_owned(),
            tool: "fastconv".to_owned(),
            codec: "pcm_s16le".to_owned(),
            sample_rate: 48_000,
            channels: 2,
            duration_secs: 1.5,
        };
        let check = super::ContentCheck {
            check: "rms".to_owned(),
            detail: "ok".to_owned(),
            passed: true,
        };
        let value = JsonValue::object(vec![
            ("validation", vec![validation].to_json()?),
            ("content_checks", vec![check].to_json()?),
        ]);
        assert_eq!(
            crate::json::to_string(&value)?,
            concat!(
                "{\"validation\":[{\"workload\":\"wav\",\"tool\":\"fastconv\",",
                "\"codec\":\"pcm_s16le\",\"sample_rate\":48000,\"channels\":2,",
                "\"duration_secs\":1.5}],\"content_checks\":[{\"check\":\"rms\",",
                "\"detail\":\"ok\",\"passed\":true}]}"
            )
        );
        Ok(())
    }
}
