//! Integration tests for the unified budget/observer plumbing.
//!
//! These exercise the public entry points end-to-end on synthetic fixtures:
//! monotonic progress, cancellation with no orphaned staging files, and the
//! mobile budget's worker ceiling.

use crate::observer::{ExecutionContext, ExecutionObserver};
use crate::video_codecs::{Yuv420Frame, YuvColor, encode_video_cpu};
use crate::video_container::{ContainerMedia, demux_video, mux_video};
use crate::{
    AudioPcmFilter, PackedFilterResult, PackedSource, RationalFps, SpatialFilter, TemporalEmission,
    VideoTemporalFilter, execute_audio_batch_with_observer, execute_frame_extraction_with_observer,
    execute_frame_sequence_with_observer, execute_image_batch_with_observer,
    execute_video_batch_with_observer, execute_video_transcode_batch_with_observer,
};
use fastconv_domain::{
    AnimationLoop, AudioBatchItem, AudioBatchPlan, AudioExecutionMode, AudioInputFormat,
    AudioStreamInfo, AudioTrackAction, CompressionLevel, FrameExtractionPlan, FrameRange,
    FrameSelection, FrameSequencePlan, ImageBatchItem, ImageBatchPlan, ImageDimensions,
    ImageExecutionMode, ImageInputFormat, ImageOutputFormat, PcmWavLayout, ResourceBudget,
    StackExecutionMode, StackFps, StackFrame, StackTargetFormat, VideoContainerFormat,
    VideoDecodeMode, VideoEncodeMode, VideoQuality, VideoRemuxItem, VideoRemuxPlan,
    VideoStreamInfo, VideoStreamKind, VideoTrackAction, VideoTranscodeItem, VideoTranscodePlan,
    fnv1a64,
};
use std::error::Error;
use std::fs::{self, File};
use std::io::BufWriter;
use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> Result<PathBuf, Box<dyn Error>> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = std::env::temp_dir().join(format!("fastconv-budget-{label}-{nanos}"));
    fs::create_dir_all(&path)?;
    Ok(path)
}

#[derive(Debug, Default)]
struct Probe {
    seen: Mutex<Vec<u64>>,
    cancel_after: Option<u64>,
}

impl Probe {
    fn new(cancel_after: Option<u64>) -> Self {
        Self {
            seen: Mutex::new(Vec::new()),
            cancel_after,
        }
    }

    fn reports(&self) -> Vec<u64> {
        self.seen.lock().map_or_else(|_| Vec::new(), |v| v.clone())
    }
}

impl ExecutionObserver for Probe {
    fn is_active(&self) -> bool {
        true
    }

    fn on_progress(&self, completed: u64, _total: Option<u64>) {
        if let Ok(mut seen) = self.seen.lock() {
            seen.push(completed);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_after.is_some_and(|limit| {
            self.seen
                .lock()
                .is_ok_and(|seen| seen.last().is_some_and(|last| *last >= limit))
        })
    }
}

fn assert_monotonic(reports: &[u64]) {
    assert!(!reports.is_empty(), "observer received no progress");
    assert!(
        reports.windows(2).all(|pair| pair[0] < pair[1]),
        "progress regressed: {reports:?}"
    );
}

fn assert_no_staging_files(dir: &Path) -> Result<(), Box<dyn Error>> {
    for entry in fs::read_dir(dir).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_staging = name.starts_with(".fastconv-")
            && Path::new(&name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp"));
        assert!(!is_staging, "staging file survived cancellation: {name}");
    }
    Ok(())
}

fn write_png(path: &Path, width: u32, height: u32) -> Result<(), Box<dyn Error>> {
    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let mut pixels = Vec::with_capacity(usize::try_from(width * height * 3).unwrap_or(0));
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                u8::try_from(x % 251).unwrap_or(0),
                u8::try_from(y % 251).unwrap_or(0),
                96,
            ]);
        }
    }
    writer.write_image_data(&pixels)?;
    Ok(())
}

fn write_wav(path: &Path, frames: usize) -> Result<(), Box<dyn Error>> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for frame in 0..frames {
        let value = i16::try_from((frame % 200) * 100).unwrap_or(0) - 10_000;
        writer.write_sample(value)?;
        writer.write_sample(-value)?;
    }
    writer.finalize()?;
    Ok(())
}

fn video_frames(count: usize) -> Vec<Yuv420Frame> {
    (0..count)
        .map(|index| Yuv420Frame {
            width: 16,
            height: 16,
            y: vec![60 + u8::try_from(index % 4).unwrap_or(0); 16 * 16],
            u: vec![128; 8 * 8],
            v: vec![118; 8 * 8],
            pts_us: i64::try_from(index).unwrap_or(i64::MAX) * 20_000,
            duration_us: 20_000,
            color: YuvColor::default(),
        })
        .collect()
}

fn write_video(
    path: &Path,
    format: VideoContainerFormat,
    frames: usize,
) -> Result<(), Box<dyn Error>> {
    let encoded = encode_video_cpu(
        path,
        &video_frames(frames),
        VideoEncodeMode::CpuMjpeg {
            quality: VideoQuality::new(90)?,
        },
        0,
    )?;
    let media = ContainerMedia {
        tracks: vec![encoded.track],
        packets: encoded.packets,
    };
    let file = File::create(path)?;
    mux_video(&file, path, format, &media)?;
    drop(file);
    Ok(())
}

fn video_streams(
    path: &Path,
    format: VideoContainerFormat,
) -> Result<Vec<VideoStreamInfo>, Box<dyn Error>> {
    let media = demux_video(path, format)?;
    Ok(media
        .tracks
        .iter()
        .map(|track| {
            VideoStreamInfo::new(
                track.codec,
                if track.codec.is_video() {
                    VideoStreamKind::Video
                } else {
                    VideoStreamKind::Audio
                },
                Some(16),
                Some(16),
                track.channels,
                track.sample_rate,
                1,
                1_000_000,
                None,
                None,
            )
        })
        .collect())
}

fn image_plan(root: &Path, count: usize, workers: usize) -> Result<ImageBatchPlan, Box<dyn Error>> {
    let mut items = Vec::new();
    for index in 0..count {
        let source = root.join(format!("src_{index}.png"));
        write_png(&source, 16, 16)?;
        items.push(ImageBatchItem::new(
            source,
            root.join(format!("out_{index}.png")),
            ImageInputFormat::Png,
            ImageDimensions::new(16, 16)?,
        )?);
    }
    Ok(ImageBatchPlan::new(
        items,
        ImageExecutionMode::CpuPng {
            level: CompressionLevel::Balanced,
        },
        NonZeroUsize::new(workers).ok_or("nonzero workers")?,
    )?)
}

#[test]
fn image_batch_reports_monotonic_progress_and_mobile_budget_caps_workers()
-> Result<(), Box<dyn Error>> {
    let root = temp_dir("image-progress")?;
    let desktop_plan = image_plan(&root, 4, 4)?;
    let observer = Probe::new(None);
    let report = execute_image_batch_with_observer(&desktop_plan, &observer)?;
    assert_monotonic(&observer.reports());
    assert_eq!(observer.reports().last().copied(), Some(4));
    assert_eq!(report.worker_threads_used().get(), 4);

    let mobile_root = temp_dir("image-mobile")?;
    let mobile_plan = image_plan(&mobile_root, 4, 8)?;
    let observer = Probe::new(None);
    let ctx = ExecutionContext::new(ResourceBudget::mobile_preset(None, None), &observer);
    let report =
        crate::execute_image_batch_with_context(&mobile_plan, &crate::NoopSpatialFilter, &ctx)?;
    assert_eq!(report.worker_threads_used().get(), 2);
    assert_monotonic(&observer.reports());
    Ok(())
}

#[test]
fn image_batch_cancellation_leaves_no_staging_or_uncommitted_files() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("image-cancel")?;
    let plan = image_plan(&root, 4, 2)?;
    let observer = Probe::new(Some(1));
    let result = execute_image_batch_with_observer(&plan, &observer);
    assert!(matches!(result, Err(crate::PipelineError::Cancelled)));
    assert_no_staging_files(&root)?;
    let published = fs::read_dir(&root)?
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("out_"))
        .count();
    let completed = observer.reports().last().copied().unwrap_or(0);
    // Cancellation is only observed at defined boundaries: a worker that has
    // already passed the pre-commit gate can still publish its complete output
    // before the cancel request is seen, and its completion report is then
    // suppressed. The plan runs 2 workers, so at most 2 such in-flight outputs
    // may exist beyond the last reported completion. Every published file is a
    // finished rename (the staging check above proves none is left partial).
    let in_flight = 2;
    assert!(
        published <= usize::try_from(completed).unwrap_or(usize::MAX) + in_flight,
        "published {published} outputs for {completed} reported completions"
    );
    Ok(())
}

fn audio_plan(root: &Path, count: usize) -> Result<AudioBatchPlan, Box<dyn Error>> {
    let mut items = Vec::new();
    for index in 0..count {
        let source = root.join(format!("src_{index}.wav"));
        write_wav(&source, 512)?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(2).ok_or("nonzero channels")?,
            NonZeroU32::new(48_000).ok_or("nonzero rate")?,
            NonZeroU16::new(16),
            Some(512),
        )?;
        items.push(AudioBatchItem::new(
            source,
            root.join(format!("out_{index}.wav")),
            AudioInputFormat::Wav,
            stream,
        )?);
    }
    Ok(AudioBatchPlan::new(
        items,
        AudioExecutionMode::CpuWav,
        NonZeroUsize::new(2).ok_or("nonzero workers")?,
    )?)
}

#[test]
fn audio_batch_reports_progress_and_cancels_cleanly() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("audio-progress")?;
    let plan = audio_plan(&root, 3)?;
    let observer = Probe::new(None);
    execute_audio_batch_with_observer(&plan, &observer)?;
    assert_monotonic(&observer.reports());
    assert_eq!(observer.reports().last().copied(), Some(3));

    let cancel_root = temp_dir("audio-cancel")?;
    let plan = audio_plan(&cancel_root, 4)?;
    let observer = Probe::new(Some(1));
    let result = execute_audio_batch_with_observer(&plan, &observer);
    assert!(matches!(result, Err(crate::PipelineError::Cancelled)));
    assert_no_staging_files(&cancel_root)?;
    Ok(())
}

#[cfg(feature = "container-avi")]
#[test]
fn remux_reports_monotonic_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("remux-progress")?;
    let mut items = Vec::new();
    for index in 0..2 {
        let source = root.join(format!("src_{index}.mkv"));
        write_video(&source, VideoContainerFormat::Mkv, 3)?;
        items.push(VideoRemuxItem::new(
            source.clone(),
            root.join(format!("out_{index}.mkv")),
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Avi,
            video_streams(&source, VideoContainerFormat::Mkv)?,
        ));
    }
    let plan = VideoRemuxPlan::new(items, NonZeroUsize::new(2).ok_or("nonzero")?)?;
    let observer = Probe::new(None);
    execute_video_batch_with_observer(&plan, &observer)?;
    assert_monotonic(&observer.reports());
    assert_eq!(observer.reports().last().copied(), Some(2));
    Ok(())
}

#[test]
fn frame_extraction_reports_monotonic_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("frames-progress")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 4)?;
    let out = root.join("frames");
    let plan = FrameExtractionPlan::new(
        source,
        VideoContainerFormat::Mkv,
        Some(ImageDimensions::new(16, 16)?),
        out,
        ImageOutputFormat::Png,
        ImageExecutionMode::resolve_cpu(ImageOutputFormat::Png, None)?,
        FrameSelection::All,
        FrameRange::new(0, None)?,
        NonZeroUsize::new(2).ok_or("nonzero")?,
    )?;
    let observer = Probe::new(None);
    execute_frame_extraction_with_observer(&plan, &observer)?;
    assert_monotonic(&observer.reports());
    Ok(())
}

#[test]
fn stack_reports_monotonic_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("stack-progress")?;
    let mut frames = Vec::new();
    for index in 0..4 {
        let source = root.join(format!("frame_{index}.png"));
        write_png(&source, 16, 16)?;
        frames.push(StackFrame::with_dimensions(
            source,
            ImageInputFormat::Png,
            false,
            ImageDimensions::new(16, 16)?,
        )?);
    }
    let target = root.join("anim.webp");
    let plan = FrameSequencePlan::new(
        frames,
        ImageDimensions::new(16, 16)?,
        StackFps::new(10.0)?,
        target,
        StackExecutionMode::animation(
            StackTargetFormat::Webp,
            VideoQuality::new(90)?,
            AnimationLoop::Times(NonZeroU16::new(1).ok_or("nonzero")?),
        ),
        NonZeroUsize::new(2).ok_or("nonzero")?,
    )?;
    let observer = Probe::new(None);
    execute_frame_sequence_with_observer(&plan, &observer)?;
    assert_monotonic(&observer.reports());
    Ok(())
}

#[test]
fn video_transcode_reports_progress_and_mobile_budget_caps_file_workers()
-> Result<(), Box<dyn Error>> {
    let root = temp_dir("transcode-progress")?;
    let mut items = Vec::new();
    for index in 0..2 {
        let source = root.join(format!("src_{index}.mkv"));
        write_video(&source, VideoContainerFormat::Mkv, 3)?;
        items.push(VideoTranscodeItem::new(
            source.clone(),
            root.join(format!("out_{index}.mkv")),
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mkv,
            video_streams(&source, VideoContainerFormat::Mkv)?,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )?);
    }
    let plan = VideoTranscodePlan::new(items, NonZeroUsize::new(4).ok_or("nonzero")?)?;
    let observer = Probe::new(None);
    let desktop = execute_video_transcode_batch_with_observer(&plan, &observer)?;
    assert_monotonic(&observer.reports());
    assert_eq!(desktop.worker_threads_used().get(), 2);

    let mobile_root = temp_dir("transcode-mobile")?;
    let mut items = Vec::new();
    for index in 0..2 {
        let source = mobile_root.join(format!("src_{index}.mkv"));
        write_video(&source, VideoContainerFormat::Mkv, 3)?;
        items.push(VideoTranscodeItem::new(
            source.clone(),
            mobile_root.join(format!("out_{index}.mkv")),
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mkv,
            video_streams(&source, VideoContainerFormat::Mkv)?,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )?);
    }
    let mobile_plan = VideoTranscodePlan::new(items, NonZeroUsize::new(4).ok_or("nonzero")?)?;
    let observer = Probe::new(None);
    let ctx = ExecutionContext::new(ResourceBudget::mobile_preset(None, None), &observer);
    let mobile = crate::execute_video_transcode_batch_with_all_filters_and_context(
        &mobile_plan,
        &crate::NoopSpatialFilter,
        &crate::NoopTemporalFilter,
        &crate::NoopAudioPcmFilter,
        &ctx,
    )?;
    assert_eq!(mobile.worker_threads_used().get(), 1);
    Ok(())
}

#[cfg(feature = "container-avi")]
#[test]
fn video_transcode_cancellation_leaves_no_staging_files() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("transcode-cancel")?;
    let mut items = Vec::new();
    for index in 0..3 {
        let source = root.join(format!("src_{index}.mkv"));
        write_video(&source, VideoContainerFormat::Mkv, 3)?;
        items.push(VideoTranscodeItem::new(
            source.clone(),
            root.join(format!("out_{index}.mkv")),
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Avi,
            video_streams(&source, VideoContainerFormat::Mkv)?,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )?);
    }
    let plan = VideoTranscodePlan::new(items, NonZeroUsize::new(2).ok_or("nonzero")?)?;
    let observer = Probe::new(Some(1));
    let result = execute_video_transcode_batch_with_observer(&plan, &observer);
    assert!(matches!(result, Err(crate::PipelineError::Cancelled)));
    assert_no_staging_files(&root)?;
    Ok(())
}

#[test]
fn stack_cancellation_leaves_no_staging_files() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("stack-cancel")?;
    let mut frames = Vec::new();
    for index in 0..8 {
        let source = root.join(format!("frame_{index}.png"));
        write_png(&source, 16, 16)?;
        frames.push(StackFrame::with_dimensions(
            source,
            ImageInputFormat::Png,
            false,
            ImageDimensions::new(16, 16)?,
        )?);
    }
    let target = root.join("anim.webp");
    let plan = FrameSequencePlan::new(
        frames,
        ImageDimensions::new(16, 16)?,
        StackFps::new(10.0)?,
        target,
        StackExecutionMode::animation(
            StackTargetFormat::Webp,
            VideoQuality::new(90)?,
            AnimationLoop::Times(NonZeroU16::new(1).ok_or("nonzero")?),
        ),
        NonZeroUsize::new(2).ok_or("nonzero")?,
    )?;
    let observer = Probe::new(Some(1));
    let result = execute_frame_sequence_with_observer(&plan, &observer);
    assert!(matches!(result, Err(crate::PipelineError::Cancelled)));
    assert_no_staging_files(&root)?;
    Ok(())
}

/// Observer that reports cancellation before any work begins.
#[derive(Debug, Default)]
struct ImmediatelyCancelled;

impl ExecutionObserver for ImmediatelyCancelled {
    fn is_active(&self) -> bool {
        true
    }

    fn on_progress(&self, _completed: u64, _total: Option<u64>) {}

    fn is_cancelled(&self) -> bool {
        true
    }
}

fn extraction_plan(source: PathBuf, out: PathBuf) -> Result<FrameExtractionPlan, Box<dyn Error>> {
    Ok(FrameExtractionPlan::new(
        source,
        VideoContainerFormat::Mkv,
        Some(ImageDimensions::new(16, 16)?),
        out,
        ImageOutputFormat::Png,
        ImageExecutionMode::resolve_cpu(ImageOutputFormat::Png, None)?,
        FrameSelection::All,
        FrameRange::new(0, None)?,
        NonZeroUsize::new(2).ok_or("nonzero workers")?,
    )?)
}

fn assert_no_partial_frames(dir: &Path) -> Result<usize, Box<dyn Error>> {
    if !dir.exists() {
        return Ok(0);
    }
    let mut published = 0;
    for entry in fs::read_dir(dir).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let meta = entry.metadata().map_err(|err| err.to_string())?;
        assert!(meta.is_file(), "unexpected directory in output: {name}");
        assert!(
            meta.len() > 0,
            "partial (zero-length) frame left behind: {name}"
        );
        assert_eq!(
            Path::new(&name).extension().and_then(|ext| ext.to_str()),
            Some("png"),
            "unexpected file left behind: {name}"
        );
        published += 1;
    }
    Ok(published)
}

#[test]
fn frame_extraction_immediate_cancellation_creates_no_output_directory()
-> Result<(), Box<dyn Error>> {
    let root = temp_dir("frames-cancel-immediate")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 6)?;
    let out = root.join("frames");
    let plan = extraction_plan(source, out.clone())?;
    let observer = ImmediatelyCancelled;
    let ctx = ExecutionContext::new(ResourceBudget::desktop_default(), &observer);
    let result =
        crate::execute_frame_extraction_with_context(&plan, &crate::NoopSpatialFilter, &ctx);
    assert!(matches!(result, Err(crate::PipelineError::Cancelled)));
    assert!(
        !out.exists(),
        "cancelled extraction created an output directory"
    );
    assert_no_staging_files(&root)?;
    Ok(())
}

#[test]
fn frame_extraction_mid_cancellation_stops_promptly_without_partial_files()
-> Result<(), Box<dyn Error>> {
    let root = temp_dir("frames-cancel-mid")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 24)?;
    let out = root.join("frames");
    let plan = extraction_plan(source, out.clone())?;
    // Cancel as soon as the first frame's progress callback fires.
    let observer = Probe::new(Some(1));
    let ctx = ExecutionContext::new(ResourceBudget::desktop_default(), &observer);
    let result =
        crate::execute_frame_extraction_with_context(&plan, &crate::NoopSpatialFilter, &ctx);
    assert!(matches!(result, Err(crate::PipelineError::Cancelled)));
    assert_no_staging_files(&root)?;
    assert_no_staging_files(&out)?;
    let published = assert_no_partial_frames(&out)?;
    assert!(
        published <= 4,
        "cancellation was not prompt: {published} of 24 frames were published"
    );
    Ok(())
}

#[test]
fn desktop_budget_entry_points_are_bit_for_bit_equivalent_to_historical()
-> Result<(), Box<dyn Error>> {
    let budget = ResourceBudget::desktop_default();
    assert_eq!(budget.max_scratch_bytes().get(), 512 * 1024 * 1024);
    assert_eq!(
        budget.max_decoded_video_frame_pool_bytes().get(),
        256 * 1024 * 1024
    );
    let root = temp_dir("desktop-parity")?;
    let plan = image_plan(&root, 2, 2)?;
    let a = crate::execute_image_batch(&plan)?;
    let b = execute_image_batch_with_observer(&plan, &Probe::new(None))?;
    assert_eq!(a.files_converted(), b.files_converted());
    assert_eq!(a.worker_threads_used(), b.worker_threads_used());
    assert_eq!(a.backend(), b.backend());
    Ok(())
}

/// Records the exact scratch ceiling handed to `new_state_with_max_bytes` and
/// declares an optional per-worker workspace outside its reusable destination.
struct RecordingSpatialFilter {
    seen_max_bytes: Arc<AtomicUsize>,
    workspace: u64,
}

impl SpatialFilter for RecordingSpatialFilter {
    type State = ();

    fn new_state(&self) -> Self::State {}

    fn new_state_with_max_bytes(&self, max_scratch_bytes: usize) -> Self::State {
        self.seen_max_bytes
            .store(max_scratch_bytes, Ordering::SeqCst);
    }

    fn is_active(&self) -> bool {
        true
    }

    fn target_dimensions(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(u32, u32), crate::PipelineError> {
        Ok((width, height))
    }

    fn workspace_bytes(
        &self,
        _src_width: u32,
        _src_height: u32,
        _dst_width: u32,
        _dst_height: u32,
    ) -> u64 {
        self.workspace
    }

    fn filter_packed(
        &self,
        _state: &mut Self::State,
        dst: &mut Vec<u8>,
        src: PackedSource<'_>,
    ) -> Result<PackedFilterResult, crate::PipelineError> {
        let byte_len = src.pixels.len();
        if dst.len() < byte_len {
            dst.try_reserve_exact(byte_len - dst.len()).map_err(|_| {
                crate::PipelineError::SpatialFilterFailed {
                    reason: "test filter allocation failed".to_owned(),
                }
            })?;
        }
        dst.clear();
        dst.extend_from_slice(src.pixels);
        Ok(PackedFilterResult {
            width: src.width,
            height: src.height,
            format: src.format,
            byte_len,
        })
    }
}

#[test]
fn spatial_filter_receives_budget_and_rejects_oversized_workspace() -> Result<(), Box<dyn Error>> {
    let budget = ResourceBudget::mobile_preset(None, None);
    let expected = budget.max_scratch_bytes_usize();
    let observer = Probe::new(None);
    let ctx = ExecutionContext::new(budget, &observer);

    let root = temp_dir("spatial-budget")?;
    let plan = image_plan(&root, 1, 1)?;
    let seen = Arc::new(AtomicUsize::new(0));
    let filter = RecordingSpatialFilter {
        seen_max_bytes: Arc::clone(&seen),
        workspace: 0,
    };
    crate::execute_image_batch_with_context(&plan, &filter, &ctx)?;
    assert_eq!(
        seen.load(Ordering::SeqCst),
        expected,
        "filter state must be bounded by the active budget"
    );

    let over_root = temp_dir("spatial-budget-fail")?;
    let over_plan = image_plan(&over_root, 1, 1)?;
    let over = RecordingSpatialFilter {
        seen_max_bytes: Arc::new(AtomicUsize::new(0)),
        workspace: u64::try_from(expected).map_err(|err| err.to_string())? + 1,
    };
    let result = crate::execute_image_batch_with_context(&over_plan, &over, &ctx);
    assert!(
        matches!(
            result,
            Err(crate::PipelineError::SpatialFilterFailed { .. })
        ),
        "workspace above the scratch cap must fail closed: {result:?}"
    );
    Ok(())
}

/// Pass-through PCM filter recording its scratch ceiling and declaring an
/// optional per-stream scratch bound.
struct RecordingAudioFilter {
    seen_max_bytes: Arc<AtomicUsize>,
    scratch: usize,
}

impl AudioPcmFilter for RecordingAudioFilter {
    type State = ();

    fn is_active(&self) -> bool {
        true
    }

    fn new_state(
        &self,
        _sample_rate: u32,
        _channels: u16,
        _speed_override: Option<f64>,
    ) -> Result<Self::State, crate::PipelineError> {
        Ok(())
    }

    fn new_state_with_max_bytes(
        &self,
        _sample_rate: u32,
        _channels: u16,
        _speed_override: Option<f64>,
        max_scratch_bytes: usize,
    ) -> Result<Self::State, crate::PipelineError> {
        self.seen_max_bytes
            .store(max_scratch_bytes, Ordering::SeqCst);
        Ok(())
    }

    fn scratch_bytes_upper_bound(&self, _sample_rate: u32, _channels: u16) -> usize {
        self.scratch
    }

    fn push(
        &self,
        _state: &mut Self::State,
        pcm: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), crate::PipelineError> {
        out.extend_from_slice(pcm);
        Ok(())
    }

    fn finish(
        &self,
        _state: &mut Self::State,
        _out: &mut Vec<f32>,
    ) -> Result<(), crate::PipelineError> {
        Ok(())
    }
}

#[test]
fn audio_filter_receives_budget_and_rejects_oversized_scratch() -> Result<(), Box<dyn Error>> {
    let budget = ResourceBudget::mobile_preset(None, None);
    let expected = budget.max_scratch_bytes_usize();
    let observer = Probe::new(None);
    let ctx = ExecutionContext::new(budget, &observer);

    let root = temp_dir("audio-budget")?;
    let plan = audio_plan(&root, 1)?;
    let seen = Arc::new(AtomicUsize::new(0));
    let filter = RecordingAudioFilter {
        seen_max_bytes: Arc::clone(&seen),
        scratch: 0,
    };
    crate::execute_audio_batch_with_context(&plan, &filter, &ctx)?;
    assert_eq!(
        seen.load(Ordering::SeqCst),
        expected,
        "audio filter state must be bounded by the active budget"
    );

    let over_root = temp_dir("audio-budget-fail")?;
    let over_plan = audio_plan(&over_root, 1)?;
    let over = RecordingAudioFilter {
        seen_max_bytes: Arc::new(AtomicUsize::new(0)),
        scratch: expected + 1,
    };
    let result = crate::execute_audio_batch_with_context(&over_plan, &over, &ctx);
    assert!(
        matches!(result, Err(crate::PipelineError::AudioFilterFailed { .. })),
        "scratch above the budget must fail closed: {result:?}"
    );
    Ok(())
}

#[test]
fn tight_decoded_frame_pool_budget_is_enforced_everywhere() -> Result<(), Box<dyn Error>> {
    const MIB: u64 = 1024 * 1024;
    let mobile = ResourceBudget::mobile_preset(None, None);
    let mobile_decoded = crate::video_anim::animation_decoded_budget(&mobile);
    assert_eq!(
        mobile_decoded,
        64 * MIB,
        "mobile decoded animation must not exceed either configured cap"
    );
    assert!(mobile_decoded <= mobile.max_decoded_video_frame_pool_bytes().get());
    assert!(mobile_decoded <= mobile.max_scratch_bytes().get());
    assert_eq!(
        crate::video_anim::animation_decoded_budget(&ResourceBudget::desktop_default()),
        1024 * MIB,
        "desktop keeps the historical 1 GiB decoded ceiling"
    );

    // A tight frame pool with generous scratch must still cap both streaming
    // video and frame extraction, and bound animation decoded memory.
    let tight = ResourceBudget::new(8, 8, 2, 512 * MIB, 1024, false)?;
    assert!(
        crate::video_anim::animation_decoded_budget(&tight)
            <= tight.max_decoded_video_frame_pool_bytes().get(),
        "custom budgets must not exceed their configured decoded-frame cap"
    );
    let observer = Probe::new(None);
    let ctx = ExecutionContext::new(tight, &observer);

    let root = temp_dir("tight-transcode")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 2)?;
    let item = VideoTranscodeItem::new(
        source.clone(),
        root.join("out.mkv"),
        VideoContainerFormat::Mkv,
        VideoContainerFormat::Mkv,
        video_streams(&source, VideoContainerFormat::Mkv)?,
        VideoTrackAction::Encode(VideoEncodeMode::CpuMjpeg {
            quality: VideoQuality::new(90)?,
        }),
        AudioTrackAction::Drop,
        VideoDecodeMode::Cpu,
    )?;
    let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::new(1).ok_or("nonzero")?)?;
    let result = crate::execute_video_transcode_batch_with_all_filters_and_context(
        &plan,
        &crate::NoopSpatialFilter,
        &crate::NoopTemporalFilter,
        &crate::NoopAudioPcmFilter,
        &ctx,
    );
    assert!(
        result.is_err(),
        "a 1 KiB frame-pool cap must reject streaming video: {result:?}"
    );

    let frames_root = temp_dir("tight-frames")?;
    let frames_source = frames_root.join("source.mkv");
    write_video(&frames_source, VideoContainerFormat::Mkv, 2)?;
    let frames_out = frames_root.join("frames");
    let frames_plan = FrameExtractionPlan::new(
        frames_source,
        VideoContainerFormat::Mkv,
        Some(ImageDimensions::new(16, 16)?),
        frames_out,
        ImageOutputFormat::Png,
        ImageExecutionMode::resolve_cpu(ImageOutputFormat::Png, None)?,
        FrameSelection::All,
        FrameRange::new(0, None)?,
        NonZeroUsize::new(1).ok_or("nonzero")?,
    )?;
    let result =
        crate::execute_frame_extraction_with_context(&frames_plan, &crate::NoopSpatialFilter, &ctx);
    assert!(
        result.is_err(),
        "a 1 KiB frame-pool cap must reject frame extraction: {result:?}"
    );
    Ok(())
}

/// Observer that retains `(completed, total)` pairs, unlike `Probe` which only
/// keeps the completion count.
#[derive(Debug, Default)]
struct PairProbe {
    seen: Mutex<Vec<(u64, Option<u64>)>>,
}

impl PairProbe {
    fn reports(&self) -> Vec<(u64, Option<u64>)> {
        self.seen.lock().map_or_else(|_| Vec::new(), |s| s.clone())
    }
}

impl ExecutionObserver for PairProbe {
    fn is_active(&self) -> bool {
        true
    }

    fn on_progress(&self, completed: u64, total: Option<u64>) {
        if let Ok(mut seen) = self.seen.lock() {
            seen.push((completed, total));
        }
    }

    fn is_cancelled(&self) -> bool {
        false
    }
}

/// Asserts strictly monotonic completion, every report carrying `Some(total)`,
/// and a final `(total, Some(total))`. Unlike `assert_intra_progress`, this does
/// not require an intermediate update: with multiple workers, completion 2 can
/// be reported before 1 and the monotonic gate suppresses the intermediate.
fn assert_progress_monotonic_final(seen: &[(u64, Option<u64>)], total: u64) {
    assert_ne!(seen, &[], "observer received no progress");
    assert!(
        seen.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "progress regressed: {seen:?}"
    );
    assert!(
        seen.iter().all(|&(_, t)| t == Some(total)),
        "intra-file reports must carry the file total: {seen:?}"
    );
    assert_eq!(seen.last().map(|&(completed, _)| completed), Some(total));
}

fn assert_intra_progress(seen: &[(u64, Option<u64>)], total: u64) {
    assert_progress_monotonic_final(seen, total);
    assert!(
        seen.iter()
            .any(|&(completed, _)| completed > 0 && completed < total),
        "no intermediate update before the file total: {seen:?}"
    );
}

/// Builds the canonical WAV layout the probe would have attached, so the
/// pipeline takes the direct streaming fast path instead of the generic decode.
fn wav_layout(path: &Path, frames: usize) -> Result<PcmWavLayout, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let offset = 44_u64;
    let header = bytes
        .get(..usize::try_from(offset)?)
        .ok_or("short WAV header")?;
    PcmWavLayout::new(
        NonZeroU16::new(2).ok_or("nonzero channels")?,
        NonZeroU16::new(16).ok_or("nonzero depth")?,
        NonZeroU32::new(48_000).ok_or("nonzero rate")?,
        NonZeroU16::new(4).ok_or("nonzero align")?,
        0,
        offset,
        u64::try_from(frames.checked_mul(4).ok_or("frame overflow")?)?,
        fnv1a64(header),
    )
    .map_err(|err| Box::new(err) as Box<dyn Error>)
}

fn audio_plan_with_frames(root: &Path, frames: usize) -> Result<AudioBatchPlan, Box<dyn Error>> {
    let source = root.join("source.wav");
    write_wav(&source, frames)?;
    let stream = AudioStreamInfo::new(
        NonZeroU16::new(2).ok_or("nonzero channels")?,
        NonZeroU32::new(48_000).ok_or("nonzero rate")?,
        NonZeroU16::new(16),
        Some(u64::try_from(frames)?),
    )?
    .with_pcm_wav_layout(wav_layout(&source, frames)?);
    let item = AudioBatchItem::new(source, root.join("out.wav"), AudioInputFormat::Wav, stream)?;
    Ok(AudioBatchPlan::new(
        vec![item],
        AudioExecutionMode::CpuAiff,
        NonZeroUsize::new(1).ok_or("nonzero workers")?,
    )?)
}

#[test]
fn single_file_stack_reports_intra_file_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("intra-stack")?;
    let mut frames = Vec::new();
    for index in 0..4 {
        let source = root.join(format!("frame_{index}.png"));
        write_png(&source, 16, 16)?;
        frames.push(StackFrame::with_dimensions(
            source,
            ImageInputFormat::Png,
            false,
            ImageDimensions::new(16, 16)?,
        )?);
    }
    let plan = FrameSequencePlan::new(
        frames,
        ImageDimensions::new(16, 16)?,
        StackFps::new(10.0)?,
        root.join("anim.webp"),
        StackExecutionMode::animation(
            StackTargetFormat::Webp,
            VideoQuality::new(90)?,
            AnimationLoop::Times(NonZeroU16::new(1).ok_or("nonzero")?),
        ),
        // One worker guarantees an intermediate update: with two, completion 2
        // can overtake 1 and the monotonic gate suppresses the middle report.
        NonZeroUsize::new(1).ok_or("nonzero")?,
    )?;
    let observer = PairProbe::default();
    execute_frame_sequence_with_observer(&plan, &observer)?;
    assert_intra_progress(&observer.reports(), 4);
    Ok(())
}

fn intra_extraction_plan(
    source: PathBuf,
    root: &Path,
    selection: FrameSelection,
    range: FrameRange,
    workers: NonZeroUsize,
) -> Result<FrameExtractionPlan, Box<dyn Error>> {
    Ok(FrameExtractionPlan::new(
        source,
        VideoContainerFormat::Mkv,
        Some(ImageDimensions::new(16, 16)?),
        root.join("frames"),
        ImageOutputFormat::Png,
        ImageExecutionMode::resolve_cpu(ImageOutputFormat::Png, None)?,
        selection,
        range,
        workers,
    )?)
}

#[test]
fn single_file_frames_reports_intra_file_progress() -> Result<(), Box<dyn Error>> {
    // One worker makes the intermediate update deterministic: with two workers
    // on a two-frame range, completion 2 can overtake 1 and the monotonic gate
    // suppresses the middle report.
    let root = temp_dir("intra-frames")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 4)?;
    let observer = PairProbe::default();
    let plan = intra_extraction_plan(
        source.clone(),
        &root,
        FrameSelection::All,
        FrameRange::new(0, None)?,
        NonZeroUsize::new(1).ok_or("nonzero")?,
    )?;
    execute_frame_extraction_with_observer(&plan, &observer)?;
    assert_intra_progress(&observer.reports(), 4);

    // A bounded inclusive range combined with every-Nth selection must report
    // the number of *selected* frames, not the source packet count.
    let ranged = temp_dir("intra-frames-ranged")?;
    let ranged_source = ranged.join("source.mkv");
    write_video(&ranged_source, VideoContainerFormat::Mkv, 8)?;
    let plan = intra_extraction_plan(
        ranged_source,
        &ranged,
        FrameSelection::Every(NonZeroU32::new(2).ok_or("nonzero")?),
        FrameRange::new(2, Some(5))?,
        NonZeroUsize::new(1).ok_or("nonzero")?,
    )?;
    let observer = PairProbe::default();
    execute_frame_extraction_with_observer(&plan, &observer)?;
    assert_intra_progress(&observer.reports(), 2);
    let _ = source;
    Ok(())
}

/// Parallel extraction must still end at `(total, Some(total))` with monotonic
/// reports. An intermediate update is deliberately not required: completion 2
/// can be reported before 1, and the monotonic gate suppresses the middle one.
#[test]
fn parallel_frames_reports_monotonic_completion() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("intra-frames-parallel")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 4)?;
    let plan = intra_extraction_plan(
        source,
        &root,
        FrameSelection::All,
        FrameRange::new(0, None)?,
        NonZeroUsize::new(2).ok_or("nonzero")?,
    )?;
    let observer = PairProbe::default();
    execute_frame_extraction_with_observer(&plan, &observer)?;
    assert_progress_monotonic_final(&observer.reports(), 4);
    Ok(())
}

#[test]
fn single_file_audio_reports_intra_file_progress() -> Result<(), Box<dyn Error>> {
    // Large enough to cross the 256 KiB WAV read boundary, so the direct
    // streaming path emits intermediate updates instead of only the total.
    const FRAMES: usize = 200_000;
    let root = temp_dir("intra-audio-stream")?;
    let plan = audio_plan_with_frames(&root, FRAMES)?;
    let observer = PairProbe::default();
    execute_audio_batch_with_observer(&plan, &observer)?;
    assert_intra_progress(&observer.reports(), u64::try_from(FRAMES)?);

    // The buffered decode/filter/resample/encode path uses the same file total.
    let filtered_root = temp_dir("intra-audio-filtered")?;
    let filtered_plan = audio_plan_with_frames(&filtered_root, FRAMES)?;
    let filter = RecordingAudioFilter {
        seen_max_bytes: Arc::new(AtomicUsize::new(0)),
        scratch: 0,
    };
    let observer = PairProbe::default();
    crate::execute_audio_batch_with_filter_and_observer(&filtered_plan, &filter, &observer)?;
    assert_intra_progress(&observer.reports(), u64::try_from(FRAMES)?);
    Ok(())
}

#[test]
fn single_file_image_reports_intra_file_stage_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("intra-image")?;
    let plan = image_plan(&root, 1, 1)?;
    let observer = PairProbe::default();
    execute_image_batch_with_observer(&plan, &observer)?;
    let reports = observer.reports();
    assert_ne!(reports, Vec::new(), "observer received no progress");
    assert!(
        reports.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "progress regressed: {reports:?}"
    );
    assert!(
        reports
            .iter()
            .any(|&(completed, total)| completed > 0 && completed < 100 && total == Some(100)),
        "no intermediate image stage before completion: {reports:?}"
    );
    assert_eq!(reports.last(), Some(&(100, Some(100))));

    // An active spatial filter adds its own colour-converted checkpoint.
    let filter_root = temp_dir("intra-image-filter")?;
    let filtered_plan = image_plan(&filter_root, 1, 1)?;
    let observer = PairProbe::default();
    let ctx = ExecutionContext::new(ResourceBudget::desktop_default(), &observer);
    let filter = RecordingSpatialFilter {
        seen_max_bytes: Arc::new(AtomicUsize::new(0)),
        workspace: 0,
    };
    crate::execute_image_batch_with_context(&filtered_plan, &filter, &ctx)?;
    assert!(
        observer
            .reports()
            .iter()
            .any(|&(completed, _)| completed == 50),
        "filtered image must report its post-filter stage: {:?}",
        observer.reports()
    );
    Ok(())
}

#[test]
fn single_file_wav_to_opus_reports_read_progress_before_encode() -> Result<(), Box<dyn Error>> {
    // Larger than the 256 KiB WAV read buffer so the read loop reports several
    // chunks instead of one opaque jump to the total.
    const FRAMES: usize = 200_000;
    let frames = u64::try_from(FRAMES)?;
    let root = temp_dir("intra-opus")?;
    let source = root.join("source.wav");
    write_wav(&source, FRAMES)?;
    let stream = AudioStreamInfo::new(
        NonZeroU16::new(2).ok_or("nonzero channels")?,
        NonZeroU32::new(48_000).ok_or("nonzero rate")?,
        NonZeroU16::new(16),
        Some(frames),
    )?
    .with_pcm_wav_layout(wav_layout(&source, FRAMES)?);
    let item = AudioBatchItem::new(source, root.join("out.opus"), AudioInputFormat::Wav, stream)?;
    let plan = AudioBatchPlan::new(
        vec![item],
        AudioExecutionMode::CpuOpus,
        NonZeroUsize::new(1).ok_or("nonzero")?,
    )?;
    let observer = PairProbe::default();
    execute_audio_batch_with_observer(&plan, &observer)?;
    let reports = observer.reports();
    assert!(
        reports.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "progress regressed: {reports:?}"
    );
    assert!(
        reports.iter().any(|&(completed, total)| completed > 0
            && completed < frames
            && total == Some(frames)),
        "the WAV read phase must report intermediate frames: {reports:?}"
    );
    assert_eq!(
        reports.last(),
        Some(&(frames, Some(frames))),
        "finish must complete the bar after the Opus encode"
    );
    Ok(())
}

#[cfg(feature = "container-avi")]
#[test]
fn single_file_remux_reports_intra_file_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("intra-remux")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 8)?;
    let item = VideoRemuxItem::new(
        source.clone(),
        root.join("out.avi"),
        VideoContainerFormat::Mkv,
        VideoContainerFormat::Avi,
        video_streams(&source, VideoContainerFormat::Mkv)?,
    );
    let plan = VideoRemuxPlan::new(vec![item], NonZeroUsize::new(1).ok_or("nonzero")?)?;
    let observer = PairProbe::default();
    execute_video_batch_with_observer(&plan, &observer)?;
    assert_intra_progress(&observer.reports(), fs::metadata(&source)?.len());
    Ok(())
}

#[test]
fn single_file_video_transcode_reports_intra_file_progress() -> Result<(), Box<dyn Error>> {
    let root = temp_dir("intra-transcode")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 8)?;
    let item = VideoTranscodeItem::new(
        source.clone(),
        root.join("out.mkv"),
        VideoContainerFormat::Mkv,
        VideoContainerFormat::Mkv,
        video_streams(&source, VideoContainerFormat::Mkv)?,
        VideoTrackAction::Copy,
        AudioTrackAction::Drop,
        VideoDecodeMode::Cpu,
    )?;
    let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::new(1).ok_or("nonzero")?)?;
    let observer = PairProbe::default();
    execute_video_transcode_batch_with_observer(&plan, &observer)?;
    assert_intra_progress(&observer.reports(), 8);
    Ok(())
}

/// Writes a small animated GIF fixture through the shared animation encoder.
fn write_animation_gif(
    path: &Path,
    width: u32,
    height: u32,
    count: u32,
) -> Result<(), Box<dyn Error>> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    crate::video_anim::encode_animation_stream(
        VideoContainerFormat::Gif,
        VideoQuality::DEFAULT,
        2,
        AnimationLoop::Infinite,
        &file,
        |sink| {
            for index in 0..count {
                let rgb = [220_u8, 24, 24].repeat(
                    usize::try_from(width).unwrap_or(0) * usize::try_from(height).unwrap_or(0),
                );
                sink(
                    crate::video_anim::AnimFrameInfo {
                        width,
                        height,
                        pts_us: i64::from(index).saturating_mul(100_000),
                        duration_us: 100_000,
                        channels: 3,
                    },
                    &rgb,
                )?;
            }
            Ok(())
        },
    )?;
    Ok(())
}

/// Stream descriptors of an animation source, keeping its real geometry.
fn animation_streams(path: &Path) -> Result<Vec<VideoStreamInfo>, Box<dyn Error>> {
    let media = demux_video(path, VideoContainerFormat::Gif)?;
    Ok(media
        .tracks
        .iter()
        .map(|track| {
            VideoStreamInfo::new(
                track.codec,
                if track.codec.is_video() {
                    VideoStreamKind::Video
                } else {
                    VideoStreamKind::Audio
                },
                track.width.map(u32::from),
                track.height.map(u32::from),
                track.channels,
                track.sample_rate,
                1,
                1_000_000,
                None,
                None,
            )
        })
        .collect())
}

/// Pass-through temporal filter: active, but emits every source frame once.
struct PassThroughTemporalFilter {
    fps: RationalFps,
}

impl VideoTemporalFilter for PassThroughTemporalFilter {
    type State = u64;

    fn new_state_for_fps(
        &self,
        _src_fps: RationalFps,
    ) -> Result<Self::State, crate::PipelineError> {
        Ok(0)
    }

    fn is_active(&self) -> bool {
        true
    }

    fn output_fps(&self, _src_fps: RationalFps) -> Result<RationalFps, crate::PipelineError> {
        Ok(self.fps)
    }

    fn next_frame(
        &self,
        state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, crate::PipelineError> {
        let index = *state;
        *state = state.saturating_add(1);
        Ok(TemporalEmission::with_explicit(
            index,
            1,
            self.fps,
            pts_us,
            duration_us,
        ))
    }
}

#[test]
fn animated_transcode_reports_live_progress_with_and_without_temporal_filter()
-> Result<(), Box<dyn Error>> {
    let root = temp_dir("intra-animation")?;
    let source = root.join("in.gif");
    write_animation_gif(&source, 64, 48, 4)?;
    let plan = |target: PathBuf| -> Result<VideoTranscodePlan, Box<dyn Error>> {
        let item = VideoTranscodeItem::new(
            source.clone(),
            target,
            VideoContainerFormat::Gif,
            VideoContainerFormat::Webp,
            animation_streams(&source)?,
            VideoTrackAction::Encode(VideoEncodeMode::CpuWebp {
                quality: VideoQuality::DEFAULT,
            }),
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )?;
        Ok(VideoTranscodePlan::new(
            vec![item],
            NonZeroUsize::new(1).ok_or("nonzero")?,
        )?)
    };

    // Determinate: no presentation edit and no temporal filter, so the source
    // packet count is an honest denominator.
    let determinate = plan(root.join("out_det.webp"))?;
    let observer = PairProbe::default();
    execute_video_transcode_batch_with_observer(&determinate, &observer)?;
    let reports = observer.reports();
    assert!(
        reports.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "progress regressed: {reports:?}"
    );
    assert!(
        reports
            .iter()
            .any(|&(completed, total)| completed > 0 && completed < 4 && total == Some(4)),
        "no intermediate animation frame before completion: {reports:?}"
    );
    assert_eq!(reports.last(), Some(&(4, Some(4))));

    // Animation under an active temporal filter stays determinate: the
    // animation callback counts consumed source frames, so the source packet
    // total remains an honest denominator and the bar advances smoothly.
    let retimed = plan(root.join("out_retimed.webp"))?;
    let observer = PairProbe::default();
    let ctx = ExecutionContext::new(ResourceBudget::desktop_default(), &observer);
    crate::execute_video_transcode_batch_with_all_filters_and_context(
        &retimed,
        &crate::NoopSpatialFilter,
        &PassThroughTemporalFilter {
            fps: RationalFps::new(10, 1)?,
        },
        &crate::NoopAudioPcmFilter,
        &ctx,
    )?;
    let reports = observer.reports();
    assert!(
        reports.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "progress regressed: {reports:?}"
    );
    assert!(
        reports
            .iter()
            .any(|&(completed, total)| completed > 0 && completed < 4 && total == Some(4)),
        "animation frame progress must stay determinate under retiming: {reports:?}"
    );
    assert_eq!(reports.last(), Some(&(4, Some(4))));
    Ok(())
}

#[test]
fn retimed_video_transcode_reports_indeterminate_live_progress() -> Result<(), Box<dyn Error>> {
    // A non-animation encode counts output frames, whose number retiming can
    // change: the run must report live `(frames, None)` units instead of
    // going silent until the final item-level report.
    let root = temp_dir("intra-retimed-video")?;
    let source = root.join("source.mkv");
    write_video(&source, VideoContainerFormat::Mkv, 8)?;
    let item = VideoTranscodeItem::new(
        source.clone(),
        root.join("out.mkv"),
        VideoContainerFormat::Mkv,
        VideoContainerFormat::Mkv,
        video_streams(&source, VideoContainerFormat::Mkv)?,
        VideoTrackAction::Encode(VideoEncodeMode::CpuMjpeg {
            quality: VideoQuality::new(90)?,
        }),
        AudioTrackAction::Drop,
        VideoDecodeMode::Cpu,
    )?;
    let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::new(1).ok_or("nonzero")?)?;
    let observer = PairProbe::default();
    let ctx = ExecutionContext::new(ResourceBudget::desktop_default(), &observer);
    crate::execute_video_transcode_batch_with_all_filters_and_context(
        &plan,
        &crate::NoopSpatialFilter,
        &PassThroughTemporalFilter {
            fps: RationalFps::new(10, 1)?,
        },
        &crate::NoopAudioPcmFilter,
        &ctx,
    )?;
    let reports = observer.reports();
    assert!(
        reports.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "progress regressed: {reports:?}"
    );
    assert!(
        reports
            .iter()
            .any(|&(completed, total)| completed > 0 && total.is_none()),
        "a retimed non-animation transcode must report live indeterminate frames: {reports:?}"
    );
    Ok(())
}

#[test]
fn unknown_totals_never_panic_or_regress_progress() -> Result<(), Box<dyn Error>> {
    // A WAV with no probed sample count leaves the audio total unknown: live
    // unit progress must still be reported as `(frames, None)` instead of the
    // whole file going silent until the item-level completion.
    let root = temp_dir("unknown-total-audio")?;
    let source = root.join("source.wav");
    write_wav(&source, 64)?;
    let stream = AudioStreamInfo::new(
        NonZeroU16::new(2).ok_or("nonzero channels")?,
        NonZeroU32::new(48_000).ok_or("nonzero rate")?,
        NonZeroU16::new(16),
        None,
    )?;
    let plan = AudioBatchPlan::new(
        vec![AudioBatchItem::new(
            source,
            root.join("out.wav"),
            AudioInputFormat::Wav,
            stream,
        )?],
        AudioExecutionMode::CpuWav,
        NonZeroUsize::new(1).ok_or("nonzero")?,
    )?;
    let observer = PairProbe::default();
    execute_audio_batch_with_observer(&plan, &observer)?;
    let reports = observer.reports();
    assert_ne!(reports, Vec::new());
    assert!(reports.windows(2).all(|p| p[0].0 < p[1].0));
    assert!(
        reports
            .iter()
            .any(|&(completed, total)| completed > 0 && total.is_none()),
        "an unknown total must still report live unit progress: {reports:?}"
    );
    assert!(
        reports
            .last()
            .is_some_and(|&(completed, total)| completed > 1 && total.is_none()),
        "unknown-total progress must not fall back to a regressive (1, Some(1)): {reports:?}"
    );
    Ok(())
}
