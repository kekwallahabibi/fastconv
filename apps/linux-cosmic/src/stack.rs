//! Headless state, validation and execution for the Stack workspace tab.
//!
//! This mirrors `fastconv stack`: an ordered image list (or a naturally sorted
//! folder) becomes a validated frame sequence, then the pipeline is called
//! directly in Rust. No subprocess is spawned and an unavailable GPU is an
//! explicit error, never a silent CPU fallback.

use std::ffi::OsStr;
use std::fs;
use std::num::{NonZeroU16, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Instant;

use fastconv_domain::{
    AnimationLoop, GpuBackend, HardwareBackend, HostHardware, StackBackendRequest, StackFps,
    TargetVideoCodec, VideoBitrate, VideoContainerFormat, VideoQuality, VideoRateControl,
    u64_to_f64,
};

use crate::model::{FieldError, WorkspaceRunError, gui_error_text};
use crate::options::{ThreadChoice, parse_threads};

/// Upper bound on frames held by one Stack draft.
pub const MAX_FRAMES: usize = 4_096;

/// Upper bound on directory entries inspected in one folder scan.
pub const MAX_FOLDER_ENTRIES: usize = 4_096;

/// Backends offered by the Stack tab. `Auto` is resolved once by the probe;
/// explicit NVENC stays on the GPU path and fails honestly if unavailable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    #[default]
    Auto,
    Cpu,
    Nvenc,
}

impl BackendChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 3] = [Self::Auto, Self::Cpu, Self::Nvenc];

    /// Stable label for the pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Nvenc => "NVENC",
        }
    }

    /// Whether this backend can actually be offered by the picker: NVENC needs
    /// the compile-time feature *and* an encode-capable NVIDIA GPU on the host.
    #[must_use]
    pub fn available(self, nvenc_compiled: bool, host: Option<&HostHardware>) -> bool {
        match self {
            Self::Auto | Self::Cpu => true,
            Self::Nvenc => {
                nvenc_compiled
                    && host.is_some_and(|host| host.supports_video_encode(GpuBackend::Nvenc))
            }
        }
    }

    /// Map the UI choice onto the probe boundary request.
    #[must_use]
    pub const fn request(self) -> StackBackendRequest {
        match self {
            Self::Auto => StackBackendRequest::Auto,
            Self::Cpu => StackBackendRequest::Explicit(HardwareBackend::Cpu),
            Self::Nvenc => StackBackendRequest::Explicit(HardwareBackend::Gpu(GpuBackend::Nvenc)),
        }
    }
}

impl std::fmt::Display for BackendChoice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Quality vs. bitrate rate control, mirroring `--quality` / `--vbitrate`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RateMode {
    #[default]
    Quality,
    Bitrate,
}

impl RateMode {
    /// All selectable values in display order.
    pub const ALL: [Self; 2] = [Self::Quality, Self::Bitrate];

    /// Stable label for the pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Quality => "Quality",
            Self::Bitrate => "Bitrate",
        }
    }
}

impl std::fmt::Display for RateMode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Animation playback choice shown only for animation containers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopChoice {
    #[default]
    Infinite,
    Times,
}

impl LoopChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 2] = [Self::Infinite, Self::Times];

    /// Stable label for the pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Infinite => "Infinite",
            Self::Times => "N times",
        }
    }
}

impl std::fmt::Display for LoopChoice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Whether a codec/container pair may use bitrate. MJPEG and every animation
/// format are quality-only; only H.264/HEVC/AV1/VP9 video tracks accept it.
#[must_use]
pub const fn supports_bitrate(container: VideoContainerFormat, codec: TargetVideoCodec) -> bool {
    !container.is_animation() && !matches!(codec, TargetVideoCodec::Mjpeg)
}

/// Clamp a codec to one the container can carry, falling back to its default.
#[must_use]
pub fn clamp_codec(container: VideoContainerFormat, codec: TargetVideoCodec) -> TargetVideoCodec {
    if container.supported_video_codecs().contains(&codec) {
        codec
    } else {
        container.default_video_codec()
    }
}

/// Validate an explicit backend choice against build support, host hardware and
/// codec compatibility. `Auto`/CPU are always legal; NVENC never downgrades.
///
/// # Errors
///
/// Returns a diagnostic when NVENC is not compiled in, cannot be confirmed on
/// the host, or cannot encode the selected codec/container.
pub fn validate_backend(
    choice: BackendChoice,
    codec: TargetVideoCodec,
    container: VideoContainerFormat,
    nvenc_compiled: bool,
    host: Option<&HostHardware>,
) -> Result<(), String> {
    if choice != BackendChoice::Nvenc {
        return Ok(());
    }
    if !nvenc_compiled {
        return Err(
            "NVENC is not enabled in this build (there is no silent CPU fallback)".to_owned(),
        );
    }
    if container.is_animation() || !matches!(codec, TargetVideoCodec::H264 | TargetVideoCodec::Hevc)
    {
        return Err(format!(
            "NVENC has no encoder for {codec} in {} (there is no silent CPU fallback)",
            container.label()
        ));
    }
    if let Some(host) = host
        && !host.supports_video_encode(GpuBackend::Nvenc)
    {
        return Err(
            "NVENC stack encoding requires an encode-capable NVIDIA GPU detected on this host (there is no silent CPU fallback)"
                .to_owned(),
        );
    }
    Ok(())
}

/// One editable Stack field that can carry a validation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackField {
    Target,
    Fps,
    Quality,
    Bitrate,
    LoopTimes,
    Threads,
    Backend,
}

/// Bounded result of one folder scan: the images kept in natural numeric order
/// and whether more directory entries were left unread.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FolderScan {
    pub images: Vec<PathBuf>,
    pub truncated: bool,
}

/// Scan the top level of a folder for image files in natural numeric order,
/// inspecting at most `entry_limit` directory entries and keeping at most
/// `entry_limit` images. `truncated` reports an unread remaining entry.
///
/// Hidden entries (`.`-prefixed) and subdirectories are skipped; `frame_2.png`
/// sorts before `frame_10.png`. Non-image files are ignored.
///
/// # Errors
///
/// Returns a diagnostic for an unreadable folder or entry.
pub fn scan_image_folder_with_limit(
    folder: &Path,
    entry_limit: usize,
) -> Result<FolderScan, String> {
    let entries = fs::read_dir(folder)
        .map_err(|error| format!("cannot read folder '{}': {error}", folder.display()))?;
    let mut images = Vec::new();
    let mut truncated = false;
    for (inspected, entry) in entries.enumerate() {
        if inspected >= entry_limit || images.len() >= entry_limit {
            truncated = true;
            break;
        }
        let entry = entry.map_err(|error| format!("cannot read folder entry: {error}"))?;
        let name = entry.file_name();
        if name.as_encoded_bytes().first() == Some(&b'.') {
            continue;
        }
        let kind = entry
            .file_type()
            .map_err(|error| format!("cannot inspect '{}': {error}", entry.path().display()))?;
        if !kind.is_file() {
            continue;
        }
        let extension = Path::new(&name)
            .extension()
            .and_then(OsStr::to_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if crate::probe_bridge::is_image_extension(&extension) {
            images.push(entry.path());
        }
    }
    images.sort_by(|left, right| {
        let left_name = left
            .file_name()
            .map_or(<&[u8]>::default(), OsStr::as_encoded_bytes);
        let right_name = right
            .file_name()
            .map_or(<&[u8]>::default(), OsStr::as_encoded_bytes);
        fastconv_probe::natural_cmp_bytes(left_name, right_name).then_with(|| left.cmp(right))
    });
    Ok(FolderScan { images, truncated })
}

/// Scan a folder with the UI's standard entry bound.
///
/// # Errors
///
/// Returns a diagnostic for an unreadable folder or entry.
pub fn scan_image_folder(folder: &Path) -> Result<Vec<PathBuf>, String> {
    Ok(scan_image_folder_with_limit(folder, MAX_FOLDER_ENTRIES)?.images)
}

/// Whether a dropped path is a plausible still-image frame.
#[must_use]
pub fn is_image_candidate(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|extension| {
            crate::probe_bridge::is_image_extension(&extension.to_ascii_lowercase())
        })
}

/// Raw, unvalidated Stack-tab state. Parsing happens exactly once in
/// [`StackDraft::validate`] before the probe boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackDraft {
    /// Explicit, ordered image paths. Duplicates are preserved on purpose.
    pub sources: Vec<PathBuf>,
    /// Editable output-file path (display only once a path is picked).
    pub target: String,
    /// Native destination returned by the file/folder picker. Kept separate so
    /// trailing spaces and non-UTF-8 names survive into execution.
    pub picked_target: Option<PathBuf>,
    pub container: VideoContainerFormat,
    pub fps: String,
    pub vcodec: TargetVideoCodec,
    pub rate: RateMode,
    pub quality: String,
    pub bitrate: String,
    pub loop_mode: LoopChoice,
    /// Raw `1..=65535` loop count for [`LoopChoice::Times`].
    pub loop_times: String,
    pub threads: ThreadChoice,
    pub threads_value: String,
    pub backend: BackendChoice,
}

impl Default for StackDraft {
    fn default() -> Self {
        Self {
            sources: Vec::new(),
            target: String::new(),
            picked_target: None,
            container: VideoContainerFormat::Gif,
            fps: "15".to_owned(),
            vcodec: VideoContainerFormat::Gif.default_video_codec(),
            rate: RateMode::Quality,
            quality: "80".to_owned(),
            bitrate: "2M".to_owned(),
            loop_mode: LoopChoice::Infinite,
            loop_times: "3".to_owned(),
            threads: ThreadChoice::Auto,
            threads_value: String::new(),
            backend: BackendChoice::Auto,
        }
    }
}

/// Counts from bounded frame insertions; `capped` paths were dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddFramesOutcome {
    pub added: usize,
    pub capped: usize,
}

/// Combined outcome of adding a folder's frames to a bounded draft.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddFolderOutcome {
    pub added: usize,
    pub capped: usize,
    /// The folder had more entries than `MAX_FOLDER_ENTRIES`.
    pub scan_truncated: bool,
}

impl StackDraft {
    /// Append explicitly ordered image paths in order, preserving duplicates,
    /// up to [`MAX_FRAMES`] total. Excess paths are dropped and reported.
    pub fn add_files(&mut self, paths: impl IntoIterator<Item = PathBuf>) -> AddFramesOutcome {
        let mut outcome = AddFramesOutcome::default();
        for path in paths {
            if self.sources.len() < MAX_FRAMES {
                self.sources.push(path);
                outcome.added += 1;
            } else {
                outcome.capped += 1;
            }
        }
        outcome
    }

    /// Append every image in a folder using natural numeric ordering, bounded
    /// by both the scan and the frame-list cap.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for an unreadable folder; an empty image folder
    /// leaves the frame list unchanged and is reported by the caller.
    pub fn add_folder(&mut self, folder: &Path) -> Result<AddFolderOutcome, String> {
        let scan = scan_image_folder_with_limit(folder, MAX_FOLDER_ENTRIES)?;
        let frames = self.add_files(scan.images);
        Ok(AddFolderOutcome {
            added: frames.added,
            capped: frames.capped,
            scan_truncated: scan.truncated,
        })
    }

    /// Move one frame toward the start of the sequence.
    pub fn move_up(&mut self, index: usize) {
        if index > 0 && index < self.sources.len() {
            self.sources.swap(index - 1, index);
        }
    }

    /// Move one frame toward the end of the sequence.
    pub fn move_down(&mut self, index: usize) {
        if index.saturating_add(1) < self.sources.len() {
            self.sources.swap(index, index + 1);
        }
    }

    /// Remove one frame. Returns `false` for an out-of-range index.
    pub fn remove(&mut self, index: usize) -> bool {
        if index < self.sources.len() {
            self.sources.remove(index);
            true
        } else {
            false
        }
    }

    /// Drop every frame.
    pub fn clear(&mut self) {
        self.sources.clear();
    }

    /// Reset every encoding option to its CLI default while keeping the chosen
    /// frames and output destination.
    pub fn reset_options(&mut self) {
        let sources = std::mem::take(&mut self.sources);
        let target = std::mem::take(&mut self.target);
        let picked_target = self.picked_target.take();
        // The destination was resolved against the current container.
        // Restoring the default GIF would silently retarget e.g.
        // `/out/clip.mp4` to `/out/clip.gif`, a path the overwrite guard
        // (picker results only) never checked.
        let container = self.container;
        *self = Self {
            sources,
            target,
            picked_target,
            ..Self::default()
        };
        // Re-derive the codec and rate control for the kept container with
        // the same clamping rules as an explicit container change.
        self.set_container(container);
    }

    /// Change the output container, clamping the codec and rate control to
    /// values the new container can accept and syncing the file extension.
    pub fn set_container(&mut self, container: VideoContainerFormat) {
        self.container = container;
        self.vcodec = clamp_codec(container, self.vcodec);
        if !supports_bitrate(container, self.vcodec) {
            self.rate = RateMode::Quality;
        }
        self.sync_target_extension();
    }

    /// Choose a rate-control mode, rejecting bitrate where it is illegal.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic when bitrate is requested for an animation or an
    /// MJPEG codec; the current mode is left unchanged.
    pub fn set_rate(&mut self, rate: RateMode) -> Result<(), String> {
        if rate == RateMode::Bitrate && !supports_bitrate(self.container, self.vcodec) {
            return Err(format!(
                "{} with {} is quality-only; bitrate is not available",
                self.container.label(),
                self.vcodec.label()
            ));
        }
        self.rate = rate;
        Ok(())
    }

    /// Choose a codec, ignoring a choice the container cannot carry.
    pub fn set_codec(&mut self, codec: TargetVideoCodec) {
        if self.container.supported_video_codecs().contains(&codec) {
            self.vcodec = codec;
        }
        if !supports_bitrate(self.container, self.vcodec) {
            self.rate = RateMode::Quality;
        }
    }

    /// Make the target path's extension match the selected container.
    fn sync_target_extension(&mut self) {
        let extension = self.container.extension();
        if let Some(path) = self.picked_target.as_mut() {
            path.set_extension(extension);
            let display = path.to_string_lossy().into_owned();
            self.target = display;
            return;
        }
        let trimmed = self.target.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut path = PathBuf::from(trimmed);
        path.set_extension(extension);
        self.target = path.to_string_lossy().into_owned();
    }

    /// Suggest `stack.<ext>` inside a picked folder.
    pub fn set_target_folder(&mut self, folder: &Path) {
        let target = folder.join(format!("stack.{}", self.container.extension()));
        self.target = target.to_string_lossy().into_owned();
        self.picked_target = Some(target);
    }

    /// Resolve the canonical output file, syncing a stale extension.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for an empty target path.
    pub fn resolve_target(&self) -> Result<PathBuf, String> {
        if let Some(native) = &self.picked_target {
            let mut path = native.clone();
            if path.extension().and_then(OsStr::to_str) != Some(self.container.extension()) {
                path.set_extension(self.container.extension());
            }
            return Ok(path);
        }
        let trimmed = self.target.trim();
        if trimmed.is_empty() {
            return Err("Choose an output file or folder".to_owned());
        }
        let mut path = PathBuf::from(trimmed);
        if path.extension().and_then(OsStr::to_str) != Some(self.container.extension()) {
            path.set_extension(self.container.extension());
        }
        Ok(path)
    }

    /// Resolve and validate the frame rate, including the AVI microsecond
    /// bound enforced by the domain planner.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for non-finite, non-positive or out-of-range FPS.
    pub fn resolve_fps(&self) -> Result<StackFps, String> {
        let raw = self.fps.trim();
        let fps = raw
            .parse::<f64>()
            .map_err(|_| "FPS must be a positive number".to_owned())?;
        StackFps::new(fps).map_err(|error| gui_error_text(&error.to_string()))
    }

    /// Resolve quality or a parsed bitrate, rejecting illegal combinations.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for bitrate on an animation or MJPEG target, a
    /// malformed quality/bitrate value, or an out-of-range quality.
    pub fn resolve_rate_control(&self) -> Result<VideoRateControl, String> {
        match self.rate {
            RateMode::Quality => {
                let raw = self.quality.trim();
                if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err("Quality must be a whole number from 0 to 100".to_owned());
                }
                let value = raw
                    .parse::<u8>()
                    .map_err(|_| "Quality must be a whole number from 0 to 100".to_owned())?;
                let quality = VideoQuality::new(value)
                    .map_err(|_| "Quality must be a whole number from 0 to 100".to_owned())?;
                Ok(VideoRateControl::Quality(quality))
            }
            RateMode::Bitrate => {
                if !supports_bitrate(self.container, self.vcodec) {
                    return Err(format!(
                        "{} with {} is quality-only; bitrate is not available",
                        self.container.label(),
                        self.vcodec.label()
                    ));
                }
                let raw = self.bitrate.trim();
                let bitrate =
                    VideoBitrate::parse(raw).map_err(|error| gui_error_text(&error.to_string()))?;
                Ok(VideoRateControl::Bitrate(bitrate))
            }
        }
    }

    /// Resolve the explicit loop, which is always `None` for video containers.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for an out-of-range or malformed loop count.
    pub fn resolve_loop(&self) -> Result<Option<AnimationLoop>, String> {
        if !self.container.is_animation() {
            return Ok(None);
        }
        match self.loop_mode {
            LoopChoice::Infinite => Ok(Some(AnimationLoop::Infinite)),
            LoopChoice::Times => {
                let raw = self.loop_times.trim();
                let times = raw
                    .parse::<NonZeroU16>()
                    .map_err(|_| "Loop count must be a whole number from 1 to 65535".to_owned())?;
                Ok(Some(AnimationLoop::Times(times)))
            }
        }
    }

    /// Resolve the worker count using the shared GUI-equivalent parser.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for a fixed choice with empty or invalid input.
    pub fn resolve_threads(&self) -> Result<Option<NonZeroUsize>, String> {
        parse_threads(self.threads, &self.threads_value).map_err(|error| error.message)
    }

    /// Live field-aware validation of the drawer controls, including backend
    /// availability against the real host hardware.
    #[must_use]
    pub fn field_errors(&self, host: Option<&HostHardware>) -> Vec<FieldError<StackField>> {
        let mut errors = Vec::new();
        if let Err(message) = self.resolve_target() {
            errors.push(FieldError::new(StackField::Target, message));
        }
        if let Err(message) = self.resolve_fps() {
            errors.push(FieldError::new(StackField::Fps, message));
        }
        if let Err(message) = self.resolve_rate_control() {
            let field = match self.rate {
                RateMode::Quality => StackField::Quality,
                RateMode::Bitrate => StackField::Bitrate,
            };
            errors.push(FieldError::new(field, message));
        }
        if let Err(message) = self.resolve_loop() {
            errors.push(FieldError::new(StackField::LoopTimes, message));
        }
        if let Err(message) = self.resolve_threads() {
            errors.push(FieldError::new(StackField::Threads, message));
        }
        if let Err(message) = validate_backend(
            self.backend,
            self.vcodec,
            self.container,
            fastconv_pipeline::nvenc_compiled_in(),
            host,
        ) {
            errors.push(FieldError::new(StackField::Backend, message));
        } else if self.backend == BackendChoice::Nvenc && host.is_none() {
            // The picker hides NVENC without a confirmed host; a draft that
            // still holds it must not be marked Valid either.
            errors.push(FieldError::new(
                StackField::Backend,
                "NVENC availability could not be confirmed (hardware probe unavailable)",
            ));
        }
        errors
    }

    /// Validate the whole draft into a plan-ready snapshot.
    ///
    /// # Errors
    ///
    /// Returns the first diagnostic for an empty frame list/output, an invalid
    /// option, an unavailable backend, or a target that aliases a source.
    pub fn validate(&self, host: Option<&HostHardware>) -> Result<PreparedStack, String> {
        if self.sources.is_empty() {
            return Err("Add at least one image frame".to_owned());
        }
        let target = self.resolve_target()?;
        for source in &self.sources {
            if crate::probe_bridge::identity(source) == crate::probe_bridge::identity(&target) {
                return Err(format!(
                    "Output '{}' aliases source '{}'",
                    target.display(),
                    source.display()
                ));
            }
        }
        validate_backend(
            self.backend,
            self.vcodec,
            self.container,
            fastconv_pipeline::nvenc_compiled_in(),
            host,
        )?;
        Ok(PreparedStack {
            sources: self.sources.clone(),
            target,
            fps: self.resolve_fps()?,
            container: self.container,
            rate_control: self.resolve_rate_control()?,
            codec: self.vcodec,
            loop_count: self.resolve_loop()?,
            threads: self.resolve_threads()?,
            backend: self.backend.request(),
        })
    }

    /// Validate then execute the frame sequence, reporting progress through
    /// `observer` so the GUI can poll it without blocking the worker.
    ///
    /// # Errors
    ///
    /// Returns the first validation, probe or pipeline diagnostic; never
    /// silently changes codec, backend or rate control.
    pub fn execute_with_observer(
        &self,
        observer: &crate::runner::GuiExecutionObserver,
    ) -> Result<StackCompletion, WorkspaceRunError> {
        let prepared = self.validate(None).map_err(WorkspaceRunError::Failed)?;
        // The GUI commits an explicit image list. A path that turned into a
        // directory after intake must never reach the probe's singleton-
        // directory expansion, which has no GUI entry or frame cap. Recheck at
        // the execution boundary, after the picker/worker handoff.
        if let Some(directory) = prepared.sources.iter().find(|source| source.is_dir()) {
            return Err(WorkspaceRunError::Failed(format!(
                "stack source '{}' is a directory; add its images with Add folder",
                directory.display()
            )));
        }
        let started = Instant::now();
        let plan = fastconv_probe::prepare_frame_sequence(
            &prepared.sources,
            &prepared.target,
            prepared.fps,
            Some(prepared.container),
            prepared.rate_control,
            Some(prepared.codec),
            prepared.loop_count,
            prepared.threads,
            prepared.backend,
            fastconv_pipeline::nvenc_compiled_in(),
        )
        .map_err(|error| WorkspaceRunError::Failed(gui_error_text(&error.to_string())))?;
        let report = fastconv_pipeline::execute_frame_sequence_with_observer(&plan, observer)
            .map_err(|error| match error {
                fastconv_pipeline::PipelineError::Cancelled => WorkspaceRunError::Cancelled,
                other => WorkspaceRunError::Failed(gui_error_text(&other.to_string())),
            })?;
        let elapsed = started.elapsed();
        let backend = match (report.backend(), report.hardware_device()) {
            (HardwareBackend::Cpu, _) => crate::model::backend_display(HardwareBackend::Cpu),
            (backend, Some(device)) => {
                format!("{} on {device}", crate::model::backend_display(backend))
            }
            (backend, None) => crate::model::backend_display(backend),
        };
        Ok(StackCompletion {
            frames_encoded: report.frames_encoded().get(),
            width: report.dimensions().width().get(),
            height: report.dimensions().height().get(),
            container: report.target_container(),
            codec: report.video_codec(),
            fps: report.fps().to_string(),
            backend,
            target: report.target_path().to_path_buf(),
            bytes: report.output_bytes().get(),
            elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            speed: u64_to_f64(report.frames_encoded().get()) / elapsed.as_secs_f64().max(1e-9),
        })
    }

    /// Validate then execute the frame sequence with a fresh no-op observer.
    ///
    /// # Errors
    ///
    /// See [`Self::execute_with_observer`].
    pub fn execute(&self) -> Result<StackCompletion, String> {
        self.execute_with_observer(&crate::runner::GuiExecutionObserver::new())
            .map_err(|error| match error {
                WorkspaceRunError::Cancelled => "stack encoding cancelled".to_owned(),
                WorkspaceRunError::Failed(message) => message,
            })
    }
}

/// Fully validated Stack request, ready for the probe boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedStack {
    pub sources: Vec<PathBuf>,
    pub target: PathBuf,
    pub fps: StackFps,
    pub container: VideoContainerFormat,
    pub rate_control: VideoRateControl,
    pub codec: TargetVideoCodec,
    pub loop_count: Option<AnimationLoop>,
    pub threads: Option<NonZeroUsize>,
    pub backend: StackBackendRequest,
}

/// Aggregated outcome of one Stack run.
#[derive(Clone, Debug, PartialEq)]
pub struct StackCompletion {
    pub frames_encoded: u64,
    pub width: u32,
    pub height: u32,
    pub container: VideoContainerFormat,
    pub codec: TargetVideoCodec,
    pub fps: String,
    pub backend: String,
    pub target: PathBuf,
    pub bytes: u64,
    pub elapsed_ms: u64,
    /// Frames per second, kept for the completion line only.
    pub speed: f64,
}

impl StackCompletion {
    /// One-line completion summary for the status bar.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "Encoded {} frame(s) [{}x{} | .{} | {} | {} FPS | {}] into {}: {:.2} MiB in {} ms ({:.2} FPS)",
            self.frames_encoded,
            self.width,
            self.height,
            self.container.extension(),
            self.codec.cli_name(),
            self.fps,
            self.backend,
            self.target.display(),
            u64_to_f64(self.bytes) / 1_048_576.0,
            self.elapsed_ms,
            self.speed
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;
    use crate::test_support::write_tiny_opaque_png;
    use fastconv_domain::FrameSequencePlan;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn three_frames(dir: &Path) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
        let mut paths = Vec::new();
        for index in 1..=3 {
            let path = dir.join(format!("frame_{index}.png"));
            write_tiny_opaque_png(&path, 4, 4)?;
            paths.push(path);
        }
        Ok(paths)
    }

    #[test]
    fn default_draft_matches_the_cli_defaults() {
        let draft = StackDraft::default();
        assert_eq!(draft.container, VideoContainerFormat::Gif);
        assert_eq!(draft.fps, "15");
        assert_eq!(draft.vcodec, TargetVideoCodec::Gif);
        assert_eq!(draft.rate, RateMode::Quality);
        assert_eq!(draft.quality, "80");
        assert_eq!(draft.backend, BackendChoice::Auto);
        assert_eq!(VideoContainerFormat::ALL.len(), 12);
    }

    #[test]
    fn reset_options_keeps_the_resolved_container_and_destination() {
        let mut draft = StackDraft {
            target: "/out/clip.mp4".to_owned(),
            ..StackDraft::default()
        };
        draft.set_container(VideoContainerFormat::Mp4);
        draft.quality = "42".to_owned();
        draft.reset_options();
        assert_eq!(draft.container, VideoContainerFormat::Mp4);
        assert_eq!(
            draft.vcodec,
            VideoContainerFormat::Mp4.default_video_codec()
        );
        assert_eq!(draft.target, "/out/clip.mp4");
        assert_eq!(draft.quality, "80");
    }

    #[test]
    fn frame_list_reordering_preserves_order_and_duplicates() {
        let mut draft = StackDraft::default();
        draft.add_files([
            PathBuf::from("a.png"),
            PathBuf::from("b.png"),
            PathBuf::from("a.png"),
        ]);
        draft.move_up(0);
        assert_eq!(draft.sources[0], PathBuf::from("a.png"));
        draft.move_up(2);
        assert_eq!(
            draft.sources,
            vec![
                PathBuf::from("a.png"),
                PathBuf::from("a.png"),
                PathBuf::from("b.png")
            ]
        );
        draft.move_down(1);
        assert_eq!(
            draft.sources,
            vec![
                PathBuf::from("a.png"),
                PathBuf::from("b.png"),
                PathBuf::from("a.png")
            ]
        );
        assert!(draft.remove(2));
        assert!(!draft.remove(99));
        assert_eq!(
            draft.sources,
            vec![PathBuf::from("a.png"), PathBuf::from("b.png")]
        );
        draft.clear();
        assert_eq!(draft.sources, Vec::<PathBuf>::new());
    }

    #[test]
    fn folder_scan_is_natural_numeric_and_skips_hidden_and_subdirs() -> TestResult {
        let dir = TempDir::new()?;
        for name in ["frame_2.png", "frame_10.png", "frame_1.png"] {
            write_tiny_opaque_png(&dir.path().join(name), 2, 2)?;
        }
        std::fs::write(dir.path().join(".hidden.png"), b"hidden")?;
        std::fs::write(dir.path().join("notes.txt"), b"text")?;
        std::fs::create_dir(dir.path().join("frame_0.png"))?;

        let scanned = scan_image_folder(dir.path())?;
        assert_eq!(
            scanned,
            vec![
                dir.path().join("frame_1.png"),
                dir.path().join("frame_2.png"),
                dir.path().join("frame_10.png"),
            ]
        );
        let mut draft = StackDraft::default();
        assert_eq!(draft.add_folder(dir.path())?.added, 3);
        assert_eq!(draft.sources, scanned);
        Ok(())
    }

    #[test]
    fn add_files_caps_at_max_frames_and_reports_dropped_paths() {
        let mut draft = StackDraft::default();
        let paths: Vec<PathBuf> = (0..MAX_FRAMES + 5)
            .map(|index| PathBuf::from(format!("frame-{index}.png")))
            .collect();
        let outcome = draft.add_files(paths);
        assert_eq!(outcome.added, MAX_FRAMES);
        assert_eq!(outcome.capped, 5);
        assert_eq!(draft.sources.len(), MAX_FRAMES);

        let again = draft.add_files([PathBuf::from("extra.png")]);
        assert_eq!(again.added, 0);
        assert_eq!(again.capped, 1);
        assert_eq!(draft.sources.len(), MAX_FRAMES);
    }

    #[test]
    fn folder_scan_with_small_limit_truncates_cleanly() -> TestResult {
        let dir = TempDir::new()?;
        for index in 1..=5 {
            write_tiny_opaque_png(&dir.path().join(format!("frame_{index}.png")), 2, 2)?;
        }
        let expected: Vec<PathBuf> = (1..=5)
            .map(|index| dir.path().join(format!("frame_{index}.png")))
            .collect();
        let scan = scan_image_folder_with_limit(dir.path(), 3)?;
        assert!(scan.truncated, "a fourth entry must be reported");
        assert_eq!(scan.images.len(), 3);
        assert!(
            scan.images.iter().all(|path| expected.contains(path)),
            "a bounded scan must only return real images from the folder"
        );

        let full = scan_image_folder_with_limit(dir.path(), 5)?;
        assert!(!full.truncated, "five entries fit the limit exactly");
        assert_eq!(full.images, expected);
        Ok(())
    }

    #[test]
    fn add_folder_propagates_scan_truncation_and_frame_caps() -> TestResult {
        let dir = TempDir::new()?;
        three_frames(dir.path())?;

        let mut full = StackDraft {
            sources: vec![PathBuf::from("seed.png"); MAX_FRAMES],
            ..StackDraft::default()
        };
        let capped = full.add_folder(dir.path())?;
        assert_eq!(capped.added, 0);
        assert_eq!(capped.capped, 3);
        assert!(!capped.scan_truncated);
        assert_eq!(full.sources.len(), MAX_FRAMES);

        let scan = scan_image_folder_with_limit(dir.path(), 2)?;
        assert!(scan.truncated);
        Ok(())
    }

    #[test]
    fn all_twelve_containers_clamp_codecs_and_caps() -> TestResult {
        for container in VideoContainerFormat::ALL {
            let mut draft = StackDraft::default();
            draft.set_container(container);
            assert!(
                container.supported_video_codecs().contains(&draft.vcodec),
                "{container} clamped to an unsupported codec"
            );
            assert_eq!(draft.vcodec, container.default_video_codec());
            if container.is_animation() {
                assert!(!supports_bitrate(container, draft.vcodec));
                assert_eq!(draft.resolve_loop()?, Some(AnimationLoop::Infinite));
            } else {
                assert_eq!(draft.resolve_loop()?, None);
            }
        }

        let mut draft = StackDraft::default();
        draft.set_container(VideoContainerFormat::Mp4);
        draft.set_codec(TargetVideoCodec::H264);
        draft.set_container(VideoContainerFormat::Webm);
        assert_eq!(draft.vcodec, TargetVideoCodec::Vp9);
        draft.set_codec(TargetVideoCodec::Mjpeg);
        assert_eq!(draft.vcodec, TargetVideoCodec::Vp9);
        Ok(())
    }

    #[test]
    fn unsupported_codec_choice_keeps_the_current_codec() {
        let mut draft = StackDraft::default();
        draft.set_container(VideoContainerFormat::Webm);
        draft.set_codec(TargetVideoCodec::Av1);
        assert_eq!(draft.vcodec, TargetVideoCodec::Av1);

        // H264 is not offered for WebM: requesting it must not replace the
        // supported AV1 selection with the container default (VP9).
        assert!(
            !draft
                .container
                .supported_video_codecs()
                .contains(&TargetVideoCodec::H264)
        );
        draft.set_codec(TargetVideoCodec::H264);
        assert_eq!(draft.vcodec, TargetVideoCodec::Av1);
    }

    #[test]
    fn bitrate_is_legal_only_for_non_mjpeg_video_codecs() -> TestResult {
        for container in VideoContainerFormat::ALL {
            for codec in container.supported_video_codecs() {
                let draft = StackDraft {
                    container,
                    vcodec: *codec,
                    rate: RateMode::Bitrate,
                    bitrate: "2M".to_owned(),
                    ..StackDraft::default()
                };
                let result = draft.resolve_rate_control();
                assert_eq!(
                    result.is_ok(),
                    supports_bitrate(container, *codec),
                    "{container}/{codec}"
                );
                assert_eq!(
                    fastconv_domain::StackExecutionMode::validate_stack_request(
                        container,
                        Some(*codec),
                        VideoRateControl::Bitrate(VideoBitrate::parse("2M")?),
                        None,
                        StackBackendRequest::Auto,
                        true,
                    )
                    .is_ok(),
                    supports_bitrate(container, *codec),
                    "domain disagrees for {container}/{codec}"
                );
            }
        }
        let mut draft = StackDraft::default();
        draft.set_container(VideoContainerFormat::Mp4);
        draft.set_codec(TargetVideoCodec::Mjpeg);
        assert_eq!(draft.rate, RateMode::Quality, "MJPEG clamps bitrate");
        Ok(())
    }

    #[test]
    fn loop_counts_are_animation_only_and_bounded() -> TestResult {
        let mut draft = StackDraft {
            loop_mode: LoopChoice::Times,
            loop_times: "3".to_owned(),
            ..StackDraft::default()
        };
        assert_eq!(
            draft.resolve_loop()?,
            Some(AnimationLoop::Times(NonZeroU16::new(3).ok_or("nonzero")?))
        );
        for bad in ["0", "65536", "-1", "many"] {
            draft.loop_times = bad.to_owned();
            assert!(draft.resolve_loop().is_err(), "loop {bad} must be rejected");
        }
        draft.set_container(VideoContainerFormat::Mp4);
        assert_eq!(draft.resolve_loop()?, None, "video containers reject loops");
        let error = fastconv_domain::StackExecutionMode::validate_stack_request(
            VideoContainerFormat::Mp4,
            Some(TargetVideoCodec::H264),
            VideoRateControl::DEFAULT,
            Some(AnimationLoop::Infinite),
            StackBackendRequest::Auto,
            false,
        )
        .err()
        .ok_or("a loop on a video container must be rejected")?;
        assert!(error.to_string().contains("loop"), "{error}");
        Ok(())
    }

    #[test]
    fn fps_bounds_and_avi_microsecond_header_are_enforced() -> TestResult {
        let mut draft = StackDraft {
            fps: "29.97".to_owned(),
            ..StackDraft::default()
        };
        assert_eq!(draft.resolve_fps()?, StackFps::new(29.97)?);
        for bad in ["0", "-1", "nan", "inf", "1e9"] {
            draft.fps = bad.to_owned();
            assert!(draft.resolve_fps().is_err(), "FPS {bad} must be rejected");
        }

        let dir = TempDir::new()?;
        let frames = three_frames(dir.path())?;
        let mut draft = StackDraft {
            sources: frames,
            target: dir.path().join("slow.avi").to_string_lossy().into_owned(),
            fps: "0.000001".to_owned(),
            ..StackDraft::default()
        };
        draft.set_container(VideoContainerFormat::Avi);
        let error = draft.execute().err().ok_or("AVI must reject this FPS")?;
        assert!(error.contains("AVI cannot represent"), "{error}");
        Ok(())
    }

    #[test]
    fn target_aliases_and_backend_honesty_are_rejected() -> TestResult {
        let dir = TempDir::new()?;
        let alias = dir.path().join("alias.gif");
        std::fs::write(&alias, b"not really a gif")?;
        let draft = StackDraft {
            sources: vec![alias.clone()],
            target: alias.to_string_lossy().into_owned(),
            ..StackDraft::default()
        };
        let error = draft.validate(None).err().ok_or("alias must be rejected")?;
        assert!(error.contains("aliases source"), "{error}");

        for choice in [BackendChoice::Auto, BackendChoice::Cpu] {
            assert!(
                validate_backend(
                    choice,
                    TargetVideoCodec::Gif,
                    VideoContainerFormat::Gif,
                    false,
                    None
                )
                .is_ok()
            );
        }
        let error = validate_backend(
            BackendChoice::Nvenc,
            TargetVideoCodec::H264,
            VideoContainerFormat::Mp4,
            false,
            None,
        )
        .err()
        .ok_or("uncompiled NVENC must be rejected")?;
        assert!(error.contains("no silent CPU fallback"), "{error}");

        let error = validate_backend(
            BackendChoice::Nvenc,
            TargetVideoCodec::Gif,
            VideoContainerFormat::Gif,
            true,
            None,
        )
        .err()
        .ok_or("NVENC + animation must be rejected")?;
        assert!(error.contains("no silent CPU fallback"), "{error}");
        Ok(())
    }

    #[test]
    fn end_to_end_stack_into_gif_and_webp_animations() -> TestResult {
        let dir = TempDir::new()?;
        let frames = three_frames(dir.path())?;

        for (container, codec) in [
            (VideoContainerFormat::Gif, TargetVideoCodec::Gif),
            (VideoContainerFormat::Webp, TargetVideoCodec::Webp),
        ] {
            let mut draft = StackDraft {
                sources: frames.clone(),
                target: dir
                    .path()
                    .join(format!("animation.{}", container.extension()))
                    .to_string_lossy()
                    .into_owned(),
                ..StackDraft::default()
            };
            draft.set_container(container);
            let report = draft.execute()?;
            assert_eq!(report.frames_encoded, 3, "{container}");
            assert_eq!((report.width, report.height), (4, 4));
            assert_eq!(report.container, container);
            assert_eq!(report.codec, codec);
            assert!(report.target.is_file(), "{container} output missing");
            assert!(std::fs::metadata(&report.target)?.len() > 0);
            assert!(report.summary().contains("Encoded 3 frame(s)"));
            std::fs::remove_file(&report.target)?;
        }
        Ok(())
    }

    #[test]
    fn end_to_end_stack_then_frames_round_trip() -> TestResult {
        let dir = TempDir::new()?;
        let frames = three_frames(dir.path())?;
        let stack = StackDraft {
            sources: frames,
            target: dir
                .path()
                .join("roundtrip.gif")
                .to_string_lossy()
                .into_owned(),
            ..StackDraft::default()
        };
        let stacked = stack.execute()?;
        assert_eq!(stacked.frames_encoded, 3);
        assert!(std::fs::metadata(&stacked.target)?.len() > 0);

        let out = dir.path().join("extracted");
        let mut extraction = crate::frames::FramesDraft {
            output_dir: out.to_string_lossy().into_owned(),
            ..crate::frames::FramesDraft::default()
        };
        extraction.add_sources([stacked.target.clone()]);
        let extracted = extraction.execute()?;
        assert_eq!(extracted.frames_extracted, 3);
        for index in 1..=3 {
            let file = out.join(format!("frame_{index:06}.png"));
            assert!(file.is_file(), "missing {}", file.display());
            assert!(std::fs::metadata(&file)?.len() > 0);
        }
        Ok(())
    }

    #[test]
    fn prepared_request_is_plan_compatible() -> TestResult {
        let dir = TempDir::new()?;
        let frames = three_frames(dir.path())?;
        let draft = StackDraft {
            sources: frames,
            target: dir.path().join("plan.gif").to_string_lossy().into_owned(),
            ..StackDraft::default()
        };
        let prepared = draft.validate(None)?;
        let plan: FrameSequencePlan = fastconv_probe::prepare_frame_sequence(
            &prepared.sources,
            &prepared.target,
            prepared.fps,
            Some(prepared.container),
            prepared.rate_control,
            Some(prepared.codec),
            prepared.loop_count,
            prepared.threads,
            prepared.backend,
            fastconv_pipeline::nvenc_compiled_in(),
        )?;
        assert_eq!(plan.frames().len(), 3);
        Ok(())
    }

    #[test]
    fn picked_target_keeps_trailing_space_and_syncs_extension() {
        let folder = PathBuf::from("/tmp/stack frames ");
        let mut draft = StackDraft::default();
        draft.set_target_folder(&folder);
        let suggested = folder.join("stack.gif");
        assert_eq!(draft.picked_target, Some(suggested.clone()));
        assert_eq!(draft.target, suggested.to_string_lossy().into_owned());
        assert_eq!(draft.resolve_target(), Ok(suggested));

        draft.set_container(VideoContainerFormat::Mp4);
        let renamed = folder.join("stack.mp4");
        assert_eq!(draft.picked_target, Some(renamed.clone()));
        assert_eq!(draft.target, renamed.to_string_lossy().into_owned());
        assert_eq!(draft.resolve_target(), Ok(renamed));
    }

    #[cfg(unix)]
    #[test]
    fn picked_target_preserves_non_utf8_native_path() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let picked = PathBuf::from(OsStr::from_bytes(b"/tmp/out/fra\xffmes.gif"));
        let mut draft = StackDraft {
            picked_target: Some(picked.clone()),
            target: picked.to_string_lossy().into_owned(),
            ..StackDraft::default()
        };
        assert_eq!(draft.resolve_target(), Ok(picked));

        draft.set_container(VideoContainerFormat::Mp4);
        let renamed = PathBuf::from(OsStr::from_bytes(b"/tmp/out/fra\xffmes.mp4"));
        assert_eq!(draft.picked_target, Some(renamed.clone()));
        assert_eq!(draft.resolve_target(), Ok(renamed));
        assert!(draft.target.contains('\u{fffd}'));
    }

    #[test]
    fn typed_target_still_resolves_from_text() {
        let mut draft = StackDraft {
            target: "  /tmp/out/typed.avi  ".to_owned(),
            ..StackDraft::default()
        };
        assert_eq!(draft.picked_target, None);
        assert_eq!(
            draft.resolve_target(),
            Ok(PathBuf::from("/tmp/out/typed.gif"))
        );

        draft.set_container(VideoContainerFormat::Avi);
        assert_eq!(draft.picked_target, None);
        assert_eq!(draft.target, "/tmp/out/typed.avi");
        assert_eq!(
            draft.resolve_target(),
            Ok(PathBuf::from("/tmp/out/typed.avi"))
        );
    }

    #[test]
    fn execute_rejects_a_source_that_became_a_directory() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("frames.png");
        std::fs::create_dir(&source)?;
        let mut draft = StackDraft::default();
        draft.sources.push(source);
        draft.target = dir.path().join("out.gif").to_string_lossy().into_owned();

        let error = draft
            .execute()
            .err()
            .ok_or("a directory source must be rejected before probing")?;
        assert!(error.contains("is a directory"), "{error}");
        Ok(())
    }

    #[test]
    fn live_field_errors_cover_target_rate_backend_and_threads() {
        // Empty target is a live error: the pill must never say Valid before a
        // destination exists.
        let empty = StackDraft::default();
        assert!(
            empty
                .field_errors(None)
                .iter()
                .any(|error| error.field == StackField::Target)
        );

        let bad_quality = StackDraft {
            target: "out.gif".to_owned(),
            quality: "101".to_owned(),
            ..StackDraft::default()
        };
        assert!(
            bad_quality
                .field_errors(None)
                .iter()
                .any(|error| error.field == StackField::Quality)
        );

        // NVENC can never be marked valid for an animation container, and the
        // picker hides it entirely without a confirmed host.
        let nvenc = StackDraft {
            target: "out.gif".to_owned(),
            backend: BackendChoice::Nvenc,
            ..StackDraft::default()
        };
        assert!(
            nvenc
                .field_errors(None)
                .iter()
                .any(|error| error.field == StackField::Backend)
        );
        assert!(!BackendChoice::Nvenc.available(true, None));
        assert!(BackendChoice::Auto.available(false, None));
        assert!(BackendChoice::Cpu.available(false, None));

        let bad_threads = StackDraft {
            target: "out.gif".to_owned(),
            threads: ThreadChoice::Explicit,
            threads_value: "0".to_owned(),
            ..StackDraft::default()
        };
        assert!(
            bad_threads
                .field_errors(None)
                .iter()
                .any(|error| error.field == StackField::Threads)
        );
    }

    #[test]
    fn completion_summary_uses_fps_and_mib() {
        let completion = StackCompletion {
            frames_encoded: 10,
            width: 320,
            height: 240,
            container: VideoContainerFormat::Gif,
            codec: TargetVideoCodec::Gif,
            fps: "15".to_owned(),
            backend: "CPU".to_owned(),
            target: PathBuf::from("/tmp/stack.gif"),
            bytes: 2 * 1_048_576,
            elapsed_ms: 1000,
            speed: 10.0,
        };
        let summary = completion.summary();
        assert!(summary.contains("FPS"));
        assert!(summary.contains("MiB"));
        assert!(summary.contains("CPU"));
        assert!(!summary.contains(" fps"));
        assert!(!summary.contains(" MB"));
    }
}
