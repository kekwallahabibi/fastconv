//! Headless state, validation and execution for the Frames workspace tab.
//!
//! This mirrors `fastconv frames`: every option is validated once here before
//! the probe boundary, and the pipeline is called directly in Rust. There is no
//! `ffmpeg`/`ffprobe`/`fastconv` subprocess and no silent CPU fallback.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use fastconv_domain::{
    FrameExtractionReport, FrameRange, FrameSelection, HardwareBackend, ImageCompression,
    ImageOutputFormat, ImageQuality, VideoContainerFormat, u64_to_f64,
};
use fastconv_pipeline::{ExecutionObserver, PipelineError};

use crate::model::{FieldError, WorkspaceRunError, gui_error_text};
use crate::options::{ThreadChoice, parse_threads};

/// Upper bound on sources held by one Frames draft. Keeps the plan and its
/// per-source output directories bounded when a large drop/pick arrives.
pub const MAX_SOURCES: usize = 128;

/// Upper bound on directory entries inspected in one source-folder scan.
pub const MAX_FOLDER_ENTRIES: usize = 4_096;

/// Every still-image output format the CLI's `frames` command accepts.
pub const OUTPUT_FORMATS: [ImageOutputFormat; 12] = [
    ImageOutputFormat::Png,
    ImageOutputFormat::Jpeg,
    ImageOutputFormat::Webp,
    ImageOutputFormat::Qoi,
    ImageOutputFormat::Bmp,
    ImageOutputFormat::Tiff,
    ImageOutputFormat::Jxl,
    ImageOutputFormat::Avif,
    ImageOutputFormat::Gif,
    ImageOutputFormat::Ico,
    ImageOutputFormat::Pnm,
    ImageOutputFormat::Heic,
];

/// Display wrapper for a Frames output format: `PNG`, `JPEG`, `WebP`, matching
/// the Convert and Stack labels instead of the domain's lowercase extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatChoice(pub ImageOutputFormat);

impl FormatChoice {
    /// Every choice in display order.
    #[must_use]
    pub fn all() -> Vec<Self> {
        OUTPUT_FORMATS.iter().copied().map(Self).collect()
    }

    /// The underlying domain format.
    #[must_use]
    pub const fn format(self) -> ImageOutputFormat {
        self.0
    }
}

impl std::fmt::Display for FormatChoice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(format_label(self.0))
    }
}

/// Stable, properly cased label of one still-image output format.
#[must_use]
pub const fn format_label(format: ImageOutputFormat) -> &'static str {
    match format {
        ImageOutputFormat::Png => "PNG",
        ImageOutputFormat::Jpeg => "JPEG",
        ImageOutputFormat::Webp => "WebP",
        ImageOutputFormat::Qoi => "QOI",
        ImageOutputFormat::Bmp => "BMP",
        ImageOutputFormat::Tiff => "TIFF",
        ImageOutputFormat::Jxl => "JXL",
        ImageOutputFormat::Avif => "AVIF",
        ImageOutputFormat::Gif => "GIF",
        ImageOutputFormat::Ico => "ICO",
        ImageOutputFormat::Pnm => "PNM",
        ImageOutputFormat::Heic => "HEIC",
    }
}

/// How frames are picked from a source. Mirrors `--fps` / `--every`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SelectionChoice {
    #[default]
    All,
    TargetFps,
    Every,
}

impl SelectionChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 3] = [Self::All, Self::TargetFps, Self::Every];

    /// Stable label for the pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All frames",
            Self::TargetFps => "Target FPS",
            Self::Every => "Every Nth frame",
        }
    }
}

impl std::fmt::Display for SelectionChoice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Compression intent. `Default` passes `None` and lets the domain pick the
/// format's natural mode; the other two pass explicit validated compression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompressionChoice {
    #[default]
    Default,
    Lossy,
    Lossless,
}

impl CompressionChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 3] = [Self::Default, Self::Lossy, Self::Lossless];

    /// Stable label for the pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Lossy => "Lossy quality",
            Self::Lossless => "Lossless",
        }
    }
}

impl std::fmt::Display for CompressionChoice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Backends offered by the Frames tab. Extraction is CPU-only: `Auto` resolves
/// to CPU because there is no GPU extraction path, and there is deliberately no
/// NVENC choice that could silently downgrade to CPU later.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    #[default]
    Auto,
    Cpu,
}

impl BackendChoice {
    /// All selectable values in display order.
    pub const ALL: [Self; 2] = [Self::Auto, Self::Cpu];

    /// Stable label for the pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
        }
    }

    /// Both choices resolve to the CPU path; no GPU backend is ever produced.
    #[must_use]
    pub const fn hardware_backend(self) -> HardwareBackend {
        HardwareBackend::Cpu
    }
}

impl std::fmt::Display for BackendChoice {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.label())
    }
}

/// Reject any GPU backend for frame extraction, matching the CLI parser.
///
/// # Errors
///
/// Returns an explicit diagnostic naming the GPU backend; never falls back.
pub fn validate_backend(backend: HardwareBackend) -> Result<(), String> {
    match backend {
        HardwareBackend::Cpu => Ok(()),
        HardwareBackend::Gpu(gpu) => Err(format!(
            "Frame extraction cannot use {gpu} acceleration; choose CPU (there is no silent CPU fallback)"
        )),
    }
}

/// One editable Frames field that can carry a validation error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramesField {
    OutputDir,
    Quality,
    Fps,
    Every,
    Start,
    End,
    Threads,
}

/// Whether `format` accepts a lossy quality factor.
#[must_use]
pub const fn supports_lossy(format: ImageOutputFormat) -> bool {
    matches!(
        format,
        ImageOutputFormat::Webp
            | ImageOutputFormat::Jpeg
            | ImageOutputFormat::Jxl
            | ImageOutputFormat::Avif
            | ImageOutputFormat::Heic
    )
}

/// Whether `format` accepts explicit lossless encoding.
#[must_use]
pub const fn supports_lossless(format: ImageOutputFormat) -> bool {
    matches!(
        format,
        ImageOutputFormat::Webp
            | ImageOutputFormat::Jxl
            | ImageOutputFormat::Png
            | ImageOutputFormat::Bmp
            | ImageOutputFormat::Qoi
            | ImageOutputFormat::Tiff
            | ImageOutputFormat::Ico
            | ImageOutputFormat::Pnm
    )
}

/// Whether a dropped path looks like a video or animated-image source.
#[must_use]
pub fn is_source_candidate(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| VideoContainerFormat::from_extension(extension).is_some())
}

/// Bounded result of one source-folder scan: the video/animated sources kept
/// in natural numeric order and whether more directory entries were left
/// unread.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceFolderScan {
    pub sources: Vec<PathBuf>,
    pub truncated: bool,
}

/// Scan the top level of a folder for video or animated sources in natural
/// numeric order, inspecting at most `entry_limit` directory entries and
/// keeping at most `entry_limit` sources. `truncated` reports an unread
/// remaining entry.
///
/// Hidden entries (`.`-prefixed) and subdirectories are skipped;
/// `clip_2.mp4` sorts before `clip_10.mp4`. Non-media files are ignored.
///
/// # Errors
///
/// Returns a diagnostic for an unreadable folder or entry.
pub fn scan_source_folder_with_limit(
    folder: &Path,
    entry_limit: usize,
) -> Result<SourceFolderScan, String> {
    let entries = fs::read_dir(folder)
        .map_err(|error| format!("cannot read folder '{}': {error}", folder.display()))?;
    let mut sources = Vec::new();
    let mut truncated = false;
    for (inspected, entry) in entries.enumerate() {
        if inspected >= entry_limit || sources.len() >= entry_limit {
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
        let path = entry.path();
        if is_source_candidate(&path) {
            sources.push(path);
        }
    }
    sources.sort_by(|left, right| {
        let left_name = left
            .file_name()
            .map_or(<&[u8]>::default(), OsStr::as_encoded_bytes);
        let right_name = right
            .file_name()
            .map_or(<&[u8]>::default(), OsStr::as_encoded_bytes);
        fastconv_probe::natural_cmp_bytes(left_name, right_name).then_with(|| left.cmp(right))
    });
    Ok(SourceFolderScan { sources, truncated })
}

/// Normalized progress units one source contributes to a whole run.
///
/// A multi-source run cannot know its total frame count before every source
/// has been decoded, so the run's progress is normalized over the *sources*:
/// each source owns an equal share. The bar then advances monotonically and
/// never jumps backwards when a later source raises the known total.
const SOURCE_PROGRESS_UNITS: u64 = 1000;

/// Progress adapter for one source in a multi-source extraction run.
///
/// Source-local counters are normalized against the whole run instead of being
/// summed, so the aggregate fraction never moves backwards when a later
/// source is probed. A single-source run keeps its exact frame counts. A
/// source whose total is unknown (an animation demuxer that cannot name its
/// frame count) flips the whole run to raw frame counts with an unknown total
/// instead of reporting a zero-share determinate fraction.
struct SourceProgressObserver<'a, O: ExecutionObserver> {
    observer: &'a O,
    /// Index of this source in the run (0-based).
    source_index: usize,
    /// Number of sources in the run.
    source_count: usize,
    /// Raw frames completed by all earlier sources in this run.
    completed_base: u64,
    /// Set once any source reports an unknown total; from then on the whole
    /// run reports raw frame counts with no total.
    run_indeterminate: &'a AtomicBool,
    source_max_completed: AtomicU64,
}

impl<'a, O: ExecutionObserver> SourceProgressObserver<'a, O> {
    fn new(
        observer: &'a O,
        source_index: usize,
        source_count: usize,
        completed_base: u64,
        run_indeterminate: &'a AtomicBool,
    ) -> Self {
        Self {
            observer,
            source_index,
            source_count,
            completed_base,
            run_indeterminate,
            source_max_completed: AtomicU64::new(0),
        }
    }

    /// High-water mark of this source's raw frame count; used to derive the
    /// base for the next source.
    fn max_completed(&self) -> u64 {
        self.source_max_completed.load(Ordering::Acquire)
    }

    /// Whole-run progress for this source's latest report.
    ///
    /// A single source knows its own total, so its frame counts are exact. A
    /// multi-source run reports normalized units: everything before this
    /// source plus this source's own share of the run. Once any source's
    /// total is unknown, the run reports raw frame counts with no total, so
    /// the GUI can show the raw count instead of a frozen percentage.
    fn run_progress(&self, completed: u64, total: Option<u64>) -> (u64, Option<u64>) {
        if self.run_indeterminate.load(Ordering::Acquire) || total.is_none() {
            self.run_indeterminate.store(true, Ordering::Release);
            return (self.completed_base.saturating_add(completed), None);
        }
        let total = total.unwrap_or(0);
        let source_count = u64::try_from(self.source_count).unwrap_or(u64::MAX);
        if source_count <= 1 {
            return (completed, Some(total));
        }
        let run_total = source_count.saturating_mul(SOURCE_PROGRESS_UNITS);
        let base = u64::try_from(self.source_index)
            .unwrap_or(u64::MAX)
            .saturating_mul(SOURCE_PROGRESS_UNITS);
        let share = if total > 0 {
            completed
                .saturating_mul(SOURCE_PROGRESS_UNITS)
                .checked_div(total)
                .unwrap_or(0)
                .min(SOURCE_PROGRESS_UNITS)
        } else {
            0
        };
        (base.saturating_add(share), Some(run_total))
    }
}

impl<O: ExecutionObserver> ExecutionObserver for SourceProgressObserver<'_, O> {
    fn is_active(&self) -> bool {
        self.observer.is_active()
    }

    fn on_progress(&self, completed: u64, total: Option<u64>) {
        self.source_max_completed
            .fetch_max(completed, Ordering::AcqRel);
        let (run_completed, run_total) = self.run_progress(completed, total);
        self.observer.on_progress(run_completed, run_total);
    }

    fn is_cancelled(&self) -> bool {
        self.observer.is_cancelled()
    }
}

/// Raw, unvalidated Frames-tab state. Parsing happens exactly once in
/// [`FramesDraft::validate`] before the probe boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramesDraft {
    pub sources: Vec<PathBuf>,
    /// Editable output-directory text (display only once a path is picked).
    pub output_dir: String,
    /// Native destination returned by the folder picker. Kept separate from the
    /// text so trailing spaces and non-UTF-8 names survive into execution.
    pub picked_output_dir: Option<PathBuf>,
    /// Force one subdirectory per source (also implied by multiple sources).
    pub per_source_subdir: bool,
    pub format: ImageOutputFormat,
    pub compression: CompressionChoice,
    /// Raw `0..=100` quality, only meaningful for lossy-capable formats.
    pub quality: String,
    pub selection: SelectionChoice,
    /// Raw target FPS, only meaningful for [`SelectionChoice::TargetFps`].
    pub fps: String,
    /// Raw sampling interval, only meaningful for [`SelectionChoice::Every`].
    pub every: String,
    /// Inclusive zero-based first frame index; blank means `0`.
    pub start: String,
    /// Inclusive zero-based last frame index; blank means "to the end".
    pub end: String,
    pub threads: ThreadChoice,
    pub threads_value: String,
    pub backend: BackendChoice,
}

impl Default for FramesDraft {
    fn default() -> Self {
        Self {
            sources: Vec::new(),
            output_dir: String::new(),
            picked_output_dir: None,
            per_source_subdir: false,
            format: ImageOutputFormat::Png,
            compression: CompressionChoice::Default,
            quality: "80".to_owned(),
            selection: SelectionChoice::All,
            fps: "30".to_owned(),
            every: "2".to_owned(),
            start: String::new(),
            end: String::new(),
            threads: ThreadChoice::Auto,
            threads_value: String::new(),
            backend: BackendChoice::Auto,
        }
    }
}

/// Counts from a bounded source insertion; `capped` paths were dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddSourcesOutcome {
    pub added: usize,
    pub capped: usize,
}

/// Directory name for one source, safe to join under the output root.
///
/// A path named `...gif` has the stem `..`; joining that would write frames
/// outside the selected output directory. Dot-only and empty stems collapse to
/// a fixed name so every per-source directory stays a direct child of the root.
fn safe_source_dir_name(source: &Path) -> String {
    source.file_stem().map_or_else(
        || "frame_source".to_owned(),
        |stem| {
            let stem = stem.to_string_lossy();
            match stem.as_ref() {
                "" | "." | ".." => "frame_source".to_owned(),
                other => other.to_owned(),
            }
        },
    )
}

/// Resolved identity for output-collision checks. Existing paths are
/// canonicalized so two symlinks to one directory compare equal; otherwise
/// the path as written is kept for a conservative lexical comparison.
fn resolved_output_identity(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// True when `source` sits at a path an extraction would generate
/// (`frame_<digits>.<ext>` inside `output_dir`), mirroring the probe boundary.
/// The batch preflight needs this before any extraction: checking pair by pair
/// is too late once an earlier source's frames overwrite a later source.
fn is_generated_frame_path(source: &Path, output_dir: &Path, extension: &str) -> bool {
    let Some(name) = source.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let Some(parent) = source.parent() else {
        return false;
    };
    if crate::probe_bridge::identity(parent) != crate::probe_bridge::identity(output_dir) {
        return false;
    }
    let Some(rest) = name.strip_prefix("frame_") else {
        return false;
    };
    let Some((digits, ext)) = rest.rsplit_once('.') else {
        return false;
    };
    ext == extension && !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

impl FramesDraft {
    /// Append source paths in order, preserving duplicates, up to
    /// [`MAX_SOURCES`] total. Excess paths are dropped and reported.
    pub fn add_sources(&mut self, paths: impl IntoIterator<Item = PathBuf>) -> AddSourcesOutcome {
        let mut outcome = AddSourcesOutcome::default();
        for path in paths {
            if self.sources.len() < MAX_SOURCES {
                self.sources.push(path);
                outcome.added += 1;
            } else {
                outcome.capped += 1;
            }
        }
        outcome
    }

    /// Remove one source. Returns `false` for an out-of-range index.
    pub fn remove_source(&mut self, index: usize) -> bool {
        if index < self.sources.len() {
            self.sources.remove(index);
            true
        } else {
            false
        }
    }

    /// Drop every source.
    pub fn clear_sources(&mut self) {
        self.sources.clear();
    }

    /// Reset every encoding option to its CLI default while keeping the chosen
    /// sources and output destination.
    pub fn reset_options(&mut self) {
        let sources = std::mem::take(&mut self.sources);
        let output_dir = std::mem::take(&mut self.output_dir);
        let picked_output_dir = self.picked_output_dir.take();
        *self = Self {
            sources,
            output_dir,
            picked_output_dir,
            ..Self::default()
        };
    }

    /// Apply a new image format, clearing options the format cannot accept.
    pub fn set_format(&mut self, format: ImageOutputFormat) {
        self.format = format;
        match self.compression {
            CompressionChoice::Lossless if !supports_lossless(format) => {
                self.compression = CompressionChoice::Default;
            }
            CompressionChoice::Lossy if !supports_lossy(format) => {
                self.compression = CompressionChoice::Default;
            }
            CompressionChoice::Default | CompressionChoice::Lossy | CompressionChoice::Lossless => {
            }
        }
        if !supports_lossy(format) {
            self.quality.clear();
        }
    }

    /// Resolve the explicit compression, rejecting illegal combinations.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for lossless on a lossy-only format, lossy quality
    /// on a lossless-only format (including GIF), or malformed quality input.
    pub fn resolve_compression(&self) -> Result<Option<ImageCompression>, String> {
        match self.compression {
            CompressionChoice::Default => Ok(None),
            CompressionChoice::Lossless => {
                if !supports_lossless(self.format) {
                    return Err(format!(
                        "{} does not accept lossless output; choose a lossless-capable format",
                        format_label(self.format)
                    ));
                }
                if !self.quality.trim().is_empty() {
                    return Err("cannot combine lossless with a quality factor".to_owned());
                }
                Ok(Some(ImageCompression::Lossless))
            }
            CompressionChoice::Lossy => {
                if !supports_lossy(self.format) {
                    return Err(format!(
                        "{} is lossless-only and does not accept a quality factor",
                        format_label(self.format)
                    ));
                }
                let raw = self.quality.trim();
                if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err("Quality must be a whole number from 0 to 100".to_owned());
                }
                let value = raw
                    .parse::<u8>()
                    .map_err(|_| "Quality must be a whole number from 0 to 100".to_owned())?;
                let quality = ImageQuality::new(value)
                    .map_err(|_| "Quality must be a whole number from 0 to 100".to_owned())?;
                Ok(Some(ImageCompression::Lossy { quality }))
            }
        }
    }

    /// Resolve the frame-selection mode, validating its numeric argument.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for non-finite/non-positive FPS, a zero sampling
    /// interval, or malformed numbers.
    pub fn resolve_selection(&self) -> Result<FrameSelection, String> {
        match self.selection {
            SelectionChoice::All => Ok(FrameSelection::All),
            SelectionChoice::TargetFps => {
                let raw = self.fps.trim();
                let fps = raw
                    .parse::<f64>()
                    .map_err(|_| "Target FPS must be a positive number".to_owned())?;
                FrameSelection::target_fps(fps).map_err(|error| gui_error_text(&error.to_string()))
            }
            SelectionChoice::Every => {
                let raw = self.every.trim();
                let every = raw
                    .parse::<NonZeroU32>()
                    .map_err(|_| "Frame interval must be a positive whole number".to_owned())?;
                Ok(FrameSelection::Every(every))
            }
        }
    }

    /// Resolve the inclusive zero-based frame range.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for malformed indices or `start > end`.
    pub fn resolve_range(&self) -> Result<FrameRange, String> {
        let start_raw = self.start.trim();
        let start = if start_raw.is_empty() {
            0_u64
        } else {
            start_raw
                .parse::<u64>()
                .map_err(|_| "Start frame must be a whole number (0 or greater)".to_owned())?
        };
        let end_raw = self.end.trim();
        let end = if end_raw.is_empty() {
            None
        } else {
            Some(
                end_raw
                    .parse::<u64>()
                    .map_err(|_| "End frame must be a whole number (0 or greater)".to_owned())?,
            )
        };
        FrameRange::new(start, end).map_err(|error| gui_error_text(&error.to_string()))
    }

    /// Resolve the worker count using the shared GUI-equivalent parser.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for a fixed choice with empty or invalid input.
    pub fn resolve_threads(&self) -> Result<Option<NonZeroUsize>, String> {
        parse_threads(self.threads, &self.threads_value).map_err(|error| error.message)
    }

    /// Live field-aware validation of the drawer controls: every error names
    /// the input that must render with the error border.
    #[must_use]
    pub fn field_errors(&self) -> Vec<FieldError<FramesField>> {
        let mut errors = Vec::new();
        if !self.has_output_dir() {
            errors.push(FieldError::new(
                FramesField::OutputDir,
                "Choose an output directory",
            ));
        }
        if let Err(message) = self.resolve_compression() {
            errors.push(FieldError::new(FramesField::Quality, message));
        }
        if let Err(message) = self.resolve_selection() {
            let field = match self.selection {
                SelectionChoice::TargetFps | SelectionChoice::All => FramesField::Fps,
                SelectionChoice::Every => FramesField::Every,
            };
            errors.push(FieldError::new(field, message));
        }
        if let Err(message) = self.resolve_range() {
            // The range resolver checks both bounds together; mark both so the
            // user sees which pair is inconsistent.
            errors.push(FieldError::new(FramesField::Start, message.clone()));
            errors.push(FieldError::new(FramesField::End, message));
        }
        if let Err(message) = self.resolve_threads() {
            errors.push(FieldError::new(FramesField::Threads, message));
        }
        errors
    }

    /// Native output root: a picked path wins over the editable text.
    fn native_output_dir(&self) -> PathBuf {
        self.picked_output_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(self.output_dir.trim()))
    }

    /// Whether a non-empty output destination is configured.
    #[must_use]
    pub fn has_output_dir(&self) -> bool {
        !self.native_output_dir().as_os_str().is_empty()
    }

    /// One output directory per source, in source order.
    ///
    /// A subdirectory is used when explicitly requested or when several sources
    /// share a destination; repeated stems get a numeric suffix so two videos
    /// named `clip.mp4` in different folders cannot overwrite each other's
    /// `frame_000001.*` files.
    #[must_use]
    pub fn output_dirs(&self) -> Vec<PathBuf> {
        let base = self.native_output_dir();
        let per_source = self.per_source_subdir || self.sources.len() > 1;
        if !per_source {
            return self.sources.iter().map(|_| base.clone()).collect();
        }
        let mut used: HashSet<String> = HashSet::new();
        self.sources
            .iter()
            .map(|source| {
                let stem = safe_source_dir_name(source);
                let mut name = stem.clone();
                let mut attempt = 1_u32;
                while !used.insert(name.clone()) {
                    name = format!("{stem}-{attempt}");
                    attempt = attempt.saturating_add(1);
                }
                base.join(name)
            })
            .collect()
    }

    /// Validate the whole draft into a plan-ready snapshot.
    ///
    /// # Errors
    ///
    /// Returns the first diagnostic for an empty source/output selection, an
    /// invalid option, colliding output directories, or an output path that
    /// aliases or would overwrite any source in the batch.
    pub fn validate(&self) -> Result<PreparedFrames, String> {
        if self.sources.is_empty() {
            return Err("add at least one video or animated source".to_owned());
        }
        if self.native_output_dir().as_os_str().is_empty() {
            return Err("Choose an output directory".to_owned());
        }
        let output_dirs = self.output_dirs();

        // Distinct names can still resolve to the same directory through
        // symlinks; two sources would then share one set of numbered frames.
        let mut resolved: HashSet<PathBuf> = HashSet::new();
        for directory in &output_dirs {
            if !resolved.insert(resolved_output_identity(directory)) {
                return Err(format!(
                    "output directories resolve to the same location: '{}'",
                    directory.display()
                ));
            }
        }

        // Every source is checked against every output before extraction
        // starts. Checking each pair as it is probed is too late: an earlier
        // source can overwrite a later source that is paired with a different
        // output directory.
        let dir_identities: Vec<PathBuf> = output_dirs
            .iter()
            .map(|directory| crate::probe_bridge::identity(directory))
            .collect();
        let extension = self.format.extension();
        for source in &self.sources {
            let source_identity = crate::probe_bridge::identity(source);
            for (directory, dir_identity) in output_dirs.iter().zip(&dir_identities) {
                if source_identity.as_path() == dir_identity.as_path() {
                    return Err(format!(
                        "output directory '{}' aliases source '{}'",
                        directory.display(),
                        source.display()
                    ));
                }
                if is_generated_frame_path(source, directory, extension) {
                    return Err(format!(
                        "output directory '{}' would overwrite source '{}' (source matches a generated frame_<n>.<ext> path)",
                        directory.display(),
                        source.display()
                    ));
                }
            }
        }
        Ok(PreparedFrames {
            sources: self.sources.clone(),
            output_dirs,
            format: self.format,
            compression: self.resolve_compression()?,
            selection: self.resolve_selection()?,
            range: self.resolve_range()?,
            threads: self.resolve_threads()?,
            backend: self.backend.hardware_backend(),
        })
    }

    /// Validate then execute every source on the CPU path, reporting progress
    /// through `observer` so the GUI can poll it without blocking the worker.
    ///
    /// # Errors
    ///
    /// Returns the first validation, probe or pipeline diagnostic with the
    /// offending source path attached; never silently changes backend.
    pub fn execute_with_observer(
        &self,
        observer: &crate::runner::GuiExecutionObserver,
    ) -> Result<FramesCompletion, WorkspaceRunError> {
        self.execute_with(observer)
    }

    /// Shared per-source loop for both the observing and the no-op path.
    ///
    /// The observer decides how much progress work the pipeline pays for: a
    /// [`fastconv_pipeline::NoopObserver`] reports `is_active() == false`, so
    /// no per-frame progress bookkeeping happens at all.
    fn execute_with<O: ExecutionObserver>(
        &self,
        observer: &O,
    ) -> Result<FramesCompletion, WorkspaceRunError> {
        let prepared = self.validate().map_err(WorkspaceRunError::Failed)?;
        let started = Instant::now();
        let mut frames = 0_u64;
        let mut bytes = 0_u64;
        let mut dimensions = None;
        let source_count = prepared.sources.len();
        // Raw frames finished by earlier sources; feeds the indeterminate
        // (unknown-total) progress accounting.
        let mut frames_base = 0_u64;
        let run_indeterminate = AtomicBool::new(false);
        for (index, (source, directory)) in prepared
            .sources
            .iter()
            .zip(&prepared.output_dirs)
            .enumerate()
        {
            let source_observer = SourceProgressObserver::new(
                observer,
                index,
                source_count,
                frames_base,
                &run_indeterminate,
            );
            let plan = fastconv_probe::prepare_frame_extraction(
                source,
                directory,
                prepared.format,
                prepared.compression,
                prepared.selection,
                prepared.range,
                prepared.threads,
                prepared.backend,
            )
            .map_err(|error| {
                WorkspaceRunError::Failed(format!(
                    "{}: {}",
                    source.display(),
                    gui_error_text(&error.to_string())
                ))
            })?;
            let report: FrameExtractionReport =
                fastconv_pipeline::execute_frame_extraction_with_observer(&plan, &source_observer)
                    .map_err(|error| match error {
                        PipelineError::Cancelled => WorkspaceRunError::Cancelled,
                        other => WorkspaceRunError::Failed(format!(
                            "{}: {}",
                            source.display(),
                            gui_error_text(&other.to_string())
                        )),
                    })?;
            frames_base = frames_base.saturating_add(source_observer.max_completed());
            frames = frames.saturating_add(report.frames_extracted().get());
            bytes = bytes.saturating_add(report.total_output_bytes().get());
            if dimensions.is_none() {
                dimensions = Some((report.width().get(), report.height().get()));
            }
        }
        let elapsed = started.elapsed();
        let (width, height) = dimensions.unwrap_or((0, 0));
        Ok(FramesCompletion {
            frames_extracted: frames,
            width,
            height,
            format: prepared.format,
            // Several sources write into separate subdirectories, so the first
            // one is not the destination of the aggregate frame count; report
            // their common root instead.
            output_dir: if prepared.output_dirs.len() > 1 {
                self.native_output_dir()
            } else {
                prepared
                    .output_dirs
                    .first()
                    .cloned()
                    .unwrap_or_else(|| self.native_output_dir())
            },
            bytes,
            elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            fps: u64_to_f64(frames) / elapsed.as_secs_f64().max(1e-9),
        })
    }

    /// Validate then execute every source with the pipeline's no-op observer.
    ///
    /// Nothing can read progress from this call, so it must not pay for the
    /// observer-gated per-frame bookkeeping.
    ///
    /// # Errors
    ///
    /// See [`Self::execute_with_observer`].
    pub fn execute(&self) -> Result<FramesCompletion, String> {
        // The no-op observer never cancels, but flatten the typed error so
        // callers without a cancel path keep a plain diagnostic.
        self.execute_with(&fastconv_pipeline::NoopObserver)
            .map_err(|error| match error {
                WorkspaceRunError::Cancelled => "frame extraction cancelled".to_owned(),
                WorkspaceRunError::Failed(message) => message,
            })
    }
}

/// Fully validated Frames request, ready for the probe boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedFrames {
    pub sources: Vec<PathBuf>,
    pub output_dirs: Vec<PathBuf>,
    pub format: ImageOutputFormat,
    pub compression: Option<ImageCompression>,
    pub selection: FrameSelection,
    pub range: FrameRange,
    pub threads: Option<NonZeroUsize>,
    pub backend: HardwareBackend,
}

/// Aggregated outcome of one Frames run.
#[derive(Clone, Debug, PartialEq)]
pub struct FramesCompletion {
    pub frames_extracted: u64,
    pub width: u32,
    pub height: u32,
    pub format: ImageOutputFormat,
    pub output_dir: PathBuf,
    pub bytes: u64,
    pub elapsed_ms: u64,
    /// Frames per second, kept for the completion line only.
    pub fps: f64,
}

impl FramesCompletion {
    /// One-line completion summary for the status bar.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "Extracted {} frame(s) [{}x{} | {}] into {}: {:.2} MiB in {} ms ({:.2} FPS)",
            self.frames_extracted,
            self.width,
            self.height,
            format_label(self.format),
            self.output_dir.display(),
            u64_to_f64(self.bytes) / 1_048_576.0,
            self.elapsed_ms,
            self.fps
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;
    use crate::test_support::write_tiny_animated_gif;
    use fastconv_domain::GpuBackend;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[derive(Default)]
    struct RecordingObserver {
        active: std::sync::atomic::AtomicBool,
        cancelled: std::sync::atomic::AtomicBool,
        completed: AtomicU64,
        total: AtomicU64,
        /// Raw frames reported while the total was unknown.
        units: AtomicU64,
        unknown_total: std::sync::atomic::AtomicBool,
    }

    impl RecordingObserver {
        fn new() -> Self {
            Self {
                active: std::sync::atomic::AtomicBool::new(true),
                ..Self::default()
            }
        }

        fn cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
        }

        fn completed(&self) -> u64 {
            self.completed.load(Ordering::Acquire)
        }

        fn total(&self) -> u64 {
            self.total.load(Ordering::Acquire)
        }

        fn units(&self) -> u64 {
            self.units.load(Ordering::Acquire)
        }

        fn unknown_total(&self) -> bool {
            self.unknown_total.load(Ordering::Acquire)
        }
    }

    impl ExecutionObserver for RecordingObserver {
        fn is_active(&self) -> bool {
            self.active.load(Ordering::Acquire)
        }

        fn on_progress(&self, completed: u64, total: Option<u64>) {
            if let Some(total) = total {
                self.completed.fetch_max(completed, Ordering::AcqRel);
                self.total.fetch_max(total, Ordering::AcqRel);
            } else {
                self.unknown_total.store(true, Ordering::Release);
                self.units.fetch_max(completed, Ordering::AcqRel);
            }
        }

        fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::Acquire)
        }
    }

    #[test]
    fn a_single_source_run_reports_its_exact_frame_counts() {
        let observer = RecordingObserver::new();
        let indeterminate = AtomicBool::new(false);
        let only = SourceProgressObserver::new(&observer, 0, 1, 0, &indeterminate);
        only.on_progress(8, Some(8));
        assert_eq!(observer.completed(), 8);
        assert_eq!(observer.total(), 8);
    }

    #[test]
    fn a_multi_source_run_never_moves_the_progress_backwards() {
        let observer = RecordingObserver::new();
        let indeterminate = AtomicBool::new(false);
        let first = SourceProgressObserver::new(&observer, 0, 2, 0, &indeterminate);
        first.on_progress(8, Some(8));
        assert_eq!(observer.completed(), SOURCE_PROGRESS_UNITS);
        assert_eq!(observer.total(), 2 * SOURCE_PROGRESS_UNITS);
        let after_first = run_fraction(&observer);

        // The second source is probed: its first callback must not drop the
        // bar below the share the first source already delivered.
        let second = SourceProgressObserver::new(&observer, 1, 2, 8, &indeterminate);
        second.on_progress(1, Some(5));
        assert_eq!(observer.completed(), SOURCE_PROGRESS_UNITS + 200);
        assert_eq!(observer.total(), 2 * SOURCE_PROGRESS_UNITS);
        let after_second = run_fraction(&observer);
        assert!(
            after_second > after_first,
            "the progress fraction must never move backwards ({after_first} -> {after_second})"
        );

        second.on_progress(5, Some(5));
        assert_eq!(observer.completed(), 2 * SOURCE_PROGRESS_UNITS);
        assert_eq!(observer.total(), 2 * SOURCE_PROGRESS_UNITS);
        assert!(
            (run_fraction(&observer) - 1.0).abs() < f32::EPSILON,
            "a finished run must report completion"
        );
        assert!(first.is_active());
        observer.cancel();
        assert!(first.is_cancelled());
    }

    #[test]
    fn an_unknown_source_total_flips_the_run_to_raw_frame_counts() {
        let observer = RecordingObserver::new();
        let indeterminate = AtomicBool::new(false);
        let first = SourceProgressObserver::new(&observer, 0, 2, 0, &indeterminate);
        first.on_progress(8, Some(8));
        assert_eq!(observer.completed(), SOURCE_PROGRESS_UNITS);
        assert!(!observer.unknown_total());

        // The second source's demuxer cannot name its frame count: the whole
        // run switches to raw frames with no total instead of reporting a
        // determinate fraction derived from a zero share.
        let second = SourceProgressObserver::new(&observer, 1, 2, 8, &indeterminate);
        second.on_progress(37, None);
        assert!(observer.unknown_total());
        assert_eq!(observer.units(), 45, "the raw frames stay visible");

        // Once unknown, the run stays indeterminate: a later report that does
        // carry a total must not fabricate a fraction from a mixed base.
        second.on_progress(100, Some(100));
        assert!(observer.unknown_total());
        assert_eq!(observer.units(), 108);
    }

    /// Fraction of the run the shared observer currently reports.
    fn run_fraction(observer: &RecordingObserver) -> f32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "progress display only; the unit counts stay far below the f32 mantissa"
        )]
        let fraction = observer.completed() as f32 / observer.total() as f32;
        fraction.clamp(0.0, 1.0)
    }

    #[test]
    fn default_draft_matches_the_cli_defaults() {
        let draft = FramesDraft::default();
        assert_eq!(draft.format, ImageOutputFormat::Png);
        assert_eq!(draft.compression, CompressionChoice::Default);
        assert_eq!(draft.quality, "80");
        assert_eq!(draft.selection, SelectionChoice::All);
        assert_eq!(draft.backend, BackendChoice::Auto);
        assert_eq!(draft.threads, ThreadChoice::Auto);
        assert_eq!(draft.sources, Vec::<PathBuf>::new());
        assert_eq!(OUTPUT_FORMATS.len(), 12);
    }

    #[test]
    fn add_sources_caps_at_max_sources_and_reports_dropped_paths() {
        let mut draft = FramesDraft::default();
        let paths: Vec<PathBuf> = (0..MAX_SOURCES + 5)
            .map(|index| PathBuf::from(format!("clip-{index}.mp4")))
            .collect();
        let outcome = draft.add_sources(paths);
        assert_eq!(outcome.added, MAX_SOURCES);
        assert_eq!(outcome.capped, 5);
        assert_eq!(draft.sources.len(), MAX_SOURCES);

        let again = draft.add_sources([PathBuf::from("extra.mp4")]);
        assert_eq!(again.added, 0);
        assert_eq!(again.capped, 1);
        assert_eq!(draft.sources.len(), MAX_SOURCES);
    }

    #[test]
    fn reset_options_keeps_sources_and_output_but_restores_defaults() {
        let mut draft = FramesDraft {
            output_dir: "/tmp/out".to_owned(),
            picked_output_dir: Some(PathBuf::from("/tmp/out")),
            ..FramesDraft::default()
        };
        draft.add_sources([PathBuf::from("clip.mp4")]);
        draft.format = ImageOutputFormat::Jpeg;
        draft.quality = "42".to_owned();
        draft.threads = ThreadChoice::Explicit;
        draft.threads_value = "3".to_owned();
        draft.reset_options();
        assert_eq!(draft.sources, vec![PathBuf::from("clip.mp4")]);
        assert_eq!(draft.output_dir, "/tmp/out");
        assert_eq!(draft.picked_output_dir, Some(PathBuf::from("/tmp/out")));
        assert_eq!(draft.format, ImageOutputFormat::Png);
        assert_eq!(draft.quality, "80");
        assert_eq!(draft.threads, ThreadChoice::Auto);
        assert_eq!(draft.threads_value, "");
    }

    #[test]
    fn source_folder_scan_is_bounded_naturally_sorted_and_media_only()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        for name in ["clip_10.mp4", "clip_2.mkv", "notes.txt", ".hidden.mp4"] {
            std::fs::write(dir.path().join(name), b"")?;
        }
        std::fs::create_dir(dir.path().join("subdir"))?;

        let scan = scan_source_folder_with_limit(dir.path(), MAX_FOLDER_ENTRIES)?;
        assert!(!scan.truncated);
        assert_eq!(
            scan.sources
                .iter()
                .map(|path| path
                    .file_name()
                    .map_or_else(String::new, |name| { name.to_string_lossy().into_owned() }))
                .collect::<Vec<_>>(),
            vec!["clip_2.mkv", "clip_10.mp4"]
        );

        let bounded = scan_source_folder_with_limit(dir.path(), 1)?;
        assert!(bounded.truncated, "an unread entry must be reported");
        assert!(bounded.sources.len() <= 1);
        Ok(())
    }

    #[test]
    fn compression_legality_matches_the_domain_for_all_twelve_formats() -> TestResult {
        for format in OUTPUT_FORMATS {
            // Omitting compression is legal everywhere (the domain picks a mode).
            fastconv_domain::ImageExecutionMode::resolve_cpu(format, None)
                .map_err(|error| format!("{format}: default compression rejected: {error}"))?;

            let mut draft = FramesDraft::default();
            draft.set_format(format);
            draft.compression = CompressionChoice::Lossy;
            draft.quality = "80".to_owned();
            let lossy = draft.resolve_compression();
            assert_eq!(lossy.is_ok(), supports_lossy(format), "{format} lossy");
            if let Ok(Some(compression)) = lossy {
                fastconv_domain::ImageExecutionMode::resolve_cpu(format, Some(compression))
                    .map_err(|error| format!("{format}: lossy rejected: {error}"))?;
            }

            let mut draft = FramesDraft::default();
            draft.set_format(format);
            draft.compression = CompressionChoice::Lossless;
            draft.quality.clear();
            let lossless = draft.resolve_compression();
            assert_eq!(
                lossless.is_ok(),
                supports_lossless(format),
                "{format} lossless"
            );
            if let Ok(Some(compression)) = lossless {
                fastconv_domain::ImageExecutionMode::resolve_cpu(format, Some(compression))
                    .map_err(|error| format!("{format}: lossless rejected: {error}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn set_format_clears_options_the_new_format_cannot_accept() {
        let mut draft = FramesDraft::default();
        draft.set_format(ImageOutputFormat::Webp);
        draft.compression = CompressionChoice::Lossless;
        draft.set_format(ImageOutputFormat::Jpeg);
        assert_eq!(draft.compression, CompressionChoice::Default);
        draft.compression = CompressionChoice::Lossy;
        draft.set_format(ImageOutputFormat::Gif);
        assert_eq!(draft.compression, CompressionChoice::Default);
        assert!(
            draft.quality.is_empty(),
            "GIF must never carry quality text"
        );
        draft.compression = CompressionChoice::Lossless;
        draft.set_format(ImageOutputFormat::Png);
        assert_eq!(draft.compression, CompressionChoice::Lossless);
    }

    #[test]
    fn lossless_and_quality_are_mutually_exclusive() {
        let mut draft = FramesDraft::default();
        draft.set_format(ImageOutputFormat::Webp);
        draft.compression = CompressionChoice::Lossless;
        draft.quality = "80".to_owned();
        let error = draft
            .resolve_compression()
            .err()
            .unwrap_or_else(|| "lossless + quality was silently accepted".to_owned());
        assert!(error.contains("cannot combine"), "{error}");
    }

    #[test]
    fn selection_modes_validate_all_arguments() -> TestResult {
        let mut draft = FramesDraft::default();
        assert_eq!(draft.resolve_selection()?, FrameSelection::All);

        draft.selection = SelectionChoice::TargetFps;
        draft.fps = "12.5".to_owned();
        assert_eq!(
            draft.resolve_selection()?,
            FrameSelection::target_fps(12.5).map_err(|error| error.to_string())?
        );
        for bad in ["0", "-1", "nan", "inf", "not-a-number"] {
            draft.fps = bad.to_owned();
            assert!(
                draft.resolve_selection().is_err(),
                "FPS {bad} must be rejected"
            );
        }

        draft.selection = SelectionChoice::Every;
        draft.every = "5".to_owned();
        assert_eq!(
            draft.resolve_selection()?,
            FrameSelection::Every(NonZeroU32::new(5).ok_or("nonzero")?)
        );
        for bad in ["0", "-1", "1.5", "not-a-number", "4294967296"] {
            draft.every = bad.to_owned();
            assert!(
                draft.resolve_selection().is_err(),
                "interval {bad} must be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn frame_range_is_zero_based_inclusive_and_rejects_inversions() -> TestResult {
        let mut draft = FramesDraft::default();
        assert_eq!(draft.resolve_range()?, FrameRange::new(0, None)?);

        draft.start = "3".to_owned();
        draft.end = "9".to_owned();
        assert_eq!(draft.resolve_range()?, FrameRange::new(3, Some(9))?);
        assert!(draft.resolve_range()?.contains(9));
        assert!(!draft.resolve_range()?.contains(10));

        draft.start = "10".to_owned();
        draft.end = "5".to_owned();
        assert!(draft.resolve_range().is_err());
        draft.start = "-1".to_owned();
        assert!(draft.resolve_range().is_err());
        Ok(())
    }

    #[test]
    fn gpu_backends_are_rejected_without_a_cpu_fallback() -> TestResult {
        validate_backend(HardwareBackend::Cpu)?;
        for gpu in [
            GpuBackend::Nvenc,
            GpuBackend::Vaapi,
            GpuBackend::Qsv,
            GpuBackend::Amf,
            GpuBackend::VideoToolbox,
            GpuBackend::Vulkan,
            GpuBackend::MediaCodec,
            GpuBackend::V4l2,
        ] {
            let backend = HardwareBackend::Gpu(gpu);
            let error = validate_backend(backend)
                .err()
                .ok_or("GPU backend must be rejected")?;
            assert!(error.contains("no silent CPU fallback"), "{error}");
            // The probe boundary rejects the same request before touching the
            // filesystem, so this needs no fixtures.
            let probe_error = fastconv_probe::prepare_frame_extraction(
                Path::new("missing.mp4"),
                Path::new("frames"),
                ImageOutputFormat::Png,
                None,
                FrameSelection::All,
                FrameRange::new(0, None)?,
                None,
                backend,
            )
            .err()
            .ok_or("probe must reject a GPU backend")?;
            assert!(
                probe_error.to_string().contains("no silent CPU fallback"),
                "{probe_error}"
            );
        }
        for choice in BackendChoice::ALL {
            assert_eq!(choice.hardware_backend(), HardwareBackend::Cpu);
            assert_ne!(choice.label(), "");
        }
        Ok(())
    }

    #[test]
    fn multiple_sources_get_distinct_per_stem_output_directories() {
        let mut draft = FramesDraft {
            output_dir: "/tmp/out".to_owned(),
            ..FramesDraft::default()
        };
        draft.add_sources([
            PathBuf::from("a/clip.mp4"),
            PathBuf::from("b/clip.mkv"),
            PathBuf::from("single.webm"),
        ]);
        assert_eq!(
            draft.output_dirs(),
            vec![
                PathBuf::from("/tmp/out/clip"),
                PathBuf::from("/tmp/out/clip-1"),
                PathBuf::from("/tmp/out/single"),
            ]
        );

        draft.remove_source(2);
        let mut one = draft.clone();
        one.sources = vec![PathBuf::from("a/clip.mp4")];
        one.per_source_subdir = false;
        assert_eq!(one.output_dirs(), vec![PathBuf::from("/tmp/out")]);
        one.per_source_subdir = true;
        assert_eq!(one.output_dirs(), vec![PathBuf::from("/tmp/out/clip")]);
        one.clear_sources();
        assert_eq!(one.output_dirs(), Vec::<PathBuf>::new());
    }

    #[test]
    fn validate_rejects_empty_inputs_and_source_aliases() -> TestResult {
        let mut draft = FramesDraft::default();
        assert!(draft.validate().is_err(), "no source must be rejected");
        draft.add_sources([PathBuf::from("clip.mp4")]);
        assert!(draft.validate().is_err(), "no output dir must be rejected");
        draft.output_dir = "clip.mp4".to_owned();
        let error = draft.validate().err().ok_or("alias must be rejected")?;
        assert!(error.contains("aliases source"), "{error}");
        Ok(())
    }

    #[test]
    fn end_to_end_gif_frame_extraction_writes_numbered_files() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("animated.gif");
        write_tiny_animated_gif(&source)?;
        let out = dir.path().join("frames");

        let mut draft = FramesDraft::default();
        draft.add_sources([source]);
        draft.output_dir = out.to_string_lossy().into_owned();
        draft.set_format(ImageOutputFormat::Png);

        let report = draft.execute()?;
        assert_eq!(report.frames_extracted, 2);
        assert_eq!((report.width, report.height), (2, 2));
        assert_eq!(report.output_dir, out);
        for name in ["frame_000001.png", "frame_000002.png"] {
            let file = out.join(name);
            assert!(file.is_file(), "missing {name}");
            assert!(std::fs::metadata(&file)?.len() > 0, "empty {name}");
        }
        assert!(report.summary().contains("Extracted 2 frame(s)"));
        Ok(())
    }

    #[test]
    fn end_to_end_lossy_frame_extraction_and_range_selection() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("animated.gif");
        write_tiny_animated_gif(&source)?;

        for (format, extension) in [
            (ImageOutputFormat::Webp, "webp"),
            (ImageOutputFormat::Jpeg, "jpg"),
        ] {
            let out = dir.path().join(format!("lossy-{extension}"));
            let mut draft = FramesDraft::default();
            draft.add_sources([source.clone()]);
            draft.output_dir = out.to_string_lossy().into_owned();
            draft.set_format(format);
            draft.compression = CompressionChoice::Lossy;
            draft.quality = "80".to_owned();
            let report = draft.execute()?;
            assert_eq!(report.frames_extracted, 2, "{format}");
            assert!(
                out.join(format!("frame_000001.{extension}")).is_file(),
                "{format} output missing"
            );
        }

        let out = dir.path().join("range");
        let mut draft = FramesDraft::default();
        draft.add_sources([source]);
        draft.output_dir = out.to_string_lossy().into_owned();
        draft.start = "1".to_owned();
        draft.end = "1".to_owned();
        let report = draft.execute()?;
        assert_eq!(report.frames_extracted, 1);
        assert!(out.join("frame_000001.png").is_file());
        assert!(!out.join("frame_000002.png").exists());
        Ok(())
    }

    #[test]
    fn dot_only_stems_stay_inside_the_output_root() -> TestResult {
        let dir = TempDir::new()?;
        let root = dir.path().join("out");
        let mut draft = FramesDraft {
            output_dir: root.to_string_lossy().into_owned(),
            ..FramesDraft::default()
        };
        // A file named `...gif` has the stem `..`. Joining that verbatim would
        // resolve to the root's parent, i.e. outside the chosen output dir.
        draft.add_sources([
            dir.path().join("...gif"),
            dir.path().join("nested").join("...gif"),
        ]);
        assert_eq!(
            draft.output_dirs(),
            vec![root.join("frame_source"), root.join("frame_source-1")]
        );
        for directory in draft.output_dirs() {
            assert!(
                !directory
                    .components()
                    .any(|component| component == std::path::Component::ParentDir),
                "escaping output directory: {}",
                directory.display()
            );
        }
        Ok(())
    }

    #[test]
    fn validate_rejects_cross_pair_generated_frame_overlap() -> TestResult {
        let dir = TempDir::new()?;
        let first = dir.path().join("clip.gif");
        write_tiny_animated_gif(&first)?;
        // This source sits in the output directory prepared for `first`; GIF
        // extraction would replace it with `frame_000001.gif` before its probe.
        let nested = dir.path().join("out").join("clip");
        std::fs::create_dir_all(&nested)?;
        let second = nested.join("frame_000001.gif");
        write_tiny_animated_gif(&second)?;

        let mut draft = FramesDraft {
            output_dir: dir.path().join("out").to_string_lossy().into_owned(),
            format: ImageOutputFormat::Gif,
            ..FramesDraft::default()
        };
        draft.add_sources([first, second]);
        let error = draft
            .validate()
            .err()
            .ok_or("cross-pair frame overlap must be rejected")?;
        assert!(error.contains("overwrite source"), "{error}");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn validate_rejects_output_directories_that_resolve_to_one_location() -> TestResult {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new()?;
        let shared = dir.path().join("shared");
        std::fs::create_dir_all(&shared)?;
        let root = dir.path().join("out");
        std::fs::create_dir_all(&root)?;
        symlink(&shared, root.join("a"))?;
        symlink(&shared, root.join("b"))?;

        let mut draft = FramesDraft {
            output_dir: root.to_string_lossy().into_owned(),
            ..FramesDraft::default()
        };
        draft.add_sources([dir.path().join("a.gif"), dir.path().join("b.gif")]);
        let error = draft
            .validate()
            .err()
            .ok_or("resolved output collision must be rejected")?;
        assert!(error.contains("same location"), "{error}");
        Ok(())
    }

    #[test]
    fn multi_source_completion_reports_the_common_output_root() -> TestResult {
        let dir = TempDir::new()?;
        let first = dir.path().join("first.gif");
        let second = dir.path().join("second.gif");
        write_tiny_animated_gif(&first)?;
        write_tiny_animated_gif(&second)?;
        let out = dir.path().join("out");

        let mut draft = FramesDraft::default();
        draft.add_sources([first, second]);
        draft.output_dir = out.to_string_lossy().into_owned();

        let report = draft.execute()?;
        assert_eq!(report.frames_extracted, 4);
        assert_eq!(report.output_dir, out);
        assert!(out.join("first").join("frame_000001.png").is_file());
        assert!(out.join("second").join("frame_000001.png").is_file());
        Ok(())
    }

    #[test]
    fn picked_output_dir_keeps_trailing_space_in_native_paths() {
        let picked = PathBuf::from("/tmp/out/frames ");
        let mut draft = FramesDraft {
            output_dir: picked.to_string_lossy().into_owned(),
            picked_output_dir: Some(picked.clone()),
            ..FramesDraft::default()
        };
        draft.add_sources([PathBuf::from("a/clip.mp4")]);
        assert_eq!(draft.output_dirs(), vec![picked.clone()]);
        draft.per_source_subdir = true;
        assert_eq!(draft.output_dirs(), vec![picked.join("clip")]);
    }

    #[cfg(unix)]
    #[test]
    fn picked_output_dir_preserves_non_utf8_native_path() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let bytes = b"/tmp/out/fra\xffmes";
        let picked = PathBuf::from(OsStr::from_bytes(bytes));
        let mut draft = FramesDraft {
            output_dir: picked.to_string_lossy().into_owned(),
            picked_output_dir: Some(picked.clone()),
            ..FramesDraft::default()
        };
        draft.add_sources([PathBuf::from("a/clip.mp4")]);
        assert_eq!(draft.output_dirs(), vec![picked]);
        assert!(draft.output_dir.contains('\u{fffd}'));
    }

    #[test]
    fn field_errors_name_each_invalid_control() {
        // An empty destination is a live error, so Start cannot be enabled and
        // the options pill never claims Valid while output is missing.
        let empty = FramesDraft::default();
        assert!(
            empty
                .field_errors()
                .iter()
                .any(|error| error.field == FramesField::OutputDir)
        );

        let mut draft = FramesDraft {
            output_dir: "/tmp/out".to_owned(),
            ..FramesDraft::default()
        };
        assert!(
            draft.field_errors().is_empty(),
            "{:?}",
            draft.field_errors()
        );

        draft.selection = SelectionChoice::TargetFps;
        draft.fps = "nan".to_owned();
        assert!(
            draft
                .field_errors()
                .iter()
                .any(|error| error.field == FramesField::Fps)
        );
        draft.fps = "30".to_owned();

        draft.selection = SelectionChoice::Every;
        draft.every = "0".to_owned();
        assert!(
            draft
                .field_errors()
                .iter()
                .any(|error| error.field == FramesField::Every)
        );
        draft.every = "2".to_owned();

        draft.start = "9".to_owned();
        draft.end = "3".to_owned();
        let range_fields: Vec<FramesField> = draft
            .field_errors()
            .iter()
            .map(|error| error.field)
            .collect();
        assert!(range_fields.contains(&FramesField::Start));
        assert!(range_fields.contains(&FramesField::End));

        draft.threads = ThreadChoice::Explicit;
        draft.threads_value = "0".to_owned();
        assert!(
            draft
                .field_errors()
                .iter()
                .any(|error| error.field == FramesField::Threads)
        );
    }

    #[test]
    fn format_labels_are_capitalized_and_summary_uses_mib_and_fps() {
        assert_eq!(format_label(ImageOutputFormat::Png), "PNG");
        assert_eq!(format_label(ImageOutputFormat::Jpeg), "JPEG");
        assert_eq!(format_label(ImageOutputFormat::Webp), "WebP");
        assert_eq!(format_label(ImageOutputFormat::Gif), "GIF");
        let choices = FormatChoice::all();
        assert_eq!(choices.len(), OUTPUT_FORMATS.len());
        assert_eq!(choices[0].to_string(), "PNG");
        assert_eq!(choices[2].to_string(), "WebP");
        // No lowercase extension leaks into a picker label.
        for choice in choices {
            assert_ne!(choice.to_string(), choice.format().extension());
        }

        let completion = FramesCompletion {
            frames_extracted: 4,
            width: 64,
            height: 32,
            format: ImageOutputFormat::Png,
            output_dir: PathBuf::from("/tmp/frames"),
            bytes: 1_048_576,
            elapsed_ms: 500,
            fps: 8.0,
        };
        let summary = completion.summary();
        assert!(summary.contains("PNG"));
        assert!(summary.contains("MiB"));
        assert!(summary.contains("FPS"));
        assert!(!summary.contains(" MB"));
        assert!(!summary.contains(" fps"));
    }
}
