//! Full `iced 0.14` Elm application: top action bar, sidebar rail, job table,
//! progress bar and the FX drawer. All decisions live in headless modules.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use iced::widget::{
    button, column, container, image, mouse_area, pick_list, progress_bar, row, rule, scrollable,
    space, svg, text, text_input, tooltip,
};
use iced::{ContentFit, Element, Length, Size, Subscription, Task, Theme, keyboard, window};

use fastconv_domain::{GpuBackend, ImageOutputFormat, TargetVideoCodec, VideoContainerFormat};

use crate::branding;
use crate::frames::{
    self, BackendChoice as FramesBackendChoice, CompressionChoice as FramesCompressionChoice,
    FramesCompletion, FramesDraft, SelectionChoice as FramesSelectionChoice,
};
use crate::fx_bridge;
use crate::icons;
use crate::model::{
    BackendChoice, FxDraft, FxValidationState, HardwareBadgeState, HardwareProbeReport, JobEntry,
    JobMediaKind, JobStatus, SidebarFilter, TargetFormat, WorkspaceRunError, WorkspaceTab,
    max_chars_for_width, truncate_end, truncate_middle,
};
use crate::options::{
    AudioBitDepthChoice, AudioCodecChoice, AudioOptionsDraft, AudioRateMode, ChromaChoice,
    CompressionChoice, EncodingOptions, HwDecodeChoice, OptionField, RemuxContext, ThreadChoice,
    TiffCompressionChoice, VideoAudioCodecChoice, VideoCodecChoice, VideoOptionsDraft,
    VideoRateMode, parse_audio, parse_image, parse_threads, parse_video,
    validate_backend_available, validate_remux,
};
use crate::probe_bridge;
use crate::runner::{self, GuiExecutionObserver, JobOutcome, JobRequest, ObserverProgress};
use crate::stack::{
    self, BackendChoice as StackBackendChoice, FolderScan, LoopChoice as StackLoopChoice,
    RateMode as StackRateMode, StackCompletion, StackDraft,
};
use crate::theme;

/// Editable FX field currently focused by the drawer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxField {
    Scale,
    Crop,
    Pad,
    Trim,
    Fps,
    Speed,
    Volume,
    Algorithm,
    Rotate,
    Flip,
    FpsMode,
    AudioSpeedMode,
}

/// Every message the GUI can process.
#[derive(Debug, Clone)]
pub enum Message {
    AddFiles,
    AddFolder,
    ChooseOutput,
    Start,
    Clear,
    Cancel,
    ToggleFx,
    FilesPicked(Option<Vec<PathBuf>>),
    FolderPicked(Option<PathBuf>),
    OutputPicked(Option<PathBuf>),
    FileHovered(PathBuf),
    FileDropped(PathBuf),
    HoverLeft,
    SetFilter(SidebarFilter),
    /// Row click keyed by the stable job id (plain / Ctrl / Shift semantics).
    SelectJob(u64),
    /// Right-click removal of a single job, keyed by its stable id.
    RemoveJob(u64),
    /// Remove every selected job that is not running.
    RemoveSelected,
    SetFormat(TargetFormat),
    SetBackend(BackendChoice),
    FxInput(FxField, String),
    ToggleOptions,
    ToggleHardware,
    /// Restore every Convert encoding option to its CLI default.
    ResetOptions,
    /// Restore every FX field to its CLI default.
    ResetFx,
    OptionText(OptionField, String),
    SetThreadChoice(ThreadChoice),
    SetCompression(CompressionChoice),
    ToggleLossless(bool),
    SetTiffCompression(TiffCompressionChoice),
    SetChroma(ChromaChoice),
    SetAudioCodec(AudioCodecChoice),
    SetAudioRateMode(AudioRateMode),
    SetAudioBitDepth(AudioBitDepthChoice),
    SetExtractionAudioCodec(AudioCodecChoice),
    SetExtractionAudioRateMode(AudioRateMode),
    SetExtractionAudioBitDepth(AudioBitDepthChoice),
    ExtractionAudioText(OptionField, String),
    SetVideoCodec(VideoCodecChoice),
    SetVideoAudioCodec(VideoAudioCodecChoice),
    SetVideoRateMode(VideoRateMode),
    SetHwDecode(HwDecodeChoice),
    ToggleRemux(bool),
    PickAddAudio,
    PickReplaceAudio,
    AddAudioPicked(Option<PathBuf>),
    ReplaceAudioPicked(Option<PathBuf>),
    ClearAddAudio,
    ClearReplaceAudio,
    Tick,
    /// Live keyboard-modifier state, tracked for click selection semantics.
    ModifiersChanged(keyboard::Modifiers),
    /// Delete / Backspace outside any text input removes selected rows.
    QueueDeleteSelected,
    /// The window was resized; the table refits its columns to the viewport
    /// and the drawers share the remaining height.
    WindowResized {
        width: f32,
        height: f32,
    },
    /// The cursor moved; tracks the resize anchor and drives an active drag.
    PointerMoved {
        x: f32,
    },
    /// Cursor moved over a column-resize handle.
    ColumnResizeHover {
        column: usize,
    },
    /// The cursor left a column-resize handle.
    ColumnResizeHoverEnd,
    /// A column-resize handle was pressed.
    ColumnResizeStart {
        column: usize,
    },
    /// A column-resize drag ended (left button released).
    ColumnResizeEnd,
    JobFinished {
        job_id: u64,
        outcome: JobOutcome,
    },
    PathsProbed {
        generation: u64,
        items: Vec<(PathBuf, JobMediaKind)>,
        note: Option<String>,
    },
    // Workspace rail.
    SetWorkspaceTab(WorkspaceTab),
    // Frames tab.
    FramesAddFiles,
    FramesFilesPicked(Option<Vec<PathBuf>>),
    /// Folder picker result for a bounded source-folder scan.
    FramesFolderPicked(Option<PathBuf>),
    /// Bounded source-folder scan result; `generation` invalidates it on Clear.
    FramesFolderScanned {
        generation: u64,
        path: PathBuf,
        scanned: Result<frames::SourceFolderScan, String>,
    },
    FramesPickOutput,
    FramesOutputPicked(Option<PathBuf>),
    FramesOutputText(String),
    FramesToggleSubdir(bool),
    FramesSetFormat(ImageOutputFormat),
    FramesSetCompression(FramesCompressionChoice),
    FramesSetQuality(String),
    FramesSetSelection(FramesSelectionChoice),
    FramesSetFps(String),
    FramesSetEvery(String),
    FramesSetStart(String),
    FramesSetEnd(String),
    FramesSetThreadChoice(ThreadChoice),
    FramesSetThreadsValue(String),
    FramesSetBackend(FramesBackendChoice),
    FramesAddSource(PathBuf),
    FramesRemoveSource(usize),
    FramesClearSources,
    /// Row click in the Frames table (plain / Ctrl / Shift semantics).
    FramesSelectRow(usize),
    /// Remove every selected Frames source.
    FramesRemoveSelected,
    FramesStart,
    FramesCancel,
    FramesFinished(Result<FramesCompletion, WorkspaceRunError>),
    // Stack tab.
    StackAddFiles,
    StackFilesPicked(Option<Vec<PathBuf>>),
    StackAddFolder,
    StackFolderPicked(Option<PathBuf>),
    /// Bounded folder-scan result returned from a blocking worker. `seq` lets
    /// the UI thread commit concurrent scans in the order they were requested.
    StackFolderScanned {
        generation: u64,
        seq: u64,
        path: PathBuf,
        scanned: Result<FolderScan, String>,
    },
    StackAddSource(PathBuf),
    StackTargetText(String),
    StackPickTargetFile,
    StackTargetFilePicked(Option<PathBuf>),
    StackPickTargetFolder,
    StackTargetFolderPicked(Option<PathBuf>),
    StackMoveUp(usize),
    StackMoveDown(usize),
    StackRemoveSource(usize),
    StackClearSources,
    /// Row click in the Stack table (plain / Ctrl / Shift semantics).
    StackSelectRow(usize),
    /// Remove every selected Stack frame.
    StackRemoveSelected,
    StackSetContainer(VideoContainerFormat),
    StackSetCodec(TargetVideoCodec),
    StackSetRate(StackRateMode),
    StackSetFps(String),
    StackSetQuality(String),
    StackSetBitrate(String),
    StackSetLoop(StackLoopChoice),
    StackSetLoopTimes(String),
    StackSetThreadChoice(ThreadChoice),
    StackSetThreadsValue(String),
    StackSetBackend(StackBackendChoice),
    StackStart,
    StackCancel,
    StackFinished(Result<StackCompletion, WorkspaceRunError>),
}

/// Application state. Only display/selection concerns live here.
// The booleans are independent UI toggles (drawer visibility, hover, running),
// not a state machine: collapsing them would hide which surface is open.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent drawer-visibility and interaction flags"
)]
pub struct Gui {
    jobs: Vec<JobEntry>,
    /// Stable ids of the selected rows (multi-select with plain/Ctrl/Shift).
    selected_ids: BTreeSet<u64>,
    /// Row a Shift-click extends from; `None` until the first plain/Ctrl click.
    selection_anchor: Option<u64>,
    /// Row the toolbar follows: the last row the user clicked. Selection
    /// membership lives in `selected_ids`; this is the *focused* row.
    focused_id: Option<u64>,
    /// Live keyboard modifiers for click semantics.
    modifiers: keyboard::Modifiers,
    filter: SidebarFilter,
    image_format: TargetFormat,
    audio_format: TargetFormat,
    video_format: TargetFormat,
    backend: BackendChoice,
    fx: FxDraft,
    fx_open: bool,
    fx_state: FxValidationState,
    /// Editing drafts for all per-category encoding options.
    options: EncodingOptions,
    /// Video-to-audio extraction keeps its own audio draft so changing the
    /// Audio tab target cannot invalidate an extraction job and vice versa.
    extraction_audio: AudioOptionsDraft,
    options_open: bool,
    options_state: Option<String>,
    /// Full host probe report backing the clickable hardware inspector.
    hw_report: HardwareProbeReport,
    hw_available: Option<fastconv_domain::HostHardware>,
    hw_open: bool,
    output_dir: Option<PathBuf>,
    badge: HardwareBadgeState,
    host_info: String,
    budget_info: String,
    hovered: bool,
    running: bool,
    progress: f32,
    status: String,
    /// Jobs that the last Start left queued for a retry. The warning outlives
    /// the status line, so it stays visible while the batch runs and after it
    /// finishes.
    skipped_note: Option<String>,
    /// Error or warning raised while a run is active. Progress and completion
    /// text must never hide it, so it renders on its own line and is cleared
    /// only by the next run or a successful retry of the same workspace.
    status_notice: Option<StatusNotice>,
    observer: GuiExecutionObserver,
    active_job_id: Option<u64>,
    pending_batch: VecDeque<u64>,
    /// Jobs in the running batch (Start pressed) and how many have finished.
    batch_total: usize,
    batch_completed: usize,
    /// Job-table column widths, user-resizable via the header handles.
    column_widths: [f32; COLUMN_COUNT],
    /// The header resize handle currently being dragged.
    active_resize: Option<ColumnResizeDrag>,
    /// The header resize handle under the cursor (hover highlight).
    resize_hover: Option<usize>,
    /// Latest window-space cursor position, used as the resize anchor.
    last_pointer_x: Option<f32>,
    /// Live window width, so the table can fit its columns to the viewport.
    window_width: f32,
    /// Live window height, so the drawers can share the space the workspace
    /// does not need.
    window_height: f32,
    next_id: u64,
    /// Invalidated by Clear so a probe already in flight cannot repopulate the
    /// queue after the user emptied it.
    intake_generation: u64,
    /// Workspace selected in the sidebar; drag-and-drop is routed here.
    workspace_tab: WorkspaceTab,
    frames: FramesDraft,
    frames_running: bool,
    frames_report: Option<FramesCompletion>,
    /// Feedback produced by Frames actions, independent of the Convert status.
    frames_status: String,
    /// Lock-free progress source polled by the tick timer during extraction.
    frames_observer: GuiExecutionObserver,
    frames_progress: f32,
    /// Selected Frames source indices and the Shift-click anchor.
    frames_selected: BTreeSet<usize>,
    frames_anchor: Option<usize>,
    /// Set by Cancel for interim status; the final result comes from the
    /// worker's typed outcome, never from this flag.
    frames_cancelled: bool,
    /// Start-snapshot bookkeeping so rows added during a run stay unprocessed.
    frames_run: WorkspaceRunState,
    /// Invalidates source-folder scans already in flight when the list is cleared.
    frames_folder_generation: u64,
    /// Folder scans still in flight; Start waits until they have landed.
    frames_pending_scans: usize,
    stack: StackDraft,
    stack_running: bool,
    stack_report: Option<StackCompletion>,
    /// Feedback produced by Stack actions, independent of the Convert status.
    stack_status: String,
    /// Lock-free progress source polled by the tick timer during encoding.
    stack_observer: GuiExecutionObserver,
    stack_progress: f32,
    /// Selected Stack frame indices and the Shift-click anchor.
    stack_selected: BTreeSet<usize>,
    stack_anchor: Option<usize>,
    /// Set by Cancel for interim status; the final result comes from the
    /// worker's typed outcome, never from this flag.
    stack_cancelled: bool,
    /// Start-snapshot bookkeeping so rows added during a run stay unprocessed.
    stack_run: WorkspaceRunState,
    /// Invalidates folder scans already in flight when the frame list is cleared.
    stack_folder_generation: u64,
    /// Ordering for Stack intake: `seq` is the next request number handed out,
    /// `next` the next number allowed to commit, and `pending` holds completed
    /// folder scans / file batches whose predecessors have not finished yet.
    /// Folder scans run off-thread, so without this they could land out of
    /// request order (and a late scan could take slots from an earlier one).
    stack_intake_seq: u64,
    stack_intake_next: u64,
    stack_intake_pending: BTreeMap<u64, PendingStackIntake>,
    /// Destination as picked by the user, before extension syncing. Used to
    /// detect an unexpected rewrite of the resolved output file.
    stack_picked_target: Option<PathBuf>,
}

/// A Stack intake result waiting for its turn to be committed in request order.
/// Kept private to this module; `FolderScan` is the bounded worker payload.
enum PendingStackIntake {
    Folder {
        path: PathBuf,
        scanned: Result<FolderScan, String>,
    },
    Files(Vec<PathBuf>),
}

/// What raised a mid-run notice, so a successful retry only clears the cause
/// it actually resolves (an output change never fixes a folder-scan error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoticeSource {
    /// A rejected output-folder change in Convert.
    ConvertOutput,
    /// A Frames folder-scan error.
    FramesScan,
    /// A Stack intake, drop or option error.
    StackIntake,
}

/// A mid-run error or warning plus its cause, so a successful retry only
/// clears the notice it actually resolved.
#[derive(Debug)]
struct StatusNotice {
    source: NoticeSource,
    message: String,
}

impl StatusNotice {
    fn new(source: NoticeSource, message: impl Into<String>) -> Self {
        Self {
            source,
            message: message.into(),
        }
    }
}

/// Drop the notice only when `source` is the cause that was resolved.
fn clear_status_notice(state: &mut Gui, source: NoticeSource) {
    if state
        .status_notice
        .as_ref()
        .is_some_and(|notice| notice.source == source)
    {
        state.status_notice = None;
    }
}

/// Job-table columns: `[Name, Source, Target, Format, Backend, Status]`.
const COLUMN_HEADERS: [&str; 6] = ["Name", "Source", "Target", "Format", "Backend", "Status"];

/// Number of job-table columns.
const COLUMN_COUNT: usize = COLUMN_HEADERS.len();

/// The column count as an `f32`, for pixel arithmetic. A unit test keeps it
/// in sync with [`COLUMN_COUNT`].
const COLUMN_COUNT_F32: f32 = 6.0;

/// Number of resize handles the table of `tab` shows.
///
/// Every table has one handle between adjacent columns; only Stack adds the
/// Order column, so only Stack has a handle after the Status column too.
#[must_use]
const fn resize_handle_count(tab: WorkspaceTab) -> usize {
    match tab {
        WorkspaceTab::Convert | WorkspaceTab::Frames => COLUMN_COUNT - 1,
        WorkspaceTab::Stack => COLUMN_COUNT,
    }
}

/// Default job-table column widths. They fit the default window exactly, so
/// the table never needs shrinking before the user resizes anything.
const DEFAULT_COLUMN_WIDTHS: [f32; COLUMN_COUNT] = [150.0, 160.0, 160.0, 140.0, 75.0, 115.0];

/// Hard bounds for user-resized columns.
const MIN_COLUMN_WIDTH: f32 = 48.0;
const MAX_COLUMN_WIDTH: f32 = 480.0;

/// Width of the drag handle between two column headers (and its row spacer).
const HANDLE_WIDTH: f32 = 8.0;

/// Scrollbar geometry shared by every vertical scrollable.
const SCROLLBAR_WIDTH: f32 = 8.0;
const SCROLLBAR_MARGIN: f32 = 6.0;
const SCROLLBAR_SPACING: f32 = 8.0;
/// Horizontal space a vertical scrollbar rail reserves next to the content.
const SCROLLBAR_RAIL_WIDTH: f32 = SCROLLBAR_WIDTH + 2.0 * SCROLLBAR_MARGIN + SCROLLBAR_SPACING;

/// Vertical inset around a scrolling table body: the scrollbar thumb starts
/// below the header rule instead of touching it, while the rows keep their
/// full horizontal width.
const TABLE_BODY_INSET: f32 = 6.0;

/// Width of the sidebar rail.
const SIDEBAR_WIDTH: f32 = 210.0;

/// Default and minimum window width, mirroring [`window_settings`].
const DEFAULT_WINDOW_WIDTH: f32 = 1180.0;
const MIN_WINDOW_WIDTH: f32 = 920.0;

/// Below this window width the workspace toolbars wrap their action buttons
/// onto a second row. At the minimum width the selectors and actions no longer
/// fit one row, which would clip Remove/Clear.
const COMPACT_TOOLBAR_WRAP_WIDTH: f32 = 1060.0;

/// Width of the Convert target picker. The longest Video target label is
/// `Animated AVIF` (13 chars), and audio-extraction targets add the `♪ `
/// marker, so 200px keeps every one of the 21 entries on a single unclipped
/// line with room for the dropdown handle.
const TARGET_FORMAT_PICKER_WIDTH: f32 = 200.0;

/// Default and minimum window height, mirroring [`window_settings`].
const DEFAULT_WINDOW_HEIGHT: f32 = 740.0;
const MIN_WINDOW_HEIGHT: f32 = 620.0;

/// Vertical space the window shell takes: the top bar, the outer padding and
/// the padding of the workspace row. The drawers may only use what is left.
const WINDOW_CHROME_HEIGHT: f32 = 56.0 + 8.0 + 24.0;

/// Smallest height the Convert workspace may shrink to.
///
/// The pinned header, one job row, the toolbar and the progress panel need
/// this much: the drawers must never squeeze them out of the window.
const MIN_WORKSPACE_HEIGHT: f32 = 220.0;

/// Smallest height a drawer may shrink to. A drawer scrolls, so a shorter one
/// still works.
const MIN_DRAWER_HEIGHT: f32 = 72.0;

/// Spacing between the workspace and the drawers.
const DRAWER_SPACING: f32 = 10.0;

/// Upper bound of the Options drawer.
const OPTIONS_DRAWER_MAX_HEIGHT: f32 = 240.0;

/// Upper bound of the FX drawer.
const FX_DRAWER_MAX_HEIGHT: f32 = 240.0;

/// Upper bound of the Hardware drawer.
const HARDWARE_DRAWER_MAX_HEIGHT: f32 = 190.0;

/// Fixed width of one compact field in a horizontal drawer row.
const COMPACT_FIELD_WIDTH: f32 = 168.0;

/// Compact widths of the shared Threads/Workers/Backend row. The row ends in
/// a filler, so these fields stay left-aligned instead of stretching.
const SHARED_THREADS_WIDTH: f32 = 120.0;
const SHARED_WORKERS_WIDTH: f32 = 96.0;
const SHARED_BACKEND_WIDTH: f32 = 120.0;

/// Width reserved at the end of the Stack source table for its reorder
/// controls, so the arrows never clip into the scrollbar.
const STACK_REORDER_WIDTH: f32 = 58.0;

/// Horizontal space around the job table that the columns cannot use.
///
/// Every term mirrors a layout constant of the view, so the table budget stays
/// exact: window shell padding, the main row padding, the sidebar rail and its
/// spacing, the workspace padding, the table row padding, the resize handles
/// between the columns (one fewer than the column count) and the vertical
/// scrollbar rail.
const TABLE_CHROME_WIDTH: f32 = 2.0 * 4.0
    + 2.0 * 12.0
    + SIDEBAR_WIDTH
    + 10.0
    + 2.0 * 12.0
    + 2.0 * 10.0
    + (COLUMN_COUNT_F32 - 1.0) * HANDLE_WIDTH
    + SCROLLBAR_RAIL_WIDTH;

/// Progress tick interval, fast enough for smooth intra-job movement.
const TICK_INTERVAL: Duration = Duration::from_millis(80);

/// Live column-resize drag anchored at the handle press position.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ColumnResizeDrag {
    column: usize,
    /// Cursor position of the press that started the drag, in the same window
    /// coordinate space as the cursor-moved subscription.
    start_x: Option<f32>,
    start_width: f32,
    /// Whether the window shrinks the table below the requested widths. The
    /// first movement of such a drag republishes the fitted widths as the
    /// stored ones, so the drag tracks the cursor one-to-one instead of
    /// shrinking the column twice against a stale total.
    rebase_on_move: bool,
}

/// Clamp a user-resized column width into the hard bounds. A non-finite width
/// falls back to the column default instead of poisoning the layout.
#[must_use]
fn clamp_column_width(column: usize, width: f32) -> f32 {
    if !width.is_finite() {
        return DEFAULT_COLUMN_WIDTHS[column % DEFAULT_COLUMN_WIDTHS.len()];
    }
    width.clamp(MIN_COLUMN_WIDTH, MAX_COLUMN_WIDTH)
}

/// Whether a workspace toolbar must wrap its action buttons onto a second row.
#[must_use]
fn toolbar_wraps(window_width: f32) -> bool {
    window_width < COMPACT_TOOLBAR_WRAP_WIDTH
}

/// Pixel width the six columns may occupy in a window of `window_width`.
///
/// The budget never drops below the sum of the per-column minimums, so the
/// table can only overflow in a window smaller than the supported minimum.
#[must_use]
fn table_column_budget(window_width: f32) -> f32 {
    let minimum = COLUMN_COUNT_F32 * MIN_COLUMN_WIDTH;
    if !window_width.is_finite() {
        return DEFAULT_WINDOW_WIDTH - TABLE_CHROME_WIDTH;
    }
    (window_width - TABLE_CHROME_WIDTH).max(minimum)
}

/// Pixel width the six source-table columns may use in `tab`'s workspace.
///
/// The Stack table reserves a fixed column for its reorder controls plus the
/// sixth resize handle after the Status column, so its columns get that much
/// less; Convert and Frames use the full budget.
#[must_use]
fn workspace_column_budget(tab: WorkspaceTab, window_width: f32) -> f32 {
    let budget = table_column_budget(window_width);
    match tab {
        WorkspaceTab::Convert | WorkspaceTab::Frames => budget,
        WorkspaceTab::Stack => {
            (budget - (STACK_REORDER_WIDTH + HANDLE_WIDTH)).max(COLUMN_COUNT_F32 * MIN_COLUMN_WIDTH)
        }
    }
}

/// Fit the requested column widths into the space the table actually has.
///
/// Columns shrink proportionally so that no column can become unreachable in a
/// narrow window; a column never shrinks below [`MIN_COLUMN_WIDTH`], and the
/// room that frees up is shared by the remaining columns.
#[must_use]
fn fit_column_widths(requested: &[f32; COLUMN_COUNT], budget: f32) -> [f32; COLUMN_COUNT] {
    let total: f32 = requested.iter().sum();
    if !budget.is_finite() || total <= budget {
        return *requested;
    }
    let scale = (budget / total).clamp(0.0, 1.0);
    let mut widths = *requested;
    for width in &mut widths {
        *width = (*width * scale).max(MIN_COLUMN_WIDTH);
    }
    // The minimum clamp can push the total above the budget again; take the
    // remaining excess from the columns that are still above the minimum.
    for _ in 0..COLUMN_COUNT {
        let sum: f32 = widths.iter().sum();
        if sum <= budget {
            break;
        }
        let shrinkable: f32 = widths
            .iter()
            .map(|width| (width - MIN_COLUMN_WIDTH).max(0.0))
            .sum();
        if shrinkable <= 0.0 {
            break;
        }
        let factor = ((sum - budget) / shrinkable).clamp(0.0, 1.0);
        for width in &mut widths {
            *width -= (*width - MIN_COLUMN_WIDTH).max(0.0) * factor;
        }
    }
    widths
}

/// Make room for a column the user just widened.
///
/// The table fits its columns to the window again, which would shrink the
/// dragged column a second time and leave the handle stuck. Taking the excess
/// out of the columns *after* the dragged one instead keeps every preceding
/// column fixed, so the handle stays under the cursor. When the later columns
/// reach their minimum the dragged column itself is clamped: it may only grow
/// by the room that actually exists. A table already inside its budget is left
/// untouched.
#[must_use]
fn fit_after_drag(widths: &[f32; COLUMN_COUNT], column: usize, budget: f32) -> [f32; COLUMN_COUNT] {
    let mut widths = *widths;
    // Leave half a pixel of headroom: the sum is reached by float subtractions
    // and must never round back above the budget (which would refit).
    let target = (budget - 0.5).max(0.0);
    let total: f32 = widths.iter().sum();
    if total <= target {
        return widths;
    }
    let excess = total - target;
    let shrinkable: f32 = widths
        .iter()
        .enumerate()
        .filter(|(index, _)| *index > column)
        .map(|(_, width)| (width - MIN_COLUMN_WIDTH).max(0.0))
        .sum();
    if shrinkable <= 0.0 {
        widths[column] = (widths[column] - excess).max(MIN_COLUMN_WIDTH);
        return widths;
    }
    let factor = (excess / shrinkable).clamp(0.0, 1.0);
    for (index, width) in widths.iter_mut().enumerate() {
        if index > column {
            *width -= (*width - MIN_COLUMN_WIDTH).max(0.0) * factor;
        }
    }
    // The later columns may not have covered the whole excess (they stop at
    // their minimum), and float subtraction leaves a tiny residual. Keep the
    // dragged column exact whenever the later columns can absorb the rest:
    // only a real clamp may move the handle the user is dragging.
    let total: f32 = widths.iter().sum();
    let leftover = total - target;
    if leftover > 1e-3 {
        let redistributable: f32 = widths
            .iter()
            .enumerate()
            .filter(|(index, _)| *index > column)
            .map(|(_, width)| (width - MIN_COLUMN_WIDTH).max(0.0))
            .sum();
        if redistributable >= leftover {
            for (index, width) in widths.iter_mut().enumerate() {
                if index > column {
                    let share = (*width - MIN_COLUMN_WIDTH).max(0.0) / redistributable;
                    *width -= leftover * share;
                }
            }
        } else {
            widths[column] = (widths[column] - leftover).max(MIN_COLUMN_WIDTH);
        }
    }
    widths
}

/// Height one open drawer may use when `drawer_count` drawers are open.
///
/// The drawers share the height the Convert workspace does not need, so the
/// pinned header and the first job row stay visible even when every drawer is
/// open in the smallest window.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "the drawer count is a handful of widgets, far below the f32 mantissa"
)]
fn drawer_height_budget(window_height: f32, drawer_count: usize) -> f32 {
    if drawer_count == 0 {
        return 0.0;
    }
    let count = drawer_count as f32;
    let available = window_height - WINDOW_CHROME_HEIGHT - MIN_WORKSPACE_HEIGHT;
    // One gap per drawer: the workspace is followed by one gap per drawer.
    let spacing = DRAWER_SPACING * count;
    ((available - spacing) / count).max(MIN_DRAWER_HEIGHT)
}

/// Overall batch progress: finished jobs plus the live fraction of the active
/// job, over the total. NaN/±∞ inputs collapse to a clamped, finite result so
/// the bar can never jump or freeze on bad observer data.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "progress display only; job counts stay far below f32 precision"
)]
pub fn batch_progress_fraction(
    batch_completed: usize,
    batch_total: usize,
    current_job_fraction: f32,
) -> f32 {
    let current = if current_job_fraction.is_finite() {
        current_job_fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fraction = ((batch_completed as f32) + current) / (batch_total.max(1) as f32);
    if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Label for a running job whose total unit count is not known yet: the
/// pipeline has processed `units` units but cannot predict the total, so the
/// frozen "Running 0%" would be a lie.
#[must_use]
pub fn processing_label(observer: &GuiExecutionObserver) -> Option<String> {
    if observer.is_cancelled() {
        return None;
    }
    match observer.progress() {
        ObserverProgress::Indeterminate { units } if units > 0 => {
            Some(format!("Processing ({units})..."))
        }
        ObserverProgress::Starting
        | ObserverProgress::Determinate { .. }
        | ObserverProgress::Indeterminate { .. } => None,
    }
}

/// Backends this Linux GUI can actually use for video encoding. A probe
/// result only reports what the host exposes, not what this binary implements:
/// `VideoEncodeMode::resolve` supports CPU and NVENC here (`MediaCodec` is an
/// Android-only build), so offering QSV/VAAPI/AMF/... would promise a pipeline
/// the planner rejects.
#[must_use]
fn supported_backend_choices() -> &'static [BackendChoice] {
    const CPU_ONLY: [BackendChoice; 2] = [BackendChoice::Auto, BackendChoice::Cpu];
    const WITH_NVENC: [BackendChoice; 3] = [
        BackendChoice::Auto,
        BackendChoice::Cpu,
        BackendChoice::Nvenc,
    ];
    if fastconv_pipeline::nvenc_compiled_in() {
        &WITH_NVENC
    } else {
        &CPU_ONLY
    }
}

#[must_use]
fn backend_supported(choice: BackendChoice) -> bool {
    matches!(choice, BackendChoice::Auto | BackendChoice::Cpu)
        || (choice == BackendChoice::Nvenc && fastconv_pipeline::nvenc_compiled_in())
}

/// Mirror the runner's media/codec backend legality checks at preflight so a
/// job is not reserved before the pipeline rejects its explicit GPU choice.
/// `Auto`/CPU are always legal; explicit GPU is video-transcode only.
#[must_use]
fn backend_media_error(
    job: &JobEntry,
    video: &VideoOptionsDraft,
    resolved: Option<TargetVideoCodec>,
) -> Option<String> {
    let gpu = job.backend.to_gpu_backend()?;
    if job.kind != JobMediaKind::Video || job.format.audio().is_some() {
        return Some(format!(
            "{} encodes video only; choose CPU for this job",
            job.backend.label()
        ));
    }
    if video.remux || video.vcodec == VideoCodecChoice::Copy {
        return Some("stream copy cannot use a GPU encoder".to_owned());
    }
    let container = job.format.video()?;
    if container.is_animation() || video.vcodec == VideoCodecChoice::Mjpeg {
        return Some(format!("{gpu} has no hardware encoder for this codec"));
    }
    if gpu == GpuBackend::Nvenc
        && let Some(codec) = resolved
        && !matches!(codec, TargetVideoCodec::H264 | TargetVideoCodec::Hevc)
    {
        // Mirrors validate_nvenc_request: NVENC has no VP9/AV1 encoder and a
        // silent CPU fallback is forbidden.
        return Some(format!("NVENC does not support the {codec} codec"));
    }
    None
}

/// Transcode-only video fields that conflict with stream-copy (Remux) mode.
fn has_remux_transcode_flags(draft: &VideoOptionsDraft) -> bool {
    draft.vcodec != VideoCodecChoice::Auto
        || draft.acodec != VideoAudioCodecChoice::Auto
        || draft.rate != VideoRateMode::Default
        || !draft.abitrate.trim().is_empty()
        || !draft.asample_rate.trim().is_empty()
        || !draft.achannels.trim().is_empty()
        || draft.add_audio.is_some()
        || draft.replace_audio.is_some()
        || draft.hwdecode.is_forced()
}

/// Audio-in-video fields that only apply when the audio track is re-encoded.
fn clear_audio_in_video_fields(draft: &mut VideoOptionsDraft) {
    draft.abitrate.clear();
    draft.asample_rate.clear();
    draft.achannels.clear();
    draft.add_audio = None;
    draft.replace_audio = None;
}

impl Gui {
    /// Boot state: probe the host once and derive the honest badge.
    #[must_use]
    pub fn new() -> Self {
        let hardware = fastconv_probe::detect_host_hardware().ok();
        let compiled = fastconv_pipeline::nvenc_compiled_in();
        let badge = hardware.as_ref().map_or_else(
            || {
                // A failed probe can never confirm NVENC: a compiled-in build
                // shows the red mismatch, a compiled-out build hides the badge.
                if compiled {
                    HardwareBadgeState::CompiledWithoutHardware {
                        reason: "hardware probe unavailable".to_owned(),
                    }
                } else {
                    HardwareBadgeState::Unavailable
                }
            },
            |hw| probe_bridge::derive_badge_state(hw, compiled),
        );
        let host_info = hardware.as_ref().map_or_else(
            || "hardware probe unavailable".to_owned(),
            probe_bridge::host_summary,
        );
        let hw_report = hardware.as_ref().map_or_else(
            || HardwareProbeReport::failed("hardware probe unavailable", compiled),
            |hw| HardwareProbeReport::from_hardware(hw, compiled),
        );
        Self {
            jobs: Vec::new(),
            selected_ids: BTreeSet::new(),
            selection_anchor: None,
            focused_id: None,
            modifiers: keyboard::Modifiers::default(),
            filter: SidebarFilter::All,
            image_format: TargetFormat::Webp,
            audio_format: TargetFormat::Flac,
            video_format: TargetFormat::Mkv,
            backend: BackendChoice::Auto,
            fx: FxDraft::default(),
            fx_open: false,
            fx_state: FxValidationState::Idle,
            options: EncodingOptions::default(),
            extraction_audio: AudioOptionsDraft::default(),
            options_open: false,
            options_state: None,
            hw_report,
            hw_available: hardware,
            hw_open: false,
            output_dir: None,
            badge,
            host_info,
            budget_info: runner::budget_readout(),
            hovered: false,
            running: false,
            progress: 0.0,
            // The status bar derives the idle text from live state; an empty
            // string means "nothing to report, show the counts".
            status: String::new(),
            skipped_note: None,
            status_notice: None,
            observer: GuiExecutionObserver::new(),
            active_job_id: None,
            pending_batch: VecDeque::new(),
            batch_total: 0,
            batch_completed: 0,
            column_widths: DEFAULT_COLUMN_WIDTHS,
            active_resize: None,
            resize_hover: None,
            last_pointer_x: None,
            window_width: DEFAULT_WINDOW_WIDTH,
            window_height: DEFAULT_WINDOW_HEIGHT,
            next_id: 1,
            intake_generation: 0,
            workspace_tab: WorkspaceTab::Convert,
            frames: FramesDraft::default(),
            frames_running: false,
            frames_report: None,
            frames_status: String::new(),
            frames_observer: GuiExecutionObserver::new(),
            frames_progress: 0.0,
            frames_selected: BTreeSet::new(),
            frames_anchor: None,
            frames_cancelled: false,
            frames_run: WorkspaceRunState::default(),
            frames_folder_generation: 0,
            frames_pending_scans: 0,
            stack: StackDraft::default(),
            stack_running: false,
            stack_report: None,
            stack_status: String::new(),
            stack_observer: GuiExecutionObserver::new(),
            stack_progress: 0.0,
            stack_selected: BTreeSet::new(),
            stack_anchor: None,
            stack_cancelled: false,
            stack_run: WorkspaceRunState::default(),
            stack_folder_generation: 0,
            stack_intake_seq: 0,
            stack_intake_next: 0,
            stack_intake_pending: BTreeMap::new(),
            stack_picked_target: None,
        }
    }

    fn refresh_fx(&mut self) {
        self.fx_state = fx_bridge::validate_draft(&self.fx);
    }

    /// Re-validate every option draft for the active category. The indicator
    /// is live: malformed numbers and unsupported combinations show at once.
    fn refresh_options(&mut self) {
        let mut errors = Vec::new();
        // A backend the planner cannot honour must never survive in the drawer,
        // even if it arrived from a message outside the picker.
        if !backend_supported(self.options.shared.backend) {
            self.options.shared.backend = BackendChoice::Auto;
        }
        if !backend_supported(self.backend) {
            self.backend = BackendChoice::Auto;
        }
        if let Err(err) = parse_threads(
            self.options.shared.threads,
            &self.options.shared.threads_value,
        ) {
            errors.push(err);
        }
        let scope = self.active_format_scope();
        if scope == JobMediaKind::Image
            && let Some(format) = self.image_format.image()
            && let Err(err) = parse_image(format, &self.options.image)
        {
            errors.push(err);
        }
        // Exactly one audio draft belongs to each scope: standalone Audio uses
        // `options.audio`, video extraction uses `extraction_audio`. Validating
        // the standalone draft against an extraction target reports an error
        // that has nothing to do with the visible controls.
        if scope == JobMediaKind::Audio
            && let Some(format) = self.audio_format.audio()
            && let Err(err) = parse_audio(format, &self.options.audio)
        {
            errors.push(err);
        }
        if scope == JobMediaKind::Video
            && self.video_format.audio().is_some()
            && let Some(format) = self.video_format.audio()
            && let Err(err) = parse_audio(format, &self.extraction_audio)
        {
            errors.push(err);
        }
        if scope == JobMediaKind::Video
            && let Some(container) = self.video_format.video()
            && self.video_format.audio().is_none()
            && let Err(err) = parse_video(container, &self.options.video)
        {
            errors.push(err);
        }
        if scope == JobMediaKind::Video
            && self.options.video.remux
            && let Some(container) = self.video_format.video()
        {
            let context = RemuxContext {
                // Compare with an empty parse so whitespace-only FX fields do
                // not count as an active filter stage.
                has_fx: !fx_bridge::parse_draft(&self.fx)
                    .is_ok_and(|parsed| parsed == fx_bridge::ParsedFx::default()),
                video_to_audio: self.video_format.audio().is_some(),
                explicit_gpu_backend: self.options.shared.backend.is_explicit_gpu(),
                transcode_flags: has_remux_transcode_flags(&self.options.video),
            };
            if let Err(err) = validate_remux(container, &context) {
                errors.push(err);
            }
        }
        if let Err(err) = validate_backend_available(
            self.options.shared.backend,
            fastconv_pipeline::nvenc_compiled_in(),
            self.hw_available.as_ref(),
        ) {
            errors.push(err);
        }
        self.options_state = (!errors.is_empty()).then(|| errors.join(" · "));
    }

    fn format_for_kind(&self, kind: JobMediaKind) -> TargetFormat {
        match kind {
            JobMediaKind::Image => self.image_format,
            JobMediaKind::Audio => self.audio_format,
            JobMediaKind::Video => self.video_format,
        }
    }

    fn set_format_for_kind(&mut self, kind: JobMediaKind, format: TargetFormat) {
        match kind {
            JobMediaKind::Image => self.image_format = format,
            JobMediaKind::Audio => self.audio_format = format,
            JobMediaKind::Video => self.video_format = format,
        }
    }

    /// Whether the active Convert target extracts audio from a video source.
    ///
    /// Strictly gated: the notice only applies on the Convert tab, while the
    /// toolbar scopes to video, and only when the video target is an audio
    /// format that drops the video track.
    #[must_use]
    pub fn is_video_audio_extraction_active(&self) -> bool {
        self.workspace_tab == WorkspaceTab::Convert
            && self.active_format_scope() == JobMediaKind::Video
            && self
                .format_for_kind(JobMediaKind::Video)
                .is_audio_extraction(JobMediaKind::Video)
    }

    /// Explanation shown under the toolbar when the video track is dropped.
    #[must_use]
    pub fn audio_extraction_notice(&self) -> Option<String> {
        self.is_video_audio_extraction_active().then(|| {
            format!(
                "{}: audio will be extracted from the video and the video track will be dropped.",
                self.format_for_kind(JobMediaKind::Video).label()
            )
        })
    }

    /// Category whose format list and preference are active in the toolbar.
    ///
    /// With a multi-row selection the *focused* row wins: it is the row the
    /// user last clicked, not merely the lowest id in the selection.
    #[must_use]
    pub fn active_format_scope(&self) -> JobMediaKind {
        match self.filter {
            SidebarFilter::Image => JobMediaKind::Image,
            SidebarFilter::Audio => JobMediaKind::Audio,
            SidebarFilter::Video => JobMediaKind::Video,
            SidebarFilter::All => {
                let Some(first) = self.jobs.first() else {
                    return JobMediaKind::Image;
                };
                if self.jobs.iter().all(|job| job.kind == first.kind) {
                    return first.kind;
                }
                self.focused_id
                    .or_else(|| self.selected_ids.iter().next().copied())
                    .and_then(|id| self.jobs.iter().find(|job| job.id == id))
                    .map_or(first.kind, |job| job.kind)
            }
        }
    }

    /// Valid outputs for the currently active tab / queue category.
    #[must_use]
    pub fn available_formats(&self) -> &'static [TargetFormat] {
        TargetFormat::for_source_kind(self.active_format_scope())
    }

    /// Clear label for the tab-aware target picker.
    #[must_use]
    pub fn format_picker_label(&self) -> &'static str {
        match self.active_format_scope() {
            JobMediaKind::Image => "Image target",
            JobMediaKind::Audio => "Audio target",
            JobMediaKind::Video => "Video target",
        }
    }

    /// Probe paths off the UI thread. Only the bounded result crosses back.
    fn queue_paths_task(&mut self, paths: Vec<PathBuf>) -> Task<Message> {
        let capacity = probe_bridge::MAX_QUEUED_JOBS.saturating_sub(self.jobs.len());
        if capacity == 0 {
            self.status = format!("Queue capped at {} jobs", probe_bridge::MAX_QUEUED_JOBS);
            return Task::none();
        }
        let generation = self.intake_generation;
        Task::perform(
            async move {
                match tokio::task::spawn_blocking(move || probe_paths(&paths, capacity)).await {
                    Ok((items, note)) => (generation, items, note),
                    Err(err) => (
                        generation,
                        Vec::new(),
                        Some(format!("path probe task failed: {err}")),
                    ),
                }
            },
            |(generation, items, note)| Message::PathsProbed {
                generation,
                items,
                note,
            },
        )
    }

    /// Rows Start will actually launch: filtered queued jobs, or (when none
    /// are queued) the selected restartable row.
    #[must_use]
    fn launch_candidates(&self) -> VecDeque<u64> {
        let mut batch: VecDeque<u64> = self
            .jobs
            .iter()
            .filter(|job| self.filter.matches(job.kind) && job.status == JobStatus::Queued)
            .map(|job| job.id)
            .collect();
        if batch.is_empty() {
            batch = self
                .jobs
                .iter()
                .filter(|job| job.status == JobStatus::Queued)
                .map(|job| job.id)
                .collect();
        }
        if batch.is_empty() {
            // A retry must act on a row the user can still see as selected and
            // whose own options are valid: a focused row that fails validation
            // must not disable Start while another selected row is launchable.
            // The focused row keeps priority, then the remaining selected rows
            // in table order.
            let mut retry: Vec<u64> = Vec::with_capacity(self.selected_ids.len());
            if let Some(focused) = self.focused_id.filter(|id| self.selected_ids.contains(id)) {
                retry.push(focused);
            }
            retry.extend(
                self.selected_ids
                    .iter()
                    .copied()
                    .filter(|id| Some(*id) != self.focused_id),
            );
            if let Some(job_id) = retry.into_iter().find(|id| {
                self.restartable_job(*id).is_some()
                    && self
                        .launch_validation_error(&VecDeque::from([*id]))
                        .is_none()
            }) {
                batch.push_back(job_id);
            }
        }
        batch
    }

    /// The job with this id when it may be started again right now: it must be
    /// visible in the table and not running.
    fn restartable_job(&self, id: u64) -> Option<&JobEntry> {
        self.jobs
            .iter()
            .find(|job| job.id == id)
            .filter(|job| job.status != JobStatus::Running)
            .filter(|job| self.filter.matches(job.kind))
    }

    /// Validate the candidate rows themselves, not the live toolbar. A
    /// finished row keeps its own format/backend after the toolbar changes, so
    /// toolbar-scoped errors must not disable a legal retry (and vice versa).
    #[must_use]
    fn launch_validation_error(&self, candidates: &VecDeque<u64>) -> Option<String> {
        let mut errors = Vec::new();
        if let Err(err) = parse_threads(
            self.options.shared.threads,
            &self.options.shared.threads_value,
        ) {
            errors.push(err);
        }
        let compiled = fastconv_pipeline::nvenc_compiled_in();
        for id in candidates {
            let Some(job) = self.jobs.iter().find(|job| job.id == *id) else {
                continue;
            };
            let mut resolved = None;
            match job.kind {
                JobMediaKind::Image => {
                    if let Some(format) = job.format.image()
                        && let Err(err) = parse_image(format, &self.options.image)
                    {
                        errors.push(err);
                    }
                }
                JobMediaKind::Audio => {
                    if let Some(format) = job.format.audio()
                        && let Err(err) = parse_audio(format, &self.options.audio)
                    {
                        errors.push(err);
                    }
                }
                JobMediaKind::Video => {
                    if job.format.audio().is_some() {
                        if let Some(format) = job.format.audio()
                            && let Err(err) = parse_audio(format, &self.extraction_audio)
                        {
                            errors.push(err);
                        }
                    } else if let Some(container) = job.format.video() {
                        match parse_video(container, &self.options.video) {
                            Ok(prepared) => {
                                resolved = runner::resolved_video_codec(job.format, &prepared);
                            }
                            Err(err) => errors.push(err),
                        }
                        if self.options.video.remux {
                            let context = RemuxContext {
                                has_fx: !fx_bridge::parse_draft(&self.fx)
                                    .is_ok_and(|parsed| parsed == fx_bridge::ParsedFx::default()),
                                video_to_audio: false,
                                explicit_gpu_backend: job.backend.is_explicit_gpu(),
                                transcode_flags: has_remux_transcode_flags(&self.options.video),
                            };
                            if let Err(err) = validate_remux(container, &context) {
                                errors.push(err);
                            }
                        }
                    }
                }
            }
            if let Some(err) = backend_media_error(job, &self.options.video, resolved) {
                errors.push(err);
            }
            if let Err(err) =
                validate_backend_available(job.backend, compiled, self.hw_available.as_ref())
            {
                errors.push(err);
            }
        }
        (!errors.is_empty()).then(|| errors.join(" · "))
    }

    /// Candidates whose own options are valid. One incompatible row must not
    /// veto an otherwise launchable batch: it stays queued for a later retry.
    #[must_use]
    fn launchable_candidates(&self) -> VecDeque<u64> {
        self.launch_candidates()
            .into_iter()
            .filter(|id| {
                self.launch_validation_error(&VecDeque::from([*id]))
                    .is_none()
            })
            .collect()
    }

    fn start(&mut self) -> Task<Message> {
        if self.running {
            "A job is already running".clone_into(&mut self.status);
            return Task::none();
        }
        if let FxValidationState::Invalid { field, message } = &self.fx_state {
            self.status = format!("Invalid FX ({field}): {message}");
            return Task::none();
        }
        // The retry warning belongs to the batch that is about to run.
        self.skipped_note = None;
        let candidates = self.launch_candidates();
        let batch = self.launchable_candidates();
        let skipped = candidates.len().saturating_sub(batch.len());
        if batch.is_empty() {
            if let Some(errors) = self.launch_validation_error(&candidates) {
                self.status = format!("Invalid encoding options: {errors}");
            } else {
                "Add or select a job to start".clone_into(&mut self.status);
            }
            return Task::none();
        }

        // A new run starts a fresh notice lifecycle.
        self.status_notice = None;
        self.batch_total = batch.len();
        self.batch_completed = 0;
        self.progress = 0.0;
        self.pending_batch = batch;
        let Some(job_id) = self.pending_batch.pop_front() else {
            "Add or select a job to start".clone_into(&mut self.status);
            return Task::none();
        };
        let task = self.launch_job(job_id);
        // The warning lives in `skipped_note` only: the status line belongs to
        // `launch_job`, which also reports a synchronous validation failure.
        // Duplicating the warning in both places would show it twice.
        if skipped > 0 && self.running {
            self.skipped_note = Some(format!(
                "{skipped} incompatible job(s) left queued for a retry"
            ));
        }
        task
    }

    /// Options for one job. Extraction carries its own audio draft so the
    /// standalone Audio tab settings stay independent.
    #[must_use]
    fn options_for(&self, kind: JobMediaKind, format: TargetFormat) -> EncodingOptions {
        let mut options = self.options.clone();
        if kind == JobMediaKind::Video && format.audio().is_some() {
            options.audio = self.extraction_audio.clone();
            // The toolbar may have switched to a remux-capable container while
            // this extraction row was running; its flag cannot apply here.
            options.video.remux = false;
        }
        options
    }

    /// Start one job with a brand-new observer, never a reused cancelled one.
    fn launch_job(&mut self, job_id: u64) -> Task<Message> {
        let Some(index) = self.jobs.iter().position(|job| job.id == job_id) else {
            // A pending job was removed while this batch was running. Let the
            // batch driver skip it and keep the queue moving.
            return finish_job(
                self,
                job_id,
                JobOutcome::Failed("job was removed before it could start".to_owned()),
            );
        };
        let (source, target, kind, backend, status, format) = {
            let job = &self.jobs[index];
            (
                job.source.clone(),
                job.target.clone(),
                job.kind,
                job.backend,
                job.status.clone(),
                job.format,
            )
        };
        if let Err(err) = format.validate_for_source_path(kind, &source) {
            if let Some(job) = self.jobs.get_mut(index) {
                job.status = JobStatus::Failed(err.clone());
            }
            self.status = format!("Failed: {err}");
            self.running = false;
            self.active_job_id = None;
            self.progress = 0.0;
            self.batch_total = 0;
            self.batch_completed = 0;
            self.pending_batch.clear();
            return Task::none();
        }
        // A finished row is a retry: retarget against the current format and
        // output folder. A queued job keeps its target but rejects a stale
        // extension.
        let extension_matches =
            target.extension().and_then(|ext| ext.to_str()) == Some(format.extension());
        let target = if !status.is_finished() && extension_matches {
            target
        } else {
            let output_dir = self.output_dir.clone();
            match unique_output_target(
                &self.jobs,
                Some(index),
                &source,
                output_dir.as_deref(),
                format.extension(),
            ) {
                Ok(target) => target,
                Err(err) => {
                    return finish_job(
                        self,
                        job_id,
                        JobOutcome::Failed(format!("target retarget failed: {err}")),
                    );
                }
            }
        };
        if let Err(err) = reserve_destination(&target) {
            let reason = format!("destination is no longer free: {err}");
            return finish_job(self, job_id, JobOutcome::Failed(reason));
        }
        let options = self.options_for(kind, format);
        let request = JobRequest {
            source: source.clone(),
            target: target.clone(),
            kind,
            backend,
            format,
            fx: self.fx.clone(),
            options,
        };
        self.observer = GuiExecutionObserver::new();
        let observer = self.observer.clone();
        self.active_job_id = Some(job_id);
        self.running = true;
        // `progress` is never reset here: it advances smoothly across the whole
        // batch (`batch_progress_fraction`), so queued jobs never flicker to 0%.
        if let Some(job) = self.jobs.iter_mut().find(|job| job.id == job_id) {
            job.target = target;
            job.status = JobStatus::Running;
            job.progress = 0;
        }
        "Converting…".clone_into(&mut self.status);
        Task::perform(
            async move {
                let target = request.target.clone();
                let cleanup_target = target.clone();
                let work = move || {
                    let outcome = runner::classify_result(runner::execute_job(&request, &observer));
                    if matches!(outcome, JobOutcome::Failed(_) | JobOutcome::Cancelled) {
                        release_empty_reservation(&target);
                    }
                    outcome
                };
                match tokio::task::spawn_blocking(work).await {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        release_empty_reservation(&cleanup_target);
                        JobOutcome::Failed(format!("conversion task failed: {err}"))
                    }
                }
            },
            move |outcome| Message::JobFinished { job_id, outcome },
        )
    }

    fn cancel(&mut self) {
        if self.running {
            self.observer.cancel();
            self.pending_batch.clear();
            "Cancellation requested".clone_into(&mut self.status);
        }
    }

    fn visible_jobs(&self) -> Vec<(usize, &JobEntry)> {
        self.jobs
            .iter()
            .enumerate()
            .filter(|(_, job)| self.filter.matches(job.kind))
            .collect()
    }

    /// Whether the Start action can do meaningful work right now.
    ///
    /// False while a batch runs, while the FX draft is invalid, or when a
    /// candidate job's own options are invalid. Toolbar-only errors do not
    /// block a legal retry of a finished row with its saved backend.
    #[must_use]
    pub fn can_start(&self) -> bool {
        if self.running || matches!(self.fx_state, FxValidationState::Invalid { .. }) {
            return false;
        }
        let has_queued = self.jobs.iter().any(|job| job.status == JobStatus::Queued);
        let selected_restartable = self.selected_ids.iter().any(|id| {
            self.jobs
                .iter()
                .find(|job| job.id == *id)
                .is_some_and(|job| job.status != JobStatus::Running)
        });
        (has_queued || selected_restartable) && !self.launchable_candidates().is_empty()
    }

    /// Selected jobs that may be removed right now (nothing running among them).
    fn removable_selected_count(&self) -> usize {
        self.visible_selected_ids()
            .into_iter()
            .filter(|id| {
                self.jobs
                    .iter()
                    .find(|job| job.id == *id)
                    .is_some_and(|job| job.status != JobStatus::Running)
            })
            .count()
    }

    /// Selected ids the active filter keeps visible.
    ///
    /// The table only shows the filtered rows, so the selection follows the
    /// filter: a Remove or Delete can never act on a row the user cannot see.
    fn visible_selected_ids(&self) -> Vec<u64> {
        self.selected_ids
            .iter()
            .copied()
            .filter(|id| self.job_visible(*id))
            .collect()
    }

    /// Whether the active filter keeps this job visible in the table.
    fn job_visible(&self, id: u64) -> bool {
        self.jobs
            .iter()
            .find(|job| job.id == id)
            .is_some_and(|job| self.filter.matches(job.kind))
    }
}

impl Default for Gui {
    fn default() -> Self {
        Self::new()
    }
}

/// Atomically claim the chosen destination at Start.
///
/// Queue-time collision checks cannot reserve a path: another process may
/// create a file there while the job waits. Creating the destination with
/// `create_new` closes that window — the pipeline will replace *our* empty
/// reservation, never a file that appeared later.
fn reserve_destination(path: &Path) -> Result<(), std::io::Error> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    options.open(path).map(|_| ())
}

/// Drop a reservation left behind by a failed or cancelled job.
///
/// Best effort: a cleanup failure must not mask the conversion's own error.
/// A published (non-empty) output is never removed.
fn release_empty_reservation(path: &Path) {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.is_file()
        && meta.len() == 0
    {
        // Best effort: a cleanup failure must not mask the conversion's own error.
        let _cleanup = std::fs::remove_file(path);
    }
}

/// Bounded path expansion + media probing, run only on a blocking worker.
fn probe_paths(
    paths: &[PathBuf],
    capacity: usize,
) -> (Vec<(PathBuf, JobMediaKind)>, Option<String>) {
    // Expansion probes each file exactly once and returns the media kind with
    // it; probing again here would double the I/O for every accepted path.
    let accepted = match probe_bridge::expand_and_probe_paths(paths) {
        Ok(accepted) => accepted,
        Err(err) => return (Vec::new(), Some(err.to_string())),
    };
    let mut items = Vec::with_capacity(accepted.len().min(capacity));
    let mut note = None;
    for (source, kind) in accepted {
        if items.len() >= capacity {
            note = Some(format!(
                "Queue capped at {} jobs",
                probe_bridge::MAX_QUEUED_JOBS
            ));
            break;
        }
        items.push((source, kind));
    }
    (items, note)
}

/// Choose an output target that collides with neither an existing file nor a
/// target already shown in the queue. `choose_output_path` handles the
/// filesystem; this adds uniqueness within the not-yet-written batch.
fn unique_output_target(
    jobs: &[JobEntry],
    skip: Option<usize>,
    source: &Path,
    output_dir: Option<&Path>,
    extension: &str,
) -> Result<PathBuf, probe_bridge::InputError> {
    let base = probe_bridge::choose_output_path(source, output_dir, extension)?;
    let collides = |candidate: &PathBuf| {
        jobs.iter()
            .enumerate()
            .any(|(index, job)| skip != Some(index) && job.target == *candidate)
    };
    if !collides(&base) {
        return Ok(base);
    }
    let stem = source
        .file_stem()
        .ok_or_else(|| {
            probe_bridge::io_probe_error(
                source,
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "source has no file stem"),
            )
        })?
        .to_string_lossy()
        .into_owned();
    let parent = output_dir.map_or_else(
        || {
            source
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        },
        Path::to_path_buf,
    );
    for attempt in 1..=64_u32 {
        let candidate = parent.join(format!("{stem}-{attempt}.{extension}"));
        probe_bridge::validate_source_target(source, &candidate)?;
        if std::fs::symlink_metadata(&candidate).is_err() && !collides(&candidate) {
            return Ok(candidate);
        }
    }
    Err(probe_bridge::InputError::CollisionExhausted(base))
}

/// Plan fresh targets for every job that can be started again.
///
/// Finished rows are included because selecting one retries it: its target
/// extension must match the format `launch_job` will send, regardless of the
/// job's media kind. The running row is never touched. Planning happens on a
/// working copy so a failed retarget leaves *all* rows (and the output folder)
/// unchanged instead of applying a partial update.
fn plan_target_updates(
    jobs: &[JobEntry],
    kind_filter: Option<JobMediaKind>,
    output_dir: Option<&Path>,
    format_override: Option<(JobMediaKind, TargetFormat)>,
) -> Result<Vec<(usize, TargetFormat, PathBuf)>, String> {
    let mut working: Vec<JobEntry> = jobs.to_vec();
    let mut updates = Vec::new();
    for index in 0..working.len() {
        let job = &working[index];
        if job.status == JobStatus::Running || !kind_filter.is_none_or(|kind| job.kind == kind) {
            continue;
        }
        let kind = job.kind;
        let source = job.source.clone();
        let format = format_override
            .filter(|(override_kind, _)| *override_kind == kind)
            .map_or(job.format, |(_, format)| format);
        format.validate_for_source_path(kind, &source)?;
        let target = unique_output_target(
            &working,
            Some(index),
            &source,
            output_dir,
            format.extension(),
        )
        .map_err(|err| err.to_string())?;
        working[index].format = format;
        working[index].target.clone_from(&target);
        updates.push((index, format, target));
    }
    Ok(updates)
}

fn apply_target_updates(state: &mut Gui, updates: Vec<(usize, TargetFormat, PathBuf)>) {
    for (index, format, target) in updates {
        state.jobs[index].format = format;
        state.jobs[index].target = target;
    }
}

/// Commit a new format only after every target has been planned: a partial
/// retarget would pair a new request format with an old extension on Start.
fn set_format(state: &mut Gui, format: TargetFormat) {
    let scope = state.active_format_scope();
    if let Err(err) = format.validate_for_source(scope) {
        state.status = err;
        return;
    }
    let output_dir = state.output_dir.clone();
    match plan_target_updates(
        &state.jobs,
        Some(scope),
        output_dir.as_deref(),
        Some((scope, format)),
    ) {
        Ok(updates) => {
            apply_target_updates(state, updates);
            state.set_format_for_kind(scope, format);
            clamp_options_for_format(&mut state.options, scope, format);
            if scope == JobMediaKind::Video
                && let Some(audio) = format.audio()
                && !state.extraction_audio.codec.supported_for(audio)
            {
                state.extraction_audio.codec = AudioCodecChoice::Auto;
            }
            state.refresh_options();
        }
        Err(err) => state.status.clone_from(&err),
    }
}

/// Drop stale codec/remux choices when the active format changes so the
/// encoding drawer never advertises an option the new format cannot accept.
fn clamp_options_for_format(
    options: &mut EncodingOptions,
    scope: JobMediaKind,
    format: TargetFormat,
) {
    match scope {
        JobMediaKind::Image => {
            if let Some(image) = format.image() {
                use fastconv_domain::ImageOutputFormat;
                let supports_quality = matches!(
                    image,
                    ImageOutputFormat::Webp
                        | ImageOutputFormat::Jpeg
                        | ImageOutputFormat::Jxl
                        | ImageOutputFormat::Avif
                        | ImageOutputFormat::Heic
                );
                if !supports_quality && !options.image.quality.is_empty() {
                    options.image.quality.clear();
                }
                if options.image.compression.level().is_some()
                    && !matches!(
                        image,
                        fastconv_domain::ImageOutputFormat::Png
                            | fastconv_domain::ImageOutputFormat::Webp
                            | fastconv_domain::ImageOutputFormat::Jxl
                            | fastconv_domain::ImageOutputFormat::Avif
                            | fastconv_domain::ImageOutputFormat::Tiff
                    )
                {
                    options.image.compression = CompressionChoice::Auto;
                }
                if options.image.tiff.kind().is_some()
                    && image != fastconv_domain::ImageOutputFormat::Tiff
                {
                    options.image.tiff = TiffCompressionChoice::Auto;
                }
                if options.image.chroma.chroma().is_some()
                    && !matches!(
                        image,
                        fastconv_domain::ImageOutputFormat::Jpeg
                            | fastconv_domain::ImageOutputFormat::Avif
                    )
                {
                    options.image.chroma = ChromaChoice::Auto;
                }
                if options.image.lossless
                    && !matches!(
                        image,
                        fastconv_domain::ImageOutputFormat::Webp
                            | fastconv_domain::ImageOutputFormat::Jxl
                            | fastconv_domain::ImageOutputFormat::Png
                            | fastconv_domain::ImageOutputFormat::Bmp
                            | fastconv_domain::ImageOutputFormat::Qoi
                            | fastconv_domain::ImageOutputFormat::Tiff
                            | fastconv_domain::ImageOutputFormat::Ico
                            | fastconv_domain::ImageOutputFormat::Pnm
                    )
                {
                    options.image.lossless = false;
                }
            }
        }
        JobMediaKind::Audio => {
            if let Some(audio) = format.audio()
                && !options.audio.codec.supported_for(audio)
            {
                options.audio.codec = AudioCodecChoice::Auto;
            }
        }
        JobMediaKind::Video => {
            // Extraction has no video container to remux; clear the flag before
            // the container branch below (which cannot see audio-only targets).
            if format.audio().is_some() {
                options.video.remux = false;
            }
            if let Some(container) = format.video() {
                if !options.video.vcodec.supported_for(container) {
                    options.video.vcodec = VideoCodecChoice::Auto;
                }
                if !options.video.acodec.supported_for(container) {
                    options.video.acodec = VideoAudioCodecChoice::Auto;
                }
                if !container.supports_remux() || format.audio().is_some() {
                    options.video.remux = false;
                }
                if container.is_animation() {
                    // Animation containers have no audio track and accept only
                    // quality rate control; drop every stale audio/bitrate
                    // field so the drawer cannot advertise an illegal option.
                    options.video.remux = false;
                    options.video.acodec = VideoAudioCodecChoice::Auto;
                    clear_audio_in_video_fields(&mut options.video);
                    if options.video.rate == VideoRateMode::Bitrate {
                        options.video.rate = VideoRateMode::Default;
                        options.video.rate_value.clear();
                    }
                }
                if matches!(
                    options.video.acodec,
                    VideoAudioCodecChoice::Copy | VideoAudioCodecChoice::None
                ) {
                    clear_audio_in_video_fields(&mut options.video);
                }
            }
        }
    }
}

/// Boot function for `iced::application`.
#[must_use]
pub fn boot() -> Gui {
    Gui::new()
}

fn pick_files_with_task(map: fn(Option<Vec<PathBuf>>) -> Message) -> Task<Message> {
    Task::perform(
        async {
            rfd::AsyncFileDialog::new()
                .pick_files()
                .await
                .map(|handles| {
                    handles
                        .into_iter()
                        .map(|handle| handle.path().to_path_buf())
                        .collect()
                })
        },
        map,
    )
}

fn pick_files_task() -> Task<Message> {
    pick_files_with_task(Message::FilesPicked)
}

fn pick_folder_task(map: fn(Option<PathBuf>) -> Message) -> Task<Message> {
    Task::perform(
        async {
            rfd::AsyncFileDialog::new()
                .pick_folder()
                .await
                .map(|handle| handle.path().to_path_buf())
        },
        map,
    )
}

fn pick_file_task(map: fn(Option<PathBuf>) -> Message) -> Task<Message> {
    Task::perform(
        async {
            rfd::AsyncFileDialog::new()
                .pick_file()
                .await
                .map(|handle| handle.path().to_path_buf())
        },
        map,
    )
}

/// Open a native save dialog pre-filled with a suggested output name.
fn save_file_task(default_name: String, map: fn(Option<PathBuf>) -> Message) -> Task<Message> {
    Task::perform(
        async move {
            rfd::AsyncFileDialog::new()
                .set_file_name(default_name)
                .save_file()
                .await
                .map(|handle| handle.path().to_path_buf())
        },
        map,
    )
}

/// Status suffix for a bounded folder scan or frame-list insertion.
fn stack_cap_note(capped: usize, scan_truncated: bool) -> String {
    let mut notes = Vec::new();
    if scan_truncated {
        notes.push(format!(
            "scan limited to {} entries",
            stack::MAX_FOLDER_ENTRIES
        ));
    }
    if capped > 0 {
        notes.push(format!(
            "{capped} frame(s) dropped (limit {})",
            stack::MAX_FRAMES
        ));
    }
    if notes.is_empty() {
        String::new()
    } else {
        format!(" — {}", notes.join(", "))
    }
}

/// Compression modes the selected image format actually accepts. Offering
/// `Lossy` for PNG or `Lossless` for JPEG would only produce a validation error
/// after the user picked an impossible combination.
fn frames_compression_choices(format: ImageOutputFormat) -> Vec<FramesCompressionChoice> {
    let mut choices = vec![FramesCompressionChoice::Default];
    if frames::supports_lossy(format) {
        choices.push(FramesCompressionChoice::Lossy);
    }
    if frames::supports_lossless(format) {
        choices.push(FramesCompressionChoice::Lossless);
    }
    choices
}

/// Run frame extraction on a blocking worker; only the bounded report or its
/// error message crosses back to the Elm loop. The GUI-side observer travels
/// with the draft so the tick timer can poll live progress.
fn frames_execution_task(observer: GuiExecutionObserver, draft: FramesDraft) -> Task<Message> {
    Task::perform(
        async move {
            match tokio::task::spawn_blocking(move || draft.execute_with_observer(&observer)).await
            {
                Ok(result) => result,
                Err(error) => Err(WorkspaceRunError::Failed(format!(
                    "frame extraction task failed: {error}"
                ))),
            }
        },
        Message::FramesFinished,
    )
}

/// Run frame-sequence encoding on a blocking worker, with live progress.
fn stack_execution_task(observer: GuiExecutionObserver, draft: StackDraft) -> Task<Message> {
    Task::perform(
        async move {
            match tokio::task::spawn_blocking(move || draft.execute_with_observer(&observer)).await
            {
                Ok(result) => result,
                Err(error) => Err(WorkspaceRunError::Failed(format!(
                    "stack encoding task failed: {error}"
                ))),
            }
        },
        Message::StackFinished,
    )
}

/// Reserve the next Stack intake sequence number. Every request that will add
/// frames (folder scan or file batch) takes one so the UI can commit results in
/// the order the user asked for them.
#[must_use]
fn take_stack_intake_seq(state: &mut Gui) -> u64 {
    let seq = state.stack_intake_seq;
    state.stack_intake_seq = seq.wrapping_add(1);
    seq
}

/// Scan a Stack folder on a blocking worker. Only the bounded image list, the
/// truncation flag and any diagnostic cross back to the Elm loop, so a slow
/// filesystem cannot freeze the window. The intake `seq` travels with the
/// result so completion order cannot change request order.
fn queue_stack_folder(state: &mut Gui, path: PathBuf, seq: u64) -> Task<Message> {
    let generation = state.stack_folder_generation;
    "Scanning folder…".clone_into(&mut state.stack_status);
    Task::perform(
        async move {
            let display_path = path.clone();
            let scanned = match tokio::task::spawn_blocking(move || {
                stack::scan_image_folder_with_limit(&path, stack::MAX_FOLDER_ENTRIES)
            })
            .await
            {
                Ok(result) => result,
                Err(error) => Err(format!("folder scan task failed: {error}")),
            };
            (generation, seq, display_path, scanned)
        },
        |(generation, seq, path, scanned)| Message::StackFolderScanned {
            generation,
            seq,
            path,
            scanned,
        },
    )
}

/// Append a completed folder scan on the UI thread, applying the frame cap
/// against the current list. Shared by the ordered drain; returns its status
/// note so several commits can be combined by the caller.
fn apply_stack_folder_scan(
    state: &mut Gui,
    path: &Path,
    scanned: Result<FolderScan, String>,
) -> String {
    let scan = match scanned {
        Ok(scan) => scan,
        Err(error) => return error,
    };
    let FolderScan { images, truncated } = scan;
    let outcome = state.stack.add_files(images);
    state.stack_run.added(outcome.added);
    let note = stack_cap_note(outcome.capped, truncated);
    state.stack_report = None;
    if outcome.added == 0 {
        if note.is_empty() {
            format!("No images in {}", path.display())
        } else {
            format!("No frames added from {}{}", path.display(), note)
        }
    } else if note.is_empty() {
        // The live frame count in the status bar carries the result.
        String::new()
    } else {
        format!(
            "{} frame(s) added from {}{}",
            outcome.added,
            path.display(),
            note
        )
    }
}

/// Commit an explicitly picked / dropped batch of image paths. Returns its
/// status note so the ordered drain can join notes from several commits.
fn commit_stack_files(state: &mut Gui, paths: Vec<PathBuf>) -> String {
    let count = paths.len();
    let outcome = state.stack.add_files(paths);
    state.stack_run.added(outcome.added);
    state.stack_report = None;
    if count == 0 {
        "No image files selected".to_owned()
    } else {
        let note = stack_cap_note(outcome.capped, false);
        if note.is_empty() {
            // The live frame count in the status bar carries the result.
            String::new()
        } else {
            format!("{} frame(s) added{note}", outcome.added)
        }
    }
}

/// Commit every buffered intake whose sequence is ready, in request order.
/// Outstanding earlier requests block later ones, so a fast folder scan cannot
/// slip ahead of a slower one (or steal the last frame slots from it).
fn drain_stack_intake(state: &mut Gui) {
    let mut notes: Vec<String> = Vec::new();
    let mut committed = false;
    loop {
        let next = state.stack_intake_next;
        let Some(pending) = state.stack_intake_pending.remove(&next) else {
            break;
        };
        state.stack_intake_next = next.wrapping_add(1);
        committed = true;
        let note = match pending {
            PendingStackIntake::Folder { path, scanned } => {
                apply_stack_folder_scan(state, &path, scanned)
            }
            PendingStackIntake::Files(paths) => commit_stack_files(state, paths),
        };
        if !note.is_empty() {
            notes.push(note);
        }
    }
    if committed {
        // A drained intake replaces its "Scanning folder…" note; warnings and
        // errors survive. Outstanding requests are tracked by the sequence
        // counters, not the pending map: a later request may still be scanning
        // and have no entry yet, so its progress note must stay visible.
        if state.stack_intake_next != state.stack_intake_seq {
            notes.push("Scanning folder…".to_owned());
        }
        state.stack_status = notes.join("; ");
    }
}

/// Status suffix for a bounded Frames folder scan or source insertion.
fn frames_cap_note(capped: usize, scan_truncated: bool) -> String {
    let mut notes = Vec::new();
    if scan_truncated {
        notes.push(format!(
            "scan limited to {} entries",
            frames::MAX_FOLDER_ENTRIES
        ));
    }
    if capped > 0 {
        notes.push(format!(
            "{capped} source(s) dropped (limit {})",
            frames::MAX_SOURCES
        ));
    }
    if notes.is_empty() {
        String::new()
    } else {
        format!(" — {}", notes.join(", "))
    }
}

/// Scan a Frames source folder on a blocking worker.
///
/// Only the bounded source list, the truncation flag and any diagnostic cross
/// back to the Elm loop. The generation travels with the result so a Clear
/// cannot be repopulated by a scan that was already in flight.
fn queue_frames_folder(state: &mut Gui, path: PathBuf) -> Task<Message> {
    let generation = state.frames_folder_generation;
    state.frames_pending_scans = state.frames_pending_scans.saturating_add(1);
    "Scanning folder…".clone_into(&mut state.frames_status);
    Task::perform(
        async move {
            let display_path = path.clone();
            let scanned = match tokio::task::spawn_blocking(move || {
                frames::scan_source_folder_with_limit(&path, frames::MAX_FOLDER_ENTRIES)
            })
            .await
            {
                Ok(result) => result,
                Err(error) => Err(format!("folder scan task failed: {error}")),
            };
            (generation, display_path, scanned)
        },
        |(generation, path, scanned)| Message::FramesFolderScanned {
            generation,
            path,
            scanned,
        },
    )
}

/// Apply a row click in a workspace source table with the current modifiers.
///
/// Plain click replaces the selection, Ctrl toggles the row and Shift selects
/// the contiguous range from the anchor. Indices address the visible list, so
/// every mutation of that list keeps the selection in sync.
fn select_workspace_row(
    selected: &mut BTreeSet<usize>,
    anchor: &mut Option<usize>,
    modifiers: keyboard::Modifiers,
    index: usize,
    len: usize,
) {
    if index >= len {
        return;
    }
    if modifiers.shift() {
        let start = anchor.filter(|anchor| *anchor < len).unwrap_or(index);
        let (low, high) = if start <= index {
            (start, index)
        } else {
            (index, start)
        };
        selected.clear();
        selected.extend(low..=high);
        if anchor.is_none_or(|anchor| anchor >= len) {
            *anchor = Some(index);
        }
    } else if modifiers.control() || modifiers.command() {
        if !selected.remove(&index) {
            selected.insert(index);
        }
        *anchor = Some(index);
    } else {
        selected.clear();
        selected.insert(index);
        *anchor = Some(index);
    }
}

/// Drop one removed index from an index-keyed selection, shifting every later
/// index down with the list.
fn remove_workspace_index(
    selected: &mut BTreeSet<usize>,
    anchor: &mut Option<usize>,
    index: usize,
) {
    selected.remove(&index);
    *selected = selected
        .iter()
        .map(|&candidate| {
            if candidate > index {
                candidate - 1
            } else {
                candidate
            }
        })
        .collect();
    *anchor = anchor.and_then(|candidate| match candidate.cmp(&index) {
        std::cmp::Ordering::Less => Some(candidate),
        std::cmp::Ordering::Equal => None,
        std::cmp::Ordering::Greater => Some(candidate - 1),
    });
}

/// Keep the selection attached to the items a reorder swaps.
fn swap_workspace_selection(
    selected: &mut BTreeSet<usize>,
    anchor: &mut Option<usize>,
    from: usize,
    to: usize,
) {
    let from_selected = selected.remove(&from);
    let to_selected = selected.remove(&to);
    if from_selected {
        selected.insert(to);
    }
    if to_selected {
        selected.insert(from);
    }
    *anchor = anchor.map(|candidate| {
        if candidate == from {
            to
        } else if candidate == to {
            from
        } else {
            candidate
        }
    });
}

/// Visual state of one row in the Frames/Stack source tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkspaceItemStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl WorkspaceItemStatus {
    /// Icon, label and color of the Status column.
    const fn presentation(self) -> (&'static [u8], &'static str, iced::Color) {
        match self {
            Self::Queued => (icons::CLOCK, "Queued", theme::MUTED),
            Self::Running => (icons::CLOCK, "Running", theme::ACCENT),
            Self::Completed => (icons::CHECK, "Done", theme::SUCCESS),
            Self::Failed => (icons::STATUS_X, "Failed", theme::ERROR),
            Self::Cancelled => (icons::STATUS_X, "Cancelled", theme::ERROR),
        }
    }
}

/// Terminal outcome of the last finished workspace run, for row display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkspaceRunOutcome {
    Completed,
    Cancelled,
    Failed,
}

/// Start-snapshot bookkeeping for one Frames/Stack workspace.
///
/// A run executes a clone of the draft taken at Start. The table re-renders
/// from the live draft, so each row carries whether it existed at Start;
/// sources added mid-run never inherit the run's outcome. The flag vector
/// stays aligned with the live source list through every add, remove and
/// reorder, so duplicate paths are tracked per occurrence.
#[derive(Clone, Debug, Default)]
struct WorkspaceRunState {
    /// One flag per source row, aligned with the live list.
    covered: Vec<bool>,
    /// Terminal outcome of the last finished run (`None` before any run).
    outcome: Option<WorkspaceRunOutcome>,
}

impl WorkspaceRunState {
    /// Record a run starting over the current `rows`.
    fn begin(&mut self, rows: usize) {
        self.covered = vec![true; rows];
        self.outcome = None;
    }

    /// Extend the alignment after `count` rows were appended at the end.
    fn added(&mut self, count: usize) {
        self.covered.resize(self.covered.len() + count, false);
    }

    /// Follow a removal at `index`.
    fn removed(&mut self, index: usize) {
        if index < self.covered.len() {
            self.covered.remove(index);
        }
    }

    /// Follow a reorder that swapped `a` and `b`.
    fn swapped(&mut self, a: usize, b: usize) {
        if a < self.covered.len() && b < self.covered.len() {
            self.covered.swap(a, b);
        }
    }

    /// Reset after the list was cleared.
    fn reset(&mut self) {
        self.covered.clear();
        self.outcome = None;
    }

    /// Whether the row at `index` existed when the run started. A misaligned
    /// state (a mutation site that forgot to update it) never marks a row.
    fn covers(&self, index: usize, rows: usize) -> bool {
        debug_assert_eq!(
            self.covered.len(),
            rows,
            "run state must stay aligned with the source list"
        );
        self.covered.len() == rows && self.covered.get(index).copied().unwrap_or(false)
    }
}

/// Row status of one Frames source row. `covered` says the row was part of
/// the current or last run's Start snapshot; rows added afterwards stay
/// [`WorkspaceItemStatus::Queued`].
fn frames_item_status(state: &Gui, covered: bool) -> WorkspaceItemStatus {
    if !covered {
        return WorkspaceItemStatus::Queued;
    }
    if state.frames_running {
        return WorkspaceItemStatus::Running;
    }
    match state.frames_run.outcome {
        // A completed run shows Done only while its report is the current
        // one; option changes clear the report exactly as before.
        Some(WorkspaceRunOutcome::Completed) if state.frames_report.is_some() => {
            WorkspaceItemStatus::Completed
        }
        Some(WorkspaceRunOutcome::Cancelled) => WorkspaceItemStatus::Cancelled,
        Some(WorkspaceRunOutcome::Failed) => WorkspaceItemStatus::Failed,
        // Completed without a current report, and no run at all: the row
        // carries no finished outcome.
        _ => WorkspaceItemStatus::Queued,
    }
}

/// Row status of one Stack frame row; see [`frames_item_status`].
fn stack_item_status(state: &Gui, covered: bool) -> WorkspaceItemStatus {
    if !covered {
        return WorkspaceItemStatus::Queued;
    }
    if state.stack_running {
        return WorkspaceItemStatus::Running;
    }
    match state.stack_run.outcome {
        Some(WorkspaceRunOutcome::Completed) if state.stack_report.is_some() => {
            WorkspaceItemStatus::Completed
        }
        Some(WorkspaceRunOutcome::Cancelled) => WorkspaceItemStatus::Cancelled,
        Some(WorkspaceRunOutcome::Failed) => WorkspaceItemStatus::Failed,
        _ => WorkspaceItemStatus::Queued,
    }
}

/// The worker-count field only exists for an explicit ("Fixed") thread count.
const fn worker_count_visible(choice: ThreadChoice) -> bool {
    matches!(choice, ThreadChoice::Explicit)
}

/// Remove every selected Frames source, shifting the selection with the list.
fn remove_selected_frames(state: &mut Gui) {
    if state.frames_selected.is_empty() {
        "Select Frames sources to remove".clone_into(&mut state.frames_status);
        return;
    }
    let indices: Vec<usize> = state.frames_selected.iter().rev().copied().collect();
    for index in indices {
        if state.frames.remove_source(index) {
            state.frames_run.removed(index);
        }
        remove_workspace_index(&mut state.frames_selected, &mut state.frames_anchor, index);
    }
    state.frames_report = None;
    // The live source count in the status bar already reflects the removal.
    state.frames_status.clear();
}

/// Remove every selected Stack frame, shifting the selection with the list.
fn remove_selected_stack(state: &mut Gui) {
    if state.stack_selected.is_empty() {
        "Select Stack frames to remove".clone_into(&mut state.stack_status);
        return;
    }
    let indices: Vec<usize> = state.stack_selected.iter().rev().copied().collect();
    for index in indices {
        if state.stack.remove(index) {
            state.stack_run.removed(index);
        }
        remove_workspace_index(&mut state.stack_selected, &mut state.stack_anchor, index);
    }
    state.stack_report = None;
    // The live frame count in the status bar already reflects the removal.
    state.stack_status.clear();
}

/// Apply a row click with the current keyboard modifiers: plain replaces the
/// selection, Ctrl toggles the row, Shift selects the contiguous visible range
/// from the anchor. Selections are keyed by stable job ids.
fn select_job(state: &mut Gui, id: u64) {
    if state.modifiers.shift() {
        let anchor_visible = state
            .selection_anchor
            .is_some_and(|anchor| state.visible_jobs().iter().any(|(_, job)| job.id == anchor));
        state.selected_ids = visible_range_between(state, id).into_iter().collect();
        if !anchor_visible {
            state.selection_anchor = Some(id);
        }
        // The range extends from the anchor, but the row the user just
        // clicked takes focus: the toolbar then offers this row's category,
        // while the anchor stays put for the next Shift-click.
        state.focused_id = Some(id);
    } else if state.modifiers.control() || state.modifiers.command() {
        if !state.selected_ids.remove(&id) {
            state.selected_ids.insert(id);
        }
        state.selection_anchor = Some(id);
        // Ctrl-clicking keeps the clicked row focused, even when it leaves the
        // selection: the toolbar must follow the row the user just touched.
        state.focused_id = Some(id);
    } else {
        state.selected_ids.clear();
        state.selected_ids.insert(id);
        state.selection_anchor = Some(id);
        state.focused_id = Some(id);
    }
    // In an All-filter queue the active category follows the selected row, so
    // the drawer's error text belongs to a different format now.
    state.refresh_options();
}

/// Visible job ids (in display order) from the anchor row through `id`,
/// inclusive. Falls back to just `id` when the anchor is gone or hidden by the
/// active filter, so a Shift-click can never select an invisible range.
fn visible_range_between(state: &Gui, id: u64) -> Vec<u64> {
    let visible: Vec<u64> = state.visible_jobs().iter().map(|(_, job)| job.id).collect();
    let Some(anchor) = state.selection_anchor else {
        return vec![id];
    };
    let Some(start) = visible.iter().position(|&candidate| candidate == anchor) else {
        return vec![id];
    };
    let Some(end) = visible.iter().position(|&candidate| candidate == id) else {
        return vec![id];
    };
    let (lo, hi) = if start <= end {
        (start, end)
    } else {
        (end, start)
    };
    visible[lo..=hi].to_vec()
}

/// Remove one job by its stable id. Running jobs are protected; a pending
/// batch member shrinks the batch so the progress bar stays consistent.
fn remove_job_by_id(state: &mut Gui, id: u64) {
    let Some(index) = state.jobs.iter().position(|job| job.id == id) else {
        return;
    };
    if state.running && state.active_job_id == Some(id) {
        "Cancel the running job before removing it".clone_into(&mut state.status);
        return;
    }
    let was_pending = state.pending_batch.contains(&id);
    state.jobs.remove(index);
    // Keep the active batch consistent: a removed pending ID would otherwise
    // make the next completion launch nothing and strand the running state.
    state.pending_batch.retain(|candidate| *candidate != id);
    state.selected_ids.remove(&id);
    if state.selection_anchor == Some(id) {
        state.selection_anchor = None;
    }
    if state.focused_id == Some(id) {
        state.focused_id = None;
    }
    if was_pending {
        state.batch_total = state.batch_total.saturating_sub(1);
    }
    // The live queue count in the status bar already reflects the removal.
    state.status.clear();
}

/// Remove every selected job that is not running. Running jobs are protected
/// and reported instead of being silently skipped or cancelled.
///
/// Only the rows the active filter keeps visible are removed: the table shows
/// those rows, so the action must not touch a hidden one.
fn remove_selected_jobs(state: &mut Gui) {
    let removable: Vec<u64> = state
        .visible_selected_ids()
        .into_iter()
        .filter(|id| {
            state
                .jobs
                .iter()
                .find(|job| job.id == *id)
                .is_some_and(|job| job.status != JobStatus::Running)
        })
        .collect();
    if removable.is_empty() {
        if state.selected_ids.is_empty() {
            "Select jobs to remove".clone_into(&mut state.status);
        } else if state.visible_selected_ids().is_empty() {
            "No selected jobs are visible in this filter".clone_into(&mut state.status);
        } else {
            "Running jobs cannot be removed — cancel them first".clone_into(&mut state.status);
        }
        return;
    }
    for id in removable {
        remove_job_by_id(state, id);
    }
    // The live queue count in the status bar already reflects the removal.
    state.status.clear();
}

/// Drop the rows the new filter hides from the selection, the anchor and the
/// focus.
///
/// The table only shows the filtered rows, so what the user selected follows
/// the filter: a later Remove or Delete can then never act on a row the user
/// cannot see.
fn prune_hidden_selection(state: &mut Gui) {
    let hidden: Vec<u64> = state
        .selected_ids
        .iter()
        .copied()
        .filter(|id| !state.job_visible(*id))
        .collect();
    for id in hidden {
        state.selected_ids.remove(&id);
    }
    if state
        .selection_anchor
        .is_some_and(|id| !state.job_visible(id))
    {
        state.selection_anchor = None;
    }
    if state.focused_id.is_some_and(|id| !state.job_visible(id)) {
        state.focused_id = None;
    }
}

fn clear_jobs(state: &mut Gui) {
    if state.running && state.active_job_id.is_some() {
        "Cancel the running job before removing it".clone_into(&mut state.status);
        return;
    }
    state.jobs.clear();
    state.pending_batch.clear();
    state.intake_generation = state.intake_generation.wrapping_add(1);
    state.selected_ids.clear();
    state.selection_anchor = None;
    state.focused_id = None;
    state.batch_total = 0;
    state.batch_completed = 0;
    state.progress = 0.0;
    state.skipped_note = None;
    // The status bar now derives the empty-queue prompt from live state.
    state.status.clear();
}

fn apply_fx_input(state: &mut Gui, field: FxField, value: String) {
    match field {
        FxField::Scale => state.fx.scale = value,
        FxField::Crop => state.fx.crop = value,
        FxField::Pad => state.fx.pad = value,
        FxField::Trim => state.fx.trim = value,
        FxField::Fps => state.fx.fps = value,
        FxField::Speed => state.fx.speed = value,
        FxField::Volume => state.fx.volume = value,
        FxField::Algorithm => state.fx.algorithm = value,
        FxField::Rotate => state.fx.rotate = value,
        FxField::Flip => state.fx.flip = value,
        FxField::FpsMode => state.fx.fps_mode = value,
        FxField::AudioSpeedMode => state.fx.audio_speed_mode = value,
    }
    state.refresh_fx();
}

fn apply_option_text(state: &mut Gui, field: OptionField, value: String) {
    let options = &mut state.options;
    match field {
        OptionField::Threads => {
            // The mode is owned by SetThreadChoice: deleting the last digit
            // must not hide the field the user is still editing. An empty
            // Fixed value is a validation error, not a mode change.
            options.shared.threads_value = value;
        }
        OptionField::ImageQuality => options.image.quality = value,
        OptionField::AudioRateValue => options.audio.rate_value = value,
        OptionField::AudioSampleRate => options.audio.sample_rate = value,
        OptionField::AudioChannels => options.audio.channels = value,
        OptionField::AudioTrack => options.audio.track = value,
        OptionField::VideoRateValue => options.video.rate_value = value,
        OptionField::AudioInBitrate => options.video.abitrate = value,
        OptionField::AudioInSampleRate => options.video.asample_rate = value,
        OptionField::AudioInChannels => options.video.achannels = value,
    }
}

/// Poll the lock-free observers of every running surface (Convert batch,
/// Frames extraction, Stack encoding) on the 80 ms tick. Status *text* is
/// derived in the view from the observers, so nothing here can clobber a
/// user-facing note like the incompatible-jobs warning.
fn tick(state: &mut Gui) {
    if !state.running && !state.frames_running && !state.stack_running {
        return;
    }
    if state.running {
        // One snapshot per tick: the batch bar and the active row must tell the
        // same story, and neither may move backwards when a later phase reports
        // less (e.g. determinate -> indeterminate mid-run).
        let progress = state.observer.progress();
        let fraction = progress.fraction().unwrap_or(0.0);
        state.progress =
            batch_progress_fraction(state.batch_completed, state.batch_total, fraction)
                .max(state.progress);
        if state.observer.is_cancelled() {
            "Cancelling…".clone_into(&mut state.status);
        }
        // Only a determinate snapshot may move the active row: an
        // indeterminate window or a larger corrected total must never make the
        // percentage jump backwards.
        if let ObserverProgress::Determinate { fraction, .. } = progress
            && let Some(job_id) = state.active_job_id
            && let Some(job) = state.jobs.iter_mut().find(|job| job.id == job_id)
            && let Ok(percent) = u8::try_from(progress_percent(fraction).min(100))
        {
            job.progress = job.progress.max(percent);
        }
    }
    if state.frames_running {
        state.frames_progress = state.frames_observer.progress_fraction();
    }
    if state.stack_running {
        state.stack_progress = state.stack_observer.progress_fraction();
    }
}

/// Apply a typed outcome to the job that actually finished, then continue the
/// batch. Cancellation stops it; failures continue with the next queued job.
fn finish_job(state: &mut Gui, job_id: u64, outcome: JobOutcome) -> Task<Message> {
    let cancelled = matches!(outcome, JobOutcome::Cancelled);
    match outcome {
        JobOutcome::Completed(summary) => {
            if let Some(job) = state.jobs.iter_mut().find(|job| job.id == job_id) {
                job.progress = 100;
                job.status = JobStatus::Completed;
            }
            // A finished job counts toward the batch whether it saved or
            // failed, so the bar never moves backwards between queued jobs.
            // The fraction slot now belongs to the next job (0.0 until its
            // pipeline reports progress).
            state.batch_completed = (state.batch_completed + 1).min(state.batch_total.max(1));
            state.progress = batch_progress_fraction(state.batch_completed, state.batch_total, 0.0);
            state.status = format!("Saved {} ({})", summary.output.display(), summary.backend);
        }
        JobOutcome::Cancelled => {
            if let Some(job) = state.jobs.iter_mut().find(|job| job.id == job_id) {
                job.status = JobStatus::Cancelled;
            }
            state.progress = 0.0;
            state.batch_total = 0;
            state.batch_completed = 0;
            state.pending_batch.clear();
            "Conversion cancelled".clone_into(&mut state.status);
        }
        JobOutcome::Failed(reason) => {
            if let Some(job) = state.jobs.iter_mut().find(|job| job.id == job_id) {
                job.status = JobStatus::Failed(reason.clone());
            }
            // Same accounting as Completed: the failed job is terminally done
            // and the fraction slot belongs to the next job in the batch.
            state.batch_completed = (state.batch_completed + 1).min(state.batch_total.max(1));
            state.progress = batch_progress_fraction(state.batch_completed, state.batch_total, 0.0);
            state.status = format!("Failed: {reason}");
        }
    }
    if cancelled {
        state.running = false;
        state.active_job_id = None;
        return Task::none();
    }
    while let Some(next_id) = state.pending_batch.pop_front() {
        if !state.jobs.iter().any(|job| job.id == next_id) {
            continue;
        }
        // Drafts can change while the batch runs. Re-validate each pending
        // candidate before `launch_job` reserves an output, so an edit made
        // mid-batch cannot silently change a job that already passed Start.
        let rejection = if let FxValidationState::Invalid { field, message } = &state.fx_state {
            Some(format!("Invalid FX ({field}): {message}"))
        } else {
            state.launch_validation_error(&VecDeque::from([next_id]))
        };
        if let Some(errors) = rejection {
            // Keep the row queued: a temporary bad draft must not strand the
            // batch as Failed with no way to recover it. Stop here so the user
            // can correct the draft and press Start to resume the queue.
            state.status =
                format!("Pending job not started: {errors} — correct it and press Start again");
            state.pending_batch.clear();
            break;
        }
        return state.launch_job(next_id);
    }
    state.running = false;
    state.active_job_id = None;
    // A failed job still counts toward the batch, so the bar keeps the
    // fraction it reached; the failure itself is reported in the status line
    // and in the row's status cell.
    Task::none()
}

/// Add probed paths to the queue, deduplicating against existing sources and
/// keeping displayed targets unique without ever exceeding the hard cap.
fn apply_probed_paths(state: &mut Gui, items: Vec<(PathBuf, JobMediaKind)>, note: Option<String>) {
    let mut warning: Option<String> = None;
    for (source, kind) in items {
        if state.jobs.len() >= probe_bridge::MAX_QUEUED_JOBS {
            warning = Some(format!(
                "Queue capped at {} jobs",
                probe_bridge::MAX_QUEUED_JOBS
            ));
            break;
        }
        let key = probe_bridge::identity(&source);
        if state
            .jobs
            .iter()
            .any(|job| probe_bridge::identity(&job.source) == key)
        {
            continue;
        }
        let format = state.format_for_kind(kind);
        if let Err(err) = format.validate_for_source_path(kind, &source) {
            warning = Some(err);
            continue;
        }
        let target = match unique_output_target(
            &state.jobs,
            None,
            &source,
            state.output_dir.as_deref(),
            format.extension(),
        ) {
            Ok(target) => target,
            Err(err) => {
                warning = Some(err.to_string());
                continue;
            }
        };
        let id = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        state.jobs.push(JobEntry::new(
            id,
            source,
            target,
            kind,
            format,
            state.backend,
        ));
        if state.selected_ids.is_empty() {
            state.selected_ids.insert(id);
            state.selection_anchor = Some(id);
            state.focused_id = Some(id);
        }
    }
    // Cap and target-collision warnings are outcomes that must survive; a
    // plain successful insertion is already visible as the live queue count,
    // so it leaves the status line empty instead of going stale.
    let mut parts: Vec<String> = Vec::new();
    if let Some(warning) = warning {
        parts.push(warning);
    }
    if let Some(note) = note
        && !parts.contains(&note)
    {
        parts.push(note);
    }
    state.status = parts.join(" — ");
    // Intake may change which category the toolbar is showing.
    state.refresh_options();
}

/// Switch the visible workspace, dropping resize state that the new table's
/// handle count no longer supports.
///
/// The trailing handle only exists on Stack. Keeping a hover or drag on the
/// Status column after switching away would highlight a handle that is no
/// longer rendered and let a stale drag keep resizing it.
fn set_workspace_tab(state: &mut Gui, tab: WorkspaceTab) {
    state.workspace_tab = tab;
    let handles = resize_handle_count(tab);
    if state.resize_hover.is_some_and(|column| column >= handles) {
        state.resize_hover = None;
    }
    if state
        .active_resize
        .is_some_and(|drag| drag.column >= handles)
    {
        state.active_resize = None;
    }
}

/// Elm `update`.
// Each Elm message variant is handled explicitly; splitting the dispatcher
// would obscure which state mutation belongs to which user action.
#[allow(clippy::too_many_lines, reason = "explicit Elm message dispatcher")]
pub fn update(state: &mut Gui, message: Message) -> Task<Message> {
    match message {
        Message::AddFiles => match state.workspace_tab {
            WorkspaceTab::Convert => pick_files_task(),
            WorkspaceTab::Frames => pick_files_with_task(Message::FramesFilesPicked),
            WorkspaceTab::Stack => pick_files_with_task(Message::StackFilesPicked),
        },
        Message::AddFolder => match state.workspace_tab {
            WorkspaceTab::Convert => pick_folder_task(Message::FolderPicked),
            WorkspaceTab::Frames => pick_folder_task(Message::FramesFolderPicked),
            WorkspaceTab::Stack => pick_folder_task(Message::StackFolderPicked),
        },
        Message::ChooseOutput => match state.workspace_tab {
            WorkspaceTab::Convert => pick_folder_task(Message::OutputPicked),
            WorkspaceTab::Frames => pick_folder_task(Message::FramesOutputPicked),
            WorkspaceTab::Stack => pick_folder_task(Message::StackTargetFolderPicked),
        },
        Message::FilesPicked(Some(paths)) => state.queue_paths_task(paths),
        Message::FilesPicked(None)
        | Message::FolderPicked(None)
        | Message::OutputPicked(None)
        | Message::FramesFilesPicked(None)
        | Message::FramesFolderPicked(None)
        | Message::FramesOutputPicked(None)
        | Message::StackFilesPicked(None)
        | Message::StackFolderPicked(None)
        | Message::StackTargetFilePicked(None)
        | Message::StackTargetFolderPicked(None)
        | Message::AddAudioPicked(None)
        | Message::ReplaceAudioPicked(None) => Task::none(),
        Message::FolderPicked(Some(path)) => state.queue_paths_task(vec![path]),
        Message::OutputPicked(Some(path)) => {
            match plan_target_updates(&state.jobs, None, Some(&path), None) {
                Ok(updates) => {
                    state.output_dir = Some(path.clone());
                    apply_target_updates(state, updates);
                    state.status = format!("Output: {}", path.display());
                    // A successful retarget resolves an earlier Convert
                    // rejection, never a notice raised by another workspace.
                    clear_status_notice(state, NoticeSource::ConvertOutput);
                }
                Err(err) => {
                    let text = format!("Output folder not changed: {err}");
                    if state.running {
                        // The progress line owns the status row during a
                        // batch, and the next completion overwrites
                        // `status`: keep the reason on the notice line.
                        state.status_notice =
                            Some(StatusNotice::new(NoticeSource::ConvertOutput, text));
                    } else {
                        state.status = text;
                    }
                }
            }
            Task::none()
        }
        Message::PathsProbed {
            generation,
            items,
            note,
        } => {
            if generation == state.intake_generation {
                apply_probed_paths(state, items, note);
            }
            Task::none()
        }
        Message::FileHovered(path) => {
            state.hovered = true;
            state.status = format!("Drop to add: {}", path.display());
            Task::none()
        }
        Message::FileDropped(path) => {
            state.hovered = false;
            match state.workspace_tab {
                WorkspaceTab::Convert => state.queue_paths_task(vec![path]),
                WorkspaceTab::Frames => {
                    if path.is_dir() {
                        queue_frames_folder(state, path)
                    } else if frames::is_source_candidate(&path) {
                        let outcome = state.frames.add_sources([path.clone()]);
                        state.frames_run.added(outcome.added);
                        state.frames_report = None;
                        state.frames_status = if outcome.capped > 0 {
                            format!(
                                "Frames source limit reached ({}): {} dropped",
                                frames::MAX_SOURCES,
                                outcome.capped
                            )
                        } else {
                            // The live source count in the status bar carries this.
                            String::new()
                        };
                        Task::none()
                    } else {
                        state.frames_status = format!(
                            "Not a video or animated source: {} (drop a video on the Frames tab)",
                            path.display()
                        );
                        Task::none()
                    }
                }
                WorkspaceTab::Stack => {
                    if path.is_dir() {
                        let seq = take_stack_intake_seq(state);
                        queue_stack_folder(state, path, seq)
                    } else if stack::is_image_candidate(&path) {
                        let seq = take_stack_intake_seq(state);
                        state
                            .stack_intake_pending
                            .insert(seq, PendingStackIntake::Files(vec![path]));
                        drain_stack_intake(state);
                        Task::none()
                    } else {
                        let text = format!(
                            "Not an image: {} (drop images or a folder on the Stack tab)",
                            path.display()
                        );
                        if state.stack_running {
                            // Encoding owns the status line; keep the reason.
                            state.status_notice =
                                Some(StatusNotice::new(NoticeSource::StackIntake, text));
                        } else {
                            state.stack_status = text;
                        }
                        Task::none()
                    }
                }
            }
        }
        Message::HoverLeft => {
            state.hovered = false;
            Task::none()
        }
        Message::SetFilter(filter) => {
            state.filter = filter;
            set_workspace_tab(state, WorkspaceTab::Convert);
            // The table now shows other rows: the selection follows the filter
            // so Remove and Delete can never act on a hidden row.
            prune_hidden_selection(state);
            let scope = state.active_format_scope();
            let format = state.format_for_kind(scope);
            clamp_options_for_format(&mut state.options, scope, format);
            state.refresh_options();
            Task::none()
        }
        Message::SelectJob(id) => {
            select_job(state, id);
            Task::none()
        }
        Message::RemoveJob(id) => {
            remove_job_by_id(state, id);
            state.refresh_options();
            Task::none()
        }
        Message::RemoveSelected => {
            remove_selected_jobs(state);
            state.refresh_options();
            Task::none()
        }
        Message::ModifiersChanged(modifiers) => {
            state.modifiers = modifiers;
            Task::none()
        }
        Message::QueueDeleteSelected => {
            match state.workspace_tab {
                WorkspaceTab::Convert => {
                    if !state.selected_ids.is_empty() {
                        remove_selected_jobs(state);
                        state.refresh_options();
                    }
                }
                WorkspaceTab::Frames => remove_selected_frames(state),
                WorkspaceTab::Stack => remove_selected_stack(state),
            }
            Task::none()
        }
        Message::ColumnResizeHover { column } => {
            state.resize_hover =
                (column < resize_handle_count(state.workspace_tab)).then_some(column);
            Task::none()
        }
        Message::ColumnResizeHoverEnd => {
            state.resize_hover = None;
            // The tracked position stays: it is the live cursor position, not
            // a leftover from another handle.
            Task::none()
        }
        Message::ColumnResizeStart { column } => {
            if column < resize_handle_count(state.workspace_tab) {
                // The drag starts from the width the user actually sees: in a
                // narrow window the fitted width is smaller than the requested
                // one, and a drag that started from the requested width would
                // not move the handle at all.
                let fitted = fit_column_widths(
                    &state.column_widths,
                    workspace_column_budget(state.workspace_tab, state.window_width),
                );
                let start_width = clamp_column_width(column, fitted[column]);
                state.active_resize = Some(ColumnResizeDrag {
                    column,
                    // The press position is the last known cursor position, so
                    // the very first movement already resizes the column.
                    start_x: state.last_pointer_x,
                    start_width,
                    // A press without movement changes nothing: the fitted
                    // widths are only republished on the first actual drag.
                    rebase_on_move: fitted.iter().zip(state.column_widths.iter()).any(
                        |(fitted, requested)| {
                            fitted.total_cmp(requested) != std::cmp::Ordering::Equal
                        },
                    ),
                });
            }
            Task::none()
        }
        Message::PointerMoved { x } => {
            state.last_pointer_x = Some(x);
            if let Some(mut drag) = state.active_resize {
                if let Some(start_x) = drag.start_x {
                    if drag.rebase_on_move {
                        // Publish the displayed widths so the drag tracks the
                        // cursor one-to-one: the requested widths shrink below
                        // the displayed ones only once the user actually drags.
                        let fitted = fit_column_widths(
                            &state.column_widths,
                            workspace_column_budget(state.workspace_tab, state.window_width),
                        );
                        state.column_widths = fitted;
                        drag.start_width = clamp_column_width(drag.column, fitted[drag.column]);
                        drag.rebase_on_move = false;
                    }
                    if let Some(slot) = state.column_widths.get_mut(drag.column) {
                        *slot = clamp_column_width(drag.column, drag.start_width + (x - start_x));
                    }
                    // A widened column must not shrink again in the table's
                    // own fit: make room in the other columns instead.
                    state.column_widths = fit_after_drag(
                        &state.column_widths,
                        drag.column,
                        workspace_column_budget(state.workspace_tab, state.window_width),
                    );
                } else {
                    // No press position was known (the pointer never moved
                    // over the handle): anchor on the first observed position.
                    drag.start_x = Some(x);
                }
                state.active_resize = Some(drag);
            }
            Task::none()
        }
        Message::WindowResized { width, height } => {
            if width.is_finite() && width > 0.0 {
                state.window_width = width;
            }
            if height.is_finite() && height > 0.0 {
                state.window_height = height;
            }
            Task::none()
        }
        Message::ColumnResizeEnd => {
            state.active_resize = None;
            Task::none()
        }
        Message::SetFormat(format) => {
            set_format(state, format);
            Task::none()
        }
        Message::SetBackend(backend) => {
            state.backend = backend;
            state.options.shared.backend = backend;
            state.refresh_options();
            if backend == BackendChoice::Nvenc && !state.badge.is_nvenc_ready() {
                state.status = state.badge.detail();
            }
            for job in &mut state.jobs {
                if job.status == JobStatus::Queued {
                    job.backend = backend;
                }
            }
            Task::none()
        }
        Message::FxInput(field, value) => {
            apply_fx_input(state, field, value);
            // FX fields and pick-lists all arrive here; re-check option
            // conflicts (notably Remux + FX) so Start blocks immediately.
            state.refresh_options();
            Task::none()
        }
        Message::ToggleFx => {
            // FX filters are a Convert-only stage; the disabled top-bar
            // button must not open the drawer from a stray message either.
            if state.workspace_tab == WorkspaceTab::Convert {
                state.fx_open = !state.fx_open;
            }
            Task::none()
        }
        Message::ToggleOptions => {
            state.options_open = !state.options_open;
            if state.options_open {
                state.refresh_options();
            }
            Task::none()
        }
        Message::ToggleHardware => {
            state.hw_open = !state.hw_open;
            Task::none()
        }
        Message::ResetOptions => {
            match state.workspace_tab {
                WorkspaceTab::Convert => {
                    state.options = EncodingOptions::default();
                    state.extraction_audio = AudioOptionsDraft::default();
                    // The toolbar picker mirrors the drawer's Backend field,
                    // and the reset defaults must stay legal for the active
                    // format (e.g. no audio fields on an animation container).
                    state.backend = state.options.shared.backend;
                    // Queued rows still hold the backend they were created
                    // with; the toolbar reset must reach them too, or a queued
                    // NVENC image job keeps failing validation at Start.
                    for job in &mut state.jobs {
                        if job.status == JobStatus::Queued {
                            job.backend = state.backend;
                        }
                    }
                    let scope = state.active_format_scope();
                    let format = state.format_for_kind(scope);
                    clamp_options_for_format(&mut state.options, scope, format);
                }
                WorkspaceTab::Frames => {
                    state.frames.reset_options();
                    state.frames_report = None;
                    // While a run is active its observer may already be
                    // cancelled; clearing the flag here would misreport the
                    // worker's real outcome later.
                    if !state.frames_running {
                        state.frames_cancelled = false;
                        state.frames_run.outcome = None;
                    }
                    "Frames options reset".clone_into(&mut state.frames_status);
                }
                WorkspaceTab::Stack => {
                    state.stack.reset_options();
                    state.stack_report = None;
                    if !state.stack_running {
                        state.stack_cancelled = false;
                        state.stack_run.outcome = None;
                    }
                    "Stack options reset".clone_into(&mut state.stack_status);
                }
            }
            state.refresh_options();
            Task::none()
        }
        Message::ResetFx => {
            state.fx = FxDraft::default();
            state.refresh_fx();
            // Clearing FX can resolve an Encoding conflict (e.g. Remux +
            // Scale), so the open drawer's pill must re-validate as well.
            state.refresh_options();
            Task::none()
        }
        Message::OptionText(field, value) => {
            apply_option_text(state, field, value);
            state.refresh_options();
            Task::none()
        }
        Message::SetThreadChoice(choice) => {
            state.options.shared.threads = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetCompression(choice) => {
            state.options.image.compression = choice;
            state.refresh_options();
            Task::none()
        }
        Message::ToggleLossless(enabled) => {
            state.options.image.lossless = enabled;
            if enabled {
                // Lossless and --quality are mutually exclusive.
                state.options.image.quality.clear();
            }
            state.refresh_options();
            Task::none()
        }
        Message::SetTiffCompression(choice) => {
            state.options.image.tiff = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetChroma(choice) => {
            state.options.image.chroma = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetAudioCodec(choice) => {
            state.options.audio.codec = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetAudioRateMode(mode) => {
            state.options.audio.rate = mode;
            if mode == AudioRateMode::Default {
                state.options.audio.rate_value.clear();
            }
            state.refresh_options();
            Task::none()
        }
        Message::SetAudioBitDepth(choice) => {
            state.options.audio.bit_depth = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetExtractionAudioCodec(choice) => {
            state.extraction_audio.codec = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetExtractionAudioRateMode(mode) => {
            state.extraction_audio.rate = mode;
            if mode == AudioRateMode::Default {
                state.extraction_audio.rate_value.clear();
            }
            state.refresh_options();
            Task::none()
        }
        Message::SetExtractionAudioBitDepth(choice) => {
            state.extraction_audio.bit_depth = choice;
            state.refresh_options();
            Task::none()
        }
        Message::ExtractionAudioText(field, value) => {
            match field {
                OptionField::AudioRateValue => state.extraction_audio.rate_value = value,
                OptionField::AudioSampleRate => state.extraction_audio.sample_rate = value,
                OptionField::AudioChannels => state.extraction_audio.channels = value,
                OptionField::AudioTrack => state.extraction_audio.track = value,
                // Only audio fields are routed here; every other field is a
                // programming error that must not silently mutate a draft.
                other => {
                    state.status = format!("Invalid extraction field: {other:?}");
                    return Task::none();
                }
            }
            state.refresh_options();
            Task::none()
        }
        Message::SetVideoCodec(choice) => {
            state.options.video.vcodec = choice;
            state.refresh_options();
            Task::none()
        }
        Message::SetVideoAudioCodec(choice) => {
            state.options.video.acodec = choice;
            if matches!(
                choice,
                VideoAudioCodecChoice::Copy | VideoAudioCodecChoice::None
            ) {
                clear_audio_in_video_fields(&mut state.options.video);
            }
            state.refresh_options();
            Task::none()
        }
        Message::SetVideoRateMode(mode) => {
            state.options.video.rate = mode;
            if mode == VideoRateMode::Default {
                state.options.video.rate_value.clear();
            }
            state.refresh_options();
            Task::none()
        }
        Message::SetHwDecode(choice) => {
            state.options.video.hwdecode = choice;
            state.refresh_options();
            Task::none()
        }
        Message::ToggleRemux(enabled) => {
            state.options.video.remux = enabled;
            if enabled {
                // Stream copy cannot carry transcode-only choices; clear them
                // so enabling Remux never leaves the drawer in an invalid state.
                let video = &mut state.options.video;
                video.vcodec = VideoCodecChoice::Auto;
                video.acodec = VideoAudioCodecChoice::Auto;
                video.rate = VideoRateMode::Default;
                video.rate_value.clear();
                clear_audio_in_video_fields(video);
                video.hwdecode = HwDecodeChoice::Auto;
            }
            state.refresh_options();
            Task::none()
        }
        Message::PickAddAudio => pick_file_task(Message::AddAudioPicked),
        Message::PickReplaceAudio => pick_file_task(Message::ReplaceAudioPicked),
        Message::AddAudioPicked(Some(path)) => {
            // Picking one mode clears the other: the parser also rejects both.
            state.options.video.add_audio = Some(path);
            state.options.video.replace_audio = None;
            state.refresh_options();
            Task::none()
        }
        Message::ReplaceAudioPicked(Some(path)) => {
            state.options.video.replace_audio = Some(path);
            state.options.video.add_audio = None;
            state.refresh_options();
            Task::none()
        }
        Message::ClearAddAudio => {
            state.options.video.add_audio = None;
            state.refresh_options();
            Task::none()
        }
        Message::ClearReplaceAudio => {
            state.options.video.replace_audio = None;
            state.refresh_options();
            Task::none()
        }
        Message::Start => state.start(),
        Message::Cancel => {
            state.cancel();
            Task::none()
        }
        Message::Clear => {
            clear_jobs(state);
            state.refresh_options();
            Task::none()
        }
        Message::Tick => {
            tick(state);
            Task::none()
        }
        Message::JobFinished { job_id, outcome } => finish_job(state, job_id, outcome),
        Message::SetWorkspaceTab(tab) => {
            set_workspace_tab(state, tab);
            Task::none()
        }
        Message::FramesAddFiles => pick_files_with_task(Message::FramesFilesPicked),
        Message::FramesFilesPicked(Some(paths)) => {
            let total = paths.len();
            let accepted: Vec<PathBuf> = paths
                .into_iter()
                .filter(|path| frames::is_source_candidate(path))
                .collect();
            let count = accepted.len();
            let outcome = state.frames.add_sources(accepted);
            state.frames_run.added(outcome.added);
            state.frames_report = None;
            state.frames_status = if count == 0 {
                "No video or animated sources selected".to_owned()
            } else if outcome.capped > 0 {
                format!(
                    "{count} source(s) added — {} rejected, {} dropped (limit {})",
                    total - count,
                    outcome.capped,
                    frames::MAX_SOURCES
                )
            } else if count < total {
                format!("{count} source(s) added — {} rejected", total - count)
            } else {
                // The live source count in the status bar carries this.
                String::new()
            };
            Task::none()
        }
        Message::FramesFolderPicked(Some(path)) => queue_frames_folder(state, path),
        Message::FramesFolderScanned {
            generation,
            path,
            scanned,
        } => {
            if generation == state.frames_folder_generation {
                state.frames_pending_scans = state.frames_pending_scans.saturating_sub(1);
                match scanned {
                    Ok(scan) => {
                        let outcome = state.frames.add_sources(scan.sources);
                        state.frames_run.added(outcome.added);
                        let note = frames_cap_note(outcome.capped, scan.truncated);
                        state.frames_report = None;
                        state.frames_status = if outcome.added == 0 {
                            if note.is_empty() {
                                format!("No video sources in {}", path.display())
                            } else {
                                format!("No sources added from {}{}", path.display(), note)
                            }
                        } else if note.is_empty() {
                            // Another scan is still in flight; otherwise the
                            // live source count carries the result.
                            if state.frames_pending_scans > 0 {
                                "Scanning folder…".to_owned()
                            } else {
                                String::new()
                            }
                        } else {
                            format!(
                                "{} source(s) added from {}{}",
                                outcome.added,
                                path.display(),
                                note
                            )
                        };
                    }
                    Err(error) => {
                        if state.frames_running {
                            state.status_notice =
                                Some(StatusNotice::new(NoticeSource::FramesScan, error));
                        } else {
                            state.frames_status = error;
                        }
                    }
                }
            }
            Task::none()
        }
        Message::FramesPickOutput => pick_folder_task(Message::FramesOutputPicked),
        Message::FramesAddSource(path) => {
            if frames::is_source_candidate(&path) {
                let outcome = state.frames.add_sources([path.clone()]);
                state.frames_run.added(outcome.added);
                state.frames_report = None;
                state.frames_status = if outcome.capped > 0 {
                    format!(
                        "Frames source limit reached ({}): {} dropped",
                        frames::MAX_SOURCES,
                        outcome.capped
                    )
                } else {
                    // The live source count in the status bar carries this.
                    String::new()
                };
            } else {
                state.frames_status = format!("Not a video or animated source: {}", path.display());
            }
            Task::none()
        }
        Message::FramesOutputPicked(Some(path)) => {
            state.frames.output_dir = path.to_string_lossy().into_owned();
            // The text is for display only; execution uses the native path so
            // whitespace and non-UTF-8 names are not lost or trimmed.
            state.frames.picked_output_dir = Some(path.clone());
            state.frames_report = None;
            state.frames_status = format!("Frames output: {}", path.display());
            Task::none()
        }
        Message::FramesOutputText(value) => {
            state.frames.output_dir = value;
            // A typed path replaces the picker result entirely.
            state.frames.picked_output_dir = None;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesToggleSubdir(enabled) => {
            state.frames.per_source_subdir = enabled;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetFormat(format) => {
            state.frames.set_format(format);
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetCompression(choice) => {
            state.frames.compression = choice;
            if choice == FramesCompressionChoice::Lossless {
                // Lossless and quality are mutually exclusive; keep the draft
                // legal instead of silently ignoring typed quality.
                state.frames.quality.clear();
            } else if choice == FramesCompressionChoice::Lossy
                && state.frames.quality.trim().is_empty()
            {
                // Lossless clears quality; returning to Lossy must not leave an
                // empty field that would fail validation.
                "80".clone_into(&mut state.frames.quality);
            }
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetQuality(value) => {
            state.frames.quality = value;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetSelection(selection) => {
            state.frames.selection = selection;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetFps(value) => {
            state.frames.fps = value;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetEvery(value) => {
            state.frames.every = value;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetStart(value) => {
            state.frames.start = value;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetEnd(value) => {
            state.frames.end = value;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetThreadChoice(choice) => {
            state.frames.threads = choice;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetThreadsValue(value) => {
            state.frames.threads_value = value;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesSetBackend(choice) => {
            state.frames.backend = choice;
            state.frames_report = None;
            Task::none()
        }
        Message::FramesRemoveSource(index) => {
            if state.frames.remove_source(index) {
                state.frames_run.removed(index);
                remove_workspace_index(&mut state.frames_selected, &mut state.frames_anchor, index);
                state.frames_report = None;
                // The live source count in the status bar reflects the removal.
                state.frames_status.clear();
            }
            Task::none()
        }
        Message::FramesSelectRow(index) => {
            let len = state.frames.sources.len();
            select_workspace_row(
                &mut state.frames_selected,
                &mut state.frames_anchor,
                state.modifiers,
                index,
                len,
            );
            Task::none()
        }
        Message::FramesRemoveSelected => {
            remove_selected_frames(state);
            Task::none()
        }
        Message::FramesClearSources => {
            state.frames.clear_sources();
            state.frames_selected.clear();
            state.frames_anchor = None;
            state.frames_report = None;
            state.frames_run.reset();
            // A finished run's cancelled/completed status must not linger on
            // the newly added sources; a running extraction keeps its state.
            if !state.frames_running {
                state.frames_cancelled = false;
                state.frames_progress = 0.0;
            }
            // Invalidate a folder scan already in flight: its result must not
            // repopulate the list the user just emptied.
            state.frames_folder_generation = state.frames_folder_generation.wrapping_add(1);
            state.frames_pending_scans = 0;
            // The status bar now derives the empty-list prompt from live state.
            state.frames_status.clear();
            Task::none()
        }
        Message::FramesStart => {
            if state.frames_running {
                "Frame extraction is already running".clone_into(&mut state.frames_status);
                return Task::none();
            }
            if state.frames_pending_scans > 0 {
                "Wait for folder scan to finish before extracting"
                    .clone_into(&mut state.frames_status);
                return Task::none();
            }
            if let Err(error) = state.frames.validate() {
                format!("Invalid frames options: {error}").clone_into(&mut state.frames_status);
                return Task::none();
            }
            // A new run starts a fresh notice lifecycle.
            state.status_notice = None;
            state.frames_running = true;
            state.frames_cancelled = false;
            state.frames_report = None;
            state.frames_progress = 0.0;
            state.frames_run.begin(state.frames.sources.len());
            state.frames_observer = GuiExecutionObserver::new();
            "Extracting frames…".clone_into(&mut state.frames_status);
            frames_execution_task(state.frames_observer.clone(), state.frames.clone())
        }
        Message::FramesCancel => {
            if state.frames_running {
                state.frames_cancelled = true;
                state.frames_observer.cancel();
                "Cancelling frame extraction…".clone_into(&mut state.frames_status);
            }
            Task::none()
        }
        Message::FramesFinished(result) => {
            state.frames_running = false;
            // The run is over: its interim cancel flag must not outlive it.
            state.frames_cancelled = false;
            match result {
                Ok(report) => {
                    state.frames_run.outcome = Some(WorkspaceRunOutcome::Completed);
                    state.frames_progress = 1.0;
                    state.frames_status = report.summary();
                    state.frames_report = Some(report);
                }
                Err(WorkspaceRunError::Cancelled) => {
                    state.frames_run.outcome = Some(WorkspaceRunOutcome::Cancelled);
                    state.frames_progress = 0.0;
                    state.frames_report = None;
                    "Frames extraction cancelled".clone_into(&mut state.frames_status);
                }
                Err(WorkspaceRunError::Failed(error)) => {
                    state.frames_run.outcome = Some(WorkspaceRunOutcome::Failed);
                    state.frames_progress = 0.0;
                    state.frames_report = None;
                    state.frames_status = format!("Frames failed: {error}");
                }
            }
            Task::none()
        }
        Message::StackAddFiles => pick_files_with_task(Message::StackFilesPicked),
        Message::StackFilesPicked(Some(paths)) => {
            let accepted: Vec<PathBuf> = paths
                .into_iter()
                .filter(|path| stack::is_image_candidate(path))
                .collect();
            let seq = take_stack_intake_seq(state);
            state
                .stack_intake_pending
                .insert(seq, PendingStackIntake::Files(accepted));
            drain_stack_intake(state);
            Task::none()
        }
        Message::StackAddFolder => pick_folder_task(Message::StackFolderPicked),
        Message::StackFolderPicked(Some(path)) => {
            let seq = take_stack_intake_seq(state);
            queue_stack_folder(state, path, seq)
        }
        Message::StackFolderScanned {
            generation,
            seq,
            path,
            scanned,
        } => {
            // Clear bumps the generation; its intake cut also moves `next`
            // past every outstanding seq, so both checks skip stale results.
            if generation == state.stack_folder_generation && seq >= state.stack_intake_next {
                state
                    .stack_intake_pending
                    .insert(seq, PendingStackIntake::Folder { path, scanned });
                drain_stack_intake(state);
            }
            Task::none()
        }
        Message::StackAddSource(path) => {
            if stack::is_image_candidate(&path) {
                let seq = take_stack_intake_seq(state);
                state
                    .stack_intake_pending
                    .insert(seq, PendingStackIntake::Files(vec![path]));
                drain_stack_intake(state);
            } else if state.stack_running {
                // Encoding owns the status line; keep the reason visible.
                state.status_notice = Some(StatusNotice::new(
                    NoticeSource::StackIntake,
                    format!("Not an image: {}", path.display()),
                ));
            } else {
                state.stack_status = format!("Not an image: {}", path.display());
            }
            Task::none()
        }
        Message::StackTargetText(value) => {
            state.stack.target = value;
            // A typed destination replaces the picker result; it must not keep
            // resolving through the old native path.
            state.stack.picked_target = None;
            state.stack_report = None;
            // A typed destination is explicit; only picker results need the
            // extension-rewrite guard at Start.
            state.stack_picked_target = None;
            Task::none()
        }
        Message::StackPickTargetFile => save_file_task(
            format!("stack.{}", state.stack.container.extension()),
            Message::StackTargetFilePicked,
        ),
        Message::StackTargetFilePicked(Some(path)) => {
            state.stack.target = path.to_string_lossy().into_owned();
            // Install the native path before `set_container`: extension sync
            // must edit this PathBuf directly instead of the lossy text.
            state.stack.picked_target = Some(path.clone());
            state.stack.set_container(state.stack.container);
            // Remember the path the user actually chose: `set_container` may
            // have silently rewritten its extension to match the container.
            state.stack_picked_target = Some(path.clone());
            state.stack_report = None;
            state.stack_status = format!("Stack output: {}", path.display());
            Task::none()
        }
        Message::StackPickTargetFolder => pick_folder_task(Message::StackTargetFolderPicked),
        Message::StackTargetFolderPicked(Some(path)) => {
            // `set_target_folder` stores the generated file as a native PathBuf,
            // so a folder name with trailing spaces or non-UTF-8 bytes survives.
            state.stack.set_target_folder(&path);
            // The generated file inside the folder is the confirmed target.
            state.stack_picked_target = state.stack.resolve_target().ok();
            state.stack_report = None;
            state.stack_status = format!("Stack output: {}", path.display());
            Task::none()
        }
        Message::StackMoveUp(index) => {
            state.stack.move_up(index);
            if index > 0 && index < state.stack.sources.len() {
                state.stack_run.swapped(index, index - 1);
                swap_workspace_selection(
                    &mut state.stack_selected,
                    &mut state.stack_anchor,
                    index,
                    index - 1,
                );
            }
            state.stack_report = None;
            Task::none()
        }
        Message::StackMoveDown(index) => {
            state.stack.move_down(index);
            if index.saturating_add(1) < state.stack.sources.len() {
                state.stack_run.swapped(index, index + 1);
                swap_workspace_selection(
                    &mut state.stack_selected,
                    &mut state.stack_anchor,
                    index,
                    index + 1,
                );
            }
            state.stack_report = None;
            Task::none()
        }
        Message::StackSelectRow(index) => {
            let len = state.stack.sources.len();
            select_workspace_row(
                &mut state.stack_selected,
                &mut state.stack_anchor,
                state.modifiers,
                index,
                len,
            );
            Task::none()
        }
        Message::StackRemoveSelected => {
            remove_selected_stack(state);
            Task::none()
        }
        Message::StackRemoveSource(index) => {
            if state.stack.remove(index) {
                state.stack_run.removed(index);
                remove_workspace_index(&mut state.stack_selected, &mut state.stack_anchor, index);
                state.stack_report = None;
                // The live frame count in the status bar reflects the removal.
                state.stack_status.clear();
            }
            Task::none()
        }
        Message::StackClearSources => {
            state.stack.clear();
            state.stack_selected.clear();
            state.stack_anchor = None;
            state.stack_report = None;
            state.stack_run.reset();
            // A finished run's cancelled/completed status must not linger on
            // the newly added frames; a running encode keeps its state.
            if !state.stack_running {
                state.stack_cancelled = false;
                state.stack_progress = 0.0;
            }
            state.stack_folder_generation = state.stack_folder_generation.wrapping_add(1);
            // Drop every intake still in flight: pending results must not land
            // after the clear, and no old seq may block future commits.
            state.stack_intake_pending.clear();
            state.stack_intake_next = state.stack_intake_seq;
            // The status bar now derives the empty-list prompt from live state.
            state.stack_status.clear();
            Task::none()
        }
        Message::StackSetContainer(container) => {
            state.stack.set_container(container);
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetCodec(codec) => {
            state.stack.set_codec(codec);
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetRate(rate) => {
            match state.stack.set_rate(rate) {
                Ok(()) => state.stack_report = None,
                Err(error) => {
                    if state.stack_running {
                        state.status_notice =
                            Some(StatusNotice::new(NoticeSource::StackIntake, error));
                    } else {
                        state.stack_status = error;
                    }
                }
            }
            Task::none()
        }
        Message::StackSetFps(value) => {
            state.stack.fps = value;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetQuality(value) => {
            state.stack.quality = value;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetBitrate(value) => {
            state.stack.bitrate = value;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetLoop(mode) => {
            state.stack.loop_mode = mode;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetLoopTimes(value) => {
            state.stack.loop_times = value;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetThreadChoice(choice) => {
            state.stack.threads = choice;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetThreadsValue(value) => {
            state.stack.threads_value = value;
            state.stack_report = None;
            Task::none()
        }
        Message::StackSetBackend(choice) => {
            state.stack.backend = choice;
            state.stack_report = None;
            if choice == StackBackendChoice::Nvenc && !state.badge.is_nvenc_ready() {
                state.stack_status = state.badge.detail();
            }
            Task::none()
        }
        Message::StackStart => {
            if state.stack_running {
                "Stack encoding is already running".clone_into(&mut state.stack_status);
                return Task::none();
            }
            // A pending folder scan or file batch can still change the frame
            // list; encoding now would clone an incomplete draft.
            if state.stack_intake_next != state.stack_intake_seq {
                "Wait for folder intake to finish before encoding"
                    .clone_into(&mut state.stack_status);
                return Task::none();
            }
            if let Err(error) = state.stack.validate() {
                format!("Invalid stack options: {error}").clone_into(&mut state.stack_status);
                return Task::none();
            }
            // Stack holds explicit image files only: folders are expanded by the
            // bounded intake path. A source that became a directory must never
            // reach the probe's unbounded singleton-directory scan.
            if let Some(directory) = state.stack.sources.iter().find(|source| source.is_dir()) {
                format!(
                    "Stack source '{}' is now a directory — add its images with Add folder",
                    directory.display()
                )
                .clone_into(&mut state.stack_status);
                return Task::none();
            }
            // `set_container` syncs the extension of a picked target. Refuse to
            // start when that rewrite points at an existing file the user never
            // confirmed, instead of silently replacing it on success.
            if let Some(picked) = &state.stack_picked_target
                && let Ok(resolved) = state.stack.resolve_target()
                && resolved != *picked
                && resolved.exists()
            {
                format!(
                    "Stack output '{}' already exists; picked destination '{}' resolved to a different file — choose a fresh destination",
                    resolved.display(),
                    picked.display()
                )
                .clone_into(&mut state.stack_status);
                return Task::none();
            }
            // A new run starts a fresh notice lifecycle.
            state.status_notice = None;
            state.stack_running = true;
            state.stack_cancelled = false;
            state.stack_report = None;
            state.stack_progress = 0.0;
            state.stack_run.begin(state.stack.sources.len());
            state.stack_observer = GuiExecutionObserver::new();
            "Encoding stack…".clone_into(&mut state.stack_status);
            stack_execution_task(state.stack_observer.clone(), state.stack.clone())
        }
        Message::StackCancel => {
            if state.stack_running {
                state.stack_cancelled = true;
                state.stack_observer.cancel();
                "Cancelling stack encoding…".clone_into(&mut state.stack_status);
            }
            Task::none()
        }
        Message::StackFinished(result) => {
            state.stack_running = false;
            // The run is over: its interim cancel flag must not outlive it.
            state.stack_cancelled = false;
            match result {
                Ok(report) => {
                    state.stack_run.outcome = Some(WorkspaceRunOutcome::Completed);
                    state.stack_progress = 1.0;
                    state.stack_status = report.summary();
                    state.stack_report = Some(report);
                }
                Err(WorkspaceRunError::Cancelled) => {
                    state.stack_run.outcome = Some(WorkspaceRunOutcome::Cancelled);
                    state.stack_progress = 0.0;
                    state.stack_report = None;
                    "Stack encoding cancelled".clone_into(&mut state.stack_status);
                }
                Err(WorkspaceRunError::Failed(error)) => {
                    state.stack_run.outcome = Some(WorkspaceRunOutcome::Failed);
                    state.stack_progress = 0.0;
                    state.stack_report = None;
                    state.stack_status = format!("Stack failed: {error}");
                }
            }
            Task::none()
        }
    }
}

/// Keyboard events for the queue: live modifier tracking for click semantics,
/// plus Delete/Backspace removal of selected rows. The removal branch is
/// guarded by `Status::Ignored` so typing or deleting in any text input never
/// touches the queue.
#[allow(
    clippy::needless_pass_by_value,
    reason = "iced::event::listen_with requires the event handler to take the event by value"
)]
fn on_keyboard_event(
    event: iced::Event,
    status: iced::event::Status,
    _id: window::Id,
) -> Option<Message> {
    match event {
        iced::Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
            Some(Message::ModifiersChanged(modifiers))
        }
        iced::Event::Keyboard(keyboard::Event::KeyPressed { key, .. })
            if status == iced::event::Status::Ignored
                && matches!(
                    key,
                    keyboard::Key::Named(
                        keyboard::key::Named::Delete | keyboard::key::Named::Backspace
                    )
                ) =>
        {
            Some(Message::QueueDeleteSelected)
        }
        _ => None,
    }
}

/// Live cursor tracking for the column-resize handles.
///
/// The subscription is always installed: a press carries no position, so the
/// cursor position has to be known before the button goes down. The event that
/// moved the pointer onto the handle happens before the handle's hover
/// message exists, so a subscription that starts with the hover would miss it.
#[allow(
    clippy::needless_pass_by_value,
    reason = "iced::event::listen_with requires the event handler to take the event by value"
)]
fn on_pointer_event(
    event: iced::Event,
    _status: iced::event::Status,
    _id: window::Id,
) -> Option<Message> {
    match event {
        iced::Event::Mouse(iced::mouse::Event::CursorMoved { position }) => {
            Some(Message::PointerMoved { x: position.x })
        }
        iced::Event::Mouse(iced::mouse::Event::ButtonReleased(iced::mouse::Button::Left)) => {
            Some(Message::ColumnResizeEnd)
        }
        _ => None,
    }
}

/// Window drag-and-drop, keyboard selection/removal events, live column-resize
/// tracking, window resizes, and an 80 ms progress timer for any running
/// surface.
pub fn subscription(state: &Gui) -> Subscription<Message> {
    let drops = window::events().filter_map(|(_id, event)| match event {
        window::Event::FileHovered(path) => Some(Message::FileHovered(path)),
        window::Event::FileDropped(path) => Some(Message::FileDropped(path)),
        window::Event::FilesHoveredLeft => Some(Message::HoverLeft),
        _ => None,
    });
    let resizes = window::resize_events().map(|(_, size)| Message::WindowResized {
        width: size.width,
        height: size.height,
    });
    let mut subscriptions = vec![
        drops,
        resizes,
        iced::event::listen_with(on_keyboard_event),
        // Always on: the press event carries no position, so the cursor
        // position must already be known when the button goes down.
        iced::event::listen_with(on_pointer_event),
    ];
    if state.running || state.frames_running || state.stack_running {
        let ticks = iced::time::every(TICK_INTERVAL).map(|_| Message::Tick);
        subscriptions.push(ticks);
    }
    Subscription::batch(subscriptions)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FormatPickerEntry {
    format: TargetFormat,
    scope: JobMediaKind,
}

impl std::fmt::Display for FormatPickerEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.format.label_for(self.scope))
    }
}

/// Semantic foreground tint for monochrome SVG icons.
///
/// The tint always matches the label next to the icon, which is what keeps the
/// Start play triangle readable on the accent fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IconTint {
    /// Default light foreground on dark surfaces.
    Neutral,
    /// Secondary / disabled foreground.
    Muted,
    /// COSMIC accent for active and selected states only.
    Accent,
    /// Dark foreground on an accent-filled primary button.
    OnPrimary,
    /// Error foreground on the neutral danger button.
    OnDanger,
    /// Warm warning foreground for extraction notices.
    Warning,
}

impl IconTint {
    const fn color(self) -> iced::Color {
        match self {
            Self::Neutral => theme::TEXT,
            Self::Muted => theme::MUTED,
            Self::Accent => theme::ACCENT,
            Self::OnPrimary => theme::SELECTED_TEXT,
            Self::OnDanger => theme::ERROR,
            Self::Warning => theme::WARNING,
        }
    }
}

fn icon(bytes: &'static [u8], tint: IconTint) -> Element<'static, Message> {
    svg(svg::Handle::from_memory(bytes))
        .width(Length::Fixed(18.0))
        .height(Length::Fixed(18.0))
        .style(theme::icon(tint.color()))
        .into()
}

/// The shared COSMIC scrollbar configuration for every vertical scrollable.
fn vertical_scrollbar() -> scrollable::Direction {
    scrollable::Direction::Vertical(
        scrollable::Scrollbar::new()
            .width(SCROLLBAR_WIDTH)
            .scroller_width(SCROLLBAR_WIDTH - 2.0)
            .margin(SCROLLBAR_MARGIN)
            .spacing(SCROLLBAR_SPACING),
    )
}

/// Small monochrome status glyph for the table's Status column.
fn status_icon(bytes: &'static [u8], color: iced::Color) -> Element<'static, Message> {
    svg(svg::Handle::from_memory(bytes))
        .width(Length::Fixed(13.0))
        .height(Length::Fixed(13.0))
        .style(theme::icon(color))
        .into()
}

/// Readable dark tooltip showing the full untruncated text of a cell.
fn full_text_tooltip(content: String) -> container::Container<'static, Message> {
    container(text(content).size(12).color(theme::TEXT))
        .padding(8)
        .max_width(360.0)
        .style(theme::tooltip_box)
}

/// One fixed-width, clipped, strictly single-line table cell.
///
/// The cell always carries the full-text tooltip: the truncation budget counts
/// characters at an average glyph width, so a short name of wide glyphs (CJK
/// filenames) can be clipped without the estimate noticing. The renderer
/// decides whether the text fits, so the tooltip must not depend on the
/// estimate.
fn truncated_cell(
    content: String,
    width: f32,
    font_size: f32,
    color: iced::Color,
    middle: bool,
) -> Element<'static, Message> {
    let max_chars = max_chars_for_width(width, font_size, 8.0);
    let shown = if middle {
        truncate_middle(&content, max_chars)
    } else {
        truncate_end(&content, max_chars)
    };
    let cell = container(
        text(shown)
            .size(font_size)
            .color(color)
            .wrapping(text::Wrapping::None),
    )
    .width(Length::Fixed(width))
    .clip(true)
    .padding([0, 4]);
    tooltip(
        cell,
        full_text_tooltip(content),
        tooltip::Position::FollowCursor,
    )
    .into()
}

/// Icon, label and color of the Status column, derived purely from the job so
/// the mapping stays headless-testable.
fn status_presentation(
    job: &JobEntry,
    selected: bool,
    running_label: Option<&str>,
) -> (&'static [u8], String, iced::Color) {
    let tinted = |normal: iced::Color| {
        if selected {
            theme::SELECTED_TEXT
        } else {
            normal
        }
    };
    match &job.status {
        JobStatus::Completed => (icons::CHECK, "Done".to_owned(), tinted(theme::SUCCESS)),
        JobStatus::Failed(_) => (
            icons::STATUS_X,
            job.status.label().to_owned(),
            tinted(theme::ERROR),
        ),
        JobStatus::Cancelled => (
            icons::STATUS_X,
            "Cancelled".to_owned(),
            tinted(theme::ERROR),
        ),
        JobStatus::Queued => (icons::CLOCK, "Queued".to_owned(), tinted(theme::MUTED)),
        JobStatus::Running => (
            icons::CLOCK,
            running_label.map_or_else(
                || {
                    // A freshly started file has no measurable percentage yet:
                    // "Running 0%" would look frozen and wrong.
                    if job.progress == 0 {
                        "Running…".to_owned()
                    } else {
                        format!("Running {}%", job.progress)
                    }
                },
                ToOwned::to_owned,
            ),
            tinted(theme::ACCENT),
        ),
    }
}

/// Status column cell: `[icon] [label]`, with the full failure message on
/// hover when the error text had to be truncated.
fn status_cell(
    job: &JobEntry,
    selected: bool,
    running_label: Option<&str>,
    width: f32,
) -> Element<'static, Message> {
    let (glyph, label, color) = status_presentation(job, selected, running_label);
    let shown = truncate_end(&label, max_chars_for_width(width, 11.0, 26.0));
    let cell = container(
        row![
            status_icon(glyph, color),
            text(shown.clone())
                .size(11)
                .color(color)
                .wrapping(text::Wrapping::None)
        ]
        .spacing(5)
        .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fixed(width))
    .clip(true)
    .padding([0, 4]);
    if matches!(&job.status, JobStatus::Failed(_)) || shown != label {
        tooltip(
            cell,
            full_text_tooltip(label),
            tooltip::Position::FollowCursor,
        )
        .into()
    } else {
        cell.into()
    }
}

/// Invisible spacer matching a header resize handle, so rows line up
/// pixel-for-pixel with the pinned column headers.
fn row_spacer() -> Element<'static, Message> {
    space().width(Length::Fixed(HANDLE_WIDTH)).into()
}

fn rail_item<'a>(
    label: &'static str,
    glyph: &'static [u8],
    active: bool,
    on_press: Message,
) -> Element<'a, Message> {
    let tint = if active {
        IconTint::Accent
    } else {
        IconTint::Neutral
    };
    button(
        row![icon(glyph, tint), text(label).size(14)]
            .spacing(10)
            .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fill)
    .padding([8, 12])
    .on_press(on_press)
    .style(theme::nav_button_style(active))
    .into()
}

fn fx_input<'a>(label: &'static str, field: FxField, value: &'a str) -> Element<'a, Message> {
    column![
        text(label).size(11).color(theme::MUTED),
        text_input("—", value)
            .on_input(move |v| Message::FxInput(field, v))
            .padding([5, 8])
            .size(12)
            .width(Length::Fill)
            .style(theme::text_input_style),
    ]
    .spacing(3)
    .width(Length::Fill)
    .into()
}

/// Real fastconv logo in the header, with the vector mark as a defensive
/// fallback for a corrupt embedded asset (covered as unreachable by tests).
fn brand_mark() -> Element<'static, Message> {
    branding::logo().map_or_else(
        || icon(icons::APP_MARK, IconTint::Neutral),
        |handle| {
            image(handle)
                .height(Length::Fixed(24.0))
                .content_fit(ContentFit::Contain)
                .into()
        },
    )
}

/// Whether the FX drawer applies to the active workspace.
///
/// FX filters are a Convert-only stage: Frames/Stack keep the button visible
/// but disabled (with a tooltip), so the top-bar spacing never shifts.
const fn fx_enabled(tab: WorkspaceTab) -> bool {
    matches!(tab, WorkspaceTab::Convert)
}

/// One neutral top-bar action button.
fn top_bar_button(
    glyph: &'static [u8],
    label: &'static str,
    on_press: Message,
) -> Element<'static, Message> {
    button(
        row![icon(glyph, IconTint::Neutral), text(label).size(13)]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center),
    )
    .padding([7, 10])
    .on_press(on_press)
    .style(theme::tool_button)
    .into()
}

fn top_bar(state: &Gui) -> Element<'_, Message> {
    // Branding plus the three intake actions, all routed by `update` to the
    // active workspace: the same bar works for Convert, Frames and Stack.
    let mut controls = row![
        brand_mark(),
        text("fastconv").size(19).color(theme::TEXT),
        space().width(Length::Fixed(18.0)),
        top_bar_button(icons::ADD_FILES, "Add Files", Message::AddFiles),
        top_bar_button(icons::ADD_FOLDER, "Add Folder", Message::AddFolder),
        top_bar_button(icons::OUTPUT, "Output", Message::ChooseOutput),
        space().width(Length::Fill),
        top_bar_button(icons::SLIDERS, "Encoding", Message::ToggleOptions),
    ]
    .spacing(10)
    .align_y(iced::alignment::Vertical::Center);

    let enabled = fx_enabled(state.workspace_tab);
    let tint = if enabled {
        IconTint::Neutral
    } else {
        IconTint::Muted
    };
    let fx = button(
        row![
            icon(icons::SLIDERS, tint),
            text("FX")
                .size(13)
                .color(if enabled { theme::TEXT } else { theme::MUTED })
        ]
        .spacing(6)
        .align_y(iced::alignment::Vertical::Center),
    )
    .padding([7, 10])
    .on_press_maybe(enabled.then_some(Message::ToggleFx))
    .style(theme::tool_button);
    let fx_control: Element<'_, Message> = if enabled {
        fx.into()
    } else {
        tooltip(
            fx,
            container(
                text("FX filters apply to Convert tabs only")
                    .size(11)
                    .color(theme::TEXT),
            )
            .padding(8)
            .style(theme::tooltip_box),
            tooltip::Position::Bottom,
        )
        .into()
    };
    controls = controls.push(fx_control);

    container(controls)
        .width(Length::Fill)
        .padding([10, 16])
        .style(theme::control)
        .into()
}

/// Compact NVENC badge anchored at the bottom of the sidebar, with a hover
/// tooltip explaining the state. Hidden entirely when neither the hardware
/// nor the build can use NVENC (`Unavailable`).
fn hardware_badge(state: &Gui) -> Option<Element<'static, Message>> {
    if !state.badge.is_visible() {
        return None;
    }
    let style: fn(&Theme) -> container::Style = match &state.badge {
        HardwareBadgeState::NvencReady { .. } => theme::badge_ready,
        HardwareBadgeState::HardwareNotCompiled { .. } => theme::badge_muted,
        HardwareBadgeState::CompiledWithoutHardware { .. } => theme::badge_danger,
        HardwareBadgeState::Unavailable => return None,
    };
    let tooltip_text = state.badge.tooltip()?;
    let text_color = if state.badge.is_nvenc_ready() {
        theme::SELECTED_TEXT
    } else if matches!(
        state.badge,
        HardwareBadgeState::CompiledWithoutHardware { .. }
    ) {
        theme::ERROR
    } else {
        theme::MUTED
    };
    Some(
        tooltip(
            container(text(state.badge.label()).size(11).color(text_color))
                .padding([4, 9])
                .style(style),
            container(text(tooltip_text).size(11).color(theme::TEXT))
                .padding(8)
                .max_width(280.0)
                .style(theme::tooltip_box),
            tooltip::Position::Top,
        )
        .into(),
    )
}

/// Chevron shown by the compact Hardware sidebar toggle.
#[must_use]
const fn hardware_toggle_chevron(open: bool) -> &'static str {
    if open { "▾" } else { "▸" }
}

fn sidebar(state: &Gui) -> Element<'_, Message> {
    // Navigation scrolls so the rail stays usable in short windows, while the
    // hardware card and badge stay anchored at the bottom.
    let navigation = scrollable(
        column![
            rail_item(
                "Queue",
                icons::QUEUE,
                state.workspace_tab == WorkspaceTab::Convert && state.filter == SidebarFilter::All,
                Message::SetFilter(SidebarFilter::All)
            ),
            rail_item(
                "Video",
                icons::VIDEO,
                state.workspace_tab == WorkspaceTab::Convert
                    && state.filter == SidebarFilter::Video,
                Message::SetFilter(SidebarFilter::Video)
            ),
            rail_item(
                "Images",
                icons::IMAGE,
                state.workspace_tab == WorkspaceTab::Convert
                    && state.filter == SidebarFilter::Image,
                Message::SetFilter(SidebarFilter::Image)
            ),
            rail_item(
                "Audio",
                icons::AUDIO,
                state.workspace_tab == WorkspaceTab::Convert
                    && state.filter == SidebarFilter::Audio,
                Message::SetFilter(SidebarFilter::Audio)
            ),
            rule::horizontal(1).style(theme::rule_style),
            rail_item(
                "Frames",
                icons::FRAMES,
                state.workspace_tab == WorkspaceTab::Frames,
                Message::SetWorkspaceTab(WorkspaceTab::Frames)
            ),
            rail_item(
                "Stack",
                icons::STACK,
                state.workspace_tab == WorkspaceTab::Stack,
                Message::SetWorkspaceTab(WorkspaceTab::Stack)
            ),
        ]
        .spacing(9),
    )
    .height(Length::Fill)
    .direction(vertical_scrollbar())
    .style(theme::scrollable_style);

    // Compact single-row toggle: the hardware details live in the inspector
    // drawer (and the host/budget summary in its hover tooltip), never as
    // wrapped multi-line text inside the sidebar button.
    let hardware_toggle = tooltip(
        button(
            row![
                text("Hardware").size(12).color(theme::MUTED),
                space().width(Length::Fill),
                text(hardware_toggle_chevron(state.hw_open))
                    .size(11)
                    .color(theme::ACCENT),
            ]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center),
        )
        .on_press(Message::ToggleHardware)
        .padding([6, 8])
        .width(Length::Fill)
        .style(theme::tool_button),
        container(
            column![
                text(&state.host_info).size(11).color(theme::TEXT),
                text(&state.budget_info).size(11).color(theme::MUTED),
            ]
            .spacing(2),
        )
        .padding(8)
        .max_width(280.0)
        .style(theme::tooltip_box),
        tooltip::Position::Top,
    );

    let mut rail = column![
        navigation,
        rule::horizontal(1).style(theme::rule_style),
        hardware_toggle,
    ]
    .spacing(9);
    if let Some(badge) = hardware_badge(state) {
        rail = rail.push(badge);
    }

    container(rail.padding(12))
        .width(Length::Fixed(SIDEBAR_WIDTH))
        .height(Length::Fill)
        .style(theme::sidebar)
        .into()
}

/// Foreground tint shared by the Start play icon and its label.
const fn start_tint(can_start: bool) -> IconTint {
    if can_start {
        IconTint::OnPrimary
    } else {
        IconTint::Muted
    }
}

/// Primary Start/Cancel control shared by every workspace toolbar.
fn workspace_start_button(
    running: bool,
    can_start: bool,
    start: Message,
    cancel: Message,
) -> Element<'static, Message> {
    if running {
        button(
            row![
                icon(icons::CANCEL, IconTint::OnDanger),
                text("Cancel").size(13)
            ]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center),
        )
        .on_press(cancel)
        .padding([7, 14])
        .style(theme::danger_button)
        .into()
    } else {
        let tint = start_tint(can_start);
        button(
            row![
                icon(icons::PLAY, tint),
                text("Start").size(13).color(tint.color())
            ]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center),
        )
        .padding([7, 14])
        .on_press_maybe(can_start.then_some(start))
        .style(theme::start_button)
        .into()
    }
}

/// Short validation reason beside a disabled Start button.
///
/// While the options drawer is closed the pill that normally carries the
/// error is not visible, so a disabled Start would give no reason at all.
fn start_hint(error: &str) -> Element<'static, Message> {
    tooltip(
        text(truncate_end(error, 48))
            .size(11)
            .color(theme::ERROR)
            .wrapping(text::Wrapping::None),
        full_text_tooltip(error.to_owned()),
        tooltip::Position::FollowCursor,
    )
    .into()
}

/// `Remove` / `Remove (N)` danger control shared by every toolbar.
fn workspace_remove_button(count: usize, message: Message) -> Element<'static, Message> {
    let label = if count > 1 {
        format!("Remove ({count})")
    } else {
        "Remove".to_owned()
    };
    button(
        row![
            icon(icons::REMOVE, IconTint::OnDanger),
            text(label).size(13)
        ]
        .spacing(6)
        .align_y(iced::alignment::Vertical::Center),
    )
    .on_press_maybe((count > 0).then_some(message))
    .padding([7, 14])
    .style(theme::danger_button)
    .into()
}

/// Clear danger control shared by every toolbar.
fn workspace_clear_button(message: Message) -> Element<'static, Message> {
    button(
        row![
            icon(icons::CLEAR, IconTint::OnDanger),
            text("Clear").size(13)
        ]
        .spacing(6)
        .align_y(iced::alignment::Vertical::Center),
    )
    .on_press(message)
    .padding([7, 14])
    .style(theme::danger_button)
    .into()
}

/// Workspace action toolbar: the Convert job actions or the Frames/Stack
/// source actions, in the same `theme::control` card.
fn workspace_toolbar(state: &Gui) -> Element<'_, Message> {
    match state.workspace_tab {
        WorkspaceTab::Convert => convert_toolbar(state),
        WorkspaceTab::Frames => frames_toolbar(state),
        WorkspaceTab::Stack => stack_toolbar(state),
    }
}

fn frames_toolbar(state: &Gui) -> Element<'_, Message> {
    let draft = &state.frames;
    let mut left = row![
        text("Format").size(13).color(theme::MUTED),
        pick_list(
            frames::OUTPUT_FORMATS.to_vec(),
            Some(draft.format),
            Message::FramesSetFormat
        )
        .style(theme::pick_list_style)
        .width(Length::Fixed(95.0)),
        text("Selection").size(13).color(theme::MUTED),
        pick_list(
            FramesSelectionChoice::ALL.to_vec(),
            Some(draft.selection),
            Message::FramesSetSelection
        )
        .style(theme::pick_list_style)
        .width(Length::Fixed(115.0)),
    ]
    .spacing(8)
    .align_y(iced::alignment::Vertical::Center);
    match draft.selection {
        FramesSelectionChoice::TargetFps => {
            left = left.push(text("FPS").size(13).color(theme::MUTED)).push(
                text_input("30", &draft.fps)
                    .on_input(Message::FramesSetFps)
                    .padding([5, 8])
                    .size(12)
                    .width(Length::Fixed(60.0))
                    .style(theme::text_input_style),
            );
        }
        FramesSelectionChoice::Every => {
            left = left.push(text("Every").size(13).color(theme::MUTED)).push(
                text_input("2", &draft.every)
                    .on_input(Message::FramesSetEvery)
                    .padding([5, 8])
                    .size(12)
                    .width(Length::Fixed(60.0))
                    .style(theme::text_input_style),
            );
        }
        FramesSelectionChoice::All => {}
    }
    left = left
        .push(text("Backend").size(13).color(theme::MUTED))
        .push(
            pick_list(
                FramesBackendChoice::ALL.to_vec(),
                Some(draft.backend),
                Message::FramesSetBackend,
            )
            .style(theme::pick_list_style)
            .width(Length::Fixed(86.0)),
        );
    let options_error = frames_options_error(draft);
    let can_start =
        state.frames_pending_scans == 0 && !draft.sources.is_empty() && options_error.is_none();
    let mut actions = row![
        workspace_start_button(
            state.frames_running,
            can_start,
            Message::FramesStart,
            Message::FramesCancel,
        ),
        workspace_remove_button(state.frames_selected.len(), Message::FramesRemoveSelected),
        workspace_clear_button(Message::FramesClearSources),
    ]
    .spacing(12)
    .align_y(iced::alignment::Vertical::Center);
    if !state.frames_running
        && !state.options_open
        && let Some(error) = &options_error
    {
        actions = actions.push(start_hint(error));
    }
    let body: Element<'_, Message> = if toolbar_wraps(state.window_width) {
        column![
            left,
            row![space().width(Length::Fill), actions].align_y(iced::alignment::Vertical::Center),
        ]
        .spacing(8)
        .width(Length::Fill)
        .into()
    } else {
        row![left, space().width(Length::Fill), actions]
            .spacing(12)
            .align_y(iced::alignment::Vertical::Center)
            .into()
    };
    container(body)
        .width(Length::Fill)
        .padding([9, 12])
        .style(theme::control)
        .into()
}

fn stack_toolbar(state: &Gui) -> Element<'_, Message> {
    let draft = &state.stack;
    let intake_settled = state.stack_intake_next == state.stack_intake_seq;
    let options_error = stack_options_error(draft);
    let can_start = intake_settled && !draft.sources.is_empty() && options_error.is_none();
    let selectors = row![
        text("Format").size(13).color(theme::MUTED),
        pick_list(
            VideoContainerFormat::ALL.to_vec(),
            Some(draft.container),
            Message::StackSetContainer
        )
        .style(theme::pick_list_style)
        .width(Length::Fixed(95.0)),
        text("FPS").size(13).color(theme::MUTED),
        text_input("15", &draft.fps)
            .on_input(Message::StackSetFps)
            .padding([5, 8])
            .size(12)
            .width(Length::Fixed(60.0))
            .style(theme::text_input_style),
        text("Backend").size(13).color(theme::MUTED),
        pick_list(
            StackBackendChoice::ALL.to_vec(),
            Some(draft.backend),
            Message::StackSetBackend
        )
        .style(theme::pick_list_style)
        .width(Length::Fixed(86.0)),
    ]
    .spacing(8)
    .align_y(iced::alignment::Vertical::Center);
    let mut actions = row![
        workspace_start_button(
            state.stack_running,
            can_start,
            Message::StackStart,
            Message::StackCancel,
        ),
        workspace_remove_button(state.stack_selected.len(), Message::StackRemoveSelected),
        workspace_clear_button(Message::StackClearSources),
    ]
    .spacing(12)
    .align_y(iced::alignment::Vertical::Center);
    if !state.stack_running
        && !state.options_open
        && let Some(error) = &options_error
    {
        actions = actions.push(start_hint(error));
    }
    let body: Element<'_, Message> = if toolbar_wraps(state.window_width) {
        column![
            selectors,
            row![space().width(Length::Fill), actions].align_y(iced::alignment::Vertical::Center),
        ]
        .spacing(8)
        .width(Length::Fill)
        .into()
    } else {
        row![selectors, space().width(Length::Fill), actions]
            .spacing(12)
            .align_y(iced::alignment::Vertical::Center)
            .into()
    };
    container(body)
        .width(Length::Fill)
        .padding([9, 12])
        .style(theme::control)
        .into()
}

/// Target format picker, carrying the extraction marker when the selected
/// video target drops the video track.
fn target_format_control(state: &Gui) -> Element<'_, Message> {
    let format_scope = state.active_format_scope();
    let format_options: Vec<FormatPickerEntry> = state
        .available_formats()
        .iter()
        .map(|&format| FormatPickerEntry {
            format,
            scope: format_scope,
        })
        .collect();
    let selected_format = FormatPickerEntry {
        format: state.format_for_kind(format_scope),
        scope: format_scope,
    };
    let target_picker = pick_list(format_options, Some(selected_format), |entry| {
        Message::SetFormat(entry.format)
    })
    .style(theme::pick_list_style)
    .width(Length::Fixed(TARGET_FORMAT_PICKER_WIDTH));
    if state.is_video_audio_extraction_active() {
        row![target_picker, icon(icons::AUDIO, IconTint::Warning),]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center)
            .into()
    } else {
        target_picker.into()
    }
}

fn convert_toolbar(state: &Gui) -> Element<'_, Message> {
    container(
        row![
            text(state.format_picker_label())
                .size(13)
                .color(theme::MUTED),
            target_format_control(state),
            text("Backend").size(13).color(theme::MUTED),
            pick_list(
                supported_backend_choices(),
                Some(state.backend),
                Message::SetBackend
            )
            .style(theme::pick_list_style)
            .width(Length::Fixed(95.0)),
            space().width(Length::Fill),
            if state.running {
                button(
                    row![
                        icon(icons::CANCEL, IconTint::OnDanger),
                        text("Cancel").size(13)
                    ]
                    .spacing(6)
                    .align_y(iced::alignment::Vertical::Center),
                )
                .on_press(Message::Cancel)
                .padding([7, 14])
                .style(theme::danger_button)
            } else {
                let can_start = state.can_start();
                let tint = start_tint(can_start);
                button(
                    row![
                        icon(icons::PLAY, tint),
                        text("Start").size(13).color(tint.color())
                    ]
                    .spacing(6)
                    .align_y(iced::alignment::Vertical::Center),
                )
                .padding([7, 14])
                .on_press_maybe(can_start.then_some(Message::Start))
                .style(theme::start_button)
            },
            {
                let removable = state.removable_selected_count();
                let label = if removable > 1 {
                    format!("Remove ({removable})")
                } else {
                    "Remove".to_owned()
                };
                button(
                    row![
                        icon(icons::REMOVE, IconTint::OnDanger),
                        text(label).size(13)
                    ]
                    .spacing(6)
                    .align_y(iced::alignment::Vertical::Center),
                )
                .on_press_maybe((removable > 0).then_some(Message::RemoveSelected))
                .padding([7, 14])
                .style(theme::danger_button)
            },
            button(
                row![
                    icon(icons::CLEAR, IconTint::OnDanger),
                    text("Clear").size(13)
                ]
                .spacing(6)
                .align_y(iced::alignment::Vertical::Center),
            )
            .on_press(Message::Clear)
            .padding([7, 14])
            .style(theme::danger_button),
        ]
        .spacing(12)
        .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fill)
    .padding([9, 12])
    .style(theme::control)
    .into()
}

/// One file-manager-style job row. Cells share the exact widths and handle
/// spacers of the pinned header row, so they stay aligned while resizing.
fn table_row(
    widths: &[f32; COLUMN_COUNT],
    job: &JobEntry,
    selected: bool,
    running_label: Option<&str>,
) -> Element<'static, Message> {
    let row_style = theme::row_style(selected, false);
    let tint = if selected {
        theme::SELECTED_TEXT
    } else {
        theme::TEXT
    };
    let muted = if selected {
        theme::SELECTED_TEXT
    } else {
        theme::MUTED
    };
    let cells = row![
        truncated_cell(job.name.clone(), widths[0], 12.0, tint, true),
        row_spacer(),
        truncated_cell(
            JobEntry::display_path(&job.source),
            widths[1],
            11.0,
            muted,
            true
        ),
        row_spacer(),
        truncated_cell(
            JobEntry::display_path(&job.target),
            widths[2],
            11.0,
            muted,
            true
        ),
        row_spacer(),
        truncated_cell(
            job.format.label_for(job.kind),
            widths[3],
            11.0,
            muted,
            false
        ),
        row_spacer(),
        truncated_cell(
            job.backend.label().to_owned(),
            widths[4],
            11.0,
            muted,
            false
        ),
        row_spacer(),
        status_cell(job, selected, running_label, widths[5]),
        space().width(Length::Fill),
    ]
    .spacing(0)
    .align_y(iced::alignment::Vertical::Center);
    mouse_area(
        container(cells)
            .width(Length::Fill)
            .padding([7, 10])
            .style(row_style),
    )
    .on_press(Message::SelectJob(job.id))
    .on_right_press(Message::RemoveJob(job.id))
    .into()
}

/// Drag handle after a column header: a narrow strip with the horizontal
/// resize cursor and a tapered separator pill that brightens on hover and
/// turns accent-colored while dragging.
fn column_resize_handle(state: &Gui, column: usize) -> Element<'static, Message> {
    let dragging = state
        .active_resize
        .is_some_and(|drag| drag.column == column);
    let hovered = state.resize_hover == Some(column);
    let tint = if dragging {
        theme::ACCENT
    } else if hovered {
        theme::MUTED
    } else {
        theme::DIVIDER
    };
    let indicator = svg(svg::Handle::from_memory(icons::COLUMN_SEPARATOR))
        .width(Length::Fixed(7.0))
        .height(Length::Fixed(18.0))
        .style(theme::icon(tint));
    mouse_area(
        container(indicator)
            .width(Length::Fixed(HANDLE_WIDTH))
            .height(Length::Fixed(22.0))
            .align_x(iced::alignment::Horizontal::Center)
            .align_y(iced::alignment::Vertical::Center),
    )
    .interaction(iced::mouse::Interaction::ResizingHorizontally)
    .on_press(Message::ColumnResizeStart { column })
    .on_move(move |_| Message::ColumnResizeHover { column })
    .on_exit(Message::ColumnResizeHoverEnd)
    .into()
}

/// File-manager-grade job table: pinned, drag-resizable column headers above
/// a scrolling, multi-selectable row list.
///
/// The columns are fitted to the width the window actually has, so a narrow
/// window shrinks them instead of pushing the last column out of reach.
fn table(state: &Gui) -> Element<'_, Message> {
    let widths = fit_column_widths(
        &state.column_widths,
        table_column_budget(state.window_width),
    );
    let mut headers = row![].spacing(0).align_y(iced::alignment::Vertical::Center);
    for (column, label) in COLUMN_HEADERS.iter().enumerate() {
        headers = headers.push(
            container(text(*label).size(12).color(theme::MUTED))
                .width(Length::Fixed(widths[column]))
                .padding([6, 4]),
        );
        if column < resize_handle_count(state.workspace_tab) {
            headers = headers.push(column_resize_handle(state, column));
        }
    }
    headers = headers.push(space().width(Length::Fill));

    let visible = state.visible_jobs();
    let running_label = (state.running && state.active_job_id.is_some())
        .then(|| {
            if state.observer.is_cancelled() {
                Some("Cancelling…".to_owned())
            } else {
                processing_label(&state.observer)
            }
        })
        .flatten();
    let mut rows: Vec<Element<'static, Message>> = Vec::with_capacity(visible.len());
    for (_, job) in visible {
        let selected = state.selected_ids.contains(&job.id);
        rows.push(table_row(&widths, job, selected, running_label.as_deref()));
    }

    column![
        container(headers).width(Length::Fill).padding([6, 10]),
        rule::horizontal(1).style(theme::rule_style),
        container(
            scrollable(column(rows).spacing(2))
                .height(Length::Fill)
                .direction(vertical_scrollbar())
                .style(theme::scrollable_style),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .padding([TABLE_BODY_INSET, 0.0]),
    ]
    .height(Length::Fill)
    .into()
}

/// Percentage text for the progress row, narrowed once for the UI widget.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "negative progress is clamped to zero and the float-to-int cast saturates at u32::MAX"
)]
fn progress_percent(progress: f32) -> u32 {
    // Only a genuinely complete fraction may display 100%: rounding 0.999 up
    // would claim a finished conversion while finalisation still runs.
    if progress >= 1.0 {
        return 100;
    }
    (progress * 100.0).floor().clamp(0.0, 99.0) as u32
}

/// Percentage text for the progress panel, or `None` while a run is starting
/// or indeterminate. A single-file job has no honest percentage before the
/// pipeline reports a total, and units are shown by `processing_label`
/// instead; a multi-file batch still has a meaningful overall fraction.
fn progress_percent_label(
    observer: &GuiExecutionObserver,
    running: bool,
    batch_total: usize,
    progress: f32,
) -> Option<String> {
    if !running {
        return Some(format!("{}%", progress_percent(progress)));
    }
    match observer.progress() {
        ObserverProgress::Determinate { .. } => Some(format!("{}%", progress_percent(progress))),
        ObserverProgress::Indeterminate { .. } if batch_total > 1 => {
            Some(format!("{}%", progress_percent(progress)))
        }
        ObserverProgress::Starting | ObserverProgress::Indeterminate { .. } => None,
    }
}

/// Live one-line status for the progress panel of the active workspace.
///
/// The text is derived from current state, so the file counts stay accurate
/// after every add/remove/clear and after switching tabs or filters. Explicit
/// outcomes (errors, warnings, completions, in-flight scans) kept in the
/// per-workspace status fields take precedence until the next action replaces
/// them; routine add/remove/clear notes are cleared by their handlers so they
/// never mask the counts.
#[must_use]
fn status_bar_text(state: &Gui) -> String {
    match state.workspace_tab {
        WorkspaceTab::Convert => convert_status_text(state),
        WorkspaceTab::Frames => frames_status_text(state),
        WorkspaceTab::Stack => stack_status_text(state),
    }
}

/// Convert status: live batch progress while running, then the last explicit
/// outcome, then the live queue counts for the active filter.
fn convert_status_text(state: &Gui) -> String {
    if state.running {
        if state.observer.is_cancelled() {
            return "Cancelling…".to_owned();
        }
        return if state.batch_total > 1 {
            let current = (state.batch_completed + 1).min(state.batch_total);
            format!("Converting {current}/{}…", state.batch_total)
        } else {
            "Converting…".to_owned()
        };
    }
    if !state.status.is_empty() {
        return state.status.clone();
    }
    let total = state.jobs.len();
    if total == 0 {
        return "0 files in queue — add or drop files".to_owned();
    }
    let files = if total == 1 { "file" } else { "files" };
    if state.filter == SidebarFilter::All {
        format!("{total} {files} in queue")
    } else {
        format!("{} of {total} {files} in queue", state.visible_jobs().len())
    }
}

/// Frames status: live extraction progress while running, then the last
/// explicit outcome, then the live source count.
fn frames_status_text(state: &Gui) -> String {
    if state.frames_running {
        return if state.frames_cancelled {
            "Cancelling frame extraction…".to_owned()
        } else {
            "Extracting frames…".to_owned()
        };
    }
    if !state.frames_status.is_empty() {
        return state.frames_status.clone();
    }
    match state.frames.sources.len() {
        0 => "0 videos in Frames — add or drop videos".to_owned(),
        1 => "1 video in Frames".to_owned(),
        count => format!("{count} videos in Frames"),
    }
}

/// Stack status: live encoding progress while running, then the last explicit
/// outcome, then the live frame count.
fn stack_status_text(state: &Gui) -> String {
    if state.stack_running {
        return if state.stack_cancelled {
            "Cancelling stack encoding…".to_owned()
        } else {
            "Encoding stack…".to_owned()
        };
    }
    if !state.stack_status.is_empty() {
        return state.stack_status.clone();
    }
    match state.stack.sources.len() {
        0 => "0 frames in Stack — add or drop images".to_owned(),
        1 => "1 frame in Stack".to_owned(),
        count => format!("{count} frames in Stack"),
    }
}

fn progress_panel(state: &Gui) -> Element<'_, Message> {
    // One panel for every workspace: the active tab owns the live status text,
    // progress fraction and observer. The processing count is shown *next to*
    // the status line, never instead of it.
    let (progress, running, observer, skipped, batch_total) = match state.workspace_tab {
        WorkspaceTab::Convert => (
            state.progress,
            state.running,
            &state.observer,
            state.skipped_note.as_deref(),
            state.batch_total,
        ),
        WorkspaceTab::Frames => (
            state.frames_progress,
            state.frames_running,
            &state.frames_observer,
            None,
            1,
        ),
        WorkspaceTab::Stack => (
            state.stack_progress,
            state.stack_running,
            &state.stack_observer,
            None,
            1,
        ),
    };
    let processing = running.then(|| processing_label(observer)).flatten();
    // The status text is the only fluid child, so iced lays out the fixed
    // processing label and percentage first and gives the status what is
    // left: a long status clips inside its own cell instead of squeezing the
    // label or the percentage out of the row.
    // The status is a single clipped line: the full text (e.g. a long path
    // conflict and its recovery instruction) stays readable on hover.
    let status_text = status_bar_text(state);
    let mut status_row = row![tooltip(
        container(
            text(status_text.clone())
                .size(12)
                .color(theme::MUTED)
                .wrapping(text::Wrapping::None)
        )
        .width(Length::Fill)
        .clip(true),
        full_text_tooltip(status_text),
        tooltip::Position::FollowCursor,
    )]
    .spacing(8)
    .align_y(iced::alignment::Vertical::Center);
    if let Some(label) = processing {
        status_row = status_row.push(
            text(label)
                .size(12)
                .color(theme::ACCENT)
                .wrapping(text::Wrapping::None),
        );
    }
    if let Some(percent) = progress_percent_label(observer, running, batch_total, progress) {
        status_row = status_row.push(text(percent).size(12).color(theme::ACCENT));
    }
    let mut panel = column![
        progress_bar(0.0..=1.0, progress)
            .girth(Length::Fixed(8.0))
            .style(theme::progress_bar_style),
        status_row,
    ];
    if let Some(notice) = state
        .status_notice
        .as_ref()
        .map(|notice| notice.message.as_str())
    {
        // Kept off the status row so progress and completion text cannot
        // hide an error raised mid-run.
        panel = panel.push(text(notice).size(11).color(theme::WARNING));
    }
    if let Some(note) = skipped {
        panel = panel.push(text(note).size(11).color(theme::MUTED));
    }
    container(panel.spacing(6))
        .padding([8, 12])
        .width(Length::Fill)
        .style(theme::control)
        .into()
}

/// Elm `view`.
#[must_use]
pub fn view(state: &Gui) -> Element<'_, Message> {
    let workspace = workspace_view(state);

    // Drawers live inside the right-hand workspace column, so the sidebar rail
    // keeps its full height even when a drawer is open.
    let mut workspace_column = column![workspace]
        .spacing(DRAWER_SPACING)
        .height(Length::Fill);
    // The drawers share the height the workspace does not need: the pinned
    // toolbar and the first table row must stay visible in the smallest window.
    let fx_visible = state.fx_open && state.workspace_tab == WorkspaceTab::Convert;
    let mut drawer_count = 0_usize;
    if state.options_open {
        drawer_count += 1;
    }
    if fx_visible {
        drawer_count += 1;
    }
    if state.hw_open {
        drawer_count += 1;
    }
    let drawer_height = drawer_height_budget(state.window_height, drawer_count);
    // The Encoding drawer serves every workspace; the FX drawer belongs to
    // Convert only (its button is disabled elsewhere).
    if state.options_open {
        workspace_column = workspace_column.push(options_drawer(
            state,
            drawer_height.min(OPTIONS_DRAWER_MAX_HEIGHT),
        ));
    }
    if fx_visible {
        workspace_column =
            workspace_column.push(fx_drawer(state, drawer_height.min(FX_DRAWER_MAX_HEIGHT)));
    }
    if state.hw_open {
        workspace_column = workspace_column.push(hardware_inspector(
            state,
            drawer_height.min(HARDWARE_DRAWER_MAX_HEIGHT),
        ));
    }

    let main_column = column![
        top_bar(state),
        row![sidebar(state), workspace_column]
            .spacing(10)
            .padding(12)
            .height(Length::Fill),
    ]
    .spacing(0);

    container(main_column)
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(4)
        .style(if state.hovered {
            theme::window_shell_drop_hover as fn(&Theme) -> container::Style
        } else {
            theme::window as fn(&Theme) -> container::Style
        })
        .into()
}

/// One workspace surface for every tab: action toolbar, the optional
/// extraction notice, file table and the shared bottom progress panel.
fn workspace_view(state: &Gui) -> Element<'_, Message> {
    let mut content = column![workspace_toolbar(state)].spacing(10);
    if let Some(notice) = state.audio_extraction_notice() {
        content = content.push(audio_extraction_banner(notice));
    }
    content = content
        .push(workspace_body(state))
        .push(progress_panel(state));
    container(content.padding(12))
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::surface)
        .into()
}

/// Yellow notice directly below the toolbar: the selected video target keeps
/// only the audio track, so the video is dropped.
fn audio_extraction_banner(notice: String) -> Element<'static, Message> {
    container(
        row![
            icon(icons::AUDIO, IconTint::Warning),
            text(notice).size(12).color(theme::WARNING),
        ]
        .spacing(8)
        .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fill)
    .padding([7, 10])
    .style(theme::warning_banner)
    .into()
}

/// The table of the active workspace: the Convert job queue or the Frames /
/// Stack source list.
fn workspace_body(state: &Gui) -> Element<'_, Message> {
    match state.workspace_tab {
        WorkspaceTab::Convert => table(state),
        WorkspaceTab::Frames | WorkspaceTab::Stack => workspace_table(state),
    }
}

/// One row of a workspace source table.
struct WorkspaceRowData {
    name: String,
    source: String,
    target: String,
    format: String,
    backend: String,
    status: WorkspaceItemStatus,
}

/// File-manager-style table shared by the Frames and Stack workspaces: the
/// same pinned, drag-resizable header and single-line cells as the job table.
fn workspace_table(state: &Gui) -> Element<'_, Message> {
    let widths = fit_column_widths(
        &state.column_widths,
        workspace_column_budget(state.workspace_tab, state.window_width),
    );
    let mut headers = row![].spacing(0).align_y(iced::alignment::Vertical::Center);
    for (column, label) in COLUMN_HEADERS.iter().enumerate() {
        headers = headers.push(
            container(text(*label).size(12).color(theme::MUTED))
                .width(Length::Fixed(widths[column]))
                .padding([6, 4]),
        );
        if column < resize_handle_count(state.workspace_tab) {
            headers = headers.push(column_resize_handle(state, column));
        }
    }
    if state.workspace_tab == WorkspaceTab::Stack {
        headers = headers.push(
            container(text("Order").size(12).color(theme::MUTED))
                .width(Length::Fixed(STACK_REORDER_WIDTH))
                .padding([6, 4]),
        );
    }
    headers = headers.push(space().width(Length::Fill));

    let rows_data = workspace_rows(state);
    let row_count = rows_data.len();
    let mut rows: Vec<Element<'static, Message>> = Vec::with_capacity(row_count);
    for (index, data) in rows_data.into_iter().enumerate() {
        let selected = match state.workspace_tab {
            WorkspaceTab::Frames => state.frames_selected.contains(&index),
            WorkspaceTab::Stack => state.stack_selected.contains(&index),
            WorkspaceTab::Convert => false,
        };
        rows.push(workspace_table_row(
            &widths,
            data,
            selected,
            index,
            row_count,
            state.workspace_tab,
        ));
    }
    if rows.is_empty() {
        rows.push(
            container(
                text(match state.workspace_tab {
                    WorkspaceTab::Frames => "No sources — add videos or drop them on this tab",
                    WorkspaceTab::Stack => "No frames — add images or drop a folder on this tab",
                    WorkspaceTab::Convert => "No jobs",
                })
                .size(12)
                .color(theme::MUTED),
            )
            .padding(12)
            .into(),
        );
    }

    column![
        container(headers).width(Length::Fill).padding([6, 10]),
        rule::horizontal(1).style(theme::rule_style),
        container(
            scrollable(column(rows).spacing(2))
                .height(Length::Fill)
                .direction(vertical_scrollbar())
                .style(theme::scrollable_style),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .padding([TABLE_BODY_INSET, 0.0]),
    ]
    .height(Length::Fill)
    .into()
}

/// Rows of the active workspace source list.
fn workspace_rows(state: &Gui) -> Vec<WorkspaceRowData> {
    match state.workspace_tab {
        WorkspaceTab::Frames => {
            let draft = &state.frames;
            let rows = draft.sources.len();
            let output_dirs = draft.output_dirs();
            draft
                .sources
                .iter()
                .enumerate()
                .map(|(index, source)| WorkspaceRowData {
                    name: file_name_or_path(source),
                    source: JobEntry::display_path(source),
                    target: output_dirs
                        .get(index)
                        .map_or_else(String::new, |dir| dir.display().to_string()),
                    format: draft.format.to_string(),
                    backend: draft.backend.label().to_owned(),
                    status: frames_item_status(state, state.frames_run.covers(index, rows)),
                })
                .collect()
        }
        WorkspaceTab::Stack => {
            let draft = &state.stack;
            let rows = draft.sources.len();
            let target = draft
                .resolve_target()
                .map_or_else(|_| draft.target.clone(), |path| path.display().to_string());
            draft
                .sources
                .iter()
                .enumerate()
                .map(|(index, source)| WorkspaceRowData {
                    name: file_name_or_path(source),
                    source: JobEntry::display_path(source),
                    target: target.clone(),
                    format: draft.container.label().to_owned(),
                    backend: draft.backend.label().to_owned(),
                    status: stack_item_status(state, state.stack_run.covers(index, rows)),
                })
                .collect()
        }
        WorkspaceTab::Convert => Vec::new(),
    }
}

/// Last path component for a table name cell, falling back to the full path.
fn file_name_or_path(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// One source row: the same six aligned cells as the job table, plus compact
/// reorder buttons in the Stack workspace.
fn workspace_table_row(
    widths: &[f32; COLUMN_COUNT],
    data: WorkspaceRowData,
    selected: bool,
    index: usize,
    row_count: usize,
    tab: WorkspaceTab,
) -> Element<'static, Message> {
    let row_style = theme::row_style(selected, false);
    let tint = if selected {
        theme::SELECTED_TEXT
    } else {
        theme::TEXT
    };
    let muted = if selected {
        theme::SELECTED_TEXT
    } else {
        theme::MUTED
    };
    let (glyph, label, color) = data.status.presentation();
    let status_color = if selected {
        theme::SELECTED_TEXT
    } else {
        color
    };
    let mut cells = row![
        truncated_cell(data.name, widths[0], 12.0, tint, true),
        row_spacer(),
        truncated_cell(data.source, widths[1], 11.0, muted, true),
        row_spacer(),
        truncated_cell(data.target, widths[2], 11.0, muted, true),
        row_spacer(),
        truncated_cell(data.format, widths[3], 11.0, muted, false),
        row_spacer(),
        truncated_cell(data.backend, widths[4], 11.0, muted, false),
        row_spacer(),
        workspace_status_cell(glyph, label, status_color, widths[5]),
    ]
    .spacing(0)
    .align_y(iced::alignment::Vertical::Center);
    if tab == WorkspaceTab::Stack {
        // The Stack header carries a sixth handle after Status and the Order
        // column; every other tab ends at the Status column.
        cells = cells.push(row_spacer());
        cells = cells.push(stack_reorder_controls(index, row_count));
    }
    cells = cells.push(space().width(Length::Fill));
    let (press, right_press) = match tab {
        WorkspaceTab::Frames => (
            Message::FramesSelectRow(index),
            Message::FramesRemoveSource(index),
        ),
        WorkspaceTab::Stack => (
            Message::StackSelectRow(index),
            Message::StackRemoveSource(index),
        ),
        WorkspaceTab::Convert => return container(cells).into(),
    };
    mouse_area(
        container(cells)
            .width(Length::Fill)
            .padding([7, 10])
            .style(row_style),
    )
    .on_press(press)
    .on_right_press(right_press)
    .into()
}

/// Compact Stack reorder controls in the fixed Order column: move earlier and
/// move later, disabled at the ends of the list.
fn stack_reorder_controls(index: usize, row_count: usize) -> Element<'static, Message> {
    container(
        row![
            reorder_button(
                icons::CHEVRON_SOLID_UP,
                (index > 0).then_some(Message::StackMoveUp(index)),
            ),
            reorder_button(
                icons::CHEVRON_SOLID_DOWN,
                (index + 1 < row_count).then_some(Message::StackMoveDown(index)),
            ),
        ]
        .spacing(2)
        .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fixed(STACK_REORDER_WIDTH))
    .align_x(iced::alignment::Horizontal::Center)
    .align_y(iced::alignment::Vertical::Center)
    .into()
}

/// One reorder button: a solid chevron tinted for its enabled state so the
/// disabled end rows stay visibly dim on the tool-button surface.
fn reorder_button(bytes: &'static [u8], message: Option<Message>) -> Element<'static, Message> {
    let tint = if message.is_some() {
        theme::TEXT
    } else {
        theme::MUTED
    };
    button(
        svg(svg::Handle::from_memory(bytes))
            .width(Length::Fixed(12.0))
            .height(Length::Fixed(12.0))
            .style(theme::icon(tint)),
    )
    .padding([2, 5])
    .on_press_maybe(message)
    .style(theme::tool_button)
    .into()
}

/// Status cell of a workspace row: `[icon] [label]`, clipped to its column.
fn workspace_status_cell(
    glyph: &'static [u8],
    label: &'static str,
    color: iced::Color,
    width: f32,
) -> Element<'static, Message> {
    let shown = truncate_end(label, max_chars_for_width(width, 11.0, 26.0));
    container(
        row![
            status_icon(glyph, color),
            text(shown)
                .size(11)
                .color(color)
                .wrapping(text::Wrapping::None)
        ]
        .spacing(5)
        .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fixed(width))
    .clip(true)
    .padding([0, 4])
    .into()
}

/// Subtle validation pill shown in a drawer header.
fn validation_pill(label: String, error: bool) -> Element<'static, Message> {
    let style = if error {
        theme::badge_danger as fn(&Theme) -> container::Style
    } else {
        theme::badge_muted
    };
    let pill = container(
        text(label.clone())
            .size(10)
            .color(if error { theme::ERROR } else { theme::MUTED })
            .wrapping(text::Wrapping::None),
    )
    .padding([2, 7])
    .max_width(420.0)
    .clip(true)
    .style(style);
    // The pill is one clipped line: a long error (or two errors joined with
    // " · ") stays fully readable on hover.
    if error {
        tooltip(
            pill,
            full_text_tooltip(label),
            tooltip::Position::FollowCursor,
        )
        .into()
    } else {
        pill.into()
    }
}

/// Header bar shared by the Encoding and FX drawers: title and validation
/// badge on the left, subtle Reset and Close controls on the right.
fn drawer_header<'a>(
    title: &'static str,
    status: Element<'a, Message>,
    reset: Message,
    close: Message,
) -> Element<'a, Message> {
    row![
        text(title).size(15).color(theme::TEXT),
        status,
        space().width(Length::Fill),
        button(text("Reset").size(11))
            .padding([3, 8])
            .on_press(reset)
            .style(theme::tool_button),
        button(text("×").size(14))
            .padding([1, 8])
            .on_press(close)
            .style(theme::tool_button),
    ]
    .spacing(8)
    .align_y(iced::alignment::Vertical::Center)
    .into()
}

/// One horizontal row of compact fields.
fn compact_row(fields: Vec<Element<'_, Message>>) -> Element<'_, Message> {
    row(fields)
        .spacing(10)
        .align_y(iced::alignment::Vertical::Top)
        .into()
}

/// Group fields into horizontal rows of at most four entries.
fn chunk_fields(fields: Vec<Element<'_, Message>>) -> Vec<Vec<Element<'_, Message>>> {
    let mut rows = Vec::new();
    let mut current = Vec::new();
    for field in fields {
        current.push(field);
        if current.len() == 4 {
            rows.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        rows.push(current);
    }
    rows
}

/// Accent section subheader with its horizontal field rows and a divider.
fn drawer_section<'a>(
    title: &'static str,
    rows: Vec<Vec<Element<'a, Message>>>,
) -> Element<'a, Message> {
    let mut section = column![text(title).size(11).color(theme::ACCENT)].spacing(6);
    for fields in rows {
        section = section.push(compact_row(fields));
    }
    column![section, rule::horizontal(1).style(theme::rule_style)]
        .spacing(6)
        .into()
}

/// Compact labelled text input: 11px muted label above a 12px input.
fn compact_input<'a>(
    label: &'static str,
    placeholder: &'static str,
    value: &'a str,
    width: Length,
    on_input: impl Fn(String) -> Message + 'a,
) -> Element<'a, Message> {
    column![
        text(label).size(11).color(theme::MUTED),
        text_input(placeholder, value)
            .on_input(on_input)
            .padding([5, 8])
            .size(12)
            .width(Length::Fill)
            .style(theme::text_input_style),
    ]
    .spacing(3)
    .width(width)
    .into()
}

/// Compact labelled pick list: 11px muted label above a 12px picker.
fn compact_pick<'a, T>(
    label: &'static str,
    choices: Vec<T>,
    selected: T,
    width: Length,
    on_change: fn(T) -> Message,
) -> Element<'a, Message>
where
    T: Copy + Eq + std::fmt::Display + 'static,
{
    column![
        text(label).size(11).color(theme::MUTED),
        pick_list(choices, Some(selected), on_change)
            .text_size(12)
            .padding([6, 8])
            .width(Length::Fill)
            .style(theme::pick_list_style),
    ]
    .spacing(3)
    .width(width)
    .into()
}

fn fx_drawer(state: &Gui, max_height: f32) -> Element<'_, Message> {
    let status = match &state.fx_state {
        FxValidationState::Idle => validation_pill("No filters active".to_owned(), false),
        FxValidationState::Valid { summary } => validation_pill(format!("Valid: {summary}"), false),
        FxValidationState::Invalid { field, message } => {
            validation_pill(format!("{field}: {message}"), true)
        }
    };
    let body = column![
        drawer_header("fastconv-fx", status, Message::ResetFx, Message::ToggleFx),
        rule::horizontal(1).style(theme::rule_style),
        // Spatial group: geometry, cropping and orientation.
        drawer_section(
            "Spatial",
            vec![vec![
                fx_input("Scale (WxH / fit:WxH)", FxField::Scale, &state.fx.scale),
                fx_input("Crop (WxH+X+Y)", FxField::Crop, &state.fx.crop),
                fx_input("Pad (WxH:X:Y:#RRGGBB)", FxField::Pad, &state.fx.pad),
                fx_input("Rotate (90/180/270)", FxField::Rotate, &state.fx.rotate),
                fx_input("Flip (h/v)", FxField::Flip, &state.fx.flip),
                fx_input("Algorithm", FxField::Algorithm, &state.fx.algorithm),
            ]],
        ),
        // Temporal group: trimming, frame rate and playback speed.
        drawer_section(
            "Temporal",
            vec![vec![
                fx_input("Trim (start..end)", FxField::Trim, &state.fx.trim),
                fx_input("FPS", FxField::Fps, &state.fx.fps),
                fx_input(
                    "FPS mode (resample/conform)",
                    FxField::FpsMode,
                    &state.fx.fps_mode
                ),
                fx_input("Speed", FxField::Speed, &state.fx.speed),
            ]],
        ),
        // Audio group: PCM retiming and gain. The trailing filler keeps the
        // two fields at the same visual rhythm as the four-field rows above.
        drawer_section(
            "Audio",
            vec![vec![
                fx_input("Volume", FxField::Volume, &state.fx.volume),
                fx_input(
                    "Speed mode (preserve-pitch/resample)",
                    FxField::AudioSpeedMode,
                    &state.fx.audio_speed_mode
                ),
                space().width(Length::FillPortion(2)).into(),
            ]],
        ),
    ]
    .spacing(8);
    container(
        scrollable(body)
            .direction(vertical_scrollbar())
            .style(theme::scrollable_style),
    )
    .padding(12)
    .width(Length::Fill)
    .max_height(max_height)
    .style(theme::card_surface)
    .into()
}

/// Live validation of the Frames drawer fields. Source/output checks stay in
/// [`FramesDraft::validate`], which needs a complete draft.
fn frames_options_error(draft: &FramesDraft) -> Option<String> {
    let mut errors = Vec::new();
    if let Err(error) = draft.resolve_compression() {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_selection() {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_range() {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_threads() {
        errors.push(error);
    }
    (!errors.is_empty()).then(|| errors.join(" · "))
}

/// Live validation of the Stack drawer fields.
fn stack_options_error(draft: &StackDraft) -> Option<String> {
    let mut errors = Vec::new();
    if !draft.target.trim().is_empty()
        && let Err(error) = draft.resolve_target()
    {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_fps() {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_rate_control() {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_loop() {
        errors.push(error);
    }
    if let Err(error) = draft.resolve_threads() {
        errors.push(error);
    }
    // The same backend/codec check Start runs, so the pill never says Valid
    // for a combination the execution boundary rejects (e.g. NVENC + GIF).
    if let Err(error) = stack::validate_backend(
        draft.backend,
        draft.vcodec,
        draft.container,
        fastconv_pipeline::nvenc_compiled_in(),
        None,
    ) {
        errors.push(error);
    }
    (!errors.is_empty()).then(|| errors.join(" · "))
}

/// Read-only field value rendered like a compact input.
fn compact_static(label: &'static str, value: String) -> Element<'static, Message> {
    column![
        text(label).size(11).color(theme::MUTED),
        text(value).size(12).color(theme::TEXT),
    ]
    .spacing(3)
    .width(Length::Fill)
    .into()
}

/// Compact external-audio picker used by the video options.
fn compact_audio_pick<'a>(
    label: &'static str,
    path: Option<&'a Path>,
    pick: Message,
    clear: Message,
) -> Element<'a, Message> {
    column![
        text(label).size(11).color(theme::MUTED),
        row![
            text(path.map_or_else(
                || "none".to_owned(),
                |path| path.to_string_lossy().into_owned()
            ))
            .size(11)
            .color(theme::TEXT)
            .width(Length::Fill)
            .wrapping(text::Wrapping::None),
            button(text("Pick").size(10))
                .padding([2, 6])
                .on_press(pick)
                .style(theme::tool_button),
            button(text("Clear").size(10))
                .padding([2, 6])
                .on_press(clear)
                .style(theme::tool_button),
        ]
        .spacing(4)
        .align_y(iced::alignment::Vertical::Center),
    ]
    .spacing(3)
    .width(Length::Fill)
    .into()
}

/// Encoding options drawer shared by every workspace.
///
/// The layout is the FX drawer's twin: one header bar, accent section
/// subheaders separated by rules and compact horizontal field rows.
fn options_drawer(state: &Gui, max_height: f32) -> Element<'_, Message> {
    let (title, error, body) = match state.workspace_tab {
        WorkspaceTab::Convert => (
            "Encoding Options",
            state.options_state.clone(),
            convert_options_body(state),
        ),
        WorkspaceTab::Frames => (
            "Frames Options",
            frames_options_error(&state.frames),
            frames_options_body(state),
        ),
        WorkspaceTab::Stack => (
            "Stack Options",
            stack_options_error(&state.stack),
            stack_options_body(state),
        ),
    };
    let status = error.map_or_else(
        || validation_pill("Valid".to_owned(), false),
        |error| validation_pill(error, true),
    );
    let content = column![
        drawer_header(title, status, Message::ResetOptions, Message::ToggleOptions),
        rule::horizontal(1).style(theme::rule_style),
        body,
    ]
    .spacing(8);
    container(
        scrollable(content)
            .direction(vertical_scrollbar())
            .style(theme::scrollable_style),
    )
    .padding(12)
    .max_height(max_height)
    .width(Length::Fill)
    .style(theme::card_surface)
    .into()
}

/// Convert workspace options: shared controls plus the active category.
#[allow(
    clippy::too_many_lines,
    clippy::if_not_else,
    reason = "single flat drawer layout; the common video-transcode branch stays first"
)]
fn convert_options_body(state: &Gui) -> Element<'_, Message> {
    let mut shared = vec![compact_pick(
        "Threads",
        ThreadChoice::ALL.to_vec(),
        state.options.shared.threads,
        Length::Fixed(SHARED_THREADS_WIDTH),
        Message::SetThreadChoice,
    )];
    if worker_count_visible(state.options.shared.threads) {
        shared.push(compact_input(
            "Workers",
            "e.g. 4",
            &state.options.shared.threads_value,
            Length::Fixed(SHARED_WORKERS_WIDTH),
            |value| Message::OptionText(OptionField::Threads, value),
        ));
    }
    shared.push(compact_pick(
        "Backend",
        supported_backend_choices().to_vec(),
        state.options.shared.backend,
        Length::Fixed(SHARED_BACKEND_WIDTH),
        Message::SetBackend,
    ));
    // The row ends in a filler so short fields never stretch across the drawer.
    shared.push(space().width(Length::Fill).into());
    let mut body = column![drawer_section("Shared", vec![shared])].spacing(6);

    match state.active_format_scope() {
        JobMediaKind::Image => {
            use fastconv_domain::ImageOutputFormat;
            let image = state.image_format.image();
            let mut fields: Vec<Element<'_, Message>> = Vec::new();
            if image.is_some_and(|format| {
                matches!(
                    format,
                    ImageOutputFormat::Webp
                        | ImageOutputFormat::Jpeg
                        | ImageOutputFormat::Jxl
                        | ImageOutputFormat::Avif
                        | ImageOutputFormat::Heic
                )
            }) {
                fields.push(compact_input(
                    "Quality (0-100)",
                    "80",
                    &state.options.image.quality,
                    Length::Fill,
                    |value| Message::OptionText(OptionField::ImageQuality, value),
                ));
            }
            if image.is_some_and(|format| {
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
            }) {
                fields.push(compact_pick(
                    "Lossless",
                    vec![false, true],
                    state.options.image.lossless,
                    Length::Fill,
                    Message::ToggleLossless,
                ));
            }
            if image.is_some_and(|format| {
                matches!(
                    format,
                    ImageOutputFormat::Png
                        | ImageOutputFormat::Webp
                        | ImageOutputFormat::Jxl
                        | ImageOutputFormat::Avif
                        | ImageOutputFormat::Tiff
                )
            }) {
                fields.push(compact_pick(
                    "Compression",
                    CompressionChoice::ALL.to_vec(),
                    state.options.image.compression,
                    Length::Fill,
                    Message::SetCompression,
                ));
            }
            if image == Some(ImageOutputFormat::Tiff) {
                fields.push(compact_pick(
                    "TIFF compression",
                    TiffCompressionChoice::ALL.to_vec(),
                    state.options.image.tiff,
                    Length::Fill,
                    Message::SetTiffCompression,
                ));
            }
            if image.is_some_and(|format| {
                matches!(format, ImageOutputFormat::Jpeg | ImageOutputFormat::Avif)
            }) {
                fields.push(compact_pick(
                    "Chroma",
                    ChromaChoice::ALL.to_vec(),
                    state.options.image.chroma,
                    Length::Fill,
                    Message::SetChroma,
                ));
            }
            body = body.push(drawer_section("Image", chunk_fields(fields)));
        }
        JobMediaKind::Audio => {
            let codec = state
                .audio_format
                .audio()
                .unwrap_or(fastconv_domain::AudioOutputFormat::Wav);
            let fields = vec![
                compact_pick(
                    "Codec",
                    AudioCodecChoice::supported_choices(codec),
                    state.options.audio.codec,
                    Length::Fill,
                    Message::SetAudioCodec,
                ),
                compact_pick(
                    "Rate control",
                    AudioRateMode::ALL.to_vec(),
                    state.options.audio.rate,
                    Length::Fill,
                    Message::SetAudioRateMode,
                ),
                compact_input(
                    "Bitrate / quality",
                    "192",
                    &state.options.audio.rate_value,
                    Length::Fill,
                    |value| Message::OptionText(OptionField::AudioRateValue, value),
                ),
                compact_input(
                    "Sample rate (Hz)",
                    "48000",
                    &state.options.audio.sample_rate,
                    Length::Fill,
                    |value| Message::OptionText(OptionField::AudioSampleRate, value),
                ),
                compact_input(
                    "Channels (1-8)",
                    "2",
                    &state.options.audio.channels,
                    Length::Fill,
                    |value| Message::OptionText(OptionField::AudioChannels, value),
                ),
                compact_pick(
                    "Bit depth",
                    AudioBitDepthChoice::ALL.to_vec(),
                    state.options.audio.bit_depth,
                    Length::Fill,
                    Message::SetAudioBitDepth,
                ),
                compact_input(
                    "Audio track",
                    "0",
                    &state.options.audio.track,
                    Length::Fill,
                    |value| Message::OptionText(OptionField::AudioTrack, value),
                ),
            ];
            body = body.push(drawer_section("Audio", chunk_fields(fields)));
        }
        JobMediaKind::Video => {
            let container = state
                .video_format
                .video()
                .unwrap_or(fastconv_domain::VideoContainerFormat::Mp4);
            let extraction = state.video_format.audio().is_some();
            let mut fields: Vec<Element<'_, Message>> = Vec::new();
            if !extraction {
                if container.supports_remux() && !container.is_animation() {
                    fields.push(compact_pick(
                        "Remux",
                        vec![false, true],
                        state.options.video.remux,
                        Length::Fill,
                        Message::ToggleRemux,
                    ));
                }
                fields.push(compact_pick(
                    "Video codec",
                    VideoCodecChoice::supported_choices(container),
                    state.options.video.vcodec,
                    Length::Fill,
                    Message::SetVideoCodec,
                ));
                fields.push(compact_pick(
                    "Rate control",
                    VideoRateMode::ALL.to_vec(),
                    state.options.video.rate,
                    Length::Fill,
                    Message::SetVideoRateMode,
                ));
                fields.push(compact_input(
                    "Quality / bitrate",
                    "80 or 500k",
                    &state.options.video.rate_value,
                    Length::Fill,
                    |value| Message::OptionText(OptionField::VideoRateValue, value),
                ));
                fields.push(compact_pick(
                    "HW decode",
                    HwDecodeChoice::ALL.to_vec(),
                    state.options.video.hwdecode,
                    Length::Fill,
                    Message::SetHwDecode,
                ));
                if container.supports_audio() {
                    fields.push(compact_pick(
                        "Audio codec",
                        VideoAudioCodecChoice::supported_choices(container),
                        state.options.video.acodec,
                        Length::Fill,
                        Message::SetVideoAudioCodec,
                    ));
                    // Copy/None drop or stream-copy the audio track: there is
                    // no re-encode for these fields to configure.
                    if !matches!(
                        state.options.video.acodec,
                        VideoAudioCodecChoice::Copy | VideoAudioCodecChoice::None
                    ) {
                        fields.push(compact_input(
                            "Audio bitrate (kbps)",
                            "128",
                            &state.options.video.abitrate,
                            Length::Fill,
                            |value| Message::OptionText(OptionField::AudioInBitrate, value),
                        ));
                        fields.push(compact_input(
                            "Audio sample rate",
                            "48000",
                            &state.options.video.asample_rate,
                            Length::Fill,
                            |value| Message::OptionText(OptionField::AudioInSampleRate, value),
                        ));
                        fields.push(compact_input(
                            "Audio channels",
                            "2",
                            &state.options.video.achannels,
                            Length::Fill,
                            |value| Message::OptionText(OptionField::AudioInChannels, value),
                        ));
                        fields.push(compact_audio_pick(
                            "Add audio",
                            state.options.video.add_audio.as_deref(),
                            Message::PickAddAudio,
                            Message::ClearAddAudio,
                        ));
                        fields.push(compact_audio_pick(
                            "Replace audio",
                            state.options.video.replace_audio.as_deref(),
                            Message::PickReplaceAudio,
                            Message::ClearReplaceAudio,
                        ));
                    }
                }
            } else {
                // Extraction re-encodes the audio track: the same controls,
                // bound to the extraction-only draft so the Audio tab's
                // settings stay independent.
                let audio = state
                    .video_format
                    .audio()
                    .unwrap_or(fastconv_domain::AudioOutputFormat::Wav);
                fields.push(compact_pick(
                    "Extracted codec",
                    AudioCodecChoice::supported_choices(audio),
                    state.extraction_audio.codec,
                    Length::Fill,
                    Message::SetExtractionAudioCodec,
                ));
                fields.push(compact_pick(
                    "Rate control",
                    AudioRateMode::ALL.to_vec(),
                    state.extraction_audio.rate,
                    Length::Fill,
                    Message::SetExtractionAudioRateMode,
                ));
                fields.push(compact_input(
                    "Bitrate / quality",
                    "192",
                    &state.extraction_audio.rate_value,
                    Length::Fill,
                    |value| Message::ExtractionAudioText(OptionField::AudioRateValue, value),
                ));
                fields.push(compact_input(
                    "Sample rate (Hz)",
                    "48000",
                    &state.extraction_audio.sample_rate,
                    Length::Fill,
                    |value| Message::ExtractionAudioText(OptionField::AudioSampleRate, value),
                ));
                fields.push(compact_input(
                    "Channels (1-8)",
                    "2",
                    &state.extraction_audio.channels,
                    Length::Fill,
                    |value| Message::ExtractionAudioText(OptionField::AudioChannels, value),
                ));
                fields.push(compact_pick(
                    "Bit depth",
                    AudioBitDepthChoice::ALL.to_vec(),
                    state.extraction_audio.bit_depth,
                    Length::Fill,
                    Message::SetExtractionAudioBitDepth,
                ));
                fields.push(compact_input(
                    "Audio track",
                    "0",
                    &state.extraction_audio.track,
                    Length::Fill,
                    |value| Message::ExtractionAudioText(OptionField::AudioTrack, value),
                ));
            }
            body = body.push(drawer_section("Video / Remux", chunk_fields(fields)));
        }
    }
    body.into()
}

/// Frames workspace options: shared controls plus extraction settings.
#[allow(
    clippy::too_many_lines,
    reason = "single flat drawer layout with one control per CLI flag"
)]
fn frames_options_body(state: &Gui) -> Element<'_, Message> {
    let draft = &state.frames;
    let mut shared = vec![compact_pick(
        "Threads",
        ThreadChoice::ALL.to_vec(),
        draft.threads,
        Length::Fixed(SHARED_THREADS_WIDTH),
        Message::FramesSetThreadChoice,
    )];
    if worker_count_visible(draft.threads) {
        shared.push(compact_input(
            "Workers",
            "e.g. 4",
            &draft.threads_value,
            Length::Fixed(SHARED_WORKERS_WIDTH),
            Message::FramesSetThreadsValue,
        ));
    }
    shared.push(compact_pick(
        "Backend",
        FramesBackendChoice::ALL.to_vec(),
        draft.backend,
        Length::Fixed(SHARED_BACKEND_WIDTH),
        Message::FramesSetBackend,
    ));
    shared.push(space().width(Length::Fill).into());
    let mut body = column![drawer_section("Shared", vec![shared])].spacing(6);

    let output = column![
        text("Output directory").size(11).color(theme::MUTED),
        row![
            text_input("output directory", &draft.output_dir)
                .on_input(Message::FramesOutputText)
                .padding([5, 8])
                .size(12)
                .width(Length::Fill)
                .style(theme::text_input_style),
            button(text("Browse").size(10))
                .padding([3, 8])
                .on_press(Message::FramesPickOutput)
                .style(theme::tool_button),
        ]
        .spacing(4)
        .align_y(iced::alignment::Vertical::Center),
    ]
    .spacing(3)
    .width(Length::FillPortion(2));

    // The output row pairs the path widget with one field; the rest get their
    // own row so no row can exceed the workspace width.
    let mut rows = vec![
        vec![
            output.into(),
            compact_pick(
                "Per-video subfolder",
                vec![false, true],
                draft.per_source_subdir,
                Length::Fill,
                Message::FramesToggleSubdir,
            ),
        ],
        vec![
            compact_pick(
                "Target format",
                frames::OUTPUT_FORMATS.to_vec(),
                draft.format,
                Length::Fill,
                Message::FramesSetFormat,
            ),
            compact_pick(
                "Compression",
                frames_compression_choices(draft.format),
                draft.compression,
                Length::Fill,
                Message::FramesSetCompression,
            ),
        ],
    ];
    // Only Lossy uses a quality factor; showing it elsewhere would promise a
    // setting that `resolve_compression` ignores or rejects.
    if draft.compression == FramesCompressionChoice::Lossy {
        rows.push(vec![compact_input(
            "Quality (0-100)",
            "80",
            &draft.quality,
            Length::Fixed(COMPACT_FIELD_WIDTH),
            Message::FramesSetQuality,
        )]);
    }
    let mut selection = vec![compact_pick(
        "Selection",
        FramesSelectionChoice::ALL.to_vec(),
        draft.selection,
        Length::Fill,
        Message::FramesSetSelection,
    )];
    match draft.selection {
        FramesSelectionChoice::TargetFps => selection.push(compact_input(
            "Target FPS",
            "30",
            &draft.fps,
            Length::Fill,
            Message::FramesSetFps,
        )),
        FramesSelectionChoice::Every => selection.push(compact_input(
            "Every Nth frame",
            "2",
            &draft.every,
            Length::Fill,
            Message::FramesSetEvery,
        )),
        FramesSelectionChoice::All => {}
    }
    selection.push(compact_input(
        "Start frame",
        "0",
        &draft.start,
        Length::Fill,
        Message::FramesSetStart,
    ));
    selection.push(compact_input(
        "End frame",
        "—",
        &draft.end,
        Length::Fill,
        Message::FramesSetEnd,
    ));
    rows.push(selection);
    body = body.push(drawer_section("Frames", rows));
    body.into()
}

/// Stack workspace options: shared controls plus encoding settings.
#[allow(
    clippy::too_many_lines,
    reason = "single flat drawer layout with one control per CLI flag"
)]
fn stack_options_body(state: &Gui) -> Element<'_, Message> {
    let draft = &state.stack;
    let mut shared = vec![compact_pick(
        "Threads",
        ThreadChoice::ALL.to_vec(),
        draft.threads,
        Length::Fixed(SHARED_THREADS_WIDTH),
        Message::StackSetThreadChoice,
    )];
    if worker_count_visible(draft.threads) {
        shared.push(compact_input(
            "Workers",
            "e.g. 4",
            &draft.threads_value,
            Length::Fixed(SHARED_WORKERS_WIDTH),
            Message::StackSetThreadsValue,
        ));
    }
    shared.push(compact_pick(
        "Backend",
        StackBackendChoice::ALL.to_vec(),
        draft.backend,
        Length::Fixed(SHARED_BACKEND_WIDTH),
        Message::StackSetBackend,
    ));
    shared.push(space().width(Length::Fill).into());
    let mut body = column![drawer_section("Shared", vec![shared])].spacing(6);

    let target = column![
        text("Output target").size(11).color(theme::MUTED),
        row![
            text_input("stack.gif", &draft.target)
                .on_input(Message::StackTargetText)
                .padding([5, 8])
                .size(12)
                .width(Length::Fill)
                .style(theme::text_input_style),
            button(text("Save As").size(10))
                .padding([3, 8])
                .on_press(Message::StackPickTargetFile)
                .style(theme::tool_button),
            button(text("Folder").size(10))
                .padding([3, 8])
                .on_press(Message::StackPickTargetFolder)
                .style(theme::tool_button),
        ]
        .spacing(4)
        .align_y(iced::alignment::Vertical::Center),
    ]
    .spacing(3)
    .width(Length::FillPortion(2));

    let codec: Element<'_, Message> = if draft.container.is_animation() {
        compact_static("Video codec", format!("{} (fixed)", draft.vcodec.label()))
    } else {
        compact_pick(
            "Video codec",
            draft.container.supported_video_codecs().to_vec(),
            draft.vcodec,
            Length::Fill,
            Message::StackSetCodec,
        )
    };
    // The output row pairs the path widget with one field; the remaining
    // controls share a second row so no row can exceed the workspace width.
    let mut rows = vec![
        vec![
            target.into(),
            compact_pick(
                "Target format",
                VideoContainerFormat::ALL.to_vec(),
                draft.container,
                Length::Fill,
                Message::StackSetContainer,
            ),
        ],
        vec![
            codec,
            compact_pick(
                "Rate control",
                StackRateMode::ALL.to_vec(),
                draft.rate,
                Length::Fill,
                Message::StackSetRate,
            ),
            compact_input(
                "Quality (0-100)",
                "80",
                &draft.quality,
                Length::Fill,
                Message::StackSetQuality,
            ),
            compact_input("FPS", "15", &draft.fps, Length::Fill, Message::StackSetFps),
        ],
    ];
    if stack::supports_bitrate(draft.container, draft.vcodec) {
        rows.push(vec![compact_input(
            "Bitrate (e.g. 2M)",
            "2M",
            &draft.bitrate,
            Length::Fixed(COMPACT_FIELD_WIDTH),
            Message::StackSetBitrate,
        )]);
    }
    if draft.container.is_animation() {
        let mut loop_fields = vec![compact_pick(
            "Loop",
            StackLoopChoice::ALL.to_vec(),
            draft.loop_mode,
            Length::Fill,
            Message::StackSetLoop,
        )];
        if draft.loop_mode == StackLoopChoice::Times {
            loop_fields.push(compact_input(
                "Loop count",
                "3",
                &draft.loop_times,
                Length::Fill,
                Message::StackSetLoopTimes,
            ));
        }
        rows.push(loop_fields);
    }
    body = body.push(drawer_section("Stack", rows));
    body.into()
}

/// One compact key/value line of the hardware inspector.
fn hardware_line(label: &'static str, value: impl Into<String>) -> Element<'static, Message> {
    row![
        text(label)
            .size(10)
            .color(theme::MUTED)
            .width(Length::Fixed(74.0)),
        text(value.into())
            .size(10)
            .color(theme::TEXT)
            .width(Length::Fill)
            .wrapping(text::Wrapping::Word),
    ]
    .spacing(4)
    .into()
}

/// One structured inspector field: a short label and its compact value.
type HardwareField = (&'static str, String);

/// One grouped GPU adapter entry: the adapter name and one muted detail line.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HardwareAdapterEntry {
    name: String,
    details: String,
}

/// One grouped media backend entry: the backend/capability title with its
/// encode/decode/build flags and an optional muted detail line.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HardwareBackendEntry {
    backend: String,
    capability: String,
    supports_encode: bool,
    supports_decode: bool,
    compiled_in: bool,
    details: String,
}

/// One entry of an inspector column.
#[derive(Clone, Debug, PartialEq, Eq)]
enum HardwareEntry {
    /// Plain key/value line (CPU and memory facts).
    Field(HardwareField),
    /// A GPU adapter grouped into a name line and a detail line.
    Adapter(HardwareAdapterEntry),
    /// A media backend grouped into a status line and an optional detail line.
    Backend(HardwareBackendEntry),
}

/// Column 1 of the inspector: CPU and memory facts.
fn hardware_cpu_fields(report: &HardwareProbeReport) -> Vec<HardwareField> {
    let mut fields = vec![
        ("CPU", report.cpu_model.clone()),
        ("Arch", report.architecture.clone()),
        (
            "Cores",
            format!(
                "{} physical / {} logical",
                report.physical_cores, report.logical_threads
            ),
        ),
    ];
    if let Some(performance) = report.performance_cores {
        fields.push(("Perf cores", performance.to_string()));
    }
    fields.push(("SIMD", report.simd.clone()));
    fields.push(("RAM", report.total_memory.clone()));
    fields.push((
        "NVENC",
        if report.nvenc_compiled {
            "compiled in".to_owned()
        } else {
            "not compiled".to_owned()
        },
    ));
    fields
}

/// Column 2 of the inspector: one compact two-line entry per GPU adapter.
fn hardware_adapter_fields(report: &HardwareProbeReport) -> Vec<HardwareEntry> {
    if report.adapters.is_empty() {
        return vec![HardwareEntry::Field((
            "Adapters",
            "none detected".to_owned(),
        ))];
    }
    report
        .adapters
        .iter()
        .map(|adapter| {
            let mut details = format!(
                "{} · 0x{:04x} · {}",
                adapter.vendor, adapter.device_id, adapter.driver
            );
            if !adapter.driver_info.is_empty() {
                details.push_str(" (");
                details.push_str(&adapter.driver_info);
                details.push(')');
            }
            HardwareEntry::Adapter(HardwareAdapterEntry {
                name: adapter.name.clone(),
                details,
            })
        })
        .collect()
}

/// Column 3 of the inspector: one compact two-line entry per media backend.
fn hardware_backend_fields(report: &HardwareProbeReport) -> Vec<HardwareEntry> {
    if report.backends.is_empty() {
        return vec![HardwareEntry::Field((
            "Backends",
            "none detected".to_owned(),
        ))];
    }
    report
        .backends
        .iter()
        .map(|backend| {
            let details = [backend.device_name.as_str(), backend.evidence.as_str()]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" · ");
            HardwareEntry::Backend(HardwareBackendEntry {
                backend: backend.backend.clone(),
                capability: backend.capability.clone(),
                supports_encode: backend.supports_encode,
                supports_decode: backend.supports_decode,
                compiled_in: backend.compiled_in,
                details,
            })
        })
        .collect()
}

/// One capability flag of a backend entry: accent when enabled, muted when not.
fn hardware_flag(label: &'static str, enabled: bool) -> Element<'static, Message> {
    text(label)
        .size(10)
        .color(if enabled { theme::ACCENT } else { theme::MUTED })
        .into()
}

/// Render one inspector entry: a key/value line or a grouped compact block.
fn hardware_entry(entry: HardwareEntry) -> Element<'static, Message> {
    match entry {
        HardwareEntry::Field((label, value)) => hardware_line(label, value),
        HardwareEntry::Adapter(adapter) => column![
            text(adapter.name)
                .size(11)
                .color(theme::TEXT)
                .wrapping(text::Wrapping::Word),
            text(adapter.details)
                .size(10)
                .color(theme::MUTED)
                .wrapping(text::Wrapping::Word),
        ]
        .spacing(1)
        .into(),
        HardwareEntry::Backend(backend) => {
            let status = row![
                text(format!("{} · {}", backend.backend, backend.capability))
                    .size(11)
                    .color(theme::TEXT)
                    .wrapping(text::Wrapping::None)
                    .width(Length::Fill),
                hardware_flag("Enc", backend.supports_encode),
                hardware_flag("Dec", backend.supports_decode),
                if backend.compiled_in {
                    text("Compiled").size(10).color(theme::ACCENT)
                } else {
                    text("Off").size(10).color(theme::MUTED)
                },
            ]
            .spacing(4)
            .align_y(iced::alignment::Vertical::Center);
            let mut block = column![status].spacing(1);
            if !backend.details.is_empty() {
                block = block.push(
                    text(backend.details)
                        .size(10)
                        .color(theme::MUTED)
                        .wrapping(text::Wrapping::Word),
                );
            }
            block.into()
        }
    }
}

/// One titled inspector column.
fn hardware_column(title: &'static str, entries: Vec<HardwareEntry>) -> Element<'static, Message> {
    let mut column = column![text(title).size(11).color(theme::ACCENT)].spacing(4);
    for entry in entries {
        column = column.push(hardware_entry(entry));
    }
    column.width(Length::Fill).into()
}

fn hardware_inspector(state: &Gui, max_height: f32) -> Element<'_, Message> {
    let report = &state.hw_report;
    let mut header = row![text("Hardware Probe Details").size(15).color(theme::TEXT)]
        .spacing(8)
        .align_y(iced::alignment::Vertical::Center);
    if let Some(error) = &report.error {
        header = header.push(validation_pill(format!("Probe error: {error}"), true));
    }
    header = header.push(space().width(Length::Fill)).push(
        button(text("×").size(14))
            .padding([1, 8])
            .on_press(Message::ToggleHardware)
            .style(theme::tool_button),
    );
    let cpu_entries: Vec<HardwareEntry> = hardware_cpu_fields(report)
        .into_iter()
        .map(HardwareEntry::Field)
        .collect();
    let columns = row![
        hardware_column("CPU & Memory", cpu_entries),
        hardware_column("GPU Adapters", hardware_adapter_fields(report)),
        hardware_column("Media Backends", hardware_backend_fields(report)),
    ]
    .spacing(16);
    let content = column![
        header,
        rule::horizontal(1).style(theme::rule_style),
        columns
    ]
    .spacing(8);
    container(
        scrollable(content)
            .direction(vertical_scrollbar())
            .style(theme::scrollable_style),
    )
    .padding(12)
    .max_height(max_height)
    .width(Length::Fill)
    .style(theme::card_surface)
    .into()
}

/// Window geometry plus the embedded fastconv taskbar icon.
///
/// Wayland ignores a winit window icon: compositors match the taskbar entry by
/// `application_id` against an installed `.desktop` file of the same name. The
/// ID is also applied on X11 as the WM class/name by iced.
fn window_settings() -> window::Settings {
    window::Settings {
        transparent: true,
        decorations: true,
        size: Size::new(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT),
        min_size: Some(Size::new(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)),
        icon: branding::window_icon(),
        platform_specific: window::settings::PlatformSpecific {
            application_id: branding::APP_ID.to_owned(),
            ..window::settings::PlatformSpecific::default()
        },
        ..window::Settings::default()
    }
}

/// Launch the COSMIC window.
///
/// # Errors
///
/// Returns an error when the window cannot be created or the iced event loop
/// fails to start.
pub fn run() -> iced::Result {
    iced::application(boot, update, view)
        .title("fastconv — COSMIC")
        .theme(|_state: &Gui| Theme::custom("fastconv-cosmic", theme::palette()))
        .style(|_state: &Gui, theme_ref: &Theme| theme::application_style(theme_ref))
        .subscription(subscription)
        .window(window_settings())
        .run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::ExecutionSummary;
    use fastconv_pipeline::{ExecutionObserver, PipelineError};
    use tempfile::TempDir;

    fn test_gui() -> Gui {
        Gui {
            jobs: Vec::new(),
            selected_ids: BTreeSet::new(),
            selection_anchor: None,
            focused_id: None,
            modifiers: keyboard::Modifiers::default(),
            filter: SidebarFilter::All,
            image_format: TargetFormat::Webp,
            audio_format: TargetFormat::Flac,
            video_format: TargetFormat::Mkv,
            backend: BackendChoice::Auto,
            fx: FxDraft::default(),
            fx_open: false,
            fx_state: FxValidationState::Idle,
            options: EncodingOptions::default(),
            extraction_audio: AudioOptionsDraft::default(),
            options_open: false,
            options_state: None,
            hw_report: HardwareProbeReport::failed("test", false),
            hw_available: None,
            hw_open: false,
            output_dir: None,
            badge: HardwareBadgeState::CompiledWithoutHardware {
                reason: "test".to_owned(),
            },
            host_info: String::new(),
            budget_info: String::new(),
            hovered: false,
            running: false,
            progress: 0.0,
            status: String::new(),
            skipped_note: None,
            status_notice: None,
            observer: GuiExecutionObserver::new(),
            active_job_id: None,
            pending_batch: VecDeque::new(),
            batch_total: 0,
            batch_completed: 0,
            column_widths: DEFAULT_COLUMN_WIDTHS,
            active_resize: None,
            resize_hover: None,
            last_pointer_x: None,
            window_width: DEFAULT_WINDOW_WIDTH,
            window_height: DEFAULT_WINDOW_HEIGHT,
            next_id: 1,
            intake_generation: 0,
            workspace_tab: WorkspaceTab::Convert,
            frames: FramesDraft::default(),
            frames_running: false,
            frames_report: None,
            frames_status: String::new(),
            frames_observer: GuiExecutionObserver::new(),
            frames_progress: 0.0,
            frames_selected: BTreeSet::new(),
            frames_anchor: None,
            frames_cancelled: false,
            frames_run: WorkspaceRunState::default(),
            frames_folder_generation: 0,
            frames_pending_scans: 0,
            stack: StackDraft::default(),
            stack_running: false,
            stack_report: None,
            stack_status: String::new(),
            stack_observer: GuiExecutionObserver::new(),
            stack_progress: 0.0,
            stack_selected: BTreeSet::new(),
            stack_anchor: None,
            stack_cancelled: false,
            stack_run: WorkspaceRunState::default(),
            stack_folder_generation: 0,
            stack_intake_seq: 0,
            stack_intake_next: 0,
            stack_intake_pending: BTreeMap::new(),
            stack_picked_target: None,
        }
    }

    #[test]
    fn hardware_inspector_toggles_from_the_sidebar_summary() {
        let mut gui = test_gui();
        assert!(!gui.hw_open);
        assert_eq!(hardware_toggle_chevron(gui.hw_open), "▸");
        assert!(gui.hw_report.summary().contains("Hardware probe failed"));
        {
            let _element = sidebar(&gui);
        }
        let _task = update(&mut gui, Message::ToggleHardware);
        assert!(gui.hw_open);
        assert_eq!(hardware_toggle_chevron(gui.hw_open), "▾");
        {
            let _element = sidebar(&gui);
        }
        let _task = update(&mut gui, Message::ToggleHardware);
        assert!(!gui.hw_open);
    }

    #[test]
    fn encoding_options_drawer_toggles_and_validates_live() {
        let mut gui = test_gui();
        assert!(!gui.options_open);
        let _task = update(&mut gui, Message::ToggleOptions);
        assert!(gui.options_open);
        assert_eq!(gui.options_state, None);
        let _task = update(&mut gui, Message::SetThreadChoice(ThreadChoice::Explicit));
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::Threads, "0".to_owned()),
        );
        assert!(
            gui.options_state.is_some(),
            "0 workers must be rejected live"
        );
        assert!(!gui.can_start());
        // Clearing the field keeps the Fixed mode: it is an invalid value,
        // not a switch back to Auto.
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::Threads, String::new()),
        );
        assert_eq!(gui.options.shared.threads, ThreadChoice::Explicit);
        assert!(gui.options_state.is_some(), "empty Fixed value is invalid");
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::Threads, "2".to_owned()),
        );
        assert_eq!(gui.options_state, None);
    }

    #[test]
    fn lossless_then_lossy_restores_the_default_quality_input() {
        let mut gui = test_gui();
        let _task = update(
            &mut gui,
            Message::FramesSetCompression(FramesCompressionChoice::Lossless),
        );
        assert_eq!(gui.frames.quality, "");
        let _task = update(
            &mut gui,
            Message::FramesSetCompression(FramesCompressionChoice::Lossy),
        );
        assert_eq!(gui.frames.quality, "80");
        let _task = update(
            &mut gui,
            Message::FramesSetCompression(FramesCompressionChoice::Lossy),
        );
        assert_eq!(gui.frames.quality, "80");
    }

    #[test]
    fn add_and_replace_audio_pickers_are_mutually_exclusive_in_ui_state() {
        let mut gui = test_gui();
        let first = PathBuf::from("first.flac");
        let second = PathBuf::from("second.flac");
        let _task = update(&mut gui, Message::AddAudioPicked(Some(first.clone())));
        assert_eq!(
            gui.options.video.add_audio.as_deref(),
            Some(first.as_path())
        );
        assert_eq!(gui.options.video.replace_audio, None);
        let _task = update(&mut gui, Message::ReplaceAudioPicked(Some(second.clone())));
        assert_eq!(gui.options.video.add_audio, None);
        assert_eq!(
            gui.options.video.replace_audio.as_deref(),
            Some(second.as_path())
        );
        let _task = update(&mut gui, Message::ClearReplaceAudio);
        assert_eq!(gui.options.video.replace_audio, None);
    }

    #[test]
    fn format_change_clamps_stale_video_options() {
        let mut gui = test_gui();
        gui.set_format_for_kind(JobMediaKind::Video, TargetFormat::Webm);
        let _task = update(&mut gui, Message::SetVideoCodec(VideoCodecChoice::Vp9));
        gui.set_format_for_kind(JobMediaKind::Video, TargetFormat::Mp4);
        clamp_options_for_format(&mut gui.options, JobMediaKind::Video, TargetFormat::Mp4);
        // VP9 is legal in MP4, so the choice stays; an animation codec would not.
        assert_eq!(gui.options.video.vcodec, VideoCodecChoice::Vp9);
        gui.set_format_for_kind(JobMediaKind::Video, TargetFormat::AnimatedGif);
        clamp_options_for_format(
            &mut gui.options,
            JobMediaKind::Video,
            TargetFormat::AnimatedGif,
        );
        assert_eq!(gui.options.video.vcodec, VideoCodecChoice::Auto);
        assert!(!gui.options.video.remux);
    }

    fn add_test_job(gui: &mut Gui, id: u64) {
        let source = PathBuf::from(format!("/tmp/fastconv-test-{id}.png"));
        let target = PathBuf::from(format!("/tmp/fastconv-test-{id}.webp"));
        gui.jobs.push(JobEntry::new(
            id,
            source,
            target,
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
    }

    fn completed_summary(id: u64) -> ExecutionSummary {
        ExecutionSummary {
            output: PathBuf::from(format!("/tmp/fastconv-test-{id}.webp")),
            backend: "cpu".to_owned(),
        }
    }

    #[test]
    fn window_settings_match_the_visual_spec() {
        let settings = window_settings();
        assert!(settings.transparent);
        assert!(settings.decorations);
        assert_eq!(settings.size, Size::new(1180.0, 740.0));
        assert_eq!(settings.min_size, Some(Size::new(920.0, 620.0)));
        assert!(
            settings.icon.is_some(),
            "the embedded 128x128 icon must be a valid window icon"
        );
        assert_eq!(
            settings.platform_specific.application_id,
            branding::APP_ID,
            "Wayland matches the taskbar icon by this ID"
        );
    }

    fn luminance(color: iced::Color) -> f32 {
        0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b
    }

    fn style_fill(style: &iced::widget::button::Style) -> iced::Color {
        match style.background {
            Some(iced::Background::Color(color)) => color,
            _ => iced::Color::TRANSPARENT,
        }
    }

    #[test]
    fn start_button_foreground_tracks_its_fill_in_every_state() {
        let theme = Theme::Dark;
        for (status, tint) in [
            (button::Status::Active, IconTint::OnPrimary),
            (button::Status::Hovered, IconTint::OnPrimary),
            (button::Status::Pressed, IconTint::OnPrimary),
            (button::Status::Disabled, IconTint::Muted),
        ] {
            let style = theme::start_button(&theme, status);
            assert_eq!(tint.color(), style.text_color);
            let fill = style_fill(&style);
            assert!(
                (luminance(style.text_color) - luminance(fill)).abs() > 0.3,
                "low contrast for {status:?}"
            );
            assert_ne!(style.border.color, theme::FRAME);
            if matches!(status, button::Status::Disabled) {
                assert_eq!(style.border.color, theme::DIVIDER);
            } else {
                assert_eq!(style.border.color, fill);
            }
        }
        assert_eq!(start_tint(true), IconTint::OnPrimary);
        assert_eq!(start_tint(false), IconTint::Muted);
    }

    #[test]
    fn warning_tint_uses_the_warning_token() {
        assert_eq!(IconTint::Warning.color(), theme::WARNING);
        assert_eq!(IconTint::Warning.color(), theme::palette().warning);
        assert_ne!(IconTint::Warning, IconTint::Accent);
    }

    #[test]
    fn can_start_tracks_queue_selection_fx_and_running_state() {
        let mut gui = test_gui();
        assert!(!gui.can_start(), "empty queue cannot start");

        add_test_job(&mut gui, 1);
        assert!(gui.can_start(), "a queued job is startable");

        gui.running = true;
        assert!(!gui.can_start(), "a running batch cannot start again");
        gui.running = false;

        gui.fx_state = FxValidationState::Invalid {
            field: "scale",
            message: "bad size".to_owned(),
        };
        assert!(!gui.can_start(), "invalid FX blocks start");
        gui.fx_state = FxValidationState::Idle;

        gui.jobs[0].status = JobStatus::Completed;
        gui.selected_ids.insert(1);
        assert!(gui.can_start(), "a selected finished row can be retried");

        gui.jobs[0].status = JobStatus::Running;
        assert!(!gui.can_start(), "a selected running row cannot start");

        gui.jobs[0].status = JobStatus::Completed;
        gui.selected_ids.clear();
        gui.selected_ids.insert(99);
        assert!(!gui.can_start(), "an out-of-range selection is ignored");

        gui.selected_ids.clear();
        assert!(!gui.can_start(), "no queued job and no selection");
    }

    #[test]
    fn every_backend_and_format_has_a_label() {
        for backend in BackendChoice::ALL {
            assert_ne!(backend.label(), "");
        }
        for format in TargetFormat::ALL {
            assert_ne!(format.label(), "");
            assert_ne!(format.extension(), "");
        }
    }

    #[test]
    fn tab_format_catalogs_are_complete_and_disjoint() {
        let mut gui = test_gui();
        gui.filter = SidebarFilter::Image;
        assert_eq!(gui.available_formats(), TargetFormat::IMAGE_FORMATS);
        assert_eq!(gui.available_formats().len(), 12);
        assert!(!gui.available_formats().iter().any(|format| matches!(
            format,
            TargetFormat::Wav | TargetFormat::Flac | TargetFormat::Mp4
        )));

        gui.filter = SidebarFilter::Audio;
        assert_eq!(gui.available_formats(), TargetFormat::AUDIO_FORMATS);
        assert_eq!(gui.available_formats().len(), 9);
        assert!(!gui.available_formats().iter().any(|format| matches!(
            format,
            TargetFormat::Png | TargetFormat::Webp | TargetFormat::Mp4
        )));

        gui.filter = SidebarFilter::Video;
        assert_eq!(gui.available_formats(), TargetFormat::VIDEO_TARGETS);
        assert_eq!(gui.available_formats().len(), 21);
        for format in [
            TargetFormat::AnimatedGif,
            TargetFormat::AnimatedWebp,
            TargetFormat::Apng,
            TargetFormat::AnimatedJxl,
            TargetFormat::AnimatedAvif,
            TargetFormat::AnimatedHeic,
        ] {
            assert!(format.label().starts_with("Animated ") || format == TargetFormat::Apng);
            assert!(gui.available_formats().contains(&format));
        }
        for format in TargetFormat::AUDIO_FORMATS {
            assert!(format.label_for(JobMediaKind::Video).starts_with("♪ "));
        }
        assert_eq!(
            FormatPickerEntry {
                format: TargetFormat::Wav,
                scope: JobMediaKind::Video,
            }
            .to_string(),
            "♪ WAV"
        );
        assert_eq!(
            FormatPickerEntry {
                format: TargetFormat::Wav,
                scope: JobMediaKind::Audio,
            }
            .to_string(),
            "WAV"
        );
        assert!(
            !gui.available_formats()
                .iter()
                .any(|format| format.image().is_some())
        );
    }

    #[test]
    fn all_jobs_scope_to_homogeneous_or_selected_kind() {
        let dir = Path::new("/tmp");
        let mut gui = test_gui();
        assert_eq!(gui.active_format_scope(), JobMediaKind::Image);
        assert_eq!(gui.format_picker_label(), "Image target");

        add_job_in(&mut gui, dir, 1, JobMediaKind::Audio, "flac");
        assert_eq!(gui.active_format_scope(), JobMediaKind::Audio);
        assert_eq!(gui.format_picker_label(), "Audio target");
        assert_eq!(gui.available_formats(), TargetFormat::AUDIO_FORMATS);

        add_job_in(&mut gui, dir, 2, JobMediaKind::Video, "mkv");
        assert_eq!(gui.active_format_scope(), JobMediaKind::Audio);
        gui.selected_ids.insert(2);
        assert_eq!(gui.active_format_scope(), JobMediaKind::Video);
        assert_eq!(gui.format_picker_label(), "Video target");
        assert_eq!(gui.available_formats(), TargetFormat::VIDEO_TARGETS);

        gui.selected_ids.clear();
        gui.selected_ids.insert(99);
        assert_eq!(gui.active_format_scope(), JobMediaKind::Audio);
    }

    #[test]
    fn audio_extraction_notice_is_gated_on_convert_video_scope_and_target() {
        let mut gui = test_gui();
        gui.video_format = TargetFormat::Wav;
        for tab in WorkspaceTab::ALL {
            gui.workspace_tab = tab;
            for filter in SidebarFilter::ALL {
                gui.filter = filter;
                let expected = tab == WorkspaceTab::Convert && filter == SidebarFilter::Video;
                assert_eq!(
                    gui.is_video_audio_extraction_active(),
                    expected,
                    "scope gate mismatch for {tab:?}/{filter:?}"
                );
                assert_eq!(
                    gui.audio_extraction_notice().is_some(),
                    expected,
                    "notice visibility mismatch for {tab:?}/{filter:?}"
                );
            }
        }

        // Only an audio target extracts; a video container keeps the video track.
        gui.workspace_tab = WorkspaceTab::Convert;
        gui.filter = SidebarFilter::Video;
        gui.video_format = TargetFormat::Mp4;
        assert!(!gui.is_video_audio_extraction_active());
        assert_eq!(gui.audio_extraction_notice(), None);

        gui.video_format = TargetFormat::Flac;
        assert_eq!(
            gui.audio_extraction_notice(),
            Some(
                "FLAC: audio will be extracted from the video and the video track will be dropped."
                    .to_owned()
            )
        );

        // A mixed All queue follows the focused or selected row's kind.
        let dir = Path::new("/tmp");
        gui.filter = SidebarFilter::All;
        add_job_in(&mut gui, dir, 1, JobMediaKind::Video, "mkv");
        assert_eq!(gui.active_format_scope(), JobMediaKind::Video);
        assert!(gui.is_video_audio_extraction_active());
        add_job_in(&mut gui, dir, 2, JobMediaKind::Image, "png");
        assert_eq!(gui.active_format_scope(), JobMediaKind::Video);
        gui.focused_id = Some(2);
        assert_eq!(gui.active_format_scope(), JobMediaKind::Image);
        assert!(!gui.is_video_audio_extraction_active());
        gui.focused_id = None;
        gui.selected_ids.insert(1);
        assert_eq!(gui.active_format_scope(), JobMediaKind::Video);
        assert!(gui.is_video_audio_extraction_active());

        // Every tab/filter combination renders with and without the notice.
        for tab in WorkspaceTab::ALL {
            gui.workspace_tab = tab;
            for filter in SidebarFilter::ALL {
                gui.filter = filter;
                let _element = workspace_view(&gui);
            }
        }
    }

    #[test]
    fn category_format_changes_do_not_modify_other_job_formats() {
        let mut gui = test_gui();
        add_job_in(&mut gui, Path::new("/tmp"), 1, JobMediaKind::Image, "webp");
        add_job_in(&mut gui, Path::new("/tmp"), 2, JobMediaKind::Audio, "flac");
        add_job_in(&mut gui, Path::new("/tmp"), 3, JobMediaKind::Video, "mkv");
        gui.filter = SidebarFilter::Image;

        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Tiff));
        assert_eq!(gui.jobs[0].format, TargetFormat::Tiff);
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("tiff")
        );
        assert_eq!(gui.jobs[1].format, TargetFormat::Flac);
        assert_eq!(
            gui.jobs[1].target.extension().and_then(|ext| ext.to_str()),
            Some("flac")
        );
        assert_eq!(gui.jobs[2].format, TargetFormat::Mkv);
        assert_eq!(
            gui.jobs[2].target.extension().and_then(|ext| ext.to_str()),
            Some("mkv")
        );
        assert_eq!(gui.image_format, TargetFormat::Tiff);
        assert_eq!(gui.audio_format, TargetFormat::Flac);
        assert_eq!(gui.video_format, TargetFormat::Mkv);
    }

    #[test]
    fn output_folder_retargets_each_job_using_its_own_validated_format()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let output = dir.path().join("output");
        std::fs::create_dir_all(&output)?;
        let mut gui = test_gui();
        for (id, kind, format) in [
            (1, JobMediaKind::Image, TargetFormat::Tiff),
            (2, JobMediaKind::Audio, TargetFormat::Alac),
            (3, JobMediaKind::Video, TargetFormat::AnimatedWebp),
        ] {
            gui.jobs.push(JobEntry::new(
                id,
                dir.path().join(format!("source-{id}")),
                dir.path().join(format!("old-{id}.{}", format.extension())),
                kind,
                format,
                BackendChoice::Cpu,
            ));
        }

        let _task = update(&mut gui, Message::OutputPicked(Some(output.clone())));

        for job in &gui.jobs {
            assert_eq!(job.target.parent(), Some(output.as_path()));
            assert_eq!(
                job.target
                    .extension()
                    .and_then(|extension| extension.to_str()),
                Some(job.format.extension())
            );
        }
        assert_eq!(gui.jobs[0].format, TargetFormat::Tiff);
        assert_eq!(gui.jobs[1].format, TargetFormat::Alac);
        assert_eq!(gui.jobs[2].format, TargetFormat::AnimatedWebp);
        Ok(())
    }

    #[test]
    fn incompatible_format_selection_changes_no_formats_or_targets() {
        let mut gui = test_gui();
        add_job_in(&mut gui, Path::new("/tmp"), 1, JobMediaKind::Image, "webp");
        let original_target = gui.jobs[0].target.clone();

        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Wav));

        assert_eq!(gui.image_format, TargetFormat::Webp);
        assert_eq!(gui.jobs[0].format, TargetFormat::Webp);
        assert_eq!(gui.jobs[0].target, original_target);
        assert!(gui.status.contains("Cannot convert"));
    }

    #[test]
    fn probed_paths_reject_an_incompatible_category_preference_without_fallback() {
        let mut gui = test_gui();
        gui.image_format = TargetFormat::Wav;

        apply_probed_paths(
            &mut gui,
            vec![(PathBuf::from("source.webp"), JobMediaKind::Image)],
            None,
        );

        assert_eq!(gui.jobs.len(), 0);
        assert!(
            gui.status
                .contains("Cannot convert WebP (image) to WAV (audio)")
        );
    }

    #[test]
    fn launch_rejects_incompatible_job_before_reserving_or_retargeting()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let source = dir.path().join("source.webp");
        let target = dir.path().join("target.webp");
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            source,
            target.clone(),
            JobMediaKind::Image,
            TargetFormat::Wav,
            BackendChoice::Cpu,
        ));

        let _task = gui.launch_job(1);

        assert!(
            matches!(&gui.jobs[0].status, JobStatus::Failed(message) if message.contains("Cannot convert WebP (image) to WAV (audio)"))
        );
        assert!(
            gui.status
                .contains("Cannot convert WebP (image) to WAV (audio)")
        );
        assert!(!target.exists());
        assert!(!gui.running);
        Ok(())
    }

    #[test]
    fn incompatible_next_job_does_not_leave_the_batch_running()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        gui.jobs.push(JobEntry::new(
            2,
            dir.path().join("bad.webp"),
            dir.path().join("bad.webp"),
            JobMediaKind::Image,
            TargetFormat::Wav,
            BackendChoice::Cpu,
        ));
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.jobs[0].status = JobStatus::Running;
        gui.jobs[1].status = JobStatus::Queued;
        gui.pending_batch.push_back(2);

        let _task = finish_job(&mut gui, 1, JobOutcome::Completed(completed_summary(1)));

        assert!(!gui.running);
        assert_eq!(gui.active_job_id, None);
        assert!(matches!(gui.jobs[1].status, JobStatus::Failed(_)));
        assert!(
            gui.status
                .contains("Cannot convert WebP (image) to WAV (audio)")
        );
        assert!(!gui.jobs[1].target.exists());
        Ok(())
    }

    #[test]
    fn starting_without_a_job_is_a_noop() {
        let mut gui = test_gui();
        let _task = update(&mut gui, Message::Start);
        assert!(!gui.running);
        assert!(gui.status.contains("Add or select a job"));

        let _input_task = update(
            &mut gui,
            Message::FxInput(FxField::Scale, "64x64".to_owned()),
        );
        assert!(matches!(gui.fx_state, FxValidationState::Valid { .. }));
        let _fx_task = update(&mut gui, Message::ToggleFx);
        assert!(gui.fx_open);
    }

    #[test]
    fn invalid_fx_draft_is_never_executed() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        let _fx_task = update(
            &mut gui,
            Message::FxInput(FxField::Scale, "not-a-size".to_owned()),
        );
        assert!(matches!(gui.fx_state, FxValidationState::Invalid { .. }));
        let _task = gui.start();
        assert!(!gui.running);
        assert!(gui.status.contains("Invalid FX"));
        assert_eq!(gui.jobs[0].status, JobStatus::Queued);
    }

    #[test]
    fn finish_job_uses_job_id_even_when_selection_changed() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        add_test_job(&mut gui, 2);
        gui.selected_ids.insert(2);
        gui.running = true;
        gui.active_job_id = Some(1);
        let _task = finish_job(&mut gui, 1, JobOutcome::Completed(completed_summary(1)));
        assert_eq!(gui.jobs[0].status, JobStatus::Completed);
        assert_eq!(gui.jobs[0].progress, 100);
        assert_eq!(gui.jobs[1].status, JobStatus::Queued);
        assert_eq!(gui.jobs[1].progress, 0);
        assert!(!gui.running);
        assert_eq!(gui.active_job_id, None);
    }

    #[test]
    fn cancelled_and_failed_jobs_never_show_full_progress() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        gui.running = true;
        gui.active_job_id = Some(1);
        let _task = finish_job(&mut gui, 1, JobOutcome::Cancelled);
        assert_eq!(gui.jobs[0].status, JobStatus::Cancelled);
        assert_ne!(gui.jobs[0].progress, 100);
        assert!(gui.status.contains("cancelled"));
        assert_eq!(gui.progress, 0.0, "a cancelled batch resets the bar");

        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        gui.running = true;
        gui.active_job_id = Some(1);
        let _task = finish_job(
            &mut gui,
            1,
            JobOutcome::Failed("encoder exploded".to_owned()),
        );
        assert_eq!(
            gui.jobs[0].status,
            JobStatus::Failed("encoder exploded".to_owned())
        );
        assert_ne!(gui.jobs[0].progress, 100);
        assert!(gui.status.contains("encoder exploded"));
        // A failed job is terminally done, so the batch bar keeps the fraction
        // it reached; the failure is reported in the status line and the row.
        assert_eq!(gui.progress, 1.0);
    }

    #[test]
    fn cancel_stops_the_remaining_batch() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        add_test_job(&mut gui, 2);
        add_test_job(&mut gui, 3);
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.pending_batch.push_back(2);
        gui.pending_batch.push_back(3);
        gui.cancel();
        assert!(gui.observer.is_cancelled());
        assert!(gui.pending_batch.is_empty());
        assert!(gui.status.contains("Cancellation"));
    }

    #[test]
    fn removing_or_clearing_the_running_job_is_refused() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.selected_ids.insert(1);
        remove_job_by_id(&mut gui, 1);
        assert_eq!(gui.jobs.len(), 1);
        assert!(gui.status.contains("Cancel the running job"));
        clear_jobs(&mut gui);
        assert_eq!(gui.jobs.len(), 1);

        gui.running = false;
        gui.active_job_id = None;
        remove_job_by_id(&mut gui, 1);
        assert_eq!(gui.jobs.len(), 0);
        assert!(gui.selected_ids.is_empty());
    }

    #[test]
    fn toolbar_changes_retarget_every_restartable_job() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        let original_target = gui.jobs[0].target.clone();
        let _format_task = update(&mut gui, Message::SetFormat(TargetFormat::Png));
        assert_ne!(gui.jobs[0].target, original_target);
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("png")
        );
        let _backend_task = update(&mut gui, Message::SetBackend(BackendChoice::Cpu));
        assert_eq!(gui.jobs[0].backend, BackendChoice::Cpu);

        gui.jobs[0].status = JobStatus::Completed;
        let _format_task = update(&mut gui, Message::SetFormat(TargetFormat::Jxl));
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("jxl")
        );
        // A finished row keeps its backend: only queued rows follow the toolbar.
        let _backend_task = update(&mut gui, Message::SetBackend(BackendChoice::Nvenc));
        assert_eq!(gui.jobs[0].backend, BackendChoice::Cpu);
    }

    #[test]
    fn same_stem_sources_keep_distinct_targets_after_toolbar_changes()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut gui = test_gui();
        let dir = TempDir::new()?;
        let dir_a = dir.path().join("a");
        let dir_b = dir.path().join("b");
        let out = dir.path().join("out");
        std::fs::create_dir_all(&dir_a)?;
        std::fs::create_dir_all(&dir_b)?;
        std::fs::create_dir_all(&out)?;
        gui.jobs.push(JobEntry::new(
            1,
            dir_a.join("clip.png"),
            PathBuf::from("/tmp/old-a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        gui.jobs.push(JobEntry::new(
            2,
            dir_b.join("clip.png"),
            PathBuf::from("/tmp/old-b.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));

        let _output_task = update(&mut gui, Message::OutputPicked(Some(out.clone())));
        assert_ne!(gui.jobs[0].target, gui.jobs[1].target);
        assert_eq!(gui.jobs[0].target, out.join("clip.webp"));
        assert_eq!(gui.jobs[1].target, out.join("clip-1.webp"));

        let _format_task = update(&mut gui, Message::SetFormat(TargetFormat::Png));
        assert_ne!(gui.jobs[0].target, gui.jobs[1].target);
        assert_eq!(gui.jobs[0].target, out.join("clip.png"));
        assert_eq!(gui.jobs[1].target, out.join("clip-1.png"));
        Ok(())
    }

    fn add_job_in(gui: &mut Gui, dir: &Path, id: u64, kind: JobMediaKind, ext: &str) {
        gui.jobs.push(JobEntry::new(
            id,
            dir.join(format!("in-{id}.bin")),
            dir.join(format!("out-{id}.{ext}")),
            kind,
            match kind {
                JobMediaKind::Image => TargetFormat::Webp,
                JobMediaKind::Audio => TargetFormat::Flac,
                JobMediaKind::Video => TargetFormat::Mkv,
            },
            BackendChoice::Cpu,
        ));
    }

    #[test]
    fn format_change_updates_only_the_active_category() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        add_job_in(&mut gui, dir.path(), 2, JobMediaKind::Audio, "flac");

        // The mixed queue scopes to its first job until the user selects a row.
        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Png));
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("png")
        );
        assert_eq!(
            gui.jobs[1].target.extension().and_then(|ext| ext.to_str()),
            Some("flac")
        );

        // A direct incompatible message is rejected in the Image scope.
        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Flac));
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("png")
        );
        assert_eq!(
            gui.jobs[1].target.extension().and_then(|ext| ext.to_str()),
            Some("flac")
        );
        assert!(gui.status.contains("Cannot convert"));

        gui.filter = SidebarFilter::Audio;
        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Ogg));
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("png")
        );
        assert_eq!(
            gui.jobs[1].target.extension().and_then(|ext| ext.to_str()),
            Some("ogg")
        );
        Ok(())
    }

    #[test]
    fn removing_a_pending_job_keeps_the_batch_running() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        for id in 1..=3 {
            add_job_in(&mut gui, dir.path(), id, JobMediaKind::Image, "webp");
        }
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.pending_batch.push_back(2);
        gui.pending_batch.push_back(3);

        remove_job_by_id(&mut gui, 2);
        assert!(!gui.pending_batch.contains(&2));

        let _task = finish_job(&mut gui, 1, JobOutcome::Completed(completed_summary(1)));
        assert_eq!(gui.active_job_id, Some(3));
        assert!(gui.running);
        assert!(gui.pending_batch.is_empty());
        Ok(())
    }

    #[test]
    fn clear_invalidates_probe_results_already_in_flight() {
        let mut gui = test_gui();
        let stale = gui.intake_generation;
        clear_jobs(&mut gui);
        let _task = update(
            &mut gui,
            Message::PathsProbed {
                generation: stale,
                items: vec![(PathBuf::from("/tmp/stale.png"), JobMediaKind::Image)],
                note: None,
            },
        );
        assert_eq!(gui.jobs.len(), 0);
    }

    #[test]
    fn a_failed_retarget_does_not_commit_the_new_format() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let out = dir.path().join("out");
        std::fs::create_dir_all(&out)?;
        // Occupy every name choose_output_path can try for `clip.png`.
        std::fs::write(out.join("clip.png"), b"x")?;
        for attempt in 1..64_u32 {
            std::fs::write(out.join(format!("clip-{attempt}.png")), b"x")?;
        }
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            dir.path().join("clip.webp"),
            out.join("clip.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        gui.output_dir = Some(out);
        let old_target = gui.jobs[0].target.clone();

        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Png));
        assert_eq!(gui.image_format, TargetFormat::Webp);
        assert_eq!(gui.jobs[0].target, old_target);
        assert!(gui.status.contains("too many existing output files"));
        Ok(())
    }

    #[test]
    fn running_job_keeps_its_format_when_category_preference_changes()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.jobs[0].status = JobStatus::Running;

        // The running row is skipped by the planner and retains its own format.
        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Png));
        assert_eq!(gui.image_format, TargetFormat::Png);
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("webp")
        );
        assert_eq!(gui.jobs[0].format, TargetFormat::Webp);

        let _task = finish_job(&mut gui, 1, JobOutcome::Failed("boom".to_owned()));
        gui.selected_ids.insert(1);
        let _task = update(&mut gui, Message::Start);
        assert_eq!(
            gui.jobs[0].target.extension().and_then(|ext| ext.to_str()),
            Some("webp")
        );
        assert!(gui.running);
        Ok(())
    }

    #[test]
    fn retry_uses_the_output_folder_selected_during_the_previous_attempt()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let old_out = dir.path().join("old");
        let new_out = dir.path().join("new");
        std::fs::create_dir_all(&old_out)?;
        std::fs::create_dir_all(&new_out)?;
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            dir.path().join("clip.png"),
            old_out.join("clip.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.jobs[0].status = JobStatus::Running;

        let _task = update(&mut gui, Message::OutputPicked(Some(new_out.clone())));
        assert_eq!(gui.jobs[0].target, old_out.join("clip.webp"));

        let _task = finish_job(&mut gui, 1, JobOutcome::Cancelled);
        gui.selected_ids.insert(1);
        let _task = gui.start();
        assert_eq!(gui.jobs[0].target.parent(), Some(new_out.as_path()));
        assert!(gui.running);
        Ok(())
    }

    #[test]
    fn retrying_a_completed_job_chooses_a_fresh_destination()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        let old_target = gui.jobs[0].target.clone();
        std::fs::write(&old_target, b"previous output")?;
        gui.jobs[0].status = JobStatus::Completed;
        gui.selected_ids.insert(1);

        let _task = gui.start();
        assert!(gui.running);
        assert_ne!(gui.jobs[0].target, old_target);
        assert_eq!(std::fs::read(&old_target)?, b"previous output");
        assert_eq!(std::fs::metadata(&gui.jobs[0].target)?.len(), 0);
        Ok(())
    }

    #[test]
    fn a_destination_created_after_queueing_is_never_overwritten()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        let target = gui.jobs[0].target.clone();
        std::fs::write(&target, b"another process got here first")?;

        let _task = gui.start();
        assert!(!gui.running);
        assert!(matches!(gui.jobs[0].status, JobStatus::Failed(_)));
        assert_eq!(std::fs::read(&target)?, b"another process got here first");
        Ok(())
    }

    #[test]
    fn classify_result_distinguishes_typed_outcomes() {
        assert_eq!(
            runner::classify_result(Ok(completed_summary(1))),
            JobOutcome::Completed(completed_summary(1))
        );
        assert_eq!(
            runner::classify_result(Err(PipelineError::Cancelled)),
            JobOutcome::Cancelled
        );
        assert!(matches!(
            runner::classify_result(Err(PipelineError::WorkerPanicked)),
            JobOutcome::Failed(_)
        ));
    }

    #[test]
    fn fresh_observer_is_uncancelled_and_empty() {
        let observer = GuiExecutionObserver::new();
        assert!(!observer.is_cancelled());
        assert_eq!(observer.completed(), 0);
        assert_eq!(observer.total(), 0);
        assert_eq!(observer.progress_fraction(), 0.0);
    }

    fn video_gui() -> Gui {
        let mut gui = test_gui();
        gui.filter = SidebarFilter::Video;
        gui.video_format = TargetFormat::Mkv;
        gui
    }

    #[test]
    fn remux_plus_fx_is_rejected_live_and_blocks_start() {
        let mut gui = video_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("in.mkv"),
            PathBuf::from("out.mkv"),
            JobMediaKind::Video,
            TargetFormat::Mkv,
            BackendChoice::Cpu,
        ));
        let _task = update(&mut gui, Message::ToggleRemux(true));
        assert_eq!(gui.options_state, None);

        // Editing an FX field must re-check option conflicts immediately.
        let _task = update(
            &mut gui,
            Message::FxInput(FxField::Scale, "64x64".to_owned()),
        );
        assert!(matches!(gui.fx_state, FxValidationState::Valid { .. }));
        let state = gui.options_state.as_deref().unwrap_or("");
        assert!(state.contains("FX"), "{state}");
        assert!(!gui.can_start());

        // Clearing the FX field restores the legal remux state.
        let _task = update(&mut gui, Message::FxInput(FxField::Scale, String::new()));
        assert_eq!(gui.options_state, None);
    }

    #[test]
    fn remux_plus_explicit_gpu_backend_is_rejected_live() {
        let mut gui = video_gui();
        let _task = update(&mut gui, Message::ToggleRemux(true));
        assert_eq!(gui.options_state, None);

        // Setting a GPU backend must re-check remux compatibility immediately.
        // On a build without NVENC the picker (and refresh clamp) cannot hold
        // that backend, so the conflict scenario only exists in NVENC builds.
        let _task = update(&mut gui, Message::SetBackend(BackendChoice::Nvenc));
        if fastconv_pipeline::nvenc_compiled_in() {
            let state = gui.options_state.as_deref().unwrap_or("");
            assert!(state.contains("CPU-only"), "{state}");
            assert!(!gui.can_start());
        } else {
            assert_eq!(gui.options.shared.backend, BackendChoice::Auto);
            assert_eq!(gui.options_state, None);
        }

        let _task = update(&mut gui, Message::SetBackend(BackendChoice::Cpu));
        assert_eq!(gui.options_state, None);
    }

    #[test]
    fn remux_plus_transcode_flags_is_rejected_live() {
        let mut gui = video_gui();
        let _task = update(&mut gui, Message::ToggleRemux(true));
        assert_eq!(gui.options_state, None);

        let _task = update(&mut gui, Message::SetVideoCodec(VideoCodecChoice::H264));
        let state = gui.options_state.as_deref().unwrap_or("");
        assert!(state.contains("transcode-only"), "{state}");
        assert!(!gui.can_start());
    }

    #[test]
    fn toggling_remux_on_clears_stale_transcode_fields() {
        let mut gui = video_gui();
        gui.options.video.vcodec = VideoCodecChoice::H264;
        gui.options.video.acodec = VideoAudioCodecChoice::Aac;
        gui.options.video.rate = VideoRateMode::Bitrate;
        gui.options.video.rate_value = "500k".to_owned();
        gui.options.video.abitrate = "128".to_owned();
        gui.options.video.asample_rate = "48000".to_owned();
        gui.options.video.achannels = "2".to_owned();
        gui.options.video.add_audio = Some(PathBuf::from("extra.flac"));
        gui.options.video.hwdecode = HwDecodeChoice::Nvdec;

        let _task = update(&mut gui, Message::ToggleRemux(true));
        let video = &gui.options.video;
        assert!(video.remux);
        assert_eq!(video.vcodec, VideoCodecChoice::Auto);
        assert_eq!(video.acodec, VideoAudioCodecChoice::Auto);
        assert_eq!(video.rate, VideoRateMode::Default);
        assert_eq!(video.rate_value, "");
        assert_eq!(video.abitrate, "");
        assert_eq!(video.asample_rate, "");
        assert_eq!(video.achannels, "");
        assert_eq!(video.add_audio, None);
        assert_eq!(video.replace_audio, None);
        assert_eq!(video.hwdecode, HwDecodeChoice::Auto);
        assert_eq!(gui.options_state, None);
    }

    #[test]
    fn toggling_lossless_and_format_switches_clear_stale_fields() {
        let mut gui = test_gui();
        gui.options.image.quality = "80".to_owned();
        let _task = update(&mut gui, Message::ToggleLossless(true));
        assert!(gui.options.image.lossless);
        assert_eq!(gui.options.image.quality, "");

        // BMP is lossless-only: quality, compression-level, TIFF compression
        // and chroma are all inapplicable and must be cleared on switch.
        gui.options.image.quality = "80".to_owned();
        gui.options.image.compression = CompressionChoice::Best;
        gui.options.image.tiff = TiffCompressionChoice::Lzw;
        gui.options.image.chroma = ChromaChoice::Yuv420;
        clamp_options_for_format(&mut gui.options, JobMediaKind::Image, TargetFormat::Bmp);
        assert_eq!(gui.options.image.quality, "");
        assert_eq!(gui.options.image.compression, CompressionChoice::Auto);
        assert_eq!(gui.options.image.tiff, TiffCompressionChoice::Auto);
        assert_eq!(gui.options.image.chroma, ChromaChoice::Auto);
        assert!(gui.options.image.lossless, "BMP supports lossless output");

        // Animation video containers have no audio track and reject bitrate.
        let mut gui = video_gui();
        gui.options.video.remux = true;
        gui.options.video.acodec = VideoAudioCodecChoice::Aac;
        gui.options.video.abitrate = "128".to_owned();
        gui.options.video.asample_rate = "48000".to_owned();
        gui.options.video.achannels = "2".to_owned();
        gui.options.video.add_audio = Some(PathBuf::from("extra.flac"));
        gui.options.video.rate = VideoRateMode::Bitrate;
        gui.options.video.rate_value = "500k".to_owned();
        clamp_options_for_format(
            &mut gui.options,
            JobMediaKind::Video,
            TargetFormat::AnimatedGif,
        );
        let video = &gui.options.video;
        assert!(!video.remux);
        assert_eq!(video.acodec, VideoAudioCodecChoice::Auto);
        assert_eq!(video.abitrate, "");
        assert_eq!(video.asample_rate, "");
        assert_eq!(video.achannels, "");
        assert_eq!(video.add_audio, None);
        assert_eq!(video.replace_audio, None);
        assert_eq!(video.rate, VideoRateMode::Default);
        assert_eq!(video.rate_value, "");
    }

    #[test]
    fn copy_or_none_audio_codec_clears_audio_in_video_fields() {
        let mut gui = video_gui();
        gui.options.video.acodec = VideoAudioCodecChoice::Aac;
        gui.options.video.abitrate = "128".to_owned();
        gui.options.video.asample_rate = "48000".to_owned();
        gui.options.video.achannels = "2".to_owned();
        gui.options.video.add_audio = Some(PathBuf::from("extra.flac"));

        let _task = update(
            &mut gui,
            Message::SetVideoAudioCodec(VideoAudioCodecChoice::Copy),
        );
        assert_eq!(gui.options.video.abitrate, "");
        assert_eq!(gui.options.video.asample_rate, "");
        assert_eq!(gui.options.video.achannels, "");
        assert_eq!(gui.options.video.add_audio, None);
        assert_eq!(gui.options_state, None);

        gui.options.video.abitrate = "128".to_owned();
        let _task = update(
            &mut gui,
            Message::SetVideoAudioCodec(VideoAudioCodecChoice::None),
        );
        assert_eq!(gui.options.video.abitrate, "");

        gui.options.video.rate_value = "500k".to_owned();
        let _task = update(&mut gui, Message::SetVideoRateMode(VideoRateMode::Default));
        assert_eq!(gui.options.video.rate_value, "");
    }

    #[test]
    fn category_change_refreshes_drawer_validation() {
        let mut gui = test_gui();
        gui.filter = SidebarFilter::All;
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("a.png"),
            PathBuf::from("a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        gui.jobs.push(JobEntry::new(
            2,
            PathBuf::from("b.wav"),
            PathBuf::from("b.flac"),
            JobMediaKind::Audio,
            TargetFormat::Flac,
            BackendChoice::Cpu,
        ));
        let _task = update(&mut gui, Message::SelectJob(1));
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::ImageQuality, "101".to_owned()),
        );
        assert!(
            gui.options_state.is_some(),
            "image quality 101 must be rejected"
        );
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.active_format_scope(), JobMediaKind::Audio);
        assert_eq!(
            gui.options_state, None,
            "an image error must not follow the user into the Audio drawer"
        );
    }

    #[test]
    fn start_validates_candidate_jobs_not_the_toolbar() {
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("a.png"),
            PathBuf::from("a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        // A toolbar-only error must not disable a valid queued CPU retry.
        gui.options_state = Some("toolbar backend unavailable".to_owned());
        assert!(gui.can_start());
        // A candidate that itself asks for an unavailable backend is blocked.
        gui.jobs[0].backend = BackendChoice::Nvenc;
        gui.hw_available = None;
        assert!(!gui.can_start());
    }

    #[test]
    fn extraction_target_clears_remux_and_uses_its_own_audio_draft() {
        let mut gui = video_gui();
        let _task = update(&mut gui, Message::ToggleRemux(true));
        assert!(gui.options.video.remux);
        let _task = update(&mut gui, Message::SetFormat(TargetFormat::Flac));
        assert!(
            !gui.options.video.remux,
            "video-to-audio extraction cannot stream-copy"
        );

        // Live extraction validation reads the extraction draft, not the one
        // used by the standalone Audio tab.
        gui.extraction_audio.rate_value = "not-a-number".to_owned();
        gui.options.audio.rate_value.clear();
        gui.refresh_options();
        assert!(gui.options_state.is_some());
        let _task = update(&mut gui, Message::SetAudioCodec(AudioCodecChoice::Auto));
        assert_eq!(gui.extraction_audio.rate_value, "not-a-number");
    }

    #[test]
    fn backend_picker_offers_only_build_supported_encoders() {
        let choices = supported_backend_choices();
        assert!(choices.contains(&BackendChoice::Auto));
        assert!(choices.contains(&BackendChoice::Cpu));
        assert!(!choices.contains(&BackendChoice::Qsv));
        assert!(!choices.contains(&BackendChoice::Vulkan));
        assert_eq!(
            choices.contains(&BackendChoice::Nvenc),
            fastconv_pipeline::nvenc_compiled_in()
        );
    }

    #[test]
    fn incompatible_candidate_does_not_veto_a_valid_batch() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            dir.path().join("a.png"),
            dir.path().join("a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Nvenc,
        ));
        gui.jobs.push(JobEntry::new(
            2,
            dir.path().join("b.mkv"),
            dir.path().join("b.mp4"),
            JobMediaKind::Video,
            TargetFormat::Mp4,
            BackendChoice::Cpu,
        ));
        assert!(gui.can_start());
        let _task = gui.start();
        assert!(gui.running);
        assert_eq!(
            gui.jobs[0].status,
            JobStatus::Queued,
            "the incompatible row must remain queued for a later retry"
        );
        assert_eq!(gui.jobs[1].status, JobStatus::Running);
        // The retry warning lives in the note only; the status line belongs to
        // the launched job and must not duplicate it.
        let note = gui.skipped_note.clone().unwrap_or_default();
        assert!(note.contains("incompatible job(s) left queued"), "{note}");
        assert!(!gui.status.contains("incompatible job(s) left queued"));
        Ok(())
    }

    #[test]
    fn extraction_scope_does_not_validate_the_standalone_audio_draft() {
        let mut gui = video_gui();
        gui.video_format = TargetFormat::Flac;
        // MP3 @ 192 is valid for the standalone Audio target but not for FLAC.
        gui.audio_format = TargetFormat::Mp3;
        gui.options.audio.rate = AudioRateMode::Bitrate;
        gui.options.audio.rate_value = "192".to_owned();
        gui.refresh_options();
        assert_eq!(
            gui.options_state, None,
            "the Audio tab's settings must not be checked against FLAC"
        );
        // A bad extraction draft is still reported.
        gui.extraction_audio.rate_value = "bogus".to_owned();
        gui.refresh_options();
        assert!(gui.options_state.is_some());
    }

    #[test]
    fn explicit_gpu_is_blocked_for_non_video_candidates() {
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("in.png"),
            PathBuf::from("out.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Nvenc,
        ));
        // Force an NVENC-ready host so only media compatibility can reject it.
        let reason = gui.launch_validation_error(&gui.launch_candidates());
        assert!(
            reason
                .as_ref()
                .is_some_and(|reason| reason.contains("video only")),
            "{reason:?}"
        );
    }

    #[test]
    fn nvenc_preflight_rejects_codecs_it_cannot_encode() {
        let mut gui = video_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("in.mkv"),
            PathBuf::from("out.webm"),
            JobMediaKind::Video,
            TargetFormat::Webm,
            BackendChoice::Nvenc,
        ));
        // WebM resolves to VP9 by default, which NVENC cannot encode.
        let reason = gui.launch_validation_error(&gui.launch_candidates());
        assert!(
            reason
                .as_ref()
                .is_some_and(|reason| reason.contains("NVENC does not support the VP9 codec")),
            "{reason:?}"
        );
        // H.264 must not hit the codec rejection. A build without NVENC may
        // still report the unrelated compile-time error.
        gui.jobs[0].format = TargetFormat::Mp4;
        gui.options.video.vcodec = VideoCodecChoice::H264;
        let h264 = gui.launch_validation_error(&gui.launch_candidates());
        assert!(
            h264.as_ref()
                .is_none_or(|reason| !reason.contains("does not support")),
            "{h264:?}"
        );
    }

    #[test]
    fn extraction_request_drops_a_stale_remux_flag() {
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("in.mkv"),
            PathBuf::from("out.flac"),
            JobMediaKind::Video,
            TargetFormat::Flac,
            BackendChoice::Cpu,
        ));
        gui.options.video.remux = true;
        let options = gui.options_for(JobMediaKind::Video, TargetFormat::Flac);
        assert!(!options.video.remux);
        // Non-extraction video keeps the flag so MKV-to-MKV stream copy works.
        assert!(
            gui.options_for(JobMediaKind::Video, TargetFormat::Mkv)
                .video
                .remux
        );
    }

    #[test]
    fn extraction_text_edits_go_to_the_extraction_draft() {
        let mut gui = test_gui();
        let _task = update(
            &mut gui,
            Message::ExtractionAudioText(OptionField::AudioTrack, "1".to_owned()),
        );
        assert_eq!(gui.extraction_audio.track, "1");
        assert_eq!(gui.options.audio.track, "");
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::AudioTrack, "2".to_owned()),
        );
        assert_eq!(gui.extraction_audio.track, "1");
        assert_eq!(gui.options.audio.track, "2");
    }

    #[test]
    fn sidebar_navigation_switches_workspaces_and_preserves_the_convert_filter() {
        let mut gui = test_gui();
        assert_eq!(gui.workspace_tab, WorkspaceTab::Convert);
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Frames));
        assert_eq!(gui.workspace_tab, WorkspaceTab::Frames);
        assert_eq!(gui.filter, SidebarFilter::All);

        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        assert_eq!(gui.workspace_tab, WorkspaceTab::Stack);

        // Any filter rail entry returns to Convert and keeps that filter.
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::Audio));
        assert_eq!(gui.workspace_tab, WorkspaceTab::Convert);
        assert_eq!(gui.filter, SidebarFilter::Audio);
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Frames));
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::Video));
        assert_eq!(gui.workspace_tab, WorkspaceTab::Convert);
        assert_eq!(gui.filter, SidebarFilter::Video);
    }

    #[test]
    fn switching_workspaces_never_leaks_a_stale_workspace_label() {
        let mut gui = test_gui();
        for tab in [WorkspaceTab::Frames, WorkspaceTab::Stack] {
            let _task = update(&mut gui, Message::SetWorkspaceTab(tab));
            let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Convert));
            for filter in SidebarFilter::ALL {
                let _task = update(&mut gui, Message::SetFilter(filter));
                let status = status_bar_text(&gui);
                assert!(
                    !status.contains("workspace"),
                    "{filter:?} kept a stale workspace label: {status}"
                );
                assert!(
                    !gui.status.contains("workspace"),
                    "{filter:?} kept a stale raw status: {}",
                    gui.status
                );
            }
        }
    }

    #[test]
    fn status_bar_defaults_are_non_empty_and_count_zero_for_every_workspace() {
        let mut gui = test_gui();
        assert_eq!(
            status_bar_text(&gui),
            "0 files in queue — add or drop files"
        );
        gui.workspace_tab = WorkspaceTab::Frames;
        assert_eq!(
            status_bar_text(&gui),
            "0 videos in Frames — add or drop videos"
        );
        gui.workspace_tab = WorkspaceTab::Stack;
        assert_eq!(
            status_bar_text(&gui),
            "0 frames in Stack — add or drop images"
        );
    }

    #[test]
    fn convert_status_counts_stay_in_sync_across_filters() {
        let dir = Path::new("/tmp");
        let mut gui = test_gui();
        add_job_in(&mut gui, dir, 1, JobMediaKind::Video, "mkv");
        add_job_in(&mut gui, dir, 2, JobMediaKind::Image, "png");
        add_job_in(&mut gui, dir, 3, JobMediaKind::Image, "webp");

        // Every rail entry shows its visible share of the same queue.
        for (filter, expected) in [
            (SidebarFilter::All, "3 files in queue"),
            (SidebarFilter::Video, "1 of 3 files in queue"),
            (SidebarFilter::Image, "2 of 3 files in queue"),
            (SidebarFilter::Audio, "0 of 3 files in queue"),
        ] {
            let _task = update(&mut gui, Message::SetFilter(filter));
            assert_eq!(status_bar_text(&gui), expected, "{filter:?}");
        }

        // A removal updates every filter immediately.
        let _task = update(&mut gui, Message::RemoveJob(2));
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::Image));
        assert_eq!(status_bar_text(&gui), "1 of 2 files in queue");
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::All));
        assert_eq!(status_bar_text(&gui), "2 files in queue");

        // Clear resets to the ready prompt and singular counts stay singular.
        let _task = update(&mut gui, Message::Clear);
        assert_eq!(
            status_bar_text(&gui),
            "0 files in queue — add or drop files"
        );
        add_job_in(&mut gui, dir, 9, JobMediaKind::Audio, "flac");
        assert_eq!(status_bar_text(&gui), "1 file in queue");

        // A successful probe intake leaves the count visible instead of a
        // one-off "queued" note, while cap/collision warnings survive.
        apply_probed_paths(
            &mut gui,
            vec![(PathBuf::from("clip.mkv"), JobMediaKind::Video)],
            None,
        );
        assert!(gui.status.is_empty(), "{}", gui.status);
        assert_eq!(status_bar_text(&gui), "2 files in queue");
        apply_probed_paths(
            &mut gui,
            Vec::new(),
            Some("3 incompatible job(s) left queued".to_owned()),
        );
        assert_eq!(status_bar_text(&gui), "3 incompatible job(s) left queued");
    }

    #[test]
    fn frames_and_stack_status_counts_follow_add_remove_and_clear() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        add_frames_sources(&mut gui, 2);
        assert_eq!(status_bar_text(&gui), "2 videos in Frames");
        let _task = update(&mut gui, Message::FramesRemoveSource(0));
        assert_eq!(status_bar_text(&gui), "1 video in Frames");
        add_frames_sources(&mut gui, 1);
        assert_eq!(status_bar_text(&gui), "2 videos in Frames");
        let _task = update(&mut gui, Message::FramesClearSources);
        assert_eq!(
            status_bar_text(&gui),
            "0 videos in Frames — add or drop videos"
        );

        gui.workspace_tab = WorkspaceTab::Stack;
        add_stack_sources(&mut gui, 3);
        assert_eq!(status_bar_text(&gui), "3 frames in Stack");
        let _task = update(&mut gui, Message::StackRemoveSource(1));
        assert_eq!(status_bar_text(&gui), "2 frames in Stack");
        let _task = update(&mut gui, Message::StackClearSources);
        assert_eq!(
            status_bar_text(&gui),
            "0 frames in Stack — add or drop images"
        );
    }

    #[test]
    fn status_bar_shows_live_run_state_and_preserves_outcomes() {
        let mut gui = test_gui();
        // Convert: single job, multi-job batch progress, then cancellation.
        gui.running = true;
        gui.batch_total = 1;
        assert_eq!(status_bar_text(&gui), "Converting…");
        gui.batch_total = 4;
        gui.batch_completed = 1;
        assert_eq!(status_bar_text(&gui), "Converting 2/4…");
        gui.observer.cancel();
        assert_eq!(status_bar_text(&gui), "Cancelling…");
        gui.running = false;
        gui.status = "Conversion cancelled".to_owned();
        assert_eq!(status_bar_text(&gui), "Conversion cancelled");
        gui.status = "Failed: codec exploded".to_owned();
        assert_eq!(status_bar_text(&gui), "Failed: codec exploded");

        // Frames: running, cancelling, then a completion summary.
        gui.workspace_tab = WorkspaceTab::Frames;
        gui.frames_running = true;
        assert_eq!(status_bar_text(&gui), "Extracting frames…");
        gui.frames_cancelled = true;
        assert_eq!(status_bar_text(&gui), "Cancelling frame extraction…");
        gui.frames_running = false;
        gui.frames_cancelled = false;
        gui.frames_status = "Extracted 4 frame(s) to /tmp/out".to_owned();
        assert_eq!(status_bar_text(&gui), "Extracted 4 frame(s) to /tmp/out");

        // Stack: running, cancelling, then an error.
        gui.workspace_tab = WorkspaceTab::Stack;
        gui.stack_running = true;
        assert_eq!(status_bar_text(&gui), "Encoding stack…");
        gui.stack_cancelled = true;
        assert_eq!(status_bar_text(&gui), "Cancelling stack encoding…");
        gui.stack_running = false;
        gui.stack_cancelled = false;
        gui.stack_status = "Not an image: notes.txt".to_owned();
        assert_eq!(status_bar_text(&gui), "Not an image: notes.txt");
    }

    #[test]
    fn a_rejected_output_change_stays_visible_during_and_after_a_run() {
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("clip.png"),
            PathBuf::from("clip.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        gui.jobs[0].status = JobStatus::Running;
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.status = "Converting…".to_owned();
        // An incompatible queued job makes the retarget planning fail.
        gui.jobs.push(JobEntry::new(
            2,
            PathBuf::from("photo.png"),
            PathBuf::from("photo.mp3"),
            JobMediaKind::Image,
            TargetFormat::Mp3,
            BackendChoice::Cpu,
        ));

        let _task = update(
            &mut gui,
            Message::OutputPicked(Some(PathBuf::from("/tmp/fastconv-output"))),
        );
        let notice = gui
            .status_notice
            .as_ref()
            .map_or_else(String::new, |notice| notice.message.clone());
        assert!(
            notice.contains("Output folder not changed"),
            "the rejection reason must be kept: {notice}"
        );

        // Completion text replaces `status`, never the notice.
        let _task = finish_job(&mut gui, 1, JobOutcome::Cancelled);
        assert!(!gui.running);
        assert_eq!(gui.status, "Conversion cancelled");
        assert_eq!(
            gui.status_notice
                .as_ref()
                .map(|notice| notice.message.as_str()),
            Some(notice.as_str())
        );

        // A successful retarget resolves only the Convert rejection.
        gui.jobs.remove(1);
        let _task = update(
            &mut gui,
            Message::OutputPicked(Some(PathBuf::from("/tmp/fastconv-output-ok"))),
        );
        assert!(gui.status_notice.is_none(), "{:?}", gui.status_notice);

        // A notice raised by another workspace survives the same action.
        gui.status_notice = Some(StatusNotice::new(NoticeSource::FramesScan, "scan failed"));
        let _task = update(
            &mut gui,
            Message::OutputPicked(Some(PathBuf::from("/tmp/fastconv-output-ok-2"))),
        );
        assert_eq!(
            gui.status_notice
                .as_ref()
                .map(|notice| notice.message.as_str()),
            Some("scan failed")
        );

        // A Frames folder-scan error is not resolved by changing the output.
        gui.frames_running = true;
        let generation = gui.frames_folder_generation;
        let _task = update(
            &mut gui,
            Message::FramesFolderScanned {
                generation,
                path: PathBuf::from("/tmp/frames"),
                scanned: Err("scan exploded".to_owned()),
            },
        );
        assert_eq!(
            gui.status_notice.as_ref().map(|notice| notice.source),
            Some(NoticeSource::FramesScan)
        );
        let _task = update(
            &mut gui,
            Message::FramesOutputPicked(Some(PathBuf::from("/tmp/frames-out"))),
        );
        assert_eq!(
            gui.status_notice.as_ref().map(|notice| notice.source),
            Some(NoticeSource::FramesScan),
            "an output change must not clear a scan error"
        );
    }

    #[test]
    fn dropped_file_rejection_stays_visible_during_stack_encoding() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Stack;
        gui.stack_running = true;
        let _task = update(&mut gui, Message::FileDropped(PathBuf::from("notes.txt")));
        assert!(gui.stack_status.is_empty(), "{}", gui.stack_status);
        assert_eq!(
            gui.status_notice.as_ref().map(|notice| notice.source),
            Some(NoticeSource::StackIntake)
        );
    }

    #[test]
    fn drag_and_drop_routes_to_the_active_workspace() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let image = dir.path().join("frame_1.png");
        crate::test_support::write_tiny_png(&image, 4, 4)?;
        let video = dir.path().join("clip.mp4");

        let mut gui = test_gui();
        // Convert keeps its own queue path: neither tab's input list is touched.
        let _task = update(&mut gui, Message::FileDropped(image.clone()));
        assert_eq!(gui.frames.sources, Vec::<PathBuf>::new());
        assert_eq!(gui.stack.sources, Vec::<PathBuf>::new());

        let notes = dir.path().join("notes.txt");
        std::fs::write(&notes, b"not media")?;
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Frames));
        let _task = update(&mut gui, Message::FileDropped(video.clone()));
        assert_eq!(gui.frames.sources, vec![video.clone()]);
        // An unrelated file is rejected with an explicit reason.
        let _task = update(&mut gui, Message::FileDropped(notes));
        assert_eq!(gui.frames.sources.len(), 1);
        assert!(
            gui.frames_status.contains("Not a video or animated source"),
            "{}",
            gui.frames_status
        );

        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let _task = update(&mut gui, Message::FileDropped(image.clone()));
        assert_eq!(gui.stack.sources, vec![image.clone()]);
        // A dropped folder is scanned off-thread; the bounded result is applied
        // on the UI thread when the worker reports back.
        let folder = dir.path().to_path_buf();
        let _task = update(&mut gui, Message::FileDropped(folder.clone()));
        assert_eq!(gui.stack.sources, vec![image.clone()]);
        let scanned = stack::scan_image_folder_with_limit(&folder, stack::MAX_FOLDER_ENTRIES)?;
        // Hoist both values before the `&mut gui` call to avoid a double borrow.
        let generation = gui.stack_folder_generation;
        let seq = gui.stack_intake_next;
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq,
                path: folder,
                scanned: Ok(scanned),
            },
        );
        assert_eq!(gui.stack.sources.len(), 2);
        assert_eq!(gui.stack.sources[1], image);
        let _task = update(&mut gui, Message::FileDropped(video.clone()));
        assert_eq!(gui.stack.sources.len(), 2);
        assert!(gui.stack_status.contains("Not an image"));
        Ok(())
    }

    #[test]
    fn workspace_messages_update_the_drafts_without_touching_the_queue() {
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            PathBuf::from("a.png"),
            PathBuf::from("a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Frames));
        let _task = update(&mut gui, Message::FramesSetFormat(ImageOutputFormat::Jpeg));
        let _task = update(
            &mut gui,
            Message::FramesSetSelection(FramesSelectionChoice::Every),
        );
        let _task = update(&mut gui, Message::FramesSetEvery("7".to_owned()));
        let _task = update(
            &mut gui,
            Message::FramesSetBackend(FramesBackendChoice::Cpu),
        );
        assert_eq!(gui.frames.format, ImageOutputFormat::Jpeg);
        assert_eq!(gui.frames.selection, FramesSelectionChoice::Every);
        assert_eq!(gui.frames.every, "7");
        assert_eq!(gui.frames.backend, FramesBackendChoice::Cpu);
        assert_eq!(
            gui.jobs.len(),
            1,
            "workspace edits must not touch the queue"
        );

        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let _task = update(
            &mut gui,
            Message::StackSetContainer(VideoContainerFormat::Webm),
        );
        assert_eq!(gui.stack.container, VideoContainerFormat::Webm);
        assert_eq!(gui.stack.vcodec, TargetVideoCodec::Vp9);
        let _task = update(
            &mut gui,
            Message::StackSetContainer(VideoContainerFormat::Avi),
        );
        let _task = update(&mut gui, Message::StackSetCodec(TargetVideoCodec::Mjpeg));
        let _task = update(&mut gui, Message::StackSetRate(StackRateMode::Bitrate));
        assert_eq!(gui.stack.rate, StackRateMode::Quality);
        let _task = update(
            &mut gui,
            Message::StackSetBackend(StackBackendChoice::Nvenc),
        );
        assert_eq!(gui.stack.backend, StackBackendChoice::Nvenc);
        assert_eq!(gui.jobs.len(), 1);
    }

    #[test]
    fn execution_completion_updates_status_and_running_state() {
        let mut gui = test_gui();
        gui.frames_running = true;
        let report = FramesCompletion {
            frames_extracted: 4,
            width: 16,
            height: 16,
            format: ImageOutputFormat::Png,
            output_dir: PathBuf::from("/tmp/frames"),
            bytes: 1024,
            elapsed_ms: 12,
            fps: 200.0,
        };
        gui.frames_progress = 0.5;
        let _task = update(&mut gui, Message::FramesFinished(Ok(report.clone())));
        assert!(!gui.frames_running);
        assert_eq!(gui.frames_report, Some(report));
        assert_eq!(gui.frames_progress, 1.0);
        assert!(gui.frames_status.contains("Extracted 4 frame(s)"));
        let convert_status = gui.status.clone();
        gui.frames_progress = 0.5;
        let _task = update(
            &mut gui,
            Message::FramesFinished(Err(WorkspaceRunError::Failed("decode failed".to_owned()))),
        );
        assert_eq!(gui.frames_report, None);
        assert_eq!(gui.frames_progress, 0.0);
        assert!(gui.frames_status.contains("decode failed"));
        assert_eq!(
            gui.status, convert_status,
            "Frames must not overwrite Convert"
        );

        gui.stack_running = true;
        let report = StackCompletion {
            frames_encoded: 3,
            width: 4,
            height: 4,
            container: VideoContainerFormat::Gif,
            codec: TargetVideoCodec::Gif,
            fps: "15".to_owned(),
            backend: "cpu".to_owned(),
            target: PathBuf::from("/tmp/out.gif"),
            bytes: 512,
            elapsed_ms: 10,
            speed: 300.0,
        };
        gui.stack_progress = 0.5;
        let _task = update(&mut gui, Message::StackFinished(Ok(report.clone())));
        assert!(!gui.stack_running);
        assert_eq!(gui.stack_report, Some(report));
        assert_eq!(gui.stack_progress, 1.0);
        assert!(gui.stack_status.contains("Encoded 3 frame(s)"));
        let convert_status = gui.status.clone();
        gui.stack_progress = 0.5;
        let _task = update(
            &mut gui,
            Message::StackFinished(Err(WorkspaceRunError::Failed("no nvenc".to_owned()))),
        );
        assert_eq!(gui.stack_report, None);
        assert_eq!(gui.stack_progress, 0.0);
        assert!(gui.stack_status.contains("no nvenc"));
        assert_eq!(
            gui.status, convert_status,
            "Stack must not overwrite Convert"
        );
    }

    #[test]
    fn rows_added_during_a_run_never_inherit_its_outcome() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        gui.frames.output_dir = "/tmp/out".to_owned();
        add_frames_sources(&mut gui, 1);
        let _task = update(&mut gui, Message::FramesStart);
        assert!(gui.frames_running, "{}", gui.frames_status);

        // A source added mid-run is not part of the worker's snapshot.
        let _task = update(
            &mut gui,
            Message::FramesAddSource(PathBuf::from("late.mp4")),
        );
        gui.frames_running = false;
        let _task = update(
            &mut gui,
            Message::FramesFinished(Ok(FramesCompletion {
                frames_extracted: 1,
                width: 2,
                height: 2,
                format: ImageOutputFormat::Png,
                output_dir: PathBuf::from("/tmp/out"),
                bytes: 16,
                elapsed_ms: 1,
                fps: 1.0,
            })),
        );
        let statuses: Vec<_> = workspace_rows(&gui).iter().map(|row| row.status).collect();
        assert_eq!(
            statuses,
            vec![WorkspaceItemStatus::Completed, WorkspaceItemStatus::Queued]
        );

        // Removing the processed row drops only its own occurrence, so a
        // later re-add of the same path cannot inherit the old outcome.
        let _task = update(&mut gui, Message::FramesSelectRow(0));
        let _task = update(&mut gui, Message::FramesRemoveSelected);
        assert_eq!(gui.frames_run.covered, vec![false]);
    }

    #[test]
    fn snapshot_membership_follows_each_row_occurrence() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        gui.frames.output_dir = "/tmp/out".to_owned();
        add_frames_sources(&mut gui, 1);
        let _task = update(&mut gui, Message::FramesStart);
        assert!(gui.frames_running, "{}", gui.frames_status);

        // A duplicate added mid-run is a separate occurrence; removing the
        // new row must leave the running row covered.
        let _task = update(
            &mut gui,
            Message::FramesAddSource(PathBuf::from("clip-0.mp4")),
        );
        assert_eq!(gui.frames_run.covered, vec![true, false]);
        let _task = update(&mut gui, Message::FramesRemoveSource(1));
        assert_eq!(gui.frames_run.covered, vec![true]);
        assert_eq!(workspace_rows(&gui)[0].status, WorkspaceItemStatus::Running);
        gui.frames_running = false;
    }

    #[test]
    fn stack_reorder_moves_snapshot_membership_with_the_row() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Stack;
        gui.stack.target = "/tmp/out.gif".to_owned();
        add_stack_sources(&mut gui, 1);
        let _task = update(&mut gui, Message::StackStart);
        assert!(gui.stack_running, "{}", gui.stack_status);
        let _task = update(
            &mut gui,
            Message::StackAddSource(PathBuf::from("frame-1.png")),
        );
        assert_eq!(gui.stack_run.covered, vec![true, false]);
        let _task = update(&mut gui, Message::StackMoveDown(0));
        assert_eq!(gui.stack_run.covered, vec![false, true]);
        gui.stack_running = false;
    }

    #[test]
    fn invalid_workspace_input_is_reported_before_execution() {
        let mut gui = test_gui();
        let _task = update(&mut gui, Message::FramesStart);
        assert!(!gui.frames_running);
        assert!(gui.frames_status.contains("Invalid frames options"));
        let _task = update(&mut gui, Message::StackStart);
        assert!(!gui.stack_running);
        assert!(gui.stack_status.contains("Invalid stack options"));
    }

    #[test]
    fn frames_compression_picker_only_offers_modes_the_format_accepts() {
        assert_eq!(
            frames_compression_choices(ImageOutputFormat::Png),
            vec![
                FramesCompressionChoice::Default,
                FramesCompressionChoice::Lossless
            ]
        );
        assert_eq!(
            frames_compression_choices(ImageOutputFormat::Jpeg),
            vec![
                FramesCompressionChoice::Default,
                FramesCompressionChoice::Lossy
            ]
        );
        assert_eq!(
            frames_compression_choices(ImageOutputFormat::Webp),
            FramesCompressionChoice::ALL.to_vec()
        );
        for format in frames::OUTPUT_FORMATS {
            let choices = frames_compression_choices(format);
            assert!(choices.contains(&FramesCompressionChoice::Default));
            for choice in &choices {
                let mut draft = FramesDraft {
                    format,
                    ..FramesDraft::default()
                };
                draft.compression = *choice;
                if *choice == FramesCompressionChoice::Lossy {
                    "80".clone_into(&mut draft.quality);
                } else {
                    draft.quality.clear();
                }
                assert!(
                    draft.resolve_compression().is_ok(),
                    "{format}/{choice} must be a valid picker entry"
                );
            }
        }
    }

    #[test]
    fn selecting_lossy_restores_the_default_quality() {
        let mut gui = test_gui();
        let _task = update(
            &mut gui,
            Message::FramesSetCompression(FramesCompressionChoice::Lossless),
        );
        assert_eq!(gui.frames.quality, "");
        let _task = update(
            &mut gui,
            Message::FramesSetCompression(FramesCompressionChoice::Lossy),
        );
        assert_eq!(gui.frames.quality, "80");
    }

    #[test]
    fn cleared_stack_frames_invalidate_an_in_flight_folder_scan()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let image = dir.path().join("frame.png");
        crate::test_support::write_tiny_png(&image, 2, 2)?;
        let mut gui = test_gui();
        let _task = update(&mut gui, Message::StackAddSource(image.clone()));
        let stale = gui.stack_folder_generation;
        let stale_seq = gui.stack_intake_next;
        let _task = update(&mut gui, Message::StackClearSources);
        assert_ne!(gui.stack_folder_generation, stale);
        let scanned = stack::scan_image_folder_with_limit(dir.path(), stack::MAX_FOLDER_ENTRIES)?;
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation: stale,
                seq: stale_seq,
                path: dir.path().to_path_buf(),
                scanned: Ok(scanned),
            },
        );
        assert!(
            gui.stack.sources.is_empty(),
            "a scan invalidated by Clear must not repopulate the frame list"
        );
        Ok(())
    }

    #[test]
    fn clearing_sources_drops_stale_cancel_and_progress_state() {
        let mut gui = test_gui();
        gui.frames_cancelled = true;
        gui.frames_progress = 0.7;
        let _task = update(&mut gui, Message::FramesClearSources);
        assert!(!gui.frames_cancelled);
        assert_eq!(gui.frames_progress, 0.0);

        gui.stack_cancelled = true;
        gui.stack_progress = 0.9;
        let _task = update(&mut gui, Message::StackClearSources);
        assert!(!gui.stack_cancelled);
        assert_eq!(gui.stack_progress, 0.0);

        // A running extraction keeps its live cancelled/progress state.
        gui.frames_running = true;
        gui.frames_cancelled = true;
        gui.frames_progress = 0.5;
        let _task = update(&mut gui, Message::FramesClearSources);
        assert!(gui.frames_cancelled);
        assert!((gui.frames_progress - 0.5).abs() < f32::EPSILON);
        gui.frames_running = false;

        gui.stack_running = true;
        gui.stack_cancelled = true;
        gui.stack_progress = 0.25;
        let _task = update(&mut gui, Message::StackClearSources);
        assert!(gui.stack_cancelled);
        assert!((gui.stack_progress - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn stack_folder_scans_commit_in_request_order_when_finish_order_differs()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let folder_a = dir.path().join("a");
        let folder_b = dir.path().join("b");
        std::fs::create_dir(&folder_a)?;
        std::fs::create_dir(&folder_b)?;
        let image_a = folder_a.join("a.png");
        let image_b = folder_b.join("b.png");
        crate::test_support::write_tiny_png(&image_a, 2, 2)?;
        crate::test_support::write_tiny_png(&image_b, 2, 2)?;

        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let seq_a = gui.stack_intake_seq;
        let _task = update(&mut gui, Message::FileDropped(folder_a.clone()));
        let seq_b = gui.stack_intake_seq;
        let _task = update(&mut gui, Message::FileDropped(folder_b.clone()));

        let scanned_a = stack::scan_image_folder_with_limit(&folder_a, stack::MAX_FOLDER_ENTRIES)?;
        let scanned_b = stack::scan_image_folder_with_limit(&folder_b, stack::MAX_FOLDER_ENTRIES)?;
        let generation = gui.stack_folder_generation;
        // B finishes first: its frames must wait for A instead of landing early.
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq: seq_b,
                path: folder_b.clone(),
                scanned: Ok(scanned_b),
            },
        );
        assert_eq!(gui.stack.sources, Vec::<PathBuf>::new());

        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq: seq_a,
                path: folder_a,
                scanned: Ok(scanned_a),
            },
        );
        assert_eq!(gui.stack.sources, vec![image_a, image_b]);
        // Successful commits leave the status line to the live frame count.
        assert_eq!(status_bar_text(&gui), "2 frames in Stack");
        Ok(())
    }

    #[test]
    fn stack_status_keeps_scanning_note_while_a_later_scan_is_outstanding()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let folder_a = dir.path().join("a");
        let folder_b = dir.path().join("b");
        std::fs::create_dir(&folder_a)?;
        std::fs::create_dir(&folder_b)?;
        let image_a = folder_a.join("a.png");
        crate::test_support::write_tiny_png(&image_a, 2, 2)?;
        crate::test_support::write_tiny_png(&folder_b.join("b.png"), 2, 2)?;

        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let seq_a = gui.stack_intake_seq;
        let _task = update(&mut gui, Message::FileDropped(folder_a.clone()));
        let seq_b = gui.stack_intake_seq;
        let _task = update(&mut gui, Message::FileDropped(folder_b));
        let generation = gui.stack_folder_generation;

        // A commits first while B is still scanning and has no pending entry:
        // the progress note must come from the sequence counters, not the map.
        let scanned_a = stack::scan_image_folder_with_limit(&folder_a, stack::MAX_FOLDER_ENTRIES)?;
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq: seq_a,
                path: folder_a,
                scanned: Ok(scanned_a),
            },
        );
        assert_eq!(gui.stack.sources, vec![image_a]);
        assert_eq!(status_bar_text(&gui), "Scanning folder…");
        assert_ne!(gui.stack_intake_next, gui.stack_intake_seq);

        let scanned_b =
            stack::scan_image_folder_with_limit(&dir.path().join("b"), stack::MAX_FOLDER_ENTRIES)?;
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq: seq_b,
                path: dir.path().join("b"),
                scanned: Ok(scanned_b),
            },
        );
        assert_eq!(status_bar_text(&gui), "2 frames in Stack");
        assert_eq!(gui.stack_intake_next, gui.stack_intake_seq);
        Ok(())
    }

    #[test]
    fn stack_file_added_during_a_folder_scan_commits_after_the_folder()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let folder = dir.path().join("folder");
        std::fs::create_dir(&folder)?;
        let folder_image = folder.join("a.png");
        let loose_image = dir.path().join("b.png");
        crate::test_support::write_tiny_png(&folder_image, 2, 2)?;
        crate::test_support::write_tiny_png(&loose_image, 2, 2)?;

        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let seq_folder = gui.stack_intake_seq;
        let _task = update(&mut gui, Message::FileDropped(folder.clone()));
        // The file arrives after the folder request but is ready immediately;
        // it must still be withheld until the folder's scan result is committed.
        let _task = update(&mut gui, Message::StackAddSource(loose_image.clone()));
        assert_eq!(gui.stack.sources, Vec::<PathBuf>::new());

        let scanned = stack::scan_image_folder_with_limit(&folder, stack::MAX_FOLDER_ENTRIES)?;
        let generation = gui.stack_folder_generation;
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq: seq_folder,
                path: folder,
                scanned: Ok(scanned),
            },
        );
        assert_eq!(gui.stack.sources, vec![folder_image, loose_image]);
        Ok(())
    }

    #[test]
    fn stack_start_waits_for_pending_intake() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let seed = dir.path().join("seed.png");
        crate::test_support::write_tiny_png(&seed, 2, 2)?;
        let folder = dir.path().join("folder");
        std::fs::create_dir(&folder)?;
        crate::test_support::write_tiny_png(&folder.join("extra.png"), 2, 2)?;

        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let _task = update(
            &mut gui,
            Message::StackTargetText(dir.path().join("out.gif").to_string_lossy().into_owned()),
        );
        let _task = update(&mut gui, Message::StackAddSource(seed));
        assert_eq!(gui.stack.sources.len(), 1);

        let seq = gui.stack_intake_seq;
        let _task = update(&mut gui, Message::FileDropped(folder.clone()));
        assert_ne!(gui.stack_intake_next, gui.stack_intake_seq);
        let _task = update(&mut gui, Message::StackStart);
        assert!(!gui.stack_running);
        assert!(gui.stack_status.contains("intake"), "{}", gui.stack_status);

        let scanned = stack::scan_image_folder_with_limit(&folder, stack::MAX_FOLDER_ENTRIES)?;
        let generation = gui.stack_folder_generation;
        let _task = update(
            &mut gui,
            Message::StackFolderScanned {
                generation,
                seq,
                path: folder,
                scanned: Ok(scanned),
            },
        );
        assert_eq!(gui.stack_intake_next, gui.stack_intake_seq);
        let _task = update(&mut gui, Message::StackStart);
        assert!(gui.stack_running, "{}", gui.stack_status);
        assert_eq!(gui.stack_progress, 0.0);
        Ok(())
    }

    #[test]
    fn stack_rejects_a_picked_target_rewritten_onto_an_existing_file()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let frame = dir.path().join("frame.png");
        crate::test_support::write_tiny_png(&frame, 2, 2)?;
        let existing = dir.path().join("clip.gif");
        std::fs::write(&existing, b"existing clip")?;

        let mut gui = test_gui();
        let _task = update(&mut gui, Message::StackAddSource(frame));
        let _task = update(
            &mut gui,
            Message::StackTargetFilePicked(Some(dir.path().join("clip.webm"))),
        );
        assert_eq!(gui.stack.target, existing.to_string_lossy().into_owned());
        let _task = update(&mut gui, Message::StackStart);
        assert!(!gui.stack_running);
        assert!(
            gui.stack_status.contains("already exists"),
            "{}",
            gui.stack_status
        );
        assert!(
            gui.stack_status.contains("clip.webm"),
            "{}",
            gui.stack_status
        );
        Ok(())
    }

    #[test]
    fn picked_frames_output_dir_survives_start_and_text_edit_clears_it() {
        let mut gui = test_gui();
        let picked = PathBuf::from("/tmp/out/frames ");
        let _task = update(&mut gui, Message::FramesOutputPicked(Some(picked.clone())));
        assert_eq!(gui.frames.picked_output_dir, Some(picked.clone()));
        let _task = update(
            &mut gui,
            Message::FramesAddSource(PathBuf::from("clip.gif")),
        );
        let _task = update(&mut gui, Message::FramesStart);
        assert!(gui.frames_running, "{}", gui.frames_status);
        assert_eq!(gui.frames_progress, 0.0);
        assert_eq!(gui.frames.output_dirs(), vec![picked]);

        let _task = update(&mut gui, Message::FramesOutputText("typed/out".to_owned()));
        assert_eq!(gui.frames.picked_output_dir, None);
        assert_eq!(gui.frames.output_dirs(), vec![PathBuf::from("typed/out")]);
    }

    #[test]
    fn picked_stack_folder_keeps_native_target_and_text_edit_clears_it() {
        let mut gui = test_gui();
        let folder = PathBuf::from("/tmp/stack frames ");
        let _task = update(
            &mut gui,
            Message::StackTargetFolderPicked(Some(folder.clone())),
        );
        let suggested = folder.join("stack.gif");
        assert_eq!(gui.stack.picked_target, Some(suggested.clone()));
        assert_eq!(gui.stack.resolve_target(), Ok(suggested.clone()));
        assert_eq!(gui.stack_picked_target, Some(suggested));

        let _task = update(
            &mut gui,
            Message::StackTargetText("typed/out.gif".to_owned()),
        );
        assert_eq!(gui.stack.picked_target, None);
        assert_eq!(gui.stack_picked_target, None);
        assert_eq!(
            gui.stack.resolve_target(),
            Ok(PathBuf::from("typed/out.gif"))
        );
    }

    #[test]
    fn stack_never_executes_a_source_that_became_a_directory()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let source = dir.path().join("frames.png");
        std::fs::create_dir(&source)?;
        let mut gui = test_gui();
        gui.stack.sources.push(source.clone());
        gui.stack.target = dir.path().join("out.gif").to_string_lossy().into_owned();
        let _task = update(&mut gui, Message::StackStart);
        assert!(!gui.stack_running);
        assert!(
            gui.stack_status.contains("is now a directory"),
            "{}",
            gui.stack_status
        );
        Ok(())
    }

    #[test]
    fn every_workspace_view_renders_without_a_display() {
        let mut gui = test_gui();
        for tab in WorkspaceTab::ALL {
            let _task = update(&mut gui, Message::SetWorkspaceTab(tab));
            {
                let _element = view(&gui);
            }
        }
        gui.options_open = true;
        gui.fx_open = true;
        gui.hw_open = true;
        {
            let _element = view(&gui);
        }
        gui.set_format_for_kind(JobMediaKind::Image, TargetFormat::Bmp);
        {
            let _element = view(&gui);
        }
    }

    #[test]
    fn workspace_tables_render_every_row_position_selected_and_unselected() {
        let mut gui = test_gui();
        for id in 1..=5 {
            add_test_job(&mut gui, id);
        }
        add_frames_sources(&mut gui, 5);
        gui.frames_run.added(5);
        add_stack_sources(&mut gui, 5);
        gui.stack_run.added(5);
        for window_width in [MIN_WINDOW_WIDTH, DEFAULT_WINDOW_WIDTH] {
            gui.window_width = window_width;
            for tab in WorkspaceTab::ALL {
                gui.workspace_tab = tab;
                // First, middle and last row, each selected and unselected.
                for (index, selected) in [
                    (0, false),
                    (0, true),
                    (2, false),
                    (2, true),
                    (4, false),
                    (4, true),
                ] {
                    match tab {
                        WorkspaceTab::Convert => {
                            gui.selected_ids.clear();
                            if selected && let Some(job) = gui.jobs.get(index) {
                                gui.selected_ids.insert(job.id);
                            }
                        }
                        WorkspaceTab::Frames => {
                            gui.frames_selected.clear();
                            if selected {
                                gui.frames_selected.insert(index);
                            }
                        }
                        WorkspaceTab::Stack => {
                            gui.stack_selected.clear();
                            if selected {
                                gui.stack_selected.insert(index);
                            }
                        }
                    }
                    let _element = view(&gui);
                }
            }
        }
    }

    #[test]
    fn pending_job_is_revalidated_before_a_late_draft_edit_launches_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            dir.path().join("a.png"),
            dir.path().join("a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        gui.jobs.push(JobEntry::new(
            2,
            dir.path().join("b.png"),
            dir.path().join("b.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        ));
        let _task = gui.start();
        assert_eq!(gui.pending_batch.len(), 1);
        assert_eq!(gui.pending_batch[0], 2);
        // Editing quality after Start must not silently apply to job 2.
        gui.options.image.quality = "101".to_owned();
        assert!(
            gui.launch_validation_error(&VecDeque::from([2])).is_some(),
            "the edited draft must be invalid for the pending job"
        );
        let _task = finish_job(&mut gui, 1, JobOutcome::Completed(completed_summary(1)));
        assert_eq!(
            gui.jobs[1].status,
            JobStatus::Queued,
            "the pending row must stay recoverable: {:?}",
            gui.jobs[1].status
        );
        assert!(
            gui.status.contains("Pending job not started"),
            "{}",
            gui.status
        );
        assert!(!gui.running);

        // Correcting the draft lets the still-queued job be started again.
        gui.options.image.quality.clear();
        let _task = gui.start();
        assert!(gui.running);
        assert_eq!(gui.jobs[1].status, JobStatus::Running);
        Ok(())
    }

    #[test]
    fn batch_progress_fraction_is_clamped_and_nan_safe() {
        assert_eq!(batch_progress_fraction(0, 4, 0.0), 0.0);
        assert_eq!(batch_progress_fraction(2, 4, 0.5), 0.625);
        assert_eq!(batch_progress_fraction(3, 4, 1.0), 1.0);
        assert_eq!(batch_progress_fraction(0, 0, 0.0), 0.0);
        assert_eq!(batch_progress_fraction(1, 4, f32::NAN), 0.25);
        assert_eq!(batch_progress_fraction(1, 4, f32::INFINITY), 0.25);
        assert_eq!(batch_progress_fraction(9, 4, 1.0), 1.0);
    }

    #[test]
    fn progress_advances_smoothly_across_a_multi_file_batch()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        for id in 1..=3 {
            add_job_in(&mut gui, dir.path(), id, JobMediaKind::Image, "webp");
        }
        let _task = gui.start();
        assert_eq!(gui.batch_total, 3);
        assert_eq!(gui.batch_completed, 0);
        assert_eq!(gui.progress, 0.0);

        // Mid-job: 40% of the first file.
        gui.observer.on_progress(4, Some(10));
        tick(&mut gui);
        assert!((gui.progress - 4.0 / 30.0).abs() < 1e-6);

        // First job completes and the second starts: no reset to 0%.
        let _task = finish_job(&mut gui, 1, JobOutcome::Completed(completed_summary(1)));
        assert!(gui.running);
        assert_eq!(gui.batch_completed, 1);
        assert_eq!(gui.progress, 1.0 / 3.0);
        assert_eq!(gui.jobs[1].status, JobStatus::Running);

        // Second job is unknown-total: progress rides on the batch only.
        gui.observer.on_progress(7, None);
        tick(&mut gui);
        assert!((gui.progress - 1.0 / 3.0).abs() < 1e-6);

        // A failed job still counts as finished for the batch bar.
        let _task = finish_job(&mut gui, 2, JobOutcome::Failed("boom".to_owned()));
        assert!(gui.running);
        assert_eq!(gui.batch_completed, 2);
        assert_eq!(gui.progress, 2.0 / 3.0);

        // Last job completes: the bar reaches 100%.
        let _task = finish_job(&mut gui, 3, JobOutcome::Completed(completed_summary(3)));
        assert!(!gui.running);
        assert_eq!(gui.progress, 1.0);
        Ok(())
    }

    #[test]
    fn single_file_determinate_progress_advances_row_and_batch_bar()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        let _task = gui.start();

        gui.observer.on_progress(2, Some(8));
        tick(&mut gui);
        assert_eq!(gui.jobs[0].progress, 25);
        assert!((gui.progress - 0.25).abs() < 1e-6);

        gui.observer.on_progress(6, Some(8));
        tick(&mut gui);
        assert_eq!(gui.jobs[0].progress, 75);
        assert!(gui.progress > 0.7, "{}", gui.progress);
        Ok(())
    }

    #[test]
    fn phase_changes_never_move_batch_or_row_progress_backwards()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        add_job_in(&mut gui, dir.path(), 1, JobMediaKind::Image, "webp");
        let _task = gui.start();

        gui.observer.on_progress(6, Some(8));
        tick(&mut gui);
        let batch = gui.progress;
        let row = gui.jobs[0].progress;
        assert_eq!(row, 75);
        assert!(batch > 0.7, "{batch}");

        // A later indeterminate window reports no fraction: neither bar may
        // move backwards.
        gui.observer.on_progress(7, None);
        tick(&mut gui);
        assert_eq!(gui.progress, batch, "batch bar moved backwards");
        assert_eq!(gui.jobs[0].progress, row, "active row moved backwards");

        // A corrected, larger total lowers the fraction: still no regression.
        gui.observer.on_progress(7, Some(80));
        tick(&mut gui);
        assert_eq!(gui.progress, batch, "batch bar moved backwards");
        assert_eq!(gui.jobs[0].progress, row, "active row moved backwards");
        Ok(())
    }

    #[test]
    fn unknown_total_running_jobs_report_processing_n_instead_of_frozen_zero() {
        let observer = GuiExecutionObserver::new();
        assert_eq!(processing_label(&observer), None);
        observer.on_progress(5, None);
        assert_eq!(
            processing_label(&observer),
            Some("Processing (5)...".to_owned())
        );
        observer.on_progress(6, Some(20));
        assert_eq!(processing_label(&observer), None);
    }

    #[test]
    fn tick_polls_the_frames_and_stack_observers() {
        let mut gui = test_gui();
        gui.frames_running = true;
        gui.stack_running = true;
        gui.frames_observer.on_progress(3, Some(9));
        gui.stack_observer.on_progress(1, Some(4));
        tick(&mut gui);
        assert!((gui.frames_progress - 1.0 / 3.0).abs() < 1e-6);
        assert!((gui.stack_progress - 0.25).abs() < 1e-6);
        assert!(
            !gui.running,
            "tick must not start the Convert surface by itself"
        );
    }

    #[test]
    fn tick_reports_cancellation_immediately() {
        let mut gui = test_gui();
        gui.running = true;
        gui.observer.cancel();
        tick(&mut gui);
        assert_eq!(gui.status, "Cancelling…");
    }

    #[test]
    fn column_widths_clamp_and_resize_drags_update_widths() {
        let mut gui = test_gui();
        assert_eq!(gui.column_widths, DEFAULT_COLUMN_WIDTHS);
        assert_eq!(clamp_column_width(0, f32::NAN), DEFAULT_COLUMN_WIDTHS[0]);
        assert_eq!(
            clamp_column_width(0, f32::INFINITY),
            DEFAULT_COLUMN_WIDTHS[0]
        );
        assert_eq!(clamp_column_width(1, 4.0), MIN_COLUMN_WIDTH);
        assert_eq!(clamp_column_width(1, 900.0), MAX_COLUMN_WIDTH);

        // Without a known cursor position the drag anchors on the first move.
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        assert_eq!(
            gui.active_resize,
            Some(ColumnResizeDrag {
                column: 0,
                start_x: None,
                start_width: DEFAULT_COLUMN_WIDTHS[0],
                rebase_on_move: false,
            })
        );
        let _task = update(&mut gui, Message::PointerMoved { x: 200.0 });
        assert_eq!(
            gui.active_resize,
            Some(ColumnResizeDrag {
                column: 0,
                start_x: Some(200.0),
                start_width: DEFAULT_COLUMN_WIDTHS[0],
                rebase_on_move: false,
            })
        );
        assert_eq!(gui.column_widths[0], DEFAULT_COLUMN_WIDTHS[0]);
        let _task = update(&mut gui, Message::PointerMoved { x: 260.0 });
        assert_eq!(gui.column_widths[0], DEFAULT_COLUMN_WIDTHS[0] + 60.0);
        let _task = update(&mut gui, Message::PointerMoved { x: 900.0 });
        assert_eq!(gui.column_widths[0], MAX_COLUMN_WIDTH);

        // Releasing the button ends the drag; widths survive.
        let _task = update(&mut gui, Message::ColumnResizeEnd);
        assert_eq!(gui.active_resize, None);
        assert_eq!(gui.column_widths[0], MAX_COLUMN_WIDTH);
    }

    #[test]
    fn the_resize_drag_measures_from_the_press_position() {
        let mut gui = test_gui();
        // The cursor sits on the handle when the button goes down.
        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 2 });
        assert_eq!(
            gui.active_resize,
            Some(ColumnResizeDrag {
                column: 2,
                start_x: Some(320.0),
                start_width: DEFAULT_COLUMN_WIDTHS[2],
                rebase_on_move: false,
            })
        );

        // The very first movement already resizes the column.
        let _task = update(&mut gui, Message::PointerMoved { x: 350.0 });
        assert_eq!(gui.column_widths[2], DEFAULT_COLUMN_WIDTHS[2] + 30.0);
    }

    #[test]
    fn leaving_a_handle_keeps_the_live_cursor_position() {
        let mut gui = test_gui();
        // The pointer listener is always installed, so the tracked position is
        // the live cursor position — never a leftover from another handle.
        let _task = update(&mut gui, Message::PointerMoved { x: 120.0 });
        let _task = update(&mut gui, Message::ColumnResizeHoverEnd);
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        assert_eq!(
            gui.active_resize,
            Some(ColumnResizeDrag {
                column: 0,
                start_x: Some(120.0),
                start_width: DEFAULT_COLUMN_WIDTHS[0],
                rebase_on_move: false,
            }),
            "a hover-end must not wipe the cursor position the next press needs"
        );
    }

    #[test]
    fn the_hover_press_drag_order_resizes_on_the_first_movement() {
        let mut gui = test_gui();
        // The real event order: the cursor moves onto the handle, the handle's
        // hover message arrives, the user presses without moving again.
        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeHover { column: 2 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 2 });
        assert_eq!(
            gui.active_resize.map(|drag| drag.start_x),
            Some(Some(320.0)),
            "the position must be known before the button goes down"
        );

        // A single movement followed by the release must already resize.
        let _task = update(&mut gui, Message::PointerMoved { x: 350.0 });
        assert_eq!(gui.column_widths[2], DEFAULT_COLUMN_WIDTHS[2] + 30.0);
        let _task = update(&mut gui, Message::ColumnResizeEnd);
        assert_eq!(gui.column_widths[2], DEFAULT_COLUMN_WIDTHS[2] + 30.0);
    }

    #[test]
    fn a_fitted_table_drags_from_the_displayed_width() {
        let mut gui = test_gui();
        // In the minimum window the requested widths are shrunk to fit.
        let _task = update(
            &mut gui,
            Message::WindowResized {
                width: MIN_WINDOW_WIDTH,
                height: MIN_WINDOW_HEIGHT,
            },
        );
        let budget = table_column_budget(gui.window_width);
        let fitted = fit_column_widths(&gui.column_widths, budget);
        assert!(
            fitted[0] < gui.column_widths[0],
            "the test needs a fitted table: the displayed width must be smaller"
        );

        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        assert_eq!(
            gui.active_resize.map(|drag| drag.start_width),
            Some(clamp_column_width(0, fitted[0])),
            "the drag must start from the displayed width, not the requested one"
        );

        // Dragging 50 px left changes the requested width from the fitted
        // baseline, so the handle moves instead of staying in place.
        let _task = update(&mut gui, Message::PointerMoved { x: 270.0 });
        assert_eq!(
            gui.column_widths[0],
            clamp_column_width(0, fitted[0]) - 50.0
        );
        let _task = update(&mut gui, Message::ColumnResizeEnd);

        // A press without any movement leaves the requested widths alone.
        let before = gui.column_widths;
        let _task = update(&mut gui, Message::PointerMoved { x: 200.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        let _task = update(&mut gui, Message::ColumnResizeEnd);
        assert_eq!(gui.column_widths, before);

        // A rightward drag must also track the cursor: the excess is taken
        // from the other columns instead of being refitted away, so the
        // *displayed* width grows by exactly the drag delta.
        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        let start = gui.column_widths[0];
        let _task = update(&mut gui, Message::PointerMoved { x: 370.0 });
        let displayed = fit_column_widths(&gui.column_widths, budget);
        assert!(
            (displayed[0] - (start + 50.0)).abs() < 0.5,
            "the displayed handle must follow the cursor: {} vs {}",
            displayed[0],
            start + 50.0
        );
        let _task = update(&mut gui, Message::ColumnResizeEnd);

        // A drag further left than the fitted width allows clamps to the
        // hard minimum instead of going negative.
        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        let _task = update(&mut gui, Message::PointerMoved { x: 120.0 });
        assert_eq!(gui.column_widths[0], MIN_COLUMN_WIDTH);
    }

    #[test]
    fn resizing_a_middle_column_keeps_the_preceding_columns_fixed() {
        let mut gui = test_gui();
        let _task = update(
            &mut gui,
            Message::WindowResized {
                width: MIN_WINDOW_WIDTH,
                height: MIN_WINDOW_HEIGHT,
            },
        );
        let budget = table_column_budget(gui.window_width);
        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 2 });
        let before = fit_column_widths(&gui.column_widths, budget);

        // Dragging Target right must move its handle by the delta; the columns
        // to its left must not shrink, or the handle would move less than the
        // cursor.
        let _task = update(&mut gui, Message::PointerMoved { x: 370.0 });
        let after = fit_column_widths(&gui.column_widths, budget);
        assert!((after[0] - before[0]).abs() < 0.01);
        assert!((after[1] - before[1]).abs() < 0.01);
        assert!(
            (after[2] - (before[2] + 50.0)).abs() < 0.5,
            "the dragged handle must follow the cursor: {} vs {}",
            after[2],
            before[2] + 50.0
        );

        // When the later columns hit their minimum the dragged column cannot
        // grow further, so the table still fits.
        let _task = update(&mut gui, Message::PointerMoved { x: 20_000.0 });
        let total: f32 = gui.column_widths.iter().sum();
        assert!(
            total <= budget + 0.5,
            "the table must still fit after the clamp: {total} vs {budget}"
        );
        for width in gui.column_widths.iter().skip(3) {
            assert_eq!(*width, MIN_COLUMN_WIDTH, "later columns are at minimum");
        }
    }

    #[test]
    fn the_table_columns_always_fit_the_window() {
        assert_eq!(
            COLUMN_COUNT, 6,
            "the pixel constants mirror the column count"
        );
        // The default table fits the default window without shrinking.
        let default_budget = table_column_budget(DEFAULT_WINDOW_WIDTH);
        let defaults: f32 = DEFAULT_COLUMN_WIDTHS.iter().sum();
        assert!(
            defaults <= default_budget,
            "the default columns ({defaults}) must fit the default window ({default_budget})"
        );
        assert_eq!(
            fit_column_widths(&DEFAULT_COLUMN_WIDTHS, default_budget),
            DEFAULT_COLUMN_WIDTHS
        );

        // A narrow window shrinks the columns instead of pushing the last one
        // out of reach.
        let narrow_budget = table_column_budget(MIN_WINDOW_WIDTH);
        let fitted = fit_column_widths(&DEFAULT_COLUMN_WIDTHS, narrow_budget);
        let fitted_total: f32 = fitted.iter().sum();
        assert!(
            fitted_total <= narrow_budget + 0.5,
            "the fitted columns ({fitted_total}) must fit the minimum window ({narrow_budget})"
        );
        for width in fitted {
            assert!(
                width >= MIN_COLUMN_WIDTH - 0.5,
                "no column may shrink below the minimum: {width}"
            );
        }

        // A window smaller than the supported minimum still keeps the table
        // usable down to the per-column minimums.
        let tiny = fit_column_widths(&DEFAULT_COLUMN_WIDTHS, 1.0);
        let tiny_total: f32 = tiny.iter().sum();
        assert!(tiny_total <= COLUMN_COUNT_F32 * MIN_COLUMN_WIDTH + 0.5);

        // A non-finite budget keeps the requested widths untouched.
        assert_eq!(
            fit_column_widths(&DEFAULT_COLUMN_WIDTHS, f32::NAN),
            DEFAULT_COLUMN_WIDTHS
        );
    }

    #[test]
    fn workspace_budgets_reserve_exactly_the_rendered_handles() {
        assert_eq!(STACK_REORDER_WIDTH, 58.0);
        for window in [MIN_WINDOW_WIDTH, DEFAULT_WINDOW_WIDTH, 1920.0, 3840.0] {
            let full = table_column_budget(window);
            for tab in [WorkspaceTab::Convert, WorkspaceTab::Frames] {
                assert_eq!(
                    workspace_column_budget(tab, window),
                    full,
                    "{} has no reorder column or trailing handle",
                    tab.label()
                );
            }
            let stack = workspace_column_budget(WorkspaceTab::Stack, window);
            assert_eq!(
                stack,
                (full - STACK_REORDER_WIDTH - HANDLE_WIDTH).max(288.0),
                "Stack reserves the Order column and the sixth handle"
            );
            // Columns plus the reorder column and its trailing handle must fit
            // exactly inside the budget the window offers.
            let widths = fit_column_widths(&DEFAULT_COLUMN_WIDTHS, stack);
            let columns: f32 = widths.iter().sum();
            assert!(
                columns + STACK_REORDER_WIDTH + HANDLE_WIDTH <= full + 0.5,
                "Stack header and reorder controls must not clip into the scrollbar: {} vs {full}",
                columns + STACK_REORDER_WIDTH + HANDLE_WIDTH
            );
            for width in widths {
                assert!(width >= MIN_COLUMN_WIDTH - 0.5);
            }
        }
    }

    #[test]
    fn stack_column_drag_uses_the_stack_budget_without_jumping() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Stack;
        let _task = update(
            &mut gui,
            Message::WindowResized {
                width: MIN_WINDOW_WIDTH,
                height: MIN_WINDOW_HEIGHT,
            },
        );
        let budget = workspace_column_budget(WorkspaceTab::Stack, gui.window_width);
        let before = fit_column_widths(&gui.column_widths, budget);

        let _task = update(&mut gui, Message::PointerMoved { x: 320.0 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 0 });
        let _task = update(&mut gui, Message::PointerMoved { x: 370.0 });

        // The Stack table shows its columns inside the reduced budget; the drag
        // must be measured against that same budget or the handle jumps by the
        // reorder column width on the first movement.
        let after = fit_column_widths(&gui.column_widths, budget);
        assert!(
            (after[0] - (before[0] + 50.0)).abs() < 0.5,
            "the Stack handle must follow the cursor 1:1: {} vs {}",
            after[0],
            before[0] + 50.0
        );
        let total: f32 = after.iter().sum();
        assert!(
            total + STACK_REORDER_WIDTH + HANDLE_WIDTH
                <= table_column_budget(gui.window_width) + 0.5,
            "the dragged Stack table must still fit: {}",
            total + STACK_REORDER_WIDTH + HANDLE_WIDTH
        );
    }

    #[test]
    fn workspace_toolbars_wrap_only_below_the_compact_threshold() {
        assert!(toolbar_wraps(MIN_WINDOW_WIDTH));
        assert!(!toolbar_wraps(DEFAULT_WINDOW_WIDTH));
        assert!(!toolbar_wraps(COMPACT_TOOLBAR_WRAP_WIDTH));

        let mut gui = test_gui();
        for tab in [WorkspaceTab::Frames, WorkspaceTab::Stack] {
            gui.workspace_tab = tab;
            for width in [MIN_WINDOW_WIDTH, DEFAULT_WINDOW_WIDTH] {
                gui.window_width = width;
                let _element = view(&gui);
                assert_eq!(toolbar_wraps(width), width < COMPACT_TOOLBAR_WRAP_WIDTH);
            }
        }
    }

    #[test]
    fn target_picker_fits_every_video_label_on_one_line() {
        let longest = TargetFormat::VIDEO_TARGETS
            .iter()
            .map(|format| format.label_for(JobMediaKind::Video).chars().count())
            .fold(0, usize::max);
        assert!(longest <= 14, "longest label is {longest} chars");
        // 8px per glyph plus pick-list padding and the dropdown handle.
        let required = f32::from(u16::try_from(longest).unwrap_or(u16::MAX)) * 8.0 + 60.0;
        assert!(
            TARGET_FORMAT_PICKER_WIDTH >= required,
            "{TARGET_FORMAT_PICKER_WIDTH}px would clip a {longest}-char label"
        );
        const { assert!(TARGET_FORMAT_PICKER_WIDTH >= 180.0) };
    }

    #[test]
    fn a_window_resize_refits_the_table() {
        let mut gui = test_gui();
        assert_eq!(gui.window_width, DEFAULT_WINDOW_WIDTH);
        let _task = update(
            &mut gui,
            Message::WindowResized {
                width: MIN_WINDOW_WIDTH,
                height: MIN_WINDOW_HEIGHT,
            },
        );
        assert_eq!(gui.window_width, MIN_WINDOW_WIDTH);
        assert_eq!(gui.window_height, MIN_WINDOW_HEIGHT);
        let budget = table_column_budget(gui.window_width);
        let fitted = fit_column_widths(&gui.column_widths, budget);
        let total: f32 = fitted.iter().sum();
        assert!(total <= budget + 0.5);

        // Nonsense sizes never reach the layout.
        let _task = update(
            &mut gui,
            Message::WindowResized {
                width: f32::NAN,
                height: f32::NAN,
            },
        );
        assert_eq!(gui.window_width, MIN_WINDOW_WIDTH);
        assert_eq!(gui.window_height, MIN_WINDOW_HEIGHT);
        let _task = update(
            &mut gui,
            Message::WindowResized {
                width: -10.0,
                height: -10.0,
            },
        );
        assert_eq!(gui.window_width, MIN_WINDOW_WIDTH);
        assert_eq!(gui.window_height, MIN_WINDOW_HEIGHT);
    }

    #[test]
    fn running_job_without_measurable_progress_shows_ellipsis_not_frozen_zero() {
        let mut job = JobEntry::new(
            1,
            PathBuf::from("in.png"),
            PathBuf::from("out.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        );
        job.status = JobStatus::Running;
        job.progress = 0;
        let (_, label, _) = status_presentation(&job, false, None);
        assert_eq!(label, "Running…");
        job.progress = 37;
        let (_, label, _) = status_presentation(&job, false, None);
        assert_eq!(label, "Running 37%");
    }

    #[test]
    fn progress_percent_never_rounds_incomplete_work_to_a_hundred() {
        assert_eq!(progress_percent(0.25), 25);
        assert_eq!(progress_percent(0.996), 99);
        assert_eq!(progress_percent(0.999), 99);
        assert_eq!(progress_percent(1.0), 100);
        assert_eq!(progress_percent(f32::NAN), 0);
    }

    #[test]
    fn progress_percent_label_hides_unmeasurable_zero() {
        let observer = GuiExecutionObserver::new();
        // Startup: no total and no units yet, so no percentage is honest.
        assert_eq!(progress_percent_label(&observer, true, 1, 0.0), None);
        // Indeterminate units: the unit count is shown instead.
        observer.on_progress(3, None);
        assert_eq!(progress_percent_label(&observer, true, 1, 0.0), None);
        // A multi-file batch keeps its meaningful overall fraction.
        assert_eq!(
            progress_percent_label(&observer, true, 2, 0.25),
            Some("25%".to_owned())
        );
        // Determinate progress always shows the percentage.
        observer.on_progress(1, Some(4));
        assert_eq!(
            progress_percent_label(&observer, true, 1, 0.25),
            Some("25%".to_owned())
        );
        // After the run there is a final fraction to show.
        assert_eq!(
            progress_percent_label(&observer, false, 1, 1.0),
            Some("100%".to_owned())
        );
    }

    #[test]
    fn status_column_presentation_covers_every_job_state() {
        let mut job = JobEntry::new(
            1,
            PathBuf::from("in.png"),
            PathBuf::from("out.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Cpu,
        );
        let (glyph, label, color) = status_presentation(&job, false, None);
        assert_eq!(glyph, icons::CLOCK);
        assert_eq!(label, "Queued");
        assert_eq!(color, theme::MUTED);

        job.status = JobStatus::Running;
        job.progress = 42;
        let (glyph, label, color) = status_presentation(&job, false, None);
        assert_eq!(glyph, icons::CLOCK);
        assert_eq!(label, "Running 42%");
        assert_eq!(color, theme::ACCENT);
        let (_, label, _) =
            status_presentation(&job, false, Some("Processing (7)...".to_owned().as_str()));
        assert_eq!(label, "Processing (7)...");

        job.status = JobStatus::Completed;
        let (glyph, label, color) = status_presentation(&job, false, None);
        assert_eq!(glyph, icons::CHECK);
        assert_eq!(label, "Done");
        assert_eq!(color, theme::SUCCESS);

        job.status = JobStatus::Failed("encoder exploded".to_owned());
        let (glyph, label, _) = status_presentation(&job, false, None);
        assert_eq!(glyph, icons::STATUS_X);
        assert_eq!(label, "encoder exploded");

        job.status = JobStatus::Cancelled;
        let (glyph, label, color) = status_presentation(&job, false, None);
        assert_eq!(glyph, icons::STATUS_X);
        assert_eq!(label, "Cancelled");
        assert_eq!(color, theme::ERROR);

        // Selected rows switch every tint to the high-contrast selected text.
        for status in [
            JobStatus::Queued,
            JobStatus::Running,
            JobStatus::Completed,
            JobStatus::Failed("x".to_owned()),
            JobStatus::Cancelled,
        ] {
            job.status = status;
            let (_, _, color) = status_presentation(&job, true, None);
            assert_eq!(color, theme::SELECTED_TEXT);
        }
    }

    #[test]
    fn plain_click_selects_a_single_row_and_sets_the_anchor() {
        let mut gui = test_gui();
        for id in 1..=3 {
            add_test_job(&mut gui, id);
        }
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.selected_ids, BTreeSet::from([2]));
        assert_eq!(gui.selection_anchor, Some(2));
    }

    #[test]
    fn ctrl_click_toggles_rows_in_and_out_of_the_selection() {
        let mut gui = test_gui();
        for id in 1..=3 {
            add_test_job(&mut gui, id);
        }
        let _task = update(&mut gui, Message::SelectJob(1));
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::CTRL),
        );
        let _task = update(&mut gui, Message::SelectJob(3));
        assert_eq!(gui.selected_ids, BTreeSet::from([1, 3]));
        let _task = update(&mut gui, Message::SelectJob(1));
        assert_eq!(gui.selected_ids, BTreeSet::from([3]));
    }

    #[test]
    fn the_toolbar_follows_the_focused_row_not_the_lowest_selected_id() {
        let mut gui = test_gui();
        // An image row with the lowest id and an audio row with a higher id.
        add_test_job(&mut gui, 1);
        gui.jobs.push(JobEntry::new(
            2,
            PathBuf::from("/tmp/b.wav"),
            PathBuf::from("/tmp/b.flac"),
            JobMediaKind::Audio,
            TargetFormat::Flac,
            BackendChoice::Auto,
        ));
        // Without a selection the scope falls back to the first queued row.
        assert_eq!(gui.active_format_scope(), JobMediaKind::Image);

        let _task = update(&mut gui, Message::SelectJob(1));
        assert_eq!(gui.active_format_scope(), JobMediaKind::Image);

        // Ctrl-clicking the audio row focuses it, even though the image row
        // keeps the lower id in the selection.
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::CTRL),
        );
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.selected_ids, BTreeSet::from([1, 2]));
        assert_eq!(gui.focused_id, Some(2));
        assert_eq!(gui.active_format_scope(), JobMediaKind::Audio);

        // Removing the focused row drops the focus instead of leaving a stale
        // id behind.
        let _task = update(&mut gui, Message::RemoveJob(2));
        assert_eq!(gui.focused_id, None);
    }

    #[test]
    fn shift_click_focuses_the_clicked_row_and_keeps_the_anchor() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        gui.jobs.push(JobEntry::new(
            2,
            PathBuf::from("/tmp/b.wav"),
            PathBuf::from("/tmp/b.flac"),
            JobMediaKind::Audio,
            TargetFormat::Flac,
            BackendChoice::Auto,
        ));
        let _task = update(&mut gui, Message::SelectJob(1));
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::SHIFT),
        );
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.selection_anchor, Some(1), "the anchor must not move");
        assert_eq!(gui.focused_id, Some(2), "the clicked row takes focus");
        assert_eq!(gui.active_format_scope(), JobMediaKind::Audio);
    }

    #[test]
    fn a_focused_invalid_row_does_not_block_retrying_a_valid_selected_row() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        add_test_job(&mut gui, 2);
        // NVENC cannot encode an image, so row 2 always fails validation.
        gui.jobs[1].backend = BackendChoice::Nvenc;
        for job in &mut gui.jobs {
            job.status = JobStatus::Completed;
        }
        let _task = update(&mut gui, Message::SelectJob(1));
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::CTRL),
        );
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.focused_id, Some(2), "the invalid row is focused");
        assert_eq!(gui.selected_ids, BTreeSet::from([1, 2]));
        assert!(
            gui.can_start(),
            "a valid selected row must keep Start enabled"
        );
        let candidates: Vec<u64> = gui.launch_candidates().into_iter().collect();
        assert_eq!(candidates, vec![1], "the valid selected row is retried");
    }

    #[test]
    fn a_hidden_selected_row_is_not_retried() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        // The Audio filter hides the image row; the selection is stale.
        gui.filter = SidebarFilter::Audio;
        gui.jobs[0].status = JobStatus::Completed;
        gui.selected_ids.insert(1);
        gui.focused_id = Some(1);
        assert!(
            gui.launch_candidates().is_empty(),
            "a hidden row must not be retried"
        );
    }

    #[test]
    fn shift_click_selects_the_contiguous_visible_range_from_the_anchor() {
        let mut gui = test_gui();
        for id in 1..=4 {
            add_test_job(&mut gui, id);
        }
        let _task = update(&mut gui, Message::SelectJob(2));
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::SHIFT),
        );
        let _task = update(&mut gui, Message::SelectJob(4));
        assert_eq!(gui.selected_ids, BTreeSet::from([2, 3, 4]));

        // Backwards shift-click: anchor stays 2, range extends upwards.
        let _task = update(&mut gui, Message::SelectJob(1));
        assert_eq!(gui.selected_ids, BTreeSet::from([1, 2]));

        // A hidden anchor (filtered away) collapses to a single selection.
        gui.filter = SidebarFilter::All;
        gui.selection_anchor = Some(99);
        let _task = update(&mut gui, Message::SelectJob(3));
        assert_eq!(gui.selected_ids, BTreeSet::from([3]));
    }

    #[test]
    fn remove_selected_leaves_unselected_jobs_and_protects_running_ones() {
        let mut gui = test_gui();
        for id in 1..=4 {
            add_test_job(&mut gui, id);
        }
        gui.jobs[2].status = JobStatus::Running;
        gui.selected_ids.extend([1, 3, 4]);
        let _task = update(&mut gui, Message::RemoveSelected);
        assert_eq!(gui.jobs.len(), 2, "the running job and job 2 survive");
        assert_eq!(gui.jobs[0].id, 2);
        assert_eq!(gui.jobs[1].id, 3);
        // The running row stays selected (and alive); only the removed ids go.
        assert_eq!(gui.selected_ids, BTreeSet::from([3]));
    }

    #[test]
    fn delete_key_removes_selection_only_outside_text_inputs_and_convert_tab() {
        let mut gui = test_gui();
        for id in 1..=2 {
            add_test_job(&mut gui, id);
        }
        gui.selected_ids.insert(1);

        // In Frames/Stack workspaces the queue is untouched.
        gui.workspace_tab = WorkspaceTab::Frames;
        let _task = update(&mut gui, Message::QueueDeleteSelected);
        assert_eq!(gui.jobs.len(), 2);

        // In Convert the selected rows are removed.
        gui.workspace_tab = WorkspaceTab::Convert;
        let _task = update(&mut gui, Message::QueueDeleteSelected);
        assert_eq!(gui.jobs.len(), 1);
        assert_eq!(gui.jobs[0].id, 2);
    }

    #[test]
    fn a_row_toggled_out_of_the_selection_is_not_retried() {
        let mut gui = test_gui();
        for id in 1..=2 {
            add_test_job(&mut gui, id);
        }
        // Both rows are finished, so Start would retry one of them.
        for job in &mut gui.jobs {
            job.status = JobStatus::Completed;
        }
        let _task = update(&mut gui, Message::SelectJob(1));
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::CTRL),
        );
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.selected_ids, BTreeSet::from([1, 2]));
        assert_eq!(gui.focused_id, Some(2));

        // Ctrl-clicking the second row again removes it from the selection but
        // leaves it focused: Start must not rerun that row.
        let _task = update(&mut gui, Message::SelectJob(2));
        assert_eq!(gui.selected_ids, BTreeSet::from([1]));
        assert_eq!(gui.focused_id, Some(2));
        let candidates: Vec<u64> = gui.launch_candidates().into_iter().collect();
        assert_eq!(candidates, vec![1], "only the selected row may be retried");
    }

    #[test]
    fn removal_never_touches_rows_the_filter_hides() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        gui.jobs.push(JobEntry::new(
            2,
            PathBuf::from("/tmp/b.wav"),
            PathBuf::from("/tmp/b.flac"),
            JobMediaKind::Audio,
            TargetFormat::Flac,
            BackendChoice::Auto,
        ));
        let _task = update(&mut gui, Message::SelectJob(1));
        assert_eq!(gui.selected_ids, BTreeSet::from([1]));

        // Switching to the Audio filter hides the selected image row: the
        // selection follows the filter instead of removing a hidden row.
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::Audio));
        assert!(gui.selected_ids.is_empty());
        let _task = update(&mut gui, Message::RemoveSelected);
        assert_eq!(gui.jobs.len(), 2, "the hidden image row must survive");

        // Even a stale id in the selection cannot remove a hidden row.
        gui.selected_ids.insert(1);
        assert_eq!(gui.removable_selected_count(), 0);
        let _task = update(&mut gui, Message::RemoveSelected);
        assert_eq!(gui.jobs.len(), 2);
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        reason = "the drawer count is a handful of widgets, far below the f32 mantissa"
    )]
    fn the_drawers_leave_room_for_the_workspace() {
        // At the minimum window size every drawer combination leaves the
        // workspace its minimum height, so the pinned header and the first job
        // row stay reachable.
        for count in 1..=3 {
            let share = drawer_height_budget(MIN_WINDOW_HEIGHT, count);
            let used = share * count as f32 + DRAWER_SPACING * count as f32;
            let workspace = MIN_WINDOW_HEIGHT - WINDOW_CHROME_HEIGHT - used;
            assert!(
                share >= MIN_DRAWER_HEIGHT,
                "a drawer must stay usable: {share}"
            );
            assert!(
                workspace >= MIN_WORKSPACE_HEIGHT - 0.5,
                "{count} open drawers leave only {workspace} px for the workspace"
            );
        }
        assert_eq!(drawer_height_budget(MIN_WINDOW_HEIGHT, 0), 0.0);
        // A degenerate height still keeps a drawer usable instead of going
        // negative.
        assert_eq!(drawer_height_budget(100.0, 3), MIN_DRAWER_HEIGHT);
    }

    #[test]
    fn the_skipped_job_warning_survives_progress_and_completion()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        gui.jobs.push(JobEntry::new(
            1,
            dir.path().join("a.png"),
            dir.path().join("a.webp"),
            JobMediaKind::Image,
            TargetFormat::Webp,
            BackendChoice::Nvenc,
        ));
        gui.jobs.push(JobEntry::new(
            2,
            dir.path().join("b.mkv"),
            dir.path().join("b.mp4"),
            JobMediaKind::Video,
            TargetFormat::Mp4,
            BackendChoice::Cpu,
        ));
        let _task = gui.start();
        assert!(gui.running);
        assert!(
            gui.skipped_note.is_some(),
            "the retry warning must be recorded"
        );

        // A completion replaces the status line, but the warning stays: the
        // skipped row still needs a retry.
        let _task = finish_job(&mut gui, 2, JobOutcome::Completed(completed_summary(2)));
        assert!(gui.skipped_note.is_some());
        assert!(gui.status.contains("Saved"));

        // A new Start owns the next warning instead of keeping a stale one.
        let _task = gui.start();
        assert!(gui.skipped_note.is_none());
        Ok(())
    }

    #[test]
    fn removing_a_pending_job_shrinks_the_batch_total() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let mut gui = test_gui();
        for id in 1..=3 {
            add_job_in(&mut gui, dir.path(), id, JobMediaKind::Image, "webp");
        }
        let _task = gui.start();
        assert_eq!(gui.batch_total, 3);
        gui.running = true;
        gui.active_job_id = Some(1);
        gui.jobs[0].status = JobStatus::Running;
        gui.pending_batch.push_back(2);
        gui.pending_batch.push_back(3);

        remove_job_by_id(&mut gui, 2);
        assert_eq!(gui.batch_total, 2);
        Ok(())
    }

    #[test]
    fn removing_the_anchored_job_clears_the_selection_anchor() {
        let mut gui = test_gui();
        add_test_job(&mut gui, 1);
        add_test_job(&mut gui, 2);
        gui.selection_anchor = Some(1);
        gui.selected_ids.insert(1);

        remove_job_by_id(&mut gui, 1);
        assert_eq!(gui.selection_anchor, None);
        assert!(!gui.selected_ids.contains(&1));
    }

    #[test]
    fn hardware_badges_use_nvenc_labels_visibility_and_state_colors() {
        let mut gui = test_gui();
        let theme = Theme::Dark;

        gui.badge = HardwareBadgeState::Unavailable;
        assert_eq!(gui.badge.label(), "");
        assert!(!gui.badge.is_visible());
        assert!(
            hardware_badge(&gui).is_none(),
            "Unavailable hides the badge"
        );

        gui.badge = HardwareBadgeState::NvencReady {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(gui.badge.label(), "NVENC");
        assert!(gui.badge.is_visible());
        assert!(hardware_badge(&gui).is_some());
        let ready = theme::badge_ready(&theme);
        assert_eq!(
            ready.background,
            Some(iced::Background::Color(theme::SELECTED))
        );

        gui.badge = HardwareBadgeState::HardwareNotCompiled {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(gui.badge.label(), "NVENC");
        assert!(gui.badge.is_visible());
        assert!(hardware_badge(&gui).is_some());
        let muted = theme::badge_muted(&theme);
        assert_eq!(
            muted.background,
            Some(iced::Background::Color(theme::NAV_ACTIVE))
        );

        gui.badge = HardwareBadgeState::CompiledWithoutHardware {
            reason: "no encode capable GPU".to_owned(),
        };
        assert_eq!(gui.badge.label(), "NVENC");
        assert!(gui.badge.is_visible());
        assert!(hardware_badge(&gui).is_some());
        let danger = theme::badge_danger(&theme);
        assert!(danger.background.is_some_and(|background| {
            if let iced::Background::Color(color) = background {
                color.r > color.g && color.r > color.b
            } else {
                false
            }
        }));
    }

    #[test]
    fn the_tick_timer_polls_at_80ms() {
        assert_eq!(TICK_INTERVAL, Duration::from_millis(80));
    }

    #[test]
    fn the_top_bar_never_shows_a_badge_and_sidebar_stays_full_height() {
        let mut gui = test_gui();
        gui.badge = HardwareBadgeState::NvencReady {
            gpu: "Test GPU".to_owned(),
        };
        {
            let _element = view(&gui);
        }
        // Drawers open: the view must still render (drawers inside the
        // workspace column, sidebar full-height).
        gui.options_open = true;
        gui.fx_open = true;
        gui.hw_open = true;
        {
            let _element = view(&gui);
        }
    }

    #[test]
    fn processing_label_yields_to_cancellation() {
        let observer = GuiExecutionObserver::new();
        observer.on_progress(7, None);
        assert_eq!(
            processing_label(&observer).as_deref(),
            Some("Processing (7)...")
        );
        observer.cancel();
        assert_eq!(processing_label(&observer), None);
    }

    #[test]
    fn shift_click_rebases_anchor_when_hidden_by_filter() {
        let mut gui = test_gui();
        let img_id = 1;
        let aud1_id = 2;
        let aud2_id = 3;
        add_test_job(&mut gui, img_id);
        gui.jobs.push(JobEntry::new(
            aud1_id,
            PathBuf::from("/tmp/b.wav"),
            PathBuf::from("/tmp/b.flac"),
            JobMediaKind::Audio,
            TargetFormat::Flac,
            BackendChoice::Auto,
        ));
        gui.jobs.push(JobEntry::new(
            aud2_id,
            PathBuf::from("/tmp/c.wav"),
            PathBuf::from("/tmp/c.flac"),
            JobMediaKind::Audio,
            TargetFormat::Flac,
            BackendChoice::Auto,
        ));

        let _task = update(&mut gui, Message::SelectJob(img_id));
        assert_eq!(gui.selection_anchor, Some(img_id));

        // Switch filter so the image anchor is hidden.
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::Audio));
        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::SHIFT),
        );
        let _task = update(&mut gui, Message::SelectJob(aud1_id));
        assert_eq!(gui.selection_anchor, Some(aud1_id));
        assert!(gui.selected_ids.contains(&aud1_id));

        // Subsequent Shift-click must select the visible range [aud1, aud2].
        let _task = update(&mut gui, Message::SelectJob(aud2_id));
        assert!(gui.selected_ids.contains(&aud1_id));
        assert!(gui.selected_ids.contains(&aud2_id));
        assert_eq!(gui.selected_ids.len(), 2);
    }

    #[test]
    fn column_resize_ignores_out_of_bounds_column_index() {
        let mut gui = test_gui();
        let before = gui.column_widths;
        let _task = update(&mut gui, Message::ColumnResizeHover { column: 99 });
        assert_eq!(gui.resize_hover, None);
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 99 });
        assert!(gui.active_resize.is_none());
        assert_eq!(gui.column_widths, before);
    }

    #[test]
    fn resize_handle_count_matches_the_rendered_table() {
        assert_eq!(resize_handle_count(WorkspaceTab::Convert), 5);
        assert_eq!(resize_handle_count(WorkspaceTab::Frames), 5);
        assert_eq!(resize_handle_count(WorkspaceTab::Stack), 6);
        // One handle per column gap, plus the trailing Order handle on Stack.
        for tab in WorkspaceTab::ALL {
            let expected = COLUMN_COUNT - 1 + usize::from(tab == WorkspaceTab::Stack);
            assert_eq!(resize_handle_count(tab), expected, "{tab:?}");
        }
    }

    #[test]
    fn the_trailing_handle_is_only_live_on_the_stack_tab() {
        let mut gui = test_gui();
        for tab in [WorkspaceTab::Convert, WorkspaceTab::Frames] {
            gui.workspace_tab = tab;
            let _task = update(&mut gui, Message::ColumnResizeHover { column: 5 });
            assert_eq!(gui.resize_hover, None, "{tab:?} has no handle after Status");
            let _task = update(&mut gui, Message::ColumnResizeStart { column: 5 });
            assert_eq!(gui.active_resize, None, "{tab:?} cannot resize Status");
        }

        gui.workspace_tab = WorkspaceTab::Stack;
        let _task = update(&mut gui, Message::ColumnResizeHover { column: 5 });
        assert_eq!(gui.resize_hover, Some(5));
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 5 });
        assert_eq!(gui.active_resize.map(|drag| drag.column), Some(5));
        let _task = update(&mut gui, Message::ColumnResizeEnd);

        // The handles between the columns stay usable on every tab.
        for tab in WorkspaceTab::ALL {
            gui.workspace_tab = tab;
            let _task = update(&mut gui, Message::ColumnResizeHover { column: 4 });
            assert_eq!(
                gui.resize_hover,
                Some(4),
                "{tab:?} keeps the Backend handle"
            );
            let _task = update(&mut gui, Message::ColumnResizeStart { column: 4 });
            assert_eq!(gui.active_resize.map(|drag| drag.column), Some(4));
            let _task = update(&mut gui, Message::ColumnResizeEnd);
        }
    }

    #[test]
    fn switching_away_from_stack_clears_the_trailing_handle_state() {
        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let _task = update(&mut gui, Message::ColumnResizeHover { column: 5 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 5 });
        assert_eq!(gui.resize_hover, Some(5));
        assert_eq!(gui.active_resize.map(|drag| drag.column), Some(5));
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Frames));
        assert_eq!(gui.resize_hover, None);
        assert_eq!(gui.active_resize, None);

        // The filter rail also switches the workspace back to Convert.
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        let _task = update(&mut gui, Message::ColumnResizeHover { column: 5 });
        let _task = update(&mut gui, Message::ColumnResizeStart { column: 5 });
        let _task = update(&mut gui, Message::SetFilter(SidebarFilter::All));
        assert_eq!(gui.workspace_tab, WorkspaceTab::Convert);
        assert_eq!(gui.resize_hover, None);
        assert_eq!(gui.active_resize, None);

        // A handle that still exists on the next tab keeps its hover state.
        let _task = update(&mut gui, Message::ColumnResizeHover { column: 3 });
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Stack));
        assert_eq!(gui.resize_hover, Some(3));
    }

    #[test]
    fn every_workspace_header_fits_inside_the_window() {
        // Chrome that is not a resize handle; the handles are counted per tab.
        let fixed_chrome = TABLE_CHROME_WIDTH - (COLUMN_COUNT_F32 - 1.0) * HANDLE_WIDTH;
        for window in [MIN_WINDOW_WIDTH, DEFAULT_WINDOW_WIDTH, 1920.0, 3840.0] {
            for tab in WorkspaceTab::ALL {
                let budget = workspace_column_budget(tab, window);
                let columns: f32 = fit_column_widths(&DEFAULT_COLUMN_WIDTHS, budget)
                    .iter()
                    .sum();
                let handles =
                    u8::try_from(resize_handle_count(tab)).map_or(0.0, f32::from) * HANDLE_WIDTH;
                let order = if tab == WorkspaceTab::Stack {
                    STACK_REORDER_WIDTH
                } else {
                    0.0
                };
                assert!(
                    columns + handles + order + fixed_chrome <= window + 0.5,
                    "{tab:?} header overflows a {window} px window: {}",
                    columns + handles + order + fixed_chrome
                );
            }
        }
    }

    fn add_frames_sources(gui: &mut Gui, count: usize) {
        gui.frames
            .add_sources((0..count).map(|index| PathBuf::from(format!("clip-{index}.mp4"))));
    }

    fn add_stack_sources(gui: &mut Gui, count: usize) {
        gui.stack
            .add_files((0..count).map(|index| PathBuf::from(format!("frame-{index}.png"))));
    }

    #[test]
    fn top_bar_actions_route_to_the_active_workspace() {
        let mut gui = test_gui();
        // FX is a Convert-only stage: enabled there, disabled elsewhere while
        // the button stays visible so the bar spacing never shifts.
        assert!(fx_enabled(WorkspaceTab::Convert));
        assert!(!fx_enabled(WorkspaceTab::Frames));
        assert!(!fx_enabled(WorkspaceTab::Stack));

        // Add Files / Add Folder / Output dispatch per tab; the returned tasks
        // are native pickers we cannot inspect, but every branch must be safe.
        for tab in WorkspaceTab::ALL {
            gui.workspace_tab = tab;
            let _task = update(&mut gui, Message::AddFiles);
            let _task = update(&mut gui, Message::AddFolder);
            let _task = update(&mut gui, Message::ChooseOutput);
        }

        // The picker results route to the matching workspace state.
        let dir = PathBuf::from("/tmp/fastconv-workspace");
        gui.workspace_tab = WorkspaceTab::Frames;
        let _task = update(&mut gui, Message::FramesOutputPicked(Some(dir.clone())));
        assert_eq!(gui.frames.picked_output_dir, Some(dir.clone()));
        gui.workspace_tab = WorkspaceTab::Stack;
        let _task = update(
            &mut gui,
            Message::StackTargetFolderPicked(Some(dir.clone())),
        );
        assert!(gui.stack.target.starts_with(dir.to_string_lossy().as_ref()));
        gui.workspace_tab = WorkspaceTab::Convert;
        let _task = update(&mut gui, Message::OutputPicked(Some(dir.clone())));
        assert_eq!(gui.output_dir, Some(dir));
    }

    #[test]
    fn fx_button_and_drawer_are_convert_only() {
        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Frames));
        let _task = update(&mut gui, Message::ToggleFx);
        assert!(!gui.fx_open, "FX must stay closed outside Convert");
        let _task = update(&mut gui, Message::SetWorkspaceTab(WorkspaceTab::Convert));
        let _task = update(&mut gui, Message::ToggleFx);
        assert!(gui.fx_open);
    }

    #[test]
    fn encoding_and_fx_drawers_share_the_compact_height_cap() {
        assert_eq!(OPTIONS_DRAWER_MAX_HEIGHT, 240.0);
        assert_eq!(FX_DRAWER_MAX_HEIGHT, OPTIONS_DRAWER_MAX_HEIGHT);
        assert!((180.0..=200.0).contains(&HARDWARE_DRAWER_MAX_HEIGHT));
        // The shared budget stays usable in the smallest supported window.
        assert!(drawer_height_budget(MIN_WINDOW_HEIGHT, 3) >= MIN_DRAWER_HEIGHT);
    }

    #[test]
    fn worker_count_field_only_exists_for_explicit_threads() {
        assert!(!worker_count_visible(ThreadChoice::Auto));
        assert!(worker_count_visible(ThreadChoice::Explicit));

        let mut gui = test_gui();
        let _task = update(&mut gui, Message::SetThreadChoice(ThreadChoice::Explicit));
        assert_eq!(gui.options.shared.threads, ThreadChoice::Explicit);
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::Threads, "0".to_owned()),
        );
        assert!(gui.options_state.is_some(), "0 workers is invalid");
        let _task = update(
            &mut gui,
            Message::OptionText(OptionField::Threads, "2".to_owned()),
        );
        assert_eq!(gui.options_state, None);
    }

    #[test]
    fn reset_options_restores_defaults_but_keeps_workspace_inputs() {
        let mut gui = test_gui();
        gui.options.image.quality = "42".to_owned();
        gui.options.shared.threads = ThreadChoice::Explicit;
        gui.extraction_audio.track = "3".to_owned();
        let _task = update(&mut gui, Message::ResetOptions);
        assert_eq!(gui.options, EncodingOptions::default());
        assert_eq!(gui.extraction_audio, AudioOptionsDraft::default());

        gui.workspace_tab = WorkspaceTab::Frames;
        add_frames_sources(&mut gui, 1);
        gui.frames.output_dir = "/tmp/out".to_owned();
        gui.frames.format = ImageOutputFormat::Jpeg;
        let _task = update(&mut gui, Message::ResetOptions);
        assert_eq!(gui.frames.sources.len(), 1);
        assert_eq!(gui.frames.output_dir, "/tmp/out");
        assert_eq!(gui.frames.format, ImageOutputFormat::Png);

        gui.workspace_tab = WorkspaceTab::Stack;
        add_stack_sources(&mut gui, 1);
        gui.stack.target = "out.gif".to_owned();
        gui.stack.fps = "30".to_owned();
        let _task = update(&mut gui, Message::ResetOptions);
        assert_eq!(gui.stack.sources.len(), 1);
        assert_eq!(gui.stack.target, "out.gif");
        assert_eq!(gui.stack.fps, "15");
    }

    #[test]
    fn resetting_convert_options_resyncs_the_toolbar_backend_and_keeps_codecs_legal() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Convert;
        // The toolbar picker and the drawer picker can drift apart; Reset must
        // bring both back to the drawer's default.
        gui.backend = BackendChoice::Cpu;
        gui.options.shared.backend = BackendChoice::Cpu;
        gui.image_format = TargetFormat::Bmp;
        gui.options.image.quality = "42".to_owned();
        let _task = update(&mut gui, Message::ResetOptions);
        assert_eq!(gui.options.shared.backend, BackendChoice::Auto);
        assert_eq!(gui.backend, BackendChoice::Auto);
        assert_eq!(gui.options, EncodingOptions::default());
        assert_eq!(
            gui.options_state, None,
            "the reset defaults must stay legal for the active format"
        );
    }

    #[test]
    fn reset_fx_restores_default_fields() {
        let mut gui = test_gui();
        gui.fx.scale = "640x480".to_owned();
        gui.fx.volume = "2".to_owned();
        let _task = update(&mut gui, Message::ResetFx);
        assert_eq!(gui.fx, FxDraft::default());
        assert_eq!(gui.fx_state, FxValidationState::Idle);
    }

    #[test]
    fn frames_and_stack_drawers_validate_live() {
        let frames = FramesDraft {
            selection: FramesSelectionChoice::TargetFps,
            fps: "not-a-number".to_owned(),
            ..FramesDraft::default()
        };
        assert!(frames_options_error(&frames).is_some());
        let fixed = FramesDraft {
            fps: "30".to_owned(),
            ..frames
        };
        assert_eq!(frames_options_error(&fixed), None);

        let stack = StackDraft {
            fps: "0".to_owned(),
            ..StackDraft::default()
        };
        assert!(stack_options_error(&stack).is_some());
        let fixed = StackDraft {
            fps: "15".to_owned(),
            ..stack
        };
        assert_eq!(stack_options_error(&fixed), None);
        let invalid_quality = StackDraft {
            quality: "101".to_owned(),
            ..fixed
        };
        assert!(stack_options_error(&invalid_quality).is_some());
    }

    #[test]
    fn workspace_drawers_render_on_every_tab_with_errors_and_values() {
        let mut gui = test_gui();
        gui.options_open = true;
        gui.fx_open = true;
        gui.hw_open = true;
        for tab in WorkspaceTab::ALL {
            gui.workspace_tab = tab;
            {
                let _element = view(&gui);
            }
        }
        gui.workspace_tab = WorkspaceTab::Frames;
        gui.frames.selection = FramesSelectionChoice::TargetFps;
        gui.frames.fps = "nan".to_owned();
        gui.frames.threads = ThreadChoice::Explicit;
        gui.frames.threads_value = "0".to_owned();
        {
            let _element = view(&gui);
        }
        gui.workspace_tab = WorkspaceTab::Stack;
        gui.stack.threads = ThreadChoice::Explicit;
        gui.stack.threads_value = "0".to_owned();
        {
            let _element = view(&gui);
        }
    }

    #[test]
    fn workspace_multi_select_uses_plain_ctrl_and_shift_semantics() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        add_frames_sources(&mut gui, 4);
        let _task = update(&mut gui, Message::FramesSelectRow(1));
        assert_eq!(gui.frames_selected, BTreeSet::from([1]));
        assert_eq!(gui.frames_anchor, Some(1));

        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::CTRL),
        );
        let _task = update(&mut gui, Message::FramesSelectRow(3));
        assert_eq!(gui.frames_selected, BTreeSet::from([1, 3]));
        assert_eq!(gui.frames_anchor, Some(3));

        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::SHIFT),
        );
        let _task = update(&mut gui, Message::FramesSelectRow(1));
        assert_eq!(gui.frames_selected, BTreeSet::from([1, 2, 3]));
        assert_eq!(gui.frames_anchor, Some(3), "shift keeps a valid anchor");

        let _task = update(
            &mut gui,
            Message::ModifiersChanged(keyboard::Modifiers::default()),
        );
        let _task = update(&mut gui, Message::FramesSelectRow(0));
        assert_eq!(gui.frames_selected, BTreeSet::from([0]));
        assert_eq!(gui.frames_anchor, Some(0));
    }

    #[test]
    fn stack_multi_select_delete_and_reorder_stay_index_synced() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Stack;
        add_stack_sources(&mut gui, 3);
        gui.stack_selected = BTreeSet::from([0, 2]);
        gui.stack_anchor = Some(0);

        let _task = update(&mut gui, Message::StackMoveDown(0));
        assert_eq!(gui.stack_selected, BTreeSet::from([1, 2]));
        assert_eq!(gui.stack_anchor, Some(1));

        let _task = update(&mut gui, Message::StackMoveUp(1));
        assert_eq!(gui.stack_selected, BTreeSet::from([0, 2]));
        assert_eq!(gui.stack_anchor, Some(0));

        // A boundary move changes nothing.
        let before = gui.stack.sources.clone();
        let _task = update(&mut gui, Message::StackMoveUp(0));
        assert_eq!(gui.stack.sources, before);

        // Delete removes the selected rows and shifts the remaining indices.
        let _task = update(&mut gui, Message::QueueDeleteSelected);
        assert_eq!(gui.stack.sources.len(), 1);
        assert!(gui.stack_selected.is_empty());
        assert_eq!(gui.stack_anchor, None);
    }

    #[test]
    fn remove_selected_frames_and_right_click_keep_indices_consistent() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        add_frames_sources(&mut gui, 4);
        gui.frames_selected = BTreeSet::from([1, 3]);
        let _task = update(&mut gui, Message::FramesRemoveSelected);
        assert_eq!(gui.frames.sources.len(), 2);
        assert!(gui.frames_selected.is_empty());

        // Right-click removes exactly one row and shifts a later selection.
        gui.frames_selected = BTreeSet::from([1]);
        let _task = update(&mut gui, Message::FramesRemoveSource(0));
        assert_eq!(gui.frames.sources.len(), 1);
        assert_eq!(gui.frames_selected, BTreeSet::from([0]));
    }

    #[test]
    fn frames_folder_scan_is_generation_guarded_and_bounded()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        std::fs::write(dir.path().join("clip_2.mp4"), b"")?;
        std::fs::write(dir.path().join("clip_10.mkv"), b"")?;
        std::fs::write(dir.path().join("notes.txt"), b"")?;

        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        let _task = update(
            &mut gui,
            Message::FramesFolderPicked(Some(dir.path().to_path_buf())),
        );
        assert!(gui.frames_status.contains("Scanning folder"));
        let stale = gui.frames_folder_generation;

        let scan = frames::scan_source_folder_with_limit(dir.path(), frames::MAX_FOLDER_ENTRIES)?;
        let _task = update(
            &mut gui,
            Message::FramesFolderScanned {
                generation: stale,
                path: dir.path().to_path_buf(),
                scanned: Ok(scan.clone()),
            },
        );
        assert_eq!(gui.frames.sources.len(), 2);
        // Successful scans leave the status line to the live source count.
        assert_eq!(status_bar_text(&gui), "2 videos in Frames");

        // Clear invalidates the in-flight scan: a late result cannot repopulate.
        let _task = update(&mut gui, Message::FramesClearSources);
        let _task = update(
            &mut gui,
            Message::FramesFolderScanned {
                generation: stale,
                path: dir.path().to_path_buf(),
                scanned: Ok(scan),
            },
        );
        assert_eq!(gui.frames.sources, Vec::<PathBuf>::new());
        Ok(())
    }

    #[test]
    fn frames_start_waits_for_in_flight_folder_scans() -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        std::fs::write(dir.path().join("clip.mp4"), b"")?;

        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        add_frames_sources(&mut gui, 1);
        gui.frames.output_dir = dir.path().to_string_lossy().into_owned();

        let _task = update(
            &mut gui,
            Message::FramesFolderPicked(Some(dir.path().to_path_buf())),
        );
        assert_eq!(gui.frames_pending_scans, 1);

        let _task = update(&mut gui, Message::FramesStart);
        assert!(!gui.frames_running);
        assert_eq!(
            gui.frames_status,
            "Wait for folder scan to finish before extracting"
        );

        // The scan landing unblocks Start.
        let scan = frames::scan_source_folder_with_limit(dir.path(), frames::MAX_FOLDER_ENTRIES)?;
        let generation = gui.frames_folder_generation;
        let _task = update(
            &mut gui,
            Message::FramesFolderScanned {
                generation,
                path: dir.path().to_path_buf(),
                scanned: Ok(scan),
            },
        );
        assert_eq!(gui.frames_pending_scans, 0);
        let _task = update(&mut gui, Message::FramesStart);
        assert!(gui.frames_running, "{}", gui.frames_status);

        // Clear drops an in-flight scan and resets the counter.
        gui.frames_running = false;
        let _task = update(
            &mut gui,
            Message::FramesFolderPicked(Some(dir.path().to_path_buf())),
        );
        assert_eq!(gui.frames_pending_scans, 1);
        let _task = update(&mut gui, Message::FramesClearSources);
        assert_eq!(gui.frames_pending_scans, 0);
        Ok(())
    }

    #[test]
    fn progress_panel_polls_and_cancels_frames_and_stack_runs() {
        let mut gui = test_gui();
        gui.workspace_tab = WorkspaceTab::Frames;
        gui.frames_running = true;
        gui.frames_observer.on_progress(1, Some(2));
        tick(&mut gui);
        assert!((gui.frames_progress - 0.5).abs() < f32::EPSILON);

        let _task = update(&mut gui, Message::FramesCancel);
        assert!(gui.frames_observer.is_cancelled());
        assert!(gui.frames_status.contains("Cancelling"));
        let _task = update(
            &mut gui,
            Message::FramesFinished(Err(WorkspaceRunError::Cancelled)),
        );
        assert!(!gui.frames_running);
        assert_eq!(gui.frames_run.outcome, Some(WorkspaceRunOutcome::Cancelled));
        assert!(gui.frames_status.contains("cancelled"));

        gui.workspace_tab = WorkspaceTab::Stack;
        gui.stack_running = true;
        gui.stack_observer.on_progress(3, Some(4));
        tick(&mut gui);
        assert!((gui.stack_progress - 0.75).abs() < f32::EPSILON);
        let _task = update(&mut gui, Message::StackCancel);
        assert!(gui.stack_observer.is_cancelled());
        let _task = update(
            &mut gui,
            Message::StackFinished(Err(WorkspaceRunError::Cancelled)),
        );
        assert!(!gui.stack_running);
        assert_eq!(gui.stack_run.outcome, Some(WorkspaceRunOutcome::Cancelled));
        assert!(gui.stack_status.contains("cancelled"));

        // The shared panel renders for every workspace run state.
        for tab in WorkspaceTab::ALL {
            gui.workspace_tab = tab;
            let _element = progress_panel(&gui);
        }
    }

    #[test]
    fn hardware_inspector_is_structured_and_compact() {
        assert!((180.0..=200.0).contains(&HARDWARE_DRAWER_MAX_HEIGHT));
        let failed = HardwareProbeReport::failed("no probe", true);
        assert_ne!(hardware_cpu_fields(&failed), Vec::new());
        assert_eq!(
            hardware_adapter_fields(&failed),
            vec![HardwareEntry::Field((
                "Adapters",
                "none detected".to_owned()
            ))]
        );
        assert_eq!(
            hardware_backend_fields(&failed),
            vec![HardwareEntry::Field((
                "Backends",
                "none detected".to_owned()
            ))]
        );

        let report = HardwareProbeReport {
            cpu_model: "Test CPU".to_owned(),
            architecture: "x86_64".to_owned(),
            physical_cores: 8,
            logical_threads: 16,
            performance_cores: Some(4),
            simd: "avx2".to_owned(),
            total_memory: "16 GiB".to_owned(),
            adapters: Vec::new(),
            backends: Vec::new(),
            nvenc_compiled: true,
            error: None,
        };
        let cpu = hardware_cpu_fields(&report);
        assert!(
            cpu.iter()
                .any(|(label, value)| *label == "Cores" && value.contains("8 physical"))
        );
        assert!(cpu.iter().any(|(label, _)| *label == "Perf cores"));
        for (_, value) in &cpu {
            assert!(value.len() <= 80, "unformatted long dump: {value}");
        }

        let mut gui = test_gui();
        gui.hw_report = report;
        gui.hw_open = true;
        let _task = update(&mut gui, Message::ToggleHardware);
        assert!(!gui.hw_open);
        let _element = view(&gui);
    }

    /// Report with two adapters and two backends for the grouped-entry tests.
    fn grouped_hardware_report() -> HardwareProbeReport {
        use crate::model::{GpuAdapterReport, GpuBackendReport};

        HardwareProbeReport {
            cpu_model: "Test CPU".to_owned(),
            architecture: "x86_64".to_owned(),
            physical_cores: 8,
            logical_threads: 16,
            performance_cores: None,
            simd: "avx2".to_owned(),
            total_memory: "16 GiB".to_owned(),
            adapters: vec![
                GpuAdapterReport {
                    name: "Test GPU".to_owned(),
                    vendor: "NVIDIA".to_owned(),
                    device_id: 0x1e87,
                    driver: "nvidia".to_owned(),
                    driver_info: "550.1".to_owned(),
                },
                GpuAdapterReport {
                    name: "Second GPU".to_owned(),
                    vendor: "AMD".to_owned(),
                    device_id: 0x73bf,
                    driver: "amdgpu".to_owned(),
                    driver_info: String::new(),
                },
            ],
            backends: vec![
                GpuBackendReport {
                    backend: "nvenc".to_owned(),
                    capability: "encode".to_owned(),
                    supports_encode: true,
                    supports_decode: false,
                    device_name: "Test GPU".to_owned(),
                    evidence: "driver query".to_owned(),
                    compiled_in: true,
                },
                GpuBackendReport {
                    backend: "vaapi".to_owned(),
                    capability: "decode".to_owned(),
                    supports_encode: false,
                    supports_decode: true,
                    device_name: String::new(),
                    evidence: String::new(),
                    compiled_in: false,
                },
            ],
            nvenc_compiled: true,
            error: None,
        }
    }

    #[test]
    fn hardware_adapters_and_backends_render_as_grouped_entries() {
        let report = grouped_hardware_report();
        // One grouped two-line entry per adapter, never five flat lines.
        let adapters = hardware_adapter_fields(&report);
        assert_eq!(adapters.len(), 2);
        assert_eq!(
            adapters[0],
            HardwareEntry::Adapter(HardwareAdapterEntry {
                name: "Test GPU".to_owned(),
                details: "NVIDIA · 0x1e87 · nvidia (550.1)".to_owned(),
            })
        );
        assert_eq!(
            adapters[1],
            HardwareEntry::Adapter(HardwareAdapterEntry {
                name: "Second GPU".to_owned(),
                details: "AMD · 0x73bf · amdgpu".to_owned(),
            })
        );
        // One grouped entry per backend, with its flags kept structured.
        let backends = hardware_backend_fields(&report);
        assert_eq!(backends.len(), 2);
        assert_eq!(
            backends[0],
            HardwareEntry::Backend(HardwareBackendEntry {
                backend: "nvenc".to_owned(),
                capability: "encode".to_owned(),
                supports_encode: true,
                supports_decode: false,
                compiled_in: true,
                details: "Test GPU · driver query".to_owned(),
            })
        );
        assert_eq!(
            backends[1],
            HardwareEntry::Backend(HardwareBackendEntry {
                backend: "vaapi".to_owned(),
                capability: "decode".to_owned(),
                supports_encode: false,
                supports_decode: true,
                compiled_in: false,
                details: String::new(),
            })
        );
        // Structured lines: never one raw dump of every fact, and every
        // grouped block stays at most two lines.
        for entry in adapters.iter().chain(&backends) {
            let lines: Vec<&str> = match entry {
                HardwareEntry::Field((_, value)) => vec![value.as_str()],
                HardwareEntry::Adapter(adapter) => {
                    vec![adapter.name.as_str(), adapter.details.as_str()]
                }
                HardwareEntry::Backend(backend) => {
                    vec![backend.backend.as_str(), backend.details.as_str()]
                }
            };
            assert!(lines.len() <= 2, "grouped entries stay compact");
            for line in lines {
                assert!(!line.contains('\n'), "a line must not embed a newline");
                assert!(line.len() <= 80, "unformatted long dump: {line}");
            }
        }
    }
}
