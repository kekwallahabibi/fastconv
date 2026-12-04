//! Narrow, domain-first view models for the COSMIC shell.
//!
//! These types contain no I/O. External input is validated once in
//! [`crate::probe_bridge`] / [`crate::fx_bridge`] before it reaches this module.

use std::fmt;
use std::path::{Path, PathBuf};

/// Which subset of the job table the sidebar is showing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidebarFilter {
    All,
    Video,
    Image,
    Audio,
}

impl SidebarFilter {
    /// Human-readable label shown next to the rail icon.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All jobs",
            Self::Video => "Video",
            Self::Image => "Images",
            Self::Audio => "Audio",
        }
    }

    /// Whether a media kind belongs to this view.
    #[must_use]
    pub const fn matches(self, kind: JobMediaKind) -> bool {
        match self {
            Self::All => true,
            Self::Video => matches!(kind, JobMediaKind::Video),
            Self::Image => matches!(kind, JobMediaKind::Image),
            Self::Audio => matches!(kind, JobMediaKind::Audio),
        }
    }

    /// All rail entries in display order.
    pub const ALL: [Self; 4] = [Self::All, Self::Video, Self::Image, Self::Audio];
}

/// Backend requested by the user. `Auto` is resolved by probing, never by
/// silently falling back after a failed GPU setup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    #[default]
    Auto,
    Cpu,
    Nvenc,
}

impl BackendChoice {
    /// Short label for the backend pick list.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Nvenc => "NVENC",
        }
    }

    /// All selectable backends in display order.
    pub const ALL: [Self; 3] = [Self::Auto, Self::Cpu, Self::Nvenc];
}

impl fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Honest hardware badge state, derived from host probing + compile-time
/// NVENC support. The label must never claim NVENC unless both are true.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HardwareBadgeState {
    /// Encoding-capable GPU detected and NVENC compiled in.
    NvencReady { gpu: String },
    /// GPU detected but this binary has no NVENC support compiled in.
    HardwareNotCompiled { gpu: String },
    /// No usable encoding GPU; `reason` explains why honestly.
    CpuOnly { reason: String },
}

impl HardwareBadgeState {
    /// The badge text shown in the top bar.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::NvencReady { .. } => "NVENC",
            Self::HardwareNotCompiled { .. } | Self::CpuOnly { .. } => "CPU",
        }
    }

    /// A tooltip / sidebar explanatory line (never overclaims acceleration).
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::NvencReady { gpu } => {
                format!("Hardware NVENC available on {gpu} (compiled in)")
            }
            Self::HardwareNotCompiled { gpu } => {
                format!("GPU detected ({gpu}) but NVENC is not compiled into this build")
            }
            Self::CpuOnly { reason } => format!("CPU path: {reason}"),
        }
    }

    /// True only for a genuinely usable NVENC path.
    #[must_use]
    pub const fn is_nvenc_ready(&self) -> bool {
        matches!(self, Self::NvencReady { .. })
    }
}

/// Media classification of a queued job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobMediaKind {
    Image,
    Video,
    Audio,
}

impl JobMediaKind {
    /// Table label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Video => "Video",
            Self::Audio => "Audio",
        }
    }
}

/// Lifecycle of one job. Failures keep their message for the status column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed(String),
    Cancelled,
}

impl JobStatus {
    /// Table label.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Queued => "Queued",
            Self::Running => "Running",
            Self::Completed => "Done",
            Self::Failed(message) => message,
            Self::Cancelled => "Cancelled",
        }
    }

    /// Whether no further progress is expected.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed(_) | Self::Cancelled)
    }
}

/// One row in the structured job table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobEntry {
    pub id: u64,
    pub name: String,
    pub source: PathBuf,
    pub target: PathBuf,
    pub kind: JobMediaKind,
    pub backend: BackendChoice,
    pub status: JobStatus,
    /// Integer percent in `0..=100` (avoids float equality in tests).
    pub progress: u8,
}

impl JobEntry {
    /// Build a queued job from validated source/target paths.
    #[must_use]
    pub fn new(
        id: u64,
        source: PathBuf,
        target: PathBuf,
        kind: JobMediaKind,
        backend: BackendChoice,
    ) -> Self {
        let name = source.file_name().map_or_else(
            || source.to_string_lossy().into_owned(),
            |n| n.to_string_lossy().into_owned(),
        );
        Self {
            id,
            name,
            source,
            target,
            kind,
            backend,
            status: JobStatus::Queued,
            progress: 0,
        }
    }

    /// Short display path for the `Source` / `Target` columns.
    #[must_use]
    pub fn display_path(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    /// Clamp reported progress into `0..=100`.
    #[must_use]
    pub fn clamped_progress(value: u8) -> u8 {
        value.min(100)
    }
}

/// Raw, unvalidated FX inputs typed by the user. Parsing happens exactly once
/// in [`crate::fx_bridge`]; from there only validated specs exist.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FxDraft {
    pub scale: String,
    pub crop: String,
    pub pad: String,
    pub trim: String,
    pub fps: String,
    pub speed: String,
    pub volume: String,
    pub algorithm: String,
}

impl FxDraft {
    /// Whether any FX field has content.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        [
            &self.scale,
            &self.crop,
            &self.pad,
            &self.trim,
            &self.fps,
            &self.speed,
            &self.volume,
            &self.algorithm,
        ]
        .iter()
        .all(|value| value.trim().is_empty())
    }
}

/// Result of validating an [`FxDraft`] against the domain + filter crates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FxValidationState {
    /// Nothing typed yet.
    Idle,
    /// All typed fields parse and satisfy filter-plan invariants.
    Valid { summary: String },
    /// The first offending field, with a concrete error message.
    Invalid {
        field: &'static str,
        message: String,
    },
}

impl FxValidationState {
    /// Short status line for the FX drawer.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Idle => "No filters".to_owned(),
            Self::Valid { summary } => format!("Valid: {summary}"),
            Self::Invalid { field, message } => format!("{field}: {message}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidebar_filter_matches_media_kinds() {
        assert!(SidebarFilter::All.matches(JobMediaKind::Image));
        assert!(SidebarFilter::Video.matches(JobMediaKind::Video));
        assert!(!SidebarFilter::Video.matches(JobMediaKind::Audio));
        assert_eq!(SidebarFilter::ALL.len(), 4);
    }

    #[test]
    fn badge_label_never_overclaims() {
        let ready = HardwareBadgeState::NvencReady {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(ready.label(), "NVENC");
        assert!(ready.is_nvenc_ready());
        let not_compiled = HardwareBadgeState::HardwareNotCompiled {
            gpu: "Test GPU".to_owned(),
        };
        assert_eq!(not_compiled.label(), "CPU");
        assert!(!not_compiled.is_nvenc_ready());
        let cpu = HardwareBadgeState::CpuOnly {
            reason: "no encode capable GPU".to_owned(),
        };
        assert_eq!(cpu.label(), "CPU");
        assert!(!cpu.is_nvenc_ready());
    }

    #[test]
    fn job_entry_defaults_and_progress_clamp() {
        let entry = JobEntry::new(
            1,
            PathBuf::from("/tmp/clip.png"),
            PathBuf::from("/tmp/out/clip.webp"),
            JobMediaKind::Image,
            BackendChoice::Auto,
        );
        assert_eq!(entry.name, "clip.png");
        assert_eq!(entry.status, JobStatus::Queued);
        assert_eq!(entry.progress, 0);
        assert_eq!(JobEntry::clamped_progress(250), 100);
        assert_eq!(entry.status.label(), "Queued");
    }

    #[test]
    fn fx_draft_empty_detection() {
        assert!(FxDraft::default().is_empty());
        let draft = FxDraft {
            scale: "  ".to_owned(),
            ..FxDraft::default()
        };
        assert!(draft.is_empty());
        let draft = FxDraft {
            scale: "128x128".to_owned(),
            ..FxDraft::default()
        };
        assert!(!draft.is_empty());
    }
}
