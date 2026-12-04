//! The single system boundary for the GUI: host capability probing, media
//! detection and bounded input expansion.
//!
//! Everything external (filesystem entries, magic bytes, driver APIs) is
//! validated here. The rest of the app only sees narrow domain types.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use fastconv_domain::hardware::DetectedGpuBackend;
use fastconv_domain::{GpuBackend, HostHardware};
use fastconv_probe::ProbeError;

use crate::model::{HardwareBadgeState, JobMediaKind};

/// Hard cap on queued jobs. Going over is an explicit error, never a silent
/// truncation (a dropped file would produce a silently wrong batch).
pub const MAX_QUEUED_JOBS: usize = 1024;

/// Maximum recursion depth when expanding dropped folders.
pub const MAX_EXPANSION_DEPTH: u8 = 8;

/// Hard cap on entries collected from one directory before sorting/recursing.
/// The queue cap is smaller, but bounding collection itself keeps a hostile
/// directory from allocating an unbounded path list.
pub const MAX_DIR_ENTRIES: usize = 4096;

/// Alternatives considered when a target file already exists.
const MAX_TARGET_COLLISION_TRIES: u32 = 64;

/// Failures while turning user-provided paths into valid jobs.
#[derive(Debug)]
pub enum InputError {
    Probe(ProbeError),
    /// Symlinks are rejected as path aliases, even when they point at a file.
    Symlink(PathBuf),
    TooDeep {
        path: PathBuf,
        depth: u8,
    },
    QueueFull,
    Duplicate(PathBuf),
    SourceEqualsTarget(PathBuf),
    CollisionExhausted(PathBuf),
    /// A directory holds more than [`MAX_DIR_ENTRIES`] entries; truncating the
    /// listing would silently drop media files from the user's batch.
    TooManyEntries(PathBuf),
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Probe(err) => write!(f, "{err}"),
            Self::Symlink(path) => {
                write!(f, "symbolic links are not accepted: {}", path.display())
            }
            Self::TooDeep { path, depth } => write!(
                f,
                "directory expansion stopped at depth {depth}: {}",
                path.display()
            ),
            Self::QueueFull => write!(f, "job queue is full ({MAX_QUEUED_JOBS} files)"),
            Self::Duplicate(path) => write!(f, "duplicate source: {}", path.display()),
            Self::SourceEqualsTarget(path) => {
                write!(f, "output would overwrite the source: {}", path.display())
            }
            Self::CollisionExhausted(path) => {
                write!(f, "too many existing output files near {}", path.display())
            }
            Self::TooManyEntries(path) => write!(
                f,
                "directory has more than {MAX_DIR_ENTRIES} entries: {}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for InputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Probe(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ProbeError> for InputError {
    fn from(err: ProbeError) -> Self {
        Self::Probe(err)
    }
}

/// Derive the honest hardware badge from a probed host and the compile-time
/// NVENC feature state. NVENC is claimed only when *both* are true.
#[must_use]
pub fn derive_badge_state(hw: &HostHardware, nvenc_compiled: bool) -> HardwareBadgeState {
    if !hw.supports_video_encode(GpuBackend::Nvenc) {
        let reason = if hw.has_hardware_gpu() {
            "GPU detected, but no NVENC video-encode capability was reported"
        } else {
            "no hardware video encoder detected"
        };
        return HardwareBadgeState::CpuOnly {
            reason: reason.to_owned(),
        };
    }

    let gpu = gpu_label(hw);
    if nvenc_compiled {
        HardwareBadgeState::NvencReady { gpu }
    } else {
        HardwareBadgeState::HardwareNotCompiled { gpu }
    }
}

fn gpu_label(hw: &HostHardware) -> String {
    hw.find_gpu_backend(GpuBackend::Nvenc)
        .map(DetectedGpuBackend::device_name)
        .map_or_else(
            || "NVIDIA NVENC".to_owned(),
            |name| {
                if name.is_empty() {
                    "NVIDIA NVENC".to_owned()
                } else {
                    name.to_owned()
                }
            },
        )
}

/// Probe the host once and combine it with `nvenc_compiled_in()`.
#[must_use]
pub fn probe_host_badge() -> HardwareBadgeState {
    let compiled = fastconv_pipeline::nvenc_compiled_in();
    match fastconv_probe::detect_host_hardware() {
        Ok(hw) => derive_badge_state(&hw, compiled),
        Err(err) => HardwareBadgeState::CpuOnly {
            reason: format!("hardware probe failed: {err}"),
        },
    }
}

/// One-line hardware summary for the sidebar probe card.
#[must_use]
pub fn host_summary(hw: &HostHardware) -> String {
    let cpu = hw.cpu();
    let simd = format!("{:?}", cpu.simd_level());
    let gpu_count = hw.gpu_adapters().len();
    format!(
        "{} · {} physical cores · {simd} · {gpu_count} GPU adapter(s)",
        cpu.model_name(),
        cpu.physical_cores()
    )
}

/// Extension-based fast path for media classification. Unknown extensions are
/// resolved by probing the actual bytes in [`probe_media_file`].
fn kind_from_extension(path: &Path) -> Option<JobMediaKind> {
    const IMAGES: &[&str] = &[
        "png", "jpg", "jpeg", "webp", "bmp", "qoi", "tif", "tiff", "jxl", "avif", "gif", "ico",
        "pnm", "pam", "ppm", "pgm", "pbm", "heic", "heif",
    ];
    const AUDIO: &[&str] = &[
        "wav", "flac", "mp3", "ogg", "opus", "aac", "m4a", "aiff", "aif",
    ];
    const VIDEO: &[&str] = &[
        "mp4", "mov", "mkv", "webm", "avi", "ts", "m4v", "mpeg", "mpg",
    ];

    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    if IMAGES.contains(&extension.as_str()) {
        Some(JobMediaKind::Image)
    } else if AUDIO.contains(&extension.as_str()) {
        Some(JobMediaKind::Audio)
    } else if VIDEO.contains(&extension.as_str()) {
        Some(JobMediaKind::Video)
    } else {
        None
    }
}

/// Validate a single source file and classify it by probing real media bytes.
///
/// Symlinks are rejected up front so two paths can never alias the same file.
///
/// # Errors
///
/// Returns an error for symlinks, filesystem failures, invalid media headers,
/// or files whose type cannot be recognized.
pub fn probe_media_file(path: &Path) -> Result<JobMediaKind, InputError> {
    let meta = fs::symlink_metadata(path).map_err(|source| ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(InputError::Symlink(path.to_path_buf()));
    }

    let validated = fastconv_probe::validate_source_file(path)?;
    if let Some(kind) = kind_from_extension(&validated) {
        return match kind {
            JobMediaKind::Image => {
                fastconv_probe::probe_image_with_alpha(&validated)?;
                Ok(JobMediaKind::Image)
            }
            JobMediaKind::Video => {
                fastconv_probe::probe_video(&validated)?;
                Ok(JobMediaKind::Video)
            }
            JobMediaKind::Audio => {
                fastconv_probe::probe_audio(&validated)?;
                Ok(JobMediaKind::Audio)
            }
        };
    }

    // No known extension: sniff bytes. This is media detection, not a fallback
    // between execution backends, and every candidate must still validate.
    let path = validated.as_path();
    if fastconv_probe::probe_image_with_alpha(path).is_ok() {
        return Ok(JobMediaKind::Image);
    }
    if fastconv_probe::probe_audio(path).is_ok() {
        return Ok(JobMediaKind::Audio);
    }
    if fastconv_probe::probe_video(path).is_ok() {
        return Ok(JobMediaKind::Video);
    }
    Err(InputError::Probe(ProbeError::SmartConvertUnsupported {
        path: path.to_path_buf(),
        reason: "file is not a recognized image, audio, or video".to_owned(),
    }))
}

/// Stable identity of an existing path (or its nearest existing ancestor),
/// used for duplicate suppression without following symlink aliases.
pub(crate) fn identity(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return canonical;
    }
    let mut ancestor = path;
    let mut suffix = Vec::new();
    while !ancestor.exists() {
        match ancestor.parent() {
            Some(parent) => {
                if let Some(name) = ancestor.file_name() {
                    suffix.push(name.to_owned());
                }
                ancestor = parent;
            }
            None => return path.to_path_buf(),
        }
    }
    let mut result = fs::canonicalize(ancestor).unwrap_or_else(|_| ancestor.to_path_buf());
    for component in suffix.iter().rev() {
        result.push(component);
    }
    result
}

/// Expand dropped files and directories into a bounded, de-duplicated list of
/// already-probed sources. Each file is classified exactly once here, so callers
/// never need to probe the same path a second time.
///
/// Directory recursion is capped at [`MAX_EXPANSION_DEPTH`] and entries are
/// capped at [`MAX_DIR_ENTRIES`] before sorting/recursing.
///
/// # Errors
///
/// Returns an error on filesystem failures, symlinks, recursion past
/// [`MAX_EXPANSION_DEPTH`], invalid media, duplicate sources, or a full queue.
pub fn expand_and_probe_paths(
    paths: &[PathBuf],
) -> Result<Vec<(PathBuf, JobMediaKind)>, InputError> {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut accepted: Vec<(PathBuf, JobMediaKind)> = Vec::new();
    for path in paths {
        expand_one(path, 0, &mut seen, &mut accepted)?;
    }
    Ok(accepted)
}

/// Path-only view of [`expand_and_probe_paths`] for callers that do not need
/// the media kind.
///
/// # Errors
///
/// Returns the same errors as [`expand_and_probe_paths`].
pub fn expand_input_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, InputError> {
    Ok(expand_and_probe_paths(paths)?
        .into_iter()
        .map(|(path, _)| path)
        .collect())
}

fn expand_one(
    path: &Path,
    depth: u8,
    seen: &mut HashSet<PathBuf>,
    accepted: &mut Vec<(PathBuf, JobMediaKind)>,
) -> Result<(), InputError> {
    if depth > MAX_EXPANSION_DEPTH {
        return Err(InputError::TooDeep {
            path: path.to_path_buf(),
            depth,
        });
    }
    let meta = fs::symlink_metadata(path).map_err(|source| ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(InputError::Symlink(path.to_path_buf()));
    }
    if meta.is_dir() {
        let entries = fs::read_dir(path).map_err(|source| ProbeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut children: Vec<PathBuf> = Vec::new();
        for entry in entries {
            if children.len() >= MAX_DIR_ENTRIES {
                return Err(InputError::TooManyEntries(path.to_path_buf()));
            }
            let entry = entry.map_err(|source| ProbeError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            children.push(entry.path());
        }
        children.sort();
        for child in children {
            expand_one(&child, depth.saturating_add(1), seen, accepted)?;
        }
        return Ok(());
    }
    if !meta.is_file() {
        return Err(InputError::Probe(ProbeError::NotAFile(path.to_path_buf())));
    }

    let key = identity(path);
    if !seen.insert(key) {
        return Err(InputError::Duplicate(path.to_path_buf()));
    }
    if accepted.len() >= MAX_QUEUED_JOBS {
        return Err(InputError::QueueFull);
    }
    let kind = probe_media_file(path)?;
    accepted.push((path.to_path_buf(), kind));
    Ok(())
}

/// Reject a source that aliases the chosen output location.
///
/// # Errors
///
/// Returns [`InputError::SourceEqualsTarget`] when source and target resolve to
/// the same path.
pub fn validate_source_target(source: &Path, target: &Path) -> Result<(), InputError> {
    if identity(source) == identity(target) {
        return Err(InputError::SourceEqualsTarget(target.to_path_buf()));
    }
    Ok(())
}

/// Choose a clean, non-overwriting output path.
///
/// With an output directory, the sibling name is moved into that directory.
/// Otherwise a converted sibling with the requested extension is used. If the
/// extension would keep the source path identical, a `-converted` suffix is
/// added. Existing outputs get a numeric suffix, bounded by
/// [`MAX_TARGET_COLLISION_TRIES`].
///
/// # Errors
///
/// Returns an error for an invalid extension, a source without a file stem, a
/// target that aliases the source, or after [`MAX_TARGET_COLLISION_TRIES`]
/// colliding output names.
pub fn choose_output_path(
    source: &Path,
    output_dir: Option<&Path>,
    extension: &str,
) -> Result<PathBuf, InputError> {
    if extension.is_empty() || extension.contains('/') || extension.contains('\\') {
        return Err(InputError::Probe(ProbeError::SmartConvertUnsupported {
            path: source.to_path_buf(),
            reason: "invalid output extension".to_owned(),
        }));
    }
    let stem = source
        .file_stem()
        .ok_or_else(|| InputError::Probe(ProbeError::NotAFile(source.to_path_buf())))?;
    let parent = output_dir.map_or_else(
        || {
            source
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        },
        Path::to_path_buf,
    );
    let mut candidate = parent.join(format!("{}.{}", stem.to_string_lossy(), extension));
    if identity(&candidate) == identity(source) {
        candidate = parent.join(format!(
            "{}-converted.{}",
            stem.to_string_lossy(),
            extension
        ));
    }
    validate_source_target(source, &candidate)?;

    for attempt in 0..MAX_TARGET_COLLISION_TRIES {
        if fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
        candidate = parent.join(format!(
            "{}-{}.{}",
            stem.to_string_lossy(),
            attempt + 1,
            extension
        ));
        validate_source_target(source, &candidate)?;
    }
    Err(InputError::CollisionExhausted(candidate))
}

/// Human-readable I/O error helper (keeps error construction explicit).
#[must_use]
pub fn io_probe_error(path: &Path, source: io::Error) -> InputError {
    InputError::Probe(ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastconv_domain::hardware::{CpuInfo, GpuAdapterInfo, GpuVendor};
    use fastconv_domain::{GpuCapability, SimdLevel};
    use std::num::NonZeroUsize;
    use tempfile::TempDir;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn host(encode: bool) -> Result<HostHardware, fastconv_domain::DomainError> {
        let cpu = CpuInfo::new(
            "Test CPU",
            "x86_64",
            NonZeroUsize::new(4).unwrap_or(NonZeroUsize::MIN),
            NonZeroUsize::new(8).unwrap_or(NonZeroUsize::MIN),
            SimdLevel::X86Avx2,
            None,
        )?;
        let adapter = GpuAdapterInfo::new("Test GPU", GpuVendor::Nvidia, 0x1234, "", "")?;
        let backends = if encode {
            vec![DetectedGpuBackend::new(
                GpuBackend::Nvenc,
                GpuCapability::VideoEncodeAndDecode,
                "Test NVENC",
                "test",
            )?]
        } else {
            Vec::new()
        };
        Ok(HostHardware::new(cpu, vec![adapter], backends))
    }

    #[test]
    fn badge_is_honest_in_all_three_states() -> TestResult {
        let hw = host(true)?;
        let ready = derive_badge_state(&hw, true);
        assert_eq!(
            ready,
            HardwareBadgeState::NvencReady {
                gpu: "Test NVENC".to_owned()
            }
        );
        let not_compiled = derive_badge_state(&hw, false);
        assert_eq!(
            not_compiled,
            HardwareBadgeState::HardwareNotCompiled {
                gpu: "Test NVENC".to_owned()
            }
        );
        assert_eq!(not_compiled.label(), "CPU");
        let cpu = derive_badge_state(&host(false)?, true);
        assert!(matches!(cpu, HardwareBadgeState::CpuOnly { .. }));
        assert_eq!(cpu.label(), "CPU");
        Ok(())
    }

    #[test]
    fn host_summary_mentions_cpu_and_gpu_count() -> TestResult {
        let summary = host_summary(&host(true)?);
        assert!(summary.contains("Test CPU"));
        assert!(summary.contains("1 GPU adapter"));
        Ok(())
    }

    #[test]
    fn expansion_rejects_duplicates_and_invalid_media() -> TestResult {
        let dir = TempDir::new()?;
        let valid = dir.path().join("valid.png");
        crate::test_support::write_tiny_png(&valid, 2, 2)?;
        let duplicates = vec![valid.clone(), valid.clone()];
        assert!(matches!(
            expand_input_paths(&duplicates),
            Err(InputError::Duplicate(_))
        ));
        assert_eq!(expand_input_paths(std::slice::from_ref(&valid))?.len(), 1);

        let invalid = dir.path().join("invalid.png");
        fs::write(&invalid, b"not-a-real-png")?;
        assert!(expand_input_paths(std::slice::from_ref(&invalid)).is_err());
        Ok(())
    }

    #[test]
    fn directory_expansion_is_bounded_and_skips_symlinks() -> TestResult {
        let dir = TempDir::new()?;
        let nested = dir.path().join("a/b/c");
        fs::create_dir_all(&nested)?;
        let image = nested.join("img.png");
        crate::test_support::write_tiny_png(&image, 2, 2)?;
        let root = dir.path().to_path_buf();
        let found = expand_input_paths(std::slice::from_ref(&root))?;
        assert_eq!(found.len(), 1);
        assert_eq!(found[0], image);

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let alias = dir.path().join("alias.png");
            symlink(&image, &alias)?;
            assert!(matches!(
                expand_input_paths(std::slice::from_ref(&alias)),
                Err(InputError::Symlink(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn oversized_directory_is_an_error_not_a_silent_truncation() -> TestResult {
        let dir = TempDir::new()?;
        for index in 0..=MAX_DIR_ENTRIES {
            fs::write(dir.path().join(format!("entry-{index:05}")), b"")?;
        }
        match expand_input_paths(std::slice::from_ref(&dir.path().to_path_buf())) {
            Err(InputError::TooManyEntries(path)) => assert_eq!(path, dir.path()),
            other => return Err(format!("expected TooManyEntries, got {other:?}").into()),
        }
        Ok(())
    }

    #[test]
    fn source_target_collision_never_overwrites_input() -> TestResult {
        let dir = TempDir::new()?;
        let source = dir.path().join("clip.png");
        fs::write(&source, b"x")?;
        let same = choose_output_path(&source, None, "png")?;
        assert_ne!(same, source);
        assert!(same.to_string_lossy().contains("-converted.png"));

        let out = dir.path().join("out");
        fs::create_dir_all(&out)?;
        let target = choose_output_path(&source, Some(&out), "webp")?;
        assert_eq!(target, out.join("clip.webp"));
        assert!(validate_source_target(&source, &source).is_err());

        fs::write(&target, b"old")?;
        let next = choose_output_path(&source, Some(&out), "webp")?;
        assert_eq!(next, out.join("clip-1.webp"));
        Ok(())
    }

    #[test]
    fn queue_and_depth_limits_match_the_contract() {
        assert_eq!(MAX_QUEUED_JOBS, 1024);
        assert_eq!(MAX_EXPANSION_DEPTH, 8);
    }
}
