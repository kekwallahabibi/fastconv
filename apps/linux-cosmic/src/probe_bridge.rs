//! The single system boundary for the GUI: host capability probing, media
//! detection and bounded input expansion.
//!
//! Everything external (filesystem entries, magic bytes, driver APIs) is
//! validated here. The rest of the app only sees narrow domain types.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use fastconv_domain::hardware::DetectedGpuBackend;
use fastconv_domain::{
    AudioOutputFormat, GpuBackend, HostHardware, ImageInputFormat, VideoContainerFormat,
    VideoStreamKind,
};
use fastconv_probe::ProbeError;

use crate::model::{HardwareBadgeState, HardwareProbeReport, JobMediaKind, MediaFacts};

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
            // The smart-convert router is a CLI concept; its hint must never
            // reach a GUI user who has no subcommands to choose from.
            Self::Probe(err) => f.write_str(&gui_probe_message(err)),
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

/// Human-readable GUI text for a probe error.
///
/// `ProbeError`'s `Display` is written for the CLI: the smart-convert variants
/// append "use an explicit subcommand: …", which is meaningless in the GUI.
/// Everything else is already a plain diagnostic and passes through.
fn gui_probe_message(err: &ProbeError) -> String {
    match err {
        ProbeError::SmartConvertUnsupported { path, reason }
        | ProbeError::SmartConvertScanBudgetExhausted { path, reason } => {
            format!(
                "Unsupported or unrecognized media file: {} ({reason})",
                path.display()
            )
        }
        ProbeError::SmartConvertAmbiguous { .. } => {
            "Unsupported or ambiguous media file".to_owned()
        }
        other => crate::model::gui_error_text(&other.to_string()),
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
/// NVENC feature state. NVENC is claimed only when *both* are true. When the
/// host cannot use NVENC, a compiled-in build reports the mismatch in red and
/// a compiled-out build hides the badge entirely.
#[must_use]
pub fn derive_badge_state(hw: &HostHardware, nvenc_compiled: bool) -> HardwareBadgeState {
    if !hw.supports_video_encode(GpuBackend::Nvenc) {
        let reason = if hw.has_hardware_gpu() {
            "GPU detected, but no NVENC video-encode capability was reported"
        } else {
            "no hardware video encoder detected"
        };
        return if nvenc_compiled {
            HardwareBadgeState::CompiledWithoutHardware {
                reason: reason.to_owned(),
            }
        } else {
            HardwareBadgeState::Unavailable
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
///
/// A failed probe can never confirm NVENC. A compiled-in build therefore
/// reports the red mismatch (with the probe failure as the reason) instead of
/// silently overclaiming; a compiled-out build simply hides the badge.
#[must_use]
pub fn probe_host_badge() -> HardwareBadgeState {
    let compiled = fastconv_pipeline::nvenc_compiled_in();
    match fastconv_probe::detect_host_hardware() {
        Ok(hw) => derive_badge_state(&hw, compiled),
        Err(err) if compiled => HardwareBadgeState::CompiledWithoutHardware {
            reason: format!("hardware probe failed: {err}"),
        },
        Err(_) => HardwareBadgeState::Unavailable,
    }
}

/// Build the full, structured hardware report for the details inspector.
/// A failed probe is preserved as an explicit error instead of an empty report.
#[must_use]
pub fn probe_hardware_report() -> HardwareProbeReport {
    let compiled = fastconv_pipeline::nvenc_compiled_in();
    match fastconv_probe::detect_host_hardware() {
        Ok(hw) => HardwareProbeReport::from_hardware(&hw, compiled),
        Err(err) => HardwareProbeReport::failed(format!("hardware probe failed: {err}"), compiled),
    }
}

/// One-line hardware summary for the sidebar probe card.
#[must_use]
pub fn host_summary(hw: &HostHardware) -> String {
    let cpu = hw.cpu();
    let simd = cpu.simd_level().to_string();
    let gpu_count = hw.gpu_adapters().len();
    format!(
        "{} · {} physical cores · {simd} · {gpu_count} GPU adapter(s)",
        cpu.model_name(),
        cpu.physical_cores()
    )
}

/// True for a still-image extension or a documented alias accepted by the CLI.
pub(crate) fn is_image_extension(extension: &str) -> bool {
    let canonical = [
        ImageInputFormat::Png,
        ImageInputFormat::Jpeg,
        ImageInputFormat::Webp,
        ImageInputFormat::Bmp,
        ImageInputFormat::Qoi,
        ImageInputFormat::Tiff,
        ImageInputFormat::Jxl,
        ImageInputFormat::Avif,
        ImageInputFormat::Heic,
        ImageInputFormat::Gif,
        ImageInputFormat::Ico,
        ImageInputFormat::Pnm,
    ];
    canonical
        .iter()
        .any(|format| format.extension() == extension)
        || matches!(
            extension,
            "jpg" | "jfif" | "tif" | "pam" | "ppm" | "pgm" | "pbm" | "heif"
        )
}

fn is_ambiguous_image_video_extension(extension: &str) -> bool {
    matches!(
        extension,
        "png" | "gif" | "webp" | "jxl" | "avif" | "heic" | "heif"
    )
}

fn is_forced_animation_extension(extension: &str) -> bool {
    matches!(extension, "apng" | "heics" | "heifs")
}

/// Extension-based fast path for formats that have one unambiguous media kind.
/// Ambiguous still/animated image extensions are resolved from container bytes.
fn kind_from_extension(path: &Path) -> Option<JobMediaKind> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    if AudioOutputFormat::from_extension(&extension).is_some()
        || matches!(extension.as_str(), "m4b" | "m4p")
    {
        return Some(JobMediaKind::Audio);
    }
    if is_forced_animation_extension(&extension) {
        return Some(JobMediaKind::Video);
    }
    if is_ambiguous_image_video_extension(&extension) {
        return None;
    }
    if VideoContainerFormat::from_extension(&extension).is_some()
        || matches!(extension.as_str(), "mpeg" | "mpg")
    {
        return Some(JobMediaKind::Video);
    }
    is_image_extension(&extension).then_some(JobMediaKind::Image)
}

fn invalid_animation_probe(path: &Path, reason: impl Into<String>) -> InputError {
    InputError::Probe(ProbeError::InvalidVideo {
        path: path.to_path_buf(),
        reason: reason.into(),
    })
}

fn io_error(path: &Path, source: io::Error) -> InputError {
    InputError::Probe(ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn apng_declares_animation(path: &Path) -> Result<bool, InputError> {
    const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    const SCAN_CAP: u64 = 16 * 1024 * 1024;
    let mut file = File::open(path).map_err(|source| io_error(path, source))?;
    let length = file
        .metadata()
        .map_err(|source| io_error(path, source))?
        .len();
    if length < 8 {
        return Ok(false);
    }
    let mut signature = [0_u8; 8];
    file.read_exact(&mut signature)
        .map_err(|source| io_error(path, source))?;
    if &signature != PNG_SIGNATURE {
        return Ok(false);
    }

    let mut position = 8_u64;
    // Budget only bytes actually inspected. Seeking over a large IDAT payload
    // must not exhaust a *metadata* cap: a valid 4096x4096 still PNG can carry
    // well over 16 MiB of image data before its IEND chunk.
    let mut inspected = 0_u64;
    for _ in 0..4096 {
        if inspected.saturating_add(8) > SCAN_CAP {
            return Err(invalid_animation_probe(
                path,
                "APNG animation scan exceeded its metadata budget",
            ));
        }
        if position.saturating_add(8) > length {
            return Err(invalid_animation_probe(
                path,
                "PNG chunk header is truncated",
            ));
        }
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)
            .map_err(|source| io_error(path, source))?;
        inspected = inspected.saturating_add(8);
        let chunk_length = u64::from(u32::from_be_bytes([
            header[0], header[1], header[2], header[3],
        ]));
        if &header[4..] == b"acTL" {
            if chunk_length < 8 || position.saturating_add(12) > length {
                return Err(invalid_animation_probe(
                    path,
                    "APNG acTL chunk is truncated",
                ));
            }
            if inspected.saturating_add(4) > SCAN_CAP {
                return Err(invalid_animation_probe(
                    path,
                    "APNG animation scan exceeded its metadata budget",
                ));
            }
            let mut frames = [0_u8; 4];
            file.read_exact(&mut frames)
                .map_err(|source| io_error(path, source))?;
            // A one-frame acTL is a declared animation but still a still image,
            // matching the probe crate's `png_frame_count(&bytes) > 1` contract.
            return Ok(u32::from_be_bytes(frames) > 1);
        }
        if &header[4..] == b"IEND" {
            // A completed scan that reaches IEND without acTL is a still image.
            return Ok(false);
        }
        let next = position
            .checked_add(12)
            .and_then(|value| value.checked_add(chunk_length))
            .ok_or_else(|| invalid_animation_probe(path, "PNG chunk length overflow"))?;
        if next > length {
            return Err(invalid_animation_probe(
                path,
                "PNG chunk extends beyond the source file",
            ));
        }
        file.seek(SeekFrom::Start(next))
            .map_err(|source| io_error(path, source))?;
        position = next;
    }
    // Exhausting either budget never proves the file is a still image: the
    // animation header may be just beyond the last chunk examined.
    Err(invalid_animation_probe(
        path,
        "APNG animation scan exceeded its chunk budget",
    ))
}

fn gif_has_multiple_frames(path: &Path) -> Result<bool, InputError> {
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    let mut options = fc_gif::DecodeOptions::new();
    options.skip_frame_decoding(true);
    options.set_memory_limit(fc_gif::MemoryLimit::Bytes(
        NonZeroU64::new(512 * 1024 * 1024).unwrap_or(NonZeroU64::MIN),
    ));
    let mut decoder = options.read_info(BufReader::new(file)).map_err(|err| {
        invalid_animation_probe(path, format!("GIF frame metadata is invalid: {err}"))
    })?;
    let mut frame_count = 0_u8;
    while decoder
        .next_frame_info()
        .map_err(|err| invalid_animation_probe(path, format!("GIF frame data is invalid: {err}")))?
        .is_some()
    {
        frame_count = frame_count.saturating_add(1);
        if frame_count > 1 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn webp_declares_animation(path: &Path) -> Result<bool, InputError> {
    const MAX_CHUNKS: u8 = 64;
    let mut file = File::open(path).map_err(|source| io_error(path, source))?;
    let length = file
        .metadata()
        .map_err(|source| io_error(path, source))?
        .len();
    if length < 12 {
        return Ok(false);
    }
    let mut header = [0_u8; 12];
    file.read_exact(&mut header)
        .map_err(|source| io_error(path, source))?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WEBP" {
        return Ok(false);
    }
    let mut position = 12_u64;
    for _ in 0..MAX_CHUNKS {
        if position.saturating_add(8) > length {
            return Ok(false);
        }
        file.seek(SeekFrom::Start(position))
            .map_err(|source| io_error(path, source))?;
        let mut chunk = [0_u8; 8];
        file.read_exact(&mut chunk)
            .map_err(|source| io_error(path, source))?;
        if &chunk[..4] == b"ANIM" || &chunk[..4] == b"ANMF" {
            return Ok(true);
        }
        let payload_length =
            u64::from(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
        position = position
            .checked_add(8)
            .and_then(|value| value.checked_add(payload_length))
            .and_then(|value| value.checked_add(payload_length & 1))
            .ok_or_else(|| invalid_animation_probe(path, "WebP chunk length overflow"))?;
        if position > length {
            return Err(invalid_animation_probe(
                path,
                "WebP chunk extends beyond the source file",
            ));
        }
    }
    // Reaching EOF means the scan completed: a still WebP whose last chunk is
    // chunk 64 is valid, so allow the image fallback to classify it.
    if position == length {
        return Ok(false);
    }
    // Same invariant as the APNG scan: exhausting the chunk budget while
    // unexamined chunks remain cannot prove the file has no animation signal.
    Err(invalid_animation_probe(
        path,
        "WebP animation scan exceeded its chunk budget",
    ))
}

/// Look for an ISOBMFF brand in the `ftyp` box of the first 4 KiB of a file.
///
/// Both the standard 32-bit box size and the 64-bit `largesize` form are
/// handled; the scan buffer is bounded so a hostile file cannot force an
/// unbounded allocation. This mirrors the probe crate's brand detector.
fn has_isobmff_brand(path: &Path, target_brand: [u8; 4]) -> Result<bool, InputError> {
    const BRAND_SCAN_BYTES: u64 = 4 * 1024;
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(BRAND_SCAN_BYTES).unwrap_or(0))
        .map_err(|_| invalid_animation_probe(path, "cannot allocate ISOBMFF brand scan buffer"))?;
    let read = file
        .take(BRAND_SCAN_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|source| io_error(path, source))?;
    let bytes = &bytes[..read];
    if bytes.len() < 16 || bytes.get(4..8) != Some(b"ftyp".as_slice()) {
        return Ok(false);
    }
    let size32 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let (brand_start, box_end) = if size32 == 1 {
        let Some(large) = bytes.get(8..16) else {
            return Ok(false);
        };
        let largesize = u64::from_be_bytes([
            large[0], large[1], large[2], large[3], large[4], large[5], large[6], large[7],
        ]);
        if largesize < 24 {
            return Ok(false);
        }
        (
            16_usize,
            usize::try_from(largesize)
                .unwrap_or(bytes.len())
                .min(bytes.len()),
        )
    } else if size32 == 0 {
        (8_usize, bytes.len())
    } else {
        if size32 < 16 {
            return Ok(false);
        }
        (
            8_usize,
            usize::try_from(size32)
                .unwrap_or(bytes.len())
                .min(bytes.len()),
        )
    };
    if bytes
        .get(brand_start..brand_start.saturating_add(4))
        .is_some_and(|brand| brand == target_brand.as_slice())
    {
        return Ok(true);
    }
    let mut offset = brand_start.saturating_add(8);
    while offset.saturating_add(4) <= box_end {
        if bytes
            .get(offset..offset.saturating_add(4))
            .is_some_and(|brand| brand == target_brand.as_slice())
        {
            return Ok(true);
        }
        offset = offset.saturating_add(4);
    }
    Ok(false)
}

fn is_animated_image(
    path: &Path,
    probed: &fastconv_probe::ProbedVideo,
    extension: Option<&str>,
) -> Result<bool, InputError> {
    if is_forced_animation_extension(extension.unwrap_or_default()) {
        return Ok(true);
    }
    match probed.format {
        VideoContainerFormat::Apng => apng_declares_animation(path),
        VideoContainerFormat::Gif => gif_has_multiple_frames(path),
        VideoContainerFormat::Webp => webp_declares_animation(path),
        VideoContainerFormat::Jxl => Ok(probed.streams.iter().any(|stream| {
            // Mirror the probe crate's contract: only a video stream can carry
            // JXL animation metadata. An audio stream with a stale animation
            // field must not turn a still into an animated-video job.
            stream.kind() == VideoStreamKind::Video
                && stream
                    .animation()
                    .and_then(fastconv_domain::AnimationMeta::frame_count)
                    .is_some()
        })),
        VideoContainerFormat::Avif => has_isobmff_brand(path, *b"avis"),
        VideoContainerFormat::Heic => {
            Ok(has_isobmff_brand(path, *b"heis")? || has_isobmff_brand(path, *b"msf1")?)
        }
        VideoContainerFormat::Mp4
        | VideoContainerFormat::Mkv
        | VideoContainerFormat::Webm
        | VideoContainerFormat::Mov
        | VideoContainerFormat::Avi
        | VideoContainerFormat::Ts => Ok(false),
    }
}

fn classify_probed_video(
    probed: &fastconv_probe::ProbedVideo,
    path: &Path,
    extension: Option<&str>,
) -> Result<(JobMediaKind, MediaFacts), InputError> {
    let has_video = probed
        .streams
        .iter()
        .any(|stream| stream.kind() == VideoStreamKind::Video);
    let has_audio = probed
        .streams
        .iter()
        .any(|stream| stream.kind() == VideoStreamKind::Audio);
    let animated = is_animated_image(path, probed, extension)?;
    let facts = MediaFacts {
        has_audio,
        is_animated_image: animated,
    };
    if !has_video && has_audio {
        return Ok((JobMediaKind::Audio, facts));
    }
    if animated {
        return Ok((JobMediaKind::Video, facts));
    }
    if probed.format.is_animation() {
        // A still GIF/WebP/AVIF/JXL/HEIC is also a valid image input. It becomes
        // a video job only when the format-specific animation probe finds frames.
        return Ok((JobMediaKind::Image, facts));
    }
    Ok((JobMediaKind::Video, facts))
}

/// One probed source: its path, its media kind and the capability facts that
/// the selected output target must respect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbedSource {
    pub path: PathBuf,
    pub kind: JobMediaKind,
    pub facts: MediaFacts,
}

/// One intake expansion: the accepted sources plus how many directory entries
/// were skipped instead of aborting the whole import.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IntakeReport {
    pub accepted: Vec<ProbedSource>,
    /// Non-media, unrecognized, non-file, symlink or hidden entries.
    pub skipped_unsupported: usize,
    /// Entries already accepted earlier in this intake.
    pub skipped_duplicates: usize,
    /// Entries found inside a folder after the queue reached
    /// [`MAX_QUEUED_JOBS`]: the folder import keeps the accepted files and
    /// stops adding instead of aborting.
    pub skipped_queue_full: usize,
}

impl IntakeReport {
    /// Total skipped entries.
    #[must_use]
    pub const fn skipped(&self) -> usize {
        self.skipped_unsupported + self.skipped_duplicates + self.skipped_queue_full
    }

    /// Short GUI note, e.g. `skipped 3 unsupported/duplicate`.
    #[must_use]
    pub fn skip_summary(&self) -> Option<String> {
        let skipped = self.skipped();
        (skipped > 0).then(|| {
            if self.skipped_queue_full > 0 {
                format!("skipped {skipped} (queue full)")
            } else {
                format!("skipped {skipped} unsupported/duplicate")
            }
        })
    }

    /// Path-only view for callers that do not need the media kind.
    #[must_use]
    pub fn paths(&self) -> Vec<PathBuf> {
        self.accepted
            .iter()
            .map(|source| source.path.clone())
            .collect()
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
pub fn probe_media_file(path: &Path) -> Result<ProbedSource, InputError> {
    let meta = fs::symlink_metadata(path).map_err(|source| ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(InputError::Symlink(path.to_path_buf()));
    }

    let validated = fastconv_probe::validate_source_file(path)?;
    let extension = validated
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    let accepted = |kind, facts| ProbedSource {
        path: path.to_path_buf(),
        kind,
        facts,
    };
    if let Some(kind) = kind_from_extension(&validated) {
        return match kind {
            JobMediaKind::Image => {
                fastconv_probe::probe_image_with_alpha(&validated)?;
                Ok(accepted(
                    JobMediaKind::Image,
                    MediaFacts {
                        has_audio: false,
                        is_animated_image: false,
                    },
                ))
            }
            JobMediaKind::Video => {
                let probed = fastconv_probe::probe_video(&validated)?;
                classify_probed_video(&probed, &validated, extension.as_deref())
                    .map(|(kind, facts)| accepted(kind, facts))
            }
            JobMediaKind::Audio => {
                fastconv_probe::probe_audio(&validated)?;
                Ok(accepted(
                    JobMediaKind::Audio,
                    MediaFacts {
                        has_audio: true,
                        is_animated_image: false,
                    },
                ))
            }
        };
    }

    // Ambiguous and unknown extensions are resolved using validated container
    // bytes, not the filename alone. Animation metadata separates still images
    // from animated image targets; audio-only video containers enter Audio.
    let path = validated.as_path();
    if let Ok(probed) = fastconv_probe::probe_video(path) {
        let (kind, facts) = classify_probed_video(&probed, path, extension.as_deref())?;
        if kind != JobMediaKind::Image {
            return Ok(accepted(kind, facts));
        }
    }
    if is_image_extension(extension.as_deref().unwrap_or_default())
        && fastconv_probe::probe_image_with_alpha(path).is_ok()
    {
        return Ok(accepted(
            JobMediaKind::Image,
            MediaFacts {
                has_audio: false,
                is_animated_image: false,
            },
        ));
    }
    if fastconv_probe::probe_audio(path).is_ok() {
        return Ok(accepted(
            JobMediaKind::Audio,
            MediaFacts {
                has_audio: true,
                is_animated_image: false,
            },
        ));
    }
    if fastconv_probe::probe_image_with_alpha(path).is_ok() {
        return Ok(accepted(
            JobMediaKind::Image,
            MediaFacts {
                has_audio: false,
                is_animated_image: false,
            },
        ));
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

/// Expand dropped files and directories into a bounded, de-duplicated intake
/// report. Each file is classified exactly once here, so callers never need to
/// probe the same path a second time.
///
/// Directory entries that are hidden, symlinks, non-files, non-media or
/// duplicates are counted and skipped: one stray file in a folder must not
/// abort the whole import. Paths the user dropped explicitly keep the strict
/// behaviour (a symlink or invalid media file is an error, never silently
/// ignored).
///
/// Directory recursion is capped at [`MAX_EXPANSION_DEPTH`] and entries are
/// capped at [`MAX_DIR_ENTRIES`] before sorting/recursing. Children are visited
/// in natural order (`clip_2` before `clip_10`), matching the Frames/Stack
/// folder scans.
///
/// # Errors
///
/// Returns an error on filesystem failures, explicit symlinks, recursion past
/// [`MAX_EXPANSION_DEPTH`], invalid explicitly dropped media, explicit
/// duplicate sources, or a full queue.
pub fn expand_and_probe_paths(paths: &[PathBuf]) -> Result<IntakeReport, InputError> {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut report = IntakeReport::default();
    for path in paths {
        expand_one(path, 0, &mut seen, &mut report)?;
    }
    Ok(report)
}

/// Path-only view of [`expand_and_probe_paths`] for callers that do not need
/// the media kind.
///
/// # Errors
///
/// Returns the same errors as [`expand_and_probe_paths`].
pub fn expand_input_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, InputError> {
    Ok(expand_and_probe_paths(paths)?.paths())
}

fn expand_one(
    path: &Path,
    depth: u8,
    seen: &mut HashSet<PathBuf>,
    report: &mut IntakeReport,
) -> Result<(), InputError> {
    if depth > MAX_EXPANSION_DEPTH {
        return Err(InputError::TooDeep {
            path: path.to_path_buf(),
            depth,
        });
    }
    // Only explicitly dropped roots keep strict rejection; everything found
    // inside a folder is best-effort intake.
    let explicit = depth == 0;
    let meta = fs::symlink_metadata(path).map_err(|source| ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        if explicit {
            return Err(InputError::Symlink(path.to_path_buf()));
        }
        report.skipped_unsupported += 1;
        return Ok(());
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
            // Hidden entries are editor/OS noise, never media the user meant
            // to import from a folder.
            if entry.file_name().as_encoded_bytes().first() == Some(&b'.') {
                continue;
            }
            children.push(entry.path());
        }
        children.sort_by(|left, right| {
            let left_name = left
                .file_name()
                .map_or(<&[u8]>::default(), OsStr::as_encoded_bytes);
            let right_name = right
                .file_name()
                .map_or(<&[u8]>::default(), OsStr::as_encoded_bytes);
            fastconv_probe::natural_cmp_bytes(left_name, right_name).then_with(|| left.cmp(right))
        });
        for child in children {
            expand_one(&child, depth.saturating_add(1), seen, report)?;
        }
        return Ok(());
    }
    if !meta.is_file() {
        if explicit {
            return Err(InputError::Probe(ProbeError::NotAFile(path.to_path_buf())));
        }
        report.skipped_unsupported += 1;
        return Ok(());
    }

    // A full folder scan stops retaining paths: once the queue is full every
    // later file would only bloat `seen` for an entry that is never queued.
    if !explicit && report.accepted.len() >= MAX_QUEUED_JOBS {
        report.skipped_queue_full += 1;
        return Ok(());
    }
    let key = identity(path);
    if !seen.insert(key) {
        if explicit {
            return Err(InputError::Duplicate(path.to_path_buf()));
        }
        report.skipped_duplicates += 1;
        return Ok(());
    }
    if report.accepted.len() >= MAX_QUEUED_JOBS {
        // An explicitly dropped file still reports the hard limit, but a
        // folder keeps everything it accepted so far and counts the rest as
        // skipped instead of losing the whole import.
        if explicit {
            return Err(InputError::QueueFull);
        }
        report.skipped_queue_full += 1;
        return Ok(());
    }
    match probe_media_file(path) {
        Ok(source) => report.accepted.push(source),
        Err(_) if !explicit => report.skipped_unsupported += 1,
        Err(err) => return Err(err),
    }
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
    use crate::test_support::TempDir;
    use fastconv_domain::hardware::{CpuInfo, GpuAdapterInfo, GpuVendor};
    use fastconv_domain::{GpuCapability, SimdLevel};
    use std::num::NonZeroUsize;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn png_chunk(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::with_capacity(payload.len().saturating_add(12));
        let length = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        chunk.extend_from_slice(&length.to_be_bytes());
        chunk.extend_from_slice(&kind);
        chunk.extend_from_slice(payload);
        chunk.extend_from_slice(&[0_u8; 4]);
        chunk
    }

    fn write_apng_with_frames(path: &Path, frames: u32) -> TestResult {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = vec![0_u8; 13];
        ihdr[0..4].copy_from_slice(&2_u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&2_u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6;
        bytes.extend_from_slice(&png_chunk(*b"IHDR", &ihdr));
        let mut actl = Vec::with_capacity(8);
        actl.extend_from_slice(&frames.to_be_bytes());
        actl.extend_from_slice(&0_u32.to_be_bytes());
        bytes.extend_from_slice(&png_chunk(*b"acTL", &actl));
        bytes.extend_from_slice(&png_chunk(*b"IEND", &[]));
        fs::write(path, bytes)?;
        Ok(())
    }

    fn isobmff_bytes(major: [u8; 4], compatibles: &[[u8; 4]], largesize: bool) -> Vec<u8> {
        let payload_len = 8_usize.saturating_add(compatibles.len().saturating_mul(4));
        let header_len = if largesize { 16_usize } else { 8_usize };
        let box_len = header_len.saturating_add(payload_len);
        let mut bytes = Vec::with_capacity(box_len);
        if largesize {
            bytes.extend_from_slice(&1_u32.to_be_bytes());
            bytes.extend_from_slice(b"ftyp");
            bytes.extend_from_slice(&u64::try_from(box_len).unwrap_or(0).to_be_bytes());
        } else {
            bytes.extend_from_slice(&u32::try_from(box_len).unwrap_or(u32::MAX).to_be_bytes());
            bytes.extend_from_slice(b"ftyp");
        }
        bytes.extend_from_slice(&major);
        bytes.extend_from_slice(&0_u32.to_be_bytes());
        for brand in compatibles {
            bytes.extend_from_slice(brand);
        }
        bytes
    }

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
    fn badge_is_honest_in_all_four_states() -> TestResult {
        let hw = host(true)?;
        let ready = derive_badge_state(&hw, true);
        assert_eq!(
            ready,
            HardwareBadgeState::NvencReady {
                gpu: "Test NVENC".to_owned()
            }
        );
        assert_eq!(ready.label(), "NVENC");
        assert!(ready.is_visible());
        assert!(
            ready
                .tooltip()
                .is_some_and(|text| text.contains("Test NVENC"))
        );

        let not_compiled = derive_badge_state(&hw, false);
        assert_eq!(
            not_compiled,
            HardwareBadgeState::HardwareNotCompiled {
                gpu: "Test NVENC".to_owned()
            }
        );
        assert_eq!(not_compiled.label(), "NVENC");
        assert!(not_compiled.is_visible());
        assert!(
            not_compiled
                .tooltip()
                .is_some_and(|text| text.contains("without NVENC"))
        );

        // Capable build, no NVENC hardware: red mismatch when compiled in.
        let no_hardware = host(false)?;
        let mismatch = derive_badge_state(&no_hardware, true);
        assert!(matches!(
            mismatch,
            HardwareBadgeState::CompiledWithoutHardware { .. }
        ));
        assert_eq!(mismatch.label(), "NVENC");
        assert!(mismatch.is_visible());

        // Neither hardware nor compile-time support: the badge disappears.
        let unavailable = derive_badge_state(&no_hardware, false);
        assert_eq!(unavailable, HardwareBadgeState::Unavailable);
        assert_eq!(unavailable.label(), "");
        assert!(!unavailable.is_visible());
        assert_eq!(unavailable.tooltip(), None);
        Ok(())
    }

    #[test]
    fn host_summary_mentions_cpu_and_gpu_count() -> TestResult {
        let summary = host_summary(&host(true)?);
        assert!(summary.contains("Test CPU"));
        assert!(
            summary.contains("x86:avx2"),
            "SIMD must use Display, not Debug"
        );
        assert!(summary.contains("1 GPU adapter"));
        Ok(())
    }

    #[test]
    fn hardware_report_captures_cpu_adapters_and_backend_capabilities() -> TestResult {
        let report = HardwareProbeReport::from_hardware(&host(true)?, true);
        assert_eq!(report.cpu_model, "Test CPU");
        assert_eq!(report.architecture, "x86_64");
        assert_eq!(report.physical_cores, 4);
        assert_eq!(report.logical_threads, 8);
        assert_eq!(report.simd, "x86:avx2");
        assert_eq!(report.total_memory, "unknown");
        assert_eq!(report.adapters.len(), 1);
        assert_eq!(report.adapters[0].name, "Test GPU");
        assert_eq!(report.adapters[0].device_id, 0x1234);
        assert_eq!(report.backends.len(), 1);
        assert_eq!(report.backends[0].backend, "nvenc");
        assert!(report.backends[0].supports_encode);
        assert!(report.backends[0].supports_decode);
        assert!(report.backends[0].compiled_in);
        assert_eq!(report.error, None);
        assert!(report.summary().contains("4 cores / 8 threads"));

        let uncompiled = HardwareProbeReport::from_hardware(&host(true)?, false);
        assert!(!uncompiled.backends[0].compiled_in);
        Ok(())
    }

    #[test]
    fn failed_hardware_report_is_explicit_not_an_empty_claim() {
        let report = HardwareProbeReport::failed("no sysfs", false);
        assert_eq!(report.error.as_deref(), Some("no sysfs"));
        assert!(report.summary().contains("Hardware probe failed"));
        assert_eq!(report.adapters, []);
        assert_eq!(
            probe_hardware_report().nvenc_compiled,
            fastconv_pipeline::nvenc_compiled_in()
        );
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
    fn extension_classifier_covers_cli_image_audio_and_video_aliases() {
        for extension in [
            "tiff", "bmp", "ico", "qoi", "pnm", "pam", "ppm", "pgm", "pbm", "jfif",
        ] {
            assert_eq!(
                kind_from_extension(Path::new(&format!("input.{extension}"))),
                Some(JobMediaKind::Image),
                "{extension}"
            );
        }
        for extension in [
            "aiff", "aif", "aifc", "ogg", "oga", "opus", "aac", "m4a", "m4b", "m4p",
        ] {
            assert_eq!(
                kind_from_extension(Path::new(&format!("input.{extension}"))),
                Some(JobMediaKind::Audio),
                "{extension}"
            );
        }
        for extension in [
            "apng", "avi", "mov", "qt", "ts", "m2ts", "mts", "mp4", "m4v", "mkv", "webm",
        ] {
            assert_eq!(
                kind_from_extension(Path::new(&format!("input.{extension}"))),
                Some(JobMediaKind::Video),
                "{extension}"
            );
        }
        for extension in ["heics", "heifs"] {
            assert_eq!(
                kind_from_extension(Path::new(&format!("input.{extension}"))),
                Some(JobMediaKind::Video),
                "{extension}"
            );
        }
        for extension in ["gif", "webp", "png", "heic", "heif", "avif", "jxl"] {
            assert_eq!(
                kind_from_extension(Path::new(&format!("input.{extension}"))),
                None,
                "{extension} requires its actual media bytes to distinguish still from animation"
            );
        }
    }

    #[test]
    fn png_and_gif_bytes_distinguish_stills_from_animations() -> TestResult {
        let dir = TempDir::new()?;
        let still_png = dir.path().join("still.png");
        crate::test_support::write_tiny_png(&still_png, 2, 2)?;
        assert_eq!(probe_media_file(&still_png)?.kind, JobMediaKind::Image);

        let animated_gif = dir.path().join("animated.gif");
        crate::test_support::write_tiny_animated_gif(&animated_gif)?;
        assert_eq!(probe_media_file(&animated_gif)?.kind, JobMediaKind::Video);
        Ok(())
    }

    #[test]
    fn folder_intake_skips_junk_hidden_symlinks_and_duplicates() -> TestResult {
        let dir = TempDir::new()?;
        let folder = dir.path().join("batch");
        fs::create_dir_all(folder.join("nested"))?;
        let first = folder.join("clip_2.png");
        let second = folder.join("clip_10.png");
        crate::test_support::write_tiny_png(&first, 2, 2)?;
        crate::test_support::write_tiny_png(&second, 2, 2)?;
        // Junk that must be skipped, never abort the import.
        fs::write(folder.join("notes.txt"), b"not media")?;
        fs::write(folder.join("broken.png"), b"not a png")?;
        fs::write(folder.join(".hidden.png"), b"hidden")?;
        fs::create_dir_all(folder.join("subdir"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&first, folder.join("alias.png"))?;
        }
        // The same media reachable twice through the nested folder.
        crate::test_support::write_tiny_png(&folder.join("nested").join("copy.png"), 2, 2)?;

        let report = expand_and_probe_paths(&[folder])?;
        let names: Vec<String> = report
            .accepted
            .iter()
            .map(|source| {
                source
                    .path
                    .file_name()
                    .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
            })
            .collect();
        // Natural order: clip_2 before clip_10, nested folder after top files.
        assert_eq!(
            names,
            vec!["clip_2.png", "clip_10.png", "copy.png"],
            "junk must be skipped while real media keeps natural order"
        );
        assert!(report.skipped_unsupported >= 3, "{report:?}");
        assert_eq!(report.skipped_duplicates, 0);
        assert!(report.skip_summary().is_some());

        let overlapping = expand_and_probe_paths(&[
            dir.path().join("batch"),
            dir.path().join("batch").join("nested"),
        ])?;
        assert_eq!(
            overlapping.skipped_duplicates, 1,
            "a file reachable through two dropped folders is skipped once"
        );
        assert_eq!(overlapping.accepted.len(), names.len());

        let duplicate = expand_and_probe_paths(&[
            report.accepted[0].path.clone(),
            report.accepted[0].path.clone(),
        ]);
        assert!(
            matches!(duplicate, Err(InputError::Duplicate(_))),
            "an explicitly dropped duplicate is still an error"
        );
        Ok(())
    }

    #[test]
    fn folder_with_no_media_is_an_empty_intake_not_an_error() -> TestResult {
        let dir = TempDir::new()?;
        fs::write(dir.path().join("readme.txt"), b"no media here")?;
        fs::write(dir.path().join(".hidden.png"), b"hidden")?;
        let report = expand_and_probe_paths(&[dir.path().to_path_buf()])?;
        assert_eq!(report.accepted.len(), 0);
        assert_eq!(
            report.skipped_unsupported, 1,
            "hidden entries are not counted"
        );
        assert_eq!(report.skipped_duplicates, 0);
        Ok(())
    }

    #[test]
    fn folder_expansion_tolerates_a_full_queue() -> TestResult {
        let dir = TempDir::new()?;
        let folder = dir.path().join("batch");
        fs::create_dir_all(&folder)?;
        let first = folder.join("a.png");
        crate::test_support::write_tiny_png(&first, 2, 2)?;
        crate::test_support::write_tiny_png(&folder.join("b.png"), 2, 2)?;
        fs::write(folder.join("notes.txt"), b"not media")?;

        // Seed a report that is already at the hard cap.
        let mut report = IntakeReport::default();
        let seed = probe_media_file(&first)?;
        report.accepted = vec![seed; MAX_QUEUED_JOBS];

        // A folder scan keeps the accepted files and counts the rest as
        // skipped instead of aborting the whole import.
        let mut visited = HashSet::new();
        expand_one(&folder, 1, &mut visited, &mut report)?;
        assert_eq!(report.accepted.len(), MAX_QUEUED_JOBS);
        assert_eq!(
            report.skipped_queue_full, 3,
            "every entry past the cap is counted, not dropped silently"
        );
        assert!(
            report
                .skip_summary()
                .is_some_and(|note| note.contains("queue full"))
        );

        // An explicitly dropped file still reports the hard limit.
        let mut explicit_visited = HashSet::new();
        let rejected = expand_one(&first, 0, &mut explicit_visited, &mut report);
        assert!(matches!(rejected, Err(InputError::QueueFull)));
        Ok(())
    }

    #[test]
    fn probe_errors_never_leak_cli_subcommand_text() {
        let err = InputError::Probe(ProbeError::SmartConvertUnsupported {
            path: PathBuf::from("input.bin"),
            reason: "file is not a recognized image, audio, or video".to_owned(),
        });
        let text = err.to_string();
        assert!(!text.contains("explicit subcommand"), "{text}");
        assert!(!text.contains("--"), "{text}");
        assert!(
            text.contains("Unsupported or unrecognized media file"),
            "{text}"
        );
        assert!(text.contains("input.bin"), "{text}");
    }

    #[test]
    fn webp_scan_budget_exhaustion_is_an_error_not_a_still() -> TestResult {
        let dir = TempDir::new()?;
        let late = dir.path().join("late.webp");
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBP");
        for _ in 0..64 {
            bytes.extend_from_slice(b"JUNK");
            bytes.extend_from_slice(&0_u32.to_le_bytes());
        }
        bytes.extend_from_slice(b"ANIM");
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        fs::write(&late, bytes)?;
        assert!(webp_declares_animation(&late).is_err());
        Ok(())
    }

    #[test]
    fn apng_animation_requires_more_than_one_frame() -> TestResult {
        let dir = TempDir::new()?;
        let still = dir.path().join("one-frame.png");
        write_apng_with_frames(&still, 1)?;
        assert!(!apng_declares_animation(&still)?);
        let animated = dir.path().join("two-frames.png");
        write_apng_with_frames(&animated, 2)?;
        assert!(apng_declares_animation(&animated)?);
        Ok(())
    }

    #[test]
    fn completed_png_scan_without_actl_is_a_still_image() -> TestResult {
        let dir = TempDir::new()?;
        let still = dir.path().join("still.png");
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = vec![0_u8; 13];
        ihdr[0..4].copy_from_slice(&2_u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&2_u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6;
        bytes.extend_from_slice(&png_chunk(*b"IHDR", &ihdr));
        bytes.extend_from_slice(&png_chunk(*b"IEND", &[]));
        fs::write(&still, bytes)?;
        assert!(!apng_declares_animation(&still)?);
        Ok(())
    }

    #[test]
    fn large_idat_does_not_exhaust_the_metadata_budget() -> TestResult {
        let dir = TempDir::new()?;
        let path = dir.path().join("large-still.png");
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = vec![0_u8; 13];
        ihdr[0..4].copy_from_slice(&4096_u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&4096_u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6;
        bytes.extend_from_slice(&png_chunk(*b"IHDR", &ihdr));
        // A valid 4096x4096 still PNG can carry more than 16 MiB of image data.
        let payload = vec![0_u8; 17 * 1024 * 1024];
        bytes.extend_from_slice(&png_chunk(*b"IDAT", &payload));
        bytes.extend_from_slice(&png_chunk(*b"IEND", &[]));
        fs::write(&path, bytes)?;
        assert!(!apng_declares_animation(&path)?);
        Ok(())
    }

    #[test]
    fn still_webp_with_exactly_64_chunks_is_not_rejected() -> TestResult {
        let dir = TempDir::new()?;
        let path = dir.path().join("sixty-four.webp");
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(b"WEBP");
        for _ in 0..64 {
            bytes.extend_from_slice(b"JUNK");
            bytes.extend_from_slice(&0_u32.to_le_bytes());
        }
        fs::write(&path, bytes)?;
        assert!(!webp_declares_animation(&path)?);
        Ok(())
    }

    #[test]
    fn apng_scan_budget_exhaustion_is_an_error_not_a_still() -> TestResult {
        let dir = TempDir::new()?;
        let late = dir.path().join("late-apng.png");
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = vec![0_u8; 13];
        ihdr[0..4].copy_from_slice(&2_u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&2_u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6;
        bytes.extend_from_slice(&png_chunk(*b"IHDR", &ihdr));
        // The scanner examines 4096 chunks; put acTL immediately beyond that.
        for _ in 0..4095 {
            bytes.extend_from_slice(&png_chunk(*b"tEXt", &[]));
        }
        let mut actl = Vec::with_capacity(8);
        actl.extend_from_slice(&2_u32.to_be_bytes());
        actl.extend_from_slice(&0_u32.to_be_bytes());
        bytes.extend_from_slice(&png_chunk(*b"acTL", &actl));
        bytes.extend_from_slice(&png_chunk(*b"IEND", &[]));
        fs::write(&late, bytes)?;
        assert!(apng_declares_animation(&late).is_err());
        Ok(())
    }

    #[test]
    fn isobmff_brands_separate_stills_from_animated_images() -> TestResult {
        let dir = TempDir::new()?;
        let still_avif = dir.path().join("still.avif");
        fs::write(&still_avif, isobmff_bytes(*b"avif", &[*b"mif1"], false))?;
        assert!(!has_isobmff_brand(&still_avif, *b"avis")?);

        let animated_avif = dir.path().join("animated.avif");
        fs::write(&animated_avif, isobmff_bytes(*b"avis", &[*b"avif"], false))?;
        assert!(has_isobmff_brand(&animated_avif, *b"avis")?);

        let compatible_heic = dir.path().join("animated.heic");
        fs::write(
            &compatible_heic,
            isobmff_bytes(*b"heic", &[*b"mif1", *b"msf1"], false),
        )?;
        assert!(has_isobmff_brand(&compatible_heic, *b"msf1")?);
        assert!(!has_isobmff_brand(&compatible_heic, *b"heis")?);

        let large_heic = dir.path().join("animated-large.heic");
        fs::write(&large_heic, isobmff_bytes(*b"heis", &[], true))?;
        assert!(has_isobmff_brand(&large_heic, *b"heis")?);

        let not_isobmff = dir.path().join("not-isobmff.bin");
        fs::write(&not_isobmff, b"definitely not an ftyp box")?;
        assert!(!has_isobmff_brand(&not_isobmff, *b"avis")?);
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
