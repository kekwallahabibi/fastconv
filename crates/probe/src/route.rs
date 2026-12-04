//! Smart `convert` routing boundary.
//!
//! This is the only place outside `fastconv-probe` that may inspect source bytes,
//! target paths or `--to` values to decide which explicit pipeline a `convert`
//! invocation means. It deliberately reuses the existing magic sniffers instead
//! of maintaining a second set of signatures, and every ambiguous or unsupported
//! route points at the six explicit subcommands.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use fastconv_domain::{
    AudioOutputFormat, ImageInputFormat, VideoContainerFormat, VideoStreamInfo, VideoStreamKind,
};

use crate::ProbeError;
use crate::audio::detect_audio_magic;
use crate::image::{resolve_sniffed_input, sniff_magic_format};
use crate::video::{detect_video_magic, probe_video};

/// Bytes enough for every existing magic sniffer (three MPEG-TS packets plus
/// the RIFF/ISOBMFF/EBML headers), shared with the video probe prefix size.
const ROUTE_PREFIX_BYTES: usize = 576;
/// Animation markers (acTL, VP8X/ANIM, ftyp brands) live near the file header.
const ANIMATION_SCAN_BYTES: u64 = 1024 * 1024;
const ISOBMFF_BRAND_SCAN_BYTES: u64 = 64 * 1024;
/// Bounded GIF structure scan; a second frame beyond this budget is diagnosed
/// instead of being mistaken for a still image.
const GIF_ROUTE_SCAN_BYTES: u64 = ANIMATION_SCAN_BYTES;

/// Which explicit pipeline a smart `convert` invocation resolves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SmartConvertRoute {
    /// A single still image, or a batch of still images into a directory.
    Image,
    /// Audio transcode or audio-track extraction.
    Audio,
    /// Video transcode into a video/animation container.
    Video,
    /// Frame extraction into a directory.
    Frames,
    /// A stack of still images into one animation or video file.
    Stack,
}

impl SmartConvertRoute {
    /// CLI subcommand name matching this route.
    #[must_use]
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Frames => "frames",
            Self::Stack => "stack",
        }
    }
}

impl fmt::Display for SmartConvertRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_name())
    }
}

/// Source classification used internally before collapsing to a route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceKind {
    StillImage(ImageInputFormat),
    AnimatedImage(ImageInputFormat),
    Video(VideoContainerFormat),
    Audio,
}

impl SourceKind {
    const fn is_image(self) -> bool {
        matches!(self, Self::StillImage(_) | Self::AnimatedImage(_))
    }

    const fn group(self) -> MediaGroup {
        match self {
            Self::StillImage(_) | Self::AnimatedImage(_) => MediaGroup::Image,
            Self::Video(_) => MediaGroup::Video,
            Self::Audio => MediaGroup::Audio,
        }
    }
}

/// Target -- to --to values are reduced to one of these media families, so a
/// `.png` target plus `--to webp` is not a conflict (both are images) while a
/// `.mp4` target plus `--to flac` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MediaGroup {
    Image,
    Video,
    Audio,
}

impl fmt::Display for MediaGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Image => "image",
            Self::Video => "video/animation",
            Self::Audio => "audio",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetKind {
    StillImage,
    AnimatedImage,
    Video,
    Audio,
}

impl TargetKind {
    const fn group(self) -> MediaGroup {
        match self {
            Self::StillImage | Self::AnimatedImage => MediaGroup::Image,
            Self::Video => MediaGroup::Video,
            Self::Audio => MediaGroup::Audio,
        }
    }

    /// Whether this target names an animation/video file rather than a still.
    const fn is_video_family(self) -> bool {
        matches!(self, Self::Video | Self::AnimatedImage)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetDesc {
    Directory,
    File(TargetKind),
}

/// A file extension alone cannot express APNG when the target ends in `.png`;
/// `--to apng` is the authoritative animation signal in that case.
fn target_is_animation(target: TargetDesc, to_kind: Option<TargetKind>) -> bool {
    match target {
        TargetDesc::File(kind) => {
            kind.is_video_family() || to_kind.is_some_and(TargetKind::is_video_family)
        }
        TargetDesc::Directory => to_kind.is_some_and(TargetKind::is_video_family),
    }
}

const STILL_IMAGE_EXTS: &[&str] = &[
    "png", "jpg", "jpeg", "bmp", "qoi", "tif", "tiff", "ico", "pnm", "ppm", "pgm", "pbm", "pam",
];

fn ambiguous(reason: impl Into<String>) -> ProbeError {
    ProbeError::SmartConvertAmbiguous {
        reason: reason.into(),
    }
}

fn unsupported(path: &Path, reason: impl Into<String>) -> ProbeError {
    ProbeError::SmartConvertUnsupported {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn scan_budget(path: &Path, reason: impl Into<String>) -> ProbeError {
    ProbeError::SmartConvertScanBudgetExhausted {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn io_error(path: &Path, source: std::io::Error) -> ProbeError {
    ProbeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Resolves a smart `convert` invocation to exactly one explicit subcommand.
///
/// `sources` contains every positional except the last; `target` is that last
/// positional. `explicit_to` is the raw `--to` value (without the flag itself).
///
/// # Errors
///
/// Returns [`ProbeError`] when a source cannot be sniffed, a directory mixes
/// media kinds, the target and `--to` disagree, or no single route applies.
/// Every such error names the six explicit subcommands.
pub fn resolve_smart_convert_route(
    sources: &[PathBuf],
    target: &Path,
    explicit_to: Option<&str>,
) -> Result<SmartConvertRoute, ProbeError> {
    resolve_route(sources, target, explicit_to).map_err(|error| match error {
        ProbeError::SmartConvertAmbiguous { .. }
        | ProbeError::SmartConvertUnsupported { .. }
        | ProbeError::SmartConvertScanBudgetExhausted { .. } => error,
        other => ProbeError::SmartConvertUnsupported {
            path: sources
                .first()
                .map_or_else(|| target.to_path_buf(), Clone::clone),
            reason: other.to_string(),
        },
    })
}

fn resolve_route(
    sources: &[PathBuf],
    target: &Path,
    explicit_to: Option<&str>,
) -> Result<SmartConvertRoute, ProbeError> {
    if sources.is_empty() {
        return Err(ambiguous("no source paths were given"));
    }

    let to_kind = explicit_to.map(classify_to).transpose()?;
    let target_desc = classify_target(target, to_kind)?;
    if let (Some(to_kind), TargetDesc::File(target_kind)) = (to_kind, target_desc)
        && to_kind.group() != target_kind.group()
    {
        return Err(ambiguous(format!(
            "--to {to_kind:?} conflicts with target extension (a {} target)",
            target_kind.group()
        )));
    }

    if sources.len() >= 2 {
        return resolve_multi_source(sources, target_desc, to_kind);
    }

    let source = &sources[0];
    let metadata = fs::metadata(source).map_err(|source_err| io_error(source, source_err))?;
    if !metadata.is_file() && !metadata.is_dir() {
        return Err(unsupported(
            source,
            "source is neither a file nor a directory",
        ));
    }
    if metadata.is_dir() {
        return resolve_source_directory(source, target_desc, to_kind);
    }
    let kind = classify_source_file(source)?;
    resolve_single_source(kind, source, target, target_desc, to_kind)
}

fn resolve_multi_source(
    sources: &[PathBuf],
    target_desc: TargetDesc,
    to_kind: Option<TargetKind>,
) -> Result<SmartConvertRoute, ProbeError> {
    for source in sources {
        let kind = classify_source_file(source)?;
        if !kind.is_image() {
            return Err(unsupported(
                source,
                "a multi-source stack accepts still or animated image files only",
            ));
        }
    }
    let stack_target = target_is_animation(target_desc, to_kind);
    if stack_target && target_desc != TargetDesc::Directory {
        Ok(SmartConvertRoute::Stack)
    } else {
        Err(ambiguous(
            "multiple sources need a single video/animation file target (or --to of a video/animation format)",
        ))
    }
}

fn resolve_single_source(
    kind: SourceKind,
    source: &Path,
    target: &Path,
    target_desc: TargetDesc,
    to_kind: Option<TargetKind>,
) -> Result<SmartConvertRoute, ProbeError> {
    match kind {
        SourceKind::StillImage(_) => match (target_desc, to_kind) {
            (TargetDesc::Directory, Some(kind)) if !matches!(kind.group(), MediaGroup::Image) => {
                Err(unsupported(
                    source,
                    "a still image cannot be converted to audio or a video container",
                ))
            }
            (TargetDesc::File(kind), _) if !matches!(kind.group(), MediaGroup::Image) => {
                Err(unsupported(
                    source,
                    "a still image cannot be written to an audio or video container",
                ))
            }
            (TargetDesc::Directory | TargetDesc::File(_), _) => Ok(SmartConvertRoute::Image),
        },
        SourceKind::AnimatedImage(_) => match (target_desc, to_kind) {
            (TargetDesc::Directory, Some(TargetKind::Video)) => Ok(SmartConvertRoute::Video),
            (TargetDesc::Directory, Some(kind)) if kind.group() == MediaGroup::Audio => Err(
                unsupported(source, "an animated image has no audio track to extract"),
            ),
            (TargetDesc::Directory, _) => Ok(SmartConvertRoute::Frames),
            (TargetDesc::File(target_kind), _) => {
                if target_kind.is_video_family() || to_kind.is_some_and(TargetKind::is_video_family)
                {
                    Ok(SmartConvertRoute::Video)
                } else if matches!(target_kind, TargetKind::Audio)
                    || to_kind.is_some_and(|kind| kind.group() == MediaGroup::Audio)
                {
                    Err(unsupported(
                        source,
                        "an animated image has no audio track to extract",
                    ))
                } else {
                    Ok(SmartConvertRoute::Image)
                }
            }
        },
        SourceKind::Video(_) => match (target_desc, to_kind) {
            (TargetDesc::File(TargetKind::Audio), _)
            | (TargetDesc::Directory, Some(TargetKind::Audio)) => Ok(SmartConvertRoute::Audio),
            (TargetDesc::File(TargetKind::StillImage), _)
                if !to_kind.is_some_and(TargetKind::is_video_family) =>
            {
                Err(unsupported(
                    target,
                    "cannot write video frames to one still-image file; use a directory for `frames`",
                ))
            }
            (TargetDesc::File(_), _) => Ok(SmartConvertRoute::Video),
            (TargetDesc::Directory, Some(kind)) if kind.group() == MediaGroup::Video => {
                Ok(SmartConvertRoute::Video)
            }
            (TargetDesc::Directory, _) => Ok(SmartConvertRoute::Frames),
        },
        SourceKind::Audio => match (target_desc, to_kind) {
            (TargetDesc::File(TargetKind::Audio), _)
            | (TargetDesc::Directory, None | Some(TargetKind::Audio)) => {
                Ok(SmartConvertRoute::Audio)
            }
            (TargetDesc::File(_) | TargetDesc::Directory, _) => Err(unsupported(
                source,
                "audio sources only convert to audio files or directories",
            )),
        },
    }
}

fn resolve_source_directory(
    source: &Path,
    target_desc: TargetDesc,
    to_kind: Option<TargetKind>,
) -> Result<SmartConvertRoute, ProbeError> {
    let mut kinds = Vec::new();
    for entry in fs::read_dir(source).map_err(|err| io_error(source, err))? {
        let entry = entry.map_err(|err| io_error(source, err))?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        // Follow symlinks so a link to a regular media file is classified, and
        // propagate I/O failures from dangling links instead of hiding them.
        let metadata = fs::metadata(&path).map_err(|err| io_error(&path, err))?;
        if !metadata.is_file() {
            continue;
        }
        let kind = match classify_source_file(&path) {
            Ok(kind) => kind,
            // Stray non-media files (README, LICENSE, ...) must not poison an
            // otherwise homogeneous image/audio/video directory batch.
            Err(ProbeError::SmartConvertUnsupported { .. }) => continue,
            Err(err) => return Err(err),
        };
        kinds.push(kind);
    }
    if kinds.is_empty() {
        return Err(unsupported(
            source,
            "source directory has no supported image, audio or video files",
        ));
    }
    let groups = kinds
        .iter()
        .copied()
        .map(SourceKind::group)
        .collect::<HashSet<_>>();
    if groups.len() > 1 {
        return Err(ambiguous(format!("source directory mixes {} files", {
            let mut names = groups.iter().map(ToString::to_string).collect::<Vec<_>>();
            names.sort_unstable();
            names.join(", ")
        })));
    }
    let group = kinds[0].group();

    match (group, target_desc, to_kind) {
        (MediaGroup::Image, TargetDesc::File(_), _)
            if target_is_animation(target_desc, to_kind) =>
        {
            Ok(SmartConvertRoute::Stack)
        }
        (MediaGroup::Image, TargetDesc::Directory, Some(TargetKind::Video)) => Err(ambiguous(
            "an image stack target must be a file, not a directory",
        )),
        (MediaGroup::Image, TargetDesc::Directory, _) => Ok(SmartConvertRoute::Image),
        (MediaGroup::Audio, TargetDesc::Directory, None | Some(TargetKind::Audio))
        | (MediaGroup::Video, TargetDesc::Directory, Some(TargetKind::Audio)) => {
            Ok(SmartConvertRoute::Audio)
        }
        (MediaGroup::Video, TargetDesc::Directory, Some(kind))
            if kind.group() == MediaGroup::Video =>
        {
            Ok(SmartConvertRoute::Video)
        }
        (MediaGroup::Image, TargetDesc::File(_), _) => Err(ambiguous(
            "an image directory needs a directory target for `image` or a video/animation file for `stack`",
        )),
        (_, _, _) => Err(ambiguous(format!(
            "a directory of {group} files needs a directory target and a matching --to",
        ))),
    }
}

fn classify_source_file(path: &Path) -> Result<SourceKind, ProbeError> {
    let metadata = fs::metadata(path).map_err(|err| io_error(path, err))?;
    if !metadata.is_file() {
        return Err(unsupported(path, "source is not a regular file"));
    }
    let prefix = read_prefix(path)?;

    // M4A/M4B/M4P brands are audio even though they share ISOBMFF with MP4 and
    // HEIC; `detect_audio_magic` already excludes every still-image brand.
    if detect_audio_magic(&prefix).is_some() {
        return Ok(SourceKind::Audio);
    }

    if let Some(sniffed) = sniff_magic_format(&prefix, false) {
        let mut file = File::open(path).map_err(|err| io_error(path, err))?;
        let resolved = resolve_sniffed_input(&mut file, path, sniffed)?.format;
        let animated = animation_capable(resolved) && detect_animated(path, resolved)?;
        return Ok(if animated {
            SourceKind::AnimatedImage(resolved)
        } else {
            SourceKind::StillImage(resolved)
        });
    }

    if let Some(container) = detect_video_magic(&prefix) {
        if container.is_animation() {
            return Err(unsupported(
                path,
                "animated image could not be validated as a still-image header",
            ));
        }
        // Read-only validation at the boundary: a malformed video container is
        // reported here rather than being silently dispatched to `video`.
        // Generic `isom` brands are shared by audio-only MP4s, so the probed
        // stream kinds decide the route rather than the container brand.
        let probed = probe_video(path)?;
        if probed
            .streams
            .iter()
            .any(|stream| stream.kind() == VideoStreamKind::Video)
        {
            return Ok(SourceKind::Video(container));
        }
        if probed
            .streams
            .iter()
            .any(|stream| stream.kind() == VideoStreamKind::Audio)
        {
            return Ok(SourceKind::Audio);
        }
        return Err(unsupported(
            path,
            "container has no video or audio track to route",
        ));
    }

    Err(unsupported(
        path,
        "unrecognized source media (expected image, audio or video magic bytes)",
    ))
}

fn read_prefix(path: &Path) -> Result<Vec<u8>, ProbeError> {
    let mut file = File::open(path).map_err(|err| io_error(path, err))?;
    let mut buf = [0_u8; ROUTE_PREFIX_BYTES];
    let mut filled = 0_usize;
    while filled < buf.len() {
        let slot = buf
            .get_mut(filled..)
            .ok_or_else(|| unsupported(path, "magic prefix offset overflow"))?;
        match file.read(slot) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(io_error(path, err)),
        }
    }
    Ok(buf[..filled].to_vec())
}

fn animation_capable(format: ImageInputFormat) -> bool {
    matches!(
        format,
        ImageInputFormat::Png
            | ImageInputFormat::Gif
            | ImageInputFormat::Webp
            | ImageInputFormat::Jxl
            | ImageInputFormat::Avif
            | ImageInputFormat::Heic
    )
}

/// The JXL probe attaches a frame count only for streams whose codestream
/// declares animation; a declared one-frame animation is still an animation,
/// while still images leave the count unset despite sharing the 100 ms default.
fn jxl_stream_is_animated(stream: &VideoStreamInfo) -> bool {
    stream.kind() == VideoStreamKind::Video
        && stream
            .animation()
            .is_some_and(|animation| animation.frame_count().is_some())
}

/// Byte-level animation detectors. They only look for container-level signals
/// (APNG `acTL`, WebP animation flags, animated ISOBMFF brands) and never
/// decode pixels; full validation stays in the existing probe/pipeline paths.
fn detect_animated(path: &Path, format: ImageInputFormat) -> Result<bool, ProbeError> {
    match format {
        ImageInputFormat::Png => {
            let bytes = read_bounded(path, ANIMATION_SCAN_BYTES, "PNG")?;
            Ok(png_frame_count(&bytes) > 1)
        }
        ImageInputFormat::Gif => Ok(gif_frame_count(path)? > 1),
        ImageInputFormat::Webp => {
            let bytes = read_bounded(path, ANIMATION_SCAN_BYTES, "WebP")?;
            Ok(webp_is_animated(&bytes))
        }
        ImageInputFormat::Avif => has_isobmff_brand(path, *b"avis"),
        ImageInputFormat::Heic => {
            Ok(has_isobmff_brand(path, *b"heis")? || has_isobmff_brand(path, *b"msf1")?)
        }
        ImageInputFormat::Jxl => {
            let probed = probe_video(path)?;
            Ok(probed.streams.iter().any(jxl_stream_is_animated))
        }
        _ => Ok(false),
    }
}

fn read_bounded(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>, ProbeError> {
    let mut file = File::open(path).map_err(|err| io_error(path, err))?;
    let len = file
        .metadata()
        .map_err(|err| io_error(path, err))?
        .len()
        .min(limit);
    let capacity = usize::try_from(len)
        .map_err(|_| unsupported(path, format!("{label} animation header exceeds usize")))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|_| {
        unsupported(
            path,
            format!("cannot allocate {label} animation header buffer"),
        )
    })?;
    bytes.resize(capacity, 0);
    file.seek(SeekFrom::Start(0))
        .map_err(|err| io_error(path, err))?;
    file.read_exact(&mut bytes)
        .map_err(|err| io_error(path, err))?;
    Ok(bytes)
}

fn png_frame_count(bytes: &[u8]) -> u32 {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if !bytes.starts_with(&SIGNATURE) {
        return 0;
    }
    let mut pos = SIGNATURE.len();
    while let Some(header) = bytes.get(pos..pos + 8) {
        let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let kind = [header[4], header[5], header[6], header[7]];
        if kind == *b"acTL" {
            return bytes.get(pos + 8..pos + 12).map_or(0, |raw| {
                u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]])
            });
        }
        if kind == *b"IEND" {
            break;
        }
        let Some(next) = pos.checked_add(12).and_then(|p| p.checked_add(length)) else {
            break;
        };
        pos = next;
    }
    0
}

/// Bounded, seek-based GIF structure scan. Payload bytes are skipped rather
/// than buffered, so a large first frame cannot hide a second frame behind a
/// one-megabyte snapshot of the file.
struct GifScanner<'a> {
    path: &'a Path,
    file: File,
    pos: u64,
    end: u64,
}

impl<'a> GifScanner<'a> {
    fn new(path: &'a Path) -> Result<Self, ProbeError> {
        let file = File::open(path).map_err(|err| io_error(path, err))?;
        let end = file
            .metadata()
            .map_err(|err| io_error(path, err))?
            .len()
            .min(GIF_ROUTE_SCAN_BYTES);
        Ok(Self {
            path,
            file,
            pos: 0,
            end,
        })
    }

    fn advance(&mut self, count: u64) -> Result<u64, ProbeError> {
        let next = self
            .pos
            .checked_add(count)
            .ok_or_else(|| unsupported(self.path, "GIF scan offset overflow"))?;
        if next > self.end {
            return Err(scan_budget(
                self.path,
                "GIF animation scan budget exhausted before the trailer",
            ));
        }
        self.pos = next;
        Ok(next)
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<(), ProbeError> {
        let count = u64::try_from(buf.len())
            .map_err(|_| unsupported(self.path, "GIF read length exceeds u64"))?;
        self.advance(count)?;
        self.file
            .read_exact(buf)
            .map_err(|err| io_error(self.path, err))
    }

    fn byte(&mut self) -> Result<u8, ProbeError> {
        let mut byte = [0_u8; 1];
        self.read(&mut byte)?;
        Ok(byte[0])
    }

    fn skip(&mut self, count: u64) -> Result<(), ProbeError> {
        let offset = self.advance(count)?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|err| io_error(self.path, err))?;
        Ok(())
    }

    fn skip_sub_blocks(&mut self) -> Result<(), ProbeError> {
        loop {
            let size = u64::from(self.byte()?);
            if size == 0 {
                return Ok(());
            }
            self.skip(size)?;
        }
    }
}

fn gif_frame_count(path: &Path) -> Result<u32, ProbeError> {
    let mut scan = GifScanner::new(path)?;
    let mut header = [0_u8; 13];
    scan.read(&mut header)?;
    if &header[..6] != b"GIF87a" && &header[..6] != b"GIF89a" {
        return Err(unsupported(path, "invalid GIF header"));
    }
    let global = header[10];
    if global & 0x80 != 0 {
        scan.skip(3_u64 << ((global & 0x07) + 1))?;
    }

    let mut frames = 0_u32;
    loop {
        match scan.byte()? {
            0x21 => {
                scan.byte()?; // extension label
                scan.skip_sub_blocks()?;
            }
            0x2C => {
                frames = frames.saturating_add(1);
                // Routing only needs the existence of a second frame. Stop
                // here so a large (or malformed) tail cannot turn a known
                // animation into a scan-budget error.
                if frames >= 2 {
                    return Ok(frames);
                }
                let mut descriptor = [0_u8; 9];
                scan.read(&mut descriptor)?;
                let local = descriptor[8];
                if local & 0x80 != 0 {
                    scan.skip(3_u64 << ((local & 0x07) + 1))?;
                }
                scan.byte()?; // LZW minimum code size
                scan.skip_sub_blocks()?;
            }
            0x3B => return Ok(frames),
            marker => {
                return Err(unsupported(
                    path,
                    format!("invalid GIF block marker 0x{marker:02X}"),
                ));
            }
        }
    }
}

fn webp_is_animated(bytes: &[u8]) -> bool {
    if bytes.len() < 20 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return false;
    }
    let declared = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let declared_end = u64::from(declared).saturating_add(8);
    let riff_end = usize::try_from(declared_end)
        .unwrap_or(bytes.len())
        .min(bytes.len());
    let mut pos = 12_usize;
    while pos.saturating_add(8) <= riff_end {
        let Some(header) = bytes.get(pos..pos + 8) else {
            break;
        };
        let fourcc = [header[0], header[1], header[2], header[3]];
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if fourcc == *b"VP8X" {
            if bytes.get(pos + 8).is_some_and(|flags| flags & 0x02 != 0) {
                return true;
            }
        } else if fourcc == *b"ANIM" || fourcc == *b"ANMF" {
            return true;
        }
        let Some(next) = pos
            .checked_add(8)
            .and_then(|p| p.checked_add(size))
            .and_then(|p| p.checked_add(size & 1))
        else {
            break;
        };
        if next > riff_end {
            break;
        }
        pos = next;
    }
    false
}

fn has_isobmff_brand(path: &Path, wanted: [u8; 4]) -> Result<bool, ProbeError> {
    let bytes = read_bounded(path, ISOBMFF_BRAND_SCAN_BYTES, "ISOBMFF")?;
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
        .get(brand_start..brand_start + 4)
        .is_some_and(|brand| brand == wanted.as_slice())
    {
        return Ok(true);
    }
    let mut offset = brand_start.saturating_add(8);
    while offset.saturating_add(4) <= box_end {
        if bytes
            .get(offset..offset + 4)
            .is_some_and(|brand| brand == wanted.as_slice())
        {
            return Ok(true);
        }
        offset = offset.saturating_add(4);
    }
    Ok(false)
}

fn classify_target(target: &Path, to_kind: Option<TargetKind>) -> Result<TargetDesc, ProbeError> {
    let trailing_separator = target
        .to_str()
        .is_some_and(|raw| raw.ends_with('/') || raw.ends_with('\\'));
    let existing_dir = fs::metadata(target).is_ok_and(|meta| meta.is_dir());
    if trailing_separator || existing_dir {
        return Ok(TargetDesc::Directory);
    }
    let Some(ext) = target.extension().and_then(|ext| ext.to_str()) else {
        return Ok(TargetDesc::Directory);
    };
    match (classify_extension(ext), to_kind) {
        (Some(kind), _) | (None, Some(kind)) => Ok(TargetDesc::File(kind)),
        (None, None) => Err(unsupported(
            target,
            format!(
                "unknown target extension '{ext}' (pass --to with an image, audio or video format)"
            ),
        )),
    }
}

fn classify_to(to: &str) -> Result<TargetKind, ProbeError> {
    let trimmed = to.trim().trim_start_matches('.');
    classify_extension(trimmed).ok_or_else(|| ProbeError::SmartConvertUnsupported {
        path: PathBuf::from(to),
        reason: format!(
            "unknown --to format '{to}' (expected image, audio or video/animation format)"
        ),
    })
}

fn classify_extension(ext: &str) -> Option<TargetKind> {
    let ext = ext.to_ascii_lowercase();
    if STILL_IMAGE_EXTS.contains(&ext.as_str()) {
        return Some(TargetKind::StillImage);
    }
    if let Some(format) = VideoContainerFormat::from_extension(&ext) {
        return Some(if format.is_animation() {
            TargetKind::AnimatedImage
        } else {
            TargetKind::Video
        });
    }
    AudioOutputFormat::from_extension(&ext).map(|_| TargetKind::Audio)
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::io::Write;
    use std::ops::Deref;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir {
        path: PathBuf,
    }

    impl Deref for TempDir {
        type Target = Path;

        fn deref(&self) -> &Self::Target {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            if let Err(err) = fs::remove_dir_all(&self.path) {
                eprintln!("failed to clean up temp dir {}: {err}", self.path.display());
            }
        }
    }

    fn temp_dir(label: &str) -> Result<TempDir, ProbeError> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| unsupported(Path::new(label), format!("system time error: {err}")))?
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "fastconv-route-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir(&path).map_err(|err| io_error(&path, err))?;
        Ok(TempDir { path })
    }

    fn write(path: &Path, bytes: &[u8]) -> Result<(), ProbeError> {
        let mut file = File::create(path).map_err(|err| io_error(path, err))?;
        file.write_all(bytes).map_err(|err| io_error(path, err))
    }

    fn png_bytes() -> Vec<u8> {
        vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    }

    fn ftyp(brand: [u8; 4]) -> Vec<u8> {
        let mut bytes = vec![0, 0, 0, 16, b'f', b't', b'y', b'p'];
        bytes.extend_from_slice(&brand);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes
    }

    fn apng_bytes(frames: u32) -> Vec<u8> {
        let mut bytes = png_bytes();
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&8_u32.to_be_bytes());
        chunk.extend_from_slice(b"acTL");
        chunk.extend_from_slice(&frames.to_be_bytes());
        chunk.extend_from_slice(&0_u32.to_be_bytes());
        chunk.extend_from_slice(&[0; 4]); // CRC is not inspected by the router.
        bytes.extend_from_slice(&chunk);
        bytes
    }

    fn gif_bytes(frames: usize) -> Vec<u8> {
        let mut bytes = b"GIF89a".to_vec();
        bytes.extend_from_slice(&[1, 0, 1, 0, 0, 0, 0]); // logical screen
        for _ in 0..frames {
            bytes.push(0x2C);
            bytes.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 0, 0]);
            bytes.extend_from_slice(&[2, 0]); // LZW minimum code size + block terminator
        }
        bytes.push(0x3B);
        bytes
    }

    fn webp_bytes(animated: bool) -> Vec<u8> {
        let mut bytes = b"RIFF\x14\x00\x00\x00WEBP".to_vec();
        bytes.extend_from_slice(b"VP8X");
        bytes.extend_from_slice(&10_u32.to_le_bytes());
        bytes.push(if animated { 0x02 } else { 0x00 });
        bytes.extend_from_slice(&[0; 9]);
        bytes
    }

    #[test]
    fn routes_still_image_targets() -> Result<(), ProbeError> {
        let root = temp_dir("still")?;
        let src = root.join("in.png");
        write(&src, &png_bytes())?;
        let dest = root.join("out.webp");
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&src), &dest, None)?,
            SmartConvertRoute::Image
        );
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&src), &root, None)?,
            SmartConvertRoute::Image
        );
        assert_eq!(
            resolve_smart_convert_route(&[src], &dest, Some("jpeg"))?,
            SmartConvertRoute::Image
        );
        Ok(())
    }

    #[test]
    fn rejects_still_image_to_video_or_audio() -> Result<(), ProbeError> {
        let root = temp_dir("still-invalid")?;
        let src = root.join("in.png");
        write(&src, &png_bytes())?;
        assert!(matches!(
            resolve_smart_convert_route(std::slice::from_ref(&src), &root.join("out.mp4"), None),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));
        assert!(matches!(
            resolve_smart_convert_route(&[src], &root.join("out.flac"), None),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn distinguishes_animated_from_still_images() -> Result<(), ProbeError> {
        let root = temp_dir("animated")?;
        let apng = root.join("anim.png");
        write(&apng, &apng_bytes(2))?;
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&apng), &root, None)?,
            SmartConvertRoute::Frames
        );
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&apng), &root.join("out.gif"), None)?,
            SmartConvertRoute::Video
        );
        assert_eq!(
            resolve_smart_convert_route(&[apng], &root.join("frame.jpg"), None)?,
            SmartConvertRoute::Image
        );

        let gif = root.join("anim.gif");
        write(&gif, &gif_bytes(3))?;
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&gif), &root, None)?,
            SmartConvertRoute::Frames
        );
        assert_eq!(
            resolve_smart_convert_route(&[gif], &root.join("out.mp4"), None)?,
            SmartConvertRoute::Video
        );

        let anim_webp = root.join("anim.webp");
        write(&anim_webp, &webp_bytes(true))?;
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&anim_webp), &root, None)?,
            SmartConvertRoute::Frames
        );
        assert_eq!(
            resolve_smart_convert_route(&[anim_webp], &root.join("frame.png"), Some("apng"))?,
            SmartConvertRoute::Video
        );

        let still_webp = root.join("still.webp");
        write(&still_webp, &webp_bytes(false))?;
        assert_eq!(
            resolve_smart_convert_route(&[still_webp], &root, None)?,
            SmartConvertRoute::Image
        );

        let animated_avif = root.join("anim.avif");
        write(&animated_avif, &ftyp(*b"avis"))?;
        assert_eq!(
            resolve_smart_convert_route(&[animated_avif], &root, None)?,
            SmartConvertRoute::Frames
        );
        let animated_heic = root.join("anim.heic");
        write(&animated_heic, &ftyp(*b"heis"))?;
        assert_eq!(
            resolve_smart_convert_route(&[animated_heic], &root.join("out.mkv"), None)?,
            SmartConvertRoute::Video
        );
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn classifies_isobmff_audio_video_and_still() -> Result<(), ProbeError> {
        let root = temp_dir("isobmff")?;
        let m4a = root.join("song.m4a");
        write(&m4a, &ftyp(*b"M4A "))?;
        let dest = root.join("out.wav");
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&m4a), &dest, None)?,
            SmartConvertRoute::Audio
        );
        assert_eq!(
            resolve_smart_convert_route(&[m4a], &root, None)?,
            SmartConvertRoute::Audio
        );

        let avif = root.join("still.avif");
        write(&avif, &ftyp(*b"avif"))?;
        assert_eq!(
            resolve_smart_convert_route(&[avif], &root.join("out.png"), None)?,
            SmartConvertRoute::Image
        );

        let heic = root.join("still.heic");
        write(&heic, &ftyp(*b"heic"))?;
        assert_eq!(
            resolve_smart_convert_route(&[heic], &root, None)?,
            SmartConvertRoute::Image
        );
        Ok(())
    }

    #[test]
    fn routes_multiple_images_to_stack() -> Result<(), ProbeError> {
        let root = temp_dir("stack")?;
        let first = root.join("a.png");
        let second = root.join("b.png");
        write(&first, &png_bytes())?;
        write(&second, &png_bytes())?;
        assert_eq!(
            resolve_smart_convert_route(
                &[first.clone(), second.clone()],
                &root.join("out.mp4"),
                None
            )?,
            SmartConvertRoute::Stack
        );
        assert_eq!(
            resolve_smart_convert_route(
                &[first.clone(), second.clone()],
                &root.join("out.gif"),
                None
            )?,
            SmartConvertRoute::Stack
        );
        assert!(matches!(
            resolve_smart_convert_route(&[first.clone(), second.clone()], &root, None),
            Err(ProbeError::SmartConvertAmbiguous { .. })
        ));
        assert!(matches!(
            resolve_smart_convert_route(&[first.clone(), second], &root.join("out.wav"), None),
            Err(ProbeError::SmartConvertAmbiguous { .. })
        ));
        Ok(())
    }

    #[test]
    fn routes_directory_batches_and_rejects_mixed_media() -> Result<(), ProbeError> {
        let root = temp_dir("dirs")?;
        let images = root.join("images");
        fs::create_dir_all(&images).map_err(|err| io_error(&images, err))?;
        write(&images.join("01.png"), &png_bytes())?;
        write(&images.join("02.png"), &png_bytes())?;
        fs::create_dir_all(images.join("nested")).map_err(|err| io_error(&images, err))?;
        write(&images.join(".hidden.png"), &png_bytes())?;
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&images), &root, Some("webp"))?,
            SmartConvertRoute::Image
        );
        assert_eq!(
            resolve_smart_convert_route(&[images], &root.join("out.gif"), None)?,
            SmartConvertRoute::Stack
        );

        let empty = root.join("empty");
        fs::create_dir_all(&empty).map_err(|err| io_error(&empty, err))?;
        assert!(matches!(
            resolve_smart_convert_route(&[empty], &root, None),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));

        let mixed = root.join("mixed");
        fs::create_dir_all(&mixed).map_err(|err| io_error(&mixed, err))?;
        write(&mixed.join("a.png"), &png_bytes())?;
        write(&mixed.join("b.m4a"), &ftyp(*b"M4A "))?;
        assert!(matches!(
            resolve_smart_convert_route(&[mixed], &root, None),
            Err(ProbeError::SmartConvertAmbiguous { .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_conflicting_to_and_unknown_extensions() -> Result<(), ProbeError> {
        let root = temp_dir("conflicts")?;
        let src = root.join("in.png");
        write(&src, &png_bytes())?;
        assert!(matches!(
            resolve_smart_convert_route(
                std::slice::from_ref(&src),
                &root.join("out.mp4"),
                Some("webp")
            ),
            Err(ProbeError::SmartConvertAmbiguous { .. })
        ));
        assert!(matches!(
            resolve_smart_convert_route(
                std::slice::from_ref(&src),
                &root.join("out.flac"),
                Some("png")
            ),
            Err(ProbeError::SmartConvertAmbiguous { .. })
        ));
        assert!(matches!(
            resolve_smart_convert_route(&[src], &root.join("out.psd"), None),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));
        Ok(())
    }

    #[test]
    fn every_ambiguous_error_names_all_explicit_subcommands() -> Result<(), ProbeError> {
        let root = temp_dir("diagnostics")?;
        let src = root.join("in.png");
        write(&src, &png_bytes())?;
        let errors = [
            resolve_smart_convert_route(&[], &root, None).err(),
            resolve_smart_convert_route(std::slice::from_ref(&src), &root.join("out.mp4"), None)
                .err(),
            resolve_smart_convert_route(&[src], &root.join("out.psd"), None).err(),
        ];
        for error in errors.into_iter().flatten() {
            let text = error.to_string();
            for command in ["image", "audio", "video", "remux", "frames", "stack"] {
                assert!(text.contains(command), "missing `{command}` in: {text}");
            }
        }
        assert!(crate::SMART_CONVERT_HINT.contains("remux"));
        Ok(())
    }

    #[test]
    fn ignores_stray_non_media_files_in_source_directory() -> Result<(), ProbeError> {
        let root = temp_dir("dir-stray")?;
        let images = root.join("images");
        fs::create_dir_all(&images).map_err(|err| io_error(&images, err))?;
        write(&images.join("01.png"), &png_bytes())?;
        write(&images.join("README.txt"), b"project notes")?;
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&images), &root, None)?,
            SmartConvertRoute::Image
        );

        let stray_only = root.join("stray-only");
        fs::create_dir_all(&stray_only).map_err(|err| io_error(&stray_only, err))?;
        write(&stray_only.join("README.txt"), b"project notes")?;
        assert!(matches!(
            resolve_smart_convert_route(std::slice::from_ref(&stray_only), &root, None),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));
        Ok(())
    }

    #[test]
    fn unknown_target_extension_uses_explicit_to() -> Result<(), ProbeError> {
        let root = temp_dir("to-ext")?;
        let src = root.join("in.png");
        write(&src, &png_bytes())?;
        assert!(matches!(
            resolve_smart_convert_route(std::slice::from_ref(&src), &root.join("out.custom"), None),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));
        assert_eq!(
            resolve_smart_convert_route(&[src], &root.join("out.custom"), Some("webp"))?,
            SmartConvertRoute::Image
        );
        Ok(())
    }

    #[test]
    fn video_to_still_image_diagnostic_names_the_real_target() -> Result<(), ProbeError> {
        let root = temp_dir("target-label")?;
        let source = root.join("clip.mp4");
        let target = root.join("frame.png");
        let error = match resolve_single_source(
            SourceKind::Video(VideoContainerFormat::Mp4),
            &source,
            &target,
            TargetDesc::File(TargetKind::StillImage),
            None,
        ) {
            Ok(route) => {
                return Err(unsupported(
                    &target,
                    format!("unexpected route {route} for a video to a still-image file"),
                ));
            }
            Err(error) => error,
        };
        let text = error.to_string();
        assert!(text.contains(&target.display().to_string()), "{text}");
        assert!(!text.contains("<file>"), "{text}");
        Ok(())
    }

    #[test]
    fn to_apng_overrides_png_extension_for_animation_routes() -> Result<(), ProbeError> {
        let root = temp_dir("apng-override")?;
        let source = root.join("clip.mp4");
        let target = root.join("out.png");
        assert_eq!(
            resolve_single_source(
                SourceKind::Video(VideoContainerFormat::Mp4),
                &source,
                &target,
                TargetDesc::File(TargetKind::StillImage),
                Some(TargetKind::AnimatedImage),
            )?,
            SmartConvertRoute::Video
        );
        assert!(matches!(
            resolve_single_source(
                SourceKind::Video(VideoContainerFormat::Mp4),
                &source,
                &target,
                TargetDesc::File(TargetKind::StillImage),
                None,
            ),
            Err(ProbeError::SmartConvertUnsupported { .. })
        ));

        let images = root.join("images");
        fs::create_dir(&images).map_err(|err| io_error(&images, err))?;
        write(&images.join("01.png"), &png_bytes())?;
        write(&images.join("02.png"), &png_bytes())?;
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&images), &target, Some("apng"))?,
            SmartConvertRoute::Stack
        );
        Ok(())
    }

    #[test]
    fn gif_scan_budget_exhaustion_is_diagnosed() -> Result<(), ProbeError> {
        let root = temp_dir("gif-budget")?;
        let path = root.join("large.gif");
        let mut file = File::create(&path).map_err(|err| io_error(&path, err))?;
        let mut emit = |bytes: &[u8]| file.write_all(bytes).map_err(|err| io_error(&path, err));
        emit(b"GIF89a")?;
        emit(&[1, 0, 1, 0, 0, 0, 0])?; // logical screen descriptor
        emit(&[0x2C])?; // first frame
        emit(&[0, 0, 0, 0, 1, 0, 1, 0, 0])?;
        emit(&[2])?; // LZW minimum code size
        let block = [0xFF_u8; 255];
        let blocks = GIF_ROUTE_SCAN_BYTES / 255 + 1;
        for _ in 0..blocks {
            emit(&[255])?;
            emit(&block)?;
        }
        emit(&[0])?; // terminator before a second frame beyond the budget
        emit(&[0x2C])?;
        emit(&[0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0, 0x3B])?;
        drop(file);

        assert!(matches!(
            gif_frame_count(&path),
            Err(ProbeError::SmartConvertScanBudgetExhausted { .. })
        ));
        assert!(matches!(
            resolve_smart_convert_route(std::slice::from_ref(&path), &root, None),
            Err(ProbeError::SmartConvertScanBudgetExhausted { .. })
        ));
        Ok(())
    }

    #[test]
    fn gif_second_frame_stops_the_scan_before_a_large_tail() -> Result<(), ProbeError> {
        let root = temp_dir("gif-tail")?;
        let path = root.join("two-frames.gif");
        let mut file = File::create(&path).map_err(|err| io_error(&path, err))?;
        let mut emit = |bytes: &[u8]| file.write_all(bytes).map_err(|err| io_error(&path, err));
        emit(b"GIF89a")?;
        emit(&[1, 0, 1, 0, 0, 0, 0])?;
        for _ in 0..2 {
            emit(&[0x2C])?;
            emit(&[0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0])?;
        }
        // Trailing bytes past the routing budget must not change the verdict.
        let block = [0xFF_u8; 255];
        for _ in 0..=(GIF_ROUTE_SCAN_BYTES / 255) {
            emit(&[255])?;
            emit(&block)?;
        }
        emit(&[0x3B])?;
        drop(file);

        assert_eq!(gif_frame_count(&path)?, 2);
        assert_eq!(
            resolve_smart_convert_route(std::slice::from_ref(&path), &root, None)?,
            SmartConvertRoute::Frames
        );
        Ok(())
    }

    #[test]
    fn directory_gif_budget_error_is_not_skipped() -> Result<(), ProbeError> {
        let root = temp_dir("gif-dir-budget")?;
        let dir = root.join("frames");
        fs::create_dir(&dir).map_err(|err| io_error(&dir, err))?;
        write(&dir.join("still.png"), &png_bytes())?;
        let gif = dir.join("large.gif");
        let mut file = File::create(&gif).map_err(|err| io_error(&gif, err))?;
        let mut emit = |bytes: &[u8]| file.write_all(bytes).map_err(|err| io_error(&gif, err));
        emit(b"GIF89a")?;
        emit(&[1, 0, 1, 0, 0, 0, 0])?;
        emit(&[0x2C])?;
        emit(&[0, 0, 0, 0, 1, 0, 1, 0, 0, 2])?;
        let block = [0xFF_u8; 255];
        for _ in 0..=(GIF_ROUTE_SCAN_BYTES / 255) {
            emit(&[255])?;
            emit(&block)?;
        }
        emit(&[0, 0x2C, 0x3B])?;
        drop(file);

        assert!(matches!(
            resolve_smart_convert_route(std::slice::from_ref(&dir), &root, None),
            Err(ProbeError::SmartConvertScanBudgetExhausted { .. })
        ));
        Ok(())
    }

    #[test]
    fn jxl_animation_uses_probed_frame_count_not_duration() {
        use fastconv_domain::{AnimationLoop, AnimationMeta, VideoCodec};
        use std::num::NonZeroU64;

        let stream = |kind: VideoStreamKind, frames: Option<u64>, duration: u64| {
            VideoStreamInfo::new(
                VideoCodec::Jxl,
                kind,
                Some(2),
                Some(2),
                None,
                None,
                1,
                1000,
                Some(duration),
                None,
            )
            .with_animation(
                AnimationMeta::new(AnimationLoop::Infinite, false)
                    .with_frame_count(frames.and_then(NonZeroU64::new)),
            )
        };
        let two_frames = Some(2_u64);
        // A declared one-frame animation is still an animation.
        assert!(jxl_stream_is_animated(&stream(
            VideoStreamKind::Video,
            Some(1),
            100,
        )));
        assert!(jxl_stream_is_animated(&stream(
            VideoStreamKind::Video,
            two_frames,
            50,
        )));
        assert!(!jxl_stream_is_animated(&stream(
            VideoStreamKind::Video,
            None,
            100,
        )));
        assert!(!jxl_stream_is_animated(&stream(
            VideoStreamKind::Audio,
            two_frames,
            50,
        )));
    }
}
