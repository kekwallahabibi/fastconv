use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use fastconv_domain::{ImageBatchItem, ImageDimensions, ImageInputFormat};
use fc_jpeg_dec::{ColorSpace, DecoderOptions, JpegDecoder};
#[cfg(feature = "img-jxl")]
use fc_jxl_dec::api::{
    Event, JxlColorType, JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
    JxlPixelFormat,
};
#[cfg(feature = "img-tiff")]
use fc_tiff::decoder::Decoder as TiffDecoder;
#[cfg(feature = "img-tiff")]
use fc_tiff::tags::Tag;

use crate::PipelineError;
#[cfg(feature = "img-avif-dec")]
use crate::avif::decode_avif_slice_into;
use crate::bmp::decode_bmp_slice_into;
use crate::gif::decode_gif_slice_into;
#[cfg(feature = "img-heic-dec")]
use crate::heic::decode_heic_slice_into;
#[cfg(feature = "img-ico")]
use crate::ico::decode_ico_slice_into;
use crate::pnm::decode_pnm_slice_into;
use crate::qoi::decode_qoi_slice_into;

// Compiled-out decoders still have a callable name so the format dispatch stays
// exhaustive; each returns an explicit FeatureDisabled instead of a silent
// fallback or a bogus "corrupt input" error.
#[cfg(not(feature = "img-avif-dec"))]
fn decode_avif_slice_into(
    source: &Path,
    _bytes: &[u8],
    _buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    Err(PipelineError::feature_disabled(
        source,
        "AVIF decoding",
        "img-avif-dec",
    ))
}

#[cfg(not(feature = "img-heic-dec"))]
fn decode_heic_slice_into(
    source: &Path,
    _bytes: &[u8],
    _hint: DecodeTargetHint,
    _buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    Err(PipelineError::feature_disabled(
        source,
        "HEIC decoding",
        "img-heic-dec",
    ))
}

#[cfg(not(feature = "img-ico"))]
fn decode_ico_slice_into(
    source: &Path,
    _bytes: &[u8],
    _buf: &mut Vec<u8>,
) -> Result<(u32, u32, DecodedPixelFormat, usize), PipelineError> {
    Err(PipelineError::feature_disabled(
        source,
        "ICO decoding",
        "img-ico",
    ))
}

#[cfg(not(feature = "img-tiff"))]
fn decode_tiff_slice_into(
    source: &Path,
    _expected: ImageDimensions,
    _bytes: &[u8],
    _input_file_bytes: u64,
    _buf: &mut Vec<u8>,
    _hint: DecodeTargetHint,
) -> Result<DecodedFrameMeta, PipelineError> {
    Err(PipelineError::feature_disabled(
        source,
        "TIFF decoding",
        "img-tiff",
    ))
}

#[cfg(not(feature = "img-jxl"))]
fn decode_jxl_slice_into(
    source: &Path,
    _expected: ImageDimensions,
    _bytes: &[u8],
    _input_file_bytes: u64,
    _buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    Err(PipelineError::feature_disabled(
        source,
        "JPEG XL decoding",
        "img-jxl",
    ))
}

// 512 MiB decoded RGBA8, matching the probe budget for hostile headers.
#[cfg(feature = "img-tiff")]
const MAX_TIFF_DECODED_BYTES: usize = fc_tiff::MAX_DECODED_BYTES;
// Hostile metadata may claim an arbitrarily large file length; reserve at most
// this much up front and let `read_to_end` grow the buffer for anything larger.
const MAX_FILE_RESERVE_BYTES: usize = 512 * 1024 * 1024;
// Hard cap on the raw source image read shared by the batch and file-descriptor
// paths. `take(MAX + 1)` bounds growth before `read_to_end`; anything larger is
// rejected explicitly instead of being streamed into an unbounded `Vec`.
const MAX_FD_IMAGE_BYTES: usize = 512 * 1024 * 1024;

/// Decoded 8-bit pixel format supported across CPU and GPU image pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedPixelFormat {
    L8,
    La8,
    Rgb8,
    Rgba8,
}

/// Preferred pixel layout hint requested by an encoder backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeTargetHint {
    /// Keep native luma/RGB/alpha channels without unnecessary expansion.
    Native,
    /// Prefer direct 4-channel RGBA8 output when the decoder natively supports it (e.g. JPEG -> NVENC).
    #[cfg(feature = "nvenc")]
    OpaqueRgba8,
}

/// Only NVENC inspects native alpha before 8-bit scaling.
#[cfg(feature = "img-tiff")]
const fn needs_native_alpha_scan(hint: DecodeTargetHint) -> bool {
    #[cfg(feature = "nvenc")]
    {
        matches!(hint, DecodeTargetHint::OpaqueRgba8)
    }
    #[cfg(not(feature = "nvenc"))]
    {
        let _ = hint;
        false
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DecodedFrameMeta {
    pub width: u32,
    pub height: u32,
    pub format: DecodedPixelFormat,
    pub byte_len: usize,
    pub input_file_bytes: u64,
    // Only the NVENC path needs to inspect native alpha before 8-bit scaling.
    #[cfg_attr(not(feature = "nvenc"), allow(dead_code))]
    pub has_non_opaque_native_alpha: bool,
}

pub(crate) fn precreate_target_directories(items: &[ImageBatchItem]) -> Result<(), PipelineError> {
    let mut parents = BTreeSet::new();
    for item in items {
        if let Some(parent) = item.target().parent()
            && !parent.as_os_str().is_empty()
        {
            parents.insert(parent);
        }
    }
    for dir in parents {
        fs::create_dir_all(dir).map_err(|source| PipelineError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
    }
    Ok(())
}

/// Reads and decodes a validated still-image item into `pixel_buf`, reusing `file_bytes`.
pub(crate) fn decode_image_into(
    item: &ImageBatchItem,
    hint: DecodeTargetHint,
    file_bytes: &mut Vec<u8>,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    decode_source_image_into(
        item.source(),
        item.input_format(),
        item.dimensions(),
        hint,
        file_bytes,
        pixel_buf,
    )
}

/// Reads and decodes one still image source into caller-owned scratch buffers.
///
/// Shared by the batch decoder and the frame-sequence pipeline: the latter
/// decodes one source at a time, reuses both buffers and re-verifies the
/// decoded dimensions against the plan's uniform geometry.
#[allow(clippy::too_many_lines)] // One explicit decoding arm per validated input container.
pub(crate) fn decode_source_image_into(
    source: &Path,
    input_format: ImageInputFormat,
    expected: ImageDimensions,
    hint: DecodeTargetHint,
    file_bytes: &mut Vec<u8>,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    let mut file = File::open(source).map_err(|err| PipelineError::Io {
        path: source.to_path_buf(),
        source: err,
    })?;
    decode_source_image_from_file(
        &mut file,
        source,
        input_format,
        expected,
        hint,
        file_bytes,
        pixel_buf,
    )
}

/// Default read granularity for WebP input growth (small fixed stack buffer;
/// never a heap allocation alongside the input Vec).
const WEBP_INPUT_READ_STEP: usize = 8 * 1024;
/// Above this capacity the WebP input grows by fixed steps instead of doubling.
const WEBP_INPUT_GROWTH_CAP: usize = 1024 * 1024;
/// Effective WebP source-size ceiling: the shared decode allowance minus the
/// 8 KiB stack scratch used by the bounded reader. Still-image and FD callers
/// can rely on this ceiling; files beyond it are rejected with a read error.
const MAX_WEBP_IMAGE_BYTES: usize = {
    let cap = if MAX_FD_IMAGE_BYTES < fc_webp::DEFAULT_MEMORY_LIMIT {
        MAX_FD_IMAGE_BYTES
    } else {
        fc_webp::DEFAULT_MEMORY_LIMIT
    };
    cap.saturating_sub(WEBP_INPUT_READ_STEP)
};

/// One `Read::read` that retries `Interrupted` (as `read_to_end` does) without
/// touching the caller's buffer contents or counters.
fn read_retry_interrupted(file: &mut File, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match file.read(buf) {
            Ok(n) => return Ok(n),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

/// One bounded-growth pass over `file` into `out`, capped at `input_limit`
/// bytes with `soft_hint` as the terminal growth hint.
fn read_webp_pass(
    file: &mut File,
    out: &mut Vec<u8>,
    input_limit: usize,
    soft_hint: usize,
    source: &Path,
) -> Result<(), PipelineError> {
    let mut scratch = [0_u8; WEBP_INPUT_READ_STEP];
    let scratch_bytes = std::mem::size_of_val(&scratch);
    loop {
        let remaining = input_limit.saturating_sub(out.len());
        if remaining == 0 {
            let mut extra = [0_u8; 1];
            let read =
                read_retry_interrupted(file, &mut extra).map_err(|err| PipelineError::Io {
                    path: source.to_path_buf(),
                    source: err,
                })?;
            if read > 0 {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!(
                        "source WebP image exceeds the {input_limit}-byte read ceiling"
                    ),
                });
            }
            break;
        }
        let want = remaining.min(scratch.len());
        let read = read_retry_interrupted(file, &mut scratch[..want]).map_err(|err| {
            PipelineError::Io {
                path: source.to_path_buf(),
                source: err,
            }
        })?;
        if read == 0 {
            break;
        }
        let new_len = out
            .len()
            .checked_add(read)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: "input image size overflow".to_owned(),
            })?;
        if new_len > out.capacity() {
            // R-MEM-02 growth: double below 1 MiB, then fixed 1 MiB steps.
            let grown = if out.capacity() < 64 * 1024 {
                64 * 1024
            } else if out.capacity() < WEBP_INPUT_GROWTH_CAP {
                out.capacity().saturating_mul(2)
            } else {
                out.capacity().saturating_add(WEBP_INPUT_GROWTH_CAP)
            };
            // Use the metadata size as a terminal growth hint for stable
            // files (avoiding up to 1 MiB of growth slack) while still
            // allowing growth past stale metadata.
            let target = if new_len <= soft_hint {
                new_len.max(grown.min(soft_hint))
            } else {
                new_len.max(grown)
            }
            .min(input_limit);
            if target
                .checked_add(scratch_bytes)
                .is_none_or(|peak| peak > fc_webp::DEFAULT_MEMORY_LIMIT)
            {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: "input image capacity exceeds the memory limit".to_owned(),
                });
            }
            out.try_reserve_exact(target - out.len())
                .map_err(|_| PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: "input image buffer allocation failed".to_owned(),
                })?;
            if out.capacity() > input_limit
                || out
                    .capacity()
                    .checked_add(scratch_bytes)
                    .is_none_or(|peak| peak > fc_webp::DEFAULT_MEMORY_LIMIT)
            {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!("input image buffer capacity exceeds {input_limit} bytes"),
                });
            }
        }
        out.extend_from_slice(&scratch[..read]);
    }
    Ok(())
}

/// Read a WebP input while keeping the `Vec`'s capacity bounded by the bytes
/// actually stored: capacity grows in bounded steps up to `max_bytes` and any
/// further input byte is reported as a decode failure instead of triggering
/// an unbounded `read_to_end` doubling.
///
/// When the first pass used an inaccurate hint (zero or stale metadata), its
/// 1 MiB growth steps can leave unused capacity that would make downstream
/// admission reject an input whose length plus output fits. That slack is
/// eliminated here, before any output buffer exists: if the source still
/// matches the fingerprint `(len, mtime)` captured before the first pass,
/// the slacked buffer is dropped and re-read with the exact length as the
/// terminal hint. A changed fingerprint keeps the first-pass bytes (and a
/// failed seek likewise), so the re-read can never silently substitute
/// different source bytes for the captured ones; a fingerprint or
/// length change detected after the second pass is a decode failure,
/// and I/O errors propagate as `Io`.
fn read_webp_input_bounded(
    file: &mut File,
    out: &mut Vec<u8>,
    max_bytes: usize,
    file_len_hint: usize,
    source: &Path,
) -> Result<(), PipelineError> {
    let input_limit = max_bytes.min(
        fc_webp::DEFAULT_MEMORY_LIMIT
            .checked_sub(WEBP_INPUT_READ_STEP)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: "input image capacity overflow".to_owned(),
            })?,
    );
    let soft_hint = if file_len_hint > 0 {
        file_len_hint.min(input_limit)
    } else {
        input_limit
    };
    let start_pos = file.stream_position().ok();
    let fingerprint = file.metadata().map(|m| (m.len(), m.modified().ok())).ok();
    read_webp_pass(file, out, input_limit, soft_hint, source)?;
    if out.capacity() > out.len()
        && let (Some(start), Some(fp)) = (start_pos, fingerprint)
    {
        let unchanged = file
            .metadata()
            .map(|m| (m.len(), m.modified().ok()))
            .is_ok_and(|now| now == fp);
        if unchanged && file.seek(SeekFrom::Start(start)).is_ok() {
            let exact_len = out.len();
            *out = Vec::new();
            out.try_reserve_exact(exact_len)
                .map_err(|_| PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: "input image buffer allocation failed".to_owned(),
                })?;
            read_webp_pass(file, out, input_limit, exact_len, source)?;
            if out.len() != exact_len {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: "source WebP image changed size during re-read".to_owned(),
                });
            }
            let unchanged_after = file
                .metadata()
                .map(|m| (m.len(), m.modified().ok()))
                .is_ok_and(|now| now == fp);
            if !unchanged_after {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: "source WebP image changed during re-read".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Same bounded decode as [`decode_source_image_into`], reading from an
/// already-opened handle. `source` is only a diagnostic label; the caller owns
/// the file and is responsible for rewinding it before this call.
#[allow(clippy::too_many_lines)] // One explicit decoding arm per validated input container.
pub(crate) fn decode_source_image_from_file(
    file: &mut File,
    source: &Path,
    input_format: ImageInputFormat,
    expected: ImageDimensions,
    hint: DecodeTargetHint,
    file_bytes: &mut Vec<u8>,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    file_bytes.clear();
    // Reusing the worker's buffer avoids reallocating each image, but `read_to_end`
    // still grows it in small steps on the first image. One bounded reservation
    // from the file metadata removes those copies for every subsequent frame.
    let file_len = usize::try_from(
        file.metadata()
            .map_err(|err| PipelineError::Io {
                path: source.to_path_buf(),
                source: err,
            })?
            .len(),
    )
    .unwrap_or(0);
    let reserve_hint = file_len.min(MAX_FILE_RESERVE_BYTES).saturating_add(1);
    let read_limit = u64::try_from(MAX_FD_IMAGE_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    if input_format == ImageInputFormat::Webp {
        // Release both retained buffers before reading: bounded WebP input
        // growth must not coexist with previous output capacity. The hard
        // ceiling is independent of the metadata snapshot, so a file growing
        // between metadata lookup and read is not cut off at the stale size.
        *pixel_buf = Vec::new();
        *file_bytes = Vec::new();
        read_webp_input_bounded(file, file_bytes, MAX_WEBP_IMAGE_BYTES, file_len, source)?;
    } else {
        if file_bytes.capacity() < reserve_hint {
            file_bytes
                .try_reserve(reserve_hint - file_bytes.len())
                .map_err(|_| PipelineError::Io {
                    path: source.to_path_buf(),
                    source: io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        format!("cannot reserve {reserve_hint} bytes for input image"),
                    ),
                })?;
        }
        file.take(read_limit)
            .read_to_end(file_bytes)
            .map_err(|err| PipelineError::Io {
                path: source.to_path_buf(),
                source: err,
            })?;
    }
    if file_bytes.len() > MAX_FD_IMAGE_BYTES {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!(
                "source image exceeds the {MAX_FD_IMAGE_BYTES}-byte read cap (got {} bytes)",
                file_bytes.len()
            ),
        });
    }
    let input_file_bytes = u64::try_from(file_bytes.len()).unwrap_or(u64::MAX);

    match input_format {
        ImageInputFormat::Png => decode_png_slice_into(
            source,
            expected,
            file_bytes.as_slice(),
            input_file_bytes,
            pixel_buf,
        ),
        ImageInputFormat::Jpeg => decode_jpeg_slice_into(
            source,
            expected,
            hint,
            file_bytes.as_slice(),
            input_file_bytes,
            pixel_buf,
        ),
        ImageInputFormat::Webp => {
            let result = decode_webp_slice_into(
                source,
                expected,
                file_bytes.as_slice(),
                file_bytes.capacity(),
                input_file_bytes,
                pixel_buf,
            );
            match result {
                Ok(meta) => Ok(meta),
                Err(first_err)
                    if file_bytes.capacity() > file_bytes.len()
                        && matches!(
                            &first_err,
                            PipelineError::DecodeFailed { reason, .. }
                                if reason.contains("memory limit")
                                    || reason.contains("working set")
                                    || reason.contains("allocation failed")
                        ) =>
                {
                    // Retained input capacity from an earlier, larger file can
                    // be the difference between fitting and not fitting.
                    // Before allocating the compacted copy, verify that
                    // admission with the compacted input can succeed and that
                    // the old input, the copy and the retained output all fit
                    // at the same time.
                    let old_input_cap = file_bytes.capacity();
                    let compacted_len = file_bytes.len();
                    let mut output_cap = pixel_buf.capacity();
                    let mut copy_peak = old_input_cap
                        .checked_add(compacted_len)
                        .and_then(|n| n.checked_add(output_cap));
                    if copy_peak.is_none_or(|peak| peak > fc_webp::DEFAULT_MEMORY_LIMIT)
                        && output_cap > 0
                    {
                        // The output buffer is not needed during input
                        // compaction; release it and recompute the peak
                        // before rejecting.
                        let without_output = old_input_cap.checked_add(compacted_len);
                        if without_output.is_some_and(|peak| peak <= fc_webp::DEFAULT_MEMORY_LIMIT)
                        {
                            *pixel_buf = Vec::new();
                            output_cap = 0;
                            copy_peak = without_output;
                        }
                    }
                    if copy_peak.is_none_or(|peak| peak > fc_webp::DEFAULT_MEMORY_LIMIT) {
                        return Err(first_err);
                    }
                    // Check the preview index against the caller buffers that
                    // are live right now (old input + retained output).
                    let preview_budget = fc_webp::DEFAULT_MEMORY_LIMIT
                        .saturating_sub(old_input_cap.saturating_add(output_cap));
                    let compacted_fits = {
                        let Ok(mut preview) = fc_webp::WebPDecoder::new_with_metadata_budget(
                            file_bytes.as_slice(),
                            preview_budget,
                        ) else {
                            return Err(first_err);
                        };
                        if preview.is_animated() {
                            false
                        } else if let Some(required) = preview.output_buffer_size() {
                            match webp_remaining_budget(
                                source,
                                compacted_len,
                                required,
                                fc_webp::DEFAULT_MEMORY_LIMIT,
                            ) {
                                Ok(remaining) => {
                                    preview.set_memory_limit(remaining);
                                    preview.check_memory_limit().is_ok()
                                }
                                Err(_) => false,
                            }
                        } else {
                            false
                        }
                    };
                    if !compacted_fits {
                        return Err(first_err);
                    }
                    // Keep the default memory limit here: this path runs in the
                    // real pipeline, while tests exercise smaller limits through
                    // `decode_webp_slice_with_limit`.
                    let mut compacted = Vec::new();
                    compacted
                        .try_reserve_exact(compacted_len)
                        .map_err(|_| PipelineError::Io {
                            path: source.to_path_buf(),
                            source: io::Error::new(
                                io::ErrorKind::OutOfMemory,
                                format!("cannot compact {compacted_len}-byte input image buffer"),
                            ),
                        })?;
                    let actual_peak = old_input_cap
                        .checked_add(compacted.capacity())
                        .and_then(|n| n.checked_add(output_cap));
                    if actual_peak.is_none_or(|peak| peak > fc_webp::DEFAULT_MEMORY_LIMIT) {
                        return Err(first_err);
                    }
                    compacted.extend_from_slice(file_bytes);
                    *file_bytes = compacted;
                    decode_webp_slice_into(
                        source,
                        expected,
                        file_bytes.as_slice(),
                        file_bytes.capacity(),
                        input_file_bytes,
                        pixel_buf,
                    )
                }
                Err(err) => Err(err),
            }
        }
        ImageInputFormat::Bmp => {
            let (width, height, format, byte_len) =
                decode_bmp_slice_into(source, file_bytes.as_slice(), hint, pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                has_non_opaque_native_alpha: false,
            })
        }
        ImageInputFormat::Qoi => {
            let (width, height, format, byte_len) =
                decode_qoi_slice_into(source, file_bytes.as_slice(), hint, pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                has_non_opaque_native_alpha: false,
            })
        }
        ImageInputFormat::Tiff => decode_tiff_slice_into(
            source,
            expected,
            file_bytes.as_slice(),
            input_file_bytes,
            pixel_buf,
            hint,
        ),
        ImageInputFormat::Jxl => decode_jxl_slice_into(
            source,
            expected,
            file_bytes.as_slice(),
            input_file_bytes,
            pixel_buf,
        ),
        ImageInputFormat::Avif => {
            let (width, height, format, byte_len) =
                decode_avif_slice_into(source, file_bytes.as_slice(), pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                has_non_opaque_native_alpha: false,
            })
        }
        ImageInputFormat::Heic => {
            let (width, height, format, byte_len) =
                decode_heic_slice_into(source, file_bytes.as_slice(), hint, pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                // HEIC alpha is rejected up-front for opaque-only GPU targets.
                has_non_opaque_native_alpha: false,
            })
        }
        ImageInputFormat::Gif => {
            let (width, height, format, byte_len) =
                decode_gif_slice_into(source, file_bytes.as_slice(), pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                has_non_opaque_native_alpha: false,
            })
        }
        ImageInputFormat::Ico => {
            let (width, height, format, byte_len) =
                decode_ico_slice_into(source, file_bytes.as_slice(), pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                has_non_opaque_native_alpha: false,
            })
        }
        ImageInputFormat::Pnm => {
            let (width, height, format, byte_len) =
                decode_pnm_slice_into(source, file_bytes.as_slice(), pixel_buf)?;
            verify_decoded_dimensions(source, expected, width, height)?;
            Ok(DecodedFrameMeta {
                width,
                height,
                format,
                byte_len,
                input_file_bytes,
                has_non_opaque_native_alpha: false,
            })
        }
    }
}

fn webp_remaining_budget(
    source: &Path,
    input_capacity: usize,
    output_capacity: usize,
    memory_limit: usize,
) -> Result<usize, PipelineError> {
    let reserved =
        input_capacity
            .checked_add(output_capacity)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: "decoded WebP working set size overflow".to_owned(),
            })?;
    memory_limit
        .checked_sub(reserved)
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!(
                "WebP decode working set ({reserved} bytes) exceeds the {memory_limit}-byte memory limit"
            ),
        })
}

fn decode_webp_slice_into(
    source: &Path,
    expected: ImageDimensions,
    file_bytes: &[u8],
    file_capacity: usize,
    input_file_bytes: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    decode_webp_slice_with_limit(
        source,
        expected,
        file_bytes,
        file_capacity,
        input_file_bytes,
        pixel_buf,
        fc_webp::DEFAULT_MEMORY_LIMIT,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "admission, surplus-buffer release, fallible output preparation and decode retry share one bounded WebP path"
)]
fn decode_webp_slice_with_limit(
    source: &Path,
    expected: ImageDimensions,
    file_bytes: &[u8],
    file_capacity: usize,
    input_file_bytes: u64,
    pixel_buf: &mut Vec<u8>,
    memory_limit: usize,
) -> Result<DecodedFrameMeta, PipelineError> {
    // The decoder checks its own memory limit before decoding; this outer
    // path must also check before resizing `pixel_buf`. Restrict constructor
    // metadata to the allowance left after the live input and output buffers.
    let retained_input = file_capacity.max(file_bytes.len());
    let metadata_budget =
        memory_limit.saturating_sub(retained_input.saturating_add(pixel_buf.capacity()));
    let mut decoder = fc_webp::WebPDecoder::new_with_metadata_budget(file_bytes, metadata_budget)
        .map_err(|err| PipelineError::DecodeFailed {
        path: source.to_path_buf(),
        reason: err.to_string(),
    })?;
    if decoder.is_animated() {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "animated WebP is not supported by the still-image pipeline".to_owned(),
        });
    }

    let (width, height) = decoder.dimensions();
    verify_decoded_dimensions(source, expected, width, height)?;

    let required_len = decoder
        .output_buffer_size()
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "decoded WebP buffer size exceeds addressable memory".to_owned(),
        })?;
    // The compressed input and the caller's packed output coexist with the
    // decoder's internal working buffers. Charge both before sizing the
    // reusable buffer and pass only the remainder to the decoder.
    let retained_input = file_capacity.max(file_bytes.len());
    let admit = |decoder: &mut fc_webp::WebPDecoder<'_>,
                 output_capacity: usize|
     -> Result<(), PipelineError> {
        let remaining =
            webp_remaining_budget(source, retained_input, output_capacity, memory_limit)?;
        decoder.set_memory_limit(remaining);
        decoder
            .check_memory_limit()
            .map_err(|err| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: err.to_string(),
            })
    };
    let prepare_output = |decoder: &mut fc_webp::WebPDecoder<'_>,
                          pixel_buf: &mut Vec<u8>|
     -> Result<(), PipelineError> {
        let mut admitted_capacity = pixel_buf.capacity().max(required_len);
        if let Err(first_err) = admit(decoder, admitted_capacity) {
            if pixel_buf.capacity() > required_len {
                // Surplus capacity retained from an earlier, larger
                // image must not make a smaller image fail admission:
                // release it and retry with exactly the required size.
                *pixel_buf = Vec::new();
                admitted_capacity = required_len;
                admit(decoder, admitted_capacity)?;
            } else {
                return Err(first_err);
            }
        }
        if pixel_buf.len() < required_len {
            pixel_buf
                .try_reserve_exact(required_len - pixel_buf.len())
                .map_err(|_| PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: "decoded WebP buffer allocation failed".to_owned(),
                })?;
            let actual_capacity = pixel_buf.capacity();
            if actual_capacity > admitted_capacity {
                admit(decoder, actual_capacity)?;
            }
            pixel_buf.resize(required_len, 0);
        }
        Ok(())
    };
    prepare_output(&mut decoder, pixel_buf)?;
    let mut decode_result = {
        let dst = pixel_buf
            .get_mut(..required_len)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: "decoded WebP buffer slice out of bounds".to_owned(),
            })?;
        decoder.read_image(dst)
    };
    if matches!(&decode_result, Err(fc_webp::DecodeError::LimitExceeded(_)))
        && pixel_buf.capacity() > required_len
    {
        // A later budget check (VP8L tables/transforms/alpha) can fail even
        // after preflight; release surplus output capacity and retry once.
        *pixel_buf = Vec::new();
        prepare_output(&mut decoder, pixel_buf)?;
        let dst = pixel_buf
            .get_mut(..required_len)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: "decoded WebP buffer slice out of bounds".to_owned(),
            })?;
        decode_result = decoder.read_image(dst);
    }
    decode_result.map_err(|err| PipelineError::DecodeFailed {
        path: source.to_path_buf(),
        reason: err.to_string(),
    })?;

    let format = if decoder.has_alpha() {
        DecodedPixelFormat::Rgba8
    } else {
        DecodedPixelFormat::Rgb8
    };

    Ok(DecodedFrameMeta {
        width,
        height,
        format,
        byte_len: required_len,
        input_file_bytes,
        has_non_opaque_native_alpha: false,
    })
}

fn verify_decoded_dimensions(
    source: &Path,
    expected: ImageDimensions,
    width: u32,
    height: u32,
) -> Result<(), PipelineError> {
    if width != expected.width().get() || height != expected.height().get() {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!("decoded dimensions {width}x{height} do not match probed {expected}"),
        });
    }
    Ok(())
}

fn decode_png_slice_into(
    source: &Path,
    expected: ImageDimensions,
    file_bytes: &[u8],
    input_file_bytes: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    let mut decoder = fc_png::Decoder::new(io::Cursor::new(file_bytes));
    decoder
        .set_transformations(fc_png::Transformations::EXPAND | fc_png::Transformations::STRIP_16);
    decoder.set_ignore_text_chunk(true);
    // Colour management is uniform across decoders: never spend time parsing an
    // embedded ICC profile whose bytes we discard anyway.
    decoder.set_ignore_iccp_chunk(true);

    let mut reader = decoder
        .read_info()
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: err.to_string(),
        })?;

    if reader.info().animation_control().is_some() {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "animated APNG is not supported by the still-image pipeline".to_owned(),
        });
    }

    // Re-verify the header geometry before sizing the decoded buffer: a file
    // swapped after planning can declare dimensions far larger than the plan
    // and make `resize` allocate before the post-decode check can reject it.
    {
        let info = reader.info();
        verify_decoded_dimensions(source, expected, info.width, info.height)?;
    }
    let required_len = reader
        .output_buffer_size()
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "decoded PNG buffer size exceeds addressable memory".to_owned(),
        })?;
    if pixel_buf.len() < required_len {
        pixel_buf.resize(required_len, 0);
    }

    let frame = reader
        .next_frame(pixel_buf)
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: err.to_string(),
        })?;

    verify_decoded_dimensions(source, expected, frame.width, frame.height)?;

    let format = match (frame.color_type, frame.bit_depth) {
        (fc_png::ColorType::Grayscale, fc_png::BitDepth::Eight) => DecodedPixelFormat::L8,
        (fc_png::ColorType::GrayscaleAlpha, fc_png::BitDepth::Eight) => DecodedPixelFormat::La8,
        (fc_png::ColorType::Rgb, fc_png::BitDepth::Eight) => DecodedPixelFormat::Rgb8,
        (fc_png::ColorType::Rgba, fc_png::BitDepth::Eight) => DecodedPixelFormat::Rgba8,
        (color, depth) => {
            return Err(PipelineError::UnsupportedPixelFormat {
                path: source.to_path_buf(),
                format: format!("{color:?} {depth:?}"),
            });
        }
    };

    let byte_len = frame.buffer_size();
    if byte_len > pixel_buf.len() {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "decoded PNG frame exceeded allocated pixel buffer".to_owned(),
        });
    }

    Ok(DecodedFrameMeta {
        width: frame.width,
        height: frame.height,
        format,
        byte_len,
        input_file_bytes,
        has_non_opaque_native_alpha: false,
    })
}

fn decode_jpeg_slice_into(
    source: &Path,
    expected: ImageDimensions,
    hint: DecodeTargetHint,
    file_bytes: &[u8],
    input_file_bytes: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    let initial_cs = match hint {
        DecodeTargetHint::Native => ColorSpace::RGB,
        #[cfg(feature = "nvenc")]
        DecodeTargetHint::OpaqueRgba8 => ColorSpace::RGBA,
    };

    let mut decoder = JpegDecoder::new_with_options(
        file_bytes,
        DecoderOptions::default().jpeg_set_out_colorspace(initial_cs),
    );
    decoder
        .decode_headers()
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: err.to_string(),
        })?;

    let info = decoder.info().ok_or_else(|| PipelineError::DecodeFailed {
        path: source.to_path_buf(),
        reason: "missing JPEG SOF header metadata".to_owned(),
    })?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    verify_decoded_dimensions(source, expected, width, height)?;

    let (final_cs, format) = match (hint, decoder.input_colorspace()) {
        (DecodeTargetHint::Native, Some(ColorSpace::Luma)) => {
            (ColorSpace::Luma, DecodedPixelFormat::L8)
        }
        (
            DecodeTargetHint::Native,
            Some(ColorSpace::YCbCr | ColorSpace::RGB | ColorSpace::CMYK | ColorSpace::YCCK),
        ) => (ColorSpace::RGB, DecodedPixelFormat::Rgb8),
        // Route RGB/CMYK/YCCK via RGB so the caller expands to RGBA8 cleanly.
        #[cfg(feature = "nvenc")]
        (
            DecodeTargetHint::OpaqueRgba8,
            Some(ColorSpace::RGB | ColorSpace::CMYK | ColorSpace::YCCK),
        ) => (ColorSpace::RGB, DecodedPixelFormat::Rgb8),
        #[cfg(feature = "nvenc")]
        (DecodeTargetHint::OpaqueRgba8, Some(ColorSpace::Luma | ColorSpace::YCbCr)) => {
            (ColorSpace::RGBA, DecodedPixelFormat::Rgba8)
        }
        (_, other) => {
            return Err(PipelineError::UnsupportedPixelFormat {
                path: source.to_path_buf(),
                format: format!("JPEG color space {other:?}"),
            });
        }
    };

    if final_cs != initial_cs {
        // Re-create so `output_buffer_size` matches `final_cs`.
        decoder = JpegDecoder::new_with_options(
            file_bytes,
            DecoderOptions::default().jpeg_set_out_colorspace(final_cs),
        );
        decoder
            .decode_headers()
            .map_err(|err| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: err.to_string(),
            })?;
    }

    let required_len = decoder
        .output_buffer_size()
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "decoded JPEG buffer size exceeds addressable memory".to_owned(),
        })?;
    if pixel_buf.len() < required_len {
        pixel_buf.resize(required_len, 0);
    }

    let dst = pixel_buf
        .get_mut(..required_len)
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "decoded JPEG buffer slice out of bounds".to_owned(),
        })?;
    decoder
        .decode_into(dst)
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: err.to_string(),
        })?;

    Ok(DecodedFrameMeta {
        width,
        height,
        format,
        byte_len: required_len,
        input_file_bytes,
        has_non_opaque_native_alpha: false,
    })
}

#[cfg(feature = "img-tiff")]
fn unpremultiply_native_u16(samples: &mut [u16], color_samples: usize, max_sample: u32) {
    let stride = color_samples + 1;
    for pixel in samples.chunks_exact_mut(stride) {
        let alpha = u32::from(pixel[color_samples]);
        if alpha == 0 {
            for sample in &mut pixel[..color_samples] {
                *sample = 0;
            }
        } else {
            for sample in &mut pixel[..color_samples] {
                *sample = u32::from(*sample)
                    .checked_mul(max_sample)
                    .and_then(|value| value.checked_div(alpha))
                    .map_or(0, |value| {
                        u16::try_from(value.min(max_sample)).unwrap_or(u16::MAX)
                    });
            }
        }
    }
}

#[cfg(feature = "img-tiff")]
fn unpremultiply_native_u8(samples: &mut [u8], color_samples: usize) {
    let stride = color_samples + 1;
    for pixel in samples.chunks_exact_mut(stride) {
        let alpha = u32::from(pixel[color_samples]);
        if alpha == 0 {
            for sample in &mut pixel[..color_samples] {
                *sample = 0;
            }
        } else {
            for sample in &mut pixel[..color_samples] {
                *sample = u32::from(*sample)
                    .checked_mul(255)
                    .and_then(|value| value.checked_div(alpha))
                    .map_or(0, |value| u8::try_from(value.min(255)).unwrap_or(u8::MAX));
            }
        }
    }
}

#[allow(clippy::too_many_lines)] // TIFF decoding validates headers and converts all supported sample widths in one cohesive path.
#[cfg(feature = "img-tiff")]
fn decode_tiff_slice_into(
    source: &Path,
    expected: ImageDimensions,
    file_bytes: &[u8],
    input_file_bytes: u64,
    pixel_buf: &mut Vec<u8>,
    hint: DecodeTargetHint,
) -> Result<DecodedFrameMeta, PipelineError> {
    let mut decoder = TiffDecoder::new(io::Cursor::new(file_bytes)).map_err(|err| {
        PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!("invalid TIFF stream: {err}"),
        }
    })?;

    let (width, height) = decoder
        .dimensions()
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!("invalid TIFF dimensions: {err}"),
        })?;
    verify_decoded_dimensions(source, expected, width, height)?;

    let color = decoder
        .colortype()
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!("invalid TIFF color type: {err}"),
        })?;

    let (channels, format, bits) = match color {
        fc_tiff::ColorType::Gray(bits) => (1_usize, DecodedPixelFormat::L8, bits),
        fc_tiff::ColorType::GrayA(bits) => (2_usize, DecodedPixelFormat::La8, bits),
        fc_tiff::ColorType::RGB(bits) => (3_usize, DecodedPixelFormat::Rgb8, bits),
        fc_tiff::ColorType::RGBA(bits) => (4_usize, DecodedPixelFormat::Rgba8, bits),
        other => {
            return Err(PipelineError::UnsupportedPixelFormat {
                path: source.to_path_buf(),
                format: format!("TIFF color type {other:?}"),
            });
        }
    };
    if bits == 0 || bits > 16 {
        return Err(PipelineError::UnsupportedPixelFormat {
            path: source.to_path_buf(),
            format: format!("TIFF sample depth {bits}"),
        });
    }
    if bits < 8 && format != DecodedPixelFormat::L8 {
        return Err(PipelineError::UnsupportedPixelFormat {
            path: source.to_path_buf(),
            format: format!("sub-byte TIFF samples with {channels} channels"),
        });
    }

    let expected_len = usize::try_from(width)
        .ok()
        .and_then(|w| {
            usize::try_from(height)
                .ok()
                .and_then(|h| w.checked_mul(h).and_then(|p| p.checked_mul(channels)))
        })
        .ok_or_else(|| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "TIFF dimensions overflow decoded buffer size".to_owned(),
        })?;
    if expected_len > MAX_TIFF_DECODED_BYTES {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!(
                "TIFF decoded output ({expected_len} bytes) exceeds the {MAX_TIFF_DECODED_BYTES}-byte budget"
            ),
        });
    }
    let layout = decoder
        .image_buffer_layout()
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!("invalid TIFF buffer layout: {err}"),
        })?;
    if layout.complete_len > MAX_TIFF_DECODED_BYTES {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!(
                "TIFF decoder buffer ({} bytes) exceeds the {MAX_TIFF_DECODED_BYTES}-byte budget",
                layout.complete_len
            ),
        });
    }
    if pixel_buf.len() < expected_len {
        pixel_buf.resize(expected_len, 0);
    }

    let alpha_associated = matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
        && decoder
            .find_tag_unsigned_vec::<u16>(Tag::ExtraSamples)
            .map_err(|err| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: format!("invalid TIFF ExtraSamples tag: {err}"),
            })?
            .and_then(|values| values.first().copied())
            == Some(1);

    let width_usize = usize::try_from(width).map_err(|_| PipelineError::DecodeFailed {
        path: source.to_path_buf(),
        reason: "TIFF width exceeds addressable memory".to_owned(),
    })?;
    let height_usize = usize::try_from(height).map_err(|_| PipelineError::DecodeFailed {
        path: source.to_path_buf(),
        reason: "TIFF height exceeds addressable memory".to_owned(),
    })?;
    let fast_u8 = bits == 8
        && layout.planes == 1
        && layout.sample_type == Some(fc_tiff::decoder::DecodingSampleType::U8)
        && layout.complete_len == expected_len
        && layout
            .row_stride
            .is_some_and(|stride| stride.get() == width_usize.saturating_mul(channels));

    if fast_u8 {
        decoder
            .read_image_bytes(&mut pixel_buf[..expected_len])
            .map_err(|err| PipelineError::DecodeFailed {
                path: source.to_path_buf(),
                reason: format!("failed to decode TIFF image: {err}"),
            })?;
        if alpha_associated && matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
        {
            let color_samples = if format == DecodedPixelFormat::La8 {
                1
            } else {
                3
            };
            unpremultiply_native_u8(&mut pixel_buf[..expected_len], color_samples);
        }
        let has_non_opaque_native_alpha = needs_native_alpha_scan(hint)
            && matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
            && {
                let alpha_stride = if format == DecodedPixelFormat::La8 {
                    2
                } else {
                    4
                };
                pixel_buf[..expected_len]
                    .iter()
                    .skip(alpha_stride - 1)
                    .step_by(alpha_stride)
                    .any(|&alpha| alpha < u8::MAX)
            };
        return Ok(DecodedFrameMeta {
            width,
            height,
            format,
            byte_len: expected_len,
            input_file_bytes,
            has_non_opaque_native_alpha,
        });
    }

    let result = decoder
        .read_image()
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: format!("failed to decode TIFF image: {err}"),
        })?;

    let max_sample = (1_u32 << bits) - 1;
    let scale_u8 = |value: u32| -> u8 {
        u8::try_from((value * 255 + max_sample / 2) / max_sample).unwrap_or(u8::MAX)
    };

    let mut has_non_opaque_native_alpha = false;

    match result {
        fc_tiff::decoder::DecodingResult::U8(mut samples) => {
            if bits < 8 && format == DecodedPixelFormat::L8 {
                let row_bytes = width_usize
                    .checked_mul(usize::from(bits))
                    .map(|bits| bits.div_ceil(8))
                    .ok_or_else(|| PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "TIFF row bit count overflow".to_owned(),
                    })?;
                let needed = row_bytes.checked_mul(height_usize).ok_or_else(|| {
                    PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "TIFF packed buffer size overflow".to_owned(),
                    }
                })?;
                if samples.len() < needed {
                    return Err(PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: format!(
                            "decoded TIFF buffer is too short: {} < {needed}",
                            samples.len()
                        ),
                    });
                }
                for y in 0..height_usize {
                    for x in 0..width_usize {
                        let bit_offset = x * usize::from(bits);
                        let byte_index = bit_offset / 8;
                        let intra_byte = bit_offset % 8;
                        let row_start = y * row_bytes;
                        let window = (u16::from(samples[row_start + byte_index]) << 8)
                            | u16::from(
                                samples
                                    .get(row_start + byte_index + 1)
                                    .copied()
                                    .unwrap_or(0),
                            );
                        let shift = 16_usize - usize::from(bits) - intra_byte;
                        let mask = (1_u16 << bits) - 1;
                        let value = u8::try_from((window >> shift) & mask).unwrap_or(0);
                        pixel_buf[y * width_usize + x] = scale_u8(u32::from(value));
                    }
                }
            } else {
                if samples.len() < expected_len {
                    return Err(PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: format!(
                            "decoded TIFF buffer is too short: {} < {expected_len}",
                            samples.len()
                        ),
                    });
                }
                if bits == 8 {
                    if alpha_associated
                        && matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
                    {
                        let color_samples = if format == DecodedPixelFormat::La8 {
                            1
                        } else {
                            3
                        };
                        unpremultiply_native_u8(&mut samples[..expected_len], color_samples);
                    }
                    pixel_buf[..expected_len].copy_from_slice(&samples[..expected_len]);
                    if needs_native_alpha_scan(hint)
                        && matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
                    {
                        let alpha_stride = if format == DecodedPixelFormat::La8 {
                            2
                        } else {
                            4
                        };
                        has_non_opaque_native_alpha = samples[..expected_len]
                            .iter()
                            .skip(alpha_stride - 1)
                            .step_by(alpha_stride)
                            .any(|&alpha| u32::from(alpha) < max_sample);
                    }
                } else {
                    for (dst, src) in pixel_buf[..expected_len]
                        .iter_mut()
                        .zip(samples[..expected_len].iter().copied())
                    {
                        *dst = scale_u8(u32::from(src));
                    }
                }
            }
        }
        fc_tiff::decoder::DecodingResult::U16(mut samples) => {
            if samples.len() < expected_len {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!(
                        "decoded TIFF buffer is too short: {} < {expected_len}",
                        samples.len()
                    ),
                });
            }
            if needs_native_alpha_scan(hint)
                && matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
            {
                let alpha_stride = if format == DecodedPixelFormat::La8 {
                    2
                } else {
                    4
                };
                has_non_opaque_native_alpha = samples[..expected_len]
                    .iter()
                    .skip(alpha_stride - 1)
                    .step_by(alpha_stride)
                    .any(|&alpha| u32::from(alpha) < max_sample);
            }
            if alpha_associated
                && matches!(format, DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8)
            {
                let color_samples = if format == DecodedPixelFormat::La8 {
                    1
                } else {
                    3
                };
                unpremultiply_native_u16(&mut samples[..expected_len], color_samples, max_sample);
            }
            for (dst, src) in pixel_buf[..expected_len]
                .iter_mut()
                .zip(samples[..expected_len].iter().copied())
            {
                *dst = scale_u8(u32::from(src));
            }
        }
        other => {
            return Err(PipelineError::UnsupportedPixelFormat {
                path: source.to_path_buf(),
                format: format!("TIFF decoded sample type {other:?}"),
            });
        }
    }

    Ok(DecodedFrameMeta {
        width,
        height,
        format,
        byte_len: expected_len,
        input_file_bytes,
        has_non_opaque_native_alpha,
    })
}

#[allow(clippy::too_many_lines)] // JPEG XL decoding drives the full libjxl event loop and output-buffer setup.
#[cfg(feature = "img-jxl")]
fn decode_jxl_slice_into(
    source: &Path,
    expected: ImageDimensions,
    file_bytes: &[u8],
    input_file_bytes: u64,
    pixel_buf: &mut Vec<u8>,
) -> Result<DecodedFrameMeta, PipelineError> {
    let mut options = JxlDecoderOptions::default();
    options.sample_limit = Some(512 * 1024 * 1024);
    options.alpha_mode = fc_jxl_dec::api::AlphaMode::Unpremultiplied;
    let mut decoder = JxlDecoder::new(options);

    let mut input = file_bytes;
    let mut buffers: Option<[JxlOutputBuffer<'_>; 1]> = None;
    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut channels = 0_usize;
    let mut saw_visible_frame = false;
    let mut format = DecodedPixelFormat::Rgba8;

    loop {
        let out = buffers.as_mut().map(|bufs| &mut bufs[..]);
        let event =
            decoder
                .process(&mut input, out, None)
                .map_err(|err| PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!("invalid JPEG XL stream: {err}"),
                })?;

        match event {
            Event::BasicInfo => {
                let info = decoder
                    .basic_info()
                    .ok_or_else(|| PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "missing JPEG XL basic image information".to_owned(),
                    })?;
                let (w, h) = info.size;
                width = u32::try_from(w).map_err(|_| PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!("JPEG XL width {w} is too large"),
                })?;
                height = u32::try_from(h).map_err(|_| PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!("JPEG XL height {h} is too large"),
                })?;
                verify_decoded_dimensions(source, expected, width, height)?;
                if info.animation.is_some() {
                    return Err(PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "animated JPEG XL is not supported by the still-image pipeline"
                            .to_owned(),
                    });
                }

                let grayscale = decoder
                    .embedded_color_profile()
                    .is_some_and(|profile| profile.channels() == 1);
                let has_alpha = info
                    .extra_channels
                    .iter()
                    .any(|channel| channel.ec_type == fc_jxl_dec::api::ExtraChannel::Alpha)
                    || decoder
                        .current_pixel_format()
                        .is_some_and(|format| format.color_type.has_alpha());

                let color_type = match (grayscale, has_alpha) {
                    (true, true) => JxlColorType::GrayscaleAlpha,
                    (true, false) => JxlColorType::Grayscale,
                    (false, true) => JxlColorType::Rgba,
                    (false, false) => JxlColorType::Rgb,
                };
                channels = color_type.samples_per_pixel();
                format = if color_type == JxlColorType::Grayscale {
                    DecodedPixelFormat::L8
                } else if color_type == JxlColorType::GrayscaleAlpha {
                    DecodedPixelFormat::La8
                } else if color_type == JxlColorType::Rgb {
                    DecodedPixelFormat::Rgb8
                } else {
                    DecodedPixelFormat::Rgba8
                };

                let required = channels
                    .checked_mul(width as usize)
                    .and_then(|row| row.checked_mul(height as usize))
                    .ok_or_else(|| PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "JPEG XL dimensions overflow decoded buffer size".to_owned(),
                    })?;
                if pixel_buf.len() < required {
                    pixel_buf.resize(required, 0);
                }

                let pixel_format = JxlPixelFormat {
                    color_type,
                    color_data_format: Some(JxlDataFormat::U8 { bit_depth: 8 }),
                    extra_channel_format: vec![None; info.extra_channels.len()],
                };
                decoder.set_pixel_format(pixel_format).map_err(|err| {
                    PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: format!("failed to configure JPEG XL output format: {err}"),
                    }
                })?;

                let buffer = JxlOutputBuffer::new(
                    pixel_buf.as_mut_slice(),
                    height as usize,
                    width as usize * channels,
                );
                buffers = Some([buffer]);
            }
            Event::FrameHeader => {}
            Event::FrameComplete { has_more_frames } => {
                if has_more_frames {
                    return Err(PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "animated JPEG XL is not supported by the still-image pipeline"
                            .to_owned(),
                    });
                }
                // Evidence this input actually wrote a visible frame into
                // `pixel_buf`; `BasicInfo` alone only proves dimensions.
                saw_visible_frame = true;
            }
            Event::Complete => break,
            Event::NeedMoreInput { .. } => {
                if input.is_empty() {
                    return Err(PipelineError::DecodeFailed {
                        path: source.to_path_buf(),
                        reason: "truncated JPEG XL stream".to_owned(),
                    });
                }
            }
        }
    }

    if channels == 0 || !saw_visible_frame {
        return Err(PipelineError::DecodeFailed {
            path: source.to_path_buf(),
            reason: "JPEG XL decoder produced no image data".to_owned(),
        });
    }

    let byte_len = channels * width as usize * height as usize;
    Ok(DecodedFrameMeta {
        width,
        height,
        format,
        byte_len,
        input_file_bytes,
        has_non_opaque_native_alpha: false,
    })
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::{
        DecodeTargetHint, DecodedPixelFormat, decode_image_into, decode_png_slice_into,
        decode_webp_slice_with_limit,
    };
    use crate::PipelineError;
    use fastconv_domain::{ImageBatchItem, ImageDimensions, ImageInputFormat};
    use fc_jpeg_enc::{ColorType as JpegColorType, Encoder as JpegEncoder, SamplingFactor};
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DECODE_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn create_temp_dir(label: &str) -> Result<PathBuf, PipelineError> {
        let id = DECODE_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-decode-{label}-{}-{id}", process::id()));
        fs::create_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(dir)
    }

    #[test]
    fn png_header_mismatch_is_rejected_before_buffer_resize()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut bytes = Vec::new();
        {
            let mut encoder = fc_png::Encoder::new(&mut bytes, 64, 64);
            encoder.set_color(fc_png::ColorType::Rgba);
            encoder.set_depth(fc_png::BitDepth::Eight);
            let mut writer = encoder.write_header()?;
            writer.write_image_data(&vec![0_u8; 64 * 64 * 4])?;
        }
        let mut pixel_buf = Vec::new();
        let result = decode_png_slice_into(
            Path::new("swapped.png"),
            ImageDimensions::new(16, 16)?,
            &bytes,
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            &mut pixel_buf,
        );
        assert!(
            result.is_err(),
            "a swapped PNG must not decode at the planned size"
        );
        assert!(
            pixel_buf.is_empty(),
            "the header must be verified before resizing the decoded buffer"
        );
        Ok(())
    }

    #[test]
    fn webp_releases_surplus_output_on_decode_time_limit() -> Result<(), Box<dyn std::error::Error>>
    {
        let rgb = vec![0x80_u8; 16 * 16 * 3];
        let encoded = fc_webp::EncodeRequest::lossless(
            &fc_webp::LosslessConfig::new(),
            &rgb,
            fc_webp::PixelLayout::Rgb8,
            16,
            16,
        )
        .encode()?;
        let mut compact = Vec::new();
        compact.try_reserve_exact(encoded.len())?;
        compact.extend_from_slice(&encoded);
        let expected = ImageDimensions::new(16, 16)?;
        let mut pixel_buf = Vec::new();
        pixel_buf.try_reserve_exact(8_000)?;
        // With 8_000 bytes of retained output capacity, preflight succeeds
        // (2 x 16x16 RGBA = 2_048) but the VP8L transform/entropy peak
        // (12_860+) exceeds the remainder; releasing the surplus buffer to
        // the exact 768-byte requirement lets the decode finish.
        let meta = decode_webp_slice_with_limit(
            Path::new("retained-capacity.webp"),
            expected,
            compact.as_slice(),
            compact.capacity(),
            u64::try_from(compact.len()).unwrap_or(u64::MAX),
            &mut pixel_buf,
            16_000,
        )?;
        assert_eq!(meta.format, DecodedPixelFormat::Rgb8);
        assert_eq!(meta.byte_len, 16 * 16 * 3);
        assert_eq!(pixel_buf.len(), 16 * 16 * 3);
        Ok(())
    }

    #[test]
    fn decodes_optimized_huffman_solid_green_jpeg_with_accurate_color()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = create_temp_dir("huffman-green")?;
        let src = root.join("solid_green.jpg");
        let dst = root.join("unused.webp");

        let mut pixels = Vec::with_capacity(16 * 16 * 3);
        for _ in 0..(16 * 16) {
            pixels.extend_from_slice(&[0, 255, 0]);
        }

        let mut encoder = JpegEncoder::new_file(&src, 80)?;
        encoder.set_sampling_factor(SamplingFactor::F_2_2);
        encoder.set_optimized_huffman_tables(true);
        encoder.encode(&pixels, 16, 16, JpegColorType::Rgb)?;

        let item = ImageBatchItem::new(
            src,
            dst,
            ImageInputFormat::Jpeg,
            ImageDimensions::new(16, 16)?,
        )?;
        let mut file_bytes = Vec::new();
        let mut pixel_buf = Vec::new();
        let meta = decode_image_into(
            &item,
            DecodeTargetHint::Native,
            &mut file_bytes,
            &mut pixel_buf,
        )?;

        assert_eq!(meta.format, DecodedPixelFormat::Rgb8);
        assert_eq!(meta.byte_len, 16 * 16 * 3);
        let center_idx = (8 * 16 + 8) * 3;
        let center = pixel_buf
            .get(center_idx..center_idx + 3)
            .ok_or("missing center pixel")?;
        assert!(
            center[0] <= 5 && center[1] >= 245 && center[2] <= 5,
            "unexpected decoded RGB color for solid green JPEG: {center:?}"
        );

        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn decodes_cmyk_and_ycck_jpegs_via_rgb_for_opaque_rgba_hint()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = create_temp_dir("cmyk-ycck")?;
        let mut cmyk_pixels = Vec::with_capacity(16 * 16 * 4);
        for y in 0_u8..16 {
            for x in 0_u8..16 {
                cmyk_pixels.extend_from_slice(&[
                    x.saturating_mul(16),
                    y.saturating_mul(16),
                    (x ^ y).saturating_mul(16),
                    (x + y).saturating_mul(4),
                ]);
            }
        }

        for (name, color_type) in [
            ("cmyk.jpg", JpegColorType::Cmyk),
            ("ycck.jpg", JpegColorType::CmykAsYcck),
        ] {
            let src = root.join(name);
            let encoder = JpegEncoder::new_file(&src, 90)?;
            encoder.encode(&cmyk_pixels, 16, 16, color_type)?;

            let item = ImageBatchItem::new(
                src,
                root.join(format!("{name}.heic")),
                ImageInputFormat::Jpeg,
                ImageDimensions::new(16, 16)?,
            )?;
            let mut file_bytes = Vec::new();
            let mut native_buf = Vec::new();
            let native_meta = decode_image_into(
                &item,
                DecodeTargetHint::Native,
                &mut file_bytes,
                &mut native_buf,
            )?;
            let mut hint_buf = Vec::new();
            let hint_meta = decode_image_into(
                &item,
                DecodeTargetHint::OpaqueRgba8,
                &mut file_bytes,
                &mut hint_buf,
            )?;

            assert_eq!(native_meta.format, DecodedPixelFormat::Rgb8);
            assert_eq!(hint_meta.format, DecodedPixelFormat::Rgb8);
            assert_eq!(hint_meta.byte_len, 16 * 16 * 3);
            assert_eq!(
                hint_buf.get(..hint_meta.byte_len),
                native_buf.get(..native_meta.byte_len)
            );
        }

        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn still_conversion_rejects_animated_apng_and_jxl() -> Result<(), Box<dyn std::error::Error>> {
        use crate::video_anim::{AnimFrameInfo, encode_animation_stream};
        use fastconv_domain::{AnimationLoop, VideoContainerFormat, VideoQuality};
        use std::fs::OpenOptions;

        let root = create_temp_dir("anim-still-reject")?;
        for format in [VideoContainerFormat::Apng, VideoContainerFormat::Jxl] {
            let src = root.join(format!("anim.{}", format.extension()));
            let file = {
                let mut options = OpenOptions::new();
                options.read(true).write(true).create(true).truncate(true);
                options.open(&src)?
            };
            encode_animation_stream(
                format,
                VideoQuality::DEFAULT,
                1,
                AnimationLoop::Infinite,
                &file,
                |sink| {
                    let pixels = vec![32_u8; 8 * 8 * 3];
                    sink(
                        AnimFrameInfo {
                            width: 8,
                            height: 8,
                            pts_us: 0,
                            duration_us: 100_000,
                            channels: 3,
                        },
                        &pixels,
                    )
                },
            )
            .map_err(|err| format!("encode {format}: {err}"))?;
            drop(file);

            let input = if format == VideoContainerFormat::Apng {
                ImageInputFormat::Png
            } else {
                ImageInputFormat::Jxl
            };
            let dst = root.join(format!("out-{format}.png"));
            let item = ImageBatchItem::new(src, dst, input, ImageDimensions::new(8, 8)?)?;
            let mut file_bytes = Vec::new();
            let mut pixel_buf = Vec::new();
            let result = decode_image_into(
                &item,
                DecodeTargetHint::Native,
                &mut file_bytes,
                &mut pixel_buf,
            );
            assert!(
                matches!(result, Err(PipelineError::DecodeFailed { .. })),
                "{format}: animated source must be rejected by the still pipeline"
            );
        }
        fs::remove_dir_all(&root)?;
        Ok(())
    }
}
