//! Additive file-descriptor execution boundary.
//!
//! The path APIs keep their canonicalisation/alias checks and atomic staging.
//! These entry points receive already-opened handles, validate them once, and
//! decode/encode/mux **directly on those handles**: no temporary file and no
//! `std::env::temp_dir()`. Image input is read once into a bounded scratch
//! buffer (hard cap 512 MiB per source; WebP's effective source ceiling is
//! 512 MiB minus its 8 KiB stack scratch under the shared decode allowance),
//! never into a staging file.
//!
//! That matters on Android SAF, where `temp_dir()` is often not writable and
//! mobile RAM cannot absorb an unbounded staging buffer.

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

use fastconv_domain::{
    AudioBatchItem, AudioEncodingOptions, AudioExecutionMode, AudioInputFormat, AudioSampleFormat,
    AudioTargetCodec, ImageBatchItem, ImageExecutionMode, ImageInputFormat, VideoAudioContainer,
    VideoContainerFormat, VideoRemuxItem,
};

use crate::cpu::{CpuImageEncoder, EncodeBuffers, encode_image_to_writer};
use crate::decode::{DecodeTargetHint, DecodedFrameMeta, decode_source_image_from_file};
use crate::filter_hook::{AudioPcmFilter, PackedSource, SpatialFilter};
use crate::video_container::{demux_video_from_file, mux_video, validate_mux_request};
use crate::{ExecutionContext, ExecutionObserver, PipelineError};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

/// Image conversion request over caller-supplied FDs. The item supplies the
/// validated source format and dimensions; its paths are used only as labels.
#[derive(Debug, Clone)]
pub struct ImageFdRequest {
    pub item: ImageBatchItem,
    pub mode: ImageExecutionMode,
}

/// Audio conversion request over caller-supplied FDs.
#[derive(Debug, Clone)]
pub struct AudioFdRequest {
    pub item: AudioBatchItem,
    pub mode: AudioExecutionMode,
    pub options: AudioEncodingOptions,
}

/// Container remux request over caller-supplied FDs.
#[derive(Debug, Clone)]
pub struct VideoRemuxFdRequest {
    pub item: VideoRemuxItem,
}

fn io_error(path: &Path, message: &'static str) -> PipelineError {
    PipelineError::Io {
        path: path.to_path_buf(),
        source: io::Error::new(io::ErrorKind::InvalidInput, message),
    }
}

/// Validates that both handles refer to distinct, non-directory files.
///
/// The same-inode check runs before any output truncation so a mistaken alias
/// can never destroy the only copy of the source.
fn validate_fd_pair(input: &File, output: &File, label: &Path) -> Result<(), PipelineError> {
    let in_meta = input.metadata().map_err(|source| PipelineError::Io {
        path: label.to_path_buf(),
        source,
    })?;
    let out_meta = output.metadata().map_err(|source| PipelineError::Io {
        path: label.to_path_buf(),
        source,
    })?;
    if in_meta.is_dir() {
        return Err(io_error(
            label,
            "input file descriptor refers to a directory",
        ));
    }
    if out_meta.is_dir() {
        return Err(io_error(
            label,
            "output file descriptor refers to a directory",
        ));
    }
    #[cfg(unix)]
    {
        // `ino() == 0` is reserved for filesystems that do not report an inode;
        // treating those as equal would reject every unrelated pair.
        if in_meta.dev() == out_meta.dev() && in_meta.ino() != 0 && in_meta.ino() == out_meta.ino()
        {
            return Err(io_error(
                label,
                "input and output file descriptors refer to the same file",
            ));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (in_meta, out_meta);
    }
    Ok(())
}

fn prepare_output(mut output: &File, label: &Path) -> Result<(), PipelineError> {
    output.set_len(0).map_err(|source| PipelineError::Io {
        path: label.to_path_buf(),
        source,
    })?;
    output
        .seek(SeekFrom::Start(0))
        .map_err(|source| PipelineError::Io {
            path: label.to_path_buf(),
            source,
        })?;
    Ok(())
}

fn rewind_input(input: &mut File, label: &Path) -> Result<(), PipelineError> {
    input
        .seek(SeekFrom::Start(0))
        .map_err(|source| PipelineError::Io {
            path: label.to_path_buf(),
            source,
        })?;
    Ok(())
}

fn image_format_disabled(format: ImageInputFormat) -> Option<&'static str> {
    match format {
        ImageInputFormat::Png
        | ImageInputFormat::Jpeg
        | ImageInputFormat::Webp
        | ImageInputFormat::Gif => None,
        ImageInputFormat::Bmp => (!cfg!(feature = "img-bmp")).then_some("img-bmp"),
        ImageInputFormat::Qoi => (!cfg!(feature = "img-qoi")).then_some("img-qoi"),
        ImageInputFormat::Tiff => (!cfg!(feature = "img-tiff")).then_some("img-tiff"),
        ImageInputFormat::Jxl => (!cfg!(feature = "img-jxl")).then_some("img-jxl"),
        ImageInputFormat::Avif => (!cfg!(feature = "img-avif-dec")).then_some("img-avif-dec"),
        ImageInputFormat::Heic => (!cfg!(feature = "img-heic-dec")).then_some("img-heic-dec"),
        ImageInputFormat::Ico => (!cfg!(feature = "img-ico")).then_some("img-ico"),
        ImageInputFormat::Pnm => (!cfg!(feature = "img-pnm")).then_some("img-pnm"),
    }
}

fn image_mode_disabled(mode: ImageExecutionMode) -> Option<&'static str> {
    match mode {
        ImageExecutionMode::CpuWebp { .. }
        | ImageExecutionMode::CpuJpeg { .. }
        | ImageExecutionMode::CpuPng { .. }
        | ImageExecutionMode::CpuGif => None,
        ImageExecutionMode::CpuBmp => (!cfg!(feature = "img-bmp")).then_some("img-bmp"),
        ImageExecutionMode::CpuQoi => (!cfg!(feature = "img-qoi")).then_some("img-qoi"),
        ImageExecutionMode::CpuTiff { .. } => (!cfg!(feature = "img-tiff")).then_some("img-tiff"),
        ImageExecutionMode::CpuJxl { .. } => (!cfg!(feature = "img-jxl")).then_some("img-jxl"),
        ImageExecutionMode::CpuAvif { .. } => {
            (!cfg!(feature = "img-avif-enc")).then_some("img-avif-enc")
        }
        ImageExecutionMode::CpuIco => (!cfg!(feature = "img-ico")).then_some("img-ico"),
        ImageExecutionMode::CpuPnm => (!cfg!(feature = "img-pnm")).then_some("img-pnm"),
        ImageExecutionMode::CpuHeic { .. }
        | ImageExecutionMode::NvencHeic { .. }
        | ImageExecutionMode::MediaCodecHeic { .. } => {
            if !cfg!(feature = "img-heic-enc") {
                Some("img-heic-enc")
            } else if matches!(mode, ImageExecutionMode::NvencHeic { .. })
                && !crate::nvenc_compiled_in()
            {
                Some("nvenc")
            } else {
                None
            }
        }
    }
}

fn audio_mode_disabled(mode: AudioExecutionMode) -> Option<&'static str> {
    match mode {
        AudioExecutionMode::CpuWav
        | AudioExecutionMode::CpuFlac
        | AudioExecutionMode::CpuOpus
        | AudioExecutionMode::CpuOgg
        | AudioExecutionMode::CpuOggOpus
        | AudioExecutionMode::CpuOggFlac
        | AudioExecutionMode::CpuMp3
        | AudioExecutionMode::CpuAac
        | AudioExecutionMode::CpuM4a => None,
        AudioExecutionMode::CpuM4aAlac | AudioExecutionMode::CpuAlac => {
            (!cfg!(feature = "audio-alac")).then_some("audio-alac")
        }
        AudioExecutionMode::CpuAiff => (!cfg!(feature = "audio-aiff")).then_some("audio-aiff"),
    }
}

/// Reports a compiled-out audio input codec/container before any decode work.
fn audio_input_disabled(format: AudioInputFormat) -> Option<&'static str> {
    match format {
        AudioInputFormat::Aiff => (!cfg!(feature = "audio-aiff")).then_some("audio-aiff"),
        AudioInputFormat::Alac => (!cfg!(feature = "audio-alac")).then_some("audio-alac"),
        AudioInputFormat::Video { container, .. } => match container {
            VideoAudioContainer::Avi => {
                (!cfg!(feature = "container-avi")).then_some("container-avi")
            }
            VideoAudioContainer::Ts => {
                (!cfg!(feature = "container-mpegts")).then_some("container-mpegts")
            }
            VideoAudioContainer::Mp4
            | VideoAudioContainer::Mov
            | VideoAudioContainer::Mkv
            | VideoAudioContainer::Webm => None,
        },
        AudioInputFormat::Wav
        | AudioInputFormat::Flac
        | AudioInputFormat::Mp3
        | AudioInputFormat::Vorbis
        | AudioInputFormat::Opus
        | AudioInputFormat::OggFlac
        | AudioInputFormat::Aac
        | AudioInputFormat::M4a => None,
    }
}

fn container_disabled(format: VideoContainerFormat) -> Option<&'static str> {
    match format {
        VideoContainerFormat::Avi => (!cfg!(feature = "container-avi")).then_some("container-avi"),
        VideoContainerFormat::Ts => {
            (!cfg!(feature = "container-mpegts")).then_some("container-mpegts")
        }
        VideoContainerFormat::Jxl => (!cfg!(feature = "img-jxl")).then_some("img-jxl"),
        VideoContainerFormat::Avif => (!cfg!(feature = "img-avif-dec")).then_some("img-avif-dec"),
        VideoContainerFormat::Heic => (!cfg!(feature = "img-heic-dec")).then_some("img-heic-dec"),
        VideoContainerFormat::Mp4
        | VideoContainerFormat::Mov
        | VideoContainerFormat::Mkv
        | VideoContainerFormat::Webm
        | VideoContainerFormat::Gif
        | VideoContainerFormat::Webp
        | VideoContainerFormat::Apng => None,
    }
}

fn cpu_encoder_for(mode: ImageExecutionMode) -> Result<CpuImageEncoder, PipelineError> {
    Ok(match mode {
        ImageExecutionMode::CpuWebp { compression, level } => {
            CpuImageEncoder::Webp { compression, level }
        }
        ImageExecutionMode::CpuJpeg { quality, chroma } => {
            CpuImageEncoder::Jpeg { quality, chroma }
        }
        ImageExecutionMode::CpuPng { level } => CpuImageEncoder::Png { level },
        ImageExecutionMode::CpuBmp => CpuImageEncoder::Bmp,
        ImageExecutionMode::CpuQoi => CpuImageEncoder::Qoi,
        ImageExecutionMode::CpuTiff { compression } => CpuImageEncoder::Tiff { compression },
        ImageExecutionMode::CpuJxl { compression, level } => {
            CpuImageEncoder::Jxl { compression, level }
        }
        ImageExecutionMode::CpuAvif {
            quality,
            level,
            chroma,
        } => CpuImageEncoder::Avif {
            quality,
            level,
            chroma,
            threads: 1,
        },
        ImageExecutionMode::CpuGif => CpuImageEncoder::Gif,
        ImageExecutionMode::CpuIco => CpuImageEncoder::Ico,
        ImageExecutionMode::CpuPnm => CpuImageEncoder::Pnm,
        ImageExecutionMode::CpuHeic { quality } => CpuImageEncoder::Heic { quality },
        ImageExecutionMode::NvencHeic { .. } => {
            return Err(PipelineError::GpuBackendFailed {
                backend: fastconv_domain::GpuBackend::Nvenc,
                reason: "NVENC execution is not available on the file-descriptor path".to_owned(),
            });
        }
        ImageExecutionMode::MediaCodecHeic { .. } => {
            return Err(PipelineError::BackendNotImplemented(
                fastconv_domain::HardwareBackend::Gpu(fastconv_domain::GpuBackend::MediaCodec),
            ));
        }
    })
}

/// Converts one image directly between two caller-supplied file descriptors.
///
/// # Errors
///
/// Returns [`PipelineError`] for directory handles, identical handles, disabled
/// formats, observer cancellation, decode/encode failures or I/O errors.
pub fn execute_image_fd<O: ExecutionObserver>(
    input: &mut File,
    output: &File,
    request: &ImageFdRequest,
    ctx: &ExecutionContext<'_, O>,
) -> Result<(), PipelineError> {
    execute_image_fd_with_filter(input, output, request, &crate::NoopSpatialFilter, ctx)
}

/// Same FD image conversion with a caller-provided spatial filter.
///
/// The filter runs on the decoded pixels before the encoder, under the same
/// reusable-buffer and scratch-budget rules as the batch path. An inactive
/// filter keeps the historical decode/encode path bit-identical.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as [`execute_image_fd`],
/// plus any error from the filter.
#[allow(
    clippy::too_many_lines,
    reason = "FD preflight, bounded decode, filter staging and encode share one truncation-safe path"
)]
pub fn execute_image_fd_with_filter<F: SpatialFilter, O: ExecutionObserver>(
    input: &mut File,
    output: &File,
    request: &ImageFdRequest,
    filter: &F,
    ctx: &ExecutionContext<'_, O>,
) -> Result<(), PipelineError> {
    let label = request.item.source().to_path_buf();
    validate_fd_pair(input, output, &label)?;
    if let Some(feature) = image_format_disabled(request.item.input_format()) {
        return Err(PipelineError::feature_disabled(
            &label,
            "image input",
            feature,
        ));
    }
    if let Some(feature) = image_mode_disabled(request.mode) {
        return Err(PipelineError::feature_disabled(
            &label,
            "image output",
            feature,
        ));
    }
    ctx.check_cancelled()?;
    // Resolve the encoder before decoding or truncating: an unsupported GPU
    // mode must leave the caller's output untouched.
    let image_encoder = cpu_encoder_for(request.mode)?;
    rewind_input(input, &label)?;

    let mut file_bytes = Vec::new();
    let mut pixel_buf = Vec::new();
    let decoded = decode_source_image_from_file(
        input,
        &label,
        request.item.input_format(),
        request.item.dimensions(),
        DecodeTargetHint::Native,
        &mut file_bytes,
        &mut pixel_buf,
    )?;

    // A filter keeps its own reusable destination so the decoded buffer stays
    // intact for the next stage; without one the decoded pixels are used
    // directly, exactly as before.
    let mut filter_buf = Vec::new();
    let (pixels, decoded) = if filter.is_active() {
        // Reject a filter whose private scratch cannot fit the budget before
        // it allocates state, exactly like the batch path.
        let (dst_width, dst_height) = filter.target_dimensions(decoded.width, decoded.height)?;
        let workspace =
            filter.workspace_bytes(decoded.width, decoded.height, dst_width, dst_height);
        let scratch_cap = ctx.budget.max_scratch_bytes().get();
        if workspace > scratch_cap {
            return Err(PipelineError::SpatialFilterFailed {
                reason: format!(
                    "spatial filter needs {workspace} scratch bytes, exceeding the {scratch_cap}-byte budget"
                ),
            });
        }
        let mut state = filter.new_state_with_max_bytes(ctx.budget.max_scratch_bytes_usize());
        let source =
            pixel_buf
                .get(..decoded.byte_len)
                .ok_or_else(|| PipelineError::DecodeFailed {
                    path: label.clone(),
                    reason: "decoded image frame exceeded the decoded pixel buffer".to_owned(),
                })?;
        let result = filter.filter_packed(
            &mut state,
            &mut filter_buf,
            PackedSource {
                pixels: source,
                width: decoded.width,
                height: decoded.height,
                format: decoded.format,
            },
        )?;
        let filtered = DecodedFrameMeta {
            width: result.width,
            height: result.height,
            format: result.format,
            byte_len: result.byte_len,
            ..decoded
        };
        let pixels =
            filter_buf
                .get_mut(..result.byte_len)
                .ok_or_else(|| PipelineError::DecodeFailed {
                    path: label.clone(),
                    reason: "spatial filter output exceeded its reusable pixel buffer".to_owned(),
                })?;
        (pixels, filtered)
    } else {
        let pixels =
            pixel_buf
                .get_mut(..decoded.byte_len)
                .ok_or_else(|| PipelineError::DecodeFailed {
                    path: label.clone(),
                    reason: "decoded image frame exceeded the decoded pixel buffer".to_owned(),
                })?;
        (pixels, decoded)
    };

    ctx.check_cancelled()?;
    prepare_output(output, &label)?;
    let mut writer = BufWriter::new(output);
    let mut encoded = Vec::new();
    let mut aux = Vec::new();
    let mut bmp_frame = crate::bmp::BmpFrameScratch::new();
    let mut buffers = EncodeBuffers {
        encoded: &mut encoded,
        aux: &mut aux,
        bmp_frame: &mut bmp_frame,
    };
    let bytes = encode_image_to_writer(
        request.item.target(),
        &label,
        image_encoder,
        pixels,
        decoded,
        &mut buffers,
        1,
        &Mutex::new(()),
        ctx.observer,
        &mut writer,
    )?;
    writer.flush().map_err(|source| PipelineError::Io {
        path: label.clone(),
        source,
    })?;
    if bytes == 0 {
        return Err(PipelineError::EmptyOutput(label));
    }
    Ok(())
}

/// Converts one audio stream directly between two caller-supplied file descriptors.
///
/// The shared bounded `fc-audio-demux` decoder reads the caller's input handle; the
/// PCM encoder writes into the caller's output handle. No staging file is used.
///
/// # Errors
///
/// Returns [`PipelineError`] for directory handles, identical handles, disabled
/// codecs, observer cancellation, decode/encode failures or I/O errors.
pub fn execute_audio_fd<O: ExecutionObserver>(
    input: &mut File,
    output: &File,
    request: &AudioFdRequest,
    ctx: &ExecutionContext<'_, O>,
) -> Result<(), PipelineError> {
    execute_audio_fd_with_filter(input, output, request, &crate::NoopAudioPcmFilter, ctx)
}

/// Same FD audio conversion with a caller-provided PCM filter.
///
/// The filter runs on decoded samples at the source rate/channels, before
/// resampling, and is bounded by the caller's scratch budget. An inactive
/// filter keeps the historical decode/resample/encode path bit-identical.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as [`execute_audio_fd`],
/// plus any error from the filter.
#[allow(
    clippy::too_many_lines,
    reason = "FD preflight, bounded decode, filter staging, resample and WAV encode share one truncation-safe path"
)]
pub fn execute_audio_fd_with_filter<F: AudioPcmFilter, O: ExecutionObserver>(
    input: &mut File,
    output: &File,
    request: &AudioFdRequest,
    filter: &F,
    ctx: &ExecutionContext<'_, O>,
) -> Result<(), PipelineError> {
    let label = request.item.source().to_path_buf();
    validate_fd_pair(input, output, &label)?;
    if let Some(feature) = audio_mode_disabled(request.mode) {
        return Err(PipelineError::feature_disabled(
            &label,
            "audio output",
            feature,
        ));
    }
    if let Some(feature) = audio_input_disabled(request.item.input_format()) {
        return Err(PipelineError::feature_disabled(
            &label,
            "audio input",
            feature,
        ));
    }
    ctx.check_cancelled()?;
    // Only raw WAV has an FD encoder. Reject other modes before decode and
    // truncation so an unsupported request never empties the caller's output.
    if request.mode != AudioExecutionMode::CpuWav {
        return Err(PipelineError::EncodeFailed {
            path: label.clone(),
            reason: format!(
                "{} output is not available on the file-descriptor path; use the path API",
                request.mode
            ),
        });
    }
    rewind_input(input, &label)?;

    // The FD path must honour the caller's budget just like the batch path;
    // `with_pcm_cap` clamps it to the hard per-file ceiling.
    let mut buf =
        crate::audio::AudioWorkerBuffer::new().with_pcm_cap(ctx.budget.max_scratch_bytes().get());
    let codec = request.mode.codec();
    let (rate, channels, bits, sample_format) = match request.item.input_format() {
        AudioInputFormat::Wav
        | AudioInputFormat::Flac
        | AudioInputFormat::Mp3
        | AudioInputFormat::Aac
        | AudioInputFormat::Aiff
        | AudioInputFormat::Alac
        | AudioInputFormat::Vorbis
        | AudioInputFormat::OggFlac
        | AudioInputFormat::M4a
        | AudioInputFormat::Opus => crate::audio::decode_audio_demux_from_file(
            input.try_clone().map_err(|source| PipelineError::Io {
                path: label.clone(),
                source,
            })?,
            &label,
            request.item.input_format(),
            codec,
            &request.options,
            &mut buf,
        )?,
        AudioInputFormat::Video { .. } => {
            return Err(PipelineError::DecodeFailed {
                path: label.clone(),
                reason: "video-container audio is not available on the file-descriptor path"
                    .to_owned(),
            });
        }
    };

    // Match the batch pipeline's depth resolution so the WAV output is identical.
    let depth = resolve_audio_depth(&label, codec, bits, sample_format, &request.options)?;
    let effective_channels = request
        .options
        .channels()
        .map_or(channels, |c| usize::from(c.get()));
    let target_rate = crate::audio::effective_sample_rate(codec, rate, &request.options);
    // Mirror `convert_item`'s stage order: downmix, filter, resample, upmix.
    let mut current_channels = channels;
    if effective_channels < current_channels {
        crate::audio::remix_channels_for_fd(
            current_channels,
            effective_channels,
            &mut buf,
            &label,
        )?;
        current_channels = effective_channels;
    }
    if filter.is_active() {
        // Filter at the source rate and post-downmix channel count, exactly like
        // the batch path, then resample the filtered samples.
        crate::audio::filter_fd_pcm(
            &mut buf,
            filter,
            rate,
            current_channels,
            ctx.budget.max_scratch_bytes_usize(),
            &label,
        )?;
    }
    crate::audio::resample_f32(
        rate,
        target_rate,
        current_channels,
        &mut buf,
        "fd-audio-resampler",
    )?;
    // A rate-changing resample of a very short selection can produce zero
    // frames; reject it before truncating the caller's output instead of
    // writing a header-only WAV that looks successful.
    if target_rate != rate && buf.f32_len() == 0 {
        return Err(PipelineError::EmptyOutput(label.clone()));
    }
    if effective_channels > current_channels {
        crate::audio::remix_channels_for_fd(
            current_channels,
            effective_channels,
            &mut buf,
            &label,
        )?;
        current_channels = effective_channels;
    }
    crate::audio::materialize_wav_samples(&mut buf, depth, &label)?;

    ctx.check_cancelled()?;
    prepare_output(output, &label)?;
    let mut writer = output.try_clone().map_err(|source| PipelineError::Io {
        path: label.clone(),
        source,
    })?;
    crate::audio::encode_wav_to_writer(
        &label,
        target_rate,
        current_channels,
        depth,
        &buf,
        &mut writer,
    )?;
    writer.flush().map_err(|source| PipelineError::Io {
        path: label.clone(),
        source,
    })?;
    if output
        .metadata()
        .map_err(|source| PipelineError::Io {
            path: label.clone(),
            source,
        })?
        .len()
        == 0
    {
        return Err(PipelineError::EmptyOutput(label));
    }
    Ok(())
}

fn resolve_audio_depth(
    label: &Path,
    codec: AudioTargetCodec,
    bits: usize,
    sample_format: AudioSampleFormat,
    options: &AudioEncodingOptions,
) -> Result<fastconv_domain::AudioBitDepth, PipelineError> {
    if let Some(depth) = options.bit_depth() {
        return Ok(depth);
    }
    if !codec.is_lossless() {
        return Ok(fastconv_domain::AudioBitDepth::Float32);
    }
    let unsupported = |bits| PipelineError::UnsupportedSampleDepth {
        path: label.to_path_buf(),
        bits,
    };
    match bits {
        8 => Ok(fastconv_domain::AudioBitDepth::Int8),
        16 => Ok(fastconv_domain::AudioBitDepth::Int16),
        24 => Ok(fastconv_domain::AudioBitDepth::Int24),
        32 if sample_format == AudioSampleFormat::Float => {
            Ok(fastconv_domain::AudioBitDepth::Float32)
        }
        32 => Ok(fastconv_domain::AudioBitDepth::Int32),
        other => Err(unsupported(other)),
    }
}

/// Remuxes one container directly between two caller-supplied file descriptors.
///
/// Uses the canonical demux → mux route over the caller's handles; no temporary
/// file and no full-file staging buffer is created.
///
/// # Errors
///
/// Returns [`PipelineError`] for directory handles, identical handles, disabled
/// containers, observer cancellation, demux/mux failures or I/O errors.
pub fn execute_video_remux_fd<O: ExecutionObserver>(
    input: &mut File,
    output: &File,
    request: &VideoRemuxFdRequest,
    ctx: &ExecutionContext<'_, O>,
) -> Result<(), PipelineError> {
    let label = request.item.source().to_path_buf();
    validate_fd_pair(input, output, &label)?;
    if let Some(feature) = container_disabled(request.item.input_format()) {
        return Err(PipelineError::feature_disabled(
            &label,
            "video input container",
            feature,
        ));
    }
    if let Some(feature) = container_disabled(request.item.output_format()) {
        return Err(PipelineError::feature_disabled(
            &label,
            "video output container",
            feature,
        ));
    }
    ctx.check_cancelled()?;
    rewind_input(input, &label)?;

    // Demux collects every packet into one in-memory Vec, so the source size
    // must fit the caller's scratch budget before any demux or truncation.
    let input_len = input
        .metadata()
        .map_err(|source| PipelineError::Io {
            path: label.clone(),
            source,
        })?
        .len();
    let scratch_cap = ctx.budget.max_scratch_bytes().get();
    if input_len > scratch_cap {
        return Err(PipelineError::RemuxFailed {
            path: label.clone(),
            reason: format!(
                "input is {input_len} bytes, exceeding the {scratch_cap}-byte scratch budget"
            ),
        });
    }

    let reader = input.try_clone().map_err(|source| PipelineError::Io {
        path: label.clone(),
        source,
    })?;
    let media = demux_video_from_file(
        reader,
        &label,
        request.item.input_format(),
        ctx.budget.max_scratch_bytes().get(),
    )?;
    validate_mux_request(request.item.output_format(), &media, &label)?;
    ctx.check_cancelled()?;
    prepare_output(output, &label)?;
    mux_video(output, &label, request.item.output_format(), &media)?;
    if output
        .metadata()
        .map_err(|source| PipelineError::Io {
            path: label.clone(),
            source,
        })?
        .len()
        == 0
    {
        return Err(PipelineError::EmptyOutput(label));
    }
    Ok(())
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
    use fastconv_domain::{
        AudioStreamInfo, CompressionLevel, ImageDimensions, VideoCodec, VideoStreamInfo,
        VideoStreamKind,
    };
    use std::num::{NonZeroU16, NonZeroU32};
    use std::path::PathBuf;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("fastconv-pipe-fd-{}-{name}", std::process::id()))
    }

    fn reject_dirs(input: &File, output: &File) -> bool {
        validate_fd_pair(input, output, Path::new("label")).is_err()
    }

    #[test]
    fn rejects_identical_input_and_output_fd_without_truncating() -> Result<(), PipelineError> {
        let path = temp_path("same.bin");
        std::fs::write(&path, b"abc").map_err(|source| PipelineError::Io {
            path: path.clone(),
            source,
        })?;
        let input = File::open(&path).map_err(|source| PipelineError::Io {
            path: path.clone(),
            source,
        })?;
        let output =
            File::options()
                .write(true)
                .open(&path)
                .map_err(|source| PipelineError::Io {
                    path: path.clone(),
                    source,
                })?;
        let Err(err) = validate_fd_pair(&input, &output, &path) else {
            return Err(PipelineError::EmptyOutput(path));
        };
        assert!(
            matches!(&err, PipelineError::Io { source, .. } if source.kind() == io::ErrorKind::InvalidInput),
            "same-FD errors must be Io(InvalidInput), got {err}"
        );
        drop(output);
        assert_eq!(
            std::fs::read(&path).map_err(|source| PipelineError::Io {
                path: path.clone(),
                source,
            })?,
            b"abc"
        );
        std::fs::remove_file(&path).map_err(|source| PipelineError::Io {
            path: path.clone(),
            source,
        })
    }

    #[test]
    fn rejects_directory_handles() -> Result<(), PipelineError> {
        let dir = temp_path("dir");
        std::fs::create_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        let file = File::open(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        let other = temp_path("dir-other.bin");
        std::fs::write(&other, b"x").map_err(|source| PipelineError::Io {
            path: other.clone(),
            source,
        })?;
        let out = File::options()
            .write(true)
            .open(&other)
            .map_err(|source| PipelineError::Io {
                path: other.clone(),
                source,
            })?;
        assert!(reject_dirs(&file, &out));
        drop(file);
        drop(out);
        std::fs::remove_dir(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        std::fs::remove_file(&other).map_err(|source| PipelineError::Io {
            path: other.clone(),
            source,
        })
    }

    #[test]
    fn detects_disabled_image_format_explicitly() {
        assert_eq!(
            image_format_disabled(ImageInputFormat::Jxl),
            (!cfg!(feature = "img-jxl")).then_some("img-jxl")
        );
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn detects_disabled_container_explicitly() {
        assert_eq!(
            container_disabled(VideoContainerFormat::Avi),
            (!cfg!(feature = "container-avi")).then_some("container-avi")
        );
    }

    #[test]
    fn detects_disabled_audio_mode_explicitly() {
        assert_eq!(
            audio_mode_disabled(AudioExecutionMode::CpuAlac),
            (!cfg!(feature = "audio-alac")).then_some("audio-alac")
        );
    }

    #[test]
    fn converts_image_over_fds() -> Result<(), PipelineError> {
        let input_path = temp_path("image-in.png");
        let label_path = temp_path("image-label.png");
        let output_path = temp_path("image-out.png");
        let file = File::create(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let mut encoder = fc_png::Encoder::new(file, 2, 2);
        encoder.set_color(fc_png::ColorType::Rgb);
        encoder.set_depth(fc_png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
        writer
            .write_image_data(&[10_u8; 12])
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
        drop(writer);

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let request = ImageFdRequest {
            item: ImageBatchItem::new(
                label_path.clone(),
                label_path.with_extension("out.png"),
                ImageInputFormat::Png,
                ImageDimensions::new(2, 2).map_err(PipelineError::InvalidDomain)?,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: ImageExecutionMode::CpuPng {
                level: CompressionLevel::Fast,
            },
        };
        let context = ExecutionContext::desktop_default();
        execute_image_fd(&mut input, &output, &request, &context)?;
        assert!(
            std::fs::metadata(&output_path)
                .map_err(|source| PipelineError::Io {
                    path: output_path.clone(),
                    source,
                })?
                .len()
                > 0
        );
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    #[test]
    fn converts_audio_over_fds() -> Result<(), PipelineError> {
        let input_path = temp_path("audio-in.wav");
        let label_path = temp_path("audio-label.wav");
        let output_path = temp_path("audio-out.wav");
        {
            let mut writer = fc_wav::WavWriter::create(
                &input_path,
                fc_wav::WavSpec {
                    channels: 1,
                    sample_rate: 8_000,
                    bits_per_sample: 16,
                    sample_format: fc_wav::SampleFormat::Int,
                },
            )
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
            for sample in 0_i16..100 {
                writer
                    .write_sample(sample)
                    .map_err(|err| PipelineError::EncodeFailed {
                        path: input_path.clone(),
                        reason: err.to_string(),
                    })?;
            }
            writer
                .finalize()
                .map_err(|err| PipelineError::EncodeFailed {
                    path: input_path.clone(),
                    reason: err.to_string(),
                })?;
        }

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(1).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU32::new(8_000).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU16::new(16),
            Some(100),
        )
        .map_err(PipelineError::InvalidDomain)?;
        let request = AudioFdRequest {
            item: AudioBatchItem::new(
                label_path.clone(),
                label_path.with_extension("out.wav"),
                AudioInputFormat::Wav,
                stream,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: AudioExecutionMode::CpuWav,
            options: AudioEncodingOptions::default(),
        };
        let context = ExecutionContext::desktop_default();
        execute_audio_fd(&mut input, &output, &request, &context)?;
        let bytes = std::fs::read(&output_path).map_err(|source| PipelineError::Io {
            path: output_path.clone(),
            source,
        })?;
        assert!(bytes.len() > 44);
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    #[test]
    fn audio_fd_honours_the_callers_scratch_budget() -> Result<(), PipelineError> {
        let input_path = temp_path("audio-budget-in.wav");
        let label_path = temp_path("audio-budget-label.wav");
        let output_path = temp_path("audio-budget-out.wav");
        let sentinel = b"keep this document";
        {
            let mut writer = fc_wav::WavWriter::create(
                &input_path,
                fc_wav::WavSpec {
                    channels: 1,
                    sample_rate: 8_000,
                    bits_per_sample: 16,
                    sample_format: fc_wav::SampleFormat::Int,
                },
            )
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
            for sample in 0_i16..100 {
                writer
                    .write_sample(sample)
                    .map_err(|err| PipelineError::EncodeFailed {
                        path: input_path.clone(),
                        reason: err.to_string(),
                    })?;
            }
            writer
                .finalize()
                .map_err(|err| PipelineError::EncodeFailed {
                    path: input_path.clone(),
                    reason: err.to_string(),
                })?;
        }
        std::fs::write(&output_path, sentinel).map_err(|source| PipelineError::Io {
            path: output_path.clone(),
            source,
        })?;

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(1).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU32::new(8_000).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU16::new(16),
            Some(100),
        )
        .map_err(PipelineError::InvalidDomain)?;
        let request = AudioFdRequest {
            item: AudioBatchItem::new(
                label_path.clone(),
                label_path.with_extension("out.wav"),
                AudioInputFormat::Wav,
                stream,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: AudioExecutionMode::CpuWav,
            options: AudioEncodingOptions::default(),
        };
        let budget = fastconv_domain::ResourceBudget::new(1, 1, 1, 64, 64, false)
            .map_err(PipelineError::InvalidDomain)?;
        let context = ExecutionContext::desktop_default().with_budget(budget);
        let Err(err) = execute_audio_fd(&mut input, &output, &request, &context) else {
            return Err(PipelineError::EncodeFailed {
                path: label_path,
                reason: "audio exceeded a 64-byte scratch budget without failing".to_owned(),
            });
        };
        assert!(
            format!("{err:?}").contains("per-file limit"),
            "expected the budget-limited PCM rejection, got {err}"
        );
        drop(output);
        assert_eq!(
            std::fs::read(&output_path).map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?,
            sentinel
        );
        std::fs::remove_file(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        std::fs::remove_file(&output_path).map_err(|source| PipelineError::Io {
            path: output_path.clone(),
            source,
        })
    }

    #[test]
    fn remuxes_video_over_fds() -> Result<(), PipelineError> {
        use crate::video_container::{
            ContainerMedia, ContainerPacket, ContainerTrack, US_TIMESCALE, mux_video,
        };

        let input_path = temp_path("video-in.mp4");
        let label_path = temp_path("video-label.mp4");
        let output_path = temp_path("video-out.mkv");
        let media = ContainerMedia {
            tracks: vec![ContainerTrack {
                codec: VideoCodec::Vp9,
                width: Some(16),
                height: Some(16),
                channels: None,
                sample_rate: None,
                config: Vec::new(),
                timescale: US_TIMESCALE,
                presentation_edit: None,
                pcm_format: None,
            }],
            packets: vec![ContainerPacket {
                track: 0,
                pts: 0,
                dts: 0,
                duration: 40_000,
                keyframe: true,
                data: vec![0x82, 0x49, 0x83, 0x42, 0x00],
            }],
        };
        {
            let file = File::create(&input_path).map_err(|source| PipelineError::Io {
                path: input_path.clone(),
                source,
            })?;
            mux_video(&file, &input_path, VideoContainerFormat::Mp4, &media)?;
        }

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let streams = vec![VideoStreamInfo::new(
            VideoCodec::Vp9,
            VideoStreamKind::Video,
            Some(16),
            Some(16),
            None,
            None,
            1,
            US_TIMESCALE,
            None,
            None,
        )];
        let request = VideoRemuxFdRequest {
            item: VideoRemuxItem::new(
                label_path.clone(),
                label_path.with_extension("mkv"),
                VideoContainerFormat::Mp4,
                VideoContainerFormat::Mkv,
                streams,
            ),
        };
        let context = ExecutionContext::desktop_default();
        execute_video_remux_fd(&mut input, &output, &request, &context)?;
        assert!(
            std::fs::metadata(&output_path)
                .map_err(|source| PipelineError::Io {
                    path: output_path.clone(),
                    source,
                })?
                .len()
                > 0
        );
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    #[test]
    fn rejects_oversized_remux_input_before_touching_output() -> Result<(), PipelineError> {
        use crate::video_container::US_TIMESCALE;

        let input_path = temp_path("remux-budget-in.mp4");
        let label_path = temp_path("remux-budget-label.mp4");
        let output_path = temp_path("remux-budget-out.mkv");
        let sentinel = b"do not truncate";
        std::fs::write(&input_path, vec![0x5A_u8; 256]).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        std::fs::write(&output_path, sentinel).map_err(|source| PipelineError::Io {
            path: output_path.clone(),
            source,
        })?;

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let streams = vec![VideoStreamInfo::new(
            VideoCodec::Vp9,
            VideoStreamKind::Video,
            Some(16),
            Some(16),
            None,
            None,
            1,
            US_TIMESCALE,
            None,
            None,
        )];
        let request = VideoRemuxFdRequest {
            item: VideoRemuxItem::new(
                label_path.clone(),
                label_path.with_extension("mkv"),
                VideoContainerFormat::Mp4,
                VideoContainerFormat::Mkv,
                streams,
            ),
        };
        let budget = fastconv_domain::ResourceBudget::new(1, 1, 1, 64, 64, false)
            .map_err(PipelineError::InvalidDomain)?;
        let context = ExecutionContext::desktop_default().with_budget(budget);
        let Err(err) = execute_video_remux_fd(&mut input, &output, &request, &context) else {
            return Err(PipelineError::RemuxFailed {
                path: label_path,
                reason: "oversized input was accepted despite a 64-byte budget".to_owned(),
            });
        };
        assert!(
            matches!(
                &err,
                PipelineError::RemuxFailed { reason, .. }
                    if reason.contains("scratch budget") && reason.contains("256")
            ),
            "expected a budget RemuxFailed, got {err}"
        );
        drop(output);
        assert_eq!(
            std::fs::read(&output_path).map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?,
            sentinel
        );
        std::fs::remove_file(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        std::fs::remove_file(&output_path).map_err(|source| PipelineError::Io {
            path: output_path.clone(),
            source,
        })
    }

    #[cfg(feature = "img-tiff")]
    #[test]
    fn converts_png_to_tiff_over_fds() -> Result<(), PipelineError> {
        use fastconv_domain::TiffCompression;

        let input_path = temp_path("png-to-tiff-in.png");
        let label_path = temp_path("png-to-tiff-label.png");
        let output_path = temp_path("png-to-tiff-out.tiff");
        {
            let file = File::create(&input_path).map_err(|source| PipelineError::Io {
                path: input_path.clone(),
                source,
            })?;
            let mut encoder = fc_png::Encoder::new(file, 2, 2);
            encoder.set_color(fc_png::ColorType::Rgb);
            encoder.set_depth(fc_png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|err| PipelineError::EncodeFailed {
                    path: input_path.clone(),
                    reason: err.to_string(),
                })?;
            writer
                .write_image_data(&[10_u8; 12])
                .map_err(|err| PipelineError::EncodeFailed {
                    path: input_path.clone(),
                    reason: err.to_string(),
                })?;
        }

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let request = ImageFdRequest {
            item: ImageBatchItem::new(
                label_path.clone(),
                label_path.with_extension("tiff"),
                ImageInputFormat::Png,
                ImageDimensions::new(2, 2).map_err(PipelineError::InvalidDomain)?,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: ImageExecutionMode::CpuTiff {
                compression: TiffCompression::DEFAULT,
            },
        };
        let context = ExecutionContext::desktop_default();
        execute_image_fd(&mut input, &output, &request, &context)?;
        let bytes = std::fs::read(&output_path).map_err(|source| PipelineError::Io {
            path: output_path.clone(),
            source,
        })?;
        assert!(bytes.len() > 8, "TIFF output must be non-empty");
        assert!(
            bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*"),
            "output is not a valid TIFF: {:?}",
            &bytes[..bytes.len().min(4)]
        );
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    #[cfg(not(feature = "audio-aiff"))]
    #[test]
    fn rejects_compiled_out_aiff_input() -> Result<(), PipelineError> {
        let input_path = temp_path("aiff-in.aiff");
        let label_path = temp_path("aiff-label.aiff");
        let output_path = temp_path("aiff-out.wav");
        std::fs::write(&input_path, b"FORM\0\0\0\0").map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(1).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU32::new(8_000).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU16::new(16),
            Some(100),
        )
        .map_err(PipelineError::InvalidDomain)?;
        let request = AudioFdRequest {
            item: AudioBatchItem::new(
                label_path.clone(),
                label_path.with_extension("wav"),
                AudioInputFormat::Aiff,
                stream,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: AudioExecutionMode::CpuWav,
            options: AudioEncodingOptions::default(),
        };
        let context = ExecutionContext::desktop_default();
        let err = match execute_audio_fd(&mut input, &output, &request, &context) {
            Ok(()) => {
                return Err(PipelineError::DecodeFailed {
                    path: label_path,
                    reason: "AIFF input was accepted despite audio-aiff being compiled out"
                        .to_owned(),
                });
            }
            Err(err) => err,
        };
        assert!(
            matches!(
                err,
                PipelineError::FeatureDisabled {
                    feature: "audio-aiff",
                    ..
                }
            ),
            "expected FeatureDisabled(audio-aiff), got {err}"
        );
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    fn read_png_dimensions(path: &Path) -> Result<(u32, u32), PipelineError> {
        let decoder = fc_png::Decoder::new(std::io::BufReader::new(File::open(path).map_err(
            |source| PipelineError::Io {
                path: path.to_path_buf(),
                source,
            },
        )?));
        let reader = decoder
            .read_info()
            .map_err(|err| PipelineError::DecodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        Ok((reader.info().width, reader.info().height))
    }

    #[test]
    fn converts_image_over_fds_with_a_spatial_filter() -> Result<(), PipelineError> {
        use crate::filter_hook::tests::TargetFilter;

        let input_path = temp_path("filtered-image-in.png");
        let label_path = temp_path("filtered-image-label.png");
        let output_path = temp_path("filtered-image-out.png");
        let file = File::create(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let mut encoder = fc_png::Encoder::new(file, 4, 4);
        encoder.set_color(fc_png::ColorType::Rgb);
        encoder.set_depth(fc_png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
        writer
            .write_image_data(&[7_u8; 4 * 4 * 3])
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
        drop(writer);

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let request = ImageFdRequest {
            item: ImageBatchItem::new(
                label_path.clone(),
                label_path.with_extension("out.png"),
                ImageInputFormat::Png,
                ImageDimensions::new(4, 4).map_err(PipelineError::InvalidDomain)?,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: ImageExecutionMode::CpuPng {
                level: CompressionLevel::Fast,
            },
        };
        let context = ExecutionContext::desktop_default();
        execute_image_fd_with_filter(
            &mut input,
            &output,
            &request,
            &TargetFilter {
                width: 2,
                height: 2,
            },
            &context,
        )?;
        assert_eq!(read_png_dimensions(&output_path)?, (2, 2));
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    /// Test PCM filter that halves every sample.
    struct HalveFilter;

    impl crate::filter_hook::AudioPcmFilter for HalveFilter {
        type State = ();

        fn is_active(&self) -> bool {
            true
        }

        fn new_state(
            &self,
            _sample_rate: u32,
            _channels: u16,
            _speed_override: Option<f64>,
        ) -> Result<Self::State, PipelineError> {
            Ok(())
        }

        fn push(
            &self,
            _state: &mut Self::State,
            pcm: &[f32],
            out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            out.extend(pcm.iter().map(|sample| sample * 0.5));
            Ok(())
        }

        fn finish(
            &self,
            _state: &mut Self::State,
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }
    }

    #[test]
    fn converts_audio_over_fds_with_a_pcm_filter() -> Result<(), PipelineError> {
        let input_path = temp_path("filtered-audio-in.wav");
        let label_path = temp_path("filtered-audio-label.wav");
        let output_path = temp_path("filtered-audio-out.wav");
        {
            let mut writer = fc_wav::WavWriter::create(
                &input_path,
                fc_wav::WavSpec {
                    channels: 1,
                    sample_rate: 8_000,
                    bits_per_sample: 16,
                    sample_format: fc_wav::SampleFormat::Int,
                },
            )
            .map_err(|err| PipelineError::EncodeFailed {
                path: input_path.clone(),
                reason: err.to_string(),
            })?;
            for sample in 0_i16..100 {
                writer
                    .write_sample(sample)
                    .map_err(|err| PipelineError::EncodeFailed {
                        path: input_path.clone(),
                        reason: err.to_string(),
                    })?;
            }
            writer
                .finalize()
                .map_err(|err| PipelineError::EncodeFailed {
                    path: input_path.clone(),
                    reason: err.to_string(),
                })?;
        }

        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(1).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU32::new(8_000).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU16::new(16),
            Some(100),
        )
        .map_err(PipelineError::InvalidDomain)?;
        let request = AudioFdRequest {
            item: AudioBatchItem::new(
                label_path.clone(),
                label_path.with_extension("out.wav"),
                AudioInputFormat::Wav,
                stream,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: AudioExecutionMode::CpuWav,
            options: AudioEncodingOptions::default(),
        };
        let context = ExecutionContext::desktop_default();
        execute_audio_fd_with_filter(&mut input, &output, &request, &HalveFilter, &context)?;
        drop(output);
        let mut reader =
            fc_wav::WavReader::open(&output_path).map_err(|err| PipelineError::DecodeFailed {
                path: output_path.clone(),
                reason: err.to_string(),
            })?;
        let samples: Vec<i16> = reader
            .samples::<i16>()
            .map(|sample| sample.unwrap_or(0))
            .collect();
        assert_eq!(samples.len(), 100);
        assert_eq!(samples.iter().copied().max().unwrap_or(0), 50);
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok(())
    }

    /// Test PCM filter that fails unless it is created with `expected` channels.
    ///
    /// This pins the FD stage order: a downmix must happen before the filter and
    /// an upmix after it, exactly like the batch `convert_item` path.
    struct ExpectChannelsFilter {
        expected: u16,
    }

    impl crate::filter_hook::AudioPcmFilter for ExpectChannelsFilter {
        type State = ();

        fn is_active(&self) -> bool {
            true
        }

        fn new_state(
            &self,
            _sample_rate: u32,
            channels: u16,
            _speed_override: Option<f64>,
        ) -> Result<Self::State, PipelineError> {
            if channels != self.expected {
                return Err(PipelineError::AudioFilterFailed {
                    reason: format!("filter saw {channels} channels, expected {}", self.expected),
                });
            }
            Ok(())
        }

        fn push(
            &self,
            _state: &mut Self::State,
            pcm: &[f32],
            out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            out.extend_from_slice(pcm);
            Ok(())
        }

        fn finish(
            &self,
            _state: &mut Self::State,
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }
    }

    fn write_test_wav(path: &Path, channels: u16, frames: usize) -> Result<(), PipelineError> {
        let mut writer = fc_wav::WavWriter::create(
            path,
            fc_wav::WavSpec {
                channels,
                sample_rate: 8_000,
                bits_per_sample: 16,
                sample_format: fc_wav::SampleFormat::Int,
            },
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        for frame in 0..frames {
            for channel in 0..usize::from(channels) {
                let sample = i16::try_from(frame * 10 + channel).unwrap_or(i16::MAX);
                writer
                    .write_sample(sample)
                    .map_err(|err| PipelineError::EncodeFailed {
                        path: path.to_path_buf(),
                        reason: err.to_string(),
                    })?;
            }
        }
        writer
            .finalize()
            .map_err(|err| PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        Ok(())
    }

    fn channel_override_options(channels: u16) -> Result<AudioEncodingOptions, PipelineError> {
        AudioEncodingOptions::new(
            fastconv_domain::AudioOutputFormat::Wav,
            fastconv_domain::AudioRateControl::Default,
            None,
            Some(
                fastconv_domain::AudioOptionChannels::new(channels)
                    .map_err(PipelineError::InvalidDomain)?,
            ),
            None,
        )
        .map_err(PipelineError::InvalidDomain)
    }

    fn run_audio_fd_with_filter(
        name: &str,
        input_channels: u16,
        options: AudioEncodingOptions,
        filter: &ExpectChannelsFilter,
    ) -> Result<(fc_wav::WavSpec, usize), PipelineError> {
        let input_path = temp_path(&format!("{name}-in.wav"));
        let label_path = temp_path(&format!("{name}-label.wav"));
        let output_path = temp_path(&format!("{name}-out.wav"));
        write_test_wav(&input_path, input_channels, 100)?;
        let mut input = File::open(&input_path).map_err(|source| PipelineError::Io {
            path: input_path.clone(),
            source,
        })?;
        let output = File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&output_path)
            .map_err(|source| PipelineError::Io {
                path: output_path.clone(),
                source,
            })?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(input_channels).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU32::new(8_000).ok_or(PipelineError::WorkerPanicked)?,
            NonZeroU16::new(16),
            Some(100),
        )
        .map_err(PipelineError::InvalidDomain)?;
        let request = AudioFdRequest {
            item: AudioBatchItem::new(
                label_path.clone(),
                label_path.with_extension("out.wav"),
                AudioInputFormat::Wav,
                stream,
            )
            .map_err(PipelineError::InvalidDomain)?,
            mode: AudioExecutionMode::CpuWav,
            options,
        };
        let context = ExecutionContext::desktop_default();
        execute_audio_fd_with_filter(&mut input, &output, &request, filter, &context)?;
        drop(output);
        let mut reader =
            fc_wav::WavReader::open(&output_path).map_err(|err| PipelineError::DecodeFailed {
                path: output_path.clone(),
                reason: err.to_string(),
            })?;
        let spec = reader.spec();
        let sample_count = reader.samples::<i16>().count();
        let _ = std::fs::remove_file(&input_path);
        let _ = std::fs::remove_file(&output_path);
        Ok((spec, sample_count))
    }

    #[test]
    fn audio_fd_downmixes_before_filtering() -> Result<(), PipelineError> {
        // Stereo source, mono override: the filter must see the downmixed mono
        // stream, so a filter that rejects anything but one channel succeeds
        // only when the downmix runs first.
        let (spec, samples) = run_audio_fd_with_filter(
            "downmix-filter",
            2,
            channel_override_options(1)?,
            &ExpectChannelsFilter { expected: 1 },
        )?;
        assert_eq!(spec.channels, 1);
        assert_eq!(samples, 100);
        Ok(())
    }

    #[test]
    fn audio_fd_upmixes_after_filtering() -> Result<(), PipelineError> {
        // Mono source, stereo override: the filter must still see mono and the
        // upmix happens after resampling, so the output carries two channels.
        let (spec, samples) = run_audio_fd_with_filter(
            "upmix-filter",
            1,
            channel_override_options(2)?,
            &ExpectChannelsFilter { expected: 1 },
        )?;
        assert_eq!(spec.channels, 2);
        assert_eq!(samples, 200);
        Ok(())
    }
}
