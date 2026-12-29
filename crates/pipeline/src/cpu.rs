use std::io::{self, BufWriter, Seek, Write};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;

use fastconv_domain::{
    ChromaSubsampling, CompressionLevel, ExecutionPlan, HardwareBackend, ImageBatchItem,
    ImageBatchPlan, ImageCompression, ImageConversionReport, ImageQuality, ResourceBudget,
    TiffCompression,
};
use fc_jpeg_enc::{
    ChromaSubsamplingMethod, ColorType as JpegColorType, Encoder as JpegEncoder, ImageBuffer,
    JpegColorType as PlanarColorType, SamplingFactor,
};
#[cfg(feature = "img-jxl")]
use fc_jxl_enc::{
    EncodeConfig, EncodeError as JxlEncodeError, PixelFormat as JxlPixelFormat, Speed,
    distance_from_quality, encode_modular, encode_vardct,
};
#[cfg(feature = "img-tiff")]
use fc_tiff::encoder::{
    Compression as TiffEncoderCompression, DeflateLevel, TiffEncoder, colortype,
};
#[cfg(feature = "img-tiff")]
use fc_tiff::tags::{ExtraSamples, Predictor, Tag};
use fc_yuv::{
    BufferStoreMut, YuvConversionMode, YuvPlanarImageMut, YuvRange, YuvStandardMatrix,
    rgb_to_yuv444, rgba_to_yuv444,
};

use fc_webp::{EncodeRequest, LosslessConfig, LossyConfig, PixelLayout};

use crate::PipelineError;
use crate::avif::{AvifEncodeRequest, encode_avif_into};
use crate::bmp::{BmpFrameScratch, encode_bmp_into_frame, prepare_bmp_in_place};
use crate::decode::{
    DecodeTargetHint, DecodedFrameMeta, DecodedPixelFormat, decode_image_into,
    precreate_target_directories,
};
use crate::filter_hook::{PackedSource, SpatialFilter};
use crate::gif::encode_gif_into;
#[cfg(any(feature = "img-heic-dec", feature = "img-heic-enc"))]
use crate::heic::encode_heic_into;
#[cfg(feature = "img-ico")]
use crate::ico::encode_ico_into;
use crate::observer::{ExecutionContext, ExecutionObserver, ProgressReporter, ThrottledProgress};
use crate::pnm::encode_pnm_to_writer;
use crate::qoi::encode_qoi_into;
use crate::staging::StagingTarget;

#[cfg(not(any(feature = "img-heic-dec", feature = "img-heic-enc")))]
fn encode_heic_into(
    target: &Path,
    _quality: ImageQuality,
    _threads: usize,
    _pixels: &[u8],
    _decoded: DecodedFrameMeta,
    _aux_buf: &mut Vec<u8>,
) -> Result<Vec<u8>, PipelineError> {
    Err(PipelineError::feature_disabled(
        target,
        "HEIC encoding",
        "img-heic-enc",
    ))
}

#[cfg(not(feature = "img-ico"))]
fn encode_ico_into(
    target: &Path,
    _pixels: &[u8],
    _decoded: DecodedFrameMeta,
    _encoded_buf: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    Err(PipelineError::feature_disabled(
        target,
        "ICO encoding",
        "img-ico",
    ))
}

const STREAM_IO_BUF_BYTES: usize = 512 * 1024;
const PNG_IDAT_CHUNK_BYTES: usize = 256 * 1024;
// The worker's reusable TIFF sink is capped so a batch of large uncompressed
// images cannot pin one full encoded copy per worker. 2x the decoded bytes is
// a conservative worst case for PackBits/LZW expansion.
#[cfg(feature = "img-tiff")]
const MAX_TIFF_BUFFERED_BYTES: usize = 128 * 1024 * 1024;
#[cfg(feature = "img-tiff")]
const TIFF_ENCODE_OVERHEAD_BOUND: usize = 1024 * 1024;

/// Pixel count at or above which a mobile (performance-core) budget treats a
/// frame as 4K-class (3840x2160 = 8,294,400 px). Desktop budgets never apply
/// the mobile 4K cap.
pub(crate) const MOBILE_4K_PIXEL_THRESHOLD: u64 = 8_000_000;
/// Worker/inner-thread ceiling for mobile 4K-class heavy (AVIF/JXL/HEIC)
/// encodes, regardless of how many workers an 8+ GiB phone budget allows.
pub(crate) const MOBILE_4K_MAX_WORKERS: usize = 2;

/// Single source of the mobile 4K worker cap shared by still-image encoding,
/// frame extraction and animated AVIF/JXL/HEIC encoding.
///
/// A mobile (performance-core) budget working on 4K-class pixels is pinned to
/// [`MOBILE_4K_MAX_WORKERS`]; every other case (including all desktop budgets)
/// keeps `cap`. The result is never zero because some encoders read a zero
/// thread count as "use all cores".
pub(crate) fn heavy_worker_cap(budget: &ResourceBudget, pixels: u64, cap: usize) -> usize {
    if budget.prefer_performance_cores() && pixels >= MOBILE_4K_PIXEL_THRESHOLD {
        cap.clamp(1, MOBILE_4K_MAX_WORKERS)
    } else {
        cap.max(1)
    }
}

fn dimensions_pixels(width: u32, height: u32) -> u64 {
    u64::from(width) * u64::from(height)
}

fn batch_max_pixels(items: &[ImageBatchItem]) -> u64 {
    items.iter().fold(0, |max, item| {
        let dims = item.dimensions();
        max.max(dimensions_pixels(dims.width().get(), dims.height().get()))
    })
}

/// Concrete CPU execution backend entry point.
///
/// # Errors
///
/// Returns [`PipelineError::BackendNotImplemented`] until video/audio CPU transcoding
/// is integrated.
pub const fn execute(_plan: &ExecutionPlan) -> Result<(), PipelineError> {
    Err(PipelineError::BackendNotImplemented(HardwareBackend::Cpu))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpuImageEncoder {
    Webp {
        compression: ImageCompression,
        level: CompressionLevel,
    },
    Jpeg {
        quality: ImageQuality,
        chroma: ChromaSubsampling,
    },
    Png {
        level: CompressionLevel,
    },
    Bmp,
    Qoi,
    Tiff {
        compression: TiffCompression,
    },
    Jxl {
        compression: ImageCompression,
        level: CompressionLevel,
    },
    Avif {
        quality: ImageQuality,
        level: CompressionLevel,
        chroma: ChromaSubsampling,
        threads: usize,
    },
    Gif,
    Ico,
    Pnm,
    Heic {
        quality: ImageQuality,
    },
}

struct CountingWriter<W> {
    inner: W,
    bytes_written: u64,
    first_error: Option<io::Error>,
}

impl<W> CountingWriter<W> {
    const fn new(inner: W) -> Self {
        Self {
            inner,
            bytes_written: 0,
            first_error: None,
        }
    }

    fn record_error(&mut self, err: &io::Error) {
        if self.first_error.is_none() {
            self.first_error = Some(io::Error::new(err.kind(), err.to_string()));
        }
    }

    fn take_error(&mut self) -> Option<io::Error> {
        self.first_error.take()
    }
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(ref err) = self.first_error {
            return Err(io::Error::new(err.kind(), err.to_string()));
        }
        match self.inner.write(buf) {
            Ok(0) if !buf.is_empty() => {
                let err = io::Error::new(io::ErrorKind::WriteZero, "failed to write whole buffer");
                self.record_error(&err);
                Err(err)
            }
            Ok(written) => {
                self.bytes_written = self
                    .bytes_written
                    .saturating_add(u64::try_from(written).unwrap_or(u64::MAX));
                Ok(written)
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => Err(err),
            Err(err) => {
                self.record_error(&err);
                Err(err)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(ref err) = self.first_error {
            return Err(io::Error::new(err.kind(), err.to_string()));
        }
        match self.inner.flush() {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => Err(err),
            Err(err) => {
                self.record_error(&err);
                Err(err)
            }
        }
    }
}

struct WorkerScratch {
    file_bytes: Vec<u8>,
    pixel_buf: Vec<u8>,
    encoded_buf: Vec<u8>,
    aux_buf: Vec<u8>,
    bmp_frame: BmpFrameScratch,
    /// Reusable destination for an active packed spatial filter.
    filter_buf: Vec<u8>,
}

impl WorkerScratch {
    const fn new() -> Self {
        Self {
            file_bytes: Vec::new(),
            pixel_buf: Vec::new(),
            encoded_buf: Vec::new(),
            aux_buf: Vec::new(),
            bmp_frame: BmpFrameScratch::new(),
            filter_buf: Vec::new(),
        }
    }
}

/// Rejects an active filter whose private scratch cannot fit the caller's
/// budget before any target directory is created. An inactive filter keeps the
/// historical zero-cost path.
fn enforce_spatial_workspace_budget<F: SpatialFilter>(
    items: &[ImageBatchItem],
    filter: &F,
    scratch_cap: u64,
) -> Result<(), PipelineError> {
    if !filter.is_active() {
        return Ok(());
    }
    for item in items {
        let src_width = item.dimensions().width().get();
        let src_height = item.dimensions().height().get();
        let (dst_width, dst_height) = filter.target_dimensions(src_width, src_height)?;
        let workspace = filter.workspace_bytes(src_width, src_height, dst_width, dst_height);
        if workspace > scratch_cap {
            return Err(PipelineError::SpatialFilterFailed {
                reason: format!(
                    "spatial filter needs {workspace} scratch bytes, exceeding the {scratch_cap}-byte budget"
                ),
            });
        }
    }
    Ok(())
}

/// Converts every validated PNG/JPEG item in `plan` into the selected CPU output format in
/// parallel across CPU workers using reusable per-thread scratch buffers, applying the
/// caller-provided spatial filter to each decoded image.
///
/// # Errors
///
/// Returns [`PipelineError`] if creating output directories, decoding inputs, filtering,
/// encoding outputs, or writing files fails.
/// Budget- and observer-aware image batch execution.
///
/// Desktop budgets reproduce the historical 8-worker heavy cap exactly; a
/// mobile budget also caps light formats and inner encoder threads so no
/// secondary hard-coded cap can exceed the caller's limit.
pub(crate) fn execute_cpu_image_batch_with_context<F: SpatialFilter, O: ExecutionObserver>(
    plan: &ImageBatchPlan,
    encoder: CpuImageEncoder,
    filter: &F,
    ctx: &ExecutionContext<'_, O>,
) -> Result<ImageConversionReport, PipelineError> {
    ctx.check_cancelled()?;
    let items = plan.items();
    let Some(first_item) = items.first() else {
        return Err(PipelineError::EmptyOutput(PathBuf::new()));
    };
    enforce_spatial_workspace_budget(items, filter, ctx.budget.max_scratch_bytes().get())?;
    precreate_target_directories(items)?;

    // Heavy 4K encoders can otherwise allocate several gigabytes of working
    // state across all worker threads. Keep lightweight formats on the full
    // worker set on desktop; a performance-core budget caps every pool.
    let effective_workers = plan.effective_workers().get();
    // Inner threading draws from the configured budget, not the item-capped
    // worker count, so a small batch of heavy images still uses idle cores.
    let configured_workers = plan.worker_threads().get();
    let budget_cap = ctx.budget.max_heavy_image_workers().get();
    // A caller-supplied heavy-format cap applies on every preset: a desktop
    // budget tightened via `with_max_heavy_image_workers` must not fall back to
    // the historical 8-worker literal. The desktop default itself is 8.
    // Lightweight formats stay uncapped on desktop so throughput matches the
    // pre-budget path; only a performance-core budget caps their pool.
    // A mobile budget with any 4K-class item additionally pins heavy
    // AVIF/JXL/HEIC workers and inner threads to at most 2; desktop budgets
    // (`prefer_performance_cores() == false`) hit [`heavy_worker_cap`]'s
    // identity branch and keep `budget_cap` exactly.
    let heavy_cap = heavy_worker_cap(&ctx.budget, batch_max_pixels(items), budget_cap);
    let inner_cap = heavy_cap;
    let (worker_count, inner_threads) = match encoder {
        CpuImageEncoder::Jxl { .. } => {
            let count = configured_workers.min(items.len()).clamp(1, heavy_cap);
            let inner = (configured_workers / count).clamp(1, inner_cap);
            (count, inner)
        }
        CpuImageEncoder::Avif { .. } => {
            // Prefer image-level parallelism up to the cap so rav1e avoids
            // per-image Rayon pool creation and tile-sync overhead on batches,
            // while small batches assign remaining cores to inner tile threads.
            let count = configured_workers.min(items.len()).clamp(1, heavy_cap);
            let inner = (configured_workers / count).clamp(1, inner_cap);
            (count, inner)
        }
        CpuImageEncoder::Heic { .. } => {
            // Cap concurrent image workers so HEVC tile state plus the RGB/RGBA
            // scratch buffers of a 4K batch stay below the unified limit.
            let count = configured_workers.min(items.len()).clamp(1, heavy_cap);
            let inner = (configured_workers / count).clamp(1, inner_cap);
            (count, inner)
        }
        _ => {
            let count = if ctx.budget.prefer_performance_cores() {
                effective_workers.min(budget_cap).max(1)
            } else {
                effective_workers
            };
            (count, 1)
        }
    };
    let worker_threads = NonZeroUsize::new(worker_count).unwrap_or(NonZeroUsize::MIN);
    let files_converted = NonZeroUsize::new(items.len())
        .ok_or_else(|| PipelineError::EmptyOutput(first_item.target().to_path_buf()))?;

    let reporter = ProgressReporter::from_context(ctx);
    let total = u64::try_from(items.len()).unwrap_or(u64::MAX);
    // A single-file conversion with a live observer reports intra-image
    // stages on a 0..=100 scale; batches keep one report per finished item.
    // An inactive observer never constructs the sink, so benchmark and CLI
    // paths keep their exact historical code path.
    let intra_progress = (items.len() == 1 && ctx.observer.is_active())
        .then(|| ThrottledProgress::new(&reporter, 100));
    // BMP frames are prepared in parallel but committed one at a time: concurrent
    // 25 MiB writes thrash the filesystem and erase the gains from parallel decoding.
    let bmp_write_lock = Mutex::new(());
    let (total_input, total_output) = if worker_threads.get() == 1 || items.len() == 1 {
        execute_sequential(
            items,
            encoder,
            inner_threads,
            &bmp_write_lock,
            filter,
            ctx,
            &reporter,
            total,
            intra_progress.as_ref(),
        )?
    } else {
        execute_parallel(
            items,
            encoder,
            worker_threads.get(),
            inner_threads,
            &bmp_write_lock,
            filter,
            ctx,
            &reporter,
            total,
        )?
    };

    let input_nz = NonZeroU64::new(total_input)
        .ok_or_else(|| PipelineError::EmptyOutput(first_item.source().to_path_buf()))?;
    let output_nz = NonZeroU64::new(total_output)
        .ok_or_else(|| PipelineError::EmptyOutput(first_item.target().to_path_buf()))?;

    Ok(ImageConversionReport::new(
        files_converted,
        input_nz,
        output_nz,
        worker_threads,
        HardwareBackend::Cpu,
        None,
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "the worker loop needs the plan items, encoder, thread budgets, filter state, observer and progress gate together"
)]
fn execute_sequential<F: SpatialFilter, O: ExecutionObserver>(
    items: &[ImageBatchItem],
    encoder: CpuImageEncoder,
    jxl_inner_threads: usize,
    bmp_write_lock: &Mutex<()>,
    filter: &F,
    ctx: &ExecutionContext<'_, O>,
    reporter: &ProgressReporter<'_, O>,
    total: u64,
    intra: Option<&ThrottledProgress<'_, O>>,
) -> Result<(u64, u64), PipelineError> {
    let mut scratch = WorkerScratch::new();
    let mut filter_state = filter.new_state_with_max_bytes(ctx.budget.max_scratch_bytes_usize());
    let mut total_in = 0_u64;
    let mut total_out = 0_u64;

    for (index, item) in items.iter().enumerate() {
        ctx.check_cancelled()?;
        let (in_bytes, out_bytes) = convert_single_item(
            item,
            encoder,
            &mut scratch,
            jxl_inner_threads,
            bmp_write_lock,
            filter,
            &mut filter_state,
            ctx,
            intra,
        )?;
        total_in = total_in.saturating_add(in_bytes);
        total_out = total_out.saturating_add(out_bytes);
        // Intra-image progress already reached its final value: a trailing
        // item-level report would regress the visible bar.
        if intra.is_some_and(ThrottledProgress::finish) {
            continue;
        }
        reporter.report(u64::try_from(index + 1).unwrap_or(u64::MAX), Some(total));
    }

    Ok((total_in, total_out))
}

#[allow(
    clippy::too_many_arguments,
    reason = "the parallel loop needs items, worker budgets, filter state, observer and progress gate together"
)]
fn execute_parallel<F: SpatialFilter, O: ExecutionObserver>(
    items: &[ImageBatchItem],
    encoder: CpuImageEncoder,
    worker_count: usize,
    inner_threads: usize,
    bmp_write_lock: &Mutex<()>,
    filter: &F,
    ctx: &ExecutionContext<'_, O>,
    reporter: &ProgressReporter<'_, O>,
    total: u64,
) -> Result<(u64, u64), PipelineError> {
    let next_index = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let total_in = AtomicU64::new(0);
    let total_out = AtomicU64::new(0);
    let completed = AtomicU64::new(0);

    let results: Vec<Result<(), PipelineError>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(scope.spawn(|| -> Result<(), PipelineError> {
                let mut scratch = WorkerScratch::new();
                let mut filter_state =
                    filter.new_state_with_max_bytes(ctx.budget.max_scratch_bytes_usize());
                while !failed.load(Ordering::Relaxed) {
                    ctx.check_cancelled()?;
                    let index = next_index.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    match convert_single_item(
                        item,
                        encoder,
                        &mut scratch,
                        inner_threads,
                        bmp_write_lock,
                        filter,
                        &mut filter_state,
                        ctx,
                        None,
                    ) {
                        Ok((in_bytes, out_bytes)) => {
                            total_in.fetch_add(in_bytes, Ordering::Relaxed);
                            total_out.fetch_add(out_bytes, Ordering::Relaxed);
                            // Report actual completions, not the claimed queue
                            // position: a later image can finish first and the
                            // observer must not see the total prematurely.
                            let done = completed.fetch_add(1, Ordering::Relaxed).saturating_add(1);
                            reporter.report(done, Some(total));
                        }
                        Err(err) => {
                            failed.store(true, Ordering::Relaxed);
                            return Err(err);
                        }
                    }
                }
                Ok(())
            }));
        }

        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or(Err(PipelineError::WorkerPanicked)))
            .collect()
    });

    for result in results {
        result?;
    }

    Ok((
        total_in.load(Ordering::Relaxed),
        total_out.load(Ordering::Relaxed),
    ))
}

pub(crate) struct EncodeBuffers<'a> {
    pub(crate) encoded: &'a mut Vec<u8>,
    pub(crate) aux: &'a mut Vec<u8>,
    pub(crate) bmp_frame: &'a mut BmpFrameScratch,
}

/// Shared encoder dispatch for both still-image conversion and frame
/// extraction. Every format funnels through this one helper so the two commands
/// exercise byte-for-byte identical, battle-tested encoder code.
// One shared dispatch takes the target, source, encoder mode, pixels, decoded
// metadata, reusable buffers, inner thread count, and the BMP write lock: all
// eight are required by at least one of the twelve encoder backends.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one shared dispatch covers twelve encoder backends including their FeatureDisabled arms"
)]
pub(crate) fn encode_frame_pixels<O: ExecutionObserver>(
    target: &Path,
    source: &Path,
    encoder: CpuImageEncoder,
    pixels: &mut [u8],
    decoded: DecodedFrameMeta,
    buffers: &mut EncodeBuffers<'_>,
    encode_threads: usize,
    bmp_write_lock: &Mutex<()>,
    observer: &O,
) -> Result<u64, PipelineError> {
    // Step 1 of the publish protocol: never start an encode the caller has
    // already cancelled. Step 2 is the check immediately before each commit.
    if observer.is_cancelled() {
        return Err(PipelineError::Cancelled);
    }
    match encoder {
        CpuImageEncoder::Webp { compression, level } => {
            buffers.encoded.clear();
            encode_webp_into(target, compression, level, pixels, decoded, buffers.encoded)?;
            write_encoded_buffer(target, observer, buffers.encoded)
        }
        CpuImageEncoder::Jpeg { quality, chroma } => {
            buffers.encoded.clear();
            encode_jpeg_into(
                target,
                source,
                quality,
                chroma,
                pixels,
                decoded,
                buffers.aux,
                buffers.encoded,
            )?;
            write_encoded_buffer(target, observer, buffers.encoded)
        }
        CpuImageEncoder::Qoi => {
            buffers.encoded.clear();
            encode_qoi_into(target, pixels, decoded, buffers.encoded)?;
            write_encoded_buffer(target, observer, buffers.encoded)
        }
        CpuImageEncoder::Png { level } => {
            encode_png_streaming(target, pixels, decoded, level, observer, None)
        }
        CpuImageEncoder::Bmp => encode_bmp_streaming(
            target,
            pixels,
            decoded,
            buffers.bmp_frame,
            buffers.aux,
            bmp_write_lock,
            observer,
        ),
        #[cfg(feature = "img-tiff")]
        CpuImageEncoder::Tiff { compression } => encode_tiff_streaming(
            target,
            compression,
            pixels,
            decoded,
            buffers.aux,
            buffers.encoded,
            observer,
        ),
        #[cfg(not(feature = "img-tiff"))]
        CpuImageEncoder::Tiff { .. } => Err(PipelineError::feature_disabled(
            target,
            "TIFF encoding",
            "img-tiff",
        )),
        #[cfg(feature = "img-jxl")]
        CpuImageEncoder::Jxl { compression, level } => {
            let jxl_output =
                encode_jxl_into(target, compression, level, pixels, decoded, encode_threads)?;
            write_encoded_buffer(target, observer, &jxl_output)
        }
        #[cfg(not(feature = "img-jxl"))]
        CpuImageEncoder::Jxl { .. } => Err(PipelineError::feature_disabled(
            target,
            "JPEG XL encoding",
            "img-jxl",
        )),
        CpuImageEncoder::Avif {
            quality,
            level,
            chroma,
            threads,
        } => {
            buffers.encoded.clear();
            encode_avif_into(AvifEncodeRequest {
                target,
                quality,
                level,
                chroma,
                threads: threads.max(encode_threads),
                pixels,
                decoded,
                encoded_buf: buffers.encoded,
            })?;
            write_encoded_buffer(target, observer, buffers.encoded)
        }
        CpuImageEncoder::Gif => {
            buffers.encoded.clear();
            encode_gif_into(target, pixels, decoded, buffers.aux, buffers.encoded)?;
            write_encoded_buffer(target, observer, buffers.encoded)
        }
        CpuImageEncoder::Ico => {
            buffers.encoded.clear();
            encode_ico_into(target, pixels, decoded, buffers.encoded)?;
            write_encoded_buffer(target, observer, buffers.encoded)
        }
        CpuImageEncoder::Pnm => {
            encode_pnm_streaming(target, pixels, decoded, buffers.aux, observer)
        }
        CpuImageEncoder::Heic { quality } => encode_heic_streaming(
            target,
            quality,
            encode_threads,
            pixels,
            decoded,
            buffers.aux,
            observer,
        ),
    }
}

/// Encodes one decoded image directly into a caller-owned seekable writer.
///
/// The FD execution boundary uses this instead of the path/staging API so it
/// never creates a temporary file and never touches `std::env::temp_dir()`.
/// Every format reuses the same encoder helpers as the path-based pipeline.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one shared writer sink covers twelve encoder backends including their FeatureDisabled arms"
)]
pub(crate) fn encode_image_to_writer<W: Write + Seek, O: ExecutionObserver>(
    target: &Path,
    source: &Path,
    encoder: CpuImageEncoder,
    pixels: &mut [u8],
    decoded: DecodedFrameMeta,
    buffers: &mut EncodeBuffers<'_>,
    encode_threads: usize,
    bmp_write_lock: &Mutex<()>,
    observer: &O,
    writer: &mut W,
) -> Result<u64, PipelineError> {
    if observer.is_cancelled() {
        return Err(PipelineError::Cancelled);
    }
    let flush = |writer: &mut W| -> Result<(), PipelineError> {
        writer.flush().map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })
    };
    let write_buf = |writer: &mut W, bytes: &[u8]| -> Result<u64, PipelineError> {
        if bytes.is_empty() {
            return Err(PipelineError::EmptyOutput(target.to_path_buf()));
        }
        writer
            .write_all(bytes)
            .map_err(|source| PipelineError::Io {
                path: target.to_path_buf(),
                source,
            })?;
        flush(writer)?;
        Ok(u64::try_from(bytes.len()).unwrap_or(u64::MAX))
    };
    match encoder {
        CpuImageEncoder::Webp { compression, level } => {
            buffers.encoded.clear();
            encode_webp_into(target, compression, level, pixels, decoded, buffers.encoded)?;
            write_buf(writer, buffers.encoded)
        }
        CpuImageEncoder::Jpeg { quality, chroma } => {
            buffers.encoded.clear();
            encode_jpeg_into(
                target,
                source,
                quality,
                chroma,
                pixels,
                decoded,
                buffers.aux,
                buffers.encoded,
            )?;
            write_buf(writer, buffers.encoded)
        }
        CpuImageEncoder::Qoi => {
            buffers.encoded.clear();
            encode_qoi_into(target, pixels, decoded, buffers.encoded)?;
            write_buf(writer, buffers.encoded)
        }
        CpuImageEncoder::Png { level } => {
            let bytes = encode_png_to_writer(
                target,
                pixels,
                decoded,
                level,
                &mut *writer,
                None::<&ThrottledProgress<'_, O>>,
            )?;
            flush(writer)?;
            Ok(bytes)
        }
        CpuImageEncoder::Bmp => {
            let in_place = prepare_bmp_in_place(target, pixels, decoded, buffers.aux)?;
            let _guard = bmp_write_lock
                .lock()
                .map_err(|_| PipelineError::WorkerPanicked)?;
            if let Some(header) = in_place {
                writer
                    .write_all(&header.bytes[..header.len])
                    .and_then(|()| writer.write_all(pixels))
                    .map_err(|source| PipelineError::Io {
                        path: target.to_path_buf(),
                        source,
                    })?;
                flush(writer)?;
                Ok(header.total_bytes)
            } else {
                let bytes = encode_bmp_into_frame(target, pixels, decoded, buffers.bmp_frame)?;
                let len = usize::try_from(bytes)
                    .map_err(|_| PipelineError::EmptyOutput(target.to_path_buf()))?;
                writer
                    .write_all(&buffers.bmp_frame.bytes()[..len])
                    .map_err(|source| PipelineError::Io {
                        path: target.to_path_buf(),
                        source,
                    })?;
                flush(writer)?;
                Ok(bytes)
            }
        }
        #[cfg(feature = "img-tiff")]
        CpuImageEncoder::Tiff { compression } => {
            // The TIFF encoder seeks backwards to patch IFD offsets, so the
            // final stream position is the true byte length of the output file.
            let start = writer
                .stream_position()
                .map_err(|source| PipelineError::Io {
                    path: target.to_path_buf(),
                    source,
                })?;
            write_tiff_image(
                target,
                compression,
                pixels,
                decoded,
                buffers.aux,
                &mut *writer,
            )?;
            flush(writer)?;
            let end = writer
                .stream_position()
                .map_err(|source| PipelineError::Io {
                    path: target.to_path_buf(),
                    source,
                })?;
            let bytes = end.saturating_sub(start);
            if bytes == 0 {
                return Err(PipelineError::EmptyOutput(target.to_path_buf()));
            }
            Ok(bytes)
        }
        #[cfg(not(feature = "img-tiff"))]
        CpuImageEncoder::Tiff { .. } => Err(PipelineError::feature_disabled(
            target,
            "TIFF encoding",
            "img-tiff",
        )),
        #[cfg(feature = "img-jxl")]
        CpuImageEncoder::Jxl { compression, level } => {
            let bytes =
                encode_jxl_into(target, compression, level, pixels, decoded, encode_threads)?;
            write_buf(writer, &bytes)
        }
        #[cfg(not(feature = "img-jxl"))]
        CpuImageEncoder::Jxl { .. } => Err(PipelineError::feature_disabled(
            target,
            "JPEG XL encoding",
            "img-jxl",
        )),
        CpuImageEncoder::Avif {
            quality,
            level,
            chroma,
            threads,
        } => {
            buffers.encoded.clear();
            encode_avif_into(AvifEncodeRequest {
                target,
                quality,
                level,
                chroma,
                threads: threads.max(encode_threads),
                pixels,
                decoded,
                encoded_buf: buffers.encoded,
            })?;
            write_buf(writer, buffers.encoded)
        }
        CpuImageEncoder::Gif => {
            buffers.encoded.clear();
            encode_gif_into(target, pixels, decoded, buffers.aux, buffers.encoded)?;
            write_buf(writer, buffers.encoded)
        }
        CpuImageEncoder::Ico => {
            buffers.encoded.clear();
            encode_ico_into(target, pixels, decoded, buffers.encoded)?;
            write_buf(writer, buffers.encoded)
        }
        CpuImageEncoder::Pnm => {
            let bytes = encode_pnm_to_writer(target, pixels, decoded, buffers.aux, &mut *writer)?;
            flush(writer)?;
            Ok(bytes)
        }
        CpuImageEncoder::Heic { quality } => {
            let bytes = encode_heic_into(
                target,
                quality,
                encode_threads,
                pixels,
                decoded,
                buffers.aux,
            )?;
            write_buf(writer, &bytes)
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "encoder dispatch needs the item, decoded pixels, all reusable buffers and the cancellation observer"
)]
fn encode_item_pixels<O: ExecutionObserver>(
    item: &ImageBatchItem,
    encoder: CpuImageEncoder,
    pixels: &mut [u8],
    decoded: DecodedFrameMeta,
    buffers: &mut EncodeBuffers<'_>,
    encode_threads: usize,
    bmp_write_lock: &Mutex<()>,
    observer: &O,
) -> Result<u64, PipelineError> {
    encode_frame_pixels(
        item.target(),
        item.source(),
        encoder,
        pixels,
        decoded,
        buffers,
        encode_threads,
        bmp_write_lock,
        observer,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "one item needs its encoder mode, reusable scratch, filter state and execution context together"
)]
fn convert_single_item<F: SpatialFilter, O: ExecutionObserver>(
    item: &ImageBatchItem,
    encoder: CpuImageEncoder,
    scratch: &mut WorkerScratch,
    encode_threads: usize,
    bmp_write_lock: &Mutex<()>,
    filter: &F,
    filter_state: &mut F::State,
    ctx: &ExecutionContext<'_, O>,
    intra: Option<&ThrottledProgress<'_, O>>,
) -> Result<(u64, u64), PipelineError> {
    ctx.check_cancelled()?;
    // Stage checkpoints on a 0..=100 scale. Each update is one relaxed atomic
    // load plus (only when it passes the gate) a short mutex; an inactive
    // observer never constructs `intra` at all.
    if let Some(progress) = intra {
        progress.update(2);
    }
    let mut decoded = decode_image_into(
        item,
        DecodeTargetHint::Native,
        &mut scratch.file_bytes,
        &mut scratch.pixel_buf,
    )?;
    ctx.check_cancelled()?;
    if let Some(progress) = intra {
        progress.update(30);
    }
    let (pixels, decoded) = if filter.is_active() {
        let source_len = decoded.byte_len;
        let source =
            scratch
                .pixel_buf
                .get(..source_len)
                .ok_or_else(|| PipelineError::DecodeFailed {
                    path: item.source().to_path_buf(),
                    reason: "decoded image frame exceeded allocated pixel buffer".to_owned(),
                })?;
        let result = filter.filter_packed(
            filter_state,
            &mut scratch.filter_buf,
            PackedSource {
                pixels: source,
                width: decoded.width,
                height: decoded.height,
                format: decoded.format,
            },
        )?;
        decoded.width = result.width;
        decoded.height = result.height;
        decoded.format = result.format;
        decoded.byte_len = result.byte_len;
        ctx.check_cancelled()?;
        if let Some(progress) = intra {
            progress.update(50);
        }
        let pixels = scratch
            .filter_buf
            .get_mut(..result.byte_len)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: item.source().to_path_buf(),
                reason: "spatial filter output exceeded its reusable pixel buffer".to_owned(),
            })?;
        (pixels, decoded)
    } else {
        let pixels = scratch
            .pixel_buf
            .get_mut(..decoded.byte_len)
            .ok_or_else(|| PipelineError::DecodeFailed {
                path: item.source().to_path_buf(),
                reason: "decoded image frame exceeded allocated pixel buffer".to_owned(),
            })?;
        (pixels, decoded)
    };

    ctx.check_cancelled()?;
    if let Some(progress) = intra {
        progress.update(55);
    }
    let mut buffers = EncodeBuffers {
        encoded: &mut scratch.encoded_buf,
        aux: &mut scratch.aux_buf,
        bmp_frame: &mut scratch.bmp_frame,
    };
    let output_bytes = match (intra, encoder) {
        // PNG is fastconv's own streaming writer: report per-row encode
        // progress instead of one opaque jump from start to done.
        (Some(progress), CpuImageEncoder::Png { level }) => encode_png_streaming(
            item.target(),
            pixels,
            decoded,
            level,
            ctx.observer,
            Some(progress),
        )?,
        _ => encode_item_pixels(
            item,
            encoder,
            pixels,
            decoded,
            &mut buffers,
            encode_threads,
            bmp_write_lock,
            ctx.observer,
        )?,
    };
    // No cancellation check here: the encode has already committed its output,
    // so rejecting the item now would publish a file without counting its
    // completion. The next loop iteration checks cancellation before new work.
    if let Some(progress) = intra {
        progress.update(95);
    }

    Ok((decoded.input_file_bytes, output_bytes))
}

fn write_encoded_buffer<O: ExecutionObserver>(
    target: &Path,
    observer: &O,
    encoded_buf: &[u8],
) -> Result<u64, PipelineError> {
    if encoded_buf.is_empty() {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }
    // Every still format publishes through the same exclusive, atomic staging
    // path: no partially written image can ever be observed by a reader.
    let (staging, mut file) = StagingTarget::create_for_image(target)?;
    file.write_all(encoded_buf)
        .map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })?;
    file.flush().map_err(|source| PipelineError::Io {
        path: target.to_path_buf(),
        source,
    })?;
    // The final gate lives in `StagingTarget`: a cancelled frame drops the
    // staging file through `Drop` and never appears at the destination.
    staging.commit_with_permissions_if(file, observer)?;
    Ok(u64::try_from(encoded_buf.len()).unwrap_or(u64::MAX))
}

const fn png_compression(level: CompressionLevel) -> fc_png::Compression {
    match level {
        CompressionLevel::Fast => fc_png::Compression::Fastest,
        CompressionLevel::Balanced => fc_png::Compression::Balanced,
        CompressionLevel::Best => fc_png::Compression::High,
    }
}

/// Bytes per pixel for one decoded 8-bit layout; used to split a frame into
/// rows for intra-encode progress.
const fn pixel_channels(format: DecodedPixelFormat) -> u64 {
    match format {
        DecodedPixelFormat::L8 => 1,
        DecodedPixelFormat::La8 => 2,
        DecodedPixelFormat::Rgb8 => 3,
        DecodedPixelFormat::Rgba8 => 4,
    }
}

fn encode_png_to_writer<W: Write, O: ExecutionObserver>(
    target: &Path,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    level: CompressionLevel,
    sink: W,
    progress: Option<&ThrottledProgress<'_, O>>,
) -> Result<u64, PipelineError> {
    let mut writer = CountingWriter::new(sink);

    let write_res = (|| -> Result<(), PipelineError> {
        let mut encoder = fc_png::Encoder::new(&mut writer, decoded.width, decoded.height);
        encoder.set_color(match decoded.format {
            DecodedPixelFormat::L8 => fc_png::ColorType::Grayscale,
            DecodedPixelFormat::La8 => fc_png::ColorType::GrayscaleAlpha,
            DecodedPixelFormat::Rgb8 => fc_png::ColorType::Rgb,
            DecodedPixelFormat::Rgba8 => fc_png::ColorType::Rgba,
        });
        encoder.set_depth(fc_png::BitDepth::Eight);
        // Fast uses fdeflate + `Filter::Up`; Balanced and High spend more effort for
        // progressively smaller output. All three remain streamable with bounded IDAT chunks.
        encoder.set_compression(png_compression(level));

        let mut png_writer = encoder
            .write_header()
            .map_err(|err| PipelineError::EncodeFailed {
                path: target.to_path_buf(),
                reason: err.to_string(),
            })?;
        {
            let mut stream = png_writer
                .stream_writer_with_size(PNG_IDAT_CHUNK_BYTES)
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.to_path_buf(),
                    reason: err.to_string(),
                })?;
            // Report per-row encode progress only when someone listens; an
            // inactive observer keeps the single bulk write below.
            if let Some(progress) = progress {
                let row_bytes = usize::try_from(
                    u64::from(decoded.width).saturating_mul(pixel_channels(decoded.format)),
                )
                .unwrap_or(usize::MAX)
                .max(1);
                let rows = u64::from(decoded.height).max(1);
                for (row, chunk) in pixels.chunks(row_bytes.max(1)).enumerate() {
                    stream
                        .write_all(chunk)
                        .map_err(|source| PipelineError::Io {
                            path: target.to_path_buf(),
                            source,
                        })?;
                    let done = u64::try_from(row)
                        .unwrap_or(u64::MAX)
                        .saturating_add(1)
                        .min(rows);
                    // 60..=90 leaves the last tenth for finalisation/commit.
                    progress.update(60 + done.saturating_mul(30) / rows);
                }
            } else {
                stream
                    .write_all(pixels)
                    .map_err(|source| PipelineError::Io {
                        path: target.to_path_buf(),
                        source,
                    })?;
            }
            // In `png` 0.18 `Fastest`, `StreamWriter::finish()` drops the final `ChunkWriter`
            // whose `Drop` ignores flush errors; `CountingWriter` latches any sink error so it
            // cannot be lost across finalization.
            stream.finish().map_err(|err| PipelineError::EncodeFailed {
                path: target.to_path_buf(),
                reason: err.to_string(),
            })?;
        }
        png_writer
            .finish()
            .map_err(|err| PipelineError::EncodeFailed {
                path: target.to_path_buf(),
                reason: err.to_string(),
            })?;
        writer.flush().map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })
    })();

    if let Some(source) = writer.take_error() {
        return Err(PipelineError::Io {
            path: target.to_path_buf(),
            source,
        });
    }
    write_res?;

    if writer.bytes_written == 0 {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }
    Ok(writer.bytes_written)
}

fn encode_png_streaming<O: ExecutionObserver>(
    target: &Path,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    level: CompressionLevel,
    observer: &O,
    progress: Option<&ThrottledProgress<'_, O>>,
) -> Result<u64, PipelineError> {
    let (staging, file) = StagingTarget::create_for_image(target)?;
    let mut buf_writer = BufWriter::with_capacity(STREAM_IO_BUF_BYTES, file);
    let bytes = encode_png_to_writer(target, pixels, decoded, level, &mut buf_writer, progress)?;
    let file = buf_writer.into_inner().map_err(|err| PipelineError::Io {
        path: target.to_path_buf(),
        source: err.into_error(),
    })?;
    staging.commit_with_permissions_if(file, observer)?;
    Ok(bytes)
}

fn encode_pnm_streaming<O: ExecutionObserver>(
    target: &Path,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    aux_buf: &mut Vec<u8>,
    observer: &O,
) -> Result<u64, PipelineError> {
    let (staging, file) = StagingTarget::create_for_image(target)?;
    let mut buf_writer = BufWriter::with_capacity(STREAM_IO_BUF_BYTES, file);
    let bytes = encode_pnm_to_writer(target, pixels, decoded, aux_buf, &mut buf_writer)?;
    let file = buf_writer.into_inner().map_err(|err| PipelineError::Io {
        path: target.to_path_buf(),
        source: err.into_error(),
    })?;
    if bytes == 0 {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }
    staging.commit_with_permissions_if(file, observer)?;
    Ok(bytes)
}

fn encode_heic_streaming<O: ExecutionObserver>(
    target: &Path,
    quality: ImageQuality,
    threads: usize,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    aux_buf: &mut Vec<u8>,
    observer: &O,
) -> Result<u64, PipelineError> {
    let encoded = encode_heic_into(target, quality, threads, pixels, decoded, aux_buf)?;
    if encoded.is_empty() {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }

    // `encode_heic_into` already produces one contiguous buffer; a BufWriter
    // would only add a 512 KiB allocation and a second copy of the same bytes.
    let (staging, file) = StagingTarget::create_for_image(target)?;
    let mut file = file;
    file.write_all(&encoded)
        .map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })?;
    file.flush().map_err(|source| PipelineError::Io {
        path: target.to_path_buf(),
        source,
    })?;
    staging.commit_with_permissions_if(file, observer)?;
    Ok(u64::try_from(encoded.len()).unwrap_or(u64::MAX))
}

/// Writes a BMP under a shared lock. For RGB8/32-bit frames the decoded pixels
/// are flipped and swizzled in place (one auxiliary row), so no 25 MiB full-frame
/// scratch allocation or zero-fill is needed. Other formats take the existing
/// full-frame path before the serialized write.
fn encode_bmp_streaming<O: ExecutionObserver>(
    target: &Path,
    pixels: &mut [u8],
    decoded: DecodedFrameMeta,
    frame: &mut BmpFrameScratch,
    aux_buf: &mut Vec<u8>,
    write_lock: &Mutex<()>,
    observer: &O,
) -> Result<u64, PipelineError> {
    let in_place = prepare_bmp_in_place(target, pixels, decoded, aux_buf)?;
    let bytes = match &in_place {
        Some(header) => header.total_bytes,
        None => encode_bmp_into_frame(target, pixels, decoded, frame)?,
    };
    if bytes == 0 {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }

    let guard = write_lock
        .lock()
        .map_err(|_| PipelineError::WorkerPanicked)?;
    let (staging, file) = StagingTarget::create_for_image(target)?;
    file.set_len(bytes).map_err(|source| PipelineError::Io {
        path: target.to_path_buf(),
        source,
    })?;
    let mut file = file;
    if let Some(header) = in_place {
        file.write_all(&header.bytes[..header.len])
            .map_err(|source| PipelineError::Io {
                path: target.to_path_buf(),
                source,
            })?;
        file.write_all(pixels).map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })?;
    } else {
        let len =
            usize::try_from(bytes).map_err(|_| PipelineError::EmptyOutput(target.to_path_buf()))?;
        file.write_all(&frame.bytes()[..len])
            .map_err(|source| PipelineError::Io {
                path: target.to_path_buf(),
                source,
            })?;
    }
    file.flush().map_err(|source| PipelineError::Io {
        path: target.to_path_buf(),
        source,
    })?;
    staging.commit_with_permissions_if(file, observer)?;
    drop(guard);
    Ok(bytes)
}

const fn webp_method(level: CompressionLevel) -> u8 {
    match level {
        CompressionLevel::Fast => 2,
        CompressionLevel::Balanced => 4,
        CompressionLevel::Best => 6,
    }
}

fn encode_webp_into(
    target: &Path,
    compression: ImageCompression,
    level: CompressionLevel,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    encoded_buf: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    let layout = match decoded.format {
        DecodedPixelFormat::L8 => PixelLayout::L8,
        DecodedPixelFormat::La8 => PixelLayout::La8,
        DecodedPixelFormat::Rgb8 => PixelLayout::Rgb8,
        DecodedPixelFormat::Rgba8 => PixelLayout::Rgba8,
    };
    // Method 4 (Balanced) is fc-webp's default and the previous fastconv behaviour.
    let method = webp_method(level);

    let encode_res = match compression {
        ImageCompression::Lossy { quality } => {
            let config = LossyConfig::new()
                .with_quality(quality.as_f32())
                .with_method(method);
            EncodeRequest::lossy(&config, pixels, layout, decoded.width, decoded.height)
                .encode_into(encoded_buf)
        }
        ImageCompression::Lossless => {
            let config = LosslessConfig::new().with_method(method);
            EncodeRequest::lossless(&config, pixels, layout, decoded.width, decoded.height)
                .encode_into(encoded_buf)
        }
    };

    encode_res.map_err(|err| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: err.to_string(),
    })
}

/// `fc_jpeg_enc::ImageBuffer` adapter converting one RGB(A) row at a time with
/// the `fc-yuv` BT.601 full-range RGB→YCbCr path. Scratch planes are allocated
/// once and reused; the encoder only needs the visible width per row.
struct SimdJpegBuffer<'a> {
    pixels: &'a [u8],
    bpp: usize,
    width: u16,
    height: u16,
    y: std::cell::RefCell<Vec<u8>>,
    u: std::cell::RefCell<Vec<u8>>,
    v: std::cell::RefCell<Vec<u8>>,
    error: std::cell::RefCell<Option<fc_yuv::YuvError>>,
}

impl SimdJpegBuffer<'_> {
    fn new(pixels: &[u8], bpp: usize, width: u16, height: u16) -> SimdJpegBuffer<'_> {
        let w = usize::from(width);
        SimdJpegBuffer {
            pixels,
            bpp,
            width,
            height,
            y: std::cell::RefCell::new(vec![0_u8; w]),
            u: std::cell::RefCell::new(vec![0_u8; w]),
            v: std::cell::RefCell::new(vec![0_u8; w]),
            error: std::cell::RefCell::new(None),
        }
    }
}

impl ImageBuffer for &SimdJpegBuffer<'_> {
    fn get_jpeg_color_type(&self) -> PlanarColorType {
        PlanarColorType::Ycbcr
    }

    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let width = usize::from(self.width);
        let row = usize::from(y).min(usize::from(self.height).saturating_sub(1));
        let row_bytes = width * self.bpp;
        let start = row * row_bytes;
        let line = &self.pixels[start..start + row_bytes];
        let plane_stride = u32::from(self.width);
        // Converter strides are measured in source components, i.e. bytes here.
        let src_stride = plane_stride * u32::try_from(self.bpp).unwrap_or(4);
        let mut y_plane = self.y.borrow_mut();
        let mut u_plane = self.u.borrow_mut();
        let mut v_plane = self.v.borrow_mut();
        let result = {
            let mut image = YuvPlanarImageMut {
                y_plane: BufferStoreMut::Borrowed(&mut y_plane[..width]),
                y_stride: plane_stride,
                u_plane: BufferStoreMut::Borrowed(&mut u_plane[..width]),
                u_stride: plane_stride,
                v_plane: BufferStoreMut::Borrowed(&mut v_plane[..width]),
                v_stride: plane_stride,
                width: plane_stride,
                height: 1,
            };
            if self.bpp == 3 {
                rgb_to_yuv444(
                    &mut image,
                    line,
                    src_stride,
                    YuvRange::Full,
                    YuvStandardMatrix::Bt601,
                    YuvConversionMode::Balanced,
                )
            } else {
                rgba_to_yuv444(
                    &mut image,
                    line,
                    src_stride,
                    YuvRange::Full,
                    YuvStandardMatrix::Bt601,
                    YuvConversionMode::Balanced,
                )
            }
        };
        if let Err(err) = result {
            *self.error.borrow_mut() = Some(err);
            return;
        }
        buffers[0].extend_from_slice(&y_plane[..width]);
        buffers[1].extend_from_slice(&u_plane[..width]);
        buffers[2].extend_from_slice(&v_plane[..width]);
    }
}

// The JPEG invariant check needs both the output path (for encoder errors) and
// the source path (for alpha rejection diagnostics), plus the shared buffers.
#[allow(clippy::too_many_arguments)]
fn encode_jpeg_into(
    path: &Path,
    source: &Path,
    quality: ImageQuality,
    chroma: ChromaSubsampling,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    aux_buf: &mut Vec<u8>,
    encoded_buf: &mut Vec<u8>,
) -> Result<(), PipelineError> {
    let target = path;
    let width_u16 = u16::try_from(decoded.width).map_err(|_| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: format!(
            "JPEG dimensions exceed 65535 limit: {}x{}",
            decoded.width, decoded.height
        ),
    })?;
    let height_u16 = u16::try_from(decoded.height).map_err(|_| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: format!(
            "JPEG dimensions exceed 65535 limit: {}x{}",
            decoded.width, decoded.height
        ),
    })?;

    let (input_slice, color_type) = match decoded.format {
        DecodedPixelFormat::L8 => (pixels, JpegColorType::Luma),
        DecodedPixelFormat::Rgb8 => (pixels, JpegColorType::Rgb),
        DecodedPixelFormat::Rgba8 => {
            let (quads, remainder) = pixels.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!("unaligned RGBA8 pixel buffer length {}", pixels.len()),
                });
            }
            if quads.iter().any(|&[_, _, _, a]| a < 255) {
                return Err(PipelineError::UnsupportedPixelFormat {
                    path: source.to_path_buf(),
                    format: "non-opaque alpha channel (JPEG does not support transparency)"
                        .to_owned(),
                });
            }
            (pixels, JpegColorType::Rgba)
        }
        DecodedPixelFormat::La8 => {
            let (pairs, remainder) = pixels.as_chunks::<2>();
            if !remainder.is_empty() {
                return Err(PipelineError::DecodeFailed {
                    path: source.to_path_buf(),
                    reason: format!("unaligned LA8 pixel buffer length {}", pixels.len()),
                });
            }
            aux_buf.clear();
            aux_buf.reserve(pairs.len());
            for &[v, a] in pairs {
                if a < 255 {
                    return Err(PipelineError::UnsupportedPixelFormat {
                        path: source.to_path_buf(),
                        format: "non-opaque alpha channel (JPEG does not support transparency)"
                            .to_owned(),
                    });
                }
                aux_buf.push(v);
            }
            (aux_buf.as_slice(), JpegColorType::Luma)
        }
    };

    let mut encoder = JpegEncoder::new(encoded_buf, quality.get().max(1));
    match chroma {
        ChromaSubsampling::Yuv420 => {
            encoder.set_sampling_factor(SamplingFactor::R_4_2_0);
            encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Nearest);
        }
        ChromaSubsampling::Yuv444 => {
            encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
        }
    }
    match decoded.format {
        DecodedPixelFormat::Rgb8 | DecodedPixelFormat::Rgba8 => {
            let bpp = if color_type == JpegColorType::Rgba {
                4
            } else {
                3
            };
            let adapter = SimdJpegBuffer::new(input_slice, bpp, width_u16, height_u16);
            let result =
                encoder
                    .encode_image(&adapter)
                    .map_err(|err| PipelineError::EncodeFailed {
                        path: target.to_path_buf(),
                        reason: err.to_string(),
                    });
            if let Some(err) = adapter.error.borrow_mut().take() {
                return Err(PipelineError::EncodeFailed {
                    path: target.to_path_buf(),
                    reason: format!("SIMD RGB to JPEG YCbCr conversion failed: {err}"),
                });
            }
            result
        }
        _ => encoder
            .encode(input_slice, width_u16, height_u16, color_type)
            .map_err(|err| PipelineError::EncodeFailed {
                path: target.to_path_buf(),
                reason: err.to_string(),
            }),
    }
}

#[cfg(feature = "img-tiff")]
fn expand_la8_to_rgba(
    target: &Path,
    pixels: &[u8],
    aux_buf: &mut Vec<u8>,
) -> Result<usize, PipelineError> {
    let (pairs, remainder) = pixels.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(PipelineError::DecodeFailed {
            path: target.to_path_buf(),
            reason: "invalid grayscale-alpha pixel buffer length".to_owned(),
        });
    }
    let needed = pairs
        .len()
        .checked_mul(4)
        .ok_or_else(|| PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: "TIFF RGBA scratch buffer size overflow".to_owned(),
        })?;
    if aux_buf.len() < needed {
        aux_buf.resize(needed, 0);
    }
    let (quads, _) = aux_buf[..needed].as_chunks_mut::<4>();
    for (pair, out) in pairs.iter().zip(quads.iter_mut()) {
        let value = pair[0];
        out.copy_from_slice(&[value, value, value, pair[1]]);
    }
    Ok(needed)
}

#[cfg(feature = "img-tiff")]
fn tiff_encoder_settings(compression: TiffCompression) -> (TiffEncoderCompression, Predictor) {
    match compression {
        TiffCompression::Deflate { level } => {
            let level = match level {
                CompressionLevel::Fast => DeflateLevel::Fast,
                CompressionLevel::Balanced => DeflateLevel::Balanced,
                CompressionLevel::Best => DeflateLevel::Best,
            };
            (
                TiffEncoderCompression::Deflate(level),
                Predictor::Horizontal,
            )
        }
        TiffCompression::Lzw => (TiffEncoderCompression::Lzw, Predictor::Horizontal),
        TiffCompression::Packbits => (TiffEncoderCompression::PackBits, Predictor::None),
        TiffCompression::None => (TiffEncoderCompression::Uncompressed, Predictor::None),
    }
}

#[cfg(feature = "img-tiff")]
const fn tiff_use_buffered_sink(pixels_len: usize) -> bool {
    pixels_len
        .saturating_mul(2)
        .saturating_add(TIFF_ENCODE_OVERHEAD_BOUND)
        <= MAX_TIFF_BUFFERED_BYTES
}

#[cfg(feature = "img-tiff")]
fn write_tiff_image<W: Write + Seek>(
    target: &Path,
    compression: TiffCompression,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    aux_buf: &mut Vec<u8>,
    writer: &mut W,
) -> Result<(), PipelineError> {
    let mut encoder = TiffEncoder::new(writer).map_err(|err| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: format!("failed to create TIFF encoder: {err}"),
    })?;
    let (encoder_compression, predictor) = tiff_encoder_settings(compression);
    encoder = encoder
        .with_compression(encoder_compression)
        .with_predictor(predictor);

    match decoded.format {
        DecodedPixelFormat::L8 => encoder
            .write_image::<colortype::Gray8>(decoded.width, decoded.height, pixels)
            .map_err(|err| PipelineError::EncodeFailed {
                path: target.to_path_buf(),
                reason: format!("failed to encode TIFF grayscale image: {err}"),
            })?,
        DecodedPixelFormat::Rgb8 => encoder
            .write_image::<colortype::RGB8>(decoded.width, decoded.height, pixels)
            .map_err(|err| PipelineError::EncodeFailed {
                path: target.to_path_buf(),
                reason: format!("failed to encode TIFF RGB image: {err}"),
            })?,
        DecodedPixelFormat::La8 | DecodedPixelFormat::Rgba8 => {
            let rgba = if decoded.format == DecodedPixelFormat::La8 {
                let needed = expand_la8_to_rgba(target, pixels, aux_buf)?;
                &aux_buf[..needed]
            } else {
                pixels
            };
            // Use RGBA8 (not RGB8 + extra_samples) so tiff's horizontal predictor
            // steps by 4 samples instead of 3, while still tagging unassociated alpha.
            let mut image = encoder
                .new_image::<colortype::RGBA8>(decoded.width, decoded.height)
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.to_path_buf(),
                    reason: format!("failed to create TIFF RGBA image: {err}"),
                })?;
            image
                .encoder()
                .write_tag(
                    Tag::ExtraSamples,
                    &[ExtraSamples::UnassociatedAlpha.to_u16()][..],
                )
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.to_path_buf(),
                    reason: format!("failed to declare TIFF alpha sample: {err}"),
                })?;
            image
                .write_data(rgba)
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.to_path_buf(),
                    reason: format!("failed to encode TIFF RGBA image: {err}"),
                })?;
        }
    }
    Ok(())
}

#[cfg(feature = "img-tiff")]
fn encode_tiff_streaming<O: ExecutionObserver>(
    target: &Path,
    compression: TiffCompression,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    aux_buf: &mut Vec<u8>,
    encoded_buf: &mut Vec<u8>,
    observer: &O,
) -> Result<u64, PipelineError> {
    // TIFF needs a seekable sink. Ordinary images use the worker's reusable
    // buffer (one contiguous write to the staging file); images whose worst
    // case exceeds the budget stream through a file-backed BufWriter instead,
    // so a large uncompressed batch cannot pin a full output copy per worker.
    if tiff_use_buffered_sink(pixels.len()) {
        encoded_buf.clear();
        {
            let mut writer = io::Cursor::new(&mut *encoded_buf);
            write_tiff_image(target, compression, pixels, decoded, aux_buf, &mut writer)?;
        }
        if encoded_buf.is_empty() {
            return Err(PipelineError::EmptyOutput(target.to_path_buf()));
        }
        let (staging, mut file) = StagingTarget::create_for_image(target)?;
        file.write_all(encoded_buf)
            .map_err(|source| PipelineError::Io {
                path: target.to_path_buf(),
                source,
            })?;
        file.flush().map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })?;
        staging.commit_with_permissions_if(file, observer)?;
        return Ok(u64::try_from(encoded_buf.len()).unwrap_or(u64::MAX));
    }

    let (staging, file) = StagingTarget::create_for_image(target)?;
    let mut writer = BufWriter::with_capacity(STREAM_IO_BUF_BYTES, file);
    write_tiff_image(target, compression, pixels, decoded, aux_buf, &mut writer)?;
    let mut file = writer
        .into_inner()
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.to_path_buf(),
            reason: format!("failed to flush TIFF writer: {err}"),
        })?;
    file.flush().map_err(|source| PipelineError::Io {
        path: target.to_path_buf(),
        source,
    })?;
    let bytes = file
        .metadata()
        .map_err(|source| PipelineError::Io {
            path: target.to_path_buf(),
            source,
        })?
        .len();
    if bytes == 0 {
        return Err(PipelineError::EmptyOutput(target.to_path_buf()));
    }
    staging.commit_with_permissions_if(file, observer)?;
    Ok(bytes)
}

#[cfg(feature = "img-jxl")]
const fn jxl_speed(level: CompressionLevel) -> Speed {
    match level {
        CompressionLevel::Fast => Speed::Fastest,
        CompressionLevel::Balanced => Speed::Medium,
        CompressionLevel::Best => Speed::Slow,
    }
}

#[cfg(feature = "img-jxl")]
fn encode_jxl_into(
    target: &Path,
    compression: ImageCompression,
    level: CompressionLevel,
    pixels: &[u8],
    decoded: DecodedFrameMeta,
    inner_threads: usize,
) -> Result<Vec<u8>, PipelineError> {
    let width = decoded.width as usize;
    let height = decoded.height as usize;
    let mut config = EncodeConfig {
        speed: jxl_speed(level),
        num_threads: inner_threads.max(1),
        ..EncodeConfig::default()
    };

    match compression {
        ImageCompression::Lossless => config.lossless = true,
        ImageCompression::Lossy { quality } => {
            if quality.get() >= 100 {
                config.lossless = true;
            } else {
                config.distance = distance_from_quality(quality.as_f32());
            }
        }
    }

    let format = match decoded.format {
        DecodedPixelFormat::L8 => JxlPixelFormat::Gray8,
        DecodedPixelFormat::La8 => JxlPixelFormat::GrayAlpha8,
        DecodedPixelFormat::Rgb8 => JxlPixelFormat::Rgb8,
        DecodedPixelFormat::Rgba8 => JxlPixelFormat::Rgba8,
    };
    let encoded = if config.lossless {
        encode_modular(pixels, width, height, format, &config)
    } else {
        encode_vardct(pixels, width, height, format, &config)
    }
    .map_err(|err: JxlEncodeError| PipelineError::EncodeFailed {
        path: target.to_path_buf(),
        reason: format!("failed to encode JPEG XL: {err}"),
    })?;
    Ok(encoded)
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::{encode_bmp_streaming, encode_png_streaming, encode_png_to_writer};
    use crate::PipelineError;
    use crate::bmp::BmpFrameScratch;
    use crate::decode::{DecodedFrameMeta, DecodedPixelFormat};
    use crate::observer::{NoopObserver, ThrottledProgress};
    #[cfg(feature = "img-tiff")]
    use fastconv_domain::TiffCompression;
    use fastconv_domain::{CompressionLevel, ImageQuality};
    use std::env;
    use std::fs;
    use std::io::{self, Write};
    use std::path::Path;
    use std::process;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CPU_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[cfg(feature = "img-tiff")]
    #[test]
    fn tiff_sink_budget_keeps_4k_buffered_and_streams_8k() {
        // 4K RGB/RGBA must keep the fast cursor path used by the benchmark.
        assert!(super::tiff_use_buffered_sink(3840 * 2160 * 3));
        assert!(super::tiff_use_buffered_sink(3840 * 2160 * 4));
        // An uncompressed 8K RGB frame must stream through the staging file
        // instead of pinning a full encoded copy in the worker buffer.
        assert!(!super::tiff_use_buffered_sink(8192 * 8192 * 3));
    }

    #[test]
    fn heavy_worker_cap_limits_only_mobile_4k() {
        use fastconv_domain::ResourceBudget;
        use std::num::{NonZeroU64, NonZeroUsize};

        let four_k = 3840_u64 * 2160;
        assert_eq!(super::dimensions_pixels(3840, 2160), four_k);
        assert!(four_k >= super::MOBILE_4K_PIXEL_THRESHOLD);
        // Exactly at the threshold counts as 4K; one pixel below does not.
        assert_eq!(super::MOBILE_4K_PIXEL_THRESHOLD, 8_000_000);

        let desktop = ResourceBudget::desktop_default();
        assert_eq!(super::heavy_worker_cap(&desktop, four_k, 8), 8);
        assert_eq!(super::heavy_worker_cap(&desktop, four_k, 3), 3);
        assert_eq!(super::heavy_worker_cap(&desktop, 640 * 480, 8), 8);

        // An 8 GiB phone budget alone allows four heavy workers.
        let mobile = ResourceBudget::mobile_preset(
            NonZeroU64::new(8 * 1024 * 1024 * 1024),
            NonZeroUsize::new(8),
        );
        assert_eq!(mobile.max_heavy_image_workers().get(), 4);
        assert!(mobile.prefer_performance_cores());
        assert_eq!(super::heavy_worker_cap(&mobile, four_k, 4), 2);
        assert_eq!(super::heavy_worker_cap(&mobile, four_k, 8), 2);
        assert_eq!(
            super::heavy_worker_cap(&mobile, super::MOBILE_4K_PIXEL_THRESHOLD, 4),
            2
        );
        assert_eq!(
            super::heavy_worker_cap(&mobile, super::MOBILE_4K_PIXEL_THRESHOLD - 1, 4),
            4
        );
        assert_eq!(super::heavy_worker_cap(&mobile, 1920 * 1080, 4), 4);
        // Zero never survives: some encoders read it as "all cores".
        assert_eq!(super::heavy_worker_cap(&mobile, four_k, 0), 1);
        assert_eq!(super::heavy_worker_cap(&desktop, four_k, 0), 1);
    }

    struct FailOnceAfterIdatHeader {
        saw_idat_header: bool,
        failed_once: bool,
        written: Vec<u8>,
    }

    impl FailOnceAfterIdatHeader {
        const fn new() -> Self {
            Self {
                saw_idat_header: false,
                failed_once: false,
                written: Vec::new(),
            }
        }
    }

    impl Write for FailOnceAfterIdatHeader {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.saw_idat_header && !self.failed_once {
                self.failed_once = true;
                return Err(io::Error::other(
                    "injected transient final IDAT write error",
                ));
            }
            if buf == b"IDAT" {
                self.saw_idat_header = true;
            }
            self.written.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct ZeroWriteOnceAfterIdat {
        saw_idat: bool,
        returned_zero: bool,
    }

    impl Write for ZeroWriteOnceAfterIdat {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.saw_idat && !self.returned_zero && !buf.is_empty() {
                self.returned_zero = true;
                return Ok(0);
            }
            if buf == b"IDAT" {
                self.saw_idat = true;
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn png_encode_propagates_transient_final_idat_write_error() {
        let pixels = vec![42_u8; 16 * 16 * 3];
        let meta = DecodedFrameMeta {
            width: 16,
            height: 16,
            format: DecodedPixelFormat::Rgb8,
            byte_len: pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        let mut sink = FailOnceAfterIdatHeader::new();
        let res = encode_png_to_writer(
            Path::new("fault.png"),
            &pixels,
            meta,
            CompressionLevel::Fast,
            &mut sink,
            None::<&ThrottledProgress<'_, NoopObserver>>,
        );
        assert!(sink.failed_once, "fault injector should have failed IDAT");
        assert!(matches!(res, Err(PipelineError::Io { .. })));

        // Also verify Ok(0) on a non-empty buffer during final IDAT is latched as WriteZero.
        let mut zero_sink = ZeroWriteOnceAfterIdat {
            saw_idat: false,
            returned_zero: false,
        };
        let zero_res = encode_png_to_writer(
            Path::new("zero.png"),
            &pixels,
            meta,
            CompressionLevel::Fast,
            &mut zero_sink,
            None::<&ThrottledProgress<'_, NoopObserver>>,
        );
        assert!(zero_sink.returned_zero);
        assert!(matches!(
            zero_res,
            Err(PipelineError::Io { ref source, .. }) if source.kind() == io::ErrorKind::WriteZero
        ));
    }

    #[cfg(unix)]
    #[cfg(feature = "img-bmp")]
    #[test]
    fn staged_png_and_bmp_outputs_do_not_widen_private_permissions()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt;

        let id = CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-cpu-perms-{}-{id}", process::id()));
        fs::create_dir_all(&dir)?;

        let mut pixels = vec![99_u8; 8 * 8 * 3];
        let meta = DecodedFrameMeta {
            width: 8,
            height: 8,
            format: DecodedPixelFormat::Rgb8,
            byte_len: pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };

        let png_target = dir.join("private.png");
        let bmp_target = dir.join("private.bmp");
        fs::write(&png_target, b"old")?;
        fs::write(&bmp_target, b"old")?;
        fs::set_permissions(&png_target, fs::Permissions::from_mode(0o600))?;
        fs::set_permissions(&bmp_target, fs::Permissions::from_mode(0o600))?;

        encode_png_streaming(
            &png_target,
            &pixels,
            meta,
            CompressionLevel::Fast,
            &NoopObserver,
            None,
        )?;
        let mut scratch = BmpFrameScratch::new();
        encode_bmp_streaming(
            &bmp_target,
            &mut pixels,
            meta,
            &mut scratch,
            &mut Vec::new(),
            &Mutex::new(()),
            &NoopObserver,
        )?;

        assert_eq!(
            fs::metadata(&png_target)?.permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(&bmp_target)?.permissions().mode() & 0o777,
            0o600
        );

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[cfg(feature = "img-bmp")]
    #[test]
    fn failed_png_and_bmp_streaming_preserves_existing_destination()
    -> Result<(), Box<dyn std::error::Error>> {
        let id = CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-cpu-atomic-{}-{id}", process::id()));
        fs::create_dir_all(&dir)?;

        let sentinel = b"existing-destination-must-survive";
        let png_target = dir.join("out.png");
        let bmp_target = dir.join("out.bmp");
        fs::write(&png_target, sentinel)?;
        fs::write(&bmp_target, sentinel)?;

        // Truncated pixel slice triggers encode error during streaming.
        let mut bad_pixels = vec![0_u8; 3];
        let meta = DecodedFrameMeta {
            width: 16,
            height: 16,
            format: DecodedPixelFormat::Rgb8,
            byte_len: bad_pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        assert!(
            encode_png_streaming(
                &png_target,
                &bad_pixels,
                meta,
                CompressionLevel::Fast,
                &NoopObserver,
                None
            )
            .is_err()
        );
        let mut scratch = BmpFrameScratch::new();
        assert!(
            encode_bmp_streaming(
                &bmp_target,
                &mut bad_pixels,
                meta,
                &mut scratch,
                &mut Vec::new(),
                &Mutex::new(()),
                &NoopObserver,
            )
            .is_err()
        );

        assert_eq!(fs::read(&png_target)?, sentinel);
        assert_eq!(fs::read(&bmp_target)?, sentinel);

        let leftover_tmps: Vec<_> = fs::read_dir(&dir)?
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "expected no leftover staging files: {leftover_tmps:?}"
        );

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[cfg(feature = "img-tiff")]
    #[test]
    fn tiff_streaming_roundtrips_through_zero_copy_decoder()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::encode_tiff_streaming;
        use crate::decode::{DecodeTargetHint, decode_image_into};
        use fastconv_domain::{ImageBatchItem, ImageDimensions, ImageInputFormat};

        let id = CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-cpu-tiff-{}-{id}", process::id()));
        fs::create_dir_all(&dir)?;

        let mut file_bytes = Vec::new();
        let mut decoded_buf = Vec::new();
        let mut aux_buf = Vec::new();

        for (name, format, channels) in [
            ("l8.tif", DecodedPixelFormat::L8, 1_usize),
            ("rgb8.tif", DecodedPixelFormat::Rgb8, 3_usize),
            ("rgba8.tif", DecodedPixelFormat::Rgba8, 4_usize),
        ] {
            let pixels: Vec<u8> = (0..17 * 13 * channels)
                .map(|i| u8::try_from((i * 29 + 7) % 256).unwrap_or(0))
                .collect();
            let meta = DecodedFrameMeta {
                width: 17,
                height: 13,
                format,
                byte_len: pixels.len(),
                input_file_bytes: 1,
                has_non_opaque_native_alpha: false,
            };
            let target = dir.join(name);
            encode_tiff_streaming(
                &target,
                TiffCompression::DEFAULT,
                &pixels,
                meta,
                &mut aux_buf,
                &mut Vec::new(),
                &NoopObserver,
            )?;

            let item = ImageBatchItem::new(
                target,
                dir.join(format!("{name}.out.png")),
                ImageInputFormat::Tiff,
                ImageDimensions::new(17, 13)?,
            )?;
            let roundtrip = decode_image_into(
                &item,
                DecodeTargetHint::Native,
                &mut file_bytes,
                &mut decoded_buf,
            )?;
            assert_eq!(roundtrip.format, format);
            assert_eq!(roundtrip.byte_len, pixels.len());
            assert_eq!(&decoded_buf[..roundtrip.byte_len], pixels.as_slice());
        }

        let la_pixels: Vec<u8> = (0..15 * 11 * 2)
            .map(|i| u8::try_from((i * 19 + 3) % 256).unwrap_or(0))
            .collect();
        let la_meta = DecodedFrameMeta {
            width: 15,
            height: 11,
            format: DecodedPixelFormat::La8,
            byte_len: la_pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        let la_target = dir.join("la8.tif");
        encode_tiff_streaming(
            &la_target,
            TiffCompression::DEFAULT,
            &la_pixels,
            la_meta,
            &mut aux_buf,
            &mut Vec::new(),
            &NoopObserver,
        )?;
        let la_item = ImageBatchItem::new(
            la_target,
            dir.join("la8.out.png"),
            ImageInputFormat::Tiff,
            ImageDimensions::new(15, 11)?,
        )?;
        let la_roundtrip = decode_image_into(
            &la_item,
            DecodeTargetHint::Native,
            &mut file_bytes,
            &mut decoded_buf,
        )?;
        assert_eq!(la_roundtrip.format, DecodedPixelFormat::Rgba8);
        let expected_rgba: Vec<u8> = la_pixels
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|pair| [pair[0], pair[0], pair[0], pair[1]])
            .collect();
        assert_eq!(
            &decoded_buf[..la_roundtrip.byte_len],
            expected_rgba.as_slice()
        );

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[cfg(feature = "img-tiff")]
    #[test]
    fn tiff_rejects_a_pixel_buffer_shorter_than_declared() -> Result<(), Box<dyn std::error::Error>>
    {
        use super::encode_tiff_streaming;

        let meta = DecodedFrameMeta {
            width: 15,
            height: 11,
            format: DecodedPixelFormat::La8,
            byte_len: 3,
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        let dir = env::temp_dir().join(format!(
            "fastconv-cpu-tiff-short-{}-{}",
            process::id(),
            CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir)?;
        assert!(matches!(
            encode_tiff_streaming(
                &dir.join("odd_la8.tif"),
                TiffCompression::DEFAULT,
                &[1_u8, 2, 3],
                meta,
                &mut Vec::new(),
                &mut Vec::new(),
                &NoopObserver,
            ),
            Err(PipelineError::DecodeFailed { .. })
        ));
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[cfg(feature = "img-tiff")]
    #[test]
    fn tiff_all_compression_modes_roundtrip_and_declare_their_tag()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::encode_tiff_streaming;
        use crate::decode::{DecodeTargetHint, decode_image_into};
        use fastconv_domain::{ImageBatchItem, ImageDimensions, ImageInputFormat};
        use fc_tiff::decoder::Decoder;
        use fc_tiff::tags::Tag;
        use std::fs::File;

        let id = CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-cpu-tiff-modes-{}-{id}", process::id()));
        fs::create_dir_all(&dir)?;

        let pixels: Vec<u8> = (0..17 * 13 * 3)
            .map(|i| u8::try_from((i * 29 + 7) % 256).unwrap_or(0))
            .collect();
        let meta = DecodedFrameMeta {
            width: 17,
            height: 13,
            format: DecodedPixelFormat::Rgb8,
            byte_len: pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        // TIFF compression tags: None=1, LZW=5, Deflate=8, PackBits=32773.
        let modes = [
            (
                "deflate_fast",
                TiffCompression::Deflate {
                    level: CompressionLevel::Fast,
                },
                8_u16,
            ),
            (
                "deflate_balanced",
                TiffCompression::Deflate {
                    level: CompressionLevel::Balanced,
                },
                8,
            ),
            (
                "deflate_best",
                TiffCompression::Deflate {
                    level: CompressionLevel::Best,
                },
                8,
            ),
            ("lzw", TiffCompression::Lzw, 5),
            ("packbits", TiffCompression::Packbits, 32_773),
            ("none", TiffCompression::None, 1),
        ];

        for (name, compression, expected_tag) in modes {
            let mut aux_buf = Vec::new();
            let target = dir.join(format!("{name}.tif"));
            let written = encode_tiff_streaming(
                &target,
                compression,
                &pixels,
                meta,
                &mut aux_buf,
                &mut Vec::new(),
                &NoopObserver,
            )?;
            assert_eq!(written, fs::metadata(&target)?.len());
            let mut decoder = Decoder::new(std::io::BufReader::new(File::open(&target)?))?;
            assert_eq!(
                decoder.get_tag_unsigned::<u16>(Tag::Compression)?,
                expected_tag,
                "compression tag for {name}"
            );

            let item = ImageBatchItem::new(
                target,
                dir.join(format!("{name}.png")),
                ImageInputFormat::Tiff,
                ImageDimensions::new(17, 13)?,
            )?;
            let mut file_bytes = Vec::new();
            let mut decoded_buf = Vec::new();
            let roundtrip = decode_image_into(
                &item,
                DecodeTargetHint::Native,
                &mut file_bytes,
                &mut decoded_buf,
            )?;
            assert_eq!(roundtrip.format, DecodedPixelFormat::Rgb8);
            assert_eq!(&decoded_buf[..roundtrip.byte_len], pixels.as_slice());
        }

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_encodes_lossless_and_lossy_roundtrips() -> Result<(), Box<dyn std::error::Error>> {
        use super::encode_jxl_into;
        use crate::decode::{DecodeTargetHint, decode_image_into};
        use fastconv_domain::{
            ImageBatchItem, ImageCompression, ImageDimensions, ImageInputFormat, ImageQuality,
        };

        let id = CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-cpu-jxl-{}-{id}", process::id()));
        fs::create_dir_all(&dir)?;

        let mut file_bytes = Vec::new();
        let mut decoded_buf = Vec::new();

        for level in [
            CompressionLevel::Fast,
            CompressionLevel::Balanced,
            CompressionLevel::Best,
        ] {
            for (name, format, channels) in [
                ("l8.jxl", DecodedPixelFormat::L8, 1_usize),
                ("la8.jxl", DecodedPixelFormat::La8, 2_usize),
                ("rgb8.jxl", DecodedPixelFormat::Rgb8, 3_usize),
                ("rgba8.jxl", DecodedPixelFormat::Rgba8, 4_usize),
            ] {
                let pixels: Vec<u8> = (0..16 * 16 * channels)
                    .map(|i| u8::try_from((i * 31 + 11) % 256).unwrap_or(0))
                    .collect();
                let meta = DecodedFrameMeta {
                    width: 16,
                    height: 16,
                    format,
                    byte_len: pixels.len(),
                    input_file_bytes: 1,
                    has_non_opaque_native_alpha: false,
                };
                let target = dir.join(format!("{level:?}_{name}"));
                let encoded =
                    encode_jxl_into(&target, ImageCompression::Lossless, level, &pixels, meta, 1)?;
                fs::write(&target, &encoded)?;

                let item = ImageBatchItem::new(
                    target,
                    dir.join(format!("{level:?}_{name}.out.png")),
                    ImageInputFormat::Jxl,
                    ImageDimensions::new(16, 16)?,
                )?;
                let roundtrip = decode_image_into(
                    &item,
                    DecodeTargetHint::Native,
                    &mut file_bytes,
                    &mut decoded_buf,
                )?;
                assert_eq!(roundtrip.width, 16);
                assert_eq!(roundtrip.height, 16);
                assert_eq!(roundtrip.format, format);
                assert_eq!(roundtrip.byte_len, pixels.len());
                assert_eq!(&decoded_buf[..roundtrip.byte_len], pixels.as_slice());
            }

            let lossy_pixels: Vec<u8> = (0..16 * 16 * 3)
                .map(|i| u8::try_from((i * 17) % 256).unwrap_or(0))
                .collect();
            let lossy_meta = DecodedFrameMeta {
                width: 16,
                height: 16,
                format: DecodedPixelFormat::Rgb8,
                byte_len: lossy_pixels.len(),
                input_file_bytes: 1,
                has_non_opaque_native_alpha: false,
            };
            let lossy_target = dir.join(format!("{level:?}_lossy.jxl"));
            let lossy_encoded = encode_jxl_into(
                &lossy_target,
                ImageCompression::Lossy {
                    quality: ImageQuality::new(80)?,
                },
                level,
                &lossy_pixels,
                lossy_meta,
                1,
            )?;
            fs::write(&lossy_target, &lossy_encoded)?;
            let lossy_item = ImageBatchItem::new(
                lossy_target,
                dir.join(format!("{level:?}_lossy.out.png")),
                ImageInputFormat::Jxl,
                ImageDimensions::new(16, 16)?,
            )?;
            let lossy_roundtrip = decode_image_into(
                &lossy_item,
                DecodeTargetHint::Native,
                &mut file_bytes,
                &mut decoded_buf,
            )?;
            assert_eq!(lossy_roundtrip.width, 16);
            assert_eq!(lossy_roundtrip.height, 16);
            assert_eq!(lossy_roundtrip.format, DecodedPixelFormat::Rgb8);
        }

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    // Regression: VarDCT HF groups after the first must land at their global
    // block coordinates (pixel origin and LF/DC lookup). A group-local
    // origin overwrote group 0 and left x >= group_dim unwritten/black,
    // with group 1 DCs read from group 0 blocks — invisible on single-group
    // (<=256px) and solid-color fixtures.
    #[cfg(feature = "img-jxl")]
    #[test]
    fn jxl_lossy_roundtrip_places_second_group_at_global_coordinates()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::encode_jxl_into;
        use crate::decode::{DecodeTargetHint, decode_image_into};
        use fastconv_domain::{
            ImageBatchItem, ImageCompression, ImageDimensions, ImageInputFormat, ImageQuality,
        };

        let id = CPU_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("fastconv-cpu-jxl-groups-{}-{id}", process::id()));
        fs::create_dir_all(&dir)?;

        let (width, height) = (320_usize, 32_usize);
        let pixels: Vec<u8> = (0..height * width * 3)
            .map(|i| {
                let x = (i / 3) % width;
                let y = i / (width * 3);
                let c = i % 3;
                let v = if x < 256 {
                    30 + c * 12 + y
                } else {
                    190 - c * 12 - y
                };
                u8::try_from(v.min(255)).unwrap_or(255)
            })
            .collect();
        let meta = DecodedFrameMeta {
            width: u32::try_from(width)?,
            height: u32::try_from(height)?,
            format: DecodedPixelFormat::Rgb8,
            byte_len: pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        let target = dir.join("wide_lossy.jxl");
        let encoded = encode_jxl_into(
            &target,
            ImageCompression::Lossy {
                quality: ImageQuality::new(90)?,
            },
            CompressionLevel::Balanced,
            &pixels,
            meta,
            1,
        )?;
        fs::write(&target, &encoded)?;

        let item = ImageBatchItem::new(
            target,
            dir.join("wide_lossy.out.png"),
            ImageInputFormat::Jxl,
            ImageDimensions::new(u32::try_from(width)?, u32::try_from(height)?)?,
        )?;
        let mut file_bytes = Vec::new();
        let mut decoded_buf = Vec::new();
        let roundtrip = decode_image_into(
            &item,
            DecodeTargetHint::Native,
            &mut file_bytes,
            &mut decoded_buf,
        )?;
        assert_eq!(roundtrip.width, u32::try_from(width)?);
        assert_eq!(roundtrip.format, DecodedPixelFormat::Rgb8);

        // Per-region mean absolute error stays small in BOTH group columns:
        // group 1 (x >= 256) must neither be black nor carry group 0 DCs.
        for region in [0..256_usize, 256..320_usize] {
            let mut err_sum = 0_u64;
            let mut count = 0_u64;
            for y in 0..height {
                for x in region.clone() {
                    for c in 0..3 {
                        let idx = (y * width + x) * 3 + c;
                        let got = i32::from(decoded_buf[idx]);
                        let want = i32::from(pixels[idx]);
                        err_sum += u64::try_from((got - want).abs()).unwrap_or(0);
                        count += 1;
                    }
                }
            }
            let mean_err = err_sum / count.max(1);
            assert!(
                mean_err <= 12,
                "region {region:?} mean abs error {mean_err} exceeds lossy tolerance"
            );
        }

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn png_levels_roundtrip_exactly_and_spend_more_effort_for_smaller_output()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Cursor;

        let width = 64_usize;
        let height = 48_usize;
        let pixels: Vec<u8> = (0..height * width * 3)
            .map(|i| u8::try_from((i / 3 % 16) * 13 + (i % 3) * 7).unwrap_or(0))
            .collect();
        let meta = DecodedFrameMeta {
            width: u32::try_from(width)?,
            height: u32::try_from(height)?,
            format: DecodedPixelFormat::Rgb8,
            byte_len: pixels.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };

        let mut sizes = Vec::new();
        for level in [
            CompressionLevel::Fast,
            CompressionLevel::Balanced,
            CompressionLevel::Best,
        ] {
            let mut encoded = Vec::new();
            let written = encode_png_to_writer(
                Path::new("levels.png"),
                &pixels,
                meta,
                level,
                &mut encoded,
                None::<&ThrottledProgress<'_, NoopObserver>>,
            )?;
            assert_eq!(usize::try_from(written)?, encoded.len());

            let mut reader = fc_png::Decoder::new(Cursor::new(&encoded))
                .read_info()
                .map_err(|err| format!("invalid PNG at {level}: {err}"))?;
            let mut decoded = vec![0_u8; reader.output_buffer_size().ok_or("PNG buffer")?];
            let frame = reader
                .next_frame(&mut decoded)
                .map_err(|err| format!("failed to decode PNG at {level}: {err}"))?;
            decoded.truncate(frame.buffer_size());
            assert_eq!(decoded, pixels, "pixel-exact PNG roundtrip at {level}");
            sizes.push(encoded.len());
        }
        assert!(
            sizes[2] <= sizes[0],
            "Best PNG should be <= Fast PNG: {sizes:?}"
        );
        Ok(())
    }

    #[test]
    fn webp_levels_roundtrip_lossy_and_lossless() -> Result<(), Box<dyn std::error::Error>> {
        use super::encode_webp_into;
        use fastconv_domain::ImageCompression;

        let rgb: Vec<u8> = (0..32_usize * 24 * 3)
            .map(|i| u8::try_from((i * 11) % 256).unwrap_or(0))
            .collect();
        let rgba: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, &[r, g, b])| [r, g, b, if i % 5 == 0 { 128 } else { 255 }])
            .collect();
        let opaque_meta = DecodedFrameMeta {
            width: 32,
            height: 24,
            format: DecodedPixelFormat::Rgb8,
            byte_len: rgb.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: false,
        };
        let alpha_meta = DecodedFrameMeta {
            width: 32,
            height: 24,
            format: DecodedPixelFormat::Rgba8,
            byte_len: rgba.len(),
            input_file_bytes: 1,
            has_non_opaque_native_alpha: true,
        };

        for level in [
            CompressionLevel::Fast,
            CompressionLevel::Balanced,
            CompressionLevel::Best,
        ] {
            let mut lossless = Vec::new();
            encode_webp_into(
                Path::new("lossless.webp"),
                ImageCompression::Lossless,
                level,
                &rgba,
                alpha_meta,
                &mut lossless,
            )?;
            let (decoded_rgba, w, h) = fc_webp::oneshot::decode_rgba(&lossless)?;
            assert_eq!((w, h), (32, 24));
            assert_eq!(decoded_rgba, rgba, "lossless WebP at {level}");

            let mut lossy = Vec::new();
            encode_webp_into(
                Path::new("lossy.webp"),
                ImageCompression::Lossy {
                    quality: ImageQuality::new(85)?,
                },
                level,
                &rgb,
                opaque_meta,
                &mut lossy,
            )?;
            let (decoded_rgb, w, h) = fc_webp::oneshot::decode_rgb(&lossy)?;
            assert_eq!((w, h), (32, 24));
            assert_eq!(decoded_rgb.len(), rgb.len());
            let diff: u64 = decoded_rgb
                .iter()
                .zip(&rgb)
                .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                .sum();
            assert!(
                diff < u64::try_from(rgb.len())? * 24,
                "lossy WebP at {level} diverged too far"
            );
        }
        Ok(())
    }

    #[test]
    fn simd_jpeg_buffer_matches_builtin_encoder() -> Result<(), Box<dyn std::error::Error>> {
        use super::SimdJpegBuffer;
        use fc_jpeg_dec::{ColorSpace, DecoderOptions, JpegDecoder};
        use fc_jpeg_enc::{
            ChromaSubsamplingMethod, ColorType as JpegColorType, Encoder as JpegEncoder,
            SamplingFactor,
        };

        fn decode_rgb(bytes: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let mut decoder = JpegDecoder::new_with_options(
                bytes,
                DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB),
            );
            decoder.decode_headers()?;
            let len = decoder
                .output_buffer_size()
                .ok_or_else(|| std::io::Error::other("missing JPEG output buffer size"))?;
            let mut out = vec![0_u8; len];
            decoder.decode_into(&mut out)?;
            Ok(out)
        }

        for (width, height) in [(16_u16, 16_u16), (53_u16, 37_u16), (17_u16, 15_u16)] {
            for bpp in [3_usize, 4] {
                let count = usize::from(width) * usize::from(height) * bpp;
                let mut pixels: Vec<u8> = (0..count)
                    .map(|i| u8::try_from((i * 29 + 13) % 256).unwrap_or(0))
                    .collect();
                if bpp == 4 {
                    for pixel in pixels.as_chunks_mut::<4>().0 {
                        pixel[3] = u8::MAX;
                    }
                }

                let mut simd_out = Vec::new();
                let adapter = SimdJpegBuffer::new(&pixels, bpp, width, height);
                let mut enc = JpegEncoder::new(&mut simd_out, 85);
                enc.set_sampling_factor(SamplingFactor::R_4_2_0);
                enc.set_chroma_subsampling_method(ChromaSubsamplingMethod::Nearest);
                enc.encode_image(&adapter)?;
                assert!(adapter.error.borrow().is_none(), "SIMD conversion failed");

                let mut scalar_out = Vec::new();
                let mut enc = JpegEncoder::new(&mut scalar_out, 85);
                enc.set_sampling_factor(SamplingFactor::R_4_2_0);
                enc.set_chroma_subsampling_method(ChromaSubsamplingMethod::Nearest);
                let color = if bpp == 3 {
                    JpegColorType::Rgb
                } else {
                    JpegColorType::Rgba
                };
                enc.encode(&pixels, width, height, color)?;

                let simd_len = simd_out.len();
                let scalar_len = scalar_out.len();
                assert!(
                    simd_len * 4 >= scalar_len * 3 && simd_len * 3 <= scalar_len * 4,
                    "byte size diverged at {width}x{height} bpp {bpp}: {simd_len} vs {scalar_len}"
                );
                let simd_rgb = decode_rgb(&simd_out)?;
                let scalar_rgb = decode_rgb(&scalar_out)?;
                assert_eq!(simd_rgb.len(), scalar_rgb.len());
                let squared_error: i64 = simd_rgb
                    .iter()
                    .zip(&scalar_rgb)
                    .map(|(&a, &b)| {
                        let d = i64::from(a.abs_diff(b));
                        d * d
                    })
                    .sum();
                let mse = squared_error / i64::try_from(simd_rgb.len())?;
                let psnr = if mse == 0 {
                    f64::INFINITY
                } else {
                    let mse_f64 = f64::from(u32::try_from(mse)?);
                    10.0 * (255.0_f64 * 255.0 / mse_f64).log10()
                };
                assert!(psnr > 32.0, "PSNR {psnr:.2} at {width}x{height} bpp {bpp}");
            }
        }
        Ok(())
    }
}
