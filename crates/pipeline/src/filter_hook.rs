//! Zero-cost spatial filter abstraction for the concrete pipeline backends.
//!
//! The pipeline never depends on a resize crate or on `fastconv-filters`:
//! callers (for example `fastconv-fx`) implement [`SpatialFilter`] and pass it
//! to a `*_with_filter` entry point. The historical `execute_*` functions pass
//! [`NoopSpatialFilter`], which is a zero-sized type and whose hooks are all
//! guarded by `is_active()`, so the default path pays no runtime cost.

use crate::PipelineError;

pub use crate::decode::DecodedPixelFormat;

/// Public name for the packed 8-bit pixel layouts a spatial filter may see.
pub type PackedFormat = DecodedPixelFormat;

/// One packed pixel buffer offered to a spatial filter.
#[derive(Debug, Clone, Copy)]
pub struct PackedSource<'a> {
    /// Packed bytes, tightly rows of `width` pixels.
    pub pixels: &'a [u8],
    /// Source width in pixels.
    pub width: u32,
    /// Source height in pixels.
    pub height: u32,
    /// Pixel layout of `pixels`.
    pub format: PackedFormat,
}

/// Result of a packed spatial filter: dimensions and pixel layout of `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedFilterResult {
    /// Destination width in pixels.
    pub width: u32,
    /// Destination height in pixels.
    pub height: u32,
    /// Destination pixel layout.
    pub format: PackedFormat,
    /// Number of valid bytes in the destination buffer.
    pub byte_len: usize,
}

/// Planar YUV420 source planes offered to a spatial filter.
#[derive(Debug, Clone, Copy)]
pub struct Yuv420Source<'a> {
    /// Luma plane (`width * height`).
    pub y: &'a [u8],
    /// First chroma plane (`width/2 * height/2`).
    pub u: &'a [u8],
    /// Second chroma plane (`width/2 * height/2`).
    pub v: &'a [u8],
    /// Source width (even).
    pub width: u32,
    /// Source height (even).
    pub height: u32,
}

/// Reusable destination for a planar YUV420 spatial filter.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Yuv420Destination {
    /// Destination width (even).
    pub width: u32,
    /// Destination height (even).
    pub height: u32,
    /// Luma plane.
    pub y: Vec<u8>,
    /// First chroma plane.
    pub u: Vec<u8>,
    /// Second chroma plane.
    pub v: Vec<u8>,
}

/// Interleaved NV12 source planes offered to a spatial filter.
#[derive(Debug, Clone, Copy)]
pub struct Nv12Source<'a> {
    /// Luma plane with byte pitch `y_pitch`.
    pub y: &'a [u8],
    /// Interleaved U/V plane with byte pitch `uv_pitch`.
    pub uv: &'a [u8],
    /// Source width (even).
    pub width: u32,
    /// Source height (even).
    pub height: u32,
    /// Byte stride of a luma row.
    pub y_pitch: usize,
    /// Byte stride of an interleaved chroma row.
    pub uv_pitch: usize,
}

/// Reusable destination for an NV12 spatial filter.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Nv12Destination {
    /// Destination width (even).
    pub width: u32,
    /// Destination height (even).
    pub height: u32,
    /// Luma plane.
    pub y: Vec<u8>,
    /// Interleaved U/V plane.
    pub uv: Vec<u8>,
}

/// A caller-provided spatial filter with per-worker state.
///
/// Implementors keep all reusable resizers/scratch inside [`Self::State`] so a
/// worker processes a whole stream without per-frame heap allocation. Every
/// method is optional: a filter that only scales packed images can leave the
/// YUV/NV12 methods at their default implementations.
pub trait SpatialFilter: Send + Sync {
    /// Mutable state owned by one worker thread.
    type State: Send;

    /// Creates fresh state for one worker.
    fn new_state(&self) -> Self::State;

    /// Whether this filter performs any work. Inactive filters skip every hook.
    fn is_active(&self) -> bool;

    /// Resolves the dimensions this filter will produce for a given source.
    ///
    /// Backends that must size GPU sessions or reusable scratch before decoding
    /// use this method. The default is the identity transform. A filter that
    /// cannot resolve its target must return an error rather than silently
    /// falling back to the source geometry: callers use this to size GPU
    /// sessions and decoded-frame budgets before the `filter_*` hooks run.
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the target cannot be
    /// resolved for the given source dimensions.
    fn target_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
        Ok((width, height))
    }

    /// Upper bound on scratch memory one worker's filter state may retain
    /// *outside* the pipeline's reusable destination buffer, in bytes.
    ///
    /// Extraction charges this per active worker in addition to the resolved
    /// destination so every allocation stays inside the single 256 MiB pixel
    /// budget. Filters that keep all scratch in their destination, and inactive
    /// filters, keep the zero default. Implementations must saturate rather
    /// than overflow when the geometry is extreme.
    fn workspace_bytes(
        &self,
        _src_width: u32,
        _src_height: u32,
        _dst_width: u32,
        _dst_height: u32,
    ) -> u64 {
        0
    }

    /// Filters packed pixels into `dst` (a reusable worker buffer).
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable or the filter cannot perform this operation.
    fn filter_packed(
        &self,
        _state: &mut Self::State,
        _dst: &mut Vec<u8>,
        _src: PackedSource<'_>,
    ) -> Result<PackedFilterResult, PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter does not support packed pixels".to_owned(),
        })
    }

    /// Filters planar YUV420 into `dst` (a reusable worker destination).
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable or the filter cannot perform this operation.
    fn filter_yuv420(
        &self,
        _state: &mut Self::State,
        _dst: &mut Yuv420Destination,
        _src: Yuv420Source<'_>,
    ) -> Result<(), PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter does not support planar YUV420".to_owned(),
        })
    }

    /// Filters interleaved NV12 into `dst` (a reusable worker destination).
    ///
    /// # Errors
    ///
    /// Returns [`PipelineError::SpatialFilterFailed`] when the input is not
    /// representable or the filter cannot perform this operation.
    fn filter_nv12(
        &self,
        _state: &mut Self::State,
        _dst: &mut Nv12Destination,
        _src: Nv12Source<'_>,
    ) -> Result<(), PipelineError> {
        Err(PipelineError::SpatialFilterFailed {
            reason: "this spatial filter does not support interleaved NV12".to_owned(),
        })
    }
}

/// The default, zero-sized spatial filter used by every historical entry point.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopSpatialFilter;

impl SpatialFilter for NoopSpatialFilter {
    type State = ();

    fn new_state(&self) -> Self::State {}

    fn is_active(&self) -> bool {
        false
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        NoopSpatialFilter, Nv12Destination, Nv12Source, PackedFilterResult, PackedFormat,
        PackedSource, SpatialFilter, Yuv420Destination, Yuv420Source,
    };
    use crate::PipelineError;
    use fastconv_domain::{
        AnimationLoop, CompressionLevel, FrameSequencePlan, ImageBatchItem, ImageBatchPlan,
        ImageDimensions, ImageExecutionMode, ImageInputFormat, StackExecutionMode, StackFps,
        StackFrame, StackTargetFormat, VideoQuality,
    };
    use std::fs;
    use std::mem::size_of;
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};
    use std::process;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static PACKED_CALLS: AtomicUsize = AtomicUsize::new(0);
    static YUV_CALLS: AtomicUsize = AtomicUsize::new(0);
    static NV12_CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Nearest-neighbour test filter that always produces a fixed target size.
    pub(crate) struct TargetFilter {
        pub(crate) width: u32,
        pub(crate) height: u32,
    }

    impl SpatialFilter for TargetFilter {
        type State = ();

        fn new_state(&self) -> Self::State {}

        fn is_active(&self) -> bool {
            true
        }

        fn target_dimensions(
            &self,
            _width: u32,
            _height: u32,
        ) -> Result<(u32, u32), PipelineError> {
            Ok((self.width, self.height))
        }

        fn filter_packed(
            &self,
            _state: &mut Self::State,
            dst: &mut Vec<u8>,
            src: PackedSource<'_>,
        ) -> Result<PackedFilterResult, PipelineError> {
            PACKED_CALLS.fetch_add(1, Ordering::Relaxed);
            let channels = match src.format {
                PackedFormat::L8 => 1_usize,
                PackedFormat::La8 => 2,
                PackedFormat::Rgb8 => 3,
                PackedFormat::Rgba8 => 4,
            };
            let (sw, sh) = (
                usize::try_from(src.width).unwrap_or(0),
                usize::try_from(src.height).unwrap_or(0),
            );
            let (dw, dh) = (
                usize::try_from(self.width).unwrap_or(0),
                usize::try_from(self.height).unwrap_or(0),
            );
            let needed = dw * dh * channels;
            if dst.len() < needed {
                dst.try_reserve_exact(needed - dst.len()).map_err(|_| {
                    PipelineError::SpatialFilterFailed {
                        reason: "test filter allocation failed".to_owned(),
                    }
                })?;
            }
            dst.resize(needed, 0);
            for y in 0..dh {
                let sy = y * sh / dh.max(1);
                for x in 0..dw {
                    let sx = x * sw / dw.max(1);
                    let src_at = (sy * sw + sx) * channels;
                    let dst_at = (y * dw + x) * channels;
                    for c in 0..channels {
                        dst[dst_at + c] = src.pixels.get(src_at + c).copied().unwrap_or(0);
                    }
                }
            }
            Ok(PackedFilterResult {
                width: self.width,
                height: self.height,
                format: src.format,
                byte_len: needed,
            })
        }

        fn filter_yuv420(
            &self,
            _state: &mut Self::State,
            dst: &mut Yuv420Destination,
            src: Yuv420Source<'_>,
        ) -> Result<(), PipelineError> {
            YUV_CALLS.fetch_add(1, Ordering::Relaxed);
            let (dw, dh) = (self.width, self.height);
            let (sw, sh) = (src.width, src.height);
            let plane = |src: &[u8], w: u32, h: u32| -> Vec<u8> {
                let (usize_w, usize_h) = (
                    usize::try_from(w).unwrap_or(0),
                    usize::try_from(h).unwrap_or(0),
                );
                let (dw, dh) = (
                    usize::try_from(self.width).unwrap_or(0),
                    usize::try_from(self.height).unwrap_or(0),
                );
                (0..dh)
                    .flat_map(|y| {
                        let sy = y * usize_h / dh.max(1);
                        (0..dw).map(move |x| {
                            let sx = x * usize_w / dw.max(1);
                            src.get(sy * usize_w + sx).copied().unwrap_or(0)
                        })
                    })
                    .collect()
            };
            dst.y = plane(src.y, sw, sh);
            dst.u = plane(src.u, sw / 2, sh / 2);
            dst.v = plane(src.v, sw / 2, sh / 2);
            dst.width = dw;
            dst.height = dh;
            Ok(())
        }

        fn filter_nv12(
            &self,
            _state: &mut Self::State,
            dst: &mut Nv12Destination,
            src: Nv12Source<'_>,
        ) -> Result<(), PipelineError> {
            NV12_CALLS.fetch_add(1, Ordering::Relaxed);
            let data = self.filter_packed(
                &mut (),
                &mut dst.y,
                PackedSource {
                    pixels: src.y,
                    width: src.width,
                    height: src.height,
                    format: PackedFormat::L8,
                },
            )?;
            self.filter_packed(
                &mut (),
                &mut dst.uv,
                PackedSource {
                    pixels: src.uv,
                    width: src.width / 2,
                    height: src.height / 2,
                    format: PackedFormat::La8,
                },
            )?;
            dst.width = data.width;
            dst.height = data.height;
            Ok(())
        }
    }

    fn noop_filter_is_zero_sized_and_inactive() {
        assert_eq!(size_of::<NoopSpatialFilter>(), 0);
        let filter = NoopSpatialFilter;
        assert!(!filter.is_active());
        filter.new_state();
    }

    #[test]
    fn zero_sized_noop_and_test_filter_are_wired() {
        noop_filter_is_zero_sized_and_inactive();
        let filter = TargetFilter {
            width: 16,
            height: 12,
        };
        assert!(filter.is_active());
        assert_eq!(size_of::<<TargetFilter as SpatialFilter>::State>(), 0);
        // Neither the no-op filter nor the nearest-neighbour test filter keeps
        // scratch outside its destination, so both add zero per-worker charge.
        assert_eq!(filter.workspace_bytes(3840, 2160, 1920, 1080), 0);
        assert_eq!(NoopSpatialFilter.workspace_bytes(3840, 2160, 1920, 1080), 0);
    }

    fn temp_dir(label: &str) -> Result<PathBuf, PipelineError> {
        let dir = std::env::temp_dir().join(format!(
            "fastconv-filter-hook-{label}-{}-{}",
            process::id(),
            PACKED_CALLS.load(Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(dir)
    }

    fn write_png(path: &Path, width: u32, height: u32) -> Result<(), PipelineError> {
        let file = fs::File::create(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        let pixels = vec![96_u8; (width * height * 3) as usize];
        writer
            .write_image_data(&pixels)
            .map_err(|err| PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })
    }

    fn read_png_dimensions(path: &Path) -> Result<(u32, u32), PipelineError> {
        let decoder = png::Decoder::new(std::io::BufReader::new(fs::File::open(path).map_err(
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
    fn image_batch_filter_scales_decoded_pixels() -> Result<(), PipelineError> {
        let root = temp_dir("image")?;
        let source = root.join("source.png");
        let target = root.join("out.png");
        write_png(&source, 32, 24)?;
        let item = ImageBatchItem::new(
            source,
            target.clone(),
            ImageInputFormat::Png,
            ImageDimensions::new(32, 24).map_err(|e| PipelineError::DecodeFailed {
                path: target.clone(),
                reason: e.to_string(),
            })?,
        )
        .map_err(|e| PipelineError::DecodeFailed {
            path: target.clone(),
            reason: e.to_string(),
        })?;
        let plan = ImageBatchPlan::new(
            vec![item],
            ImageExecutionMode::CpuPng {
                level: CompressionLevel::Fast,
            },
            NonZeroUsize::MIN,
        )
        .map_err(|e| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: e.to_string(),
        })?;
        let before = PACKED_CALLS.load(Ordering::Relaxed);
        let report = crate::execute_image_batch_with_filter(
            &plan,
            &TargetFilter {
                width: 16,
                height: 12,
            },
        )?;
        assert_eq!(report.files_converted().get(), 1);
        assert!(PACKED_CALLS.load(Ordering::Relaxed) > before);
        assert_eq!(read_png_dimensions(&target)?, (16, 12));
        fs::remove_dir_all(&root).map_err(|source| PipelineError::Io {
            path: root.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn mixed_resolution_stack_requires_and_invokes_filter() -> Result<(), PipelineError> {
        let root = temp_dir("stack")?;
        let (a, b, target) = (
            root.join("a.png"),
            root.join("b.png"),
            root.join("out.webp"),
        );
        write_png(&a, 32, 24)?;
        write_png(&b, 16, 12)?;
        let dim = |w, h| {
            ImageDimensions::new(w, h).map_err(|e| PipelineError::DecodeFailed {
                path: target.clone(),
                reason: e.to_string(),
            })
        };
        let frames = vec![
            StackFrame::with_dimensions(a.clone(), ImageInputFormat::Png, false, dim(32, 24)?)
                .map_err(|e| PipelineError::DecodeFailed {
                    path: a.clone(),
                    reason: e.to_string(),
                })?,
            StackFrame::with_dimensions(b.clone(), ImageInputFormat::Png, false, dim(16, 12)?)
                .map_err(|e| PipelineError::DecodeFailed {
                    path: b.clone(),
                    reason: e.to_string(),
                })?,
        ];
        let plan = FrameSequencePlan::new(
            frames,
            dim(16, 12)?,
            StackFps::DEFAULT,
            target.clone(),
            StackExecutionMode::animation(
                StackTargetFormat::Webp,
                VideoQuality::DEFAULT,
                AnimationLoop::Infinite,
            ),
            NonZeroUsize::MIN,
        )
        .map_err(|e| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: e.to_string(),
        })?;
        // Without a filter the mixed geometry is rejected at execution time.
        assert!(crate::execute_frame_sequence(&plan).is_err());
        let before = PACKED_CALLS.load(Ordering::Relaxed);
        let report = crate::execute_frame_sequence_with_filter(
            &plan,
            &TargetFilter {
                width: 16,
                height: 12,
            },
        )?;
        assert_eq!(report.frames_encoded().get(), 2);
        assert!(PACKED_CALLS.load(Ordering::Relaxed) >= before + 2);
        fs::remove_dir_all(&root).map_err(|source| PipelineError::Io {
            path: root.clone(),
            source,
        })?;
        Ok(())
    }
}
