//! Bridges `fastconv-filters` resizers into `fastconv-pipeline`'s spatial hook.
//!
//! The pipeline deliberately knows nothing about resizing. `fastconv-fx` owns
//! this adapter, keeps one resizer per worker, and only instantiates it when a
//! scale was requested; every unfiltered command keeps using the zero-sized
//! `NoopSpatialFilter` entry points.

use fastconv_domain::{
    AudioSpeedMode, ImageDimensions, ImageFilterChain, ResizeAlgorithm as DomainResizeAlgorithm,
    ScaleSpec, VideoCodec, VideoFilterChain, VideoTrackAction, VideoTranscodePlan,
};
use fastconv_filters::{
    DEFAULT_MAX_SCALE_BUFFER_BYTES, PackedPixelFormat, PackedResizer, ResizeAlgorithm,
    Yuv420Resizer,
};
use fastconv_pipeline::{
    Nv12Destination, Nv12Source, PackedFilterResult, PackedFormat, PackedSource, PipelineError,
    SpatialFilter, Yuv420Destination, Yuv420Source,
};

use crate::{duplicate_flag, flag_value};

/// CLI-collected scale request shared by every image-bearing subcommand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ScaleArgs {
    pub(crate) scale: Option<ScaleSpec>,
    pub(crate) algorithm: DomainResizeAlgorithm,
}

impl ScaleArgs {
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        self.scale.is_some()
    }

    #[must_use]
    pub(crate) const fn image_chain(self) -> ImageFilterChain {
        ImageFilterChain::new(self.scale, self.algorithm)
    }

    #[must_use]
    pub(crate) const fn video_chain(self) -> VideoFilterChain {
        VideoFilterChain::new(
            self.scale,
            self.algorithm,
            None,
            AudioSpeedMode::PreservePitch,
        )
    }
}

/// Consumes one `--scale` / `--scale-algo` flag in either `--flag value` or
/// `--flag=value` form. Returns the next argument index when it matched.
///
/// # Errors
///
/// Returns a diagnostic for a duplicate flag, a missing value, or an invalid
/// scale specification or algorithm name.
pub(crate) fn consume_scale_flag(
    arg: &str,
    args: &[&str],
    index: usize,
    scale: &mut Option<ScaleSpec>,
    algorithm: &mut Option<DomainResizeAlgorithm>,
) -> Result<Option<usize>, String> {
    if let Some(raw) = arg
        .strip_prefix("--scale")
        .and_then(|rest| rest.strip_prefix('='))
    {
        if scale.is_some() {
            return Err(duplicate_flag("--scale"));
        }
        *scale = Some(parse_scale(raw)?);
        return Ok(Some(index + 1));
    }
    if let Some(raw) = arg
        .strip_prefix("--scale-algo")
        .and_then(|rest| rest.strip_prefix('='))
    {
        if algorithm.is_some() {
            return Err(duplicate_flag("--scale-algo"));
        }
        *algorithm = Some(parse_algorithm(raw)?);
        return Ok(Some(index + 1));
    }
    match arg {
        "--scale" => {
            if scale.is_some() {
                return Err(duplicate_flag("--scale"));
            }
            let raw = flag_value(args, index, "--scale")?;
            *scale = Some(parse_scale(raw)?);
            Ok(Some(index + 2))
        }
        "--scale-algo" => {
            if algorithm.is_some() {
                return Err(duplicate_flag("--scale-algo"));
            }
            let raw = flag_value(args, index, "--scale-algo")?;
            *algorithm = Some(parse_algorithm(raw)?);
            Ok(Some(index + 2))
        }
        _ => Ok(None),
    }
}

fn parse_scale(raw: &str) -> Result<ScaleSpec, String> {
    ScaleSpec::parse(raw).map_err(|err| err.to_string())
}

fn parse_algorithm(raw: &str) -> Result<DomainResizeAlgorithm, String> {
    DomainResizeAlgorithm::parse(raw).map_err(|err| err.to_string())
}

/// Rejects a scale flag left over after parsing all supported flags.
///
/// # Errors
///
/// Returns `--scale-algo requires --scale` when an algorithm was given without
/// a target resolution.
pub(crate) fn finish_scale(
    scale: Option<ScaleSpec>,
    algorithm: Option<DomainResizeAlgorithm>,
) -> Result<ScaleArgs, String> {
    if algorithm.is_some() && scale.is_none() {
        return Err("--scale-algo requires --scale".to_owned());
    }
    Ok(ScaleArgs {
        scale,
        algorithm: algorithm.unwrap_or_default(),
    })
}

/// Rejection message for commands that have no pixel path (`audio`, `remux`).
#[must_use]
pub(crate) fn scale_flag_rejection(arg: &str, command: &str) -> Option<String> {
    let flag = if arg == "--scale" || arg.starts_with("--scale=") {
        Some("--scale")
    } else if arg == "--scale-algo" || arg.starts_with("--scale-algo=") {
        Some("--scale-algo")
    } else {
        None
    }?;
    Some(format!(
        "{flag} is not supported for `{command}`; use `fastconv-fx convert` or `fastconv-fx video` to resize pixels"
    ))
}

/// Resolution alignment and maximum axis shared by a transcode plan's encoded
/// tracks: even axes when any codec needs them and the tightest axis budget.
///
/// One filter serves every encoded track, so this folds all encoded items the
/// way `validate_video_transcode_plan` validates each of them individually.
#[must_use]
pub(crate) fn video_geometry(plan: &VideoTranscodePlan) -> (u32, u32) {
    let mut encoded = plan
        .items()
        .iter()
        .filter_map(|item| match item.video_action() {
            VideoTrackAction::Encode(mode) => Some(mode.codec().as_video_codec()),
            VideoTrackAction::Copy => None,
        });
    let Some(first) = encoded.next() else {
        return codec_geometry(VideoCodec::Unknown);
    };
    encoded.fold(codec_geometry(first), |(alignment, max_dim), codec| {
        let (codec_alignment, codec_max_dim) = codec_geometry(codec);
        (alignment.max(codec_alignment), max_dim.min(codec_max_dim))
    })
}

fn codec_geometry(codec: VideoCodec) -> (u32, u32) {
    match codec {
        VideoCodec::Mjpeg => (1, 8192),
        VideoCodec::Webp => (1, 16_383),
        VideoCodec::Gif => (1, 65_535),
        VideoCodec::Heic => (1, 131_072),
        VideoCodec::Apng | VideoCodec::Jxl | VideoCodec::Avif => (1, u32::MAX),
        VideoCodec::H264
        | VideoCodec::Hevc
        | VideoCodec::Av1
        | VideoCodec::Vp9
        | VideoCodec::Aac
        | VideoCodec::Opus
        | VideoCodec::Mp3
        | VideoCodec::Vorbis
        | VideoCodec::Flac
        | VideoCodec::Pcm
        | VideoCodec::TimedText
        | VideoCodec::Unknown => (2, 65_535),
    }
}

/// How a filter resolves its output geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScaleTarget {
    /// Resolve from each source's dimensions (images, frames, transcodes).
    Dynamic {
        scale: ScaleSpec,
        alignment: u32,
        max_dim: u32,
    },
    /// Normalize every frame to one pre-resolved size (`stack --scale`).
    Fixed { width: u32, height: u32 },
}

/// Reusable per-worker state: one resizer for packed pixels and one for
/// planar YUV420 / interleaved NV12. All scratch lives here so a worker that
/// processes a whole stream performs no per-frame allocation.
#[derive(Debug)]
pub(crate) struct State {
    packed: PackedResizer,
    yuv: Yuv420Resizer,
}

/// The only spatial filter `fastconv-fx` ever installs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScaleSpatialFilter {
    target: ScaleTarget,
    algorithm: ResizeAlgorithm,
}

impl ScaleSpatialFilter {
    #[must_use]
    pub(crate) fn dynamic(
        scale: ScaleSpec,
        algorithm: DomainResizeAlgorithm,
        alignment: u32,
        max_dim: u32,
    ) -> Self {
        Self {
            target: ScaleTarget::Dynamic {
                scale,
                alignment,
                max_dim,
            },
            algorithm: algorithm.into(),
        }
    }

    #[must_use]
    pub(crate) fn fixed(dimensions: ImageDimensions, algorithm: DomainResizeAlgorithm) -> Self {
        Self {
            target: ScaleTarget::Fixed {
                width: dimensions.width().get(),
                height: dimensions.height().get(),
            },
            algorithm: algorithm.into(),
        }
    }

    /// Fallible resolution used by the `filter_*` hooks: an unresolvable scale
    /// must surface as [`PipelineError::SpatialFilterFailed`] rather than
    /// silently degrading to an identity resize.
    fn resolve_target(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
        match self.target {
            ScaleTarget::Fixed { width, height } => Ok((width, height)),
            ScaleTarget::Dynamic {
                scale,
                alignment,
                max_dim,
            } => {
                let resolved = scale
                    .resolve(width, height, alignment, max_dim)
                    .map_err(filter_error)?;
                Ok((resolved.width().get(), resolved.height().get()))
            }
        }
    }
}

fn filter_error(err: impl std::fmt::Display) -> PipelineError {
    PipelineError::SpatialFilterFailed {
        reason: err.to_string(),
    }
}

/// Conservative retention factor for the FIR resizer's reused intermediate and
/// alpha images: a worker that later sees a larger frame may regrow them
/// without releasing the previous capacity.
const WORKSPACE_GROWTH_FACTOR: u64 = 2;

/// Saturated RGBA8 upper bound used when the filters crate cannot produce an
/// estimate; treating an estimate failure as zero would leave a real allocation
/// uncharged.
fn rgba_upper_bound(width: u32, height: u32) -> usize {
    usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .unwrap_or(usize::MAX)
}

fn packed_format(format: PackedFormat) -> PackedPixelFormat {
    match format {
        PackedFormat::L8 => PackedPixelFormat::L8,
        PackedFormat::La8 => PackedPixelFormat::La8,
        PackedFormat::Rgb8 => PackedPixelFormat::Rgb8,
        PackedFormat::Rgba8 => PackedPixelFormat::Rgba8,
    }
}

impl SpatialFilter for ScaleSpatialFilter {
    type State = State;

    fn new_state(&self) -> Self::State {
        State {
            packed: PackedResizer::new(),
            yuv: Yuv420Resizer::new(),
        }
    }

    fn is_active(&self) -> bool {
        true
    }

    /// Geometry preflight uses the same fallible resolution as the `filter_*`
    /// hooks, so a bad scale is an error before any GPU session or decoded-byte
    /// budget is sized — never a silent identity resize.
    fn target_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
        self.resolve_target(width, height)
    }

    /// The FIR kernels retain an alpha/intermediate image plus coefficient
    /// tables in the worker's resizer state, outside the pooled destination.
    /// Charge their upper bound per worker so two 4K scalers cannot silently
    /// push the extraction past its 256 MiB pixel budget.
    fn workspace_bytes(
        &self,
        src_width: u32,
        src_height: u32,
        dst_width: u32,
        dst_height: u32,
    ) -> u64 {
        let bounds = fastconv_filters::resize_workspace_upper_bound(
            src_width,
            src_height,
            dst_width,
            dst_height,
            4,
            true,
            self.algorithm,
            DEFAULT_MAX_SCALE_BUFFER_BYTES,
        );
        let (retained, tables) = match bounds {
            Ok(bounds) => bounds,
            Err(_) => (
                rgba_upper_bound(src_width, src_height),
                rgba_upper_bound(dst_width, dst_height),
            ),
        };
        let bytes = u64::try_from(retained)
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(tables).unwrap_or(u64::MAX));
        bytes.saturating_mul(WORKSPACE_GROWTH_FACTOR)
    }

    fn filter_packed(
        &self,
        state: &mut Self::State,
        dst: &mut Vec<u8>,
        src: PackedSource<'_>,
    ) -> Result<PackedFilterResult, PipelineError> {
        let (width, height) = self.resolve_target(src.width, src.height)?;
        state
            .packed
            .resize_into(
                src.pixels,
                src.width,
                src.height,
                packed_format(src.format),
                dst,
                width,
                height,
                self.algorithm,
            )
            .map_err(filter_error)?;
        Ok(PackedFilterResult {
            width,
            height,
            format: src.format,
            byte_len: dst.len(),
        })
    }

    fn filter_yuv420(
        &self,
        state: &mut Self::State,
        dst: &mut Yuv420Destination,
        src: Yuv420Source<'_>,
    ) -> Result<(), PipelineError> {
        let (width, height) = self.resolve_target(src.width, src.height)?;
        state
            .yuv
            .resize_yuv420_into(
                src.y,
                src.u,
                src.v,
                src.width,
                src.height,
                &mut dst.y,
                &mut dst.u,
                &mut dst.v,
                width,
                height,
                self.algorithm,
            )
            .map_err(filter_error)?;
        dst.width = width;
        dst.height = height;
        Ok(())
    }

    fn filter_nv12(
        &self,
        state: &mut Self::State,
        dst: &mut Nv12Destination,
        src: Nv12Source<'_>,
    ) -> Result<(), PipelineError> {
        let (width, height) = self.resolve_target(src.width, src.height)?;
        let y_pitch = usize::try_from(width).map_err(|_| filter_error("destination width"))?;
        let uv_pitch = y_pitch;
        state
            .yuv
            .resize_nv12_into(
                src.y,
                src.uv,
                src.width,
                src.height,
                src.y_pitch,
                src.uv_pitch,
                &mut dst.y,
                &mut dst.uv,
                width,
                height,
                y_pitch,
                uv_pitch,
                self.algorithm,
            )
            .map_err(filter_error)?;
        dst.width = width;
        dst.height = height;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ScaleArgs, ScaleSpatialFilter, ScaleTarget, consume_scale_flag, finish_scale,
        scale_flag_rejection,
    };
    use fastconv_domain::{ImageDimensions, ResizeAlgorithm, ScaleSpec};
    use fastconv_pipeline::{
        Nv12Destination, Nv12Source, PackedFormat, PackedSource, SpatialFilter, Yuv420Destination,
        Yuv420Source,
    };
    use std::num::NonZeroU32;

    fn nz(value: u32) -> NonZeroU32 {
        NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
    }

    #[test]
    fn consumes_both_flag_syntaxes_and_all_spec_forms() -> Result<(), String> {
        for (raw, expected) in [
            (
                "32x24",
                ScaleSpec::Exact {
                    width: nz(32),
                    height: nz(24),
                },
            ),
            ("32x?", ScaleSpec::FitWidth { width: nz(32) }),
            ("?x24", ScaleSpec::FitHeight { height: nz(24) }),
            (
                "fit:32x24",
                ScaleSpec::FitBox {
                    max_width: nz(32),
                    max_height: nz(24),
                },
            ),
        ] {
            for args in [vec!["--scale", raw], vec![&format!("--scale={raw}")]] {
                let mut scale = None;
                let mut algorithm = None;
                let mut index = 0_usize;
                while index < args.len() {
                    if let Some(next) =
                        consume_scale_flag(args[index], &args, index, &mut scale, &mut algorithm)?
                    {
                        index = next;
                    } else {
                        return Err(format!("unparsed flag {}", args[index]));
                    }
                }
                assert_eq!(scale, Some(expected), "--scale {raw}");
            }
        }
        for raw in ["bilinear", "bicubic", "lanczos3", "BICUBIC"] {
            for args in [
                vec!["--scale-algo", raw],
                vec![&format!("--scale-algo={raw}")],
            ] {
                let mut scale = None;
                let mut algorithm = None;
                let mut index = 0_usize;
                while index < args.len() {
                    if let Some(next) =
                        consume_scale_flag(args[index], &args, index, &mut scale, &mut algorithm)?
                    {
                        index = next;
                    } else {
                        return Err(format!("unparsed flag {}", args[index]));
                    }
                }
                assert!(algorithm.is_some(), "--scale-algo {raw}");
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_duplicates_invalid_values_and_orphan_algorithm() {
        let mut scale = Some(ScaleSpec::FitWidth { width: nz(16) });
        let mut algorithm = None;
        assert!(
            consume_scale_flag(
                "--scale",
                &["--scale", "16x12"],
                0,
                &mut scale,
                &mut algorithm
            )
            .is_err()
        );
        assert!(
            consume_scale_flag(
                "--scale=16x12",
                &["--scale=16x12"],
                0,
                &mut scale,
                &mut algorithm
            )
            .is_err()
        );
        let mut scale = None;
        assert!(
            consume_scale_flag("--scale", &["--scale"], 0, &mut scale, &mut algorithm).is_err()
        );
        assert!(
            consume_scale_flag(
                "--scale=0x0",
                &["--scale=0x0"],
                0,
                &mut scale,
                &mut algorithm
            )
            .is_err()
        );
        assert!(
            consume_scale_flag(
                "--scale=?x?",
                &["--scale=?x?"],
                0,
                &mut scale,
                &mut algorithm
            )
            .is_err()
        );
        assert!(
            consume_scale_flag(
                "--scale-algo=nearest",
                &["--scale-algo=nearest"],
                0,
                &mut scale,
                &mut algorithm
            )
            .is_err()
        );
        assert!(consume_scale_flag("--other", &["--other"], 0, &mut scale, &mut algorithm).is_ok());
        assert_eq!(
            finish_scale(None, Some(ResizeAlgorithm::Bicubic)),
            Err("--scale-algo requires --scale".to_owned())
        );
        assert_eq!(
            finish_scale(None, None),
            Ok(ScaleArgs {
                scale: None,
                algorithm: ResizeAlgorithm::Lanczos3
            })
        );
    }

    #[test]
    fn rejects_scale_flags_on_pixel_less_commands() {
        for command in ["audio", "remux"] {
            for arg in [
                "--scale",
                "--scale=16x12",
                "--scale-algo",
                "--scale-algo=bicubic",
            ] {
                let message = scale_flag_rejection(arg, command)
                    .unwrap_or_else(|| format!("{arg} was not rejected"));
                assert!(message.contains("--scale"), "{message}");
                assert!(message.contains(command), "{message}");
            }
            assert!(scale_flag_rejection("--threads", command).is_none());
        }
    }

    #[test]
    fn dynamic_and_fixed_target_dimensions_match_the_spec() -> Result<(), String> {
        let scale = ScaleSpec::Exact {
            width: nz(16),
            height: nz(12),
        };
        let dynamic = ScaleSpatialFilter::dynamic(scale, ResizeAlgorithm::Bilinear, 1, u32::MAX);
        assert_eq!(
            dynamic
                .target_dimensions(32, 24)
                .map_err(|err| err.to_string())?,
            (16, 12)
        );
        assert_eq!(
            dynamic
                .target_dimensions(64, 48)
                .map_err(|err| err.to_string())?,
            (16, 12)
        );
        let fit = ScaleSpatialFilter::dynamic(
            ScaleSpec::FitWidth { width: nz(20) },
            ResizeAlgorithm::Bicubic,
            2,
            u32::MAX,
        );
        assert_eq!(
            fit.target_dimensions(40, 30)
                .map_err(|err| err.to_string())?,
            (20, 16)
        );
        let fixed = ScaleSpatialFilter::fixed(
            ImageDimensions::new(8, 6).map_err(|err| err.to_string())?,
            ResizeAlgorithm::Lanczos3,
        );
        assert_eq!(
            fixed
                .target_dimensions(32, 24)
                .map_err(|err| err.to_string())?,
            (8, 6)
        );
        assert_eq!(
            fixed
                .target_dimensions(16, 12)
                .map_err(|err| err.to_string())?,
            (8, 6)
        );
        assert!(dynamic.is_active());
        assert_eq!(
            dynamic.target,
            ScaleTarget::Dynamic {
                scale,
                alignment: 1,
                max_dim: u32::MAX
            }
        );
        Ok(())
    }

    #[test]
    fn target_dimensions_never_falls_back_to_identity_on_unresolvable_scale() {
        // Odd target width with alignment 2 cannot be resolved. Geometry
        // preflight must surface that error instead of silently sizing GPU
        // sessions and decoded-frame budgets at the source geometry.
        let filter = ScaleSpatialFilter::dynamic(
            ScaleSpec::Exact {
                width: nz(17),
                height: nz(12),
            },
            ResizeAlgorithm::Bilinear,
            2,
            u32::MAX,
        );
        assert!(filter.target_dimensions(32, 24).is_err());
    }

    #[test]
    fn workspace_bytes_charges_the_resizers_out_of_pool_scratch() {
        let filter = ScaleSpatialFilter::dynamic(
            ScaleSpec::Exact {
                width: nz(1920),
                height: nz(1080),
            },
            ResizeAlgorithm::Lanczos3,
            1,
            u32::MAX,
        );
        let small = filter.workspace_bytes(32, 24, 16, 12);
        let large = filter.workspace_bytes(3840, 2160, 1920, 1080);
        assert!(
            small > 0,
            "retained resizer scratch must be charged, not treated as free"
        );
        assert!(
            large >= small,
            "the charge must not shrink when the geometry grows"
        );
    }

    #[test]
    fn packed_filter_scales_and_reuses_worker_state() -> Result<(), fastconv_pipeline::PipelineError>
    {
        let filter = ScaleSpatialFilter::dynamic(
            ScaleSpec::Exact {
                width: nz(8),
                height: nz(6),
            },
            ResizeAlgorithm::Bicubic,
            1,
            u32::MAX,
        );
        let mut state = filter.new_state();
        let src = vec![42_u8; 16 * 12 * 4];
        let mut dst = Vec::new();
        let result = filter.filter_packed(
            &mut state,
            &mut dst,
            PackedSource {
                pixels: &src,
                width: 16,
                height: 12,
                format: PackedFormat::Rgba8,
            },
        )?;
        assert_eq!((result.width, result.height), (8, 6));
        assert_eq!(result.byte_len, 8 * 6 * 4);
        assert_eq!(result.format, PackedFormat::Rgba8);
        let capacity = dst.capacity();
        filter.filter_packed(
            &mut state,
            &mut dst,
            PackedSource {
                pixels: &src,
                width: 16,
                height: 12,
                format: PackedFormat::Rgba8,
            },
        )?;
        assert_eq!(dst.capacity(), capacity, "second frame reallocated");
        Ok(())
    }

    #[test]
    fn yuv_and_nv12_filters_match_planar_geometry() -> Result<(), fastconv_pipeline::PipelineError>
    {
        let filter = ScaleSpatialFilter::dynamic(
            ScaleSpec::Exact {
                width: nz(8),
                height: nz(6),
            },
            ResizeAlgorithm::Bilinear,
            2,
            u32::MAX,
        );
        let mut state = filter.new_state();
        let y = vec![32_u8; 16 * 12];
        let u = vec![64_u8; 8 * 6];
        let v = vec![96_u8; 8 * 6];
        let mut dst = Yuv420Destination::default();
        filter.filter_yuv420(
            &mut state,
            &mut dst,
            Yuv420Source {
                y: &y,
                u: &u,
                v: &v,
                width: 16,
                height: 12,
            },
        )?;
        assert_eq!((dst.width, dst.height), (8, 6));
        assert_eq!((dst.y.len(), dst.u.len(), dst.v.len()), (48, 12, 12));

        let mut uv = Vec::with_capacity(8 * 6);
        for i in 0..(8 * 6) {
            uv.extend_from_slice(&[u[i], v[i]]);
        }
        let mut nv12 = Nv12Destination::default();
        filter.filter_nv12(
            &mut state,
            &mut nv12,
            Nv12Source {
                y: &y,
                uv: &uv,
                width: 16,
                height: 12,
                y_pitch: 16,
                uv_pitch: 16,
            },
        )?;
        assert_eq!((nv12.width, nv12.height), (8, 6));
        assert_eq!((nv12.y.len(), nv12.uv.len()), (48, 24));
        Ok(())
    }

    #[test]
    fn filters_report_invalid_geometry_as_pipeline_errors() {
        let filter = ScaleSpatialFilter::dynamic(
            ScaleSpec::Exact {
                width: nz(8),
                height: nz(6),
            },
            ResizeAlgorithm::Bilinear,
            2,
            u32::MAX,
        );
        let mut state = filter.new_state();
        let mut dst = Vec::new();
        let src = vec![0_u8; 10];
        assert!(
            filter
                .filter_packed(
                    &mut state,
                    &mut dst,
                    PackedSource {
                        pixels: &src,
                        width: 16,
                        height: 12,
                        format: PackedFormat::Rgba8,
                    },
                )
                .is_err()
        );
        let src = vec![0_u8; 16 * 12];
        let uv = vec![0_u8; 8 * 6];
        let mut nv12 = fastconv_pipeline::Nv12Destination::default();
        assert!(
            filter
                .filter_nv12(
                    &mut state,
                    &mut nv12,
                    Nv12Source {
                        y: &src,
                        uv: &uv,
                        width: 15,
                        height: 12,
                        y_pitch: 16,
                        uv_pitch: 16,
                    },
                )
                .is_err()
        );
    }
}
