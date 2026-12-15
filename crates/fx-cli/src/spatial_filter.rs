//! Bridges `fastconv-filters`' spatial kernels into the pipeline's
//! [`SpatialFilter`] hook. Inactive chains keep the zero-cost no-op path.

use fastconv_domain::{
    CropSpec, FlipAxis, ImageDimensions, ImageFilterChain, PadSpec, ResizeAlgorithm, RotateAngle,
    ScaleSpec, VideoFilterChain, YuvColor,
};
use fastconv_filters::{PackedPixelFormat, SpatialError, SpatialProcessor};
use fastconv_pipeline::{
    Nv12Destination, Nv12Source, PackedFilterResult, PackedFormat, PackedSource, PipelineError,
    SpatialFilter, Yuv420Destination, Yuv420Source,
};

use crate::{duplicate_flag, flag_value};

/// CLI-collected spatial filter request shared by every image-bearing command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct SpatialArgs {
    pub(crate) scale: Option<ScaleSpec>,
    pub(crate) algorithm: ResizeAlgorithm,
    pub(crate) crop: Option<CropSpec>,
    pub(crate) pad: Option<PadSpec>,
    pub(crate) rotate: Option<RotateAngle>,
    pub(crate) flip: Option<FlipAxis>,
}

impl SpatialArgs {
    #[must_use]
    pub(crate) const fn is_active(self) -> bool {
        self.scale.is_some()
            || self.crop.is_some()
            || self.pad.is_some()
            || self.rotate.is_some()
            || self.flip.is_some()
    }

    #[must_use]
    pub(crate) const fn image_chain(self) -> ImageFilterChain {
        let mut chain = ImageFilterChain::new(self.scale, self.algorithm);
        if let Some(crop) = self.crop {
            chain = chain.with_crop(crop);
        }
        if let Some(pad) = self.pad {
            chain = chain.with_pad(pad);
        }
        if let Some(rotate) = self.rotate {
            chain = chain.with_rotate(rotate);
        }
        if let Some(flip) = self.flip {
            chain = chain.with_flip(flip);
        }
        chain
    }

    #[must_use]
    pub(crate) const fn video_chain(self, base: VideoFilterChain) -> VideoFilterChain {
        base.with_image_filters(self.image_chain())
    }
}

/// Consumes one spatial flag in `--flag value` or `--flag=value` form.
///
/// # Errors
///
/// Returns a diagnostic for duplicate flags, missing values, or malformed
/// specifications.
#[allow(
    clippy::too_many_arguments,
    reason = "one parser serves every spatial flag of every image-bearing command"
)]
pub(crate) fn consume_spatial_flag(
    arg: &str,
    args: &[&str],
    index: usize,
    scale: &mut Option<ScaleSpec>,
    algorithm: &mut Option<ResizeAlgorithm>,
    crop: &mut Option<CropSpec>,
    pad: &mut Option<PadSpec>,
    rotate: &mut Option<RotateAngle>,
    flip: &mut Option<FlipAxis>,
) -> Result<Option<usize>, String> {
    let matched = [
        ("--scale-algo", 1_u8),
        ("--scale", 0),
        ("--crop", 2),
        ("--pad", 3),
        ("--rotate", 4),
        ("--flip", 5),
    ]
    .into_iter()
    .find(|(flag, _)| arg == *flag || arg.starts_with(&format!("{flag}=")));
    let Some((flag, parse)) = matched else {
        return Ok(None);
    };
    let value = if let Some(inline) = arg
        .strip_prefix(flag)
        .and_then(|rest| rest.strip_prefix('='))
    {
        if inline.is_empty() {
            return Err(format!("missing value for {flag}"));
        }
        inline
    } else {
        flag_value(args, index, flag)?
    };
    let consumed = if arg == flag { index + 2 } else { index + 1 };
    match parse {
        0 => {
            if scale.is_some() {
                return Err(duplicate_flag(flag));
            }
            *scale = Some(ScaleSpec::parse(value).map_err(|err| err.to_string())?);
        }
        1 => {
            if algorithm.is_some() {
                return Err(duplicate_flag(flag));
            }
            *algorithm = Some(ResizeAlgorithm::parse(value).map_err(|err| err.to_string())?);
        }
        2 => {
            if crop.is_some() {
                return Err(duplicate_flag(flag));
            }
            *crop = Some(CropSpec::parse(value).map_err(|err| err.to_string())?);
        }
        3 => {
            if pad.is_some() {
                return Err(duplicate_flag(flag));
            }
            *pad = Some(PadSpec::parse(value).map_err(|err| err.to_string())?);
        }
        4 => {
            if rotate.is_some() {
                return Err(duplicate_flag(flag));
            }
            *rotate = Some(RotateAngle::parse(value).map_err(|err| err.to_string())?);
        }
        _ => {
            if flip.is_some() {
                return Err(duplicate_flag(flag));
            }
            *flip = Some(FlipAxis::parse(value).map_err(|err| err.to_string())?);
        }
    }
    Ok(Some(consumed))
}

/// Rejects spatial flags on commands that do not implement them.
pub(crate) fn spatial_flag_rejection(arg: &str, command: &str) -> Option<String> {
    for flag in [
        "--crop",
        "--pad",
        "--rotate",
        "--flip",
        "--scale",
        "--scale-algo",
    ] {
        if arg == flag || arg.starts_with(&format!("{flag}=")) {
            return Some(format!(
                "{flag} is not supported for `{command}`; use a command that re-encodes pixels"
            ));
        }
    }
    None
}

/// Rejects an algorithm without a scale, as the pipeline has no resize to run.
///
/// # Errors
///
/// Returns `--scale-algo requires --scale` for that impossible combination.
pub(crate) fn finish_spatial(
    scale: Option<ScaleSpec>,
    algorithm: Option<ResizeAlgorithm>,
    crop: Option<CropSpec>,
    pad: Option<PadSpec>,
    rotate: Option<RotateAngle>,
    flip: Option<FlipAxis>,
) -> Result<SpatialArgs, String> {
    if algorithm.is_some() && scale.is_none() {
        return Err("--scale-algo requires --scale".to_owned());
    }
    Ok(SpatialArgs {
        scale,
        algorithm: algorithm.unwrap_or_default(),
        crop,
        pad,
        rotate,
        flip,
    })
}

/// Per-worker state: one reusable spatial processor.
#[derive(Debug)]
pub(crate) struct State {
    processor: SpatialProcessor,
}

/// The spatial filter installed by `fastconv-fx` whenever any spatial flag is set.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExtraSpatialFilter {
    chain: ImageFilterChain,
    /// Fixed target used by `stack`, which normalizes every frame to one size.
    fixed: Option<(u32, u32)>,
    alignment: u32,
}

impl ExtraSpatialFilter {
    #[must_use]
    pub(crate) fn dynamic(args: SpatialArgs, alignment: u32) -> Self {
        Self {
            chain: args.image_chain(),
            fixed: None,
            alignment,
        }
    }

    #[must_use]
    pub(crate) fn fixed(args: SpatialArgs, dimensions: ImageDimensions, alignment: u32) -> Self {
        let source = args.image_chain();
        // A pad embeds the image produced by the requested scale (or the
        // unscaled source). Substituting the final canvas for that scale would
        // consume the border, so keep the user's scale when padding is set; the
        // fixed size only normalizes the final canvas.
        let mut chain = if source.pad().is_some() {
            ImageFilterChain::new(args.scale, args.algorithm)
        } else {
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: dimensions.width(),
                    height: dimensions.height(),
                }),
                args.algorithm,
            )
        };
        if let Some(crop) = source.crop() {
            chain = chain.with_crop(crop);
        }
        if let Some(pad) = source.pad() {
            chain = chain.with_pad(pad);
        }
        if let Some(rotate) = source.rotate() {
            chain = chain.with_rotate(rotate);
        }
        if let Some(flip) = source.flip() {
            chain = chain.with_flip(flip);
        }
        Self {
            chain,
            fixed: Some((dimensions.width().get(), dimensions.height().get())),
            alignment,
        }
    }

    fn error(err: &SpatialError) -> PipelineError {
        PipelineError::SpatialFilterFailed {
            reason: err.to_string(),
        }
    }
}

impl SpatialFilter for ExtraSpatialFilter {
    type State = State;

    fn new_state(&self) -> Self::State {
        State {
            processor: SpatialProcessor::new(self.chain),
        }
    }

    fn is_active(&self) -> bool {
        true
    }

    fn target_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
        if let Some((fixed_width, fixed_height)) = self.fixed {
            return Ok((fixed_width, fixed_height));
        }
        self.chain
            .resolve_dimensions(width, height, self.alignment)
            .map_err(|err| PipelineError::SpatialFilterFailed {
                reason: err.to_string(),
            })
    }

    fn workspace_bytes(
        &self,
        src_width: u32,
        src_height: u32,
        dst_width: u32,
        dst_height: u32,
    ) -> u64 {
        let processor = SpatialProcessor::new(self.chain);
        processor.workspace_bytes(src_width, src_height, dst_width, dst_height)
    }

    fn retained_scratch_bytes(&self, state: &Self::State) -> usize {
        state.processor.live_scratch_bytes()
    }

    fn filter_packed(
        &self,
        state: &mut Self::State,
        dst: &mut Vec<u8>,
        src: PackedSource<'_>,
    ) -> Result<PackedFilterResult, PipelineError> {
        let format = match src.format {
            PackedFormat::L8 => PackedPixelFormat::L8,
            PackedFormat::La8 => PackedPixelFormat::La8,
            PackedFormat::Rgb8 => PackedPixelFormat::Rgb8,
            PackedFormat::Rgba8 => PackedPixelFormat::Rgba8,
        };
        let output = state
            .processor
            .filter_packed(
                src.pixels,
                src.width,
                src.height,
                format,
                dst,
                self.alignment,
                YuvColor::default(),
            )
            .map_err(|err| Self::error(&err))?;
        Ok(PackedFilterResult {
            width: output.width,
            height: output.height,
            format: src.format,
            byte_len: output.byte_len,
        })
    }

    fn filter_yuv420(
        &self,
        state: &mut Self::State,
        dst: &mut Yuv420Destination,
        src: Yuv420Source<'_>,
    ) -> Result<(), PipelineError> {
        let (width, height) = state
            .processor
            .filter_yuv420(
                src.y,
                src.u,
                src.v,
                src.width,
                src.height,
                &mut dst.y,
                &mut dst.u,
                &mut dst.v,
                self.alignment,
                src.color,
            )
            .map_err(|err| Self::error(&err))?;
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
        let max_bytes = state.processor.max_bytes();
        self.filter_nv12_within(state, dst, src, max_bytes)
    }

    fn filter_nv12_within(
        &self,
        state: &mut Self::State,
        dst: &mut Nv12Destination,
        src: Nv12Source<'_>,
        max_bytes: usize,
    ) -> Result<(), PipelineError> {
        let (width, height) = state
            .processor
            .filter_nv12_within(
                src.y,
                src.uv,
                src.width,
                src.height,
                src.y_pitch,
                src.uv_pitch,
                &mut dst.y,
                &mut dst.uv,
                self.alignment,
                src.color,
                max_bytes,
            )
            .map_err(|err| Self::error(&err))?;
        dst.width = width;
        dst.height = height;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ExtraSpatialFilter, SpatialArgs, consume_spatial_flag, finish_spatial};
    use fastconv_domain::{CropSpec, ImageDimensions, PadSpec, RotateAngle, ScaleSpec};
    use fastconv_pipeline::{PackedFormat, PackedSource, SpatialFilter};

    #[test]
    fn parses_every_spatial_flag_in_both_forms() -> Result<(), String> {
        let mut scale = None;
        let mut algorithm = None;
        let mut crop = None;
        let mut pad = None;
        let mut rotate = None;
        let mut flip = None;
        for arg in [
            "--crop=2x2+1+1",
            "--pad=4x4:0:0:white",
            "--rotate=90",
            "--flip=h",
            "--scale=8x8",
            "--scale-algo=bilinear",
        ] {
            let args = [arg];
            assert!(
                consume_spatial_flag(
                    arg,
                    &args,
                    0,
                    &mut scale,
                    &mut algorithm,
                    &mut crop,
                    &mut pad,
                    &mut rotate,
                    &mut flip,
                )?
                .is_some()
            );
        }
        assert_eq!(
            crop,
            Some(CropSpec::parse("2x2+1+1").map_err(|e| e.to_string())?)
        );
        assert_eq!(
            pad,
            Some(PadSpec::parse("4x4:0:0:white").map_err(|e| e.to_string())?)
        );
        assert_eq!(rotate, Some(RotateAngle::Deg90));
        let parsed = finish_spatial(scale, algorithm, crop, pad, rotate, flip)?;
        assert!(parsed.is_active());
        Ok(())
    }

    #[test]
    fn rejects_duplicate_and_malformed_flags() {
        let mut scale = None;
        let mut algorithm = None;
        let mut crop = None;
        let mut pad = None;
        let mut rotate = None;
        let mut flip = None;
        let mut parse = |arg: &str| {
            consume_spatial_flag(
                arg,
                &[arg],
                0,
                &mut scale,
                &mut algorithm,
                &mut crop,
                &mut pad,
                &mut rotate,
                &mut flip,
            )
        };
        assert!(parse("--crop=1x1+0+0").is_ok());
        assert!(parse("--crop=2x2+0+0").is_err());
        assert!(parse("--rotate=45").is_err());
        assert!(parse("--flip=x").is_err());
        assert!(parse("--pad=nope").is_err());
        assert!(
            finish_spatial(
                None,
                Some(fastconv_domain::ResizeAlgorithm::Bilinear),
                None,
                None,
                None,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn spatial_filter_applies_crop_and_rotate_to_packed_pixels() -> Result<(), String> {
        let args = SpatialArgs {
            crop: Some(CropSpec::parse("2x2+1+1").map_err(|e| e.to_string())?),
            rotate: Some(RotateAngle::Deg90),
            ..SpatialArgs::default()
        };
        let filter = ExtraSpatialFilter::dynamic(args, 1);
        let mut state = filter.new_state();
        let mut dst = Vec::new();
        let source: Vec<u8> = (0..16).collect();
        let result = filter
            .filter_packed(
                &mut state,
                &mut dst,
                PackedSource {
                    pixels: &source,
                    width: 4,
                    height: 4,
                    format: PackedFormat::L8,
                },
            )
            .map_err(|err| err.to_string())?;
        assert_eq!((result.width, result.height), (2, 2));
        assert_eq!(dst, vec![9, 5, 10, 6]);
        Ok(())
    }

    #[test]
    fn fixed_filter_keeps_requested_scale_when_padding() -> Result<(), String> {
        let args = SpatialArgs {
            scale: Some(ScaleSpec::parse("20x20").map_err(|e| e.to_string())?),
            pad: Some(PadSpec::parse("24x24:2:2").map_err(|e| e.to_string())?),
            ..SpatialArgs::default()
        };
        let dimensions = ImageDimensions::new(24, 24).map_err(|e| e.to_string())?;
        let filter = ExtraSpatialFilter::fixed(args, dimensions, 2);
        let mut state = filter.new_state();
        let mut dst = Vec::new();
        let source = vec![7_u8; 20 * 20];
        let result = filter
            .filter_packed(
                &mut state,
                &mut dst,
                PackedSource {
                    pixels: &source,
                    width: 20,
                    height: 20,
                    format: PackedFormat::L8,
                },
            )
            .map_err(|err| err.to_string())?;
        assert_eq!((result.width, result.height), (24, 24));
        assert_eq!(dst.len(), 24 * 24);
        // Packed L8 pad colours use full-range luminance, so RGB black is the
        // literal byte 0 (limited-range 16 would be expanded to near-black by
        // the NVENC image path).
        assert_eq!(
            dst[0], 0,
            "the 2px border must use the full-range black pad byte"
        );
        assert_eq!(dst[2 * 24 + 2], 7, "the scaled image must start at 2:2");
        Ok(())
    }
}
