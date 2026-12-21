//! FX and advanced-option records for the `UniFFI` bridge.
//!
//! Every record validates strictly into a `fastconv-domain` type: an invalid
//! or contradictory combination is rejected with [`FfiError::InvalidArgument`],
//! never silently dropped. The three adapters at the bottom implement the
//! pipeline's filter hooks with the exact semantics of `fastconv-fx`:
//!
//! - [`SpatialFilterAdapter`] wraps one reusable
//!   [`fastconv_filters::SpatialProcessor`] per worker, bounded by the active
//!   [`fastconv_domain::ResourceBudget`].
//! - [`TemporalFilterAdapter`] drives the drift-free
//!   [`fastconv_filters::TemporalFrameClock`] with an optional trim.
//! - [`AudioFilterAdapter`] runs trim, then speed, then volume over
//!   interleaved `f32` PCM.

use std::num::{NonZeroU16, NonZeroU32};

use fastconv_domain::filters::TargetFps;
use fastconv_domain::{
    AnimationLoop, AudioBitDepth, AudioFilterChain, AudioOptionBitrate, AudioOptionChannels,
    AudioOptionSampleRate, AudioSpeedMode, ChromaSubsampling, CompressionLevel, CropSpec, FpsMode,
    ImageEncodeOptions, ImageFilterChain, PadSpec, ResizeAlgorithm, RgbColor, RotateAngle,
    ScaleSpec, SpeedFactor, TemporalFilter, TiffCompressionKind, TrimRange, VolumeGain,
};
use fastconv_filters::RationalFps as FilterRational;
use fastconv_filters::{
    AudioSpeedMode as FilterAudioSpeedMode, AudioSpeedProcessor, PackedPixelFormat,
    SpatialProcessor, TemporalFrameClock,
};
use fastconv_pipeline::{
    AudioPcmFilter, Nv12Destination, Nv12Source, PackedFilterResult, PackedFormat, PackedSource,
    PipelineError, RationalFps, SpatialFilter, TemporalEmission, VideoTemporalFilter,
    Yuv420Destination, Yuv420Source,
};

use crate::FfiError;

fn invalid(reason: impl Into<String>) -> FfiError {
    FfiError::InvalidArgument {
        reason: reason.into(),
    }
}

// ---------------------------------------------------------------------------
// Spatial filters
// ---------------------------------------------------------------------------

/// Resize strategy for [`FfiScale`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiScaleFit {
    /// Set both axes exactly.
    Exact,
    /// Set the width and derive the height from the source aspect ratio.
    FitWidth,
    /// Set the height and derive the width from the source aspect ratio.
    FitHeight,
    /// Fit inside a bounding box, preserving the aspect ratio.
    FitBox,
}

/// A scale request. `width`/`height` must be present exactly where `fit` uses
/// them and absent where it derives them; a zero axis is always rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiScale {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fit: FfiScaleFit,
}

impl FfiScale {
    /// Validates this request into a domain [`ScaleSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for zero dimensions, a missing
    /// dimension the fit mode needs, or a dimension the fit mode derives.
    pub fn validate(self) -> Result<ScaleSpec, FfiError> {
        let required = |value: Option<u32>, label: &str| match value {
            Some(0) => Err(invalid(format!("scale {label} must be greater than zero"))),
            Some(value) => NonZeroU32::new(value)
                .ok_or_else(|| invalid(format!("scale {label} must be greater than zero"))),
            None => Err(invalid(format!(
                "scale {} requires an explicit {label}",
                self.fit_label()
            ))),
        };
        let forbidden = |value: Option<u32>, label: &str| match value {
            Some(_) => Err(invalid(format!(
                "scale {} derives its {label}; do not pass one",
                self.fit_label()
            ))),
            None => Ok(()),
        };
        match self.fit {
            FfiScaleFit::Exact => Ok(ScaleSpec::Exact {
                width: required(self.width, "width")?,
                height: required(self.height, "height")?,
            }),
            FfiScaleFit::FitWidth => {
                forbidden(self.height, "height")?;
                Ok(ScaleSpec::FitWidth {
                    width: required(self.width, "width")?,
                })
            }
            FfiScaleFit::FitHeight => {
                forbidden(self.width, "width")?;
                Ok(ScaleSpec::FitHeight {
                    height: required(self.height, "height")?,
                })
            }
            FfiScaleFit::FitBox => Ok(ScaleSpec::FitBox {
                max_width: required(self.width, "width")?,
                max_height: required(self.height, "height")?,
            }),
        }
    }

    const fn fit_label(self) -> &'static str {
        match self.fit {
            FfiScaleFit::Exact => "Exact",
            FfiScaleFit::FitWidth => "FitWidth",
            FfiScaleFit::FitHeight => "FitHeight",
            FfiScaleFit::FitBox => "FitBox",
        }
    }
}

/// An explicit crop rectangle in source pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiCrop {
    pub width: u32,
    pub height: u32,
    pub x: u32,
    pub y: u32,
}

impl FfiCrop {
    /// Validates this rectangle into a domain [`CropSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for a zero width or height.
    pub fn validate(self) -> Result<CropSpec, FfiError> {
        Ok(CropSpec {
            width: NonZeroU32::new(self.width)
                .ok_or_else(|| invalid("crop width must be greater than zero"))?,
            height: NonZeroU32::new(self.height)
                .ok_or_else(|| invalid("crop height must be greater than zero"))?,
            x: self.x,
            y: self.y,
        })
    }
}

/// An 8-bit RGB colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct FfiRgbColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

/// A pad request. Offsets are optional and must be given together; a colour
/// may be given either as `#RRGGBB`/named text or as explicit RGB bytes, never
/// both.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiPad {
    pub width: u32,
    pub height: u32,
    pub x: Option<u32>,
    pub y: Option<u32>,
    pub color_hex: Option<String>,
    pub color_rgb: Option<FfiRgbColor>,
}

impl FfiPad {
    /// Validates this request into a domain [`PadSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for zero dimensions, a lone
    /// offset, both or neither colour spellings being contradictory, or an
    /// unparseable colour.
    pub fn validate(self) -> Result<PadSpec, FfiError> {
        if self.width == 0 || self.height == 0 {
            return Err(invalid("pad width and height must be greater than zero"));
        }
        if self.x.is_some() != self.y.is_some() {
            return Err(invalid("pad x and y offsets must be given together"));
        }
        let color = match (self.color_hex.as_deref(), self.color_rgb) {
            (Some(_), Some(_)) => {
                return Err(invalid(
                    "pad colour must be given once: color_hex or color_rgb, not both",
                ));
            }
            (Some(raw), None) => {
                RgbColor::parse(raw).map_err(|err| invalid(format!("invalid pad colour: {err}")))?
            }
            (None, Some(rgb)) => RgbColor {
                r: rgb.r,
                g: rgb.g,
                b: rgb.b,
            },
            (None, None) => RgbColor::BLACK,
        };
        Ok(PadSpec {
            width: self.width,
            height: self.height,
            x: self.x,
            y: self.y,
            color,
        })
    }
}

/// A fully validated spatial filter chain: crop -> rotate/flip -> scale -> pad.
#[derive(Debug, Clone, PartialEq, Eq, Default, uniffi::Record)]
pub struct FfiSpatialFilter {
    pub scale: Option<FfiScale>,
    pub crop: Option<FfiCrop>,
    pub pad: Option<FfiPad>,
    /// `0`/`None` means no rotation; only `90`, `180` and `270` are accepted.
    pub rotate_degrees: Option<u16>,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl FfiSpatialFilter {
    /// Whether any stage is requested.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.scale.is_some()
            || self.crop.is_some()
            || self.pad.is_some()
            || self.rotate_degrees.is_some_and(|degrees| degrees != 0)
            || self.flip_h
            || self.flip_v
    }

    /// Validates every stage into one domain [`ImageFilterChain`].
    ///
    /// A horizontal *and* vertical flip is the same pixel permutation as a
    /// 180-degree rotation, which [`SpatialProcessor`] applies in the same
    /// `rotate -> flip` slot; the pair is therefore composed into the rotation
    /// instead of dropping one axis.
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for any invalid stage.
    pub fn validate(&self) -> Result<ImageFilterChain, FfiError> {
        let scale = self.scale.map(FfiScale::validate).transpose()?;
        let crop = self.crop.map(FfiCrop::validate).transpose()?;
        let pad = self.pad.clone().map(FfiPad::validate).transpose()?;
        let rotate = match self.rotate_degrees {
            None | Some(0) => None,
            Some(90) => Some(RotateAngle::Deg90),
            Some(180) => Some(RotateAngle::Deg180),
            Some(270) => Some(RotateAngle::Deg270),
            Some(other) => {
                return Err(invalid(format!(
                    "rotate must be 0, 90, 180 or 270 degrees, got {other}"
                )));
            }
        };
        let (rotate, flip) = match (self.flip_h, self.flip_v) {
            (false, false) => (rotate, None),
            (true, false) => (rotate, Some(fastconv_domain::FlipAxis::Horizontal)),
            (false, true) => (rotate, Some(fastconv_domain::FlipAxis::Vertical)),
            // H + V == 180-degree rotation; compose it with any existing turn.
            (true, true) => (compose_180(rotate), None),
        };
        let mut chain = ImageFilterChain::new(scale, ResizeAlgorithm::Lanczos3);
        if let Some(crop) = crop {
            chain = chain.with_crop(crop);
        }
        if let Some(pad) = pad {
            chain = chain.with_pad(pad);
        }
        if let Some(rotate) = rotate {
            chain = chain.with_rotate(rotate);
        }
        if let Some(flip) = flip {
            chain = chain.with_flip(flip);
        }
        Ok(chain)
    }

    /// Validates into the fixed-canvas chain used by stacking.
    ///
    /// A pad embeds the image produced by the requested scale (or the unscaled
    /// source), so the user's scale is kept; otherwise the plan's final canvas
    /// becomes the exact scale. Substituting the final canvas for a real scale
    /// would consume the border, and scaling an already-normalized frame again
    /// would resize it twice.
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for any invalid stage.
    pub(crate) fn validate_for_stack(
        &self,
        dimensions: fastconv_domain::ImageDimensions,
    ) -> Result<ImageFilterChain, FfiError> {
        let source = self.validate()?;
        let mut chain = if source.pad().is_some() {
            ImageFilterChain::new(source.scale(), source.algorithm())
        } else {
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: dimensions.width(),
                    height: dimensions.height(),
                }),
                source.algorithm(),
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
        Ok(chain)
    }
}

/// Adds 180 degrees to an optional rotation, folding a full turn to `None`.
const fn compose_180(rotate: Option<RotateAngle>) -> Option<RotateAngle> {
    match rotate {
        None => Some(RotateAngle::Deg180),
        Some(RotateAngle::Deg90) => Some(RotateAngle::Deg270),
        Some(RotateAngle::Deg180) => None,
        Some(RotateAngle::Deg270) => Some(RotateAngle::Deg90),
    }
}

// ---------------------------------------------------------------------------
// Temporal and audio filters
// ---------------------------------------------------------------------------

/// Resolved temporal request: an optional retiming filter plus an optional
/// trim on the shared file timeline.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct TemporalRequest {
    pub(crate) filter: Option<TemporalFilter>,
    pub(crate) trim: Option<TrimRange>,
}

impl TemporalRequest {
    pub(crate) const fn is_active(self) -> bool {
        self.filter.is_some() || self.trim.is_some()
    }
}

/// Validated millisecond trim shared by the temporal and audio filter records.
fn trim_range(
    start_ms: Option<u64>,
    end_ms: Option<u64>,
    label: &str,
) -> Result<Option<TrimRange>, FfiError> {
    match (start_ms, end_ms) {
        (None, None) => Ok(None),
        (Some(start), Some(end)) => {
            if start >= end {
                return Err(invalid(format!(
                    "{label} start_ms {start} must be less than end_ms {end}"
                )));
            }
            let start_micros = start.checked_mul(1_000).ok_or_else(|| {
                invalid(format!("{label} start_ms {start} overflows microseconds"))
            })?;
            let end_micros = end
                .checked_mul(1_000)
                .ok_or_else(|| invalid(format!("{label} end_ms {end} overflows microseconds")))?;
            TrimRange::from_micros(start_micros, end_micros)
                .map(Some)
                .map_err(|err| invalid(format!("invalid {label} trim: {err}")))
        }
        (Some(_), None) | (None, Some(_)) => Err(invalid(format!(
            "{label} start_ms and end_ms must be given together; open-ended trims are not representable"
        ))),
    }
}

/// Temporal video filter request (trim, target FPS and/or speed).
#[derive(Debug, Clone, Copy, PartialEq, Default, uniffi::Record)]
pub struct FfiTemporalFilter {
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub fps: Option<f64>,
    pub speed: Option<f64>,
}

impl FfiTemporalFilter {
    /// Validates this request into a [`TemporalRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for an incomplete/reversed trim,
    /// a non-finite or out-of-range FPS, or a non-finite or out-of-range speed.
    pub(crate) fn validate(self) -> Result<TemporalRequest, FfiError> {
        let trim = trim_range(self.start_ms, self.end_ms, "temporal")?;
        let fps = self
            .fps
            .map(|value| {
                TargetFps::new(value).map_err(|err| invalid(format!("invalid temporal fps: {err}")))
            })
            .transpose()?;
        let speed = self
            .speed
            .map(|value| {
                SpeedFactor::new(value)
                    .map_err(|err| invalid(format!("invalid temporal speed: {err}")))
            })
            .transpose()?;
        let filter = TemporalFilter::from_options(speed, fps, FpsMode::Resample)
            .map_err(|err| invalid(format!("invalid temporal filter combination: {err}")))?;
        Ok(TemporalRequest { filter, trim })
    }
}

/// Resolved audio filter request: trim, speed and volume gain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AudioRequest {
    pub(crate) trim: Option<TrimRange>,
    pub(crate) speed: Option<f64>,
    pub(crate) volume: VolumeGain,
}

/// Audio filter request (trim, speed and/or volume).
#[derive(Debug, Clone, Copy, PartialEq, Default, uniffi::Record)]
pub struct FfiAudioFilter {
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub speed: Option<f64>,
    pub volume_db: Option<f64>,
}

impl FfiAudioFilter {
    /// Validates this request into an [`AudioRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for an incomplete/reversed trim,
    /// a non-finite or out-of-range speed, or a non-finite dB value outside
    /// `-120..=40` dB.
    pub(crate) fn validate(self) -> Result<AudioRequest, FfiError> {
        let trim = trim_range(self.start_ms, self.end_ms, "audio")?;
        let speed = self
            .speed
            .map(|value| {
                SpeedFactor::new(value)
                    .map(SpeedFactor::get)
                    .map_err(|err| invalid(format!("invalid audio speed: {err}")))
            })
            .transpose()?;
        let volume = match self.volume_db {
            None => VolumeGain::UNITY,
            Some(db) => {
                if !db.is_finite() || !(VolumeGain::MIN_DB..=VolumeGain::MAX_DB).contains(&db) {
                    return Err(invalid(format!(
                        "volume_db must be finite and within {}..={} dB, got {db}",
                        VolumeGain::MIN_DB,
                        VolumeGain::MAX_DB
                    )));
                }
                let gain = 10_f64.powf(db / 20.0);
                VolumeGain::new(gain)
                    .map_err(|err| invalid(format!("invalid volume_db {db}: {err}")))?
            }
        };
        Ok(AudioRequest {
            trim,
            speed,
            volume,
        })
    }

    /// Builds the domain audio filter chain used for plan validation.
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for an invalid filter request.
    pub(crate) fn audio_chain(self) -> Result<AudioFilterChain, FfiError> {
        let request = self.validate()?;
        // An explicit unity factor is a no-op and must not look like a tempo
        // change to the plan validator.
        let speed = request
            .speed
            .filter(|speed| !SpeedFactor::is_unity_value(*speed))
            .map(SpeedFactor::new)
            .transpose()?;
        let mut chain =
            AudioFilterChain::new(speed, AudioSpeedMode::PreservePitch).map_err(FfiError::from)?;
        if let Some(trim) = request.trim {
            chain = chain.with_trim(trim);
        }
        if !request.volume.is_unity() {
            chain = chain.with_volume(request.volume);
        }
        Ok(chain)
    }
}

/// Effort/speed tradeoff for image encoders that expose a compression level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCompressionLevel {
    Fast,
    Balanced,
    Best,
}

impl From<FfiCompressionLevel> for CompressionLevel {
    fn from(level: FfiCompressionLevel) -> Self {
        match level {
            FfiCompressionLevel::Fast => Self::Fast,
            FfiCompressionLevel::Balanced => Self::Balanced,
            FfiCompressionLevel::Best => Self::Best,
        }
    }
}

/// TIFF compression family requested over the FFI. Effort for `Deflate` is
/// carried separately by [`FfiImageOptions::compression_level`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiTiffCompression {
    Deflate,
    Lzw,
    Packbits,
    None,
}

impl From<FfiTiffCompression> for TiffCompressionKind {
    fn from(kind: FfiTiffCompression) -> Self {
        match kind {
            FfiTiffCompression::Deflate => Self::Deflate,
            FfiTiffCompression::Lzw => Self::Lzw,
            FfiTiffCompression::Packbits => Self::Packbits,
            FfiTiffCompression::None => Self::None,
        }
    }
}

/// Chroma subsampling for JPEG/AVIF requested over the FFI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiChromaSubsampling {
    Yuv420,
    Yuv444,
}

impl From<FfiChromaSubsampling> for ChromaSubsampling {
    fn from(chroma: FfiChromaSubsampling) -> Self {
        match chroma {
            FfiChromaSubsampling::Yuv420 => Self::Yuv420,
            FfiChromaSubsampling::Yuv444 => Self::Yuv444,
        }
    }
}

/// Optional image-encoder controls. Every field is optional; an omitted
/// field keeps the format's domain default. Invalid combinations for a
/// concrete output format (e.g. chroma for PNG, a compression level with
/// non-Deflate TIFF) are rejected by the domain validator
/// (`validate_encode_options` via `resolve_cpu_with_options` /
/// `prepare_image_batch_with_options`), never silently dropped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, uniffi::Record)]
pub struct FfiImageOptions {
    pub compression_level: Option<FfiCompressionLevel>,
    pub tiff_compression: Option<FfiTiffCompression>,
    pub chroma: Option<FfiChromaSubsampling>,
}

impl FfiImageOptions {
    /// Maps every requested field into the domain [`ImageEncodeOptions`].
    #[must_use]
    pub fn to_domain(self) -> ImageEncodeOptions {
        ImageEncodeOptions {
            compression_level: self.compression_level.map(CompressionLevel::from),
            tiff_compression: self.tiff_compression.map(TiffCompressionKind::from),
            chroma: self.chroma.map(ChromaSubsampling::from),
        }
    }
}

/// Lossless PCM sample depth requested over the FFI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiAudioBitDepth {
    Int8,
    Int16,
    Int24,
    Int32,
    Float32,
}

impl From<FfiAudioBitDepth> for AudioBitDepth {
    fn from(depth: FfiAudioBitDepth) -> Self {
        match depth {
            FfiAudioBitDepth::Int8 => Self::Int8,
            FfiAudioBitDepth::Int16 => Self::Int16,
            FfiAudioBitDepth::Int24 => Self::Int24,
            FfiAudioBitDepth::Int32 => Self::Int32,
            FfiAudioBitDepth::Float32 => Self::Float32,
        }
    }
}

/// Resolved advanced audio encoding options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct AudioOptions {
    pub(crate) sample_rate: Option<AudioOptionSampleRate>,
    pub(crate) channels: Option<AudioOptionChannels>,
    pub(crate) bit_depth: Option<AudioBitDepth>,
    pub(crate) bitrate: Option<AudioOptionBitrate>,
    pub(crate) track: Option<usize>,
}

/// Advanced audio encoding options (rate, channels, depth, bitrate, track).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, uniffi::Record)]
pub struct FfiAudioOptions {
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub bit_depth: Option<FfiAudioBitDepth>,
    pub bitrate_kbps: Option<u32>,
    pub track_index: Option<u32>,
}

impl FfiAudioOptions {
    /// Validates every field into domain option types.
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for a zero/oversized rate or
    /// channel count, a bitrate that overflows bits per second, or a track
    /// index that does not fit the host `usize`.
    pub(crate) fn validate(self) -> Result<AudioOptions, FfiError> {
        let sample_rate = self
            .sample_rate
            .map(AudioOptionSampleRate::new)
            .transpose()
            .map_err(FfiError::from)?;
        let channels = self
            .channels
            .map(AudioOptionChannels::new)
            .transpose()
            .map_err(FfiError::from)?;
        let bitrate = self
            .bitrate_kbps
            .map(|kbps| {
                kbps.checked_mul(1_000)
                    .ok_or_else(|| {
                        invalid(format!("bitrate_kbps {kbps} overflows bits per second"))
                    })
                    .and_then(|bps| AudioOptionBitrate::new(bps).map_err(FfiError::from))
            })
            .transpose()?;
        let track = self
            .track_index
            .map(|index| {
                usize::try_from(index).map_err(|_| {
                    invalid(format!("track_index {index} exceeds the host usize range"))
                })
            })
            .transpose()?;
        Ok(AudioOptions {
            sample_rate,
            channels,
            bit_depth: self.bit_depth.map(AudioBitDepth::from),
            bitrate,
            track,
        })
    }
}

/// Resolved advanced video encoding options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct VideoOptions {
    pub(crate) audio: fastconv_domain::AudioEncodeOptions,
    pub(crate) loop_count: Option<AnimationLoop>,
}

/// Advanced video encoding options (audio overrides and animation loop count).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, uniffi::Record)]
pub struct FfiVideoOptions {
    pub audio_bitrate_kbps: Option<u32>,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u16>,
    /// `0` loops forever; `1..=65535` plays that many times.
    pub loop_count: Option<u16>,
}

impl FfiVideoOptions {
    /// Validates every field into domain option types.
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] for an overflowing audio bitrate
    /// or a zero audio sample rate/channel count.
    pub(crate) fn validate(self) -> Result<VideoOptions, FfiError> {
        let audio_bitrate = self
            .audio_bitrate_kbps
            .map(|kbps| {
                kbps.checked_mul(1_000)
                    .ok_or_else(|| {
                        invalid(format!(
                            "audio_bitrate_kbps {kbps} overflows bits per second"
                        ))
                    })
                    .and_then(|bps| fastconv_domain::AudioBitrate::new(bps).map_err(FfiError::from))
            })
            .transpose()?;
        let audio_sample_rate = self
            .audio_sample_rate
            .map(fastconv_domain::AudioSampleRate::new)
            .transpose()
            .map_err(FfiError::from)?;
        let audio_channels = self
            .audio_channels
            .map(fastconv_domain::AudioChannels::new)
            .transpose()
            .map_err(FfiError::from)?;
        let loop_count = self.loop_count.map(|count| match count {
            0 => AnimationLoop::Infinite,
            count => AnimationLoop::Times(NonZeroU16::new(count).unwrap_or(NonZeroU16::MIN)),
        });
        Ok(VideoOptions {
            audio: fastconv_domain::AudioEncodeOptions::new(
                audio_bitrate,
                audio_sample_rate,
                audio_channels,
            ),
            loop_count,
        })
    }
}

// ---------------------------------------------------------------------------
// SpatialFilter adapter
// ---------------------------------------------------------------------------

/// Per-worker state: one reusable spatial processor.
pub(crate) struct SpatialState {
    processor: SpatialProcessor,
}

/// Spatial filter backed by [`SpatialProcessor`] and bounded by the active
/// resource budget.
pub(crate) struct SpatialFilterAdapter {
    chain: ImageFilterChain,
    alignment: u32,
}

impl SpatialFilterAdapter {
    pub(crate) const fn new(chain: ImageFilterChain, alignment: u32) -> Self {
        Self { chain, alignment }
    }

    fn error(err: &fastconv_filters::SpatialError) -> PipelineError {
        PipelineError::SpatialFilterFailed {
            reason: err.to_string(),
        }
    }
}

impl SpatialFilter for SpatialFilterAdapter {
    type State = SpatialState;

    fn new_state(&self) -> Self::State {
        SpatialState {
            processor: SpatialProcessor::new(self.chain),
        }
    }

    fn new_state_with_max_bytes(&self, max_scratch_bytes: usize) -> Self::State {
        SpatialState {
            processor: SpatialProcessor::with_max_bytes(self.chain, max_scratch_bytes),
        }
    }

    fn is_active(&self) -> bool {
        !self.chain.is_empty()
    }

    fn target_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32), PipelineError> {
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
        SpatialProcessor::new(self.chain)
            .workspace_bytes(src_width, src_height, dst_width, dst_height)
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
                fastconv_domain::YuvColor::default(),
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

// ---------------------------------------------------------------------------
// VideoTemporalFilter adapter
// ---------------------------------------------------------------------------

/// One worker's clock plus the exact trim-to-output time ratio.
pub(crate) struct TemporalState {
    clock: TemporalFrameClock,
    speed_num: u64,
    speed_den: u64,
    trim_shift_us: Option<i64>,
}

/// Temporal filter backed by [`TemporalFrameClock`].
pub(crate) struct TemporalFilterAdapter {
    request: TemporalRequest,
}

impl TemporalFilterAdapter {
    pub(crate) const fn new(request: TemporalRequest) -> Self {
        Self { request }
    }
}

/// Exact source-to-output time ratio, so a trim offset converts to output
/// presentation time without `f64` rounding.
fn speed_ratio(filter: TemporalFilter, src: FilterRational) -> Result<(u64, u64), PipelineError> {
    let rational = match filter {
        TemporalFilter::ResampleFps { .. } => return Ok((1, 1)),
        TemporalFilter::Speed { speed, .. } => {
            FilterRational::from_speed(speed).map_err(temporal_error)?
        }
        TemporalFilter::ConformFps { fps } => {
            let out = FilterRational::from_target(fps).map_err(temporal_error)?;
            out.divided_by(src).map_err(temporal_error)?
        }
    };
    Ok((
        u64::from(rational.numerator()),
        u64::from(rational.denominator()),
    ))
}

fn temporal_error(err: impl std::fmt::Display) -> PipelineError {
    PipelineError::TemporalFilterFailed {
        reason: err.to_string(),
    }
}

fn to_pipeline_fps(fps: FilterRational) -> Result<RationalFps, PipelineError> {
    RationalFps::new(fps.numerator(), fps.denominator())
}

fn to_filter_fps(fps: RationalFps) -> Result<FilterRational, PipelineError> {
    FilterRational::new(fps.numerator(), fps.denominator()).map_err(temporal_error)
}

impl VideoTemporalFilter for TemporalFilterAdapter {
    type State = TemporalState;

    fn new_state_for_fps(&self, src_fps: RationalFps) -> Result<Self::State, PipelineError> {
        let src = to_filter_fps(src_fps)?;
        let filter = match self.request.filter {
            Some(filter) => filter,
            None => TemporalFilter::ResampleFps {
                fps: TargetFps::new(src_fps.as_f64()).map_err(temporal_error)?,
            },
        };
        let (speed_num, speed_den) = speed_ratio(filter, src)?;
        let clock = TemporalFrameClock::new(filter, src).map_err(temporal_error)?;
        Ok(TemporalState {
            clock,
            speed_num,
            speed_den,
            trim_shift_us: None,
        })
    }

    fn is_active(&self) -> bool {
        self.request.is_active()
    }

    fn trim(&self) -> Option<TrimRange> {
        self.request.trim
    }

    fn output_fps(&self, src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
        let Some(filter) = self.request.filter else {
            return Ok(src_fps);
        };
        let src = to_filter_fps(src_fps)?;
        let clock = TemporalFrameClock::new(filter, src).map_err(temporal_error)?;
        to_pipeline_fps(clock.output_fps())
    }

    fn effective_speed(&self, src_fps: RationalFps) -> Result<f64, PipelineError> {
        let Some(filter) = self.request.filter else {
            return Ok(1.0);
        };
        filter
            .effective_speed(src_fps.as_f64())
            .map_err(temporal_error)
    }

    fn next_frame(
        &self,
        state: &mut Self::State,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<TemporalEmission, PipelineError> {
        // Trim runs before the speed/FPS clock and rebases kept frames to the
        // start of the selected range, i.e. the shared file timeline origin.
        // A kept frame is also clipped to the trim end so the last one cannot
        // extend past it; a frame ending exactly on the boundary is unchanged.
        let (pts_us, keep, duration_us) = match self.request.trim {
            Some(trim) if trim.contains(pts_us) => {
                let rebased =
                    pts_us.saturating_sub(i64::try_from(trim.start_us()).unwrap_or(i64::MAX));
                let remaining = trim
                    .end_us()
                    .saturating_sub(u64::try_from(pts_us).unwrap_or(0));
                (rebased, true, duration_us.min(remaining))
            }
            Some(_) => (pts_us, false, duration_us),
            None => (pts_us, true, duration_us),
        };
        if !keep {
            return Ok(TemporalEmission::with_explicit(
                0,
                0,
                RationalFps::new(1, 1)?,
                pts_us,
                duration_us,
            ));
        }
        if self.request.filter.is_none() {
            return Ok(TemporalEmission::with_explicit(
                0,
                1,
                RationalFps::new(1, 1)?,
                pts_us,
                duration_us,
            ));
        }
        // The clock origins itself at the first frame it receives; offset every
        // emission by that first frame's distance from the trim start so a
        // trimmed stream does not restart at time zero.
        if state.trim_shift_us.is_none() {
            let shift = self.request.trim.map_or(0, |_| {
                let scaled = (i128::from(pts_us) * i128::from(state.speed_den)
                    + i128::from(state.speed_num) / 2)
                    / i128::from(state.speed_num).max(1);
                i64::try_from(scaled).unwrap_or(i64::MAX)
            });
            state.trim_shift_us = Some(shift);
        }
        let emission = state
            .clock
            .next_frame(pts_us, duration_us)
            .map_err(temporal_error)?;
        let out_fps = to_pipeline_fps(emission.output_fps())?;
        let natural = TemporalEmission::new(emission.first_index(), emission.count(), out_fps);
        if emission.count() == 0 {
            return Ok(natural);
        }
        // The retimed trim end in output time. FPS resampling rounds intervals
        // up to the output grid, so without this cap the last kept frame can
        // extend past the selected window even though its input was clipped.
        let boundary_us = self.request.trim.map(|trim| {
            let window = i128::from(trim.end_us().saturating_sub(trim.start_us()));
            let num = i128::from(state.speed_num).max(1);
            let scaled = (window * i128::from(state.speed_den) + num / 2) / num;
            i64::try_from(scaled).unwrap_or(i64::MAX)
        });
        // A non-zero shift means the first kept frame starts after the trim
        // start, so the clock's natural origin must be rebased explicitly;
        // otherwise keep the clock's cumulative rational timing (an explicit
        // constant interval would accumulate rounding in the writer).
        let shifted = state.trim_shift_us.filter(|shift| *shift != 0);
        if let Some(shift) = shifted {
            let timing = natural.timing(0);
            let mut explicit = TemporalEmission::with_explicit(
                emission.first_index(),
                emission.count(),
                out_fps,
                timing.pts_us.saturating_add(shift),
                timing.duration_us,
            );
            if let Some(boundary) = boundary_us {
                // Keep the partial final interval instead of dropping it.
                explicit = explicit.with_clip_end(boundary);
            }
            return Ok(explicit);
        }
        match boundary_us {
            Some(boundary) => Ok(natural.with_clip_end(boundary)),
            None => Ok(natural),
        }
    }
}

// ---------------------------------------------------------------------------
// AudioPcmFilter adapter
// ---------------------------------------------------------------------------

/// Selects the trim window without touching sample amplitudes.
///
/// The shared `AudioTrimVolumeProcessor` clamps to `[-1.0, 1.0]` on every push,
/// even at unity gain; using it as an intermediate stage would flatten
/// over-range float PCM before the final volume stage could scale it.
struct TrimSelector {
    range: TrimRange,
    sample_rate: u32,
    channels: u16,
    next_frame: u64,
    kept_frames: u64,
}

impl TrimSelector {
    fn push(&mut self, pcm: &[f32], out: &mut Vec<f32>) -> Result<(), PipelineError> {
        let channels = usize::from(self.channels);
        if !pcm.len().is_multiple_of(channels.max(1)) {
            return Err(PipelineError::AudioFilterFailed {
                reason: format!(
                    "audio block of {} samples is not aligned to {channels} channels",
                    pcm.len()
                ),
            });
        }
        let rate = u128::from(self.sample_rate.max(1));
        for frame in pcm.chunks_exact(channels.max(1)) {
            let index = self.next_frame;
            self.next_frame = self.next_frame.saturating_add(1);
            let offset_us = u128::from(index).saturating_mul(1_000_000) / rate;
            let pts_us = i64::try_from(offset_us).unwrap_or(i64::MAX);
            if self.range.contains(pts_us) {
                out.extend_from_slice(frame);
                self.kept_frames = self.kept_frames.saturating_add(1);
            }
        }
        Ok(())
    }
}

/// Frames in one pipeline PCM chunk; bounds both reusable stage buffers.
const STAGE_CHUNK_FRAMES: usize = 4096;

/// Per-stream state in mandatory execution order: trim, speed, volume.
pub(crate) struct AudioState {
    trim: Option<TrimSelector>,
    speed: Option<AudioSpeedProcessor>,
    trimmed: Vec<f32>,
    sped: Vec<f32>,
}

/// Streaming audio filter combining speed, trim and volume.
pub(crate) struct AudioFilterAdapter {
    trim: Option<TrimRange>,
    volume: VolumeGain,
    /// When `true` the video pipeline owns trim selection and the adapter only
    /// applies volume; when `false` (standalone audio) the adapter trims.
    pipeline_trim: bool,
    video_dynamic: bool,
    speed: Option<f64>,
    /// Upper bound on the speed the video clock can request. Scratch admission
    /// must use the same value state creation will actually receive.
    speed_bound: f64,
    speed_mode: FilterAudioSpeedMode,
}

impl AudioFilterAdapter {
    /// Builds an adapter for standalone audio.
    pub(crate) fn new(request: AudioRequest) -> Self {
        Self {
            trim: request.trim,
            volume: request.volume,
            pipeline_trim: false,
            video_dynamic: false,
            speed: request.speed,
            speed_bound: request.speed.unwrap_or(1.0),
            speed_mode: FilterAudioSpeedMode::PreservePitch,
        }
    }

    /// Builds an adapter for `transcode_video`, where the pipeline owns trim
    /// and supplies the speed from the temporal clock. `speed_bound` is the
    /// largest speed that clock can emit, so an FPS-only request does not
    /// reserve speed-processor scratch it will never use.
    pub(crate) fn for_video(request: AudioRequest, speed_bound: f64) -> Self {
        let mut adapter = Self::new(request);
        adapter.pipeline_trim = true;
        adapter.video_dynamic = true;
        adapter.speed_bound = speed_bound;
        adapter
    }

    fn error(err: impl std::fmt::Display) -> PipelineError {
        PipelineError::AudioFilterFailed {
            reason: err.to_string(),
        }
    }

    /// Final stage: gain followed by the shared `[-1.0, 1.0]` clamp.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the value is clamped to [-1.0, 1.0] before narrowing to f32"
    )]
    fn apply_volume(&self, samples: &[f32], out: &mut Vec<f32>) {
        let gain = self.volume.get();
        for sample in samples {
            let scaled = f64::from(*sample) * gain;
            // Non-finite input must not poison the encoder: silence it.
            let finite = if scaled.is_finite() { scaled } else { 0.0 };
            out.push(finite.clamp(-1.0, 1.0) as f32);
        }
    }
}

impl AudioPcmFilter for AudioFilterAdapter {
    type State = AudioState;

    fn is_active(&self) -> bool {
        self.video_dynamic
            || self.trim.is_some()
            || !self.volume.is_unity()
            || self
                .speed
                .is_some_and(|speed| !SpeedFactor::is_unity_value(speed))
    }

    fn trim(&self) -> Option<TrimRange> {
        self.pipeline_trim.then_some(self.trim).flatten()
    }

    fn sizing_trim(&self) -> Option<TrimRange> {
        // Standalone audio trims inside `push`, so the sizing hook reports it
        // even though the pipeline does not own it.
        self.trim
    }

    fn supports_speed_sync(&self) -> bool {
        self.video_dynamic || self.speed.is_none()
    }

    fn speed_factor(&self) -> f64 {
        self.speed.unwrap_or(1.0)
    }

    fn scratch_bytes_upper_bound(&self, _sample_rate: u32, channels: u16) -> usize {
        if !self.is_active() {
            return 0;
        }
        // The video path receives its speed from the temporal clock, so bound
        // the worst-case chain there with the speed the clock can actually emit.
        let speed = self
            .speed
            .or(self.video_dynamic.then_some(self.speed_bound));
        let bound_speed = speed.filter(|value| !SpeedFactor::is_unity_value(*value));
        let workspace = bound_speed.map_or(0, |value| {
            fastconv_filters::audio_speed_workspace_upper_bound(channels, value, self.speed_mode)
        });
        // Reusable stage buffers: the trimmed piece (one PCM chunk) plus the
        // sped piece, whose peak is the speed processor's per-push output
        // bound for one chunk — a slowdown expands it well past one chunk.
        // Per-push output peaks at the slowest speed the clock can emit, so
        // a video job takes the maximum of both ends of the clock range.
        // Stage buffers are retained across pushes (`clear` keeps capacity),
        // and Vec growth can leave capacity at twice the peak length.
        let sped_frames = bound_speed.map_or(STAGE_CHUNK_FRAMES, |value| {
            let bound = fastconv_filters::audio_speed_output_upper_bound_frames(
                STAGE_CHUNK_FRAMES,
                value,
                self.speed_mode,
            );
            if self.video_dynamic {
                bound.max(fastconv_filters::audio_speed_output_upper_bound_frames(
                    STAGE_CHUNK_FRAMES,
                    SpeedFactor::MIN,
                    self.speed_mode,
                ))
            } else {
                bound
            }
        });
        let stages = usize::from(channels.min(fastconv_filters::MAX_AUDIO_CHANNELS))
            .saturating_mul(STAGE_CHUNK_FRAMES.saturating_add(sped_frames))
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>());
        workspace.saturating_add(stages)
    }

    fn peak_output_upper_bound_frames(
        &self,
        input_frames: usize,
        _channels: u16,
        speed_override: Option<f64>,
    ) -> usize {
        let speed = speed_override
            .or(self.speed)
            .filter(|value| !SpeedFactor::is_unity_value(*value));
        match speed {
            Some(value) => fastconv_filters::audio_speed_output_upper_bound_frames(
                input_frames,
                value,
                self.speed_mode,
            )
            .max(
                fastconv_filters::audio_speed_finish_output_upper_bound_frames(
                    value,
                    self.speed_mode,
                ),
            ),
            None => input_frames,
        }
    }

    fn new_state(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
    ) -> Result<Self::State, PipelineError> {
        self.new_state_with_max_bytes(
            sample_rate,
            channels,
            speed_override,
            fastconv_filters::DEFAULT_MAX_AUDIO_SPEED_BUFFER_BYTES,
        )
    }

    fn new_state_with_max_bytes(
        &self,
        sample_rate: u32,
        channels: u16,
        speed_override: Option<f64>,
        max_scratch_bytes: usize,
    ) -> Result<Self::State, PipelineError> {
        let speed = speed_override.or(self.speed);
        let speed_processor = speed
            .filter(|value| !SpeedFactor::is_unity_value(*value))
            .map(|value| {
                AudioSpeedProcessor::with_max_buffer_bytes(
                    sample_rate,
                    channels,
                    value,
                    self.speed_mode,
                    max_scratch_bytes,
                )
                .map_err(Self::error)
            })
            .transpose()?;
        // Standalone `audio` owns the trim; `transcode_video` selects frames in
        // its pipeline, so that adapter only applies volume at the final stage.
        let trim = if let (false, Some(range)) = (self.pipeline_trim, self.trim) {
            if sample_rate == 0 || channels == 0 {
                return Err(Self::error(format!(
                    "invalid audio format for trim/volume: {sample_rate} Hz, {channels} channels"
                )));
            }
            Some(TrimSelector {
                range,
                sample_rate,
                channels,
                next_frame: 0,
                kept_frames: 0,
            })
        } else {
            None
        };
        Ok(AudioState {
            trim,
            speed: speed_processor,
            trimmed: Vec::new(),
            sped: Vec::new(),
        })
    }

    fn push(
        &self,
        state: &mut Self::State,
        pcm: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<(), PipelineError> {
        // 1. Trim selects the source window before any time stretching.
        let trimmed = if let Some(trim) = state.trim.as_mut() {
            state.trimmed.clear();
            trim.push(pcm, &mut state.trimmed).map_err(Self::error)?;
            state.trimmed.as_slice()
        } else {
            pcm
        };
        // 2. Speed stretches the already-trimmed samples.
        let sped = if let Some(speed) = state.speed.as_mut() {
            state.sped.clear();
            speed.push(trimmed, &mut state.sped).map_err(Self::error)?;
            state.sped.as_slice()
        } else {
            trimmed
        };
        // 3. Volume and clamp are always the final operation.
        self.apply_volume(sped, out);
        Ok(())
    }

    fn finish(&self, state: &mut Self::State, out: &mut Vec<f32>) -> Result<(), PipelineError> {
        if state
            .trim
            .as_ref()
            .is_some_and(|trim| trim.kept_frames == 0)
        {
            return Err(Self::error("trim selected no audio frames"));
        }
        let Some(speed) = state.speed.as_mut() else {
            return Ok(());
        };
        state.sped.clear();
        speed.finish(&mut state.sped).map_err(Self::error)?;
        self.apply_volume(&state.sped, out);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::{
        FfiAudioFilter, FfiAudioOptions, FfiChromaSubsampling, FfiCompressionLevel, FfiCrop,
        FfiImageOptions, FfiPad, FfiRgbColor, FfiScale, FfiScaleFit, FfiSpatialFilter,
        FfiTemporalFilter, FfiTiffCompression, FfiVideoOptions,
    };
    use fastconv_domain::{AnimationLoop, RotateAngle};

    fn scale(width: Option<u32>, height: Option<u32>, fit: FfiScaleFit) -> FfiScale {
        FfiScale { width, height, fit }
    }

    #[test]
    fn image_options_map_every_variant_to_domain() {
        use fastconv_domain::{
            ChromaSubsampling, CompressionLevel, ImageEncodeOptions, TiffCompressionKind,
        };
        assert_eq!(
            FfiImageOptions::default().to_domain(),
            ImageEncodeOptions::default()
        );
        for (ffi, domain) in [
            (FfiCompressionLevel::Fast, CompressionLevel::Fast),
            (FfiCompressionLevel::Balanced, CompressionLevel::Balanced),
            (FfiCompressionLevel::Best, CompressionLevel::Best),
        ] {
            let mapped = FfiImageOptions {
                compression_level: Some(ffi),
                ..FfiImageOptions::default()
            }
            .to_domain();
            assert_eq!(mapped.compression_level, Some(domain));
            assert_eq!(mapped.tiff_compression, None);
            assert_eq!(mapped.chroma, None);
        }
        for (ffi, domain) in [
            (FfiTiffCompression::Deflate, TiffCompressionKind::Deflate),
            (FfiTiffCompression::Lzw, TiffCompressionKind::Lzw),
            (FfiTiffCompression::Packbits, TiffCompressionKind::Packbits),
            (FfiTiffCompression::None, TiffCompressionKind::None),
        ] {
            let mapped = FfiImageOptions {
                tiff_compression: Some(ffi),
                ..FfiImageOptions::default()
            }
            .to_domain();
            assert_eq!(mapped.tiff_compression, Some(domain));
        }
        for (ffi, domain) in [
            (FfiChromaSubsampling::Yuv420, ChromaSubsampling::Yuv420),
            (FfiChromaSubsampling::Yuv444, ChromaSubsampling::Yuv444),
        ] {
            let mapped = FfiImageOptions {
                chroma: Some(ffi),
                ..FfiImageOptions::default()
            }
            .to_domain();
            assert_eq!(mapped.chroma, Some(domain));
        }
        let full = FfiImageOptions {
            compression_level: Some(FfiCompressionLevel::Best),
            tiff_compression: Some(FfiTiffCompression::Deflate),
            chroma: Some(FfiChromaSubsampling::Yuv444),
        }
        .to_domain();
        assert_eq!(
            full,
            ImageEncodeOptions {
                compression_level: Some(CompressionLevel::Best),
                tiff_compression: Some(TiffCompressionKind::Deflate),
                chroma: Some(ChromaSubsampling::Yuv444),
            }
        );
    }

    #[test]
    fn image_options_invalid_combinations_are_rejected_by_domain() {
        use fastconv_domain::{ImageExecutionMode, ImageOutputFormat};
        let resolve = |format, options: FfiImageOptions| {
            ImageExecutionMode::resolve_cpu_with_options(format, None, options.to_domain())
        };
        // Valid combinations resolve.
        assert!(
            resolve(
                ImageOutputFormat::Png,
                FfiImageOptions {
                    compression_level: Some(FfiCompressionLevel::Fast),
                    ..FfiImageOptions::default()
                }
            )
            .is_ok()
        );
        assert!(
            resolve(
                ImageOutputFormat::Tiff,
                FfiImageOptions {
                    compression_level: Some(FfiCompressionLevel::Best),
                    tiff_compression: Some(FfiTiffCompression::Deflate),
                    ..FfiImageOptions::default()
                }
            )
            .is_ok()
        );
        assert!(
            resolve(
                ImageOutputFormat::Jpeg,
                FfiImageOptions {
                    chroma: Some(FfiChromaSubsampling::Yuv444),
                    ..FfiImageOptions::default()
                }
            )
            .is_ok()
        );
        assert!(
            resolve(
                ImageOutputFormat::Avif,
                FfiImageOptions {
                    compression_level: Some(FfiCompressionLevel::Balanced),
                    chroma: Some(FfiChromaSubsampling::Yuv420),
                    ..FfiImageOptions::default()
                }
            )
            .is_ok()
        );
        // Invalid combinations are rejected, never silently dropped.
        for (format, options) in [
            (
                ImageOutputFormat::Png,
                FfiImageOptions {
                    chroma: Some(FfiChromaSubsampling::Yuv420),
                    ..FfiImageOptions::default()
                },
            ),
            (
                ImageOutputFormat::Png,
                FfiImageOptions {
                    tiff_compression: Some(FfiTiffCompression::Lzw),
                    ..FfiImageOptions::default()
                },
            ),
            (
                ImageOutputFormat::Jpeg,
                FfiImageOptions {
                    compression_level: Some(FfiCompressionLevel::Fast),
                    ..FfiImageOptions::default()
                },
            ),
            (
                ImageOutputFormat::Tiff,
                FfiImageOptions {
                    compression_level: Some(FfiCompressionLevel::Fast),
                    tiff_compression: Some(FfiTiffCompression::Lzw),
                    ..FfiImageOptions::default()
                },
            ),
            (
                ImageOutputFormat::Webp,
                FfiImageOptions {
                    chroma: Some(FfiChromaSubsampling::Yuv444),
                    ..FfiImageOptions::default()
                },
            ),
        ] {
            assert!(
                resolve(format, options).is_err(),
                "{format:?} with {options:?} must be rejected"
            );
        }
    }

    #[test]
    fn scale_fit_modes_require_and_forbid_the_right_axes() {
        assert!(
            scale(Some(16), Some(12), FfiScaleFit::Exact)
                .validate()
                .is_ok()
        );
        assert!(
            scale(Some(16), None, FfiScaleFit::FitWidth)
                .validate()
                .is_ok()
        );
        assert!(
            scale(None, Some(12), FfiScaleFit::FitHeight)
                .validate()
                .is_ok()
        );
        assert!(
            scale(Some(16), Some(12), FfiScaleFit::FitBox)
                .validate()
                .is_ok()
        );

        for invalid in [
            scale(Some(0), Some(12), FfiScaleFit::Exact),
            scale(Some(16), Some(0), FfiScaleFit::Exact),
            scale(Some(16), None, FfiScaleFit::Exact),
            scale(None, Some(12), FfiScaleFit::Exact),
            scale(Some(16), Some(12), FfiScaleFit::FitWidth),
            scale(Some(16), Some(12), FfiScaleFit::FitHeight),
            scale(Some(16), None, FfiScaleFit::FitBox),
            scale(None, Some(12), FfiScaleFit::FitBox),
            scale(None, None, FfiScaleFit::FitWidth),
        ] {
            assert!(invalid.validate().is_err(), "{invalid:?} must be rejected");
        }
    }

    #[test]
    fn crop_and_pad_reject_zero_and_contradictory_fields() {
        assert!(
            FfiCrop {
                width: 0,
                height: 2,
                x: 0,
                y: 0
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiPad {
                width: 0,
                height: 2,
                x: None,
                y: None,
                color_hex: None,
                color_rgb: None,
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiPad {
                width: 4,
                height: 4,
                x: Some(1),
                y: None,
                color_hex: None,
                color_rgb: None,
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiPad {
                width: 4,
                height: 4,
                x: None,
                y: None,
                color_hex: Some("#000000".to_owned()),
                color_rgb: Some(FfiRgbColor { r: 0, g: 0, b: 0 }),
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiPad {
                width: 4,
                height: 4,
                x: None,
                y: None,
                color_hex: Some("not-a-colour".to_owned()),
                color_rgb: None,
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiPad {
                width: 4,
                height: 4,
                x: Some(1),
                y: Some(1),
                color_hex: None,
                color_rgb: Some(FfiRgbColor {
                    r: 10,
                    g: 20,
                    b: 30
                }),
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn rotate_accepts_only_quarter_turns() -> Result<(), String> {
        let filter = |degrees| FfiSpatialFilter {
            rotate_degrees: degrees,
            ..FfiSpatialFilter::default()
        };
        assert!(filter(None).validate().is_ok());
        assert!(filter(Some(0)).validate().is_ok());
        let rotated = filter(Some(90)).validate().map_err(|err| err.to_string())?;
        assert_eq!(rotated.rotate(), Some(RotateAngle::Deg90));
        assert!(filter(Some(45)).validate().is_err());
        assert!(filter(Some(360)).validate().is_err());
        Ok(())
    }

    #[test]
    fn double_flip_composes_into_one_rotation() -> Result<(), String> {
        let chain = FfiSpatialFilter {
            flip_h: true,
            flip_v: true,
            ..FfiSpatialFilter::default()
        }
        .validate()
        .map_err(|err| err.to_string())?;
        assert_eq!(chain.rotate(), Some(RotateAngle::Deg180));
        assert_eq!(chain.flip(), None);

        let with_rotate = FfiSpatialFilter {
            rotate_degrees: Some(90),
            flip_h: true,
            flip_v: true,
            ..FfiSpatialFilter::default()
        }
        .validate()
        .map_err(|err| err.to_string())?;
        assert_eq!(with_rotate.rotate(), Some(RotateAngle::Deg270));
        assert_eq!(with_rotate.flip(), None);
        Ok(())
    }

    #[test]
    fn temporal_trim_rejects_incomplete_reversed_and_overflowing_ranges() {
        let filter = |start, end| FfiTemporalFilter {
            start_ms: start,
            end_ms: end,
            ..FfiTemporalFilter::default()
        };
        assert!(filter(None, None).validate().is_ok());
        assert!(filter(Some(1_000), Some(2_000)).validate().is_ok());
        assert!(filter(Some(2_000), Some(2_000)).validate().is_err());
        assert!(filter(Some(2_001), Some(2_000)).validate().is_err());
        assert!(filter(Some(1_000), None).validate().is_err());
        assert!(filter(None, Some(2_000)).validate().is_err());
        assert!(filter(Some(u64::MAX), Some(u64::MAX)).validate().is_err());
    }

    #[test]
    fn temporal_fps_and_speed_are_finite_and_bounded() {
        for fps in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1001.0] {
            assert!(
                FfiTemporalFilter {
                    fps: Some(fps),
                    ..FfiTemporalFilter::default()
                }
                .validate()
                .is_err(),
                "fps {fps} must be rejected"
            );
        }
        for speed in [f64::NAN, f64::INFINITY, 0.0, 65.0] {
            assert!(
                FfiTemporalFilter {
                    speed: Some(speed),
                    ..FfiTemporalFilter::default()
                }
                .validate()
                .is_err(),
                "speed {speed} must be rejected"
            );
        }
        assert!(
            FfiTemporalFilter {
                fps: Some(29.97),
                speed: Some(2.0),
                ..FfiTemporalFilter::default()
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn temporal_trim_keeps_the_partial_final_interval_after_fps_resampling() -> Result<(), String> {
        use fastconv_pipeline::{RationalFps, VideoTemporalFilter};

        let request = FfiTemporalFilter {
            start_ms: Some(0),
            end_ms: Some(450),
            fps: Some(10.0),
            ..FfiTemporalFilter::default()
        }
        .validate()
        .map_err(|err| err.to_string())?;
        let adapter = super::TemporalFilterAdapter::new(request);
        let mut state = adapter
            .new_state_for_fps(RationalFps::new(30, 1).map_err(|err| err.to_string())?)
            .map_err(|err| err.to_string())?;
        let emission = adapter
            .next_frame(&mut state, 0, 1_000_000)
            .map_err(|err| err.to_string())?;
        // One 1-second source frame trimmed to 450 ms at 10 FPS: five frames,
        // the last one clipped to its 50 ms partial interval.
        assert_eq!(emission.count(), 5);
        let timings = (0..emission.count())
            .map(|offset| emission.timing(offset))
            .collect::<Vec<_>>();
        assert_eq!(timings.last().map(|timing| timing.pts_us), Some(400_000));
        assert_eq!(
            timings.last().map(|timing| timing.duration_us),
            Some(50_000)
        );
        Ok(())
    }

    #[test]
    fn volume_db_rejects_non_finite_and_out_of_range() {
        for db in [f64::NAN, f64::INFINITY, -121.0, 41.0] {
            assert!(
                FfiAudioFilter {
                    volume_db: Some(db),
                    ..FfiAudioFilter::default()
                }
                .validate()
                .is_err(),
                "volume {db} dB must be rejected"
            );
        }
        for db in [-120.0, -6.0, 0.0, 40.0] {
            assert!(
                FfiAudioFilter {
                    volume_db: Some(db),
                    ..FfiAudioFilter::default()
                }
                .validate()
                .is_ok(),
                "volume {db} dB must be accepted"
            );
        }
    }

    #[test]
    fn audio_options_validate_rates_channels_and_bitrate() -> Result<(), String> {
        let parsed = FfiAudioOptions {
            sample_rate: Some(48_000),
            channels: Some(2),
            bit_depth: Some(super::FfiAudioBitDepth::Float32),
            bitrate_kbps: Some(192),
            track_index: Some(1),
        }
        .validate()
        .map_err(|err| err.to_string())?;
        assert_eq!(
            parsed
                .sample_rate
                .map(fastconv_domain::AudioOptionSampleRate::hz),
            Some(48_000)
        );
        assert_eq!(
            parsed
                .channels
                .map(fastconv_domain::AudioOptionChannels::get),
            Some(2)
        );
        assert_eq!(
            parsed.bitrate.map(fastconv_domain::AudioOptionBitrate::bps),
            Some(192_000)
        );
        assert_eq!(parsed.track, Some(1));
        assert!(
            FfiAudioOptions {
                sample_rate: Some(0),
                ..FfiAudioOptions::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiAudioOptions {
                channels: Some(9),
                ..FfiAudioOptions::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            FfiAudioOptions {
                bitrate_kbps: Some(u32::MAX),
                ..FfiAudioOptions::default()
            }
            .validate()
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn video_options_map_loop_counts() -> Result<(), String> {
        let infinite = FfiVideoOptions {
            loop_count: Some(0),
            ..FfiVideoOptions::default()
        }
        .validate()
        .map_err(|err| err.to_string())?;
        assert_eq!(infinite.loop_count, Some(AnimationLoop::Infinite));
        let times = FfiVideoOptions {
            loop_count: Some(3),
            ..FfiVideoOptions::default()
        }
        .validate()
        .map_err(|err| err.to_string())?;
        assert_eq!(
            times.loop_count,
            Some(AnimationLoop::Times(
                std::num::NonZeroU16::new(3).unwrap_or(std::num::NonZeroU16::MIN)
            ))
        );
        let default_options = FfiVideoOptions::default()
            .validate()
            .map_err(|err| err.to_string())?;
        assert_eq!(default_options.loop_count, None);
        Ok(())
    }
}
