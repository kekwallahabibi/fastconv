//! JSON request dispatch for the in-tree FFI boundary.
//!
//! The Kotlin binding layer and the C ABI both send one JSON object with an
//! `"op"` field naming the operation; this module decodes the typed
//! records, calls the plain Rust entry points in the crate root, and
//! encodes either `{"result": …}` or `{"error": …}`. Every decode failure
//! is an [`FfiError::InvalidArgument`] naming the offending field — the
//! boundary never guesses defaults for fields a caller actually sent
//! malformed.

use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::json::{JsonValue, MAX_REQUEST_BYTES, parse, quoted};
use crate::{
    FfiAudioBitDepth, FfiAudioFilter, FfiAudioOptions, FfiChromaSubsampling,
    FfiCompiledCapabilities, FfiCompressionLevel, FfiConvertAudioRequest, FfiCrop,
    FfiDetectedBackend, FfiError, FfiExecutionObserver, FfiExtractFramesRequest, FfiHardwareInfo,
    FfiImageOptions, FfiMediaEndpoint, FfiMediaInfo, FfiPad, FfiResourceBudget, FfiRgbColor,
    FfiScale, FfiScaleFit, FfiSpatialFilter, FfiStackImagesRequest, FfiTemporalFilter,
    FfiTiffCompression, FfiTranscodeVideoRequest, FfiVideoOptions,
};

type Observer = Option<Box<dyn FfiExecutionObserver>>;

fn invalid(reason: String) -> FfiError {
    FfiError::InvalidArgument { reason }
}

fn field_err(key: &str, err: String) -> FfiError {
    invalid(format!("field '{key}': {err}"))
}

fn req<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a JsonValue, FfiError> {
    obj.get(key)
        .ok_or_else(|| invalid(format!("missing required field '{key}'")))
}

fn opt<'a>(obj: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => None,
        some => some,
    }
}

fn as_str<'a>(value: &'a JsonValue, key: &str) -> Result<&'a str, FfiError> {
    value.as_str().map_err(|e| field_err(key, e))
}

fn req_string(obj: &JsonValue, key: &str) -> Result<String, FfiError> {
    Ok(as_str(req(obj, key)?, key)?.to_owned())
}

fn opt_string(obj: &JsonValue, key: &str) -> Result<Option<String>, FfiError> {
    match opt(obj, key) {
        Some(value) => Ok(Some(as_str(value, key)?.to_owned())),
        None => Ok(None),
    }
}

fn req_bool(obj: &JsonValue, key: &str) -> Result<bool, FfiError> {
    req(obj, key)?.as_bool().map_err(|e| field_err(key, e))
}

fn raw_u64(value: &JsonValue, key: &str) -> Result<u64, FfiError> {
    let raw = value.as_number_raw().map_err(|e| field_err(key, e))?;
    if raw.starts_with('-') || raw.contains(['.', 'e', 'E', '+']) {
        return Err(field_err(
            key,
            format!("expected a non-negative integer, got '{raw}'"),
        ));
    }
    raw.parse::<u64>()
        .map_err(|e| field_err(key, format!("invalid integer '{raw}': {e}")))
}

fn raw_i32(value: &JsonValue, key: &str) -> Result<i32, FfiError> {
    let raw = value.as_number_raw().map_err(|e| field_err(key, e))?;
    let parsed = raw
        .parse::<i64>()
        .map_err(|e| field_err(key, format!("invalid integer '{raw}': {e}")))?;
    i32::try_from(parsed).map_err(|_| field_err(key, format!("integer '{raw}' out of range")))
}

fn raw_f64(value: &JsonValue, key: &str) -> Result<f64, FfiError> {
    let raw = value.as_number_raw().map_err(|e| field_err(key, e))?;
    raw.parse::<f64>()
        .map_err(|e| field_err(key, format!("invalid number '{raw}': {e}")))
}

fn bounded<T>(
    value: u64,
    key: &str,
    convert: impl FnOnce(u64) -> Result<T, String>,
) -> Result<T, FfiError> {
    convert(value).map_err(|e| field_err(key, e))
}

fn req_u64(obj: &JsonValue, key: &str) -> Result<u64, FfiError> {
    raw_u64(req(obj, key)?, key)
}

fn opt_u64(obj: &JsonValue, key: &str) -> Result<Option<u64>, FfiError> {
    match opt(obj, key) {
        Some(value) => Ok(Some(raw_u64(value, key)?)),
        None => Ok(None),
    }
}

fn req_u32(obj: &JsonValue, key: &str) -> Result<u32, FfiError> {
    bounded(req_u64(obj, key)?, key, |v| {
        u32::try_from(v).map_err(|_| "value exceeds u32 range".to_owned())
    })
}

fn opt_u32(obj: &JsonValue, key: &str) -> Result<Option<u32>, FfiError> {
    match opt_u64(obj, key)? {
        Some(value) => Ok(Some(bounded(value, key, |v| {
            u32::try_from(v).map_err(|_| "value exceeds u32 range".to_owned())
        })?)),
        None => Ok(None),
    }
}

fn opt_u16(obj: &JsonValue, key: &str) -> Result<Option<u16>, FfiError> {
    match opt_u64(obj, key)? {
        Some(value) => Ok(Some(bounded(value, key, |v| {
            u16::try_from(v).map_err(|_| "value exceeds u16 range".to_owned())
        })?)),
        None => Ok(None),
    }
}

fn opt_u8(obj: &JsonValue, key: &str) -> Result<Option<u8>, FfiError> {
    match opt_u64(obj, key)? {
        Some(value) => Ok(Some(bounded(value, key, |v| {
            u8::try_from(v).map_err(|_| "value exceeds u8 range".to_owned())
        })?)),
        None => Ok(None),
    }
}

fn opt_f64(obj: &JsonValue, key: &str) -> Result<Option<f64>, FfiError> {
    match opt(obj, key) {
        Some(value) => Ok(Some(raw_f64(value, key)?)),
        None => Ok(None),
    }
}

fn req_f64(obj: &JsonValue, key: &str) -> Result<f64, FfiError> {
    raw_f64(req(obj, key)?, key)
}

fn opt_enum<T>(
    obj: &JsonValue,
    key: &str,
    decode: impl Fn(&str) -> Result<T, String>,
) -> Result<Option<T>, FfiError> {
    match opt(obj, key) {
        Some(value) => {
            let text = as_str(value, key)?;
            decode(text).map(Some).map_err(|e| field_err(key, e))
        }
        None => Ok(None),
    }
}

fn opt_obj<'a>(obj: &'a JsonValue, key: &str) -> Result<Option<&'a JsonValue>, FfiError> {
    match opt(obj, key) {
        Some(value) => {
            value.as_object().map_err(|e| field_err(key, e))?;
            Ok(Some(value))
        }
        None => Ok(None),
    }
}

fn decode_budget(value: &JsonValue) -> Result<FfiResourceBudget, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiResourceBudget {
        max_heavy_image_workers: req_u64(value, "max_heavy_image_workers")?,
        max_animation_workers: req_u64(value, "max_animation_workers")?,
        max_cpu_video_file_workers: req_u64(value, "max_cpu_video_file_workers")?,
        max_scratch_bytes: req_u64(value, "max_scratch_bytes")?,
        max_decoded_video_frame_pool_bytes: req_u64(value, "max_decoded_video_frame_pool_bytes")?,
        prefer_performance_cores: req_bool(value, "prefer_performance_cores")?,
    })
}

fn decode_endpoint(value: &JsonValue) -> Result<FfiMediaEndpoint, FfiError> {
    value.as_object().map_err(invalid)?;
    match req_string(value, "kind")?.as_str() {
        "path" => Ok(FfiMediaEndpoint::Path {
            path: req_string(value, "path")?,
        }),
        "fd" => Ok(FfiMediaEndpoint::Fd {
            fd: raw_i32(req(value, "fd")?, "fd")?,
            display_name: req_string(value, "display_name")?,
        }),
        other => Err(invalid(format!(
            "endpoint kind must be 'path' or 'fd', got '{other}'"
        ))),
    }
}

fn decode_scale_fit(text: &str) -> Result<FfiScaleFit, String> {
    match text {
        "EXACT" => Ok(FfiScaleFit::Exact),
        "FIT_WIDTH" => Ok(FfiScaleFit::FitWidth),
        "FIT_HEIGHT" => Ok(FfiScaleFit::FitHeight),
        "FIT_BOX" => Ok(FfiScaleFit::FitBox),
        other => Err(format!("unknown scale fit '{other}'")),
    }
}

fn decode_compression_level(text: &str) -> Result<FfiCompressionLevel, String> {
    match text {
        "FAST" => Ok(FfiCompressionLevel::Fast),
        "BALANCED" => Ok(FfiCompressionLevel::Balanced),
        "BEST" => Ok(FfiCompressionLevel::Best),
        other => Err(format!("unknown compression level '{other}'")),
    }
}

fn decode_tiff_compression(text: &str) -> Result<FfiTiffCompression, String> {
    match text {
        "DEFLATE" => Ok(FfiTiffCompression::Deflate),
        "LZW" => Ok(FfiTiffCompression::Lzw),
        "PACKBITS" => Ok(FfiTiffCompression::Packbits),
        "NONE" => Ok(FfiTiffCompression::None),
        other => Err(format!("unknown TIFF compression '{other}'")),
    }
}

fn decode_chroma(text: &str) -> Result<FfiChromaSubsampling, String> {
    match text {
        "YUV420" => Ok(FfiChromaSubsampling::Yuv420),
        "YUV444" => Ok(FfiChromaSubsampling::Yuv444),
        other => Err(format!("unknown chroma subsampling '{other}'")),
    }
}

fn decode_audio_bit_depth(text: &str) -> Result<FfiAudioBitDepth, String> {
    match text {
        "INT8" => Ok(FfiAudioBitDepth::Int8),
        "INT16" => Ok(FfiAudioBitDepth::Int16),
        "INT24" => Ok(FfiAudioBitDepth::Int24),
        "INT32" => Ok(FfiAudioBitDepth::Int32),
        "FLOAT32" => Ok(FfiAudioBitDepth::Float32),
        other => Err(format!("unknown audio bit depth '{other}'")),
    }
}

fn decode_scale(value: &JsonValue) -> Result<FfiScale, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiScale {
        width: opt_u32(value, "width")?,
        height: opt_u32(value, "height")?,
        fit: decode_scale_fit(as_str(req(value, "fit")?, "fit")?)
            .map_err(|e| field_err("fit", e))?,
    })
}

fn decode_crop(value: &JsonValue) -> Result<FfiCrop, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiCrop {
        width: req_u32(value, "width")?,
        height: req_u32(value, "height")?,
        x: req_u32(value, "x")?,
        y: req_u32(value, "y")?,
    })
}

fn decode_rgb(value: &JsonValue) -> Result<FfiRgbColor, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiRgbColor {
        r: bounded(req_u64(value, "r")?, "r", |v| {
            u8::try_from(v).map_err(|_| "value exceeds u8 range".to_owned())
        })?,
        g: bounded(req_u64(value, "g")?, "g", |v| {
            u8::try_from(v).map_err(|_| "value exceeds u8 range".to_owned())
        })?,
        b: bounded(req_u64(value, "b")?, "b", |v| {
            u8::try_from(v).map_err(|_| "value exceeds u8 range".to_owned())
        })?,
    })
}

fn decode_pad(value: &JsonValue) -> Result<FfiPad, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiPad {
        width: req_u32(value, "width")?,
        height: req_u32(value, "height")?,
        x: opt_u32(value, "x")?,
        y: opt_u32(value, "y")?,
        color_hex: opt_string(value, "color_hex")?,
        color_rgb: match opt_obj(value, "color_rgb")? {
            Some(rgb) => Some(decode_rgb(rgb)?),
            None => None,
        },
    })
}

fn decode_spatial(value: &JsonValue) -> Result<FfiSpatialFilter, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiSpatialFilter {
        scale: match opt_obj(value, "scale")? {
            Some(scale) => Some(decode_scale(scale)?),
            None => None,
        },
        crop: match opt_obj(value, "crop")? {
            Some(crop) => Some(decode_crop(crop)?),
            None => None,
        },
        pad: match opt_obj(value, "pad")? {
            Some(pad) => Some(decode_pad(pad)?),
            None => None,
        },
        rotate_degrees: opt_u16(value, "rotate_degrees")?,
        flip_h: req_bool(value, "flip_h")?,
        flip_v: req_bool(value, "flip_v")?,
    })
}

fn decode_temporal(value: &JsonValue) -> Result<FfiTemporalFilter, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiTemporalFilter {
        start_ms: opt_u64(value, "start_ms")?,
        end_ms: opt_u64(value, "end_ms")?,
        fps: opt_f64(value, "fps")?,
        speed: opt_f64(value, "speed")?,
    })
}

fn decode_audio_filter(value: &JsonValue) -> Result<FfiAudioFilter, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiAudioFilter {
        start_ms: opt_u64(value, "start_ms")?,
        end_ms: opt_u64(value, "end_ms")?,
        speed: opt_f64(value, "speed")?,
        volume_db: opt_f64(value, "volume_db")?,
    })
}

fn decode_image_options(value: &JsonValue) -> Result<FfiImageOptions, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiImageOptions {
        compression_level: opt_enum(value, "compression_level", decode_compression_level)?,
        tiff_compression: opt_enum(value, "tiff_compression", decode_tiff_compression)?,
        chroma: opt_enum(value, "chroma", decode_chroma)?,
    })
}

fn decode_audio_options(value: &JsonValue) -> Result<FfiAudioOptions, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiAudioOptions {
        sample_rate: opt_u32(value, "sample_rate")?,
        channels: opt_u16(value, "channels")?,
        bit_depth: opt_enum(value, "bit_depth", decode_audio_bit_depth)?,
        bitrate_kbps: opt_u32(value, "bitrate_kbps")?,
        track_index: opt_u32(value, "track_index")?,
    })
}

fn decode_video_options(value: &JsonValue) -> Result<FfiVideoOptions, FfiError> {
    value.as_object().map_err(invalid)?;
    Ok(FfiVideoOptions {
        audio_bitrate_kbps: opt_u32(value, "audio_bitrate_kbps")?,
        audio_sample_rate: opt_u32(value, "audio_sample_rate")?,
        audio_channels: opt_u16(value, "audio_channels")?,
        loop_count: opt_u16(value, "loop_count")?,
    })
}

fn string_list(out: &mut String, field: &str, values: &[String]) {
    let _ = write!(out, "\"{field}\":[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&quoted(value));
    }
    out.push(']');
}

fn opt_string_field(out: &mut String, field: &str, value: Option<&str>) {
    let _ = write!(out, "\"{field}\":");
    match value {
        Some(text) => out.push_str(&quoted(text)),
        None => out.push_str("null"),
    }
}

fn budget_json(budget: &FfiResourceBudget) -> String {
    format!(
        "{{\"max_heavy_image_workers\":{},\"max_animation_workers\":{},\"max_cpu_video_file_workers\":{},\"max_scratch_bytes\":{},\"max_decoded_video_frame_pool_bytes\":{},\"prefer_performance_cores\":{}}}",
        budget.max_heavy_image_workers,
        budget.max_animation_workers,
        budget.max_cpu_video_file_workers,
        budget.max_scratch_bytes,
        budget.max_decoded_video_frame_pool_bytes,
        budget.prefer_performance_cores,
    )
}

fn capabilities_json(caps: &FfiCompiledCapabilities) -> String {
    let mut out = String::from("{\"profile_name\":");
    out.push_str(&quoted(&caps.profile_name));
    for (field, values) in [
        ("image_inputs", &caps.image_inputs),
        ("image_outputs", &caps.image_outputs),
        ("audio_inputs", &caps.audio_inputs),
        ("audio_outputs", &caps.audio_outputs),
        ("video_containers", &caps.video_containers),
        ("video_decode_codecs", &caps.video_decode_codecs),
        ("video_encode_codecs", &caps.video_encode_codecs),
        ("animated_outputs", &caps.animated_outputs),
    ] {
        out.push(',');
        string_list(&mut out, field, values);
    }
    let _ = write!(
        out,
        ",\"mediacodec_compiled\":{},\"mediacodec_video_output_supported\":{},\"nvenc_compiled\":{}}}",
        caps.mediacodec_compiled, caps.mediacodec_video_output_supported, caps.nvenc_compiled,
    );
    out
}

fn backend_json(backend: &FfiDetectedBackend) -> String {
    format!(
        "{{\"name\":{},\"capability\":{},\"device_name\":{},\"evidence\":{}}}",
        quoted(&backend.name),
        quoted(&backend.capability),
        quoted(&backend.device_name),
        quoted(&backend.evidence),
    )
}

fn hardware_json(info: &FfiHardwareInfo) -> String {
    let mut out = format!(
        "{{\"cpu_model\":{},\"architecture\":{},\"backends\":[",
        quoted(&info.cpu_model),
        quoted(&info.architecture),
    );
    for (index, backend) in info.backends.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&backend_json(backend));
    }
    out.push_str("],");
    string_list(
        &mut out,
        "mediacodec_encode_codecs",
        &info.mediacodec_encode_codecs,
    );
    out.push('}');
    out
}

fn media_info_json(info: &FfiMediaInfo) -> String {
    let mut out = format!(
        "{{\"kind\":{},\"format\":{},\"streams\":{},\"width\":{},\"height\":{},",
        quoted(&info.kind),
        quoted(&info.format),
        info.streams,
        info.width,
        info.height,
    );
    opt_string_field(&mut out, "video_codec", info.video_codec.as_deref());
    out.push(',');
    opt_string_field(&mut out, "audio_codec", info.audio_codec.as_deref());
    out.push('}');
    out
}

pub(crate) fn error_json(err: &FfiError) -> String {
    let (kind, feature) = match err {
        FfiError::InvalidArgument { .. } => ("invalid_argument", None),
        FfiError::Io { .. } => ("io", None),
        FfiError::Probe { .. } => ("probe", None),
        FfiError::Pipeline { .. } => ("pipeline", None),
        FfiError::Unsupported { .. } => ("unsupported", None),
        FfiError::Cancelled => ("cancelled", None),
        FfiError::FeatureDisabled { feature, .. } => ("feature_disabled", Some(feature.as_str())),
    };
    let mut out = format!(
        "{{\"error\":{{\"kind\":{},\"reason\":{}",
        quoted(kind),
        quoted(&err.to_string()),
    );
    if let Some(feature) = feature {
        out.push_str(",\"feature\":");
        out.push_str(&quoted(feature));
    }
    out.push_str("}}");
    out
}

fn required_budget(root: &JsonValue) -> Result<FfiResourceBudget, FfiError> {
    decode_budget(req(root, "budget")?)
}

fn required_endpoint(root: &JsonValue, key: &str) -> Result<FfiMediaEndpoint, FfiError> {
    decode_endpoint(req(root, key)?).map_err(|e| match e {
        FfiError::InvalidArgument { reason } => invalid(format!("field '{key}': {reason}")),
        other => other,
    })
}

fn opt_spatial(root: &JsonValue) -> Result<Option<FfiSpatialFilter>, FfiError> {
    match opt_obj(root, "spatial_filter")? {
        Some(value) => Ok(Some(decode_spatial(value)?)),
        None => Ok(None),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one dispatch table owns every operation's decode-and-call sequence"
)]
fn run(op: &str, root: &JsonValue, observer: Observer) -> Result<String, FfiError> {
    match op {
        "default_resource_budget" => Ok(budget_json(&crate::default_resource_budget())),
        "mobile_resource_budget" => {
            let memory = opt_u64(root, "total_memory_bytes")?;
            Ok(budget_json(&crate::mobile_resource_budget(memory)))
        }
        "compiled_capabilities" => Ok(capabilities_json(&crate::compiled_capabilities())),
        "probe_hardware" => Ok(hardware_json(&crate::probe_hardware()?)),
        "probe_media" => Ok(media_info_json(&crate::probe_media(required_endpoint(
            root, "endpoint",
        )?)?)),
        "convert_image" => {
            let image_options = match opt_obj(root, "image_options")? {
                Some(value) => Some(decode_image_options(value)?),
                None => None,
            };
            Ok(quoted(&crate::convert_image(
                required_endpoint(root, "source")?,
                required_endpoint(root, "target")?,
                opt_string(root, "format")?,
                opt_u8(root, "quality")?,
                req_bool(root, "lossless")?,
                image_options,
                opt_spatial(root)?,
                required_budget(root)?,
                observer,
            )?))
        }
        "convert_audio" => {
            let options = match opt_obj(root, "options")? {
                Some(value) => Some(decode_audio_options(value)?),
                None => None,
            };
            let audio_filter = match opt_obj(root, "audio_filter")? {
                Some(value) => Some(decode_audio_filter(value)?),
                None => None,
            };
            // R-GPU-05 (HOTFIX-46): the Rust entry point takes one bundled
            // request record, so the JNI/libffi call never carries the flat
            // multi-argument list this JSON object replaces.
            Ok(quoted(&crate::convert_audio(
                FfiConvertAudioRequest {
                    source: required_endpoint(root, "source")?,
                    target: required_endpoint(root, "target")?,
                    format: opt_string(root, "format")?,
                    codec: opt_string(root, "codec")?,
                    quality: opt_u8(root, "quality")?,
                    options,
                    audio_filter,
                    budget: required_budget(root)?,
                },
                observer,
            )?))
        }
        "remux_video" => Ok(quoted(&crate::remux_video(
            required_endpoint(root, "source")?,
            required_endpoint(root, "target")?,
            opt_string(root, "format")?,
            required_budget(root)?,
            observer,
        )?)),
        "transcode_video" => {
            let video_options = match opt_obj(root, "video_options")? {
                Some(value) => Some(decode_video_options(value)?),
                None => None,
            };
            let temporal_filter = match opt_obj(root, "temporal_filter")? {
                Some(value) => Some(decode_temporal(value)?),
                None => None,
            };
            let audio_filter = match opt_obj(root, "audio_filter")? {
                Some(value) => Some(decode_audio_filter(value)?),
                None => None,
            };
            Ok(quoted(&crate::transcode_video(
                FfiTranscodeVideoRequest {
                    source: required_endpoint(root, "source")?,
                    target: required_endpoint(root, "target")?,
                    format: opt_string(root, "format")?,
                    vcodec: opt_string(root, "vcodec")?,
                    acodec: opt_string(root, "acodec")?,
                    quality: opt_u8(root, "quality")?,
                    vbitrate: opt_u32(root, "vbitrate")?,
                    backend_name: req_string(root, "backend_name")?,
                    hwdecode: req_string(root, "hwdecode")?,
                    video_options,
                    spatial_filter: opt_spatial(root)?,
                    temporal_filter,
                    audio_filter,
                    budget: required_budget(root)?,
                },
                observer,
            )?))
        }
        "extract_frames" => Ok(quoted(&crate::extract_frames(
            FfiExtractFramesRequest {
                source: required_endpoint(root, "source")?,
                output_dir: req_string(root, "output_dir")?,
                format: opt_string(root, "format")?,
                quality: opt_u8(root, "quality")?,
                every: opt_u32(root, "every")?,
                fps: opt_f64(root, "fps")?,
                start: req_u64(root, "start")?,
                end: opt_u64(root, "end")?,
                spatial_filter: opt_spatial(root)?,
                budget: required_budget(root)?,
            },
            observer,
        )?)),
        "stack_images" => {
            let sources_value = req(root, "sources")?;
            let mut sources = Vec::new();
            for item in sources_value
                .as_array()
                .map_err(|e| field_err("sources", e))?
            {
                sources.push(as_str(item, "sources")?.to_owned());
            }
            Ok(quoted(&crate::stack_images(
                FfiStackImagesRequest {
                    sources,
                    target: req_string(root, "target")?,
                    fps: req_f64(root, "fps")?,
                    format: opt_string(root, "format")?,
                    vcodec: opt_string(root, "vcodec")?,
                    quality: opt_u8(root, "quality")?,
                    loop_count: opt_u16(root, "loop_count")?,
                    spatial_filter: opt_spatial(root)?,
                    backend_name: req_string(root, "backend_name")?,
                    budget: required_budget(root)?,
                },
                observer,
            )?))
        }
        other => Err(invalid(format!("unknown operation '{other}'"))),
    }
}

/// Dispatches one JSON request and returns the JSON response text.
///
/// The response is always either `{"result": …}` or
/// `{"error": {"kind": …, "reason": …}}`; a panicking operation is caught
/// and reported as a pipeline error instead of unwinding across the FFI
/// boundary.
pub(crate) fn dispatch(request_json: &str, observer: Observer) -> String {
    // Parse and op extraction run inside the catch too: a panic anywhere
    // before or during `run` must surface as an error response, never
    // unwind across the FFI boundary.
    match catch_unwind(AssertUnwindSafe(|| dispatch_inner(request_json, observer))) {
        Ok(response) => response,
        Err(_) => error_json(&FfiError::Pipeline {
            reason: "native operation panicked".to_owned(),
        }),
    }
}

fn dispatch_inner(request_json: &str, observer: Observer) -> String {
    if request_json.len() > MAX_REQUEST_BYTES {
        return error_json(&invalid(format!(
            "request exceeds the maximum size of {MAX_REQUEST_BYTES} bytes"
        )));
    }
    let root = match parse(request_json) {
        Ok(root) => root,
        Err(err) => return error_json(&invalid(format!("invalid JSON request: {err}"))),
    };
    let op = match req_string(&root, "op") {
        Ok(op) => op,
        Err(err) => return error_json(&err),
    };
    match run(&op, &root, observer) {
        Ok(result) => format!("{{\"result\":{result}}}"),
        Err(err) => error_json(&err),
    }
}

#[cfg(test)]
mod tests {
    use super::{dispatch, error_json};
    use crate::FfiError;

    const BUDGET_JSON: &str = r#"{"max_heavy_image_workers":2,"max_animation_workers":2,"max_cpu_video_file_workers":2,"max_scratch_bytes":268435456,"max_decoded_video_frame_pool_bytes":134217728,"prefer_performance_cores":false}"#;

    #[test]
    fn dispatch_answers_budget_and_capability_queries() {
        let budget = dispatch(r#"{"op":"default_resource_budget"}"#, None);
        assert!(budget.contains("\"result\":{"), "{budget}");
        assert!(budget.contains("max_scratch_bytes"), "{budget}");
        assert!(!budget.contains("\"error\""), "{budget}");

        let mobile_null = dispatch(
            r#"{"op":"mobile_resource_budget","total_memory_bytes":null}"#,
            None,
        );
        assert!(mobile_null.contains("max_scratch_bytes"), "{mobile_null}");
        let mobile = dispatch(
            r#"{"op":"mobile_resource_budget","total_memory_bytes":2147483648}"#,
            None,
        );
        assert!(mobile.contains("max_scratch_bytes"), "{mobile}");

        let caps = dispatch(r#"{"op":"compiled_capabilities"}"#, None);
        assert!(caps.contains("\"profile_name\""), "{caps}");
        assert!(caps.contains("\"nvenc_compiled\""), "{caps}");
    }

    #[test]
    fn dispatch_rejects_unknown_ops_and_malformed_json() {
        let unknown = dispatch(r#"{"op":"explode"}"#, None);
        assert!(
            unknown.contains("\"kind\":\"invalid_argument\""),
            "{unknown}"
        );
        assert!(unknown.contains("unknown operation 'explode'"), "{unknown}");

        let malformed = dispatch("{not json", None);
        assert!(malformed.contains("invalid JSON request"), "{malformed}");

        let missing_op = dispatch("{}", None);
        assert!(
            missing_op.contains("missing required field 'op'"),
            "{missing_op}"
        );
    }

    #[test]
    fn dispatch_rejects_oversized_requests_before_parsing() {
        let mut request = String::with_capacity(4 * 1024 * 1024 + 16);
        request.push_str("{\"op\":\"default_resource_budget\",\"pad\":\"");
        while request.len() <= 4 * 1024 * 1024 {
            request.push('x');
        }
        request.push_str("\"}");
        let response = dispatch(&request, None);
        assert!(
            response.contains("request exceeds the maximum size"),
            "{response}"
        );
    }

    #[test]
    fn dispatch_surfaces_the_copy_codec_rejection_for_audio() {
        let request = format!(
            r#"{{"op":"convert_audio","source":{{"kind":"path","path":"/nonexistent/in.wav"}},"target":{{"kind":"path","path":"/nonexistent/out.wav"}},"format":"wav","codec":"copy","quality":null,"options":null,"audio_filter":null,"budget":{BUDGET_JSON}}}"#
        );
        let response = dispatch(&request, None);
        assert!(
            response.contains("\"kind\":\"invalid_argument\""),
            "{response}"
        );
        assert!(
            response.contains("audio codec must name an encoder, not copy or none"),
            "{response}"
        );
    }

    #[test]
    fn dispatch_validates_media_info_and_fd_endpoints() {
        // Missing file: a probe error, never a fabricated success.
        let request =
            r#"{"op":"probe_media","endpoint":{"kind":"path","path":"/nonexistent/missing.mp4"}}"#
                .to_owned();
        let response = dispatch(&request, None);
        assert!(response.contains("\"kind\":\"probe\""), "{response}");

        let bad_kind = dispatch(
            r#"{"op":"probe_media","endpoint":{"kind":"socket","path":"/x"}}"#,
            None,
        );
        assert!(bad_kind.contains("endpoint kind must be"), "{bad_kind}");
    }

    #[cfg(unix)]
    #[test]
    fn dispatch_rejects_negative_file_descriptors() {
        let request =
            r#"{"op":"probe_media","endpoint":{"kind":"fd","fd":-1,"display_name":"in.png"}}"#;
        let response = dispatch(request, None);
        assert!(
            response.contains("\"kind\":\"invalid_argument\""),
            "{response}"
        );
        assert!(
            response.contains("file descriptor must be non-negative"),
            "{response}"
        );
    }

    #[test]
    fn error_json_output_is_well_formed_json() {
        // Regression: the builder opened two objects but appended three
        // closing braces, so every error response was invalid JSON and
        // Kotlin mapped it to a generic pipeline failure. Parsing the
        // full output (which rejects trailing characters) pins the shape.
        for err in [
            FfiError::Cancelled,
            FfiError::Io {
                reason: "disk full".to_owned(),
            },
            FfiError::FeatureDisabled {
                feature: "img-avif".to_owned(),
                reason: "compiled out".to_owned(),
            },
        ] {
            let text = error_json(&err);
            let parsed = crate::json::parse(&text);
            assert!(parsed.is_ok(), "error output must parse as JSON: {text}");
            let expected_fields = if text.contains("\"feature\"") { 3 } else { 2 };
            if let Ok(parsed) = parsed {
                let error = parsed.get("error").and_then(|value| value.as_object().ok());
                assert!(error.is_some(), "error output must carry an object: {text}");
                assert_eq!(error.map_or(0, <[_]>::len), expected_fields, "{text}");
            }
        }
    }

    #[test]
    fn error_json_keeps_feature_name_only_for_feature_disabled() {
        let disabled = error_json(&FfiError::FeatureDisabled {
            feature: "img-avif".to_owned(),
            reason: "compiled out".to_owned(),
        });
        assert!(
            disabled.contains("\"kind\":\"feature_disabled\""),
            "{disabled}"
        );
        assert!(disabled.contains("\"feature\":\"img-avif\""), "{disabled}");

        let plain = error_json(&FfiError::Io {
            reason: "disk full".to_owned(),
        });
        assert!(plain.contains("\"kind\":\"io\""), "{plain}");
        assert!(!plain.contains("\"feature\""), "{plain}");

        let cancelled = error_json(&FfiError::Cancelled);
        assert!(cancelled.contains("\"kind\":\"cancelled\""), "{cancelled}");
    }
}
