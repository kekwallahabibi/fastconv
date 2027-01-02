package uniffi.fastconv_ffi

/**
 * Hand-maintained JNI binding layer for `libfastconv_ffi.so`.
 *
 * This file replaces the former UniFFI-generated bindings. The record,
 * enum, error and function shapes below are the exact contract the app's
 * Compose screens and [com.fastconv.android.NativeFastconvEngine] were
 * written against — including the `uniffi.fastconv_ffi` package name, which
 * is retained deliberately so no call site changes. Requests cross into
 * Rust as one JSON object per call through the single JNI entry point
 * `NativeBridge.nativeDispatch`; responses are JSON too, with
 * `FfiException` subclasses rebuilt on this side. No third-party binding
 * runtime (the former JNA transport) is involved any more.
 *
 * This file is committed source now, not build output:
 * `scripts/build-native.sh` only cross-compiles the native library.
 */

// ---------------------------------------------------------------------------
// Records and enums (mirror of the Rust FFI records in `crates/ffi`)
// ---------------------------------------------------------------------------

data class FfiResourceBudget(
    val maxHeavyImageWorkers: ULong,
    val maxAnimationWorkers: ULong,
    val maxCpuVideoFileWorkers: ULong,
    val maxScratchBytes: ULong,
    val maxDecodedVideoFramePoolBytes: ULong,
    val preferPerformanceCores: Boolean,
)

data class FfiCompiledCapabilities(
    val profileName: String,
    val imageInputs: List<String>,
    val imageOutputs: List<String>,
    val audioInputs: List<String>,
    val audioOutputs: List<String>,
    val videoContainers: List<String>,
    val videoDecodeCodecs: List<String>,
    val videoEncodeCodecs: List<String>,
    val animatedOutputs: List<String>,
    val mediacodecCompiled: Boolean,
    val mediacodecVideoOutputSupported: Boolean,
    val nvencCompiled: Boolean,
)

data class FfiDetectedBackend(
    val name: String,
    val capability: String,
    val deviceName: String,
    val evidence: String,
)

data class FfiHardwareInfo(
    val cpuModel: String,
    val architecture: String,
    val backends: List<FfiDetectedBackend>,
    val mediacodecEncodeCodecs: List<String>,
)

data class FfiMediaInfo(
    val kind: String,
    val format: String,
    val streams: UInt,
    val width: UInt,
    val height: UInt,
    val videoCodec: String?,
    val audioCodec: String?,
)

enum class FfiScaleFit { EXACT, FIT_WIDTH, FIT_HEIGHT, FIT_BOX }

data class FfiScale(
    val width: UInt?,
    val height: UInt?,
    val fit: FfiScaleFit,
)

data class FfiCrop(
    val width: UInt,
    val height: UInt,
    val x: UInt,
    val y: UInt,
)

data class FfiRgbColor(
    val r: UByte,
    val g: UByte,
    val b: UByte,
)

data class FfiPad(
    val width: UInt,
    val height: UInt,
    val x: UInt?,
    val y: UInt?,
    val colorHex: String?,
    val colorRgb: FfiRgbColor?,
)

data class FfiSpatialFilter(
    val scale: FfiScale?,
    val crop: FfiCrop?,
    val pad: FfiPad?,
    val rotateDegrees: UShort?,
    val flipH: Boolean,
    val flipV: Boolean,
)

data class FfiTemporalFilter(
    val startMs: ULong?,
    val endMs: ULong?,
    val fps: Double?,
    val speed: Double?,
)

data class FfiAudioFilter(
    val startMs: ULong?,
    val endMs: ULong?,
    val speed: Double?,
    val volumeDb: Double?,
)

enum class FfiCompressionLevel { FAST, BALANCED, BEST }

enum class FfiTiffCompression { DEFLATE, LZW, PACKBITS, NONE }

enum class FfiChromaSubsampling { YUV420, YUV444 }

data class FfiImageOptions(
    val compressionLevel: FfiCompressionLevel?,
    val tiffCompression: FfiTiffCompression?,
    val chroma: FfiChromaSubsampling?,
)

enum class FfiAudioBitDepth { INT8, INT16, INT24, INT32, FLOAT32 }

data class FfiAudioOptions(
    val sampleRate: UInt?,
    val channels: UShort?,
    val bitDepth: FfiAudioBitDepth?,
    val bitrateKbps: UInt?,
    val trackIndex: UInt?,
)

data class FfiVideoOptions(
    val audioBitrateKbps: UInt?,
    val audioSampleRate: UInt?,
    val audioChannels: UShort?,
    val loopCount: UShort?,
)

// Bundled multi-argument requests (HOTFIX-46 / R-GPU-05): these functions
// cross the JNA/libffi boundary with one record + observer instead of up
// to fifteen ByValue structs, whose spilled stack slots libffi on ARM64
// undercounted (SIGSEGV on device). Their Rust counterparts are the
// `Ffi*Request` records in `crates/ffi/src/lib.rs`.
data class FfiConvertAudioRequest(
    val source: FfiMediaEndpoint,
    val target: FfiMediaEndpoint,
    val format: String?,
    val codec: String?,
    val quality: UByte?,
    val options: FfiAudioOptions?,
    val audioFilter: FfiAudioFilter?,
    val budget: FfiResourceBudget,
)

data class FfiTranscodeVideoRequest(
    val source: FfiMediaEndpoint,
    val target: FfiMediaEndpoint,
    val format: String?,
    val vcodec: String?,
    val acodec: String?,
    val quality: UByte?,
    val vbitrate: UInt?,
    val backendName: String,
    val hwdecode: String,
    val videoOptions: FfiVideoOptions?,
    val spatialFilter: FfiSpatialFilter?,
    val temporalFilter: FfiTemporalFilter?,
    val audioFilter: FfiAudioFilter?,
    val budget: FfiResourceBudget,
)

data class FfiExtractFramesRequest(
    val source: FfiMediaEndpoint,
    val outputDir: String,
    val format: String?,
    val quality: UByte?,
    val every: UInt?,
    val fps: Double?,
    val start: ULong,
    val end: ULong?,
    val spatialFilter: FfiSpatialFilter?,
    val budget: FfiResourceBudget,
)

data class FfiStackImagesRequest(
    val sources: List<String>,
    val target: String,
    val fps: Double,
    val format: String?,
    val vcodec: String?,
    val quality: UByte?,
    val loopCount: UShort?,
    val spatialFilter: FfiSpatialFilter?,
    val backendName: String,
    val budget: FfiResourceBudget,
)

/** Source or target, addressed by filesystem path or by raw descriptor. */
sealed class FfiMediaEndpoint {
    data class Path(val path: String) : FfiMediaEndpoint()

    data class Fd(val fd: Int, val displayName: String) : FfiMediaEndpoint()
}

/** Errors crossing the FFI boundary; mirrors the Rust `FfiError` enum. */
sealed class FfiException(message: String) : Exception(message) {
    class InvalidArgument(val reason: String) : FfiException(reason)

    class Io(val reason: String) : FfiException(reason)

    class Probe(val reason: String) : FfiException(reason)

    class Pipeline(val reason: String) : FfiException(reason)

    class Unsupported(val reason: String) : FfiException(reason)

    class Cancelled : FfiException("conversion cancelled by the caller")

    class FeatureDisabled(
        val feature: String,
        val reason: String,
    ) : FfiException(reason)
}

/** Progress/cancellation callback bridged to the Rust pipeline observer. */
interface FfiExecutionObserver {
    fun onProgress(completed: ULong, total: ULong?)

    fun isCancelled(): Boolean
}

/**
 * Adapter the Rust side calls back into through JNI. The JVM signatures
 * (`(JJZ)V`, `()Z`) are looked up by name on this class, so the method
 * names must stay `onProgress`/`isCancelled`. `Long` carries the raw bit
 * pattern of the Rust `u64` counters.
 */
internal class JniObserverAdapter(
    private val delegate: FfiExecutionObserver,
) {
    fun onProgress(completed: Long, total: Long, hasTotal: Boolean) {
        delegate.onProgress(
            completed.toULong(),
            if (hasTotal) total.toULong() else null,
        )
    }

    fun isCancelled(): Boolean = delegate.isCancelled()
}

/** The single JNI entry point; the library loads on first use only. */
internal object NativeBridge {
    init {
        System.loadLibrary("fastconv_ffi")
    }

    external fun nativeDispatch(requestJson: String, observer: Any?): String
}

// ---------------------------------------------------------------------------
// Public entry points (same names/signatures the screens already call)
// ---------------------------------------------------------------------------

fun defaultResourceBudget(): FfiResourceBudget =
    decodeBudgetJson(callNative("""{"op":"default_resource_budget"}""", null))

fun mobileResourceBudget(totalMemoryBytes: ULong?): FfiResourceBudget =
    decodeBudgetJson(
        callNative(
            jsonObject(
                "op" to quoted("mobile_resource_budget"),
                "total_memory_bytes" to (totalMemoryBytes?.toString() ?: "null"),
            ),
            null,
        ),
    )

fun compiledCapabilities(): FfiCompiledCapabilities =
    decodeCapabilitiesJson(callNative("""{"op":"compiled_capabilities"}""", null))

fun probeHardware(): FfiHardwareInfo =
    decodeHardwareJson(callNative("""{"op":"probe_hardware"}""", null))

fun probeMedia(endpoint: FfiMediaEndpoint): FfiMediaInfo =
    decodeMediaInfoJson(
        callNative(
            jsonObject(
                "op" to quoted("probe_media"),
                "endpoint" to encodeEndpointJson(endpoint),
            ),
            null,
        ),
    )

fun convertImage(
    source: FfiMediaEndpoint,
    target: FfiMediaEndpoint,
    format: String?,
    quality: UByte?,
    lossless: Boolean,
    imageOptions: FfiImageOptions?,
    spatialFilter: FfiSpatialFilter?,
    budget: FfiResourceBudget,
    observer: FfiExecutionObserver?,
): String = callNativeString(
    jsonObject(
        "op" to quoted("convert_image"),
        "source" to encodeEndpointJson(source),
        "target" to encodeEndpointJson(target),
        "format" to encodeNullableString(format),
        "quality" to encodeNullableUnsigned(quality),
        "lossless" to lossless.toString(),
        "image_options" to encodeNullable(imageOptions) { encodeImageOptionsJson(it) },
        "spatial_filter" to encodeNullable(spatialFilter) { encodeSpatialJson(it) },
        "budget" to encodeBudgetJson(budget),
    ),
    observer,
)

fun convertAudio(
    request: FfiConvertAudioRequest,
    observer: FfiExecutionObserver?,
): String = callNativeString(
    jsonObject(
        "op" to quoted("convert_audio"),
        "source" to encodeEndpointJson(request.source),
        "target" to encodeEndpointJson(request.target),
        "format" to encodeNullableString(request.format),
        "codec" to encodeNullableString(request.codec),
        "quality" to encodeNullableUnsigned(request.quality),
        "options" to encodeNullable(request.options) { encodeAudioOptionsJson(it) },
        "audio_filter" to encodeNullable(request.audioFilter) { encodeAudioFilterJson(it) },
        "budget" to encodeBudgetJson(request.budget),
    ),
    observer,
)

fun remuxVideo(
    source: FfiMediaEndpoint,
    target: FfiMediaEndpoint,
    format: String?,
    budget: FfiResourceBudget,
    observer: FfiExecutionObserver?,
): String = callNativeString(
    jsonObject(
        "op" to quoted("remux_video"),
        "source" to encodeEndpointJson(source),
        "target" to encodeEndpointJson(target),
        "format" to encodeNullableString(format),
        "budget" to encodeBudgetJson(budget),
    ),
    observer,
)

fun transcodeVideo(
    request: FfiTranscodeVideoRequest,
    observer: FfiExecutionObserver?,
): String = callNativeString(
    jsonObject(
        "op" to quoted("transcode_video"),
        "source" to encodeEndpointJson(request.source),
        "target" to encodeEndpointJson(request.target),
        "format" to encodeNullableString(request.format),
        "vcodec" to encodeNullableString(request.vcodec),
        "acodec" to encodeNullableString(request.acodec),
        "quality" to encodeNullableUnsigned(request.quality),
        "vbitrate" to encodeNullableUnsigned(request.vbitrate),
        "backend_name" to quoted(request.backendName),
        "hwdecode" to quoted(request.hwdecode),
        "video_options" to encodeNullable(request.videoOptions) { encodeVideoOptionsJson(it) },
        "spatial_filter" to encodeNullable(request.spatialFilter) { encodeSpatialJson(it) },
        "temporal_filter" to encodeNullable(request.temporalFilter) { encodeTemporalJson(it) },
        "audio_filter" to encodeNullable(request.audioFilter) { encodeAudioFilterJson(it) },
        "budget" to encodeBudgetJson(request.budget),
    ),
    observer,
)

fun extractFrames(
    request: FfiExtractFramesRequest,
    observer: FfiExecutionObserver?,
): String = callNativeString(
    jsonObject(
        "op" to quoted("extract_frames"),
        "source" to encodeEndpointJson(request.source),
        "output_dir" to quoted(request.outputDir),
        "format" to encodeNullableString(request.format),
        "quality" to encodeNullableUnsigned(request.quality),
        "every" to encodeNullableUnsigned(request.every),
        "fps" to encodeNullableDouble(request.fps),
        "start" to request.start.toString(),
        "end" to encodeNullableUnsigned(request.end),
        "spatial_filter" to encodeNullable(request.spatialFilter) { encodeSpatialJson(it) },
        "budget" to encodeBudgetJson(request.budget),
    ),
    observer,
)

fun stackImages(
    request: FfiStackImagesRequest,
    observer: FfiExecutionObserver?,
): String = callNativeString(
    jsonObject(
        "op" to quoted("stack_images"),
        "sources" to request.sources.joinToString(",", "[", "]") { quoted(it) },
        "target" to quoted(request.target),
        "fps" to encodeNullableDouble(request.fps),
        "format" to encodeNullableString(request.format),
        "vcodec" to encodeNullableString(request.vcodec),
        "quality" to encodeNullableUnsigned(request.quality),
        "loop_count" to encodeNullableUnsigned(request.loopCount),
        "spatial_filter" to encodeNullable(request.spatialFilter) { encodeSpatialJson(it) },
        "backend_name" to quoted(request.backendName),
        "budget" to encodeBudgetJson(request.budget),
    ),
    observer,
)

// ---------------------------------------------------------------------------
// Request encoding
// ---------------------------------------------------------------------------

private fun callNative(requestJson: String, observer: FfiExecutionObserver?): FastconvJson {
    val adapter: Any? = observer?.let { JniObserverAdapter(it) }
    return unwrapNativeResponse(NativeBridge.nativeDispatch(requestJson, adapter))
}

private fun callNativeString(requestJson: String, observer: FfiExecutionObserver?): String =
    when (val result = callNative(requestJson, observer)) {
        is FastconvJson.Str -> result.value
        else -> throw FfiException.Pipeline("native conversion result is not a string")
    }

internal fun encodeBudgetJson(budget: FfiResourceBudget): String = jsonObject(
    "max_heavy_image_workers" to budget.maxHeavyImageWorkers.toString(),
    "max_animation_workers" to budget.maxAnimationWorkers.toString(),
    "max_cpu_video_file_workers" to budget.maxCpuVideoFileWorkers.toString(),
    "max_scratch_bytes" to budget.maxScratchBytes.toString(),
    "max_decoded_video_frame_pool_bytes" to budget.maxDecodedVideoFramePoolBytes.toString(),
    "prefer_performance_cores" to budget.preferPerformanceCores.toString(),
)

internal fun encodeEndpointJson(endpoint: FfiMediaEndpoint): String = when (endpoint) {
    is FfiMediaEndpoint.Path -> jsonObject(
        "kind" to quoted("path"),
        "path" to quoted(endpoint.path),
    )
    is FfiMediaEndpoint.Fd -> jsonObject(
        "kind" to quoted("fd"),
        "fd" to endpoint.fd.toString(),
        "display_name" to quoted(endpoint.displayName),
    )
}

private fun encodeScaleJson(scale: FfiScale): String = jsonObject(
    "width" to encodeNullableUnsigned(scale.width),
    "height" to encodeNullableUnsigned(scale.height),
    "fit" to quoted(scale.fit.name),
)

private fun encodeCropJson(crop: FfiCrop): String = jsonObject(
    "width" to crop.width.toString(),
    "height" to crop.height.toString(),
    "x" to crop.x.toString(),
    "y" to crop.y.toString(),
)

private fun encodeRgbJson(rgb: FfiRgbColor): String = jsonObject(
    "r" to rgb.r.toString(),
    "g" to rgb.g.toString(),
    "b" to rgb.b.toString(),
)

private fun encodePadJson(pad: FfiPad): String = jsonObject(
    "width" to pad.width.toString(),
    "height" to pad.height.toString(),
    "x" to encodeNullableUnsigned(pad.x),
    "y" to encodeNullableUnsigned(pad.y),
    "color_hex" to encodeNullableString(pad.colorHex),
    "color_rgb" to encodeNullable(pad.colorRgb) { encodeRgbJson(it) },
)

private fun encodeSpatialJson(filter: FfiSpatialFilter): String = jsonObject(
    "scale" to encodeNullable(filter.scale) { encodeScaleJson(it) },
    "crop" to encodeNullable(filter.crop) { encodeCropJson(it) },
    "pad" to encodeNullable(filter.pad) { encodePadJson(it) },
    "rotate_degrees" to encodeNullableUnsigned(filter.rotateDegrees),
    "flip_h" to filter.flipH.toString(),
    "flip_v" to filter.flipV.toString(),
)

private fun encodeTemporalJson(filter: FfiTemporalFilter): String = jsonObject(
    "start_ms" to encodeNullableUnsigned(filter.startMs),
    "end_ms" to encodeNullableUnsigned(filter.endMs),
    "fps" to encodeNullableDouble(filter.fps),
    "speed" to encodeNullableDouble(filter.speed),
)

private fun encodeAudioFilterJson(filter: FfiAudioFilter): String = jsonObject(
    "start_ms" to encodeNullableUnsigned(filter.startMs),
    "end_ms" to encodeNullableUnsigned(filter.endMs),
    "speed" to encodeNullableDouble(filter.speed),
    "volume_db" to encodeNullableDouble(filter.volumeDb),
)

private fun encodeImageOptionsJson(options: FfiImageOptions): String = jsonObject(
    "compression_level" to encodeNullableString(options.compressionLevel?.name),
    "tiff_compression" to encodeNullableString(options.tiffCompression?.name),
    "chroma" to encodeNullableString(options.chroma?.name),
)

private fun encodeAudioOptionsJson(options: FfiAudioOptions): String = jsonObject(
    "sample_rate" to encodeNullableUnsigned(options.sampleRate),
    "channels" to encodeNullableUnsigned(options.channels),
    "bit_depth" to encodeNullableString(options.bitDepth?.name),
    "bitrate_kbps" to encodeNullableUnsigned(options.bitrateKbps),
    "track_index" to encodeNullableUnsigned(options.trackIndex),
)

private fun encodeVideoOptionsJson(options: FfiVideoOptions): String = jsonObject(
    "audio_bitrate_kbps" to encodeNullableUnsigned(options.audioBitrateKbps),
    "audio_sample_rate" to encodeNullableUnsigned(options.audioSampleRate),
    "audio_channels" to encodeNullableUnsigned(options.audioChannels),
    "loop_count" to encodeNullableUnsigned(options.loopCount),
)

internal fun jsonObject(vararg fields: Pair<String, String>): String =
    fields.joinToString(",", "{", "}") { (key, value) -> quoted(key) + ":" + value }

internal fun encodeNullableUnsigned(value: ULong?): String = value?.toString() ?: "null"

internal fun encodeNullableUnsigned(value: UInt?): String = value?.toString() ?: "null"

internal fun encodeNullableUnsigned(value: UShort?): String = value?.toString() ?: "null"

internal fun encodeNullableUnsigned(value: UByte?): String = value?.toString() ?: "null"

internal fun encodeNullableString(value: String?): String =
    if (value == null) "null" else quoted(value)

internal fun encodeNullableDouble(value: Double?): String = when {
    value == null -> "null"
    !value.isFinite() -> throw FfiException.InvalidArgument(
        "numeric option must be finite, got $value",
    )
    else -> value.toString()
}

internal fun <T> encodeNullable(value: T?, encode: (T) -> String): String =
    if (value == null) "null" else encode(value)

/**
 * Quotes and escapes a string as JSON ASCII text. Non-ASCII characters are
 * emitted as `\uXXXX` escapes (one per UTF-16 unit), so the wire bytes are
 * plain ASCII — valid modified UTF-8 for the JNI string transfer.
 */
internal fun quoted(value: String): String = buildString {
    append('"')
    for (ch in value) {
        when {
            ch == '"' -> append("\\\"")
            ch == '\\' -> append("\\\\")
            ch == '\n' -> append("\\n")
            ch == '\r' -> append("\\r")
            ch == '\t' -> append("\\t")
            ch.code < 0x20 || ch.code > 0x7E -> append("\\u%04x".format(ch.code))
            else -> append(ch)
        }
    }
    append('"')
}

// ---------------------------------------------------------------------------
// Response decoding
// ---------------------------------------------------------------------------

internal fun decodeBudgetJson(value: FastconvJson): FfiResourceBudget {
    val obj = value.asObject("budget")
    return FfiResourceBudget(
        maxHeavyImageWorkers = obj.unsignedLong("max_heavy_image_workers"),
        maxAnimationWorkers = obj.unsignedLong("max_animation_workers"),
        maxCpuVideoFileWorkers = obj.unsignedLong("max_cpu_video_file_workers"),
        maxScratchBytes = obj.unsignedLong("max_scratch_bytes"),
        maxDecodedVideoFramePoolBytes = obj.unsignedLong("max_decoded_video_frame_pool_bytes"),
        preferPerformanceCores = obj.boolean("prefer_performance_cores"),
    )
}

private fun decodeCapabilitiesJson(value: FastconvJson): FfiCompiledCapabilities {
    val obj = value.asObject("capabilities")
    return FfiCompiledCapabilities(
        profileName = obj.string("profile_name"),
        imageInputs = obj.stringList("image_inputs"),
        imageOutputs = obj.stringList("image_outputs"),
        audioInputs = obj.stringList("audio_inputs"),
        audioOutputs = obj.stringList("audio_outputs"),
        videoContainers = obj.stringList("video_containers"),
        videoDecodeCodecs = obj.stringList("video_decode_codecs"),
        videoEncodeCodecs = obj.stringList("video_encode_codecs"),
        animatedOutputs = obj.stringList("animated_outputs"),
        mediacodecCompiled = obj.boolean("mediacodec_compiled"),
        mediacodecVideoOutputSupported = obj.boolean("mediacodec_video_output_supported"),
        nvencCompiled = obj.boolean("nvenc_compiled"),
    )
}

private fun decodeHardwareJson(value: FastconvJson): FfiHardwareInfo {
    val obj = value.asObject("hardware info")
    val backends = obj.array("backends").map { item ->
        val backend = item.asObject("detected backend")
        FfiDetectedBackend(
            name = backend.string("name"),
            capability = backend.string("capability"),
            deviceName = backend.string("device_name"),
            evidence = backend.string("evidence"),
        )
    }
    return FfiHardwareInfo(
        cpuModel = obj.string("cpu_model"),
        architecture = obj.string("architecture"),
        backends = backends,
        mediacodecEncodeCodecs = obj.stringList("mediacodec_encode_codecs"),
    )
}

private fun decodeMediaInfoJson(value: FastconvJson): FfiMediaInfo {
    val obj = value.asObject("media info")
    return FfiMediaInfo(
        kind = obj.string("kind"),
        format = obj.string("format"),
        streams = obj.unsignedInt("streams"),
        width = obj.unsignedInt("width"),
        height = obj.unsignedInt("height"),
        videoCodec = obj.nullableString("video_codec"),
        audioCodec = obj.nullableString("audio_codec"),
    )
}

/**
 * Unwraps one native JSON response: returns the `result` payload, or
 * throws the mapped [FfiException] for an `error` payload. A malformed
 * response is a pipeline failure, never a guessed default.
 */
internal fun unwrapNativeResponse(json: String): FastconvJson {
    val root = FastconvJsonParser(json).parseDocument().asObject("response")
    root.fields["error"]?.let { error ->
        val obj = error.asObject("error")
        val reason = obj.string("reason")
        when (val kind = obj.string("kind")) {
            "invalid_argument" -> throw FfiException.InvalidArgument(reason)
            "io" -> throw FfiException.Io(reason)
            "probe" -> throw FfiException.Probe(reason)
            "pipeline" -> throw FfiException.Pipeline(reason)
            "unsupported" -> throw FfiException.Unsupported(reason)
            "cancelled" -> throw FfiException.Cancelled()
            "feature_disabled" -> throw FfiException.FeatureDisabled(
                obj.string("feature"),
                reason,
            )
            else -> throw FfiException.Pipeline("unknown native error kind '$kind': $reason")
        }
    }
    return root.fields["result"]
        ?: throw FfiException.Pipeline("native response has neither result nor error")
}

// ---------------------------------------------------------------------------
// Minimal JSON value model + parser (bounded, mirroring the Rust side)
// ---------------------------------------------------------------------------

internal sealed class FastconvJson {
    data object Null : FastconvJson()

    data class Bool(val value: Boolean) : FastconvJson()

    /** Numbers keep their raw spelling; callers convert with range checks. */
    data class Num(val raw: String) : FastconvJson()

    data class Str(val value: String) : FastconvJson()

    data class Arr(val items: List<FastconvJson>) : FastconvJson()

    data class Obj(val fields: Map<String, FastconvJson>) : FastconvJson()
}

internal fun FastconvJson.asObject(what: String): FastconvJson.Obj =
    this as? FastconvJson.Obj
        ?: throw FfiException.Pipeline("native $what is not a JSON object")

private fun FastconvJson.Obj.required(key: String): FastconvJson =
    fields[key] ?: throw FfiException.Pipeline("native response is missing '$key'")

private fun FastconvJson.Obj.string(key: String): String =
    (required(key) as? FastconvJson.Str)?.value
        ?: throw FfiException.Pipeline("native field '$key' is not a string")

private fun FastconvJson.Obj.nullableString(key: String): String? = when (val value = fields[key]) {
    null, FastconvJson.Null -> null
    is FastconvJson.Str -> value.value
    else -> throw FfiException.Pipeline("native field '$key' is neither string nor null")
}

private fun FastconvJson.Obj.boolean(key: String): Boolean =
    (required(key) as? FastconvJson.Bool)?.value
        ?: throw FfiException.Pipeline("native field '$key' is not a boolean")

private fun FastconvJson.Obj.unsignedLong(key: String): ULong {
    val raw = (required(key) as? FastconvJson.Num)?.raw
        ?: throw FfiException.Pipeline("native field '$key' is not a number")
    if (raw.isEmpty() || !raw.all { it in '0'..'9' }) {
        throw FfiException.Pipeline("native field '$key' is not an unsigned integer: $raw")
    }
    return raw.toULongOrNull()
        ?: throw FfiException.Pipeline("native field '$key' overflows u64: $raw")
}

private fun FastconvJson.Obj.unsignedInt(key: String): UInt {
    val value = unsignedLong(key)
    if (value > UInt.MAX_VALUE.toULong()) {
        throw FfiException.Pipeline("native field '$key' overflows u32: $value")
    }
    return value.toUInt()
}

private fun FastconvJson.Obj.array(key: String): List<FastconvJson> =
    (required(key) as? FastconvJson.Arr)?.items
        ?: throw FfiException.Pipeline("native field '$key' is not an array")

private fun FastconvJson.Obj.stringList(key: String): List<String> =
    array(key).map { item ->
        (item as? FastconvJson.Str)?.value
            ?: throw FfiException.Pipeline("native field '$key' holds a non-string item")
    }

internal class FastconvJsonParser(private val text: String) {
    private var pos: Int = 0
    private var values: Int = 0

    fun parseDocument(): FastconvJson {
        val value = parseValue(0)
        skipWhitespace()
        if (pos != text.length) {
            fail("trailing characters after JSON document at offset $pos")
        }
        return value
    }

    private fun fail(message: String): Nothing =
        throw FfiException.Pipeline("invalid native response: $message")

    private fun peek(): Char? = text.getOrNull(pos)

    private fun bump(): Char? {
        val ch = peek() ?: return null
        pos++
        return ch
    }

    private fun skipWhitespace() {
        while (peek() == ' ' || peek() == '\t' || peek() == '\n' || peek() == '\r') pos++
    }

    private fun parseValue(depth: Int): FastconvJson {
        if (depth > MAX_DEPTH) fail("JSON nesting exceeds the depth limit")
        values++
        if (values > MAX_VALUES) fail("JSON value count exceeds the limit")
        skipWhitespace()
        return when (peek()) {
            '{' -> parseObject(depth)
            '[' -> parseArray(depth)
            '"' -> FastconvJson.Str(parseString())
            't' -> {
                literal("true")
                FastconvJson.Bool(true)
            }
            'f' -> {
                literal("false")
                FastconvJson.Bool(false)
            }
            'n' -> {
                literal("null")
                FastconvJson.Null
            }
            '-', in '0'..'9' -> parseNumber()
            else -> fail("unexpected character at offset $pos")
        }
    }

    private fun parseObject(depth: Int): FastconvJson.Obj {
        pos++ // consume '{'
        val fields = linkedMapOf<String, FastconvJson>()
        skipWhitespace()
        if (peek() == '}') {
            pos++
            return FastconvJson.Obj(fields)
        }
        while (true) {
            skipWhitespace()
            val key = parseString()
            skipWhitespace()
            if (bump() != ':') fail("expected ':' at offset $pos")
            if (fields.containsKey(key)) fail("duplicate object key '$key'")
            fields[key] = parseValue(depth + 1)
            skipWhitespace()
            when (bump()) {
                ',' -> Unit
                '}' -> return FastconvJson.Obj(fields)
                else -> fail("expected ',' or '}' at offset $pos")
            }
        }
    }

    private fun parseArray(depth: Int): FastconvJson.Arr {
        pos++ // consume '['
        val items = mutableListOf<FastconvJson>()
        skipWhitespace()
        if (peek() == ']') {
            pos++
            return FastconvJson.Arr(items)
        }
        while (true) {
            items += parseValue(depth + 1)
            skipWhitespace()
            when (bump()) {
                ',' -> Unit
                ']' -> return FastconvJson.Arr(items)
                else -> fail("expected ',' or ']' at offset $pos")
            }
        }
    }

    private fun literal(expected: String) {
        for (ch in expected) {
            if (bump() != ch) fail("invalid literal at offset $pos")
        }
    }

    private fun hex4(): Int {
        var value = 0
        repeat(4) {
            val ch = bump() ?: fail("truncated \\u escape")
            val digit = ch.digitToIntOrNull(16) ?: fail("invalid \\u escape digit '$ch'")
            value = value * 16 + digit
        }
        return value
    }

    private fun parseString(): String {
        if (bump() != '"') fail("expected string at offset $pos")
        val out = StringBuilder()
        while (true) {
            val ch = bump() ?: fail("unterminated string")
            when (ch) {
                '"' -> return out.toString()
                '\\' -> appendEscape(out)
                else -> {
                    if (ch.code < 0x20) fail("unescaped control character in string")
                    out.append(ch)
                }
            }
        }
    }

    private fun appendEscape(out: StringBuilder) {
        when (val esc = bump() ?: fail("unterminated escape")) {
            '"' -> out.append('"')
            '\\' -> out.append('\\')
            '/' -> out.append('/')
            'b' -> out.append('\b')
            'f' -> out.append('\u000C')
            'n' -> out.append('\n')
            'r' -> out.append('\r')
            't' -> out.append('\t')
            'u' -> appendUnicodeEscape(out)
            else -> fail("invalid escape '\\$esc'")
        }
    }

    private fun appendUnicodeEscape(out: StringBuilder) {
        val first = hex4()
        when {
            first in 0xD800..0xDBFF -> {
                if (bump() != '\\' || bump() != 'u') fail("unpaired high surrogate in \\u escape")
                val second = hex4()
                if (second !in 0xDC00..0xDFFF) fail("unpaired high surrogate in \\u escape")
                val combined = 0x10000 + ((first - 0xD800) shl 10) + (second - 0xDC00)
                out.appendCodePoint(combined)
            }
            first in 0xDC00..0xDFFF -> fail("unpaired low surrogate in \\u escape")
            else -> out.append(first.toChar())
        }
    }

    private fun peekIsDigit(): Boolean = peek()?.let { it in '0'..'9' } == true

    private fun parseNumber(): FastconvJson.Num {
        val start = pos
        if (peek() == '-') pos++
        when (peek()) {
            '0' -> pos++
            in '1'..'9' -> {
                while (peekIsDigit()) pos++
            }
            else -> fail("invalid number at offset $start")
        }
        if (peek() == '.') {
            pos++
            if (!peekIsDigit()) fail("invalid fraction at offset $start")
            while (peekIsDigit()) pos++
        }
        if (peek() == 'e' || peek() == 'E') {
            pos++
            if (peek() == '-' || peek() == '+') pos++
            if (!peekIsDigit()) fail("invalid exponent at offset $start")
            while (peekIsDigit()) pos++
        }
        return FastconvJson.Num(text.substring(start, pos))
    }

    private companion object {
        const val MAX_DEPTH = 64
        const val MAX_VALUES = 100_000
    }
}
