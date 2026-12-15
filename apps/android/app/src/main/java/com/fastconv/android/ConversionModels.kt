package com.fastconv.android

/**
 * A SAF document addressed without pulling [android.net.Uri] into pure,
 * JVM-testable logic. [uri] is the string form of the document URI;
 * [displayName] is the user-visible name when a caller already resolved one.
 */
data class MediaRef(
    val uri: String,
    val displayName: String? = null,
    /** Source byte size when the provider or probe already knows it. */
    val sizeBytes: Long? = null,
)

/** PCM depth requested for audio conversion (mirrors the FFI enum). */
enum class AudioBitDepth {
    INT8,
    INT16,
    INT24,
    INT32,
    FLOAT32,
}

/** CPU encoder effort for image formats that trade speed for size. */
enum class CompressionLevel {
    FAST,
    BALANCED,
    BEST,
}

/** TIFF strip compression; only Deflate accepts an effort level. */
enum class TiffCompression {
    DEFLATE,
    LZW,
    PACKBITS,
    NONE,
}

/** Chroma subsampling for the lossy 4:2:0/4:4:4 image encoders. */
enum class ChromaSubsampling {
    YUV420,
    YUV444,
}

/**
 * Optional image encoder settings forwarded to the native pipeline. Every
 * field is independently nullable: a format only receives the fields its
 * encoder accepts (see `ImageFormatCapabilities`).
 */
data class ImageEncodeOptions(
    val compressionLevel: CompressionLevel? = null,
    val tiffCompression: TiffCompression? = null,
    val chroma: ChromaSubsampling? = null,
) {
    /** True when no encoder option is set and the record can be dropped. */
    fun isEmpty(): Boolean =
        compressionLevel == null && tiffCompression == null && chroma == null
}

/** Optional audio encoder settings forwarded to the native pipeline. */
data class AudioOptions(
    val sampleRate: UInt? = null,
    val channels: UShort? = null,
    val bitDepth: AudioBitDepth? = null,
    val bitrateKbps: UInt? = null,
    val trackIndex: UInt? = null,
)

/**
 * Media operations the Android app can run. The sealed hierarchy makes every
 * operation explicit: a new operation is a compile error until routing,
 * staging and the native dispatcher handle it.
 */
sealed interface ConversionRequest {
    /** Source documents, in order. */
    val sources: List<MediaRef>

    /** Target document, or target tree for directory output. */
    val target: MediaRef

    data class ConvertImage(
        val source: MediaRef,
        override val target: MediaRef,
        val format: String? = null,
        val quality: UByte? = null,
        val lossless: Boolean = false,
        val imageOptions: ImageEncodeOptions? = null,
        val spatialFilter: SpatialFilter? = null,
    ) : ConversionRequest {
        override val sources: List<MediaRef> get() = listOf(source)
    }

    data class ConvertAudio(
        val source: MediaRef,
        override val target: MediaRef,
        val format: String? = null,
        val codec: String? = null,
        val quality: UByte? = null,
        val options: AudioOptions? = null,
        val audioFilter: AudioFilter? = null,
    ) : ConversionRequest {
        override val sources: List<MediaRef> get() = listOf(source)
    }

    data class RemuxVideo(
        val source: MediaRef,
        override val target: MediaRef,
        val format: String? = null,
    ) : ConversionRequest {
        override val sources: List<MediaRef> get() = listOf(source)
    }

    data class TranscodeVideo(
        val source: MediaRef,
        override val target: MediaRef,
        val format: String? = null,
        val vcodec: String? = null,
        val acodec: String? = null,
        val quality: UByte? = null,
        val vbitrate: UInt? = null,
        val backendName: String = "auto",
        val hwdecode: String = "auto",
        val videoOptions: VideoOptions? = null,
        val spatialFilter: SpatialFilter? = null,
        val temporalFilter: TemporalFilter? = null,
        val audioFilter: AudioFilter? = null,
    ) : ConversionRequest {
        override val sources: List<MediaRef> get() = listOf(source)
    }

    data class ExtractFrames(
        val source: MediaRef,
        override val target: MediaRef,
        val format: String? = null,
        val quality: UByte? = null,
        val every: UInt? = null,
        val fps: Double? = null,
        val start: ULong = 0uL,
        val end: ULong? = null,
        val spatialFilter: SpatialFilter? = null,
    ) : ConversionRequest {
        override val sources: List<MediaRef> get() = listOf(source)
    }

    data class StackImages(
        override val sources: List<MediaRef>,
        override val target: MediaRef,
        val fps: Double = 30.0,
        val format: String? = null,
        val vcodec: String? = null,
        val quality: UByte? = null,
        val loopCount: UShort? = null,
        val backendName: String = "auto",
        val spatialFilter: SpatialFilter? = null,
    ) : ConversionRequest {
        init {
            require(sources.isNotEmpty()) { "stacking requires at least one source" }
        }
    }
}

/** Live progress reported by a native conversion. */
data class ConversionProgress(
    val completed: ULong = 0uL,
    val total: ULong? = null,
) {
    /** Completion in `0..1`, or `null` when the total is unknown. */
    val fraction: Float?
        get() = total
            ?.takeIf { it > 0uL }
            ?.let { (completed.toDouble() / it.toDouble()).toFloat().coerceIn(0f, 1f) }
}

/**
 * Cancellation/progress callback handed to the executor. Kept independent of
 * the generated UniFFI types so the coordinator and its tests stay pure JVM.
 */
interface ConversionObserver {
    fun onProgress(completed: ULong, total: ULong?)

    fun isCancelled(): Boolean
}

/** Phase of a single job as reported by the media executor. */
enum class ExecutionPhase {
    STAGING,
    RUNNING,
    COMMITTING,
}

/** Result of a successful conversion. */
data class ConversionOutcome(
    val message: String,
    val outputUris: List<String> = emptyList(),
    /** Bytes actually published, when the write-back could measure them. */
    val outputSizeBytes: Long? = null,
    /** Source bytes read by the executor, when the source could be measured. */
    val sourceSizeBytes: Long? = null,
    /** Name the provider actually published (AUTO_NUMBER may have changed it). */
    val outputDisplayName: String? = null,
)

/**
 * The requested output format of any conversion request. One definition for
 * routing, MIME resolution and history so they can never disagree.
 */
val ConversionRequest.requestedFormat: String?
    get() = when (this) {
        is ConversionRequest.ConvertImage -> format
        is ConversionRequest.ConvertAudio -> format
        is ConversionRequest.RemuxVideo -> format
        is ConversionRequest.TranscodeVideo -> format
        is ConversionRequest.ExtractFrames -> format
        is ConversionRequest.StackImages -> format
    }

/** Executes one [ConversionRequest]; [SafMediaBridge] is the production impl. */
interface ConversionMediaExecutor {
    suspend fun execute(
        request: ConversionRequest,
        budget: uniffi.fastconv_ffi.FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
    ): ConversionOutcome
}
