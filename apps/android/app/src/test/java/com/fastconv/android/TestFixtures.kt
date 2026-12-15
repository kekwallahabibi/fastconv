package com.fastconv.android

import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiMediaInfo
import uniffi.fastconv_ffi.FfiResourceBudget

/** Shared JVM-test fixtures. */
internal fun testBudget(): FfiResourceBudget = FfiResourceBudget(
    maxHeavyImageWorkers = 2uL,
    maxAnimationWorkers = 2uL,
    maxCpuVideoFileWorkers = 2uL,
    maxScratchBytes = 256uL * 1024uL * 1024uL,
    maxDecodedVideoFramePoolBytes = 128uL * 1024uL * 1024uL,
    preferPerformanceCores = false,
)

/** Capability snapshot with the mobile profile's usual formats. */
internal fun testCapabilities(
    imageOutputs: List<String> = listOf("png", "jpeg", "webp", "gif"),
    audioOutputs: List<String> = listOf("wav", "flac", "opus", "ogg", "mp3", "aac", "m4a"),
    videoContainers: List<String> = listOf("mp4", "mkv", "webm", "mov"),
): FfiCompiledCapabilities = FfiCompiledCapabilities(
    profileName = "test",
    imageInputs = listOf("png", "jpeg", "webp", "gif"),
    imageOutputs = imageOutputs,
    audioInputs = listOf("wav", "flac", "mp3", "ogg", "opus", "aac", "m4a"),
    audioOutputs = audioOutputs,
    videoContainers = videoContainers,
    videoDecodeCodecs = listOf("h264", "hevc", "av1", "vp9", "mjpeg"),
    videoEncodeCodecs = listOf("h264", "hevc", "av1", "vp9", "mjpeg"),
    animatedOutputs = listOf("gif", "webp"),
    mediacodecCompiled = false,
    mediacodecVideoOutputSupported = false,
    nvencCompiled = false,
)

/** Probe result with explicit stream/resolution metadata. */
internal fun testMediaInfo(
    kind: String = "image",
    format: String = "png",
    streams: UInt = 1u,
    width: UInt = 16u,
    height: UInt = 16u,
    videoCodec: String? = null,
    audioCodec: String? = null,
): FfiMediaInfo = FfiMediaInfo(
    kind = kind,
    format = format,
    streams = streams,
    width = width,
    height = height,
    videoCodec = videoCodec,
    audioCodec = audioCodec,
)

/**
 * Full-build capabilities: all 12 still images, 6 animated outputs, 9 audio
 * containers (incl. AIFF/ALAC) and 6 video containers.
 */
internal fun fullCapabilities(): FfiCompiledCapabilities = testCapabilities(
    imageOutputs = listOf(
        "png", "jpeg", "webp", "avif", "heic", "jxl",
        "bmp", "tiff", "qoi", "ico", "pnm", "gif",
    ),
    audioOutputs = listOf(
        "wav", "flac", "mp3", "aac", "opus", "ogg", "m4a", "aiff", "alac",
    ),
    videoContainers = listOf("mp4", "mov", "mkv", "webm", "avi", "ts"),
).copy(
    imageInputs = listOf(
        "png", "jpeg", "webp", "avif", "heic", "jxl",
        "bmp", "tiff", "qoi", "ico", "pnm", "gif",
    ),
    audioInputs = listOf(
        "wav", "flac", "mp3", "aac", "opus", "ogg", "m4a", "aiff", "alac",
    ),
    animatedOutputs = listOf("gif", "webp", "apng", "jxl", "avif", "heic"),
)

/** Slim-build capabilities: MJPEG is the only compiled video encoder. */
internal fun slimCapabilities(
    videoContainers: List<String> = listOf("mp4", "mkv", "webm", "mov", "avi"),
): FfiCompiledCapabilities = testCapabilities(
    videoContainers = videoContainers,
).copy(
    videoEncodeCodecs = listOf("mjpeg"),
    animatedOutputs = listOf("gif", "webp", "apng"),
)

/**
 * JUnit 4 only ships `double` delta overloads and Kotlin never widens
 * `Float` to `Double` implicitly, so float comparisons go through here.
 */
internal fun assertFloatEquals(expected: Float, actual: Float, delta: Float) {
    org.junit.Assert.assertEquals(expected.toDouble(), actual.toDouble(), delta.toDouble())
}

/**
 * Records every dispatched request. An optional [gate] keeps the run active so
 * tests can observe the intermediate progress state.
 */
internal class RecordingExecutor(
    var result: ConversionOutcome = ConversionOutcome("ok", listOf("content://out/result.png")),
    var failure: FastconvFailure? = null,
    private val gate: kotlinx.coroutines.CompletableDeferred<Unit>? = null,
) : ConversionMediaExecutor {
    val requests: MutableList<ConversionRequest> = mutableListOf()

    override suspend fun execute(
        request: ConversionRequest,
        budget: FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
    ): ConversionOutcome {
        requests += request
        onPhase(ExecutionPhase.RUNNING)
        observer.onProgress(3uL, 5uL)
        gate?.await()
        if (observer.isCancelled()) throw kotlinx.coroutines.CancellationException("cancelled")
        failure?.let { throw it }
        return result
    }
}
