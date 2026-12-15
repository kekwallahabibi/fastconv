package com.fastconv.android

import uniffi.fastconv_ffi.FfiAudioFilter
import uniffi.fastconv_ffi.FfiAudioOptions
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiImageOptions
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiMediaInfo
import uniffi.fastconv_ffi.FfiResourceBudget
import uniffi.fastconv_ffi.FfiSpatialFilter
import uniffi.fastconv_ffi.FfiTemporalFilter
import uniffi.fastconv_ffi.FfiVideoOptions

/**
 * Deterministic test double for JVM unit tests: records every call and
 * returns (or throws) whatever the test configured.
 */
class FakeFastconvEngine(
    var capabilities: FfiCompiledCapabilities = FfiCompiledCapabilities(
        profileName = "fake",
        imageInputs = emptyList(),
        imageOutputs = emptyList(),
        audioInputs = emptyList(),
        audioOutputs = emptyList(),
        videoContainers = emptyList(),
        videoDecodeCodecs = emptyList(),
        videoEncodeCodecs = emptyList(),
        animatedOutputs = emptyList(),
        mediacodecCompiled = false,
        mediacodecVideoOutputSupported = false,
        nvencCompiled = false,
    ),
    var hardware: FfiHardwareInfo = FfiHardwareInfo(
        cpuModel = "fake-cpu",
        architecture = "x86_64",
        backends = emptyList(),
        mediacodecEncodeCodecs = emptyList(),
    ),
    var budget: FfiResourceBudget = FfiResourceBudget(
        maxHeavyImageWorkers = 1uL,
        maxAnimationWorkers = 1uL,
        maxCpuVideoFileWorkers = 1uL,
        maxScratchBytes = 64uL * 1024uL * 1024uL,
        maxDecodedVideoFramePoolBytes = 32uL * 1024uL * 1024uL,
        preferPerformanceCores = false,
    ),
    var result: String = "fake-conversion",
    var probeResult: FfiMediaInfo = FfiMediaInfo(
        kind = "image",
        format = "png",
        streams = 1u,
        width = 16u,
        height = 16u,
        videoCodec = null,
        audioCodec = null,
    ),
    var failure: FastconvFailure? = null,
    /** Failure thrown by the hardware/capability probes (settings card tests). */
    var hardwareFailure: FastconvFailure? = null,
) : FastconvEngine {

    /** Names of the engine calls in invocation order. */
    val calls: MutableList<String> = mutableListOf()

    override fun compiledCapabilities(): FfiCompiledCapabilities {
        calls += "compiledCapabilities"
        hardwareFailure?.let { throw it }
        return capabilities
    }

    override fun probeHardware(): FfiHardwareInfo {
        calls += "probeHardware"
        hardwareFailure?.let { throw it }
        return hardware
    }

    override fun defaultResourceBudget(): FfiResourceBudget {
        calls += "defaultResourceBudget"
        return budget
    }

    override fun mobileResourceBudget(totalMemoryBytes: ULong?): FfiResourceBudget {
        calls += "mobileResourceBudget(${totalMemoryBytes ?: "null"})"
        return budget
    }

    override fun deviceResourceBudget(): FfiResourceBudget {
        calls += "deviceResourceBudget"
        return budget
    }

    override suspend fun probeMedia(endpoint: FfiMediaEndpoint): FfiMediaInfo {
        calls += "probeMedia($endpoint)"
        failure?.let { throw it }
        return probeResult
    }

    override suspend fun convertImage(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        quality: UByte?,
        lossless: Boolean,
        imageOptions: FfiImageOptions?,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String {
        calls += "convertImage($source -> $target, format=$format, fx=${spatialFilter != null})"
        return value()
    }

    override suspend fun convertAudio(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        codec: String?,
        quality: UByte?,
        options: FfiAudioOptions?,
        audioFilter: FfiAudioFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String {
        calls += "convertAudio($source -> $target, format=$format, track=${options?.trackIndex})"
        return value()
    }

    override suspend fun remuxVideo(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String {
        calls += "remuxVideo($source -> $target, format=$format)"
        return value()
    }

    override suspend fun transcodeVideo(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        vcodec: String?,
        acodec: String?,
        quality: UByte?,
        vbitrate: UInt?,
        backendName: String,
        hwdecode: String,
        videoOptions: FfiVideoOptions?,
        spatialFilter: FfiSpatialFilter?,
        temporalFilter: FfiTemporalFilter?,
        audioFilter: FfiAudioFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String {
        calls += "transcodeVideo($source -> $target, backend=$backendName)"
        return value()
    }

    override suspend fun extractFrames(
        source: FfiMediaEndpoint,
        outputDir: String,
        format: String?,
        quality: UByte?,
        every: UInt?,
        fps: Double?,
        start: ULong,
        end: ULong?,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String {
        calls += "extractFrames($source -> $outputDir)"
        return value()
    }

    override suspend fun stackImages(
        sources: List<String>,
        target: String,
        fps: Double,
        format: String?,
        vcodec: String?,
        quality: UByte?,
        loopCount: UShort?,
        backendName: String,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String {
        calls += "stackImages(${sources.size} sources -> $target)"
        return value()
    }

    private fun value(): String {
        failure?.let { throw it }
        return result
    }
}
