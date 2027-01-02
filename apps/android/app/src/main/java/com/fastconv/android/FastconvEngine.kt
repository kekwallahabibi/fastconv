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
 * Thin, injectable facade over the JNI binding-layer API. Production code uses
 * [NativeFastconvEngine]; unit tests use [FakeFastconvEngine].
 */
interface FastconvEngine {
    fun compiledCapabilities(): FfiCompiledCapabilities

    fun probeHardware(): FfiHardwareInfo

    fun defaultResourceBudget(): FfiResourceBudget

    fun mobileResourceBudget(totalMemoryBytes: ULong?): FfiResourceBudget

    /** Budget derived from the device's physical memory. */
    fun deviceResourceBudget(): FfiResourceBudget

    /**
     * Probes one document. The result carries the first video stream codec
     * and the audio codec label (`FfiMediaInfo.videoCodec`/`audioCodec`),
     * which callers wire into the job model for defaults and preflight.
     */
    suspend fun probeMedia(endpoint: FfiMediaEndpoint): FfiMediaInfo

    suspend fun convertImage(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        quality: UByte?,
        lossless: Boolean,
        imageOptions: FfiImageOptions?,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String

    suspend fun convertAudio(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        codec: String?,
        quality: UByte?,
        options: FfiAudioOptions?,
        audioFilter: FfiAudioFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String

    suspend fun remuxVideo(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String

    suspend fun transcodeVideo(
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
    ): String

    suspend fun extractFrames(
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
    ): String

    suspend fun stackImages(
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
    ): String
}
