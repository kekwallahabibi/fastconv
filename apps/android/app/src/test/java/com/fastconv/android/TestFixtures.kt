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
    nvencCompiled = false,
)

/** Probe result with explicit stream/resolution metadata. */
internal fun testMediaInfo(
    kind: String = "image",
    format: String = "png",
    streams: UInt = 1u,
    width: UInt = 16u,
    height: UInt = 16u,
): FfiMediaInfo = FfiMediaInfo(
    kind = kind,
    format = format,
    streams = streams,
    width = width,
    height = height,
)

/**
 * JUnit 4 only ships `double` delta overloads and Kotlin never widens
 * `Float` to `Double` implicitly, so float comparisons go through here.
 */
internal fun assertFloatEquals(expected: Float, actual: Float, delta: Float) {
    org.junit.Assert.assertEquals(expected.toDouble(), actual.toDouble(), delta.toDouble())
}
