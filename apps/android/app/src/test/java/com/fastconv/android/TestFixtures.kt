package com.fastconv.android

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

/**
 * JUnit 4 only ships `double` delta overloads and Kotlin never widens
 * `Float` to `Double` implicitly, so float comparisons go through here.
 */
internal fun assertFloatEquals(expected: Float, actual: Float, delta: Float) {
    org.junit.Assert.assertEquals(expected.toDouble(), actual.toDouble(), delta.toDouble())
}
