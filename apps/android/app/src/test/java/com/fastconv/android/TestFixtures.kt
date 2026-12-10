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
