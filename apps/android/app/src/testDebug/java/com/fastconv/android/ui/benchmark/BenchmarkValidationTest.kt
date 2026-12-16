package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkValidationTest {

    private fun run(engine: EngineKind, failure: String? = null) =
        EngineRun(engine = engine, samplesMs = listOf(10.0), failure = failure)

    @Test
    fun sharedChecksCountForBothRows() {
        // PSNR compares both contenders and is prefixed by neither engine name.
        val checks = listOf(ValidationCheck("PSNR fastconv vs ffmpeg", passed = false))
        assertEquals(false, engineValidationPassed(EngineKind.FASTCONV, run(EngineKind.FASTCONV), checks))
        assertEquals(false, engineValidationPassed(EngineKind.FFMPEG, run(EngineKind.FFMPEG), checks))
    }

    @Test
    fun engineSpecificChecksOnlyAffectTheirOwnRow() {
        val checks = listOf(
            ValidationCheck("fastconv output exists", passed = true),
            ValidationCheck("ffmpeg output exists", passed = false),
        )
        assertEquals(true, engineValidationPassed(EngineKind.FASTCONV, run(EngineKind.FASTCONV), checks))
        assertEquals(false, engineValidationPassed(EngineKind.FFMPEG, run(EngineKind.FFMPEG), checks))
    }

    @Test
    fun aFailedRunIsAlwaysFalse() {
        val checks = listOf(ValidationCheck("fastconv output exists", passed = true))
        assertEquals(false, engineValidationPassed(EngineKind.FASTCONV, run(EngineKind.FASTCONV, failure = "boom"), checks))
    }

    @Test
    fun noRelevantChecksIsUnknownNotPass() {
        assertNull(engineValidationPassed(EngineKind.FASTCONV, run(EngineKind.FASTCONV), emptyList()))
    }

    @Test
    fun checkNamesAreTheStableEnglishPrefixes() {
        assertEquals("fastconv", EngineKind.FASTCONV.checkName())
        assertEquals("ffmpeg", EngineKind.FFMPEG.checkName())
    }

    @Test
    fun downsampleHonoursTheCapForExtremeAspectRatios() {
        val width = 1
        val height = 1_000_000
        val sampled = ImageMetrics.downsample(IntArray(width * height), width, height, maxPixels = 65_536)
        assertTrue(sampled.width > 0 && sampled.height > 0)
        assertTrue(
            "sampled ${sampled.width}x${sampled.height} exceeds the cap",
            sampled.pixels.size <= 65_536,
        )
        assertFalse(sampled.pixels.isEmpty())
    }
}
