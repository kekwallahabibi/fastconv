package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FfmpegSearchOrderTest {

    private val bundled = "/data/app/~~x/com.fastconv.Fastconv-y/lib/x86_64/libffmpeg.so"

    @Test
    fun searchOrderIsUserThenBundledThenTmp() {
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "/custom/ffmpeg",
            nativeLibPath = bundled,
        )
        assertEquals(
            listOf(FfmpegSource.USER_INPUT, FfmpegSource.BUNDLED_LIB, FfmpegSource.TMP),
            candidates.map { it.source },
        )
        assertEquals("/custom/ffmpeg", candidates.first().path)
        assertEquals(bundled, candidates[1].path)
        assertEquals(FfmpegSearchOrder.TMP_FFMPEG, candidates.last().path)
    }

    @Test
    fun blankUserPathAndMissingBundleAreSkipped() {
        val candidates = FfmpegSearchOrder.candidates(userPath = "   ", nativeLibPath = null)
        assertEquals(listOf(FfmpegSource.TMP), candidates.map { it.source })
    }

    @Test
    fun userPathIsTrimmed() {
        val candidates = FfmpegSearchOrder.candidates(userPath = "  /custom/ffmpeg  ", nativeLibPath = null)
        assertEquals("/custom/ffmpeg", candidates.first().path)
        assertTrue(candidates.none { it.path.contains(' ') })
    }

    @Test
    fun bundledCandidateIsTheNativeLibraryExecutableName() {
        assertEquals("libffmpeg.so", FfmpegSearchOrder.BUNDLED_FFMPEG)
        assertTrue(bundled.endsWith(FfmpegSearchOrder.BUNDLED_FFMPEG))
    }
}
