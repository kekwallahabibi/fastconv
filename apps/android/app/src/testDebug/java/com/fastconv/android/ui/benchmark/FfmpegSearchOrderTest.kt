package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FfmpegSearchOrderTest {

    @Test
    fun searchOrderIsUserThenAssetThenFilesThenTmp() {
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "/custom/ffmpeg",
            extractedAssetPath = "/files/ffmpeg/x86_64/ffmpeg",
            filesDirPath = "/files/ffmpeg/ffmpeg",
        )
        assertEquals(
            listOf(
                FfmpegSource.USER_INPUT,
                FfmpegSource.DEBUG_ASSET,
                FfmpegSource.FILES_DIR,
                FfmpegSource.TMP,
            ),
            candidates.map { it.source },
        )
        assertEquals("/custom/ffmpeg", candidates.first().path)
        assertEquals(FfmpegSearchOrder.TMP_FFMPEG, candidates.last().path)
    }

    @Test
    fun blankUserPathAndMissingAssetAreSkipped() {
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "   ",
            extractedAssetPath = null,
            filesDirPath = "/files/ffmpeg/ffmpeg",
        )
        assertEquals(listOf(FfmpegSource.FILES_DIR, FfmpegSource.TMP), candidates.map { it.source })
    }

    @Test
    fun userPathIsTrimmed() {
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "  /custom/ffmpeg  ",
            extractedAssetPath = null,
            filesDirPath = null,
        )
        assertEquals("/custom/ffmpeg", candidates.first().path)
        assertTrue(candidates.none { it.path.contains(' ') })
    }
}
