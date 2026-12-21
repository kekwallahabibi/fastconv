package com.fastconv.android.ui.benchmark

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FfmpegSearchOrderTest {

    private val bundled = "/data/app/~~x/com.fastconv.Fastconv-y/lib/x86_64/libffmpeg.so"
    private val external = "/sdcard/Android/data/com.fastconv.Fastconv/files/ffmpeg"

    @Test
    fun searchOrderIsUserThenExternalThenBundledThenTmpThenPath() {
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "/custom/ffmpeg",
            nativeLibPath = bundled,
            externalFilesPath = external,
            pathFfmpegPath = "/system/bin/ffmpeg",
        )
        assertEquals(
            listOf(
                FfmpegSource.USER_INPUT, FfmpegSource.EXTERNAL_FILES, FfmpegSource.BUNDLED_LIB,
                FfmpegSource.TMP, FfmpegSource.PATH_LOOKUP,
            ),
            candidates.map { it.source },
        )
        assertEquals("/custom/ffmpeg", candidates.first().path)
        assertEquals(external, candidates[1].path)
        assertEquals(bundled, candidates[2].path)
        assertEquals(FfmpegSearchOrder.TMP_FFMPEG, candidates[3].path)
        assertEquals("/system/bin/ffmpeg", candidates.last().path)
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

    @Test
    fun pathLookupFindsFirstFfmpegOnPath() {
        val found = FfmpegSearchOrder.pathLookupCandidate("/nope:/system/bin:/usr/bin") { path ->
            path == "/system/bin/ffmpeg"
        }
        assertEquals("/system/bin/ffmpeg", found)
        assertNull(FfmpegSearchOrder.pathLookupCandidate(null))
        assertNull(FfmpegSearchOrder.pathLookupCandidate("  "))
        assertNull(FfmpegSearchOrder.pathLookupCandidate("/nope:/also-nope") { false })
        // Empty PATH segments are ignored, never probed as relative "ffmpeg".
        assertEquals(
            "/bin/ffmpeg",
            FfmpegSearchOrder.pathLookupCandidate(":/bin:") { it == "/bin/ffmpeg" },
        )
        assertEquals(File("/bin", "ffmpeg").absolutePath, "/bin/ffmpeg")
    }
}
