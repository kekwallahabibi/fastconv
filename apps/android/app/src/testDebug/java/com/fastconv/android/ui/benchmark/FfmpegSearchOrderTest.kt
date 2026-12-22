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
    fun searchOrderIsBundledThenUserThenExternalThenTmpThenPath() {
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "/custom/ffmpeg",
            nativeLibPath = bundled,
            externalFilesPath = external,
            pathFfmpegPath = "/system/bin/ffmpeg",
        )
        assertEquals(
            listOf(
                FfmpegSource.BUNDLED_LIB, FfmpegSource.USER_INPUT, FfmpegSource.EXTERNAL_FILES,
                FfmpegSource.TMP, FfmpegSource.PATH_LOOKUP,
            ),
            candidates.map { it.source },
        )
        // The bundled debug binary wins even over an explicitly typed path.
        assertEquals(bundled, candidates.first().path)
        assertEquals("/custom/ffmpeg", candidates[1].path)
        assertEquals(external, candidates[2].path)
        assertEquals(FfmpegSearchOrder.TMP_FFMPEG, candidates[3].path)
        assertEquals("/system/bin/ffmpeg", candidates.last().path)
    }

    @Test
    fun withoutBundledCandidateNoCandidateClaimsBundled() {
        // Release invariance, as far as JVM-testable: with no native-library
        // binary staged (release builds, or a debug build built with
        // -PfastconvBundleFfmpeg=false) no candidate is BUNDLED_LIB, so
        // discovery can only ever accept a user-supplied binary.
        val candidates = FfmpegSearchOrder.candidates(
            userPath = "/custom/ffmpeg",
            nativeLibPath = null,
            externalFilesPath = external,
            pathFfmpegPath = "/system/bin/ffmpeg",
        )
        assertTrue(candidates.none { it.source == FfmpegSource.BUNDLED_LIB })
        assertEquals("/custom/ffmpeg", candidates.first().path)
    }

    @Test
    fun provenanceLabelsDistinguishBundledFromUserSupplied() {
        assertEquals(
            "bundled (debug build, ffmpeg n9.1)",
            ffmpegProvenanceLabel(
                FfmpegSource.BUNDLED_LIB,
                "ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers",
            ),
        )
        assertEquals(
            "bundled (debug build)",
            ffmpegProvenanceLabel(FfmpegSource.BUNDLED_LIB, null),
        )
        assertEquals(
            "user-supplied",
            ffmpegProvenanceLabel(FfmpegSource.USER_INPUT, "ffmpeg version 6.1.1"),
        )
        assertEquals(
            "user-supplied",
            ffmpegProvenanceLabel(FfmpegSource.TMP, null),
        )
        assertEquals("7.0.1-static", ffmpegVersionToken("ffmpeg version 7.0.1-static https://johnvansickle.com/ffmpeg/"))
        assertNull(ffmpegVersionToken("no version here"))
        assertNull(ffmpegVersionToken(null))
        // The marker without the trailing space must not yield a bogus token.
        assertNull(ffmpegVersionToken("ffmpeg version"))
        assertNull(ffmpegVersionToken("ffmpeg versioning build"))
        assertEquals(
            "bundled (debug build)",
            ffmpegProvenanceLabel(FfmpegSource.BUNDLED_LIB, "ffmpeg version"),
        )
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
