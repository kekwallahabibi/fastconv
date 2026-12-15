package com.fastconv.android.ui.convert

import com.fastconv.android.testCapabilities
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TargetFormatResolverTest {

    private val capabilities = testCapabilities()

    private fun job(
        kind: MediaKind?,
        target: String? = null,
        id: String = "job",
    ) = ConvertJob(
        id = id,
        uri = "content://doc/$id",
        displayName = "clip.mp4",
        kind = kind,
        probe = ProbeState.Ready(),
        targetFormat = target,
    )

    @Test
    fun `image targets come only from image outputs`() {
        val options = TargetFormatResolver.optionsFor(MediaKind.IMAGE, capabilities)
        assertEquals(capabilities.imageOutputs, options.map { it.id })
        assertTrue(options.all { it.family == FormatFamily.IMAGE })
    }

    @Test
    fun `audio targets come only from audio outputs`() {
        val options = TargetFormatResolver.optionsFor(MediaKind.AUDIO, capabilities)
        assertEquals(capabilities.audioOutputs, options.map { it.id })
        assertTrue(options.all { it.family == FormatFamily.AUDIO })
    }

    @Test
    fun `video targets are containers plus audio extraction and animations`() {
        val options = TargetFormatResolver.optionsFor(MediaKind.VIDEO, capabilities)
        assertEquals(
            capabilities.videoContainers + capabilities.audioOutputs + capabilities.animatedOutputs,
            options.map { it.id },
        )
        assertTrue(options.filter { it.id in capabilities.videoContainers }.none { it.extractsAudioFromVideo })
        assertTrue(options.filter { it.id in capabilities.audioOutputs }.all { it.extractsAudioFromVideo })
        assertTrue(options.filter { it.id in capabilities.animatedOutputs }.all { it.isAnimation })
    }

    @Test
    fun `animated targets are an explicit family and follow capabilities`() {
        val full = testCapabilities().copy(
            animatedOutputs = listOf("gif", "webp", "apng", "jxl", "avif", "heic"),
        )
        val fullOptions = TargetFormatResolver.optionsFor(MediaKind.VIDEO, full)
            .filter { it.isAnimation }
        assertEquals(full.animatedOutputs, fullOptions.map { it.id })
        assertTrue(fullOptions.all { it.family == FormatFamily.ANIMATION })
        assertTrue(fullOptions.none { it.extractsAudioFromVideo })
        assertTrue(fullOptions.all { it.family != FormatFamily.IMAGE })

        val slim = com.fastconv.android.slimCapabilities()
        val slimOptions = TargetFormatResolver.optionsFor(MediaKind.VIDEO, slim)
            .filter { it.isAnimation }
        assertEquals(listOf("gif", "webp", "apng"), slimOptions.map { it.id })
        assertTrue(FormatFamily.ANIMATION in
            TargetFormatResolver.globalOptions(slim).map { it.family })
    }

    @Test
    fun `video default prefers containers over animations`() {
        val caps = testCapabilities(
            videoContainers = listOf("mp4", "mov"),
            audioOutputs = listOf("mp3"),
        ).copy(animatedOutputs = listOf("gif", "webp"))
        val target = TargetFormatResolver.defaultTargetFor(
            MediaKind.VIDEO,
            "mp4",
            "movie.mp4",
            caps,
        )
        assertTrue(target == "mov" || target == "mp4")
        assertTrue(target != "gif" && target != "webp")
    }

    @Test
    fun `video targets deduplicate formats shared by containers and audio outputs`() {
        val overlapping = testCapabilities(
            videoContainers = listOf("mp4", "mkv"),
            audioOutputs = listOf("mp3", "mp4", "m4a"),
        )
        val options = TargetFormatResolver.optionsFor(MediaKind.VIDEO, overlapping)
        assertEquals(options.size, options.map { it.id }.distinct().size)
        // The shared id stays a video container, never an audio extraction.
        assertFalse(options.single { it.id == "mp4" }.extractsAudioFromVideo)
        assertTrue(options.single { it.id == "mp3" }.extractsAudioFromVideo)
        assertFalse(TargetFormatResolver.isAudioExtraction(MediaKind.VIDEO, "mp4", overlapping))
        assertTrue(TargetFormatResolver.isAudioExtraction(MediaKind.VIDEO, "mp3", overlapping))
    }

    @Test
    fun `no kind yields no targets`() {
        assertTrue(TargetFormatResolver.optionsFor(null, capabilities).isEmpty())
        assertNull(TargetFormatResolver.familyOf(null, capabilities))
    }

    @Test
    fun `default avoids a no-op same-format target`() {
        assertEquals(
            "png",
            TargetFormatResolver.defaultTargetFor(MediaKind.IMAGE, "jpeg", "photo.jpg", capabilities),
        )
        assertEquals(
            "jpeg",
            TargetFormatResolver.defaultTargetFor(MediaKind.IMAGE, "png", "photo.png", capabilities),
        )
        assertEquals(
            "mov",
            TargetFormatResolver.defaultTargetFor(MediaKind.VIDEO, "mp4", "movie.mp4", capabilities),
        )
        assertEquals(
            "flac",
            TargetFormatResolver.defaultTargetFor(
                MediaKind.AUDIO,
                "wav",
                "song.wav",
                capabilities,
                sourceAudioCodec = "pcm",
            ),
        )
    }

    @Test
    fun `video default respects the probed source codec`() {
        // MP4 inputs prefer MOV over MKV so ISO BMFF edit lists (AAC preroll)
        // stay representable and slim builds can re-encode with MJPEG.
        assertEquals(
            "mov",
            TargetFormatResolver.defaultTargetFor(
                MediaKind.VIDEO,
                "mp4",
                "movie.mp4",
                capabilities,
                sourceVideoCodec = "h264",
            ),
        )
        assertEquals(
            "mov",
            TargetFormatResolver.defaultTargetFor(
                MediaKind.VIDEO,
                "mp4",
                "movie.mp4",
                capabilities,
                sourceVideoCodec = "mjpeg",
            ),
        )
        // The FFI reports "H.264", not "h264": it must normalize before the
        // container compatibility check or every alternative is rejected.
        assertEquals(
            "mov",
            TargetFormatResolver.defaultTargetFor(
                MediaKind.VIDEO,
                "mp4",
                "movie.mp4",
                capabilities,
                sourceVideoCodec = "H.264",
                sourceAudioCodec = "AAC",
            ),
        )
    }

    @Test
    fun `default falls back to the first format of the source family`() {
        assertEquals(
            "png",
            TargetFormatResolver.defaultTargetFor(MediaKind.IMAGE, "avif", "photo.avif", capabilities),
        )
    }

    @Test
    fun `video default never selects audio extraction`() {
        val audioOnly = testCapabilities(videoContainers = emptyList())
        val target = TargetFormatResolver.defaultTargetFor(
            MediaKind.VIDEO,
            "mp3",
            "movie.mp4",
            audioOnly,
        )
        assertNull(target)
    }

    @Test
    fun `short labels are concise and stable`() {
        assertEquals("MP3", TargetFormatResolver.conciseLabel("mp3"))
        assertEquals("JPEG", TargetFormatResolver.conciseLabel("jpg"))
        assertEquals("WAV", TargetFormatResolver.conciseLabel(".wave"))
        assertEquals("MP4", TargetFormatResolver.conciseLabel("MP4"))
        assertEquals("XYZ", TargetFormatResolver.conciseLabel("xyz"))
    }

    @Test
    fun `audio extraction is only true for video sources and audio-only targets`() {
        assertTrue(TargetFormatResolver.isAudioExtraction(MediaKind.VIDEO, "mp3", capabilities))
        assertFalse(TargetFormatResolver.isAudioExtraction(MediaKind.VIDEO, "mp4", capabilities))
        assertFalse(TargetFormatResolver.isAudioExtraction(MediaKind.AUDIO, "mp3", capabilities))
        assertFalse(TargetFormatResolver.isAudioExtraction(MediaKind.IMAGE, "png", capabilities))
        assertFalse(TargetFormatResolver.isAudioExtraction(MediaKind.VIDEO, null, capabilities))
    }

    @Test
    fun `warning triggers for video audio extraction and clears otherwise`() {
        val jobs = listOf(job(MediaKind.VIDEO, target = "mp4"))

        assertTrue(
            TargetFormatResolver.shouldWarnAudioExtraction(jobs, pendingFormat = "mp3", capabilities),
        )
        assertFalse(
            TargetFormatResolver.shouldWarnAudioExtraction(jobs, pendingFormat = "mkv", capabilities),
        )
        assertFalse(
            TargetFormatResolver.shouldWarnAudioExtraction(jobs, pendingFormat = null, capabilities),
        )

        val extracting = jobs.map { it.copy(targetFormat = "flac") }
        assertTrue(
            TargetFormatResolver.shouldWarnAudioExtraction(extracting, pendingFormat = null, capabilities),
        )
        val cleared = jobs.map { it.copy(targetFormat = "webm") }
        assertFalse(
            TargetFormatResolver.shouldWarnAudioExtraction(cleared, pendingFormat = null, capabilities),
        )
    }

    @Test
    fun `warning ignores non-video jobs`() {
        val jobs = listOf(job(MediaKind.IMAGE, target = "png", id = "img"))
        assertFalse(
            TargetFormatResolver.shouldWarnAudioExtraction(jobs, pendingFormat = "mp3", capabilities),
        )
    }

    @Test
    fun `highlights are grouped from capabilities only`() {
        val highlights = TargetFormatResolver.highlights(capabilities, limitPerFamily = 2)
        assertEquals(listOf(FormatFamily.IMAGE, FormatFamily.VIDEO, FormatFamily.AUDIO), highlights.map { it.family })
        assertEquals(listOf("PNG", "JPEG"), highlights[0].formats)
        assertEquals(listOf("MP4", "MKV"), highlights[1].formats)
        assertEquals(listOf("WAV", "FLAC"), highlights[2].formats)

        val empty = testCapabilities(imageOutputs = emptyList(), audioOutputs = emptyList(), videoContainers = emptyList())
        assertTrue(TargetFormatResolver.highlights(empty).isEmpty())
    }

    @Test
    fun `global options are deduplicated across families`() {
        val options = TargetFormatResolver.globalOptions(capabilities)
        assertEquals(options.size, options.map { it.id }.distinct().size)
        assertTrue(options.any { it.id == "png" })
        assertTrue(options.any { it.id == "mp4" })
        assertTrue(options.any { it.id == "mp3" })
    }
}
