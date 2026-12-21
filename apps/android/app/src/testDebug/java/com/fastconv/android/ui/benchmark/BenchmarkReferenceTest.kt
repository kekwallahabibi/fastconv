package com.fastconv.android.ui.benchmark

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class BenchmarkReferenceTest {

    private val sampleJson = """
        {
          "provenance": {
            "host": "TESTHOST: example CPU",
            "ffmpegVersion": "ffmpeg n9.1 (ffmpeg version n9.1)",
            "source": "STATE.md test fixture",
            "sourceSha": "abc123",
            "measured": "2026-12-09",
            "note": "test note"
          },
          "entries": [
            {
              "workloadId": "png_to_jpeg",
              "ffmpegMedianMs": 845.3,
              "ffmpegTool": "ffmpeg (mjpeg qv=3)",
              "desktopWorkload": "20x 3840x2160 PNG"
            },
            {
              "workloadId": "remux_mp4_to_mkv",
              "ffmpegMedianMs": 85.8,
              "ffmpegTool": "ffmpeg (-c copy)",
              "desktopWorkload": "1080p60 clip, 600 frames, 19.15 MB"
            }
          ]
        }
    """.trimIndent()

    @Test
    fun parseReadsProvenanceAndEntries() {
        val table = BenchmarkReferenceTable.parse(sampleJson)
        assertEquals("TESTHOST: example CPU", table.provenance?.host)
        assertEquals("ffmpeg n9.1 (ffmpeg version n9.1)", table.provenance?.ffmpegVersion)
        assertEquals(2, table.entries.size)
        val jpeg = table.forWorkload("png_to_jpeg")
        assertEquals(845.3, jpeg!!.ffmpegMedianMs, 0.000_1)
        assertEquals("ffmpeg (mjpeg qv=3)", jpeg.ffmpegTool)
        assertEquals(85.8, table.forWorkload("remux_mp4_to_mkv")!!.ffmpegMedianMs, 0.000_1)
        assertNull(table.forWorkload("png_to_gif"))
        assertNull(table.forWorkload(null))
    }

    @Test
    fun ratioIsReferenceOverDeviceAndNullWithoutReference() {
        val entry = BenchmarkReferenceEntry("png_to_jpeg", 845.3, "ffmpeg (mjpeg qv=3)", "20x 4K")
        assertEquals(84.53, referenceRatio(10.0, entry)!!, 0.000_1)
        assertNull(referenceRatio(10.0, null))
        assertNull(referenceRatio(null, entry))
        assertNull(referenceRatio(0.0, entry))
    }

    @Test
    fun duplicateWorkloadsAreRejected() {
        val duplicated = sampleJson.replace("\"remux_mp4_to_mkv\"", "\"png_to_jpeg\"")
        assertRejected(duplicated)
    }

    @Test
    fun malformedAssetsAreRejected() {
        assertRejected("{ not json")
        assertRejected("""{"entries": {}}""")
        assertRejected("""{"entries": [{"workloadId": "x", "ffmpegMedianMs": -1.0, "ffmpegTool": "t", "desktopWorkload": "w"}]}""")
        assertRejected("""{"entries": [{"workloadId": "x", "ffmpegMedianMs": "fast", "ffmpegTool": "t", "desktopWorkload": "w"}]}""")
    }

    @Test
    fun shippedAssetMatchesPinnedReferenceValues() {
        val asset = listOf(
            "src/debug/assets/benchmark_reference.json",
            "app/src/debug/assets/benchmark_reference.json",
            "apps/android/app/src/debug/assets/benchmark_reference.json",
        ).map(::File).firstOrNull { it.isFile }
        assertNotNull("benchmark_reference.json asset not found from ${File("").absolutePath}", asset)
        val table = BenchmarkReferenceTable.parse(asset!!.readText())

        // Exact ffmpeg medians from STATE.md (2026-12-09, SCHWARZBAER2, ffmpeg n9.1).
        val expected = mapOf(
            "png_to_jpeg" to 845.3,
            "png_to_webp" to 12609.1,
            "png_to_avif" to 3533.9,
            "audio_60s_wav_to_flac" to 189.2,
            "audio_60s_wav_to_aac" to 1578.8,
            "audio_60s_wav_to_opus" to 568.9,
            "audio_60s_wav_to_mp3" to 985.9,
            "remux_mp4_to_mkv" to 85.8,
        )
        assertEquals(expected.keys, table.entries.keys)
        expected.forEach { (workloadId, medianMs) ->
            assertEquals(workloadId, medianMs, table.entries.getValue(workloadId).ffmpegMedianMs, 0.000_1)
        }

        val provenance = table.provenance
        assertNotNull(provenance)
        assertTrue(provenance!!.host.contains("SCHWARZBAER2"))
        assertTrue(provenance.host.contains("i7-6700"))
        assertTrue(provenance.ffmpegVersion.contains("n9.1"))
        assertTrue(provenance.sourceSha.startsWith("5ddcf9c"))
        assertEquals("2026-12-09", provenance.measured)

        // Every suite reference resolves in the table, and the rows without
        // a canonical STATE.md row are exactly the documented three.
        BenchmarkSuite.all.forEach { row ->
            if (row.referenceWorkloadId != null) {
                assertNotNull("${row.id} -> ${row.referenceWorkloadId}", table.forWorkload(row.referenceWorkloadId))
            }
        }
        // The three original rows without a canonical reference stay without
        // one; the dispatch-coverage rows added later also carry none (no
        // canonical desktop row exists for them), and every mapped row resolves.
        val noReference = BenchmarkSuite.all.filter { it.referenceWorkloadId == null }.map { it.id }.toSet()
        assertTrue(
            setOf("png_to_gif", "jpeg_to_png", "video_transcode_h264").all { it in noReference },
        )
        assertEquals(
            expected.keys,
            BenchmarkSuite.all.mapNotNull { it.referenceWorkloadId }.toSet(),
        )
    }

    private fun assertRejected(json: String) {
        try {
            BenchmarkReferenceTable.parse(json)
            fail("expected parse rejection for: $json")
        } catch (expected: IllegalArgumentException) {
            // Expected: malformed assets must never degrade silently.
        }
    }
}
