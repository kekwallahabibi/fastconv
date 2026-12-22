package com.fastconv.android.ui.benchmark

import java.io.ByteArrayOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkSuiteTest {

    @Test
    fun speed2xRowPinsSeparateFfmpegSideDurationExpectation() {
        // Measured on device (bundled ffmpeg 9.1) and reproduced with
        // desktop ffmpeg 6.1.1: setpts=PTS/2 timestamps are requantized by
        // ffmpeg's CFR vsync onto the fixture's 2 fps grid, so the ffmpeg
        // output container stays 1500 ms (ffprobe format duration) while
        // the fastconv side must still halve to 750 ms.
        val row = BenchmarkSuite.byId("video_speed_2x_transcode")!!
        assertEquals(750L, row.expectedDurationMs)
        assertEquals(1500L, row.ffmpegExpectedDurationMs)
        // Every other row keeps one shared expectation for both sides.
        assertTrue(
            BenchmarkSuite.all
                .filter { it.id != "video_speed_2x_transcode" }
                .all { it.ffmpegExpectedDurationMs == null },
        )
    }

    @Test
    fun perSideDurationExpectationAndProbeFailureArePinned() {
        val speedRow = BenchmarkSuite.byId("video_speed_2x_transcode")!!
        assertEquals(750L, expectedDurationFor(speedRow, ffmpegSide = false))
        assertEquals(1500L, expectedDurationFor(speedRow, ffmpegSide = true))
        val sharedRow = BenchmarkSuite.all.first { it.ffmpegExpectedDurationMs == null }
        assertEquals(
            expectedDurationFor(sharedRow, ffmpegSide = false),
            expectedDurationFor(sharedRow, ffmpegSide = true),
        )

        // A failed probe is a FAILED check, never a silently omitted one.
        val failed = durationChecks(
            ProbedMedia(label = "ffprobe", failure = "ffprobe exited with code 1: boom"),
            1500L,
        )
        assertEquals(1, failed.size)
        assertFalse(failed.single().passed)
        assertEquals("duration (ffprobe)", failed.single().label)

        // No duration and no failure (unreadable container) adds no check.
        assertTrue(durationChecks(ProbedMedia(label = "MediaMetadataRetriever"), 1500L).isEmpty())

        // Out-of-tolerance durations fail; in-tolerance ones pass.
        assertFalse(durationChecks(ProbedMedia(label = "ffprobe", durationMs = 5000L), 1500L).single().passed)
        assertTrue(durationChecks(ProbedMedia(label = "ffprobe", durationMs = 1520L), 1500L).single().passed)
    }

    @Test
    fun catalogCoversRequiredWorkloadClassesInOrder() {
        val rows = BenchmarkSuite.all
        assertEquals(28, rows.size)
        assertEquals(rows.size, rows.map { it.id }.toSet().size)
        assertEquals(3, BenchmarkSuite.REPEATS)

        // The original F47 direct rows stay first, in their original order.
        val directRows = rows.filter { it.factoryOptions == null && !it.stackVideo && !it.extractFrames }
        assertEquals(
            listOf(
                "png_to_jpeg", "png_to_webp", "png_to_avif", "png_to_gif", "jpeg_to_png",
                "wav_to_flac", "wav_to_aac", "wav_to_opus", "wav_to_mp3",
                "video_remux_mp4_to_mkv", "video_transcode_h264",
            ),
            directRows.map { it.id },
        )
        assertEquals(directRows.map { it.id }, rows.take(directRows.size).map { it.id })

        val imageRows = directRows.filter { it.input == SuiteInput.PNG_IMAGE || it.input == SuiteInput.JPEG_IMAGE }
        assertEquals(
            listOf("jpeg", "webp", "avif", "gif", "png"),
            imageRows.map { (it.plan as FastconvPlan.Image).format },
        )
        assertEquals(SuiteInput.JPEG_IMAGE, rows.single { it.id == "jpeg_to_png" }.input)

        val audioRows = directRows.filter { it.input == SuiteInput.WAV_AUDIO }
        assertEquals(
            listOf("flac", "aac", "opus", "mp3"),
            audioRows.map { (it.plan as FastconvPlan.Audio).format },
        )

        val videoRows = directRows.filter { it.input == SuiteInput.VIDEO_CLIP }
        assertEquals(listOf("video_remux_mp4_to_mkv", "video_transcode_h264"), videoRows.map { it.id })
        assertTrue(videoRows[0].plan is FastconvPlan.Remux)
        assertTrue(videoRows[1].plan is FastconvPlan.Video)

        // Dispatch coverage rows (B-G) follow: speed/fx through the factory,
        // stack-to-video, video-to-frames, video-to-audio, encoding variants.
        val dispatchIds = rows.drop(directRows.size).map { it.id }
        assertEquals(
            listOf(
                "video_speed_2x_transcode", "video_transcode_speed_unity", "video_remux_speed_control",
                "audio_speed_2x_mp3", "audio_speed_half_opus",
                "stack_frames_to_mp4", "stack_frames_to_mov",
                "video_extract_frames_png", "video_extract_frames_jpeg",
                "video_extract_audio_aac", "video_extract_audio_mp3",
                "png_to_jpeg_quality_30", "png_to_jpeg_quality_95", "png_to_webp_lossless",
                "wav_to_mp3_bitrate_64k", "video_transcode_bitrate_400k", "video_transcode_hwdecode_cpu",
            ),
            dispatchIds,
        )
        assertTrue(rows.filter { it.stackVideo }.all { it.plan is FastconvPlan.Stack })
        assertEquals(2, rows.count { it.stackVideo })
        assertEquals(2, rows.count { it.extractFrames })
        assertEquals(2, rows.count { it.input == SuiteInput.AV_CLIP })
        // The crash repro class is present: speed 2x through the factory.
        val speedRow = rows.single { it.id == "video_speed_2x_transcode" }
        assertEquals("2", speedRow.factoryOptions?.fx?.temporalSpeed)
        assertTrue(speedRow.factoryOptions!!.wantsVideoTranscode)
    }

    @Test
    fun resultPassRequiresThreeSamplesNoFailureAndAllChecksGreen() {
        val green = listOf(ValidationCheck("output exists", passed = true))
        assertTrue(SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0, 3.0), checks = green).passed)
        assertFalse(
            "two samples must not pass a median-of-3 row",
            SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0), checks = green).passed,
        )
        assertFalse(
            SuiteRowResult(
                "png_to_jpeg",
                listOf(1.0, 2.0, 3.0),
                checks = listOf(ValidationCheck("output exists", passed = false)),
            ).passed,
        )
        assertFalse(
            "never-validated rows must not pass",
            SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0, 3.0), checks = emptyList()).passed,
        )
        assertFalse(
            SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0, 3.0), checks = green, failure = "boom").passed,
        )
        // A ratio is only meaningful for a complete median-of-3 sample set.
        val entry = BenchmarkReferenceEntry("png_to_jpeg", 100.0, "ffmpeg", "desktop")
        assertNull(SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0), checks = green).ratioAgainst(entry))
        assertNull("incomplete repeat sets expose no median", SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0), checks = green).stats)
        assertNull(
            "a failed validation check withholds the median",
            SuiteRowResult(
                "png_to_jpeg",
                listOf(1.0, 2.0, 3.0),
                checks = listOf(ValidationCheck("decode-back", passed = false, detail = "bad pixels")),
            ).stats,
        )
        assertNotNull(SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0, 3.0), checks = green).stats)
        assertEquals(
            50.0,
            SuiteRowResult("png_to_jpeg", listOf(1.0, 2.0, 3.0), checks = green).ratioAgainst(entry)!!,
            0.000_1,
        )
    }

    @Test
    fun textReportShowsReferenceRatioAndNoReferenceHonestly() {
        val references = BenchmarkReferenceTable(
            provenance = BenchmarkReferenceProvenance(
                host = "SCHWARZBAER2 test",
                ffmpegVersion = "ffmpeg n9.1",
                source = "STATE.md test",
                sourceSha = "5ddcf9c",
                measured = "2026-12-09",
                note = "desktop workload note",
            ),
            entries = mapOf(
                "png_to_jpeg" to BenchmarkReferenceEntry(
                    workloadId = "png_to_jpeg",
                    ffmpegMedianMs = 845.3,
                    ffmpegTool = "ffmpeg (mjpeg qv=3)",
                    desktopWorkload = "20x 3840x2160 PNG",
                ),
            ),
        )
        val results = listOf(
            SuiteRowResult(
                rowId = "png_to_jpeg",
                samplesMs = listOf(10.0, 10.0, 10.0),
                outputBytes = 1234,
                checks = listOf(ValidationCheck("output exists", passed = true)),
            ),
            SuiteRowResult(
                rowId = "png_to_gif",
                samplesMs = listOf(5.0, 5.0, 5.0),
                outputBytes = 99,
                checks = listOf(ValidationCheck("output exists", passed = true)),
            ),
        )
        val text = BenchmarkSuiteReport.formatText(
            headerLines = listOf("device   : test device"),
            results = results,
            references = references,
            summaryLine = "summary      : 2 passed, 0 failed of 2 rows",
        )
        assertTrue(text.contains("SCHWARZBAER2 test"))
        assertTrue(text.contains("845.3 ms (20x 3840x2160 PNG)"))
        assertTrue(text.contains("84.53x"))
        assertTrue(text.contains("no reference"))
        assertTrue(text.contains("png_to_gif: PASS"))
        assertTrue(text.contains("summary      : 2 passed, 0 failed of 2 rows"))
    }

    @Test
    fun jsonReportRoundTripsThroughTheParser() {
        val references = BenchmarkReferenceTable(
            provenance = null,
            entries = mapOf(
                "png_to_jpeg" to BenchmarkReferenceEntry("png_to_jpeg", 845.3, "ffmpeg (mjpeg qv=3)", "20x 4K"),
            ),
        )
        val results = listOf(
            SuiteRowResult(
                rowId = "png_to_jpeg",
                samplesMs = listOf(10.0, 12.0, 11.0),
                outputBytes = 42,
                checks = listOf(ValidationCheck("output exists", passed = true, detail = "ok")),
            ),
            SuiteRowResult(
                rowId = "video_transcode_h264",
                samplesMs = emptyList(),
                checks = listOf(ValidationCheck("input fixture available", passed = false, detail = "missing")),
                failure = "missing",
            ),
        )
        val json = BenchmarkSuiteReport.formatJson(listOf("device   : test \"quoted\""), results, references)
        val root = BenchmarkJson.parse(json) as Map<*, *>
        assertEquals("fastconv-android-suite-benchmark", root["kind"])
        assertNull(root["provenance"])
        val rows = root["rows"] as List<*>
        assertEquals(2, rows.size)
        val first = rows[0] as Map<*, *>
        assertEquals("png_to_jpeg", first["id"])
        assertEquals(true, first["passed"])
        assertEquals(11.0, first["medianMs"] as Double, 0.000_1)
        assertEquals(42.0, (first["outputBytes"] as Number).toDouble(), 0.000_1)
        val reference = first["reference"] as Map<*, *>
        assertEquals(845.3, reference["ffmpegMedianMs"] as Double, 0.000_1)
        val second = rows[1] as Map<*, *>
        assertEquals(false, second["passed"])
        assertNull(second["reference"])
        assertNull(second["medianMs"])
        assertEquals("missing", second["failure"])
    }

    @Test
    fun wavHeaderParserReadsIndependentLiteralHeader() {
        // Hand-built WAV: RIFF/WAVE + odd-sized JUNK chunk (padding byte) +
        // fmt (PCM, mono, 8000 Hz, 16-bit) + data header (16000 bytes = 1 s).
        // The data payload itself is omitted: the parser must derive the
        // duration from the chunk header alone.
        val bytes = buildWavPrefix()
        val info = parseWavHeader(bytes)
        assertNotNull(info)
        info!!
        assertEquals(1, info.channels)
        assertEquals(8000, info.sampleRate)
        assertEquals(16, info.bitsPerSample)
        assertEquals(16000L, info.dataBytes)
        assertEquals(1000L, info.durationMs)
    }

    @Test
    fun wavHeaderParserRejectsNonWavAndMissingData() {
        assertNull(parseWavHeader("not a wav file at all".toByteArray(Charsets.US_ASCII)))
        assertNull(parseWavHeader(ByteArray(0)))
        val noData = buildWavPrefix().copyOfRange(0, 12 + 8 + 5 + 1 + 8 + 16)
        assertNull(parseWavHeader(noData))
    }

    @Test
    fun outputHeaderMatchesPerFormatMagic() {
        fun ascii(text: String) = text.toByteArray(Charsets.US_ASCII)
        assertTrue(outputHeaderMatches("jpg", byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())))
        assertFalse(outputHeaderMatches("jpg", ascii("PNG....")))
        assertTrue(outputHeaderMatches("png", byteArrayOf(0x89.toByte()) + ascii("PNG\r\n")))
        assertTrue(outputHeaderMatches("webp", ascii("RIFF") + ByteArray(4) + ascii("WEBP")))
        assertTrue(outputHeaderMatches("gif", ascii("GIF89a")))
        assertTrue(outputHeaderMatches("avif", ByteArray(4) + ascii("ftyp") + ascii("avif")))
        assertTrue(outputHeaderMatches("flac", ascii("fLaC")))
        assertTrue(outputHeaderMatches("mp3", ascii("ID3")))
        assertTrue(outputHeaderMatches("mp3", byteArrayOf(0xFF.toByte(), 0xFB.toByte())))
        assertTrue(outputHeaderMatches("aac", byteArrayOf(0xFF.toByte(), 0xF1.toByte())))
        assertTrue(outputHeaderMatches("opus", ascii("OggS")))
        assertTrue(outputHeaderMatches("wav", ascii("RIFF") + ByteArray(4) + ascii("WAVE")))
        assertTrue(
            outputHeaderMatches(
                "mkv",
                byteArrayOf(0x1A, 0x45, 0xDF.toByte(), 0xA3.toByte()),
            ),
        )
        assertTrue(outputHeaderMatches("mp4", ByteArray(4) + ascii("ftyp") + ascii("isom")))
        assertFalse(outputHeaderMatches("mp4", ByteArray(16)))
        assertFalse(outputHeaderMatches("webp", ascii("RIFF") + ByteArray(4) + ascii("AVI ")))
        assertFalse(outputHeaderMatches("unknown", ascii("RIFF")))
        assertFalse(outputHeaderMatches("png", ByteArray(0)))
    }

    @Test
    fun capabilityPredicateGatesOnlyKnownMissingFormats() {
        val jpeg = FastconvPlan.Image(format = "jpeg", quality = 80u)
        val webp = FastconvPlan.Image(format = "webp", quality = 80u)
        // Empty capability lists mean "unknown": never gate.
        assertTrue(suitePlanSupported(jpeg, emptySet(), emptySet(), emptySet(), emptySet()))
        assertTrue(suitePlanSupported(webp, setOf("jpeg", "png"), emptySet(), emptySet(), emptySet()) == false)
        assertTrue(suitePlanSupported(jpeg, setOf("JPEG"), emptySet(), emptySet(), emptySet()))

        val remux = FastconvPlan.Remux(format = "mkv")
        assertTrue(suitePlanSupported(remux, emptySet(), emptySet(), setOf("mp4"), emptySet()) == false)
        assertTrue(suitePlanSupported(remux, emptySet(), emptySet(), setOf("mkv"), emptySet()))

        val video = FastconvPlan.Video(format = "mp4", vcodec = "h264", acodec = null, quality = 80u)
        assertTrue(
            suitePlanSupported(video, emptySet(), emptySet(), setOf("mp4"), setOf("hevc")) == false,
        )
        assertTrue(suitePlanSupported(video, emptySet(), emptySet(), setOf("mp4"), setOf("h264")))

        val mp3 = FastconvPlan.Audio(format = "mp3", bitrateKbps = 192u)
        assertTrue(suitePlanSupported(mp3, emptySet(), setOf("wav"), emptySet(), emptySet()) == false)
    }

    /** Independent WAV builder: writes the literal chunk layout by hand. */
    private fun buildWavPrefix(): ByteArray {
        val out = ByteArrayOutputStream()
        fun writeAscii(text: String) = out.write(text.toByteArray(Charsets.US_ASCII))
        fun writeU16Le(value: Int) {
            out.write(value and 0xFF)
            out.write((value shr 8) and 0xFF)
        }
        fun writeU32Le(value: Int) {
            out.write(value and 0xFF)
            out.write((value shr 8) and 0xFF)
            out.write((value shr 16) and 0xFF)
            out.write((value shr 24) and 0xFF)
        }
        writeAscii("RIFF")
        writeU32Le(36 + 16000)
        writeAscii("WAVE")
        // Odd-sized JUNK chunk: 5 payload bytes + 1 padding byte.
        writeAscii("JUNK")
        writeU32Le(5)
        writeAscii("12345")
        out.write(0)
        // fmt chunk: PCM, 1 channel, 8000 Hz, byteRate 16000, blockAlign 2, 16 bit.
        writeAscii("fmt ")
        writeU32Le(16)
        writeU16Le(1)
        writeU16Le(1)
        writeU32Le(8000)
        writeU32Le(16000)
        writeU16Le(2)
        writeU16Le(16)
        // data chunk header only (16000 bytes of mono 16-bit audio).
        writeAscii("data")
        writeU32Le(16000)
        return out.toByteArray()
    }
}
