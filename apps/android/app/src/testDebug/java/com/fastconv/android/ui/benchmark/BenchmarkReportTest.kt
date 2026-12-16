package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkReportTest {

    private fun sampleInput() = BenchmarkReportInput(
        headerLines = listOf(
            "device   : Test Device (API 34, x86_64)",
            "ffmpeg   : ffmpeg version 6.1.1",
        ),
        fixtureLine = "fixture  : Image - 1 input(s)",
        presetLine = "preset   : image_png_to_webp_lossless",
        fairnessLine = "fairness : both lossless",
        fastconvParams = "convertImage(format=webp, quality=-, lossless=true)",
        ffmpegArgv = listOf("/data/local/tmp/ffmpeg", "-i", "in.png", "-c:v", "libwebp", "out.webp"),
        warmupRuns = 1,
        measuredRuns = 3,
        rows = listOf(
            EngineReportRow(
                engineLabel = "fastconv",
                toolLabel = "profile all-codecs",
                stats = TimingStats.of(listOf(100.0, 110.0, 120.0)),
                outputBytes = 2048,
                validationPassed = true,
            ),
            EngineReportRow(
                engineLabel = "ffmpeg",
                toolLabel = "ffmpeg version 6.1.1",
                stats = TimingStats.of(listOf(200.0, 210.0, 220.0)),
                outputBytes = 4096,
                validationPassed = false,
                failure = "ffmpeg exited with code 1",
                stderrTail = "Unknown encoder 'qoi'",
            ),
        ),
        speedup = 2.0,
        checks = listOf(
            ValidationCheck("fastconv output exists", true, "/tmp/out.webp"),
            ValidationCheck("ffmpeg exit status", false, "ffmpeg exited with code 1"),
        ),
        notes = listOf("timing excludes fixture generation"),
    )

    @Test
    fun reportContainsBothEnginesAndTheSpeedup() {
        val report = BenchmarkReport.format(sampleInput())
        assertTrue(report.contains("fastconv Android debug benchmark"))
        assertTrue(report.contains("fastconv | 110.0 ms"))
        assertTrue(report.contains("ffmpeg"))
        assertTrue(report.contains("2.0x"))
        assertTrue(report.contains("ffmpeg median / fastconv median"))
    }

    @Test
    fun reportKeepsPassFailAndTheStderrTail() {
        val report = BenchmarkReport.format(sampleInput())
        assertTrue(report.contains("[PASS] fastconv output exists"))
        assertTrue(report.contains("[FAIL] ffmpeg exit status"))
        assertTrue(report.contains("Unknown encoder 'qoi'"))
        assertTrue(report.contains("ffmpeg exited with code 1"))
    }

    @Test
    fun reportShowsExactParametersOnBothSides() {
        val report = BenchmarkReport.format(sampleInput())
        assertTrue(report.contains("convertImage(format=webp, quality=-, lossless=true)"))
        assertTrue(report.contains("/data/local/tmp/ffmpeg -i in.png -c:v libwebp out.webp"))
    }

    @Test
    fun fastconvOnlyReportLabelsTheSkippedComparison() {
        val input = sampleInput().copy(
            ffmpegArgv = null,
            speedup = null,
            rows = listOf(
                EngineReportRow(
                    engineLabel = "fastconv",
                    toolLabel = "profile all-codecs",
                    stats = TimingStats.of(listOf(100.0)),
                    outputBytes = 2048,
                    validationPassed = true,
                ),
            ),
            checks = listOf(
                ValidationCheck(
                    "ffmpeg comparison skipped (fastconv-only mode)",
                    passed = true,
                    detail = "no PSNR/exactness cross-checks without an ffmpeg output",
                ),
            ),
        )
        val report = BenchmarkReport.format(input)
        assertTrue(report.contains("ffmpeg       : skipped (fastconv-only mode)"))
        assertTrue(report.contains("speedup      : n/a"))
        assertTrue(report.contains("[PASS] ffmpeg comparison skipped (fastconv-only mode)"))
    }

    @Test
    fun missingStatsRenderAsNaInsteadOfCrashing() {
        val input = sampleInput().copy(
            rows = listOf(
                EngineReportRow("fastconv", "profile", stats = null, outputBytes = null, validationPassed = null),
            ),
            speedup = null,
        )
        val report = BenchmarkReport.format(input)
        assertTrue(report.contains("n/a"))
        assertTrue(report.contains("speedup      : n/a"))
    }
}
