package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import uniffi.fastconv_ffi.FfiAudioFilter
import uniffi.fastconv_ffi.FfiAudioOptions
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiImageOptions
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiMediaInfo
import uniffi.fastconv_ffi.FfiResourceBudget
import uniffi.fastconv_ffi.FfiSpatialFilter
import uniffi.fastconv_ffi.FfiTemporalFilter
import uniffi.fastconv_ffi.FfiVideoOptions

class BenchmarkSuiteRunnerTest {

    /** Deterministic clock: every reading advances by exactly 10 ms. */
    private class StepClock : () -> Long {
        private var nowNanos = 0L

        override fun invoke(): Long {
            val value = nowNanos
            nowNanos += 10_000_000L
            return value
        }
    }

    /** Fake engine that records calls in order and writes a real output file per call. */
    private class StubEngine(
        var failOnFormat: String? = null,
        var cancelOnFormat: String? = null,
    ) : FastconvEngine {
        val calls = mutableListOf<String>()

        private fun record(kind: String, format: String?, target: FfiMediaEndpoint) {
            calls += "$kind:${format ?: "?"}"
            if (format != null && format == cancelOnFormat) {
                throw FastconvFailure.Cancelled
            }
            if (format != null && format == failOnFormat) {
                throw IllegalStateException("stub failure for $format")
            }
            val path = (target as? FfiMediaEndpoint.Path)?.path
                ?: throw IllegalArgumentException("stub engine only accepts path endpoints")
            val file = File(path)
            file.parentFile?.mkdirs()
            file.writeBytes(byteArrayOf(1, 2, 3, 4))
        }

        override fun compiledCapabilities(): FfiCompiledCapabilities = FfiCompiledCapabilities(
            profileName = "stub",
            imageInputs = listOf("png", "jpeg"),
            imageOutputs = listOf("jpeg", "webp", "avif", "gif", "png"),
            audioInputs = listOf("wav"),
            audioOutputs = listOf("flac", "aac", "opus", "mp3", "wav"),
            videoContainers = listOf("mp4", "mkv", "mov"),
            videoDecodeCodecs = listOf("h264", "mjpeg"),
            videoEncodeCodecs = listOf("h264", "mjpeg"),
            animatedOutputs = listOf("gif", "webp"),
            mediacodecCompiled = false,
            mediacodecVideoOutputSupported = false,
            nvencCompiled = false,
        )

        override fun probeHardware(): FfiHardwareInfo = FfiHardwareInfo(
            cpuModel = "stub-cpu",
            architecture = "x86_64",
            backends = emptyList(),
            mediacodecEncodeCodecs = emptyList(),
        )

        override fun defaultResourceBudget(): FfiResourceBudget = budget()

        override fun mobileResourceBudget(totalMemoryBytes: ULong?): FfiResourceBudget = budget()

        override fun deviceResourceBudget(): FfiResourceBudget = budget()

        private fun budget() = FfiResourceBudget(
            maxHeavyImageWorkers = 1uL,
            maxAnimationWorkers = 1uL,
            maxCpuVideoFileWorkers = 1uL,
            maxScratchBytes = 1024uL,
            maxDecodedVideoFramePoolBytes = 1024uL,
            preferPerformanceCores = false,
        )

        override suspend fun probeMedia(endpoint: FfiMediaEndpoint): FfiMediaInfo = FfiMediaInfo(
            kind = "video",
            format = "mp4",
            streams = 1u,
            width = 320u,
            height = 240u,
            videoCodec = "h264",
            audioCodec = null,
        )

        override suspend fun convertImage(
            source: FfiMediaEndpoint,
            target: FfiMediaEndpoint,
            format: String?,
            quality: UByte?,
            lossless: Boolean,
            imageOptions: FfiImageOptions?,
            spatialFilter: FfiSpatialFilter?,
            budget: FfiResourceBudget,
            observer: ConversionObserver?,
        ): String {
            record("image", format, target)
            return "stub"
        }

        override suspend fun convertAudio(
            source: FfiMediaEndpoint,
            target: FfiMediaEndpoint,
            format: String?,
            codec: String?,
            quality: UByte?,
            options: FfiAudioOptions?,
            audioFilter: FfiAudioFilter?,
            budget: FfiResourceBudget,
            observer: ConversionObserver?,
        ): String {
            record("audio", format, target)
            return "stub"
        }

        override suspend fun remuxVideo(
            source: FfiMediaEndpoint,
            target: FfiMediaEndpoint,
            format: String?,
            budget: FfiResourceBudget,
            observer: ConversionObserver?,
        ): String {
            record("remux", format, target)
            return "stub"
        }

        override suspend fun transcodeVideo(
            source: FfiMediaEndpoint,
            target: FfiMediaEndpoint,
            format: String?,
            vcodec: String?,
            acodec: String?,
            quality: UByte?,
            vbitrate: UInt?,
            backendName: String,
            hwdecode: String,
            videoOptions: FfiVideoOptions?,
            spatialFilter: FfiSpatialFilter?,
            temporalFilter: FfiTemporalFilter?,
            audioFilter: FfiAudioFilter?,
            budget: FfiResourceBudget,
            observer: ConversionObserver?,
        ): String {
            // Record the backend too: the FFI rejects "auto" for transcode,
            // and the shared dispatch must pass explicit cpu/cpu.
            calls += "video:$vcodec:$backendName/$hwdecode"
            if (vcodec == failOnFormat) throw IllegalStateException("stub failure for $vcodec")
            val path = (target as? FfiMediaEndpoint.Path)?.path
                ?: throw IllegalArgumentException("stub engine only accepts path endpoints")
            val file = File(path)
            file.parentFile?.mkdirs()
            file.writeBytes(byteArrayOf(1, 2, 3, 4))
            return "stub"
        }

        override suspend fun extractFrames(
            source: FfiMediaEndpoint,
            outputDir: String,
            format: String?,
            quality: UByte?,
            every: UInt?,
            fps: Double?,
            start: ULong,
            end: ULong?,
            spatialFilter: FfiSpatialFilter?,
            budget: FfiResourceBudget,
            observer: ConversionObserver?,
        ): String {
            calls += "frames:$format"
            val dir = File(outputDir)
            dir.mkdirs()
            File(dir, "frame_01.png").writeBytes(byteArrayOf(1, 2, 3, 4))
            return "stub"
        }

        override suspend fun stackImages(
            sources: List<String>,
            target: String,
            fps: Double,
            format: String?,
            vcodec: String?,
            quality: UByte?,
            loopCount: UShort?,
            backendName: String,
            spatialFilter: FfiSpatialFilter?,
            budget: FfiResourceBudget,
            observer: ConversionObserver?,
        ): String {
            calls += "stack:$format"
            val file = File(target)
            file.parentFile?.mkdirs()
            file.writeBytes(byteArrayOf(1, 2, 3, 4))
            return "stub"
        }
    }

    private class RecordingValidator : SuiteRowValidator {
        val validatedRowIds = mutableListOf<String>()

        override suspend fun validate(
            row: SuiteRow,
            output: File,
            workDir: File,
            isCancelled: () -> Boolean,
        ): List<ValidationCheck> {
            validatedRowIds += row.id
            return listOf(ValidationCheck("stub validation", passed = output.isFile || output.isDirectory))
        }
    }

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun tempDir(): File = tempFolder.newFolder()

    private fun inputFile(dir: File, name: String): File =
        File(dir, name).apply { writeBytes(byteArrayOf(9, 9, 9)) }

    private fun allInputs(dir: File): Map<SuiteInput, File> = mapOf(
        SuiteInput.PNG_IMAGE to inputFile(dir, "image.png"),
        SuiteInput.JPEG_IMAGE to inputFile(dir, "image.jpg"),
        SuiteInput.WAV_AUDIO to inputFile(dir, "audio.wav"),
        SuiteInput.VIDEO_CLIP to inputFile(dir, "clip.mp4"),
        SuiteInput.AV_CLIP to inputFile(dir, "av-clip.mp4"),
    )

    private fun allMultiInputs(dir: File): Map<SuiteInput, List<File>> = mapOf(
        SuiteInput.FRAMES to (1..3).map { inputFile(dir, "frame_0$it.png") },
    )

    private fun runner(
        engine: StubEngine,
        validator: RecordingValidator,
        supported: (FastconvPlan) -> Boolean = { true },
    ) = BenchmarkSuiteRunner(
        engine = engine,
        budget = engine.deviceResourceBudget(),
        validator = validator,
        clock = StepClock(),
        supported = supported,
        factoryCapabilities = engine.compiledCapabilities(),
    )

    @Test
    fun runsEveryRowSequentiallyWithMedianOfThree() = runTest {
        val dir = tempDir()
        val engine = StubEngine()
        val validator = RecordingValidator()
        val results = runner(engine, validator).runSuite(
            inputs = allInputs(dir),
            multiInputs = allMultiInputs(dir),
            setupFailures = emptyMap(),
            outputDir = File(dir, "rows"),
            isCancelled = { false },
        )

        assertEquals(BenchmarkSuite.all.map { it.id }, results.map { it.rowId })
        assertTrue(results.all { it.passed })
        assertTrue(results.all { it.samplesMs.size == BenchmarkSuite.REPEATS })
        assertTrue(results.all { it.stats?.medianMs == 10.0 })
        // Sequential execution order, pinned to the catalog formats,
        // including the dispatch rows' engine calls (factory routes
        // speed/bitrate video rows to a CPU h264 transcode, the remux
        // control to a remux, stack rows to stackImages, extraction rows
        // to extractFrames, and video-audio rows to convertAudio).
        val expectedCalls = listOf(
            "image:jpeg", "image:webp", "image:avif", "image:gif", "image:png",
            "audio:flac", "audio:aac", "audio:opus", "audio:mp3",
            "remux:mkv", "video:h264:cpu/cpu",
            "video:h264:cpu/cpu", "video:h264:cpu/cpu", "remux:mkv",
            "audio:mp3", "audio:opus",
            "stack:mp4", "stack:mov",
            "frames:png", "frames:jpeg",
            "audio:aac", "audio:mp3",
            "image:jpeg", "image:jpeg", "image:webp",
            "audio:mp3", "video:h264:cpu/auto", "video:h264:cpu/cpu",
        ).flatMap { call -> List(BenchmarkSuite.REPEATS) { call } }
        assertEquals(expectedCalls, engine.calls)
        assertEquals(BenchmarkSuite.all.map { it.id }, validator.validatedRowIds)
    }

    @Test
    fun failureInOneRowContinuesTheSuite() = runTest {
        val dir = tempDir()
        val engine = StubEngine(failOnFormat = "avif")
        val results = runner(engine, RecordingValidator()).runSuite(
            inputs = allInputs(dir),
            multiInputs = allMultiInputs(dir),
            setupFailures = emptyMap(),
            outputDir = File(dir, "rows"),
            isCancelled = { false },
        )

        assertEquals(BenchmarkSuite.all.size, results.size)
        val failed = results.single { it.rowId == "png_to_avif" }
        assertFalse(failed.passed)
        assertTrue(failed.failure?.contains("avif") == true)
        assertEquals(emptyList<Double>(), failed.samplesMs)
        // Rows after the failure still ran to completion.
        assertTrue(results.filter { it.rowId != "png_to_avif" }.all { it.passed })
        assertEquals("video:h264:cpu/cpu", engine.calls.last())
    }

    @Test
    fun cancellationStopsTheSuiteBetweenRows() = runTest {
        val dir = tempDir()
        val engine = StubEngine()
        val cancelled = AtomicBoolean(false)
        try {
            runner(engine, RecordingValidator()).runSuite(
                inputs = allInputs(dir),
                multiInputs = allMultiInputs(dir),
                setupFailures = emptyMap(),
                outputDir = File(dir, "rows"),
                isCancelled = { cancelled.get() },
                onRowFinished = { cancelled.set(true) },
            )
            fail("expected CancellationException")
        } catch (expected: CancellationException) {
            // Expected: cancellation unwinds instead of becoming a row failure.
        }
        assertEquals(
            List(BenchmarkSuite.REPEATS) { "image:jpeg" },
            engine.calls,
        )
    }

    @Test
    fun nativeCancellationUnwindsInsteadOfRecordingAFailedRow() = runTest {
        val dir = tempDir()
        val engine = StubEngine(cancelOnFormat = "jpeg")
        try {
            runner(engine, RecordingValidator()).runSuite(
                inputs = allInputs(dir),
                multiInputs = allMultiInputs(dir),
                setupFailures = emptyMap(),
                outputDir = File(dir, "rows"),
                isCancelled = { false },
            )
            fail("expected CancellationException")
        } catch (expected: CancellationException) {
            // Expected: a native cancel is a cancellation, never a FAIL row.
        }
        assertEquals(listOf("image:jpeg"), engine.calls)
    }

    @Test
    fun missingInputFailsOnlyDependentRows() = runTest {
        val dir = tempDir()
        val inputs = allInputs(dir) - SuiteInput.JPEG_IMAGE - SuiteInput.VIDEO_CLIP
        val results = runner(StubEngine(), RecordingValidator()).runSuite(
            inputs = inputs,
            multiInputs = allMultiInputs(dir),
            setupFailures = mapOf(
                SuiteInput.JPEG_IMAGE to "jpeg derived fixture failed",
                SuiteInput.VIDEO_CLIP to "clip generation failed",
            ),
            outputDir = File(dir, "rows"),
            isCancelled = { false },
        )

        val failedIds = results.filter { !it.passed }.map { it.rowId }.toSet()
        assertEquals(
            setOf(
                "jpeg_to_png", "video_remux_mp4_to_mkv", "video_transcode_h264",
                "video_speed_2x_transcode", "video_transcode_speed_unity", "video_remux_speed_control",
                "video_extract_frames_png", "video_extract_frames_jpeg",
                "video_transcode_bitrate_400k", "video_transcode_hwdecode_cpu",
            ),
            failedIds,
        )
        assertTrue(
            results.single { it.rowId == "jpeg_to_png" }.failure?.contains("jpeg derived fixture failed") == true,
        )
        assertTrue(results.filter { it.rowId !in failedIds }.all { it.passed })
    }

    @Test
    fun unsupportedPlanFailsItsRowWithoutCallingTheEngine() = runTest {
        val dir = tempDir()
        val engine = StubEngine()
        val results = runner(
            engine = engine,
            validator = RecordingValidator(),
            supported = { plan -> !(plan is FastconvPlan.Image && plan.format == "gif") },
        ).runSuite(
            inputs = allInputs(dir),
            multiInputs = allMultiInputs(dir),
            setupFailures = emptyMap(),
            outputDir = File(dir, "rows"),
            isCancelled = { false },
        )

        val gifRow = results.single { it.rowId == "png_to_gif" }
        assertFalse(gifRow.passed)
        assertTrue(gifRow.failure?.contains("capabilities") == true)
        assertFalse(engine.calls.contains("image:gif"))
        assertTrue(results.filter { it.rowId != "png_to_gif" }.all { it.passed })
    }
}
