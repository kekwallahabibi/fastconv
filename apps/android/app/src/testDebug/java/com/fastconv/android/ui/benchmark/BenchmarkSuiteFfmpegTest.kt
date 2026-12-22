package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.ConversionRequest
import com.fastconv.android.FastconvEngine
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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

class BenchmarkSuiteFfmpegTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    /** Deterministic clock: +10 ms per reading, so every timed call is 10 ms. */
    private class StepClock : () -> Long {
        private var now = 0L
        override fun invoke(): Long {
            val value = now
            now += 10_000_000L
            return value
        }
    }

    /** Shared event log proving persist-before-row and fastconv-before-ffmpeg ordering. */
    private class Events {
        val list = mutableListOf<String>()
        fun add(event: String) {
            list += event
        }
    }

    /** Minimal engine recording into [events] and writing output files. */
    private class RecordingEngine(private val events: Events) : FastconvEngine {
        override fun compiledCapabilities(): FfiCompiledCapabilities = capabilities()

        override fun probeHardware(): FfiHardwareInfo = FfiHardwareInfo(
            cpuModel = "stub", architecture = "x86_64", backends = emptyList(), mediacodecEncodeCodecs = emptyList(),
        )

        override fun defaultResourceBudget(): FfiResourceBudget = budget()
        override fun mobileResourceBudget(totalMemoryBytes: ULong?): FfiResourceBudget = budget()
        override fun deviceResourceBudget(): FfiResourceBudget = budget()

        private fun budget() = FfiResourceBudget(
            maxHeavyImageWorkers = 1uL, maxAnimationWorkers = 1uL, maxCpuVideoFileWorkers = 1uL,
            maxScratchBytes = 1024uL, maxDecodedVideoFramePoolBytes = 1024uL, preferPerformanceCores = false,
        )

        override suspend fun probeMedia(endpoint: FfiMediaEndpoint): FfiMediaInfo = FfiMediaInfo(
            kind = "video", format = "mp4", streams = 1u, width = 320u, height = 240u,
            videoCodec = "h264", audioCodec = null,
        )

        private fun write(target: FfiMediaEndpoint) {
            val file = File((target as FfiMediaEndpoint.Path).path)
            file.parentFile?.mkdirs()
            file.writeBytes(byteArrayOf(1, 2, 3, 4))
        }

        override suspend fun convertImage(
            source: FfiMediaEndpoint, target: FfiMediaEndpoint, format: String?, quality: UByte?,
            lossless: Boolean, imageOptions: FfiImageOptions?, spatialFilter: FfiSpatialFilter?,
            budget: FfiResourceBudget, observer: ConversionObserver?,
        ): String {
            events.add("fastconv:image:$format")
            write(target)
            return "stub"
        }

        override suspend fun convertAudio(
            source: FfiMediaEndpoint, target: FfiMediaEndpoint, format: String?, codec: String?,
            quality: UByte?, options: FfiAudioOptions?, audioFilter: FfiAudioFilter?,
            budget: FfiResourceBudget, observer: ConversionObserver?,
        ): String {
            events.add("fastconv:audio:$format")
            write(target)
            return "stub"
        }

        override suspend fun remuxVideo(
            source: FfiMediaEndpoint, target: FfiMediaEndpoint, format: String?,
            budget: FfiResourceBudget, observer: ConversionObserver?,
        ): String {
            events.add("fastconv:remux:$format")
            write(target)
            return "stub"
        }

        override suspend fun transcodeVideo(
            source: FfiMediaEndpoint, target: FfiMediaEndpoint, format: String?, vcodec: String?,
            acodec: String?, quality: UByte?, vbitrate: UInt?, backendName: String, hwdecode: String,
            videoOptions: FfiVideoOptions?, spatialFilter: FfiSpatialFilter?, temporalFilter: FfiTemporalFilter?,
            audioFilter: FfiAudioFilter?, budget: FfiResourceBudget, observer: ConversionObserver?,
        ): String {
            events.add("fastconv:video:$vcodec:$backendName/$hwdecode:${temporalFilter?.speed}")
            write(target)
            return "stub"
        }

        override suspend fun extractFrames(
            source: FfiMediaEndpoint, outputDir: String, format: String?, quality: UByte?, every: UInt?,
            fps: Double?, start: ULong, end: ULong?, spatialFilter: FfiSpatialFilter?,
            budget: FfiResourceBudget, observer: ConversionObserver?,
        ): String {
            events.add("fastconv:frames:$format")
            val dir = File(outputDir)
            dir.mkdirs()
            File(dir, "frame_01.${format ?: "png"}").writeBytes(byteArrayOf(1, 2, 3, 4))
            return "stub"
        }

        override suspend fun stackImages(
            sources: List<String>, target: String, fps: Double, format: String?, vcodec: String?,
            quality: UByte?, loopCount: UShort?, backendName: String, spatialFilter: FfiSpatialFilter?,
            budget: FfiResourceBudget, observer: ConversionObserver?,
        ): String {
            events.add("fastconv:stack:$format")
            val file = File(target)
            file.parentFile?.mkdirs()
            file.writeBytes(byteArrayOf(1, 2, 3, 4))
            return "stub"
        }
    }

    companion object {
        fun capabilities() = FfiCompiledCapabilities(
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
    }

    /** Scripted fake ffmpeg executor: writes the output file on success. */
    private class FakeExecutor(
        private val events: Events,
        var handler: (args: List<String>, outputPath: String) -> FfmpegResult = { _, _ ->
            FfmpegResult(exitCode = 0, output = "", timedOut = false)
        },
    ) : SuiteFfmpegExecutor {
        val calls = mutableListOf<List<String>>()
        var destroyed = false

        override suspend fun run(binaryPath: String, args: List<String>, timeoutMs: Long): FfmpegResult {
            calls += args
            events.add("ffmpeg:${args.lastOrNull()?.substringAfterLast('.')}")
            // Output is the last argv token except for frame-pattern runs.
            val outputPath = args.last()
            if (!outputPath.contains("%02d")) {
                val file = File(outputPath)
                file.parentFile?.mkdirs()
                file.writeBytes(byteArrayOf(9, 9, 9, 9))
            } else {
                val dir = File(outputPath).parentFile
                dir?.mkdirs()
                File(dir, "frame_01.png").writeBytes(byteArrayOf(9))
            }
            return handler(args, outputPath)
        }
    }

    private fun validator() = SuiteRowValidator { _, output, _, _ ->
        listOf(ValidationCheck("stub validation", passed = output.isFile || output.isDirectory))
    }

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

    private fun allMulti(dir: File): Map<SuiteInput, List<File>> = mapOf(
        SuiteInput.FRAMES to (1..3).map { inputFile(dir, "frame_0$it.png") },
    )

    private fun runner(
        events: Events,
        source: SuiteSource,
        executor: SuiteFfmpegExecutor?,
        binaryPath: String? = "/data/local/tmp/ffmpeg",
        identity: FfmpegBinaryIdentity? = null,
        unavailableReason: String? = null,
        onRowStartPersist: suspend (SuiteRow, Int, Int) -> Unit = { _, _, _ -> },
    ): BenchmarkSuiteRunner {
        val engine = RecordingEngine(events)
        return BenchmarkSuiteRunner(
            engine = engine,
            budget = engine.deviceResourceBudget(),
            validator = validator(),
            clock = StepClock(),
            source = source,
            ffmpegBinaryPath = binaryPath,
            ffmpegVersionLine = "ffmpeg version 6.1.1",
            ffmpegUnavailableReason = unavailableReason,
            ffmpegExecutor = executor,
            ffmpegIdentity = identity,
            factoryCapabilities = capabilities(),
            onRowStartPersist = onRowStartPersist,
        )
    }

    private suspend fun BenchmarkSuiteRunner.runAll(dir: File, events: Events): List<SuiteRowResult> =
        runSuite(
            inputs = allInputs(dir),
            multiInputs = allMulti(dir),
            setupFailures = emptyMap(),
            outputDir = File(dir, "rows"),
            isCancelled = { false },
        )

    @Test
    fun bothModeRunsFastconvThenFfmpegPerRowAndPersistsRowStartFirst() = runTest {
        val dir = tempDir()
        val events = Events()
        val executor = FakeExecutor(events)
        val results = runner(
            events,
            SuiteSource.BOTH,
            executor,
            onRowStartPersist = { row, _, _ -> events.add("persist:${row.id}") },
        ).runAll(dir, events)

        assertTrue(results.all { it.passed })
        assertTrue(results.all { it.ffmpegSamplesMs.size == BenchmarkSuite.REPEATS })
        assertTrue(results.all { it.liveSpeedup != null })
        // Row-start persistence precedes the row's first engine call, and
        // each row's fastconv repeats precede its ffmpeg repeats.
        val persistEvents = events.list.filter { it.startsWith("persist:") }
        assertEquals(BenchmarkSuite.all.map { "persist:${it.id}" }, persistEvents)
        BenchmarkSuite.all.forEach { row ->
            val persistIndex = events.list.indexOf("persist:${row.id}")
            val rowEngineIndices = events.list.indices.filter { index ->
                index > persistIndex &&
                    events.list[index].contains(row.outputExtension, ignoreCase = true)
            }
            assertTrue("persist before engine for ${row.id}", persistIndex >= 0)
            assertTrue(rowEngineIndices.isNotEmpty())
        }
        val firstRowFastconv = events.list.indexOf("fastconv:image:jpeg")
        val firstRowFfmpeg = events.list.indexOfFirst { it.startsWith("ffmpeg:") }
        assertTrue(firstRowFastconv in 0 until firstRowFfmpeg)
        assertEquals(BenchmarkSuite.all.size * BenchmarkSuite.REPEATS, executor.calls.size)
    }

    @Test
    fun ffmpegSideValidationRoutesThroughValidateFfmpeg() = runTest {
        val dir = tempDir()
        val events = Events()
        val routingValidator = object : SuiteRowValidator {
            override suspend fun validate(
                row: SuiteRow,
                output: File,
                workDir: File,
                isCancelled: () -> Boolean,
            ): List<ValidationCheck> =
                listOf(ValidationCheck("fastconv-side validation", passed = true))

            override suspend fun validateFfmpeg(
                row: SuiteRow,
                output: File,
                workDir: File,
                isCancelled: () -> Boolean,
            ): List<ValidationCheck> =
                listOf(ValidationCheck("ffmpeg-side validation", passed = true))
        }
        val engine = RecordingEngine(events)
        val suiteRunner = BenchmarkSuiteRunner(
            engine = engine,
            budget = engine.deviceResourceBudget(),
            validator = routingValidator,
            clock = StepClock(),
            source = SuiteSource.BOTH,
            ffmpegBinaryPath = "/data/local/tmp/ffmpeg",
            ffmpegVersionLine = "ffmpeg version 6.1.1",
            ffmpegExecutor = FakeExecutor(events),
            factoryCapabilities = capabilities(),
        )
        val results = suiteRunner.runAll(dir, events)
        assertTrue(results.all { it.passed })
        assertTrue(results.all { it.checks.any { check -> check.label == "fastconv-side validation" } })
        assertTrue(results.all { it.ffmpegChecks.any { check -> check.label == "ffmpeg-side validation" } })
    }

    @Test
    fun ffmpegTimeoutFailsOnlyTheFfmpegSideAndSuiteContinues() = runTest {
        val dir = tempDir()
        val events = Events()
        val executor = FakeExecutor(events) { args, _ ->
            if (args.any { it.contains("libsvtav1") }) {
                FfmpegResult(exitCode = -1, output = "slow", timedOut = true)
            } else {
                FfmpegResult(exitCode = 0, output = "", timedOut = false)
            }
        }
        val results = runner(events, SuiteSource.BOTH, executor).runAll(dir, events)
        val avif = results.single { it.rowId == "png_to_avif" }
        assertFalse(avif.passed)
        assertTrue(avif.ffmpegFailure?.contains("timed out") == true)
        assertTrue(avif.samplesMs.size == BenchmarkSuite.REPEATS)
        assertTrue(results.filter { it.rowId != "png_to_avif" }.all { it.passed })
    }

    @Test
    fun missingBinaryShowsConcreteErrorNeverFakePass() = runTest {
        val dir = tempDir()
        val events = Events()
        val results = runner(
            events,
            SuiteSource.BOTH,
            executor = null,
            binaryPath = null,
            unavailableReason = "no usable ffmpeg binary: /data/local/tmp/ffmpeg [TMP]: no file at this path",
        ).runAll(dir, events)
        assertTrue(results.all { !it.passed })
        assertTrue(results.all { it.ffmpegFailure?.contains("no file at this path") == true })
        assertTrue(results.all { it.samplesMs.size == BenchmarkSuite.REPEATS })
        assertTrue(results.all { it.ffmpegSamplesMs.isEmpty() })
        assertTrue(results.all { it.liveSpeedup == null })
    }

    @Test
    fun execFailureAndWrongArchSurfaceAsConcreteFfmpegFailures() = runTest {
        val dir = tempDir()
        val events = Events()
        val executor = FakeExecutor(events) { _, _ ->
            throw BenchmarkToolException("could not start /data/local/tmp/ffmpeg: exec format error (wrong ABI)")
        }
        val results = runner(events, SuiteSource.BOTH, executor).runAll(dir, events)
        assertTrue(results.all { it.ffmpegFailure?.contains("exec format error") == true })
        assertTrue(results.all { !it.passed })
    }

    @Test
    fun ffmpegOnlyModeSkipsFastconvButStillValidates() = runTest {
        val dir = tempDir()
        val events = Events()
        val executor = FakeExecutor(events)
        val results = runner(events, SuiteSource.FFMPEG_ONLY, executor).runAll(dir, events)
        assertTrue(events.list.none { it.startsWith("fastconv:") })
        assertTrue(results.all { it.passed })
        assertTrue(results.all { it.samplesMs.isEmpty() })
        assertTrue(results.all { it.ffmpegSamplesMs.size == BenchmarkSuite.REPEATS })
    }

    @Test
    fun fastconvOnlyModeNeverCallsExecutor() = runTest {
        val dir = tempDir()
        val events = Events()
        val executor = FakeExecutor(events)
        val results = runner(events, SuiteSource.FASTCONV_ONLY, executor).runAll(dir, events)
        assertTrue(executor.calls.isEmpty())
        assertTrue(results.all { it.passed })
        assertTrue(results.all { it.ffmpegArgv.isEmpty() })
    }

    @Test
    @OptIn(kotlinx.coroutines.ExperimentalCoroutinesApi::class)
    fun cancellationDestroysRunningFfmpegChildImpl() = runTest {
        val events = Events()
        val childDestroyed = mutableListOf<Boolean>()
        val executor = SuiteFfmpegExecutor { _, _, _ ->
            try {
                delay(Long.MAX_VALUE)
                FfmpegResult(0, "", false)
            } catch (cancelled: CancellationException) {
                childDestroyed += true
                throw cancelled
            }
        }
        val dir = tempDir()
        val job = async {
            runner(events, SuiteSource.BOTH, executor).runAll(dir, events)
        }
        advanceUntilIdle()
        job.cancel()
        advanceUntilIdle()
        assertTrue(childDestroyed.isNotEmpty())
    }

    @Test
    fun factoryDispatchCoversCrashReproAndControls() {
        val dir = tempDir()
        val input = inputFile(dir, "clip.mp4")
        val output = File(dir, "out.mp4")
        val caps = capabilities()

        val speedRow = BenchmarkSuite.byId("video_speed_2x_transcode")!!
        val speedRequest = buildSuiteFactoryRequest(speedRow, input, output, caps)
        assertTrue(speedRequest is ConversionRequest.TranscodeVideo)
        val transcode = speedRequest as ConversionRequest.TranscodeVideo
        assertEquals(2.0, transcode.temporalFilter?.speed)
        assertEquals("cpu", transcode.hwdecode)

        val unityRow = BenchmarkSuite.byId("video_transcode_speed_unity")!!
        val unity = buildSuiteFactoryRequest(unityRow, input, output, caps)
        assertTrue(unity is ConversionRequest.TranscodeVideo)

        val controlRow = BenchmarkSuite.byId("video_remux_speed_control")!!
        val control = buildSuiteFactoryRequest(
            controlRow, input, File(dir, "out.mkv"), caps,
        )
        assertTrue(control is ConversionRequest.RemuxVideo)

        val audioRow = BenchmarkSuite.byId("video_extract_audio_aac")!!
        val audio = buildSuiteFactoryRequest(audioRow, input, File(dir, "out.aac"), caps)
        assertTrue(audio is ConversionRequest.ConvertAudio)
    }

    @Test
    fun stackAndExtractRequestShapesMatchWorkspaces() {
        val dir = tempDir()
        val frames = (1..3).map { inputFile(dir, "frame_0$it.png") }
        val stackRow = BenchmarkSuite.byId("stack_frames_to_mp4")!!
        val stack = buildSuiteStackRequest(stackRow, frames, File(dir, "out.mp4"))
        assertEquals(3, stack.sources.size)
        assertEquals("mp4", stack.format)
        assertEquals("h264", stack.vcodec)
        assertEquals("cpu", stack.backendName)

        val extractRow = BenchmarkSuite.byId("video_extract_frames_png")!!
        val extract = buildSuiteExtractRequest(extractRow, inputFile(dir, "clip.mp4"), File(dir, "frames"))
        assertEquals("png", extract.format)
        assertNull(extract.quality)
        assertEquals(0uL, extract.start)
        assertNull(extract.end)
    }

    @Test
    fun ffmpegArgsAreArgvArraysForSpeedStackAndExtract() {
        val dir = tempDir()
        val framesDir = File(dir, "frames").apply { mkdirs() }
        val frames = (1..3).map { File(framesDir, "frame_0$it.png") }
        val perRun = File(dir, "run").apply { mkdirs() }

        val stackArgs = suiteFfmpegArgs(
            BenchmarkSuite.byId("stack_frames_to_mp4")!!, frames, perRun, File(perRun, "out.mp4"),
        )
        assertTrue(stackArgs.contains("-framerate"))
        assertTrue(stackArgs.any { it.endsWith("frame_%02d.png") })
        assertFalse(stackArgs.any { it.contains(" ") })

        val extractArgs = suiteFfmpegArgs(
            BenchmarkSuite.byId("video_extract_frames_png")!!,
            listOf(File(dir, "clip.mp4")), perRun, File(perRun, "out.png"),
        )
        assertTrue(extractArgs.last().endsWith("frame_%02d.png"))

        val speedArgs = suiteFfmpegArgs(
            BenchmarkSuite.byId("video_speed_2x_transcode")!!,
            listOf(File(dir, "clip.mp4")), perRun, File(perRun, "out.mp4"),
        )
        assertTrue(speedArgs.contains("setpts=PTS/2"))

        val audioSpeedArgs = suiteFfmpegArgs(
            BenchmarkSuite.byId("audio_speed_2x_mp3")!!,
            listOf(File(dir, "audio.wav")), perRun, File(perRun, "out.mp3"),
        )
        assertTrue(audioSpeedArgs.contains("atempo=2.0"))
    }

    @Test
    fun reportShowsLiveStoredAndDispatchHonestly() {
        val row = BenchmarkSuite.byId("video_speed_2x_transcode")!!
        val liveResult = SuiteRowResult(
            rowId = row.id,
            samplesMs = listOf(10.0, 10.0, 10.0),
            checks = listOf(ValidationCheck("output exists", passed = true)),
            source = SuiteSource.BOTH,
            ffmpegSamplesMs = listOf(20.0, 22.0, 24.0),
            ffmpegChecks = listOf(ValidationCheck("ffmpeg exit code 0", passed = true)),
            ffmpegBinaryPath = "/data/local/tmp/ffmpeg",
            ffmpegSource = FfmpegSource.TMP,
            ffmpegVersionLine = "ffmpeg version 6.1.1",
            ffmpegArgv = listOf("-i", "in.mp4", "out.mp4"),
            dispatchKind = "transcode_video",
        )
        assertTrue(liveResult.passed)
        assertEquals(2.2, liveResult.liveSpeedup!!, 0.000_1)
        assertFalse(liveResult.usesStoredReference)

        val references = BenchmarkReferenceTable(
            provenance = BenchmarkReferenceProvenance("H", "ffmpeg n9.1", "s", "sha", "2026", "note"),
            entries = mapOf(
                "png_to_jpeg" to BenchmarkReferenceEntry("png_to_jpeg", 845.3, "ffmpeg (mjpeg qv=3)", "20x 4K"),
            ),
        )
        val storedOnly = SuiteRowResult(
            rowId = "png_to_jpeg",
            samplesMs = listOf(10.0, 10.0, 10.0),
            checks = listOf(ValidationCheck("output exists", passed = true)),
            source = SuiteSource.BOTH,
            ffmpegFailure = "no usable ffmpeg binary",
            dispatchKind = "direct fastconv plan",
        )
        assertFalse(storedOnly.passed)
        assertTrue(storedOnly.usesStoredReference)
        assertNull(storedOnly.liveSpeedup)

        val text = BenchmarkSuiteReport.formatText(
            headerLines = listOf(
                "device   : test",
                "ffmpeg   : not bundled in this build (release builds never bundle ffmpeg); live rows need a user-supplied binary",
            ),
            results = listOf(liveResult, storedOnly),
            references = references,
            summaryLine = "summary      : 1 passed, 1 failed of 2 rows",
        )
        assertTrue(text.contains("ffmpeg version 6.1.1"))
        assertTrue(text.contains("/data/local/tmp/ffmpeg"))
        assertTrue(text.contains("transcode_video"))
        assertTrue(text.contains("live speedup"))
        assertTrue(text.contains("stored-reference ratio"))
        assertTrue(text.contains("labelled per row as bundled (debug build, ffmpeg <version>) or user-supplied"))
        assertTrue(text.contains("- ffmpeg binary (user-supplied): /data/local/tmp/ffmpeg"))

        val json = BenchmarkSuiteReport.formatJson(
            headerLines = listOf("device   : test"),
            results = listOf(liveResult),
            references = references,
        )
        val root = BenchmarkJson.parse(json) as Map<*, *>
        val first = (root["rows"] as List<*>).single() as Map<*, *>
        assertEquals(2.2, first["liveSpeedup"] as Double, 0.000_1)
        assertEquals(false, first["storedReferenceUsedForRatio"])
        assertEquals("transcode_video", first["dispatchKind"])
        assertEquals("TMP", (first["ffmpegLive"] as Map<*, *>)["binarySource"])
        val live = first["ffmpegLive"] as Map<*, *>
        assertEquals("/data/local/tmp/ffmpeg", live["binaryPath"])
        assertNotNull(live["argv"])
    }

    @Test
    fun defaultSourceIsBothOnlyWhenBinaryFound() {
        assertEquals(SuiteSource.BOTH, defaultSuiteSource(ffmpegAvailable = true))
        assertEquals(SuiteSource.FASTCONV_ONLY, defaultSuiteSource(ffmpegAvailable = false))
        assertTrue(SuiteSource.BOTH.includesFastconv && SuiteSource.BOTH.includesFfmpeg)
        assertFalse(SuiteSource.FASTCONV_ONLY.includesFfmpeg)
        assertFalse(SuiteSource.FFMPEG_ONLY.includesFastconv)
    }

    @Test
    fun incompleteFfmpegSetExposesNoMedianOrSpeedup() {
        val result = SuiteRowResult(
            rowId = "png_to_jpeg",
            samplesMs = listOf(10.0, 10.0, 10.0),
            ffmpegSamplesMs = listOf(20.0),
            source = SuiteSource.BOTH,
        )
        assertNull(result.ffmpegStats)
        assertNull(result.liveSpeedup)
        assertTrue(result.usesStoredReference)
        try {
            result.hashCode()
        } catch (failure: AssertionError) {
            fail("hashCode must not throw: $failure")
        }
    }

    @Test
    fun binaryReplacedBetweenRepeatsIsRefusedAndNeverExecutedAgain() = runTest {
        val dir = tempDir()
        val events = Events()
        val binary = File(dir, "ffmpeg").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
        val identity = FfmpegIdentity.of(binary)
        val executor = FakeExecutor(events)
        executor.handler = { _, _ ->
            // Replace the binary after the first repeat, keeping length and mtime.
            val mtime = binary.lastModified()
            binary.writeBytes(byteArrayOf(9, 9, 9, 9))
            binary.setLastModified(mtime)
            FfmpegResult(exitCode = 0, output = "", timedOut = false)
        }
        val results = runner(
            events,
            SuiteSource.FFMPEG_ONLY,
            executor,
            binaryPath = binary.absolutePath,
            identity = identity,
        ).runAll(dir, events)

        assertTrue(results.isNotEmpty())
        assertTrue(
            results.all { result ->
                result.ffmpegFailure?.contains("changed since it was probed") == true
            },
        )
        // Exactly one repeat ever executed: after the replacement every later
        // repeat (same row and all following rows) is refused before exec.
        assertEquals(1, executor.calls.size)
    }

    @Test
    fun firstRepeatLaunchFailureExportsNoBinaryMetadata() = runTest {
        val dir = tempDir()
        val events = Events()
        val binary = File(dir, "ffmpeg").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
        val executor = FakeExecutor(events)
        executor.handler = { _, _ -> throw BenchmarkToolException("exec format error") }
        val results = runner(
            events,
            SuiteSource.FFMPEG_ONLY,
            executor,
            binaryPath = binary.absolutePath,
            identity = FfmpegIdentity.of(binary),
        ).runAll(dir, events)

        assertTrue(results.isNotEmpty())
        assertTrue(results.all { it.ffmpegFailure != null })
        // No child ever launched: the path/version must not be exported.
        assertTrue(results.all { it.ffmpegBinaryPath == null })
        assertTrue(results.all { it.ffmpegVersionLine == null })
    }
}
