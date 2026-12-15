package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionCoordinator
import com.fastconv.android.ConversionMediaExecutor
import com.fastconv.android.ConversionObserver
import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionProgress
import com.fastconv.android.ConversionRequest
import com.fastconv.android.ConversionState
import com.fastconv.android.ExecutionPhase
import com.fastconv.android.FakeFastconvEngine
import com.fastconv.android.FastconvFailure
import com.fastconv.android.testBudget
import com.fastconv.android.testCapabilities
import com.fastconv.android.testMediaInfo
import com.fastconv.android.toFfi
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiMediaInfo
import uniffi.fastconv_ffi.FfiResourceBudget

@OptIn(ExperimentalCoroutinesApi::class)
class ConvertBatchCoordinatorTest {

    private class FakeProber(
        var result: (String) -> FfiMediaInfo = { testMediaInfo() },
    ) : MediaProber {
        val calls = mutableListOf<String>()

        override suspend fun probe(uri: String, displayName: String?): FfiMediaInfo {
            calls += uri
            return result(uri)
        }
    }

    private class FakeDriver : ConversionExecutionDriver {
        private val mutable = MutableStateFlow<ConversionState>(ConversionState.Idle)
        override val state: StateFlow<ConversionState> = mutable
        val started = mutableListOf<ConversionRequest>()
        var onStart: (ConversionRequest) -> Unit = {}
        var startable = true

        override fun start(request: ConversionRequest): Boolean {
            started += request
            if (!startable) return false
            onStart(request)
            return true
        }

        override fun cancel(): Boolean {
            val active = mutable.value.takeIf { it.isActive } ?: return false
            val request = active.request ?: return false
            mutable.value = ConversionState.Cancelled(request)
            return true
        }

        fun emit(state: ConversionState) {
            mutable.value = state
        }
    }

    private fun sequentialIds(): () -> String {
        var next = 0
        return { "job-${next++}" }
    }

    private fun coordinator(
        scope: CoroutineScope,
        prober: MediaProber,
        driver: ConversionExecutionDriver,
        store: ConvertQueueStore,
    ) = ConvertBatchCoordinator(
        scope = scope,
        prober = prober,
        driver = driver,
        store = store,
        capabilities = ::testCapabilities,
        targetProvider = { _ -> com.fastconv.android.MediaRef("content://out/downloads") },
        newJobId = sequentialIds(),
    )

    @Test
    fun `enqueue probes asynchronously and applies smart defaults`() = runTest {
        val prober = FakeProber { uri ->
            if (uri.endsWith(".mp4")) {
                testMediaInfo(kind = "video", format = "mp4", streams = 3u, width = 1920u, height = 1080u)
            } else {
                testMediaInfo(kind = "image", format = "png")
            }
        }
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, prober, FakeDriver(), store)

        val ids = coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/clip.mp4", "../../evil.mp4"),
                IntakeMedia("content://doc/pic.png", "pic.png"),
            ),
        )
        assertEquals(2, ids.size)
        runCurrent()

        val jobs = store.current.jobs
        assertEquals(2, jobs.size)
        assertEquals("evil.mp4", jobs[0].displayName)
        assertEquals(MediaKind.VIDEO, jobs[0].kind)
        assertEquals(1920u, jobs[0].width)
        assertEquals(1080u, jobs[0].height)
        assertEquals(3u, jobs[0].streams)
        // Defaults avoid no-op same-format targets (mp4 -> mov, png -> jpeg).
        assertEquals("mov", jobs[0].targetFormat)
        assertEquals(MediaKind.IMAGE, jobs[1].kind)
        assertEquals("jpeg", jobs[1].targetFormat)
        assertEquals(listOf("content://doc/clip.mp4", "content://doc/pic.png"), prober.calls)
    }

    @Test
    fun `enqueue deduplicates existing documents`() = runTest {
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), FakeDriver(), store)

        assertEquals(1, coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png"))).size)
        assertTrue(coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png"))).isEmpty())
        assertTrue(
            coordinator.enqueueMedia(
                listOf(IntakeMedia("content://doc/a.png"), IntakeMedia("content://doc/b.png")),
            ).size == 1,
        )
        runCurrent()
        assertEquals(listOf("content://doc/a.png", "content://doc/b.png"), store.current.jobs.map { it.uri })
    }

    @Test
    fun `removal cancels the in-flight probe`() = runTest {
        val started = CompletableDeferred<Unit>()
        val cancelled = CompletableDeferred<Unit>()
        val prober = MediaProber { _, _ ->
            started.complete(Unit)
            try {
                awaitCancellation()
            } finally {
                cancelled.complete(Unit)
            }
        }
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, prober, FakeDriver(), store)

        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png"))).single()
        runCurrent()
        assertTrue(started.isCompleted)

        assertTrue(coordinator.remove(id))
        runCurrent()

        assertTrue(cancelled.isCompleted)
        assertTrue(store.current.jobs.isEmpty())
    }

    @Test
    fun `batch runs sequentially and never replays a retained terminal state`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)

        coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/a.png", "a.png"),
                IntakeMedia("content://doc/b.png", "b.png"),
            ),
        )
        runCurrent()

        driver.onStart = { request ->
            if (request.sources.first().uri == "content://doc/a.png") {
                driver.emit(ConversionState.Running(request, ConversionProgress(5uL, 10uL)))
                driver.emit(
                    ConversionState.Completed(
                        request,
                        ConversionOutcome("ok", listOf("content://out/a.png")),
                    ),
                )
            }
            // For b the driver intentionally keeps the previous Completed state:
            // the coordinator must correlate by request and ignore it.
        }
        assertTrue(coordinator.startBatch())
        runCurrent()

        assertEquals(2, driver.started.size)
        val jobs = store.current.jobs
        assertEquals(JobStatus.COMPLETED, jobs[0].status)
        assertEquals(JobStatus.STAGING, jobs[1].status)
        assertEquals("Preparing…", jobs[1].statusLabel())

        val second = driver.started[1]
        driver.emit(ConversionState.Running(second, ConversionProgress(0uL, null)))
        runCurrent()
        assertEquals("Running…", store.current.jobs[1].statusLabel())
        driver.emit(
            ConversionState.Completed(second, ConversionOutcome("ok", listOf("content://out/b.png"))),
        )
        runCurrent()

        assertEquals(JobStatus.COMPLETED, store.current.jobs[1].status)
        assertEquals(listOf("content://out/b.png"), store.current.jobs[1].outputUris)
    }

    @Test
    fun `one failed job does not stop the rest of the batch`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)

        coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/a.png", "a.png"),
                IntakeMedia("content://doc/b.png", "b.png"),
            ),
        )
        runCurrent()
        driver.onStart = { request ->
            if (request.sources.first().uri == "content://doc/a.png") {
                driver.emit(ConversionState.Failed(request, FastconvFailure.Io("broken source")))
            } else {
                driver.emit(ConversionState.Completed(request, ConversionOutcome("ok")))
            }
        }

        assertTrue(coordinator.startBatch())
        runCurrent()

        assertEquals(2, driver.started.size)
        val jobs = store.current.jobs
        assertEquals(JobStatus.FAILED, jobs[0].status)
        assertEquals("broken source", jobs[0].failureReason)
        assertEquals(JobStatus.COMPLETED, jobs[1].status)
    }

    @Test
    fun `running jobs cannot be removed or retargeted`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)

        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()
        driver.onStart = { request ->
            driver.emit(ConversionState.Running(request, ConversionProgress(1uL, 10uL)))
        }
        assertTrue(coordinator.startBatch())
        runCurrent()

        assertEquals(JobStatus.RUNNING, store.current.job(id)?.status)
        assertFalse(coordinator.remove(id))
        assertFalse(coordinator.setTarget(id, "webp"))
        assertEquals("jpeg", store.current.job(id)?.targetFormat)
        assertFalse(coordinator.startBatch())
    }

    @Test
    fun `mid-batch cancellation stops dispatch and keeps untouched jobs queued`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)

        coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/a.png", "a.png"),
                IntakeMedia("content://doc/b.png", "b.png"),
            ),
        )
        runCurrent()
        driver.onStart = { request ->
            driver.emit(ConversionState.Running(request, ConversionProgress(1uL, 10uL)))
        }
        assertTrue(coordinator.startBatch())
        runCurrent()

        assertTrue(coordinator.cancelBatch())
        runCurrent()

        val jobs = store.current.jobs
        assertEquals(JobStatus.CANCELLED, jobs[0].status)
        assertEquals(JobStatus.QUEUED, jobs[1].status)
        assertEquals(1, driver.started.size)
        assertEquals(ConvertBatchState.IDLE, coordinator.batch.value)
    }

    @Test
    fun `batch completes through the shared ConversionCoordinator and FakeFastconvEngine`() = runTest {
        val engine = FakeFastconvEngine()
        val driver = CoordinatorDriver(backgroundScope, FakeEngineExecutor(engine))
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)

        coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/a.png", "a.png"),
                IntakeMedia("content://doc/b.png", "b.png"),
            ),
        )
        runCurrent()

        assertTrue(coordinator.startBatch())
        runCurrent()

        assertEquals(
            listOf(JobStatus.COMPLETED, JobStatus.COMPLETED),
            store.current.jobs.map { it.status },
        )
        assertEquals(2, engine.calls.count { it.startsWith("convertImage") })
    }

    @Test
    fun `retry after failure does not replay the retained failed state`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)
        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()

        driver.onStart = { request ->
            driver.emit(ConversionState.Failed(request, FastconvFailure.Io("boom")))
        }
        assertTrue(coordinator.startBatch())
        runCurrent()
        assertEquals(JobStatus.FAILED, store.current.job(id)?.status)

        assertTrue(coordinator.requeue(id))
        assertEquals(JobStatus.QUEUED, store.current.job(id)?.status)
        // The driver keeps its Failed instance; the retry must not consume it.
        driver.onStart = {}
        assertTrue(coordinator.startBatch())
        runCurrent()
        assertEquals(JobStatus.STAGING, store.current.job(id)?.status)

        val retried = driver.started.last()
        driver.emit(ConversionState.Running(retried, ConversionProgress(1uL, 10uL)))
        driver.emit(
            ConversionState.Completed(retried, ConversionOutcome("ok", listOf("content://out/a.png"))),
        )
        runCurrent()
        assertEquals(JobStatus.COMPLETED, store.current.job(id)?.status)
    }

    @Test
    fun `re-run after completion does not replay the retained completed state`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)
        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()

        driver.onStart = { request ->
            driver.emit(
                ConversionState.Completed(
                    request,
                    ConversionOutcome("first", listOf("content://out/first.png")),
                ),
            )
        }
        assertTrue(coordinator.startBatch())
        runCurrent()
        assertEquals(JobStatus.COMPLETED, store.current.job(id)?.status)

        assertTrue(coordinator.requeue(id))
        assertEquals(emptyList<String>(), store.current.job(id)?.outputUris)
        driver.onStart = {}
        assertTrue(coordinator.startBatch())
        runCurrent()
        assertEquals(JobStatus.STAGING, store.current.job(id)?.status)
        assertEquals(emptyList<String>(), store.current.job(id)?.outputUris)

        val rerun = driver.started.last()
        driver.emit(
            ConversionState.Completed(
                rerun,
                ConversionOutcome("second", listOf("content://out/second.png")),
            ),
        )
        runCurrent()
        assertEquals(JobStatus.COMPLETED, store.current.job(id)?.status)
        assertEquals(listOf("content://out/second.png"), store.current.job(id)?.outputUris)
    }

    @Test
    fun `conflated terminal transition is not missed`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)
        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()

        driver.onStart = { request ->
            driver.emit(ConversionState.Completed(request, ConversionOutcome("first")))
        }
        assertTrue(coordinator.startBatch())
        runCurrent()
        assertEquals(JobStatus.COMPLETED, store.current.job(id)?.status)

        assertTrue(coordinator.requeue(id))
        // Jump straight from the retained Completed to a fresh Completed: no
        // Running in between, so only the identity guard tells them apart.
        driver.onStart = { request ->
            driver.emit(
                ConversionState.Completed(
                    request,
                    ConversionOutcome("second", listOf("content://out/second.png")),
                ),
            )
        }
        assertTrue(coordinator.startBatch())
        runCurrent()
        assertEquals(JobStatus.COMPLETED, store.current.job(id)?.status)
        assertEquals(listOf("content://out/second.png"), store.current.job(id)?.outputUris)
        assertEquals(ConvertBatchState.IDLE, coordinator.batch.value)
    }

    @Test
    fun `busy driver fails the job cleanly without hanging the batch`() = runTest {
        val driver = FakeDriver().apply { startable = false }
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)
        coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/a.png", "a.png"),
                IntakeMedia("content://doc/b.png", "b.png"),
            ),
        )
        runCurrent()

        assertTrue(coordinator.startBatch())
        runCurrent()

        assertEquals(
            listOf(JobStatus.FAILED, JobStatus.FAILED),
            store.current.jobs.map { it.status },
        )
        assertEquals(
            listOf("Conversion could not be started", "Conversion could not be started"),
            store.current.jobs.map { it.failureReason },
        )
        assertEquals(ConvertBatchState.IDLE, coordinator.batch.value)
    }

    @Test
    fun `batch snapshots options at start so mid-batch edits cannot leak in`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        var liveOptions = ConvertOptions(imageQuality = 70.toUByte())
        val coordinator = ConvertBatchCoordinator(
            scope = backgroundScope,
            prober = FakeProber(),
            driver = driver,
            store = store,
            capabilities = ::testCapabilities,
            targetProvider = { _ -> com.fastconv.android.MediaRef("content://out/downloads") },
            optionsProvider = { liveOptions },
            newJobId = sequentialIds(),
        )
        coordinator.enqueueMedia(
            listOf(
                IntakeMedia("content://doc/a.png", "a.png"),
                IntakeMedia("content://doc/b.png", "b.png"),
            ),
        )
        runCurrent()
        driver.onStart = { request ->
            if (request.sources.first().uri == "content://doc/a.png") {
                // The sheet edits options after the first job dispatched.
                liveOptions = ConvertOptions(imageQuality = 41.toUByte())
                driver.emit(
                    ConversionState.Completed(
                        request,
                        ConversionOutcome("ok", listOf("content://out/a.png")),
                    ),
                )
            } else {
                driver.emit(
                    ConversionState.Completed(
                        request,
                        ConversionOutcome("ok", listOf("content://out/b.png")),
                    ),
                )
            }
        }

        assertTrue(coordinator.startBatch())
        runCurrent()

        val qualities = driver.started.map {
            (it as ConversionRequest.ConvertImage).quality
        }
        assertEquals(listOf(70.toUByte(), 70.toUByte()), qualities)
    }

    @Test
    fun `probing is bounded to four concurrent descriptors`() = runTest {
        val gate = CompletableDeferred<Unit>()
        var active = 0
        var maxActive = 0
        val prober = MediaProber { _, _ ->
            active += 1
            maxActive = maxOf(maxActive, active)
            try {
                gate.await()
            } finally {
                active -= 1
            }
            testMediaInfo()
        }
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, prober, FakeDriver(), store)

        val ids = coordinator.enqueueMedia(
            (1..8).map { index -> IntakeMedia("content://doc/$index.png") },
        )
        assertEquals(8, ids.size)
        runCurrent()
        assertEquals(4, maxActive)

        gate.complete(Unit)
        runCurrent()
        assertEquals(4, maxActive)
        assertTrue(store.current.jobs.all { it.isProbeReady })
    }

    @Test
    fun `cancel arriving before the driver is active is re-delivered`() = runTest {
        val driver = FakeDriver()
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, FakeProber(), driver, store)
        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()

        // The driver accepts the request but stays Idle: a cancel now finds no
        // active state and would be lost without the re-delivery in awaitTerminal.
        driver.onStart = {}
        assertTrue(coordinator.startBatch())
        runCurrent()

        assertTrue(coordinator.cancelBatch())
        runCurrent()

        val request = driver.started.single()
        driver.emit(ConversionState.Staging(request))
        runCurrent()

        assertEquals(JobStatus.CANCELLED, store.current.job(id)?.status)
        assertEquals(ConvertBatchState.IDLE, coordinator.batch.value)
    }

    @Test
    fun `requeue of a probe-failed job re-runs the probe`() = runTest {
        var failing = true
        val prober = FakeProber { _ ->
            if (failing) throw FastconvFailure.Io("unreadable") else testMediaInfo()
        }
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, prober, FakeDriver(), store)
        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()
        assertTrue(store.current.job(id)?.probe is ProbeState.Failed)

        failing = false
        assertTrue(coordinator.requeue(id))
        runCurrent()

        val job = store.current.job(id)
        assertEquals(ProbeState.Ready(), job?.probe)
        assertEquals(JobStatus.QUEUED, job?.status)
        assertEquals(2, prober.calls.size)
    }

    @Test
    fun `target cannot change until the probe is ready`() = runTest {
        val gate = CompletableDeferred<Unit>()
        val prober = MediaProber { _, _ ->
            gate.await()
            testMediaInfo()
        }
        val store = ConvertQueueStore()
        val coordinator = coordinator(backgroundScope, prober, FakeDriver(), store)
        val id = coordinator.enqueueMedia(listOf(IntakeMedia("content://doc/a.png", "a.png"))).single()
        runCurrent()

        assertEquals(false, store.current.job(id)?.canChangeTarget)
        assertFalse(coordinator.setTarget(id, "webp"))

        gate.complete(Unit)
        runCurrent()

        assertEquals(true, store.current.job(id)?.canChangeTarget)
        assertTrue(coordinator.setTarget(id, "webp"))
    }

    /** Driver backed by the production [ConversionCoordinator] state machine. */
    private class CoordinatorDriver(
        scope: CoroutineScope,
        executor: ConversionMediaExecutor,
    ) : ConversionExecutionDriver {
        private val coordinator = ConversionCoordinator(executor, ::testBudget, scope)

        override val state: StateFlow<ConversionState> get() = coordinator.state

        override fun start(request: ConversionRequest): Boolean = coordinator.submit(request)

        override fun cancel(): Boolean = coordinator.cancel()
    }

    /** Exercises the real request dispatch against [FakeFastconvEngine]. */
    private class FakeEngineExecutor(
        private val engine: FakeFastconvEngine,
    ) : ConversionMediaExecutor {
        override suspend fun execute(
            request: ConversionRequest,
            budget: FfiResourceBudget,
            observer: ConversionObserver,
            onPhase: (ExecutionPhase) -> Unit,
        ): ConversionOutcome {
            onPhase(ExecutionPhase.RUNNING)
            val source = FfiMediaEndpoint.Path(request.sources.first().uri)
            val target = FfiMediaEndpoint.Path(request.target.uri)
            val message = when (request) {
                is ConversionRequest.ConvertImage -> engine.convertImage(
                    source, target, request.format, request.quality, request.lossless,
                    request.imageOptions?.toFfi(), request.spatialFilter?.toFfi(), budget, observer,
                )
                is ConversionRequest.ConvertAudio -> engine.convertAudio(
                    source, target, request.format, request.codec, request.quality,
                    request.options?.toFfi(), request.audioFilter?.toFfi(), budget, observer,
                )
                is ConversionRequest.RemuxVideo -> engine.remuxVideo(
                    source, target, request.format, budget, observer,
                )
                is ConversionRequest.TranscodeVideo -> engine.transcodeVideo(
                    source, target, request.format, request.vcodec, request.acodec, request.quality,
                    request.vbitrate, request.backendName, request.hwdecode,
                    request.videoOptions?.toFfi(), request.spatialFilter?.toFfi(),
                    request.temporalFilter?.toFfi(), request.audioFilter?.toFfi(),
                    budget, observer,
                )
                is ConversionRequest.ExtractFrames -> engine.extractFrames(
                    source, request.target.uri, request.format, request.quality, request.every,
                    request.fps, request.start, request.end, request.spatialFilter?.toFfi(),
                    budget, observer,
                )
                is ConversionRequest.StackImages -> engine.stackImages(
                    request.sources.map { it.uri }, request.target.uri, request.fps, request.format,
                    request.vcodec, request.quality, request.loopCount, request.backendName,
                    request.spatialFilter?.toFfi(), budget, observer,
                )
            }
            return ConversionOutcome(message, listOf(request.target.uri))
        }
    }
}
