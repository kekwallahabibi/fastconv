package com.fastconv.android.ui.frames

import com.fastconv.android.ConversionRequest
import com.fastconv.android.RecordingExecutor
import com.fastconv.android.testBudget
import com.fastconv.android.testCapabilities
import com.fastconv.android.ui.common.WorkspaceRunState
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class FramesViewModelTest {

    private fun FramesViewModel.prepare() {
        setSource("content://video/a.mp4", "a.mp4")
        setOutputDirectory("content://tree/out")
    }

    @Test
    fun `start builds an extraction request from cadence and trim`() = runTest {
        val executor = RecordingExecutor()
        val viewModel = FramesViewModel(executor, ::testBudget, testCapabilities(), backgroundScope)
        viewModel.prepare()
        viewModel.setCadence(FrameCadence.TargetFps(24.0))
        viewModel.setStartFrame(10uL)
        viewModel.setEndFrame(20uL)
        runCurrent()

        assertTrue(viewModel.start())
        runCurrent()

        val request = executor.requests.single() as ConversionRequest.ExtractFrames
        assertEquals(24.0, request.fps ?: 0.0, 0.0)
        assertNull(request.every)
        assertEquals(10uL, request.start)
        assertEquals(20uL, request.end)
        assertEquals("png", request.format)
    }

    @Test
    fun `format chips derive from compiled image outputs`() = runTest {
        val fullOutputs = listOf(
            "png", "jpeg", "webp", "gif", "tiff", "qoi",
            "bmp", "ico", "pnm", "jxl", "avif", "heic",
        )
        val full = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(imageOutputs = fullOutputs),
            backgroundScope,
        )
        assertEquals(fullOutputs, full.imageFormats)

        val slimOutputs = listOf("png", "jpeg", "webp", "gif")
        val slim = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(imageOutputs = slimOutputs),
            backgroundScope,
        )
        assertEquals(slimOutputs, slim.imageFormats)
        assertFalse(slim.setFormat("tiff"))
    }

    @Test
    fun `quality follows the shared image capability table`() {
        assertTrue(FramesOptions(format = "webp").showsQuality)
        assertTrue(FramesOptions(format = "jxl").showsQuality)
        assertTrue(FramesOptions(format = "avif").showsQuality)
        assertTrue(FramesOptions(format = "jpeg").showsQuality)
        assertFalse(FramesOptions(format = "png").showsQuality)
        assertFalse(FramesOptions(format = "tiff").showsQuality)
        assertFalse(FramesOptions(format = "gif").showsQuality)
        assertFalse(FramesOptions(format = "qoi").showsQuality)
        assertFalse(FramesOptions().showsQuality)
        assertEquals(null, FramesOptions(format = "tiff", quality = 42u).effectiveQuality)
    }

    @Test
    fun `lossless gif never receives a quality parameter`() = runTest {
        val executor = RecordingExecutor()
        val viewModel = FramesViewModel(executor, ::testBudget, testCapabilities(), backgroundScope)
        viewModel.prepare()
        assertTrue(viewModel.setFormat("gif"))
        viewModel.setQuality(42u)
        runCurrent()

        assertTrue(viewModel.start())
        runCurrent()

        val request = executor.requests.single() as ConversionRequest.ExtractFrames
        assertEquals("gif", request.format)
        assertNull(request.quality)
    }

    @Test
    fun `cadence variants are mutually exclusive by construction`() = runTest {
        val executor = RecordingExecutor()
        val viewModel = FramesViewModel(executor, ::testBudget, testCapabilities(), backgroundScope)
        viewModel.prepare()
        viewModel.setCadence(FrameCadence.EveryN(5u))
        viewModel.setCadence(FrameCadence.TargetFps(12.0))
        runCurrent()

        assertTrue(viewModel.start())
        runCurrent()

        val request = executor.requests.single() as ConversionRequest.ExtractFrames
        assertNull(request.every)
        assertEquals(12.0, request.fps ?: 0.0, 0.0)

        assertThrows(IllegalArgumentException::class.java) { FrameCadence.EveryN(0u) }
        assertThrows(IllegalArgumentException::class.java) { FrameCadence.TargetFps(0.0) }
        assertThrows(IllegalArgumentException::class.java) { FrameCadence.TargetFps(Double.NaN) }
        assertThrows(IllegalArgumentException::class.java) {
            FrameCadence.TargetFps(Double.POSITIVE_INFINITY)
        }
    }

    @Test
    fun `format selection is gated by compiled image outputs`() = runTest {
        val viewModel = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(imageOutputs = listOf("png", "webp")),
            backgroundScope,
        )
        assertFalse(viewModel.setFormat("avif"))
        assertTrue(viewModel.setFormat("webp"))
        runCurrent()
        assertEquals("webp", viewModel.state.value.options.format)
    }

    @Test
    fun `reversed trim blocks start`() = runTest {
        val viewModel = FramesViewModel(RecordingExecutor(), ::testBudget, testCapabilities(), backgroundScope)
        viewModel.prepare()
        viewModel.setStartFrame(20uL)
        viewModel.setEndFrame(10uL)
        runCurrent()

        assertFalse(viewModel.state.value.canStart)
        assertNull(viewModel.buildRequest(viewModel.state.value))
        assertFalse(viewModel.start())
    }

    @Test
    fun `invalid fx draft blocks start`() = runTest {
        val viewModel = FramesViewModel(RecordingExecutor(), ::testBudget, testCapabilities(), backgroundScope)
        viewModel.prepare()
        // Exact scale with only one axis is invalid.
        viewModel.updateFx { it.copy(scaleWidth = "640") }
        runCurrent()

        assertFalse(viewModel.state.value.canStart)
        assertFalse(viewModel.start())
    }

    @Test
    fun `running progress is observable and cancel is requested`() = runTest {
        val gate = CompletableDeferred<Unit>()
        val viewModel = FramesViewModel(
            RecordingExecutor(gate = gate),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
        )
        viewModel.prepare()
        runCurrent()

        assertTrue(viewModel.start())
        runCurrent()

        val running = viewModel.state.value.run
        assertTrue(running is WorkspaceRunState.Running)
        assertEquals(3uL, viewModel.state.value.completedFrames)
        assertEquals(5uL, viewModel.state.value.totalFrames)
        assertEquals(0.6f, viewModel.state.value.progressFraction ?: 0f, 0.001f)
        assertTrue(viewModel.cancel())

        gate.complete(Unit)
        runCurrent()
        assertTrue(viewModel.state.value.run is WorkspaceRunState.Cancelled)
    }

    @Test
    fun `failed run reports the failure and reset clears it`() = runTest {
        val executor = RecordingExecutor(
            failure = com.fastconv.android.FastconvFailure.Pipeline("boom"),
        )
        val viewModel = FramesViewModel(executor, ::testBudget, testCapabilities(), backgroundScope)
        viewModel.prepare()
        runCurrent()

        assertTrue(viewModel.start())
        runCurrent()

        val failed = viewModel.state.value.run
        assertTrue(failed is WorkspaceRunState.Failed)
        assertEquals("boom", (failed as WorkspaceRunState.Failed).reason)

        viewModel.resetRun()
        runCurrent()
        assertEquals(WorkspaceRunState.Idle, viewModel.state.value.run)
    }

    @Test
    fun `frames draft is restored into a fresh view model after process death`() = runTest {
        val backing = com.fastconv.android.InMemoryPreferencesDataStore()
        val store = com.fastconv.android.data.WorkspaceDraftStore(backing)
        val first = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            draftStore = store,
        )
        first.prepare()
        first.setFormat("webp")
        first.setQuality(55u)
        first.setCadence(FrameCadence.EveryN(3u))
        first.setStartFrame(7uL)
        first.setEndFrame(9uL)
        runCurrent()

        // Fresh ViewModel over the same persisted preferences == process death.
        val restored = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        runCurrent()
        runCurrent()

        assertEquals("content://video/a.mp4", restored.state.value.source?.uri)
        assertEquals("content://tree/out", restored.state.value.outputDirectory?.uri)
        assertEquals("webp", restored.state.value.options.format)
        assertEquals(55.toUByte(), restored.state.value.options.quality)
        assertEquals(FrameCadence.EveryN(3u), restored.state.value.options.cadence)
        assertEquals(7uL, restored.state.value.options.startFrame)
        assertEquals(9uL, restored.state.value.options.endFrame)
    }

    @Test
    fun `picking the folder settings already resolved persists as a manual override`() = runTest {
        val backing = com.fastconv.android.InMemoryPreferencesDataStore()
        val automatic = com.fastconv.android.MediaRef("content://tree/auto")
        val first = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            defaultOutputDirectory = { automatic },
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        runCurrent()
        assertEquals("content://tree/auto", first.state.value.outputDirectory?.uri)
        // Same URI as the automatic one: only the origin changed.
        first.setOutputDirectory("content://tree/auto")
        runCurrent()
        runCurrent()
        assertTrue(
            com.fastconv.android.data.WorkspaceDraftStore(backing)
                .framesDraft.first()!!.outputPicked,
        )

        val restored = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            defaultOutputDirectory = { com.fastconv.android.MediaRef("content://tree/other") },
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        runCurrent()
        runCurrent()

        assertEquals("content://tree/auto", restored.state.value.outputDirectory?.uri)
    }

    @Test
    fun `options edited before the draft arrives are not overwritten`() = runTest {
        val backing = com.fastconv.android.InMemoryPreferencesDataStore()
        com.fastconv.android.data.WorkspaceDraftStore(backing).saveFramesDraft(
            com.fastconv.android.data.FramesDraft(format = "webp", quality = 55, cadence = "every:3"),
        )
        val viewModel = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        // Runs before the restore coroutine is dispatched: the user edited first.
        viewModel.setQuality(20u)
        runCurrent()
        runCurrent()

        assertEquals(20.toUByte(), viewModel.state.value.options.quality)
    }

    @Test
    fun `a start refused by a busy foreground service is surfaced`() = runTest {
        val viewModel = FramesViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            driver = BusyDriver(),
        )
        viewModel.prepare()
        runCurrent()

        assertFalse(viewModel.start())
        assertTrue(viewModel.startBlockedState.value)
    }

    @Test
    fun `eager init on immediate dispatcher restores draft without null state crash`() =
        runTest(UnconfinedTestDispatcher()) {
            val backing = com.fastconv.android.InMemoryPreferencesDataStore()
            com.fastconv.android.data.WorkspaceDraftStore(backing).saveFramesDraft(
                com.fastconv.android.data.FramesDraft(format = "webp", quality = 64, cadence = "every:2"),
            )
            val viewModel = FramesViewModel(
                RecordingExecutor(),
                ::testBudget,
                testCapabilities(),
                backgroundScope,
                draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
            )

            assertEquals("webp", viewModel.state.value.options.format)
            assertEquals(64.toUByte(), viewModel.state.value.options.quality)
            assertEquals(FrameCadence.EveryN(2u), viewModel.state.value.options.cadence)
        }

    private class BusyDriver : com.fastconv.android.ui.convert.ConversionExecutionDriver {
        private val mutable = kotlinx.coroutines.flow.MutableStateFlow<
            com.fastconv.android.ConversionState,
            >(com.fastconv.android.ConversionState.Idle)

        override val state: kotlinx.coroutines.flow.StateFlow<com.fastconv.android.ConversionState> =
            mutable

        override fun start(request: ConversionRequest): Boolean = false

        override fun cancel(): Boolean = false
    }
}
