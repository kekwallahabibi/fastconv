package com.fastconv.android.ui.frames

import com.fastconv.android.ConversionRequest
import com.fastconv.android.RecordingExecutor
import com.fastconv.android.testBudget
import com.fastconv.android.testCapabilities
import com.fastconv.android.ui.common.WorkspaceRunState
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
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
}
