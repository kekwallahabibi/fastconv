package com.fastconv.android.ui.stack

import com.fastconv.android.ConversionRequest
import com.fastconv.android.RecordingExecutor
import com.fastconv.android.testBudget
import com.fastconv.android.testCapabilities
import com.fastconv.android.ui.sheets.EncodeBackend
import kotlinx.coroutines.CoroutineScope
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
class StackViewModelTest {

    private fun viewModel(
        scope: CoroutineScope,
        executor: RecordingExecutor = RecordingExecutor(),
    ): StackViewModel = StackViewModel(
        executor = executor,
        budget = ::testBudget,
        capabilities = testCapabilities(),
        scope = scope,
    )

    private fun StackViewModel.addNamed(vararg names: String) {
        add(names.map { StackItem(uri = "content://img/$it", displayName = it) })
    }

    private fun StackViewModel.order(): List<String> =
        state.value.items.map { it.displayName ?: it.uri }

    @Test
    fun `reorder is bounds checked and preserves identity and count`() = runTest {
        val model = viewModel(backgroundScope)
        model.addNamed("a.png", "b.png", "c.png")
        runCurrent()

        assertFalse(model.moveUp(0))
        assertFalse(model.moveDown(2))
        assertFalse(model.moveUp(-1))
        assertFalse(model.moveDown(3))

        val before = model.state.value.items.map { it.id }.toSet()
        assertTrue(model.moveUp(2))
        runCurrent()
        assertEquals(listOf("a.png", "c.png", "b.png"), model.order())
        assertEquals(before, model.state.value.items.map { it.id }.toSet())
        assertEquals(3, model.state.value.items.size)

        assertTrue(model.moveDown(0))
        runCurrent()
        assertEquals(listOf("c.png", "a.png", "b.png"), model.order())
        assertEquals(before, model.state.value.items.map { it.id }.toSet())
    }

    @Test
    fun `sort reverse and clear preserve the multiset`() = runTest {
        val model = viewModel(backgroundScope)
        model.addNamed("b.png", "A.png", "c.png")
        runCurrent()

        val multiset = model.state.value.items.groupingBy { it.id }.eachCount()
        model.sortAscending()
        runCurrent()
        assertEquals(listOf("A.png", "b.png", "c.png"), model.order())
        assertEquals(multiset, model.state.value.items.groupingBy { it.id }.eachCount())

        model.sortDescending()
        runCurrent()
        assertEquals(listOf("c.png", "b.png", "A.png"), model.order())

        model.reverse()
        runCurrent()
        assertEquals(listOf("A.png", "b.png", "c.png"), model.order())
        assertEquals(multiset, model.state.value.items.groupingBy { it.id }.eachCount())

        model.clear()
        runCurrent()
        assertTrue(model.state.value.items.isEmpty())
    }

    @Test
    fun `add deduplicates while keeping insertion order`() = runTest {
        val model = viewModel(backgroundScope)
        val accepted = model.add(
            listOf(
                StackItem("content://img/a.png", "a.png"),
                StackItem("content://img/a.png", "a.png"),
                StackItem("content://img/b.png", "b.png"),
            ),
        )
        runCurrent()

        assertEquals(listOf("content://img/a.png", "content://img/b.png"), accepted.map { it.uri })
        assertEquals(listOf("a.png", "b.png"), model.order())
    }

    @Test
    fun `remove drops only the matching id`() = runTest {
        val model = viewModel(backgroundScope)
        model.addNamed("a.png", "b.png")
        runCurrent()

        assertTrue(model.remove("content://img/a.png"))
        assertFalse(model.remove("content://img/missing.png"))
        runCurrent()
        assertEquals(listOf("b.png"), model.order())
    }

    @Test
    fun `start builds a stack request with loop backend and order`() = runTest {
        val executor = RecordingExecutor()
        val model = viewModel(backgroundScope, executor)
        model.addNamed("first.png", "second.png")
        model.setTarget("content://tree/out")
        model.setFormat("mp4")
        model.setCodec("h264")
        model.setFps(24.0)
        model.setLoop(StackLoopMode.Custom(3u))
        model.setQuality(70u)
        runCurrent()

        assertTrue(model.start())
        runCurrent()

        val request = executor.requests.single() as ConversionRequest.StackImages
        assertEquals(
            listOf("content://img/first.png", "content://img/second.png"),
            request.sources.map { it.uri },
        )
        assertEquals(24.0, request.fps, 0.0)
        // Video containers have no animation loop: it is not forwarded.
        assertNull(request.loopCount)
        assertEquals("cpu", request.backendName)
        assertEquals(70u.toUByte(), request.quality)
    }

    @Test
    fun `animation loop is forwarded and video containers drop it`() = runTest {
        val executor = RecordingExecutor()
        val model = viewModel(backgroundScope, executor)
        model.addNamed("a.png")
        model.setTarget("content://tree/out")
        model.setLoop(StackLoopMode.Custom(3u))
        model.setFormat("gif")
        runCurrent()

        assertTrue(model.start())
        runCurrent()

        val request = executor.requests.single() as ConversionRequest.StackImages
        assertEquals(3.toUShort(), request.loopCount)

        model.setFormat("mp4")
        runCurrent()
        assertEquals(StackLoopMode.Infinite, model.state.value.options.loop)
    }

    @Test
    fun `loop modes map onto the ffi loop count`() {
        assertEquals(0.toUShort(), StackLoopMode.Infinite.loopCount)
        assertEquals(1.toUShort(), StackLoopMode.Once.loopCount)
        assertEquals(4.toUShort(), StackLoopMode.Custom(4u).loopCount)
        assertThrows(IllegalArgumentException::class.java) { StackLoopMode.Custom(0u) }
    }

    @Test
    fun `mediacodec is never silently rewritten to cpu`() = runTest {
        val model = viewModel(backgroundScope)
        model.addNamed("a.png")
        model.setTarget("content://tree/out")
        model.setFormat("mp4")
        model.setBackend(EncodeBackend.MediaCodec)
        runCurrent()

        // The compiled build has no MediaCodec backend.
        assertEquals(EncodeBackend.MediaCodec, model.state.value.options.backend)
        assertEquals("mediacodec", model.state.value.options.backend.backendName)
        assertTrue(
            model.state.value.issues.any { it is StackValidationIssue.MediaCodecUnavailable },
        )
        assertFalse(model.state.value.canStart)
        assertNull(model.buildRequest(model.state.value))

        model.setBackend(EncodeBackend.Cpu)
        runCurrent()
        assertTrue(model.state.value.canStart)
    }

    @Test
    fun `mediacodec is refused for animated outputs`() = runTest {
        val executor = RecordingExecutor()
        val model = StackViewModel(
            executor,
            ::testBudget,
            testCapabilities().copy(mediacodecCompiled = true),
            backgroundScope,
        )
        model.addNamed("a.png")
        model.setTarget("content://tree/out")
        model.setFormat("gif")
        model.setBackend(EncodeBackend.MediaCodec)
        runCurrent()

        assertEquals(EncodeBackend.MediaCodec, model.state.value.options.backend)
        assertTrue(
            model.state.value.issues.contains(StackValidationIssue.MediaCodecNotForAnimation),
        )
        assertFalse(model.state.value.canStart)
    }

    @Test
    fun `invalid fps and unknown formats block start`() = runTest {
        val model = viewModel(backgroundScope)
        model.addNamed("a.png")
        model.setTarget("content://tree/out")
        model.setFps(0.0)
        runCurrent()
        assertTrue(model.state.value.issues.any { it is StackValidationIssue.FpsNotPositiveFinite })
        assertFalse(model.state.value.canStart)

        model.setFps(Double.NaN)
        runCurrent()
        assertFalse(model.state.value.canStart)

        model.setFps(30.0)
        assertFalse(model.setFormat("psd"))
        runCurrent()
        assertTrue(model.state.value.canStart)
    }
}
