package com.fastconv.android.ui.stack

import com.fastconv.android.ConversionRequest
import com.fastconv.android.RecordingExecutor
import com.fastconv.android.testBudget
import com.fastconv.android.testCapabilities
import com.fastconv.android.ui.sheets.EncodeBackend
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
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

        // The default test build cannot produce MediaCodec video output.
        assertEquals(EncodeBackend.MediaCodec, model.state.value.options.backend)
        assertEquals("mediacodec", model.state.value.options.backend.backendName)
        assertTrue(
            model.state.value.issues
                .contains(StackValidationIssue.MediaCodecNotAvailableInStack),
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
            testCapabilities().copy(
                mediacodecCompiled = true,
                mediacodecVideoOutputSupported = true,
            ),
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
    fun `mediacodec backend is unavailable even with supported caps and h264`() = runTest {
        val model = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities().copy(
                mediacodecCompiled = true,
                mediacodecVideoOutputSupported = true,
            ),
            backgroundScope,
        )
        model.addNamed("a.png")
        model.setTarget("content://tree/out")
        model.setFormat("mp4")
        model.setCodec("h264")
        model.setBackend(EncodeBackend.MediaCodec)
        runCurrent()

        // Stack has no MediaCodec encode executor yet: even supported caps and
        // a servable codec must not enable Start.
        assertEquals(EncodeBackend.MediaCodec, model.state.value.options.backend)
        assertTrue(
            model.state.value.issues
                .contains(StackValidationIssue.MediaCodecNotAvailableInStack),
        )
        assertFalse(
            model.state.value.issues.any { it is StackValidationIssue.CodecUnsupported },
        )
        assertFalse(model.state.value.canStart)
        assertNull(model.buildRequest(model.state.value))
    }

    @Test
    fun `stack codec validation stays independent of the unavailable mediacodec backend`() {
        // Slim build: MJPEG is the only CPU encoder, yet H.264 is served by the
        // MediaCodec encoder contract. The backend is unavailable in Stack, but
        // the codec itself must not also be reported as unsupported.
        val slim = com.fastconv.android.slimCapabilities().copy(
            mediacodecCompiled = true,
            mediacodecVideoOutputSupported = true,
        )
        val options = StackOptions(
            format = "mp4",
            vcodec = "h264",
            backend = EncodeBackend.MediaCodec,
        )
        val issues = options.validationIssues(slim, hasSources = true, hasTarget = true)
        assertTrue(
            issues.toString(),
            issues.contains(StackValidationIssue.MediaCodecNotAvailableInStack),
        )
        assertFalse(
            issues.toString(),
            issues.any { it is StackValidationIssue.CodecUnsupported },
        )

        // Animation targets stay permanently invalid for MediaCodec.
        val animated = StackOptions(
            format = "gif",
            backend = EncodeBackend.MediaCodec,
        )
        assertTrue(
            animated.validationIssues(slim, hasSources = true, hasTarget = true)
                .contains(StackValidationIssue.MediaCodecNotForAnimation),
        )
    }

    @Test
    fun `full build defaults to a valid mp4 h264 start`() = runTest {
        val model = viewModel(backgroundScope)
        runCurrent()

        // Zero codec/format findings out of the box (only missing input).
        assertTrue(
            model.state.value.issues.none {
                it is StackValidationIssue.CodecUnsupported ||
                    it is StackValidationIssue.CodecUnsupportedForContainer ||
                    it is StackValidationIssue.FormatUnsupported
            },
        )
        assertEquals("mp4", model.state.value.options.format)
        assertEquals("h264", model.state.value.options.vcodec)
        assertTrue(model.outputFormats.contains("mp4"))
        assertTrue(model.codecsFor("mp4").any { it.equals("h264", true) })
        assertFalse(model.codecsFor("mp4").any { it.equals("mjpeg", true) })
    }

    @Test
    fun `slim build defaults to a startable format with no dead ends`() = runTest {
        val slim = com.fastconv.android.slimCapabilities()
        val model = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            slim,
            backgroundScope,
        )
        runCurrent()

        assertTrue(
            "slim default issues: ${model.state.value.issues}",
            model.state.value.issues.none {
                it is StackValidationIssue.CodecUnsupported ||
                    it is StackValidationIssue.CodecUnsupportedForContainer ||
                    it is StackValidationIssue.FormatUnsupported
            },
        )
        // mp4/webm have no compatible compiled encoder on the slim build.
        assertFalse(model.outputFormats.contains("mp4"))
        assertFalse(model.outputFormats.contains("webm"))
        assertTrue(model.outputFormats.containsAll(listOf("mov", "mkv", "gif", "webp", "apng")))
        val format = model.state.value.options.format
        assertTrue(format == "mov" || format == "gif" || format == "mkv")
        if (format == "gif") {
            assertNull(model.state.value.options.vcodec)
        } else {
            assertEquals("mjpeg", model.state.value.options.vcodec)
        }
        // The dead-end formats refuse selection entirely.
        assertFalse(model.setFormat("mp4"))
        assertFalse(model.setFormat("webm"))
        // MJPEG is never offered inside MP4-style code paths, and selecting
        // mov auto-picks the only compatible compiled codec.
        assertTrue(model.setFormat("mov"))
        runCurrent()
        assertEquals("mjpeg", model.state.value.options.vcodec)
        assertEquals(listOf("mjpeg"), model.codecsFor("mov"))
        // Switching to an animation clears the codec and hides the trap.
        assertTrue(model.setFormat("gif"))
        runCurrent()
        assertNull(model.state.value.options.vcodec)
    }

    @Test
    fun `animated outputs follow capabilities and force the cpu backend`() = runTest {
        val full = testCapabilities().copy(
            animatedOutputs = listOf("gif", "webp", "apng", "jxl", "avif", "heic"),
        )
        val model = StackViewModel(RecordingExecutor(), ::testBudget, full, backgroundScope)
        runCurrent()
        assertTrue(model.outputFormats.containsAll(full.animatedOutputs))

        // A MediaCodec choice made for a video container cannot survive the
        // switch to an animation: its backend section is hidden entirely.
        model.setFormat("mp4")
        model.setBackend(EncodeBackend.MediaCodec)
        assertTrue(model.setFormat("jxl"))
        runCurrent()
        assertEquals(EncodeBackend.Cpu, model.state.value.options.backend)

        val slim = com.fastconv.android.slimCapabilities()
        val slimModel = StackViewModel(RecordingExecutor(), ::testBudget, slim, backgroundScope)
        runCurrent()
        assertTrue(slimModel.outputFormats.containsAll(listOf("gif", "webp", "apng")))
        assertFalse(slimModel.outputFormats.contains("jxl"))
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

    @Test
    fun `stack draft is restored into a fresh view model after process death`() = runTest {
        val backing = com.fastconv.android.InMemoryPreferencesDataStore()
        val store = com.fastconv.android.data.WorkspaceDraftStore(backing)
        val first = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            draftStore = store,
        )
        first.addNamed("a.png", "b.png")
        first.setTarget("content://tree/out")
        first.setFormat("gif")
        first.setLoop(StackLoopMode.Custom(4u))
        first.setQuality(66u)
        first.setFps(12.5)
        runCurrent()

        val restored = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        runCurrent()
        runCurrent()

        assertEquals(listOf("a.png", "b.png"), restored.order())
        assertEquals("content://tree/out", restored.state.value.target?.uri)
        assertEquals("gif", restored.state.value.options.format)
        assertEquals(StackLoopMode.Custom(4u), restored.state.value.options.loop)
        assertEquals(66.toUByte(), restored.state.value.options.quality)
        assertEquals(12.5, restored.state.value.options.fps, 0.0)
    }

    @Test
    fun `picking the target settings already resolved persists as a manual override`() = runTest {
        val backing = com.fastconv.android.InMemoryPreferencesDataStore()
        val automatic = com.fastconv.android.MediaRef("content://tree/auto")
        val first = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            defaultTarget = { _, _ -> automatic },
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        runCurrent()
        assertEquals("content://tree/auto", first.state.value.target?.uri)
        // Same URI as the automatic one: only the origin changed.
        first.setTarget("content://tree/auto")
        runCurrent()

        val restored = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            defaultTarget = { _, _ -> com.fastconv.android.MediaRef("content://tree/other") },
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        runCurrent()
        runCurrent()

        assertEquals("content://tree/auto", restored.state.value.target?.uri)
    }

    @Test
    fun `options edited before the draft arrives are not overwritten`() = runTest {
        val backing = com.fastconv.android.InMemoryPreferencesDataStore()
        com.fastconv.android.data.WorkspaceDraftStore(backing).saveStackDraft(
            com.fastconv.android.data.StackDraft(format = "gif", quality = 66u),
        )
        val model = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
        )
        // Runs before the restore coroutine is dispatched: the user edited first.
        model.setQuality(30u)
        runCurrent()
        runCurrent()

        assertEquals(30.toUByte(), model.state.value.options.quality)
    }

    @Test
    fun `a start refused by a busy foreground service is surfaced`() = runTest {
        val model = StackViewModel(
            RecordingExecutor(),
            ::testBudget,
            testCapabilities(),
            backgroundScope,
            driver = BusyDriver(),
        )
        model.addNamed("a.png")
        model.setTarget("content://tree/out")
        runCurrent()

        assertFalse(model.start())
        assertTrue(model.startBlockedState.value)
    }

    @Test
    fun `eager init on immediate dispatcher restores draft without null state crash`() =
        runTest(UnconfinedTestDispatcher()) {
            val backing = com.fastconv.android.InMemoryPreferencesDataStore()
            com.fastconv.android.data.WorkspaceDraftStore(backing).saveStackDraft(
                com.fastconv.android.data.StackDraft(format = "gif", quality = 72u),
            )
            val model = StackViewModel(
                RecordingExecutor(),
                ::testBudget,
                testCapabilities(),
                backgroundScope,
                draftStore = com.fastconv.android.data.WorkspaceDraftStore(backing),
            )

            assertEquals("gif", model.state.value.options.format)
            assertEquals(72.toUByte(), model.state.value.options.quality)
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
