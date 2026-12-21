package com.fastconv.android

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.fastconv_ffi.FfiResourceBudget

@OptIn(ExperimentalCoroutinesApi::class)
class ConversionCoordinatorTest {

    private val request = ConversionRequest.ConvertImage(
        source = MediaRef("content://src/in.png"),
        target = MediaRef("content://dst/out.png"),
    )

    private class RecordingExecutor(
        private val gate: CompletableDeferred<Unit>? = null,
        private val failure: Throwable? = null,
        private val progress: List<Pair<ULong, ULong?>> = emptyList(),
        private val outcome: ConversionOutcome = ConversionOutcome("ok", listOf("content://dst/out.png")),
    ) : ConversionMediaExecutor {
        val phases = mutableListOf<ExecutionPhase>()
        var sawCancellation = false

        override suspend fun execute(
            request: ConversionRequest,
            budget: FfiResourceBudget,
            observer: ConversionObserver,
            onPhase: (ExecutionPhase) -> Unit,
        ): ConversionOutcome {
            phases += ExecutionPhase.STAGING
            onPhase(ExecutionPhase.STAGING)
            phases += ExecutionPhase.RUNNING
            onPhase(ExecutionPhase.RUNNING)
            for ((completed, total) in progress) {
                observer.onProgress(completed, total)
            }
            gate?.await()
            if (observer.isCancelled()) {
                sawCancellation = true
                throw CancellationException("cancelled by observer")
            }
            failure?.let { throw it }
            phases += ExecutionPhase.COMMITTING
            onPhase(ExecutionPhase.COMMITTING)
            return outcome
        }
    }

    @Test
    fun `drives staging running committing completed`() = runTest {
        val observed = mutableListOf<ConversionState>()
        val executor = RecordingExecutor()
        val coordinator = ConversionCoordinator(executor, ::testBudget, this)
        backgroundScope.launch(UnconfinedTestDispatcher(testScheduler)) {
            coordinator.state.toList(observed)
        }

        assertTrue(coordinator.submit(request))
        advanceUntilIdle()

        assertEquals(
            listOf(ExecutionPhase.STAGING, ExecutionPhase.RUNNING, ExecutionPhase.COMMITTING),
            executor.phases,
        )
        assertTrue(observed.any { it is ConversionState.Staging })
        assertTrue(observed.any { it is ConversionState.Running })
        assertTrue(observed.any { it is ConversionState.Committing })
        val state = coordinator.state.value
        assertTrue(state is ConversionState.Completed)
        assertEquals(
            ConversionOutcome("ok", listOf("content://dst/out.png")),
            (state as ConversionState.Completed).outcome,
        )
    }

    @Test
    fun `a second submit is rejected while a job is active`() = runTest {
        val gate = CompletableDeferred<Unit>()
        val executor = RecordingExecutor(gate = gate)
        val coordinator = ConversionCoordinator(executor, ::testBudget, this)

        assertTrue(coordinator.submit(request))
        runCurrent()
        assertTrue(coordinator.state.value is ConversionState.Running)
        assertFalse(coordinator.submit(request))

        gate.complete(Unit)
        advanceUntilIdle()
        assertTrue(coordinator.state.value is ConversionState.Completed)
        assertTrue(coordinator.submit(request))
        advanceUntilIdle()
    }

    @Test
    fun `cancel reaches the observer and ends in cancelled`() = runTest {
        val gate = CompletableDeferred<Unit>()
        val executor = RecordingExecutor(gate = gate)
        val coordinator = ConversionCoordinator(executor, ::testBudget, this)

        assertTrue(coordinator.submit(request))
        runCurrent()
        assertTrue(coordinator.cancel())

        gate.complete(Unit)
        advanceUntilIdle()

        assertTrue(executor.sawCancellation)
        assertTrue(coordinator.state.value is ConversionState.Cancelled)
        assertFalse(coordinator.cancel())
    }

    @Test
    fun `failure is preserved losslessly`() = runTest {
        val failure = FastconvFailure.FeatureDisabled("mediacodec", "not compiled in")
        val coordinator = ConversionCoordinator(RecordingExecutor(failure = failure), ::testBudget, this)

        coordinator.submit(request)
        advanceUntilIdle()

        val state = coordinator.state.value
        assertTrue(state is ConversionState.Failed)
        assertEquals(failure, (state as ConversionState.Failed).failure)
    }

    @Test
    fun `unexpected exceptions become Unexpected failures`() = runTest {
        val coordinator = ConversionCoordinator(
            RecordingExecutor(failure = IllegalStateException("boom")),
            ::testBudget,
            this,
        )

        coordinator.submit(request)
        advanceUntilIdle()

        val state = coordinator.state.value
        assertTrue(state is ConversionState.Failed)
        val failure = (state as ConversionState.Failed).failure
        assertTrue(failure is FastconvFailure.Unexpected)
        assertEquals("boom", (failure as FastconvFailure.Unexpected).reason)
    }

    @Test
    fun `an already-cancelled scope delivers exactly one terminal callback`() = runTest {
        val terminals = mutableListOf<ConversionState>()
        val scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job())
        scope.cancel()
        val coordinator = ConversionCoordinator(
            RecordingExecutor(),
            ::testBudget,
            scope,
            onTerminal = { terminals += it },
        )

        assertFalse(coordinator.submit(request))
        advanceUntilIdle()

        assertEquals(1, terminals.size)
        assertTrue(terminals.single() is ConversionState.Cancelled)
    }

    @Test
    fun `progress updates the running state`() = runTest {
        val observed = mutableListOf<ConversionState>()
        val executor = RecordingExecutor(progress = listOf(5uL to 10uL))
        val coordinator = ConversionCoordinator(executor, ::testBudget, this)
        backgroundScope.launch(UnconfinedTestDispatcher(testScheduler)) {
            coordinator.state.toList(observed)
        }

        coordinator.submit(request)
        advanceUntilIdle()

        val running = observed.filterIsInstance<ConversionState.Running>()
        assertTrue(
            "expected progress 5/10 in $running",
            running.any { it.progress == ConversionProgress(5uL, 10uL) },
        )
        assertTrue(observed.last() is ConversionState.Completed)
    }

    @Test
    fun `submit succeeds immediately when completed is observed`() = runTest {
        val coordinator = ConversionCoordinator(RecordingExecutor(), ::testBudget, this)
        var resubmitted: Boolean? = null
        backgroundScope.launch(UnconfinedTestDispatcher(testScheduler)) {
            coordinator.state.collect { state ->
                if (state is ConversionState.Completed && resubmitted == null) {
                    resubmitted = coordinator.submit(request)
                }
            }
        }

        assertTrue(coordinator.submit(request))
        advanceUntilIdle()

        assertEquals(true, resubmitted)
    }

    @Test
    fun `submit succeeds immediately when failed is observed`() = runTest {
        val coordinator = ConversionCoordinator(
            RecordingExecutor(failure = FastconvFailure.Io("boom")),
            ::testBudget,
            this,
        )
        var resubmitted: Boolean? = null
        backgroundScope.launch(UnconfinedTestDispatcher(testScheduler)) {
            coordinator.state.collect { state ->
                if (state is ConversionState.Failed && resubmitted == null) {
                    resubmitted = coordinator.submit(request)
                }
            }
        }

        assertTrue(coordinator.submit(request))
        advanceUntilIdle()

        assertEquals(true, resubmitted)
    }

    @Test
    fun `submit succeeds immediately when cancelled is observed`() = runTest {
        val gate = CompletableDeferred<Unit>()
        val coordinator = ConversionCoordinator(RecordingExecutor(gate = gate), ::testBudget, this)
        var resubmitted: Boolean? = null
        backgroundScope.launch(UnconfinedTestDispatcher(testScheduler)) {
            coordinator.state.collect { state ->
                if (state is ConversionState.Cancelled && resubmitted == null) {
                    resubmitted = coordinator.submit(request)
                }
            }
        }

        assertTrue(coordinator.submit(request))
        runCurrent()
        assertTrue(coordinator.cancel())
        gate.complete(Unit)
        advanceUntilIdle()

        assertEquals(true, resubmitted)
    }

    @Test
    fun `budget provider is consulted for every job`() = runTest {
        var calls = 0
        val coordinator = ConversionCoordinator(
            executor = RecordingExecutor(),
            budget = { calls += 1; testBudget() },
            scope = this,
        )
        coordinator.submit(request)
        advanceUntilIdle()
        assertEquals(1, calls)
        coordinator.submit(request)
        advanceUntilIdle()
        assertEquals(2, calls)
    }
}
