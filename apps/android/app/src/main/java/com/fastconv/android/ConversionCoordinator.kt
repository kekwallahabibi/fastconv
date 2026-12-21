package com.fastconv.android

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import uniffi.fastconv_ffi.FfiResourceBudget
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Lifecycle of one conversion. The transition graph is enforced by
 * [ConversionCoordinator] and rendered by the foreground service:
 *
 * `Idle -> Staging -> Running -> Committing -> Completed`
 *
 * with `Cancelled`/`Failed` reachable from any active phase. Jobs routed over
 * direct descriptors skip `Staging`/`Committing`: nothing is staged and the
 * native side writes the target itself, so no separate write-back exists.
 */
sealed interface ConversionState {
    data object Idle : ConversionState

    data class Staging(val request: ConversionRequest) : ConversionState

    data class Running(
        val request: ConversionRequest,
        val progress: ConversionProgress = ConversionProgress(),
    ) : ConversionState

    data class Committing(val request: ConversionRequest) : ConversionState

    data class Completed(
        val request: ConversionRequest,
        val outcome: ConversionOutcome,
    ) : ConversionState

    data class Cancelled(val request: ConversionRequest) : ConversionState

    data class Failed(
        val request: ConversionRequest,
        val failure: FastconvFailure,
    ) : ConversionState
}

/**
 * Owns a single conversion job at a time: submits it on a coroutine scope,
 * folds executor phases and native progress into [state], and exposes
 * cancellation. The foreground service and the UI share one instance (and
 * therefore one [StateFlow]).
 */
class ConversionCoordinator(
    private val executor: ConversionMediaExecutor,
    private val budget: () -> FfiResourceBudget,
    private val scope: CoroutineScope,
    initialState: MutableStateFlow<ConversionState> = MutableStateFlow(ConversionState.Idle),
    /** Called once per successful run, after the terminal state is visible. */
    private val onCompleted: (ConversionRequest, ConversionOutcome) -> Unit = { _, _ -> },
    /**
     * Called exactly once for every terminal state (Completed/Cancelled/
     * Failed) at the moment it is published. Terminal-state observers that
     * must not miss an event (diagnostics) use this instead of collecting the
     * conflating [state] flow.
     */
    private val onTerminal: (ConversionState) -> Unit = {},
) {
    private val mutableState: MutableStateFlow<ConversionState> = initialState

    val state: StateFlow<ConversionState> = mutableState.asStateFlow()

    private val cancelRequested = AtomicBoolean(false)
    private val lock = Any()
    private var activeJob: Job? = null

    /** Starts [request]; returns false when another job is still active. */
    fun submit(request: ConversionRequest): Boolean {
        synchronized(lock) {
            if (activeJob?.isActive == true) return false
            cancelRequested.set(false)
            mutableState.value = ConversionState.Staging(request)
            // LAZY + start() keeps [activeJob] assigned before the coroutine can
            // run: an eager launch on an immediate dispatcher could complete and
            // clear the slot before it was stored here.
            val job = scope.launch(start = CoroutineStart.LAZY) { runJob(request) }
            activeJob = job
            // Safety net only: runJob clears the slot through complete() before
            // publishing a terminal state. This covers abnormal cancellation.
            job.invokeOnCompletion {
                var published: ConversionState? = null
                synchronized(lock) {
                    if (activeJob === job) {
                        activeJob = null
                        // The coroutine can be cancelled while it is still
                        // waiting for dispatch: runJob never starts, so its
                        // finally cannot publish a terminal state. Do it here
                        // instead, under the same identity guard.
                        when (mutableState.value) {
                            is ConversionState.Staging,
                            is ConversionState.Running,
                            is ConversionState.Committing ->
                                ConversionState.Cancelled(request).also {
                                    mutableState.value = it
                                    published = it
                                }
                            else -> Unit
                        }
                    }
                }
                published?.let(onTerminal)
            }
            if (!job.start()) {
                // The scope was already cancelled: the body never runs, so the
                // finally safety net cannot fire. Publish a terminal state so
                // observers never wait on a Staging state forever.
                complete(job, ConversionState.Cancelled(request))
                return false
            }
            return true
        }
    }

    /**
     * Clears a terminal state left behind by a previous service instance.
     * Never touches an active job: only this coordinator mutates [state].
     */
    fun resetIfTerminal() {
        synchronized(lock) {
            if (activeJob?.isActive == true) return
            when (mutableState.value) {
                is ConversionState.Completed,
                is ConversionState.Cancelled,
                is ConversionState.Failed -> mutableState.value = ConversionState.Idle
                else -> Unit
            }
        }
    }

    /** Requests cooperative cancellation; false when no job is active. */
    fun cancel(): Boolean {
        synchronized(lock) {
            val job = activeJob ?: return false
            if (!job.isActive) return false
            cancelRequested.set(true)
            return true
        }
    }

    /**
     * Publishes a terminal [state] for [job] exactly once. The active slot is
     * cleared BEFORE the state becomes visible, so the instant any observer
     * sees Completed/Failed/Cancelled an immediate follow-up [submit] is
     * guaranteed to be accepted. A later duplicate report for the same job
     * (the invokeOnCompletion safety net already published it) is ignored:
     * [onTerminal] must fire once per submission. [onTerminal] runs after the
     * publication, outside the lock, so a conflating collector cannot lose it.
     */
    private fun complete(job: Job, state: ConversionState) {
        var published = false
        synchronized(lock) {
            if (activeJob === job) {
                activeJob = null
                mutableState.value = state
                published = true
            }
        }
        if (published) onTerminal(state)
    }

    private suspend fun runJob(request: ConversionRequest) {
        // The job running this coroutine is exactly the one stored in
        // [activeJob] by submit(); complete() uses the identity to avoid
        // clearing a newer submission.
        val job = currentCoroutineContext().job
        val observer = object : ConversionObserver {
            override fun onProgress(completed: ULong, total: ULong?) {
                mutableState.update { current ->
                    if (current is ConversionState.Running && current.request == request) {
                        current.copy(progress = ConversionProgress(completed, total))
                    } else {
                        current
                    }
                }
            }

            override fun isCancelled(): Boolean = cancelRequested.get()
        }
        var completed: ConversionOutcome? = null
        try {
            val outcome = executor.execute(request, budget(), observer) { phase ->
                mutableState.value = when (phase) {
                    ExecutionPhase.STAGING -> ConversionState.Staging(request)
                    ExecutionPhase.RUNNING -> ConversionState.Running(request)
                    ExecutionPhase.COMMITTING -> ConversionState.Committing(request)
                }
            }
            complete(job, ConversionState.Completed(request, outcome))
            completed = outcome
        } catch (cancelled: CancellationException) {
            complete(job, ConversionState.Cancelled(request))
            throw cancelled
        } catch (failure: FastconvFailure) {
            complete(
                job,
                if (failure is FastconvFailure.Cancelled) {
                    ConversionState.Cancelled(request)
                } else {
                    ConversionState.Failed(request, failure)
                },
            )
        } catch (io: IOException) {
            complete(
                job,
                ConversionState.Failed(
                    request,
                    FastconvFailure.Io(io.message ?: io.toString()),
                ),
            )
        } catch (error: Exception) {
            complete(
                job,
                ConversionState.Failed(
                    request,
                    FastconvFailure.Unexpected(error.message ?: error.toString()),
                ),
            )
        } finally {
            var published: ConversionState? = null
            synchronized(lock) {
                // Only an Error (e.g. OutOfMemoryError) can leave the slot
                // active here: every handled path calls complete(). Publish a
                // terminal state so an awaitTerminal observer never hangs.
                if (activeJob === job) {
                    activeJob = null
                    ConversionState.Failed(
                        request,
                        FastconvFailure.Unexpected("conversion ended without a terminal state"),
                    ).also {
                        mutableState.value = it
                        published = it
                    }
                }
            }
            published?.let(onTerminal)
        }
        // Outside the conversion try/catch: a history-write failure must never
        // turn an already published Completed state into Failed.
        completed?.let { outcome ->
            try {
                onCompleted(request, outcome)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                // The conversion itself succeeded; only the history record failed.
            }
        }
    }
}
