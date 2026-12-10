package com.fastconv.android

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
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
            val job = scope.launch { runJob(request) }
            activeJob = job
            job.invokeOnCompletion {
                synchronized(lock) {
                    if (activeJob === job) activeJob = null
                }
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

    private suspend fun runJob(request: ConversionRequest) {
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
        try {
            val outcome = executor.execute(request, budget(), observer) { phase ->
                mutableState.value = when (phase) {
                    ExecutionPhase.STAGING -> ConversionState.Staging(request)
                    ExecutionPhase.RUNNING -> ConversionState.Running(request)
                    ExecutionPhase.COMMITTING -> ConversionState.Committing(request)
                }
            }
            mutableState.value = ConversionState.Completed(request, outcome)
        } catch (cancelled: CancellationException) {
            mutableState.value = ConversionState.Cancelled(request)
            throw cancelled
        } catch (failure: FastconvFailure) {
            mutableState.value = if (failure is FastconvFailure.Cancelled) {
                ConversionState.Cancelled(request)
            } else {
                ConversionState.Failed(request, failure)
            }
        } catch (io: IOException) {
            mutableState.value = ConversionState.Failed(
                request,
                FastconvFailure.Io(io.message ?: io.toString()),
            )
        } catch (error: Exception) {
            mutableState.value = ConversionState.Failed(
                request,
                FastconvFailure.Unexpected(error.message ?: error.toString()),
            )
        }
    }
}
