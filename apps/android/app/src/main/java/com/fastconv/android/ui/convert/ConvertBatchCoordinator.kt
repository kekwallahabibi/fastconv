package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionRequest
import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionState
import com.fastconv.android.FastconvFailure
import com.fastconv.android.MediaRef
import com.fastconv.android.data.ConvertJobDraft
import com.fastconv.android.sanitizeDisplayName
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/**
 * Drives media intake, probing and sequential batch execution.
 *
 * Deliberately free of Android and Compose types: it takes a
 * [CoroutineScope], a [MediaProber] and a [ConversionExecutionDriver], so every
 * branch runs on a `TestDispatcher` without framework mocks. [ConvertViewModel]
 * is only the lifecycle adapter around it.
 *
 * Driver states are correlated by their [ConversionState.request]: a retained
 * terminal state from the previous job can never be replayed onto the next one.
 */
class ConvertBatchCoordinator(
    private val scope: CoroutineScope,
    private val prober: MediaProber,
    private val driver: ConversionExecutionDriver,
    private val store: ConvertQueueStore,
    private val capabilities: () -> FfiCompiledCapabilities,
    private val targetProvider: (ConvertJob) -> MediaRef? = { null },
    private val optionsProvider: () -> ConvertOptions = { ConvertOptions() },
    private val onCompleted: (ConvertJob, ConversionRequest, ConversionOutcome) -> Unit =
        { _, _, _ -> },
    private val newJobId: () -> String = { UUID.randomUUID().toString() },
) {

    private val lock = Any()
    private val probeJobs = mutableMapOf<String, Job>()
    // A large multi-document selection must never open an unbounded number of
    // SAF descriptors at once: each probe holds one permit while it reads.
    private val probeSemaphore = Semaphore(permits = MAX_CONCURRENT_PROBES)
    private val mutableBatch = MutableStateFlow(ConvertBatchState.IDLE)

    val batch: StateFlow<ConvertBatchState> = mutableBatch.asStateFlow()

    private var batchJob: Job? = null
    private var cancelRequested = false
    private var activeJobId: String? = null

    /**
     * Accepts documents, deduplicated against the queue and each other, then
     * probes them asynchronously. Returns the ids actually enqueued.
     */
    fun enqueueMedia(items: List<IntakeMedia>): List<String> {
        val accepted = MediaIntakePlanner.accept(items, store.current.jobs.map { it.uri })
        val ids = mutableListOf<String>()
        for (item in accepted) {
            val job = ConvertJob(
                id = newJobId(),
                uri = item.uri,
                displayName = sanitizeDisplayName(
                    item.displayName ?: item.uri.substringAfterLast('/'),
                    "media",
                ),
                sourceSizeBytes = item.sizeBytes,
            )
            if (!store.add(job)) continue
            ids += job.id
            launchProbe(job.id)
        }
        return ids
    }

    /**
     * Restores queued jobs persisted before process death. Each job keeps its
     * saved target format (when this build still supports it) and is probed
     * again so codec metadata and defaults are fresh for this process.
     */
    fun restoreJobs(drafts: List<ConvertJobDraft>): List<String> {
        val existingUris = store.current.jobs.map { it.uri }.toSet()
        val ids = mutableListOf<String>()
        for (draft in drafts) {
            if (draft.uri.isBlank() || draft.uri in existingUris) continue
            val id = draft.id.takeIf { it.isNotBlank() && store.current.job(it) == null }
                ?: newJobId()
            val job = ConvertJob(
                id = id,
                uri = draft.uri,
                displayName = sanitizeDisplayName(draft.displayName, "media"),
                targetFormat = draft.targetFormat,
                sourceSizeBytes = draft.sourceSizeBytes,
            )
            if (!store.add(job)) continue
            ids += id
            launchProbe(id)
        }
        return ids
    }

    private fun launchProbe(jobId: String) {
        // LAZY + start() closes the race where an eagerly running probe
        // removes itself from the map before it was inserted.
        val probeJob = scope.launch(start = CoroutineStart.LAZY) { probe(jobId) }
        synchronized(lock) { probeJobs[jobId] = probeJob }
        probeJob.start()
    }

    /** Removes a queued job and cancels its in-flight probe. */
    fun remove(id: String): Boolean {
        val removed = store.remove(id)
        if (removed) {
            val probeJob = synchronized(lock) { probeJobs.remove(id) }
            probeJob?.cancel()
        }
        return removed
    }

    fun setTarget(id: String, format: String?): Boolean {
        val job = store.current.job(id) ?: return false
        if (format != null && !isTargetSupported(job.kind, format)) return false
        return store.setTarget(id, format)
    }

    /** Applies a target format to every job that supports it and may change it. */
    fun setTargetForAll(format: String): Int {
        var applied = 0
        store.current.jobs.forEach { job ->
            if (!job.canChangeTarget || !isTargetSupported(job.kind, format)) return@forEach
            if (store.setTarget(job.id, format)) applied += 1
        }
        return applied
    }

    private fun isTargetSupported(kind: MediaKind?, format: String): Boolean =
        TargetFormatResolver.optionsFor(kind, capabilities()).any { it.id == format }

    fun startBatch(): Boolean {
        synchronized(lock) {
            if (batchJob?.isActive == true) return false
            cancelRequested = false
            mutableBatch.value = ConvertBatchState.RUNNING
            batchJob = scope.launch { runBatch() }
            return true
        }
    }

    /**
     * Requests cancellation. The active job is marked cancelled when the
     * driver reports its terminal state; untouched jobs stay queued.
     */
    fun cancelBatch(): Boolean {
        val active = synchronized(lock) {
            if (batchJob?.isActive != true) return false
            cancelRequested = true
            mutableBatch.value = ConvertBatchState.CANCELLING
            true
        }
        if (active) driver.cancel()
        return active
    }

    /**
     * Sequential batch loop: one job at a time, failures recorded and skipped,
     * cancellation stops further dispatches.
     */
    suspend fun runBatch() {
        synchronized(lock) { mutableBatch.value = ConvertBatchState.RUNNING }
        // Snapshot the batch configuration once: options and output targets
        // are locked for the whole run, so a mid-batch UI edit (the dock is
        // disabled too) can never retarget a later job with half-new settings.
        val batchOptions = optionsProvider()
        val batchTargets: Map<String, MediaRef> = store.current.jobs
            .filter { it.status == JobStatus.QUEUED && it.isProbeReady }
            .mapNotNull { job -> targetProvider(job)?.let { job.id to it } }
            .toMap()
        try {
            while (true) {
                if (isCancellationRequested()) break
                val next = store.current.jobs.firstOrNull { job ->
                    job.status == JobStatus.QUEUED && job.isProbeReady
                } ?: break
                val target = batchTargets[next.id]
                if (target == null) {
                    // Nothing can be written without a target: stop the batch
                    // and leave the jobs queued so they run once one is picked,
                    // instead of failing every one of them in a row.
                    break
                }
                val capabilities = capabilities()
                val request = ConversionRequestFactory.create(
                    job = next,
                    target = target,
                    capabilities = capabilities,
                    options = batchOptions,
                )
                if (request == null) {
                    store.markFailed(
                        next.id,
                        ConversionRequestFactory.userFacingError(next, capabilities, batchOptions)
                            ?: "Unsupported format or incompatible options",
                    )
                    continue
                }
                synchronized(lock) { activeJobId = next.id }
                store.markDispatched(next.id)
                // The driver keeps its last state; a retry or re-run of an
                // identical request must not mistake that retained terminal
                // state for this run's result. Reference identity separates
                // the stale instance from any freshly emitted one.
                val priorState = driver.state.value
                if (!driver.start(request)) {
                    store.markFailed(next.id, "Conversion could not be started")
                    synchronized(lock) { activeJobId = null }
                    continue
                }
                // A cancel that raced with start() may have found no active job;
                // deliver it again now that the driver owns this request.
                if (isCancellationRequested()) driver.cancel()
                val terminal = awaitTerminal(request, priorState)
                when (terminal) {
                    is ConversionState.Completed -> {
                        store.markCompleted(next.id, terminal.outcome)
                        // History is best effort: its failure must never abort
                        // the remaining batch or the completed job.
                        try {
                            onCompleted(
                                store.current.job(next.id) ?: next,
                                request,
                                terminal.outcome,
                            )
                        } catch (cancellation: CancellationException) {
                            throw cancellation
                        } catch (_: Exception) {
                            // Recorded as completed already; nothing else to do.
                        }
                    }
                    is ConversionState.Failed -> store.markFailed(
                        next.id,
                        terminal.failure.userMessage,
                    )
                    is ConversionState.Cancelled -> {
                        store.markCancelled(next.id)
                        synchronized(lock) { activeJobId = null }
                        break
                    }
                    else -> store.markFailed(next.id, "Conversion ended without a result")
                }
                synchronized(lock) { activeJobId = null }
            }
        } finally {
            synchronized(lock) {
                activeJobId = null
                cancelRequested = false
                mutableBatch.value = ConvertBatchState.IDLE
            }
        }
    }

    private suspend fun probe(id: String) {
        store.markProbing(id)
        val job = store.current.job(id) ?: return
        // A requeue may replace this probe in [probeJobs] while it is still
        // finishing; only the entry that is still ours may be removed.
        val probeJob = currentCoroutineContext().job
        try {
            probeSemaphore.withPermit {
                val info = prober.probe(job.uri, job.displayName)
                val kind = MediaKind.fromFfi(info.kind)
                // A restored job keeps its saved target when this build still
                // supports it; otherwise the smart (non-no-op) default wins.
                val restoredTarget = job.targetFormat?.takeIf { format ->
                    TargetFormatResolver.optionsFor(kind, capabilities())
                        .any { it.id == format }
                }
                val target = restoredTarget ?: TargetFormatResolver.defaultTargetFor(
                    kind = kind,
                    sourceFormat = info.format,
                    displayName = job.displayName,
                    capabilities = capabilities(),
                    sourceVideoCodec = info.videoCodec,
                    sourceAudioCodec = info.audioCodec,
                )
                store.markProbed(id, info, target)
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: FastconvFailure) {
            store.markProbeFailed(id, failure.userMessage)
        } catch (error: Exception) {
            store.markProbeFailed(
                id,
                FastconvFailure.sanitizeUserMessage(error.message ?: error.toString()),
            )
        } finally {
            synchronized(lock) {
                if (probeJobs[id] === probeJob) probeJobs.remove(id)
            }
        }
    }

    /**
     * Waits for the terminal state that belongs to [request] while forwarding
     * phases and progress to the store.
     *
     * [priorState] is the driver value from before this dispatch: an equal but
     * retained emission (`===`) is ignored, so an identical re-dispatched
     * request never replays the previous run's Completed/Failed/Cancelled. The
     * progress collector is UNDISPATCHED so a terminal emitted synchronously by
     * `start` is observed instead of lost.
     */
    private suspend fun awaitTerminal(request: ConversionRequest, priorState: ConversionState) =
        coroutineScope {
            var cancelRedelivered = false
            val updates = launch(start = CoroutineStart.UNDISPATCHED) {
                driver.state.collect { state ->
                    if (state === priorState) return@collect
                    if (state.request != request) return@collect
                    val id = synchronized(lock) { activeJobId } ?: return@collect
                    when (state) {
                        is ConversionState.Staging -> store.markPhase(id, JobStatus.STAGING)
                        is ConversionState.Running -> store.markProgress(id, state.progress)
                        is ConversionState.Committing -> store.markPhase(id, JobStatus.COMMITTING)
                        else -> Unit
                    }
                    // A cancel that arrived in the start window found no active
                    // driver job. Re-deliver it once as soon as this request is
                    // active so it is never lost.
                    if (state.isActive && isCancellationRequested() && !cancelRedelivered) {
                        cancelRedelivered = true
                        driver.cancel()
                    }
                }
            }
            try {
                driver.state.first { state ->
                    state !== priorState && state.request == request && state.isTerminal
                }
            } finally {
                updates.cancel()
            }
        }

    /**
     * Puts a failed or cancelled job back in the queue for another attempt.
     * A job whose probe failed has nothing to convert yet, so its probe is
     * restarted instead of leaving it stuck in the queue.
     */
    fun requeue(id: String): Boolean {
        val probeFailed = store.current.job(id)?.probe is ProbeState.Failed
        if (!store.requeue(id)) return false
        if (probeFailed) {
            val probeJob = scope.launch(start = CoroutineStart.LAZY) { probe(id) }
            val previous = synchronized(lock) { probeJobs.put(id, probeJob) }
            previous?.cancel()
            probeJob.start()
        }
        return true
    }

    private fun isCancellationRequested(): Boolean = synchronized(lock) { cancelRequested }

    private companion object {
        const val MAX_CONCURRENT_PROBES = 4
    }
}
