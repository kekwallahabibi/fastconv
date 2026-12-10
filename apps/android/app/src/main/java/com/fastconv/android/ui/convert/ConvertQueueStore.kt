package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionProgress
import com.fastconv.android.ConversionOutcome
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import uniffi.fastconv_ffi.FfiMediaInfo

/**
 * Normalized, single-writer queue store.
 *
 * Order is stored once in [ConvertQueueState.orderedIds] and job data once in
 * [ConvertQueueState.jobsById], so a status update can never desynchronize a
 * duplicate copy. Every mutation re-checks the running-job invariants: an
 * active job cannot be removed and its target format cannot change.
 */
class ConvertQueueStore(initial: ConvertQueueState = ConvertQueueState()) {

    private val lock = Any()
    private val mutableState = MutableStateFlow(initial)

    val state: StateFlow<ConvertQueueState> = mutableState.asStateFlow()

    val current: ConvertQueueState get() = mutableState.value

    fun add(job: ConvertJob): Boolean = mutate { queue ->
        if (queue.jobsById.containsKey(job.id)) return@mutate null
        queue.copy(
            orderedIds = queue.orderedIds + job.id,
            jobsById = queue.jobsById + (job.id to job),
        )
    }

    /** Removes a job unless it is actively converting. */
    fun remove(id: String): Boolean = mutate { queue ->
        val job = queue.jobsById[id] ?: return@mutate null
        if (!job.canRemove) return@mutate null
        queue.copy(
            orderedIds = queue.orderedIds - id,
            jobsById = queue.jobsById - id,
        )
    }

    fun markProbing(id: String): Boolean = updateJob(id) {
        if (it.probe is ProbeState.Probing) it else it.copy(probe = ProbeState.Probing)
    }

    fun markProbeFailed(id: String, reason: String): Boolean = updateJob(id) {
        it.copy(probe = ProbeState.Failed(reason))
    }

    /** Stores a successful probe and its smart default target. */
    fun markProbed(id: String, info: FfiMediaInfo, targetFormat: String?): Boolean =
        updateJob(id) { it.withProbe(info, targetFormat) }

    /** A job can only be retargeted while it is not actively converting. */
    fun setTarget(id: String, format: String?): Boolean = updateJob(id) { job ->
        when {
            !job.canChangeTarget -> job
            // Applying the current target again (sheet Apply, global Apply)
            // must not drop a completed job's result.
            job.targetFormat == format -> job
            // Retargeting a finished job must not keep its old output around:
            // the stored URIs would no longer match targetFormat (wrong MIME
            // type for Open/Share). Put it back in the queue instead.
            job.status == JobStatus.COMPLETED -> job.copy(
                targetFormat = format,
                status = JobStatus.QUEUED,
                progress = ConversionProgress(),
                failureReason = null,
                outputUris = emptyList(),
            )
            else -> job.copy(targetFormat = format)
        }
    }

    /** Marks the job dispatched to the driver. */
    fun markDispatched(id: String): Boolean = updateJob(id) { job ->
        if (job.status.isActive) job else job.copy(
            status = JobStatus.STAGING,
            progress = ConversionProgress(),
            failureReason = null,
        )
    }

    fun markPhase(id: String, status: JobStatus): Boolean = updateJob(id) { job ->
        when {
            !status.isActive -> job
            job.status.isTerminal -> job
            else -> job.copy(status = status)
        }
    }

    fun markProgress(id: String, progress: ConversionProgress): Boolean = updateJob(id) { job ->
        if (job.status == JobStatus.RUNNING || job.status == JobStatus.STAGING) {
            job.copy(status = JobStatus.RUNNING, progress = progress)
        } else {
            job
        }
    }

    fun markCompleted(id: String, outcome: ConversionOutcome): Boolean = updateJob(id) { job ->
        job.copy(
            status = JobStatus.COMPLETED,
            outputUris = outcome.outputUris,
            failureReason = null,
        )
    }

    fun markFailed(id: String, reason: String): Boolean = updateJob(id) { job ->
        job.copy(status = JobStatus.FAILED, failureReason = reason)
    }

    fun markCancelled(id: String): Boolean = updateJob(id) { job ->
        job.copy(status = JobStatus.CANCELLED)
    }

    /**
     * Moves a terminal job, or one whose probe failed, back to the queue for
     * another attempt. A failed probe restarts from [ProbeState.Pending] so the
     * coordinator can probe the document again.
     */
    fun requeue(id: String): Boolean = updateJob(id) { job ->
        when {
            job.probe is ProbeState.Failed -> job.copy(
                probe = ProbeState.Pending,
                status = JobStatus.QUEUED,
                progress = ConversionProgress(),
                failureReason = null,
                outputUris = emptyList(),
            )
            !job.status.isTerminal -> job
            else -> job.copy(
                status = JobStatus.QUEUED,
                progress = ConversionProgress(),
                failureReason = null,
                outputUris = emptyList(),
            )
        }
    }

    private fun updateJob(id: String, transform: (ConvertJob) -> ConvertJob): Boolean {
        var changed = false
        mutate { queue ->
            val job = queue.jobsById[id] ?: return@mutate null
            val updated = transform(job)
            if (updated == job) return@mutate null
            changed = true
            queue.copy(jobsById = queue.jobsById + (id to updated))
        }
        return changed
    }

    private fun mutate(transform: (ConvertQueueState) -> ConvertQueueState?): Boolean {
        synchronized(lock) {
            val current = mutableState.value
            val next = transform(current) ?: return false
            if (next == current) return false
            mutableState.value = next
            return true
        }
    }
}
