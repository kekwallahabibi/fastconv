package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionProgress
import com.fastconv.android.MediaRef
import com.fastconv.android.ui.common.ProgressBarState
import com.fastconv.android.ui.common.resolveProgressBarState
import uniffi.fastconv_ffi.FfiMediaInfo

/** Narrow media family derived from the probe's free-form kind string. */
enum class MediaKind {
    VIDEO,
    IMAGE,
    AUDIO,
    ;

    val label: String
        get() = when (this) {
            VIDEO -> "Video"
            IMAGE -> "Image"
            AUDIO -> "Audio"
        }

    companion object {
        /** Maps the FFI kind; unknown kinds stay null instead of guessing. */
        fun fromFfi(kind: String): MediaKind? = when (kind.trim().lowercase()) {
            "video" -> VIDEO
            "image" -> IMAGE
            "audio" -> AUDIO
            else -> null
        }
    }
}

/** Probe lifecycle of one queued document. */
sealed interface ProbeState {
    data object Pending : ProbeState

    data object Probing : ProbeState

    /**
     * Probe succeeded; carries the source stream codecs from `FfiMediaInfo`
     * so defaults and preflight never have to guess from the container name.
     * Both labels are null when the container exposes no stream codec.
     */
    data class Ready(
        val videoCodec: String? = null,
        val audioCodec: String? = null,
    ) : ProbeState

    data class Failed(val reason: String) : ProbeState
}

/** Per-job lifecycle; the active set is protected from removal and retargeting. */
enum class JobStatus {
    QUEUED,
    STAGING,
    RUNNING,
    COMMITTING,
    COMPLETED,
    FAILED,
    CANCELLED,
    ;

    /** A job the native pipeline is currently working on. */
    val isActive: Boolean
        get() = this == STAGING || this == RUNNING || this == COMMITTING

    val isTerminal: Boolean
        get() = this == COMPLETED || this == FAILED || this == CANCELLED
}

/** Immutable view of one queued conversion. */
data class ConvertJob(
    val id: String,
    val uri: String,
    val displayName: String,
    val kind: MediaKind? = null,
    val sourceFormat: String? = null,
    /** First video stream codec from the probe, when the container has one. */
    val videoCodec: String? = null,
    /** Audio format/codec from the probe, when the file carries audio. */
    val audioCodec: String? = null,
    val width: UInt = 0u,
    val height: UInt = 0u,
    val streams: UInt = 0u,
    val probe: ProbeState = ProbeState.Pending,
    val targetFormat: String? = null,
    /** Source document size from intake, when the provider exposed it. */
    val sourceSizeBytes: Long? = null,
    val status: JobStatus = JobStatus.QUEUED,
    val progress: ConversionProgress = ConversionProgress(),
    val failureReason: String? = null,
    val outputUris: List<String> = emptyList(),
) {
    /** Both dimensions are needed before a resolution is worth showing. */
    val hasResolution: Boolean get() = width > 0u && height > 0u

    /** Running jobs cannot be removed from the queue. */
    val canRemove: Boolean get() = !status.isActive

    /**
     * Running jobs' target format is immutable, and the available targets
     * depend on the probed [MediaKind]: before the probe is ready a late
     * `markProbed` default would silently overwrite the user's choice.
     */
    val canChangeTarget: Boolean get() = !status.isActive && isProbeReady

    val isProbeReady: Boolean get() = probe is ProbeState.Ready

    /**
     * Status the card must show. A failed probe is a failure even though the
     * batch never touched the job: it must never read "Queued", its target is
     * locked and it counts toward the failed files.
     */
    val displayStatus: JobStatus
        get() = if (probe is ProbeState.Failed && !status.isActive) JobStatus.FAILED else status

    /** One-line probe summary: kind, format, resolution and stream count. */
    fun metadataLabel(): String = when (probe) {
        ProbeState.Pending -> "Waiting to read media"
        ProbeState.Probing -> "Reading media…"
        is ProbeState.Failed -> probe.reason
        is ProbeState.Ready -> listOfNotNull(
            kind?.label,
            sourceFormat?.uppercase()?.takeIf { it.isNotBlank() },
            videoCodec?.uppercase()?.takeIf {
                it.isNotBlank() && !it.equals(sourceFormat, true)
            },
            audioCodec?.uppercase()?.takeIf {
                it.isNotBlank() &&
                    !it.equals(sourceFormat, true) &&
                    !it.equals(videoCodec, true)
            },
            if (hasResolution) "$width × $height" else null,
            if (streams > 0u) "$streams stream${if (streams == 1u) "" else "s"}" else null,
        ).joinToString(" · ")
    }

    /** Determinate completion in `1..100`, or null for indeterminate progress. */
    fun progressPercent(): UInt? = if (status == JobStatus.RUNNING) progress.percentOrNull() else null

    /**
     * Human status line. A determinate job never renders `Running 0%`: the
     * percentage is only produced when at least one unit of work completed and
     * the total is known, and it is clamped to `1..100`.
     */
    fun statusLabel(): String = when (displayStatus) {
        JobStatus.QUEUED -> "Queued"
        JobStatus.STAGING -> "Preparing…"
        JobStatus.RUNNING -> {
            val percent = progressPercent()
            when {
                percent != null -> "Running $percent%"
                progress.total == null && progress.completed > 0uL ->
                    "Processing (${progress.completed})"
                else -> "Running…"
            }
        }
        JobStatus.COMMITTING -> "Saving…"
        JobStatus.COMPLETED -> "Done"
        JobStatus.FAILED -> "Failed"
        JobStatus.CANCELLED -> "Cancelled"
    }

    /**
     * True only while active work has no fraction to show. A known total with
     * zero completed units is determinate `0f`, never indeterminate: the bar
     * resolver is the single source of truth, so this flag can never diverge
     * from what the card renders.
     */
    val isIndeterminate: Boolean
        get() = progressBarState() is ProgressBarState.AnimateIndeterminate

    /**
     * Progress bar model for this job, resolved from [displayStatus] so a
     * failed probe reads as the failure it is. STAGING/RUNNING/COMMITTING are
     * active phases — the pipeline is doing real disk/encode/commit work — so
     * they animate, determinate whenever [ConversionProgress.fraction]
     * exists (including `0f` at zero completed) and indeterminate only when
     * no total is known. QUEUED is a still line at `0f`; COMPLETED a still
     * line at `1f`; FAILED/CANCELLED still lines at `0f`, never animating.
     */
    fun progressBarState(): ProgressBarState {
        val stillFraction = if (displayStatus == JobStatus.COMPLETED) 1f else 0f
        return resolveProgressBarState(
            isActive = displayStatus.isActive,
            fraction = progress.fraction,
            stillFraction = stillFraction,
        )
    }
}

/** Deterministic percentage shared by job cards and the top-bar pill. */
fun ConversionProgress.percentOrNull(): UInt? {
    val knownTotal = total?.takeIf { it > 0uL } ?: return null
    if (completed == 0uL) return null
    return ((completed * 100uL) / knownTotal).coerceIn(1uL, 100uL).toUInt()
}

/** Filter chips shown above the queue. */
enum class ConvertFilter {
    ALL,
    VIDEO,
    IMAGES,
    AUDIO,
    ;

    fun matches(job: ConvertJob): Boolean = when (this) {
        ALL -> true
        VIDEO -> job.kind == MediaKind.VIDEO
        IMAGES -> job.kind == MediaKind.IMAGE
        AUDIO -> job.kind == MediaKind.AUDIO
    }
}

/** Normalized queue: order lives once in [orderedIds], data in [jobsById]. */
data class ConvertQueueState(
    val orderedIds: List<String> = emptyList(),
    val jobsById: Map<String, ConvertJob> = emptyMap(),
) {
    val jobs: List<ConvertJob> get() = orderedIds.mapNotNull(jobsById::get)

    fun job(id: String): ConvertJob? = jobsById[id]
}

/** Batch runner lifecycle. */
enum class ConvertBatchState {
    IDLE,
    RUNNING,
    CANCELLING,
}

/** Tonal intent of the top-bar queue pill, mapped to [StatusTone] by the UI. */
enum class QueueStatusTone {
    NEUTRAL,
    INFO,
    SUCCESS,
    WARNING,
    ERROR,
}

/** Derived status of the whole queue, independent of the active filter. */
data class QueueStatusSummary(
    val totalFiles: Int,
    val visibleFiles: Int,
    val activeFiles: Int,
    val runningPercent: UInt?,
    val failedFiles: Int,
    val completedFiles: Int,
) {
    val tone: QueueStatusTone
        get() = when {
            failedFiles > 0 -> QueueStatusTone.ERROR
            activeFiles > 0 -> QueueStatusTone.INFO
            totalFiles > 0 && completedFiles == totalFiles -> QueueStatusTone.SUCCESS
            totalFiles > 0 -> QueueStatusTone.NEUTRAL
            else -> QueueStatusTone.NEUTRAL
        }
}

/** Everything the Convert screen renders, derived from one snapshot. */
data class ConvertScreenState(
    val queue: ConvertQueueState = ConvertQueueState(),
    val filter: ConvertFilter = ConvertFilter.ALL,
    val batch: ConvertBatchState = ConvertBatchState.IDLE,
    val outputTarget: MediaRef? = null,
    /** Label of the automatic target when no explicit one is picked. */
    val automaticOutputLabel: String? = null,
    val options: ConvertOptions = ConvertOptions(),
    /**
     * True when a visible or queued video job targets an audio-extraction
     * format. Derived in the ViewModel because it needs the compiled
     * capabilities; kept on the state so the screen renders one banner.
     */
    val hasAudioExtractionWarning: Boolean = false,
) {
    val jobs: List<ConvertJob> get() = queue.jobs

    val visibleJobs: List<ConvertJob> get() = jobs.filter(filter::matches)

    val counts: Map<ConvertFilter, Int>
        get() = ConvertFilter.entries.associateWith { candidate -> jobs.count(candidate::matches) }

    val activeJobs: List<ConvertJob> get() = jobs.filter { it.status.isActive }

    val primaryJob: ConvertJob? get() = activeJobs.firstOrNull()

    val runningPercent: UInt? get() = primaryJob?.progressPercent()

    val statusSummary: QueueStatusSummary
        get() = QueueStatusSummary(
            totalFiles = jobs.size,
            visibleFiles = visibleJobs.size,
            activeFiles = activeJobs.size,
            runningPercent = runningPercent,
            // Probe failures count as failed files too: they are visible
            // failures, not queued work.
            failedFiles = jobs.count { it.displayStatus == JobStatus.FAILED },
            completedFiles = jobs.count { it.status == JobStatus.COMPLETED },
        )

    val canStart: Boolean
        get() = batch == ConvertBatchState.IDLE &&
            (outputTarget != null || automaticOutputLabel != null) &&
            jobs.any { it.status == JobStatus.QUEUED && it.isProbeReady }

    val canCancel: Boolean get() = batch != ConvertBatchState.IDLE || activeJobs.isNotEmpty()

    /** Dock pills and job targets lock while a batch snapshot is running. */
    val controlsEnabled: Boolean get() = !canCancel

    /** Primary dock segment text. */
    val primaryActionLabel: String
        get() = if (canCancel) {
            "Cancel"
        } else {
            "Convert (${jobs.count { it.status == JobStatus.QUEUED && it.isProbeReady }})"
        }
}

/**
 * Pure reducer behind [ConvertViewModel.state]; keeping it a function makes
 * the "never stale across filter switches" guarantee directly testable.
 */
fun convertScreenState(
    queue: ConvertQueueState,
    filter: ConvertFilter,
    batch: ConvertBatchState,
    outputTarget: MediaRef?,
    options: ConvertOptions,
): ConvertScreenState = ConvertScreenState(
    queue = queue,
    filter = filter,
    batch = batch,
    outputTarget = outputTarget,
    options = options,
)

/** Maps a probe result onto the queue model without touching Android types. */
fun ConvertJob.withProbe(info: FfiMediaInfo, targetFormat: String?): ConvertJob {
    val kind = MediaKind.fromFfi(info.kind)
    return if (kind == null) {
        copy(
            probe = ProbeState.Failed("unsupported media kind: ${info.kind}"),
        )
    } else {
        copy(
            kind = kind,
            sourceFormat = info.format,
            videoCodec = info.videoCodec?.trim()?.takeIf { it.isNotEmpty() },
            audioCodec = info.audioCodec?.trim()?.takeIf { it.isNotEmpty() },
            width = info.width,
            height = info.height,
            streams = info.streams,
            probe = ProbeState.Ready(
                videoCodec = info.videoCodec?.trim()?.takeIf { it.isNotEmpty() },
                audioCodec = info.audioCodec?.trim()?.takeIf { it.isNotEmpty() },
            ),
            targetFormat = targetFormat,
        )
    }
}

/**
 * Progress a job card may render: failed/cancelled jobs show exactly `0f`
 * (never their last ~60% as a red wavy bar), completed jobs show `1f`.
 */
fun ConvertJob.displayProgressFraction(): Float = when (status) {
    JobStatus.COMPLETED -> 1f
    JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.QUEUED -> 0f
    JobStatus.STAGING, JobStatus.RUNNING, JobStatus.COMMITTING -> progress.fraction ?: 0f
}
