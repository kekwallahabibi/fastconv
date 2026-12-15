package com.fastconv.android.ui.common

import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionProgress
import com.fastconv.android.ConversionRequest
import com.fastconv.android.ConversionState

/**
 * Run lifecycle shared by the Frames and Stack workspaces, derived from the
 * coordinator's [ConversionState]. The sealed set keeps "completed without an
 * outcome" or "running without progress" unrepresentable in the UI.
 */
sealed interface WorkspaceRunState {
    data object Idle : WorkspaceRunState

    data class Running(val progress: ConversionProgress = ConversionProgress()) :
        WorkspaceRunState

    /** Keeps the submitted request so the card opens the run's own target. */
    data class Completed(
        val request: ConversionRequest,
        val outcome: ConversionOutcome,
    ) : WorkspaceRunState

    data class Failed(val reason: String) : WorkspaceRunState

    data object Cancelled : WorkspaceRunState

    val isRunning: Boolean get() = this is Running
}

/**
 * Pure rendering model for a wavy progress bar, resolved once from the real
 * job/run state — never from composable presence or elapsed time.
 *
 * Determinate-first: whenever a fraction exists the bar is determinate
 * (including `0f` when nothing has completed yet), and indeterminate is only
 * reachable while active work reports no total. Active phases (staging,
 * running, committing / workspace [Running]) animate; queued/idle and every
 * terminal state (completed, failed, cancelled) are still.
 */
sealed interface ProgressBarState {
    /** True only while active work is in flight. */
    val animate: Boolean

    /** Determinate completion in `0..1`; null exactly when indeterminate. */
    val fraction: Float?

    /** Animating wave at a known fraction (moving wave while playing). */
    data class AnimateDeterminate(override val fraction: Float) : ProgressBarState {
        init {
            require(fraction.isFinite() && fraction in 0f..1f) {
                "animate determinate fraction must be finite and in 0..1, was $fraction"
            }
        }

        override val animate: Boolean = true
    }

    /** Animating wave with no known fraction; active work without a total. */
    data object AnimateIndeterminate : ProgressBarState {
        override val animate: Boolean = true
        override val fraction: Float? = null
    }

    /** Settled straight line at a known fraction (amplitude 0, snapped). */
    data class StillDeterminate(override val fraction: Float) : ProgressBarState {
        init {
            require(fraction.isFinite() && fraction in 0f..1f) {
                "still determinate fraction must be finite and in 0..1, was $fraction"
            }
        }

        override val animate: Boolean = false
    }
}

/**
 * Single resolution rule shared by every workspace: active work animates
 * (determinate when [fraction] exists, indeterminate only when it does not),
 * settled work is a still line at [stillFraction].
 */
fun resolveProgressBarState(
    isActive: Boolean,
    fraction: Float?,
    stillFraction: Float,
): ProgressBarState =
    if (isActive) {
        fraction?.let { ProgressBarState.AnimateDeterminate(it.coerceIn(0f, 1f)) }
            ?: ProgressBarState.AnimateIndeterminate
    } else {
        ProgressBarState.StillDeterminate(stillFraction.coerceIn(0f, 1f))
    }

/**
 * Progress bar model for this run: [Running] animates (its staging/committing
 * phases already map to [Running], so they animate too, determinate-first),
 * [Completed] is a still line at `1f`, and idle/failed/cancelled are still
 * lines at `0f`.
 */
fun WorkspaceRunState.progressBarState(): ProgressBarState = when (this) {
    is WorkspaceRunState.Running -> resolveProgressBarState(
        isActive = true,
        fraction = progress.fraction,
        stillFraction = 0f,
    )
    is WorkspaceRunState.Completed -> ProgressBarState.StillDeterminate(1f)
    else -> ProgressBarState.StillDeterminate(0f)
}

/** Maps one coordinator state onto the workspace lifecycle. */
fun ConversionState.toWorkspaceRunState(): WorkspaceRunState = when (this) {
    ConversionState.Idle -> WorkspaceRunState.Idle
    is ConversionState.Staging -> WorkspaceRunState.Running()
    is ConversionState.Running -> WorkspaceRunState.Running(progress)
    is ConversionState.Committing -> WorkspaceRunState.Running(progress = ConversionProgress())
    is ConversionState.Completed -> WorkspaceRunState.Completed(request, outcome)
    is ConversionState.Failed -> WorkspaceRunState.Failed(failure.userMessage)
    is ConversionState.Cancelled -> WorkspaceRunState.Cancelled
}
