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

/** The requested output format of any conversion request. */
val ConversionRequest.requestedFormat: String?
    get() = when (this) {
        is ConversionRequest.ConvertImage -> format
        is ConversionRequest.ConvertAudio -> format
        is ConversionRequest.RemuxVideo -> format
        is ConversionRequest.TranscodeVideo -> format
        is ConversionRequest.ExtractFrames -> format
        is ConversionRequest.StackImages -> format
    }

/** Maps one coordinator state onto the workspace lifecycle. */
fun ConversionState.toWorkspaceRunState(): WorkspaceRunState = when (this) {
    ConversionState.Idle -> WorkspaceRunState.Idle
    is ConversionState.Staging -> WorkspaceRunState.Running()
    is ConversionState.Running -> WorkspaceRunState.Running(progress)
    is ConversionState.Committing -> WorkspaceRunState.Running(progress = ConversionProgress())
    is ConversionState.Completed -> WorkspaceRunState.Completed(request, outcome)
    is ConversionState.Failed -> WorkspaceRunState.Failed(failure.message ?: failure.toString())
    is ConversionState.Cancelled -> WorkspaceRunState.Cancelled
}
