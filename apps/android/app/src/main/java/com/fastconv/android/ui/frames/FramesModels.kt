package com.fastconv.android.ui.frames

import com.fastconv.android.MediaRef
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.sheets.FxDraft
import com.fastconv.android.ui.sheets.FxTab

/**
 * Which frames an extraction keeps.
 *
 * A sealed hierarchy instead of two nullable fields: "every N" and "target
 * FPS" are different variants, so setting both at once is impossible.
 */
sealed interface FrameCadence {
    data object All : FrameCadence

    data class EveryN(val count: UInt) : FrameCadence {
        init {
            require(count > 0u) { "every-n cadence requires a positive frame step" }
        }
    }

    data class TargetFps(val fps: Double) : FrameCadence {
        init {
            require(fps.isFinite() && fps > 0.0) {
                "target-fps cadence requires a positive finite rate"
            }
        }
    }
}

/** One frame-extraction configuration. */
data class FramesOptions(
    val format: String? = null,
    val quality: UByte = 90.toUByte(),
    val cadence: FrameCadence = FrameCadence.All,
    /** Inclusive, zero-based frame range; `end` must not precede `start`. */
    val startFrame: ULong = 0uL,
    val endFrame: ULong? = null,
    val fx: FxDraft = FxDraft(),
) {
    /** Trim bounds are usable: no end, or a non-empty inclusive range. */
    val trimIsValid: Boolean get() = endFrame == null || endFrame >= startFrame

    /**
     * Quality only applies to lossy image encoders. An explicit allowlist keeps
     * it away from every lossless container (gif, png, bmp, ico, qoi, tga,
     * tiff, pnm, ...): a denylist missed gif and would miss new lossless
     * formats too. Formats outside the list keep the native default instead of
     * exposing a slider that cannot change anything.
     */
    val showsQuality: Boolean
        get() {
            val canonical = format?.trim()?.lowercase()?.removePrefix(".") ?: return false
            return canonical in LOSSY_QUALITY_FORMATS
        }

    /** Effective quality forwarded to the native encoder. */
    val effectiveQuality: UByte? get() = quality.takeIf { showsQuality }

    private companion object {
        val LOSSY_QUALITY_FORMATS = setOf("jpg", "jpeg", "webp", "avif", "heic", "heif", "jxl")
    }
}

/** Everything the Frames workspace renders, derived from one snapshot. */
data class FramesScreenState(
    val source: MediaRef? = null,
    val outputDirectory: MediaRef? = null,
    val options: FramesOptions = FramesOptions(),
    val run: WorkspaceRunState = WorkspaceRunState.Idle,
) {
    val canStart: Boolean
        get() = source != null &&
            outputDirectory != null &&
            options.format != null &&
            options.trimIsValid &&
            options.fx.validationIssues(listOf(FxTab.SPATIAL)).isEmpty() &&
            !run.isRunning

    val canCancel: Boolean get() = run.isRunning

    /** Form controls lock while an extraction owns the workspace. */
    val controlsEnabled: Boolean get() = !run.isRunning

    val progressFraction: Float?
        get() = (run as? WorkspaceRunState.Running)?.progress?.fraction

    val completedFrames: ULong
        get() = (run as? WorkspaceRunState.Running)?.progress?.completed ?: 0uL

    val totalFrames: ULong?
        get() = (run as? WorkspaceRunState.Running)?.progress?.total

    val outputUris: List<String>
        get() = (run as? WorkspaceRunState.Completed)?.outcome?.outputUris.orEmpty()
}
