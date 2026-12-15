package com.fastconv.android.ui.stack

import com.fastconv.android.FxValidationIssue
import com.fastconv.android.MAX_STACK_FPS
import com.fastconv.android.MIN_STACK_FPS
import com.fastconv.android.MediaRef
import com.fastconv.android.message
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.FxDraft
import com.fastconv.android.ui.sheets.FxTab
import com.fastconv.android.ui.sheets.OptionsDraft
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/** One ordered source image; [id] keeps identity stable across reordering. */
data class StackItem(
    val uri: String,
    val displayName: String? = null,
    val id: String = uri,
)

/** Animation repeat strategy; maps directly onto the FFI `loop_count`. */
sealed interface StackLoopMode {
    data object Infinite : StackLoopMode

    data object Once : StackLoopMode

    data class Custom(val count: UShort) : StackLoopMode {
        init {
            require(count > 0.toUShort()) { "custom loop count must be positive" }
        }
    }

    /** `0` loops forever; `1..=65535` plays that many times. */
    val loopCount: UShort
        get() = when (this) {
            Infinite -> 0.toUShort()
            Once -> 1.toUShort()
            is Custom -> count
        }
}

/** One finding that blocks a stack run. */
sealed interface StackValidationIssue {
    data object NoSources : StackValidationIssue
    data object NoTarget : StackValidationIssue
    data object NoFormat : StackValidationIssue
    data class FormatUnsupported(val format: String) : StackValidationIssue
    data class CodecUnsupported(val codec: String) : StackValidationIssue
    data class CodecUnsupportedForContainer(val codec: String, val format: String) :
        StackValidationIssue
    data class FpsNotPositiveFinite(val value: Double) : StackValidationIssue
    data class FpsOutOfRange(val value: Double) : StackValidationIssue
    data class QualityOutOfRange(val value: Int) : StackValidationIssue
    data object MediaCodecNotForAnimation : StackValidationIssue
    data object MediaCodecNotAvailableInStack : StackValidationIssue

    /** A shared FX draft finding; stacking must not start with an invalid FX. */
    data class FxInvalid(val issue: FxValidationIssue) : StackValidationIssue
}

/**
 * The codec the native planner resolves when none is chosen: the first
 * compiled codec the container can carry. The `h264`/`vp9` literals survive
 * only as the name reported for a container with no compatible encoder at
 * all, so the dead end is reported instead of silently assumed away.
 */
private fun defaultVideoCodec(format: String?, capabilities: FfiCompiledCapabilities): String =
    OptionsDraft.firstCompatibleVideoCodec(format, capabilities)
        ?: if (format != null && format.contains("webm", ignoreCase = true)) "vp9" else "h264"

/** One-line explanation rendered next to the Start button. */
val StackValidationIssue.message: String
    get() = when (this) {
        StackValidationIssue.NoSources -> "Pick at least one image."
        StackValidationIssue.NoTarget -> "Pick an output folder."
        StackValidationIssue.NoFormat -> "Pick an output format."
        is StackValidationIssue.FormatUnsupported -> "$format is not supported by this build."
        is StackValidationIssue.CodecUnsupported ->
            "$codec cannot be encoded by the selected backend."
        is StackValidationIssue.CodecUnsupportedForContainer ->
            "$codec cannot be carried by $format."
        is StackValidationIssue.FpsNotPositiveFinite -> "FPS must be positive, got $value."
        is StackValidationIssue.FpsOutOfRange ->
            "FPS must be within ${MIN_STACK_FPS}..${MAX_STACK_FPS}, got $value."
        is StackValidationIssue.QualityOutOfRange -> "Quality must be 1..100, got $value."
        StackValidationIssue.MediaCodecNotForAnimation ->
            "MediaCodec cannot encode animation formats; pick CPU."
        StackValidationIssue.MediaCodecNotAvailableInStack ->
            "MediaCodec hardware encoding is not available for Stack yet; pick CPU."
        is StackValidationIssue.FxInvalid -> issue.message
    }

/** Everything the Stack workspace renders. */
data class StackOptions(
    val format: String? = null,
    val vcodec: String? = null,
    val fps: Double = 30.0,
    val loop: StackLoopMode = StackLoopMode.Infinite,
    val quality: UByte = 80u,
    val backend: EncodeBackend = EncodeBackend.Cpu,
    val fx: FxDraft = FxDraft(),
) {
    /** True when [format] is an animated image target rather than a video. */
    fun isAnimation(capabilities: FfiCompiledCapabilities): Boolean {
        val current = format ?: return false
        return capabilities.animatedOutputs.any { it.equals(current, ignoreCase = true) } &&
            capabilities.videoContainers.none { it.equals(current, ignoreCase = true) }
    }

    /**
     * Loop count forwarded to the FFI, or null for video containers: those
     * have no animation loop and the native planner rejects one.
     */
    fun effectiveLoopCount(capabilities: FfiCompiledCapabilities): UShort? =
        if (isAnimation(capabilities)) loop.loopCount else null

    /**
     * The codec a request actually sends: null for animation targets, the
     * explicit choice otherwise, or the same planner default validation checks.
     */
    fun effectiveVideoCodec(capabilities: FfiCompiledCapabilities): String? =
        if (isAnimation(capabilities)) null else vcodec ?: defaultVideoCodec(format, capabilities)

    fun validationIssues(
        capabilities: FfiCompiledCapabilities,
        hasSources: Boolean,
        hasTarget: Boolean,
    ): List<StackValidationIssue> = buildList {
        if (!hasSources) add(StackValidationIssue.NoSources)
        if (!hasTarget) add(StackValidationIssue.NoTarget)
        val current = format
        if (current == null) {
            add(StackValidationIssue.NoFormat)
        } else {
            val known = (capabilities.videoContainers + capabilities.animatedOutputs)
                .any { it.equals(current, ignoreCase = true) }
            if (!known) add(StackValidationIssue.FormatUnsupported(current))
        }
        // Animation targets are CPU-encoded and ignore the codec entirely; a
        // stale hidden codec must not block Start with no way to clear it.
        if (!isAnimation(capabilities)) {
            // A null codec resolves to the first compiled codec the container
            // can carry, so validate the same effective codec the request sends
            // (never a hardcoded h264 that a slim build may not compile).
            effectiveVideoCodec(capabilities)?.let { effective ->
                // Codec findings stay independent of backend availability: a
                // codec the MediaCodec encoder contract serves is not a codec
                // error even though the Stack MediaCodec backend is reported
                // separately below. This keeps the codec check meaningful for
                // the day the Stack planner gains a MediaCodec executor.
                val servableByMediaCodec = backend == EncodeBackend.MediaCodec &&
                    OptionsDraft.MEDIACODEC_VIDEO_CODECS.any {
                        it.equals(effective, ignoreCase = true)
                    }
                if (
                    !servableByMediaCodec &&
                    capabilities.videoEncodeCodecs.none { it.equals(effective, ignoreCase = true) }
                ) {
                    add(StackValidationIssue.CodecUnsupported(effective))
                } else if (
                    current != null &&
                    effective.lowercase() !in OptionsDraft.videoCodecsFor(setOf(current))
                ) {
                    // e.g. MP4 cannot carry MJPEG even though the CPU encoder exists.
                    add(StackValidationIssue.CodecUnsupportedForContainer(effective, current))
                }
            }
        }
        when {
            !fps.isFinite() || fps <= 0.0 ->
                add(StackValidationIssue.FpsNotPositiveFinite(fps))
            fps < MIN_STACK_FPS || fps > MAX_STACK_FPS ->
                add(StackValidationIssue.FpsOutOfRange(fps))
        }
        if (quality.toInt() !in 1..100) add(StackValidationIssue.QualityOutOfRange(quality.toInt()))
        if (backend == EncodeBackend.MediaCodec) {
            if (isAnimation(capabilities)) {
                add(StackValidationIssue.MediaCodecNotForAnimation)
            } else {
                // The Stack image-sequence planner has no MediaCodec encode
                // executor (Feature #4 added Convert video encode only), so the
                // backend is unavailable regardless of device capabilities.
                add(StackValidationIssue.MediaCodecNotAvailableInStack)
            }
        }
        fx.validationIssues(listOf(FxTab.SPATIAL)).forEach { add(StackValidationIssue.FxInvalid(it)) }
    }
}

/** Everything the Stack workspace renders, derived from one snapshot. */
data class StackScreenState(
    val items: List<StackItem> = emptyList(),
    val options: StackOptions = StackOptions(),
    val target: MediaRef? = null,
    val run: WorkspaceRunState = WorkspaceRunState.Idle,
    val issues: List<StackValidationIssue> = emptyList(),
) {
    val canStart: Boolean
        get() = items.isNotEmpty() && target != null && issues.isEmpty() && !run.isRunning

    val canCancel: Boolean get() = run.isRunning

    /** Form controls lock while a run owns the workspace. */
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
