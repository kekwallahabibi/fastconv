package com.fastconv.android

/**
 * Pure-JVM filter and video-option models.
 *
 * They mirror the UniFFI records one to one but stay free of generated types,
 * so validation, the request codec and the workspace view models are unit
 * testable on the plain JVM. [FfiMapping] is the only place that translates
 * them into `uniffi.fastconv_ffi` records.
 */

/** Resize strategy of a [ScaleFilter] (mirrors `FfiScaleFit`). */
enum class ScaleFit {
    EXACT,
    FIT_WIDTH,
    FIT_HEIGHT,
    FIT_BOX,
}

/** An 8-bit RGB colour. */
data class RgbColor(val r: UByte, val g: UByte, val b: UByte) {
    /** `#RRGGBB` spelling used by the pad colour field. */
    fun toHex(): String = "#%02X%02X%02X".format(r.toInt(), g.toInt(), b.toInt())
}

/** One scale stage; dimensions are validated against [fit]. */
data class ScaleFilter(
    val width: UInt? = null,
    val height: UInt? = null,
    val fit: ScaleFit = ScaleFit.EXACT,
) {
    val isActive: Boolean get() = width != null || height != null

    fun validationIssue(): FxValidationIssue? {
        fun zero(value: UInt?): Boolean = value == 0u
        return when (fit) {
            ScaleFit.EXACT -> when {
                width == null || height == null -> FxValidationIssue.ScaleMissingDimensions
                zero(width) || zero(height) -> FxValidationIssue.ScaleZeroDimension
                else -> null
            }
            ScaleFit.FIT_WIDTH -> when {
                width == null -> FxValidationIssue.ScaleMissingDimensions
                zero(width) -> FxValidationIssue.ScaleZeroDimension
                height != null -> FxValidationIssue.ScaleDerivedDimension(ScaleFit.FIT_WIDTH)
                else -> null
            }
            ScaleFit.FIT_HEIGHT -> when {
                height == null -> FxValidationIssue.ScaleMissingDimensions
                zero(height) -> FxValidationIssue.ScaleZeroDimension
                width != null -> FxValidationIssue.ScaleDerivedDimension(ScaleFit.FIT_HEIGHT)
                else -> null
            }
            ScaleFit.FIT_BOX -> when {
                width == null || height == null -> FxValidationIssue.ScaleMissingDimensions
                zero(width) || zero(height) -> FxValidationIssue.ScaleZeroDimension
                else -> null
            }
        }
    }
}

/** An explicit crop rectangle in source pixels. */
data class CropFilter(
    val width: UInt,
    val height: UInt,
    val x: UInt = 0u,
    val y: UInt = 0u,
) {
    fun validationIssue(): FxValidationIssue? =
        if (width == 0u || height == 0u) FxValidationIssue.CropZeroDimension else null
}

/**
 * A pad stage. Offsets must be given together; the colour is either a hex
 * (`#RRGGBB`, `black`, `white`) or explicit RGB bytes, never both.
 */
data class PadFilter(
    val width: UInt,
    val height: UInt,
    val x: UInt? = null,
    val y: UInt? = null,
    val colorHex: String? = null,
    val colorRgb: RgbColor? = null,
) {
    fun validationIssue(): FxValidationIssue? = when {
        width == 0u || height == 0u -> FxValidationIssue.PadZeroDimension
        (x == null) != (y == null) -> FxValidationIssue.PadLoneOffset
        colorHex != null && colorRgb != null -> FxValidationIssue.PadColorConflict
        colorHex != null && !isValidColorText(colorHex) ->
            FxValidationIssue.PadInvalidColor(colorHex)
        else -> null
    }

    private fun isValidColorText(raw: String): Boolean {
        val trimmed = raw.trim()
        if (trimmed.equals("black", ignoreCase = true) ||
            trimmed.equals("white", ignoreCase = true)
        ) {
            return true
        }
        val hex = trimmed.removePrefix("#")
        // ASCII digits only: Char.isDigit() also accepts other Unicode
        // decimal digits, which the native colour parser rejects.
        return trimmed.startsWith("#") &&
            hex.length == 6 &&
            hex.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }
    }
}

/** A fully validated spatial chain: crop -> rotate/flip -> scale -> pad. */
data class SpatialFilter(
    val scale: ScaleFilter? = null,
    val crop: CropFilter? = null,
    val pad: PadFilter? = null,
    val rotateDegrees: UShort? = null,
    val flipH: Boolean = false,
    val flipV: Boolean = false,
) {
    val isActive: Boolean
        get() = scale?.isActive == true ||
            crop != null ||
            pad != null ||
            (rotateDegrees != null && rotateDegrees != 0.toUShort()) ||
            flipH ||
            flipV

    fun validationIssues(): List<FxValidationIssue> = listOfNotNull(
        scale?.validationIssue(),
        crop?.validationIssue(),
        pad?.validationIssue(),
        rotateDegrees?.takeIf { it != 0.toUShort() && it !in ROTATIONS }
            ?.let { FxValidationIssue.RotateUnsupported(it.toInt()) },
    )

    private companion object {
        val ROTATIONS = setOf(90.toUShort(), 180.toUShort(), 270.toUShort())
    }
}

/** Temporal video filter request (trim, target FPS and/or speed). */
data class TemporalFilter(
    val startMs: ULong? = null,
    val endMs: ULong? = null,
    val fps: Double? = null,
    val speed: Double? = null,
) {
    val isActive: Boolean
        get() = startMs != null || endMs != null || fps != null || speed != null

    fun validationIssues(): List<FxValidationIssue> = buildList {
        addAll(trimIssues(startMs, endMs))
        fps?.let { addAll(fpsIssues(it)) }
        speed?.let { addAll(speedIssues(it)) }
    }
}

/** Audio filter request (trim, speed and/or volume). */
data class AudioFilter(
    val startMs: ULong? = null,
    val endMs: ULong? = null,
    val speed: Double? = null,
    val volumeDb: Double? = null,
) {
    val isActive: Boolean
        get() = startMs != null || endMs != null || speed != null || volumeDb != null

    fun validationIssues(): List<FxValidationIssue> = buildList {
        addAll(trimIssues(startMs, endMs))
        speed?.let { addAll(speedIssues(it)) }
        volumeDb?.let {
            if (!it.isFinite() || it < MIN_VOLUME_DB || it > MAX_VOLUME_DB) {
                add(FxValidationIssue.VolumeOutOfRange(it))
            }
        }
    }

    companion object {
        const val MIN_VOLUME_DB: Double = -120.0
        const val MAX_VOLUME_DB: Double = 40.0
    }
}

/** Advanced video encoding options (audio overrides and animation loop). */
data class VideoOptions(
    val audioBitrateKbps: UInt? = null,
    val audioSampleRate: UInt? = null,
    val audioChannels: UShort? = null,
    /** `0` loops forever; `1..=65535` plays that many times. */
    val loopCount: UShort? = null,
)

/** One validation finding of a filter draft, rendered as a pill or badge. */
sealed interface FxValidationIssue {
    data object ScaleMissingDimensions : FxValidationIssue
    data object ScaleZeroDimension : FxValidationIssue
    data class ScaleDerivedDimension(val fit: ScaleFit) : FxValidationIssue
    data object CropZeroDimension : FxValidationIssue
    data object PadZeroDimension : FxValidationIssue
    data object PadLoneOffset : FxValidationIssue
    data object PadColorConflict : FxValidationIssue
    data class PadInvalidColor(val raw: String) : FxValidationIssue
    data class RotateUnsupported(val degrees: Int) : FxValidationIssue
    data object TrimIncomplete : FxValidationIssue
    data object TrimReversed : FxValidationIssue
    data object TrimOutOfRange : FxValidationIssue
    data class FpsNotPositiveFinite(val value: Double) : FxValidationIssue
    data class FpsOutOfRange(val value: Double) : FxValidationIssue
    data class SpeedNotPositiveFinite(val value: Double) : FxValidationIssue
    data class SpeedOutOfRange(val value: Double) : FxValidationIssue
    data object TemporalAudioSpeedMismatch : FxValidationIssue
    data object TemporalAudioTrimMismatch : FxValidationIssue
    data class VolumeOutOfRange(val db: Double) : FxValidationIssue
    data class NotANumber(val field: String, val raw: String) : FxValidationIssue
}

/**
 * Shared trim rules: both bounds or neither, and a non-empty forward range.
 * An open-ended trim is not representable by the native records.
 */
internal fun trimIssues(startMs: ULong?, endMs: ULong?): List<FxValidationIssue> {
    if (startMs == null && endMs == null) return emptyList()
    if (startMs == null || endMs == null) return listOf(FxValidationIssue.TrimIncomplete)
    // Milliseconds become microseconds natively; larger values overflow.
    val maxMs = ULong.MAX_VALUE / 1_000uL
    if (startMs > maxMs || endMs > maxMs) return listOf(FxValidationIssue.TrimOutOfRange)
    return if (startMs >= endMs) listOf(FxValidationIssue.TrimReversed) else emptyList()
}

// Mirrors the native domain ranges so the UI never accepts a value the FFI
// rejects: SpeedFactor 0.0625..=64, TargetFps 1e-6..=1000, StackFps 1e-6..=1e6.
internal const val MIN_SPEED: Double = 0.0625
internal const val MAX_SPEED: Double = 64.0
internal const val MIN_FPS: Double = 1e-6
internal const val MAX_FPS: Double = 1000.0
internal const val MIN_STACK_FPS: Double = 1e-6
internal const val MAX_STACK_FPS: Double = 1_000_000.0

internal fun fpsIssues(value: Double, max: Double = MAX_FPS): List<FxValidationIssue> = when {
    !value.isFinite() || value <= 0.0 ->
        listOf(FxValidationIssue.FpsNotPositiveFinite(value))
    value < MIN_FPS || value > max -> listOf(FxValidationIssue.FpsOutOfRange(value))
    else -> emptyList()
}

internal fun speedIssues(value: Double): List<FxValidationIssue> = when {
    !value.isFinite() || value <= 0.0 ->
        listOf(FxValidationIssue.SpeedNotPositiveFinite(value))
    value < MIN_SPEED || value > MAX_SPEED -> listOf(FxValidationIssue.SpeedOutOfRange(value))
    else -> emptyList()
}

/** Human-readable validation text, shown in pills and asserted in tests. */
val FxValidationIssue.message: String
    get() = when (this) {
        FxValidationIssue.ScaleMissingDimensions ->
            "Scale needs every dimension its fit mode uses."
        FxValidationIssue.ScaleZeroDimension -> "Scale dimensions must be greater than zero."
        is FxValidationIssue.ScaleDerivedDimension ->
            "${fit.name.replace('_', ' ').lowercase()} derives the other axis; clear it."
        FxValidationIssue.CropZeroDimension -> "Crop width and height must be greater than zero."
        FxValidationIssue.PadZeroDimension -> "Pad width and height must be greater than zero."
        FxValidationIssue.PadLoneOffset -> "Pad x and y offsets must be given together."
        FxValidationIssue.PadColorConflict -> "Use either a hex colour or RGB, not both."
        is FxValidationIssue.PadInvalidColor -> "Invalid pad colour: $raw"
        is FxValidationIssue.RotateUnsupported ->
            "Rotation must be 0, 90, 180 or 270 degrees, got $degrees."
        FxValidationIssue.TrimIncomplete -> "Trim needs both start and end."
        FxValidationIssue.TrimReversed -> "Trim end must be greater than start."
        FxValidationIssue.TrimOutOfRange -> "Trim bounds are too large."
        is FxValidationIssue.FpsNotPositiveFinite ->
            "FPS must be a positive finite number, got $value."
        is FxValidationIssue.FpsOutOfRange ->
            "FPS must be within ${MIN_FPS}..${MAX_FPS}, got $value."
        is FxValidationIssue.SpeedNotPositiveFinite ->
            "Speed must be a positive finite number, got $value."
        is FxValidationIssue.SpeedOutOfRange ->
            "Speed must be within $MIN_SPEED..$MAX_SPEED, got $value."
        FxValidationIssue.TemporalAudioSpeedMismatch ->
            "Audio speed must match the video speed: the video clock drives audio timing."
        FxValidationIssue.TemporalAudioTrimMismatch ->
            "Video and audio trims must match: one trim drives both tracks."
        is FxValidationIssue.VolumeOutOfRange -> "Volume must stay within -120..+40 dB, got $db."
        is FxValidationIssue.NotANumber -> "$field is not a number: \"$raw\""
    }
