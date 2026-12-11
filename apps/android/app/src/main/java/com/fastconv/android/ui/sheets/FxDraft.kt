package com.fastconv.android.ui.sheets

import com.fastconv.android.AudioFilter
import com.fastconv.android.FxValidationIssue
import com.fastconv.android.PadFilter
import com.fastconv.android.CropFilter
import com.fastconv.android.RgbColor
import com.fastconv.android.ScaleFilter
import com.fastconv.android.ScaleFit
import com.fastconv.android.SpatialFilter
import com.fastconv.android.TemporalFilter
import com.fastconv.android.fpsIssues
import com.fastconv.android.speedIssues
import com.fastconv.android.trimIssues

/**
 * Editable FX draft shared by the Convert, Frames and Stack workspaces.
 *
 * Numeric inputs stay raw text while the sheet is open so a partially typed
 * value is never silently discarded; [validationIssues] is the single source
 * of truth for whether the draft may be mapped, and [toSpatialFilter] /
 * [toTemporalFilter] / [toAudioFilter] only build records from parsed values.
 */
data class FxDraft(
    // Spatial
    val scaleWidth: String = "",
    val scaleHeight: String = "",
    val scaleFit: ScaleFit = ScaleFit.EXACT,
    val cropWidth: String = "",
    val cropHeight: String = "",
    val cropX: String = "",
    val cropY: String = "",
    val padWidth: String = "",
    val padHeight: String = "",
    val padX: String = "",
    val padY: String = "",
    val padColorHex: String = "",
    val padColorR: String = "",
    val padColorG: String = "",
    val padColorB: String = "",
    val rotateDegrees: Int = 0,
    val flipH: Boolean = false,
    val flipV: Boolean = false,
    // Temporal
    val temporalStartMs: String = "",
    val temporalEndMs: String = "",
    val temporalFps: String = "",
    val temporalSpeed: String = "",
    // Audio
    val audioStartMs: String = "",
    val audioEndMs: String = "",
    val audioSpeed: String = "",
    val audioVolumeDb: String = "",
) {
    /** Number of filled effect stages, rendered as the FX badge. */
    val activeCount: Int
        get() {
            var count = 0
            if (scaleWidth.isNotBlank() || scaleHeight.isNotBlank()) count++
            if (listOf(cropWidth, cropHeight, cropX, cropY).any { it.isNotBlank() }) count++
            if (listOf(padWidth, padHeight, padX, padY, padColorHex, padColorR, padColorG, padColorB)
                    .any { it.isNotBlank() }
            ) {
                count++
            }
            if (rotateDegrees != 0) count++
            if (flipH) count++
            if (flipV) count++
            if (temporalStartMs.isNotBlank() || temporalEndMs.isNotBlank()) count++
            if (temporalFps.isNotBlank()) count++
            if (temporalSpeed.isNotBlank()) count++
            if (audioStartMs.isNotBlank() || audioEndMs.isNotBlank()) count++
            if (audioSpeed.isNotBlank()) count++
            if (audioVolumeDb.isNotBlank()) count++
            return count
        }

    /**
     * Every domain finding of the current draft, in spatial/temporal/audio
     * order. [tabs] limits the checks to the stages the calling workspace
     * actually applies, so a hidden tab can neither block Apply nor silently
     * drop an edit.
     */
    fun validationIssues(tabs: Collection<FxTab> = FxTab.entries): List<FxValidationIssue> =
        buildList {
            if (FxTab.SPATIAL in tabs) addAll(spatialIssues())
            if (FxTab.TEMPORAL in tabs) addAll(temporalIssues())
            if (FxTab.AUDIO in tabs) addAll(audioIssues())
            if (FxTab.TEMPORAL in tabs && FxTab.AUDIO in tabs) addAll(crossIssues())
        }

    /** Spatial record, or null when no spatial stage is filled. */
    fun toSpatialFilter(): SpatialFilter? {
        val scale = if (scaleWidth.isNotBlank() || scaleHeight.isNotBlank()) {
            ScaleFilter(
                width = scaleWidth.trim().toUIntOrNull(),
                height = scaleHeight.trim().toUIntOrNull(),
                fit = scaleFit,
            )
        } else {
            null
        }
        val crop = if (listOf(cropWidth, cropHeight, cropX, cropY).any { it.isNotBlank() }) {
            CropFilter(
                width = cropWidth.trim().toUIntOrNull() ?: 0u,
                height = cropHeight.trim().toUIntOrNull() ?: 0u,
                x = cropX.trim().toUIntOrNull() ?: 0u,
                y = cropY.trim().toUIntOrNull() ?: 0u,
            )
        } else {
            null
        }
        val pad = if (
            listOf(padWidth, padHeight, padX, padY, padColorHex, padColorR, padColorG, padColorB)
                .any { it.isNotBlank() }
        ) {
            PadFilter(
                width = padWidth.trim().toUIntOrNull() ?: 0u,
                height = padHeight.trim().toUIntOrNull() ?: 0u,
                x = padX.trim().toUIntOrNull(),
                y = padY.trim().toUIntOrNull(),
                colorHex = padColorHex.trim().takeIf { it.isNotEmpty() },
                colorRgb = rgbColor(),
            )
        } else {
            null
        }
        val spatial = SpatialFilter(
            scale = scale,
            crop = crop,
            pad = pad,
            rotateDegrees = rotateDegrees.takeIf { it != 0 }?.toUShort(),
            flipH = flipH,
            flipV = flipV,
        )
        return spatial.takeIf { it.isActive }
    }

    /** Temporal record, or null when nothing was entered. */
    fun toTemporalFilter(): TemporalFilter? {
        if (
            temporalStartMs.isBlank() &&
            temporalEndMs.isBlank() &&
            temporalFps.isBlank() &&
            temporalSpeed.isBlank()
        ) {
            return null
        }
        return TemporalFilter(
            startMs = temporalStartMs.trim().toULongOrNull(),
            endMs = temporalEndMs.trim().toULongOrNull(),
            fps = temporalFps.trim().toDoubleOrNull(),
            speed = temporalSpeed.trim().toDoubleOrNull(),
        )
    }

    /** Audio record, or null when nothing was entered. */
    fun toAudioFilter(): AudioFilter? {
        if (
            audioStartMs.isBlank() &&
            audioEndMs.isBlank() &&
            audioSpeed.isBlank() &&
            audioVolumeDb.isBlank()
        ) {
            return null
        }
        return AudioFilter(
            startMs = audioStartMs.trim().toULongOrNull(),
            endMs = audioEndMs.trim().toULongOrNull(),
            speed = audioSpeed.trim().toDoubleOrNull(),
            volumeDb = audioVolumeDb.trim().toDoubleOrNull(),
        )
    }

    private fun spatialIssues(): List<FxValidationIssue> = buildList {
        addAll(scaleIssues())
        addAll(cropIssues())
        addAll(padIssues())
        if (rotateDegrees !in ROTATIONS) {
            add(FxValidationIssue.RotateUnsupported(rotateDegrees))
        }
    }

    private fun scaleIssues(): List<FxValidationIssue> {
        if (scaleWidth.isBlank() && scaleHeight.isBlank()) return emptyList()
        val parseIssue = uintIssue(scaleWidth, "scale width")
            ?: uintIssue(scaleHeight, "scale height")
        if (parseIssue != null) return listOf(parseIssue)
        val width = scaleWidth.trim().toUIntOrNull()
        val height = scaleHeight.trim().toUIntOrNull()
        return listOfNotNull(
            when (scaleFit) {
                ScaleFit.EXACT, ScaleFit.FIT_BOX -> if (width == null || height == null) {
                    FxValidationIssue.ScaleMissingDimensions
                } else {
                    null
                }
                ScaleFit.FIT_WIDTH -> when {
                    width == null -> FxValidationIssue.ScaleMissingDimensions
                    height != null -> FxValidationIssue.ScaleDerivedDimension(ScaleFit.FIT_WIDTH)
                    else -> null
                }
                ScaleFit.FIT_HEIGHT -> when {
                    height == null -> FxValidationIssue.ScaleMissingDimensions
                    width != null -> FxValidationIssue.ScaleDerivedDimension(ScaleFit.FIT_HEIGHT)
                    else -> null
                }
            },
            if (width == 0u || height == 0u) FxValidationIssue.ScaleZeroDimension else null,
        )
    }

    private fun cropIssues(): List<FxValidationIssue> {
        if (listOf(cropWidth, cropHeight, cropX, cropY).all { it.isBlank() }) return emptyList()
        val width = cropWidth.trim().toUIntOrNull()
        val height = cropHeight.trim().toUIntOrNull()
        return listOfNotNull(
            uintIssue(cropWidth, "crop width") ?: uintIssue(cropHeight, "crop height")
                ?: uintIssue(cropX, "crop x") ?: uintIssue(cropY, "crop y"),
            if (width == null || height == null || width == 0u || height == 0u) {
                FxValidationIssue.CropZeroDimension
            } else {
                null
            },
        )
    }

    private fun padIssues(): List<FxValidationIssue> {
        val fields = listOf(padWidth, padHeight, padX, padY, padColorHex, padColorR, padColorG, padColorB)
        if (fields.all { it.isBlank() }) return emptyList()
        val rgbValues = listOf(padColorR, padColorG, padColorB)
        val rgbComplete = rgbValues.all { it.isNotBlank() }
        val rgbPartial = rgbValues.any { it.isNotBlank() } && !rgbComplete
        val pad = PadFilter(
            width = padWidth.trim().toUIntOrNull() ?: 0u,
            height = padHeight.trim().toUIntOrNull() ?: 0u,
            x = padX.trim().toUIntOrNull(),
            y = padY.trim().toUIntOrNull(),
            colorHex = padColorHex.trim().takeIf { it.isNotEmpty() },
            colorRgb = rgbColor(),
        )
        return listOfNotNull(
            uintIssue(padWidth, "pad width") ?: uintIssue(padHeight, "pad height")
                ?: uintIssue(padX, "pad x") ?: uintIssue(padY, "pad y")
                ?: ubyteIssue(padColorR, "pad red") ?: ubyteIssue(padColorG, "pad green")
                ?: ubyteIssue(padColorB, "pad blue"),
            pad.validationIssue(),
            if (rgbPartial) FxValidationIssue.PadInvalidColor("rgb") else null,
        )
    }

    private fun temporalIssues(): List<FxValidationIssue> = buildList {
        val start = temporalStartMs.trim().toULongOrNull()
        val end = temporalEndMs.trim().toULongOrNull()
        val fps = temporalFps.trim().toDoubleOrNull()
        val speed = temporalSpeed.trim().toDoubleOrNull()
        (ulongIssue(temporalStartMs, "trim start")
            ?: ulongIssue(temporalEndMs, "trim end")
            ?: doubleIssue(temporalFps, "fps")
            ?: doubleIssue(temporalSpeed, "speed"))?.let(::add)
        addAll(
            trimIssues(
                startMs = temporalStartMs.trim().takeIf { it.isNotEmpty() }?.let { start },
                endMs = temporalEndMs.trim().takeIf { it.isNotEmpty() }?.let { end },
            ),
        )
        if (temporalFps.isNotBlank()) addAll(fpsIssues(fps ?: Double.NaN))
        if (temporalSpeed.isNotBlank()) addAll(speedIssues(speed ?: Double.NaN))
    }

    private fun audioIssues(): List<FxValidationIssue> = buildList {
        val start = audioStartMs.trim().toULongOrNull()
        val end = audioEndMs.trim().toULongOrNull()
        val speed = audioSpeed.trim().toDoubleOrNull()
        val volume = audioVolumeDb.trim().toDoubleOrNull()
        (ulongIssue(audioStartMs, "trim start")
            ?: ulongIssue(audioEndMs, "trim end")
            ?: doubleIssue(audioSpeed, "speed")
            ?: doubleIssue(audioVolumeDb, "volume"))?.let(::add)
        addAll(
            trimIssues(
                startMs = audioStartMs.trim().takeIf { it.isNotEmpty() }?.let { start },
                endMs = audioEndMs.trim().takeIf { it.isNotEmpty() }?.let { end },
            ),
        )
        if (audioSpeed.isNotBlank()) addAll(speedIssues(speed ?: Double.NaN))
        if (
            audioVolumeDb.isNotBlank() &&
            (
                volume == null ||
                    !volume.isFinite() ||
                    volume < AudioFilter.MIN_VOLUME_DB ||
                    volume > AudioFilter.MAX_VOLUME_DB
                )
        ) {
            add(FxValidationIssue.VolumeOutOfRange(volume ?: Double.NaN))
        }
    }

    /**
     * Cross-stage rules the native `transcode_video` enforces: one trim drives
     * both tracks, and audio speed follows the video clock.
     */
    private fun crossIssues(): List<FxValidationIssue> = buildList {
        val temporalStart = temporalStartMs.trim().takeIf { it.isNotEmpty() }?.toULongOrNull()
        val temporalEnd = temporalEndMs.trim().takeIf { it.isNotEmpty() }?.toULongOrNull()
        val audioStart = audioStartMs.trim().takeIf { it.isNotEmpty() }?.toULongOrNull()
        val audioEnd = audioEndMs.trim().takeIf { it.isNotEmpty() }?.toULongOrNull()
        if (
            (temporalStart != null || temporalEnd != null) &&
            (audioStart != null || audioEnd != null) &&
            (temporalStart != audioStart || temporalEnd != audioEnd)
        ) {
            add(FxValidationIssue.TemporalAudioTrimMismatch)
        }
        if (audioSpeed.isNotBlank()) {
            val temporal = temporalSpeed.trim().toDoubleOrNull()
            val audio = audioSpeed.trim().toDoubleOrNull()
            // Unity audio speed is a no-op in the native layer, so it never
            // needs a matching temporal stage.
            // Match the native SpeedFactor::UNITY_EPSILON (1e-6).
            val changesSpeed = audio != null && kotlin.math.abs(audio - 1.0) > 1e-6
            if (changesSpeed && (temporal == null || temporal != audio)) {
                add(FxValidationIssue.TemporalAudioSpeedMismatch)
            }
        }
    }

    private fun rgbColor(): RgbColor? {
        val r = padColorR.trim().toUByteOrNull()
        val g = padColorG.trim().toUByteOrNull()
        val b = padColorB.trim().toUByteOrNull()
        if (r == null || g == null || b == null) return null
        return RgbColor(r, g, b)
    }

    private fun uintIssue(raw: String, field: String): FxValidationIssue? =
        if (raw.isNotBlank() && raw.trim().toUIntOrNull() == null) {
            FxValidationIssue.NotANumber(field, raw)
        } else {
            null
        }

    private fun ubyteIssue(raw: String, field: String): FxValidationIssue? =
        if (raw.isNotBlank() && raw.trim().toUByteOrNull() == null) {
            FxValidationIssue.NotANumber(field, raw)
        } else {
            null
        }

    private fun ulongIssue(raw: String, field: String): FxValidationIssue? =
        if (raw.isNotBlank() && raw.trim().toULongOrNull() == null) {
            FxValidationIssue.NotANumber(field, raw)
        } else {
            null
        }

    private fun doubleIssue(raw: String, field: String): FxValidationIssue? =
        if (raw.isNotBlank() && raw.trim().toDoubleOrNull() == null) {
            FxValidationIssue.NotANumber(field, raw)
        } else {
            null
        }

    companion object {
        val ROTATIONS = setOf(0, 90, 180, 270)

        /** Persists the draft across configuration changes (rotation). */
        val Saver: androidx.compose.runtime.saveable.Saver<FxDraft, Any> =
            androidx.compose.runtime.saveable.listSaver(
                save = { draft ->
                    listOf(
                        draft.scaleWidth,
                        draft.scaleHeight,
                        draft.scaleFit.name,
                        draft.cropWidth,
                        draft.cropHeight,
                        draft.cropX,
                        draft.cropY,
                        draft.padWidth,
                        draft.padHeight,
                        draft.padX,
                        draft.padY,
                        draft.padColorHex,
                        draft.padColorR,
                        draft.padColorG,
                        draft.padColorB,
                        draft.rotateDegrees,
                        draft.flipH,
                        draft.flipV,
                        draft.temporalStartMs,
                        draft.temporalEndMs,
                        draft.temporalFps,
                        draft.temporalSpeed,
                        draft.audioStartMs,
                        draft.audioEndMs,
                        draft.audioSpeed,
                        draft.audioVolumeDb,
                    )
                },
                restore = { values ->
                    FxDraft(
                        scaleWidth = values[0] as String,
                        scaleHeight = values[1] as String,
                        scaleFit = ScaleFit.entries.firstOrNull { it.name == values[2] }
                            ?: ScaleFit.EXACT,
                        cropWidth = values[3] as String,
                        cropHeight = values[4] as String,
                        cropX = values[5] as String,
                        cropY = values[6] as String,
                        padWidth = values[7] as String,
                        padHeight = values[8] as String,
                        padX = values[9] as String,
                        padY = values[10] as String,
                        padColorHex = values[11] as String,
                        padColorR = values[12] as String,
                        padColorG = values[13] as String,
                        padColorB = values[14] as String,
                        rotateDegrees = values[15] as Int,
                        flipH = values[16] as Boolean,
                        flipV = values[17] as Boolean,
                        temporalStartMs = values[18] as String,
                        temporalEndMs = values[19] as String,
                        temporalFps = values[20] as String,
                        temporalSpeed = values[21] as String,
                        audioStartMs = values[22] as String,
                        audioEndMs = values[23] as String,
                        audioSpeed = values[24] as String,
                        audioVolumeDb = values[25] as String,
                    )
                },
            )
    }
}
