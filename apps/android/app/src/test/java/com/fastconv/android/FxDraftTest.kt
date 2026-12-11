package com.fastconv.android

import com.fastconv.android.ui.sheets.FxDraft
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FxDraftTest {

    @Test
    fun `empty draft is valid inactive and maps to no filters`() {
        val draft = FxDraft()
        assertTrue(draft.validationIssues().isEmpty())
        assertEquals(0, draft.activeCount)
        assertNull(draft.toSpatialFilter())
        assertNull(draft.toTemporalFilter())
        assertNull(draft.toAudioFilter())
    }

    @Test
    fun `exact scale requires both dimensions`() {
        val missing = FxDraft(scaleWidth = "640")
        assertTrue(missing.validationIssues().contains(FxValidationIssue.ScaleMissingDimensions))

        val zero = FxDraft(scaleWidth = "0", scaleHeight = "480")
        assertTrue(zero.validationIssues().contains(FxValidationIssue.ScaleZeroDimension))

        val valid = FxDraft(scaleWidth = "640", scaleHeight = "480")
        assertTrue(valid.validationIssues().isEmpty())
        assertEquals(
            ScaleFilter(640u, 480u, ScaleFit.EXACT),
            valid.toSpatialFilter()?.scale,
        )
    }

    @Test
    fun `fit modes reject the derived axis`() {
        val draft = FxDraft(
            scaleWidth = "640",
            scaleHeight = "480",
            scaleFit = ScaleFit.FIT_WIDTH,
        )
        assertEquals(
            listOf(FxValidationIssue.ScaleDerivedDimension(ScaleFit.FIT_WIDTH)),
            draft.validationIssues(),
        )
        val fitWidthOnly = draft.copy(scaleHeight = "")
        assertTrue(fitWidthOnly.validationIssues().isEmpty())
        assertEquals(
            ScaleFilter(640u, null, ScaleFit.FIT_WIDTH),
            fitWidthOnly.toSpatialFilter()?.scale,
        )
    }

    @Test
    fun `crop and pad validate their required geometry`() {
        assertTrue(
            FxDraft(cropWidth = "100").validationIssues()
                .contains(FxValidationIssue.CropZeroDimension),
        )
        assertTrue(
            FxDraft(padWidth = "100", padHeight = "100", padX = "4")
                .validationIssues()
                .contains(FxValidationIssue.PadLoneOffset),
        )
        val conflict = FxDraft(
            padWidth = "100",
            padHeight = "100",
            padColorHex = "#112233",
            padColorR = "1",
            padColorG = "2",
            padColorB = "3",
        )
        assertTrue(conflict.validationIssues().contains(FxValidationIssue.PadColorConflict))
        assertTrue(
            FxDraft(padWidth = "10", padHeight = "10", padColorHex = "nope")
                .validationIssues()
                .any { it is FxValidationIssue.PadInvalidColor },
        )
    }

    @Test
    fun `pad colour maps hex or rgb`() {
        val hex = FxDraft(padWidth = "10", padHeight = "10", padColorHex = "#112233")
        assertTrue(hex.validationIssues().isEmpty())
        assertEquals("#112233", hex.toSpatialFilter()?.pad?.colorHex)
        assertNull(hex.toSpatialFilter()?.pad?.colorRgb)

        val rgb = FxDraft(
            padWidth = "10",
            padHeight = "10",
            padColorR = "255",
            padColorG = "0",
            padColorB = "16",
        )
        assertTrue(rgb.validationIssues().isEmpty())
        assertEquals(RgbColor(255u.toUByte(), 0u.toUByte(), 16u.toUByte()), rgb.toSpatialFilter()?.pad?.colorRgb)
        assertNull(rgb.toSpatialFilter()?.pad?.colorHex)
    }

    @Test
    fun `rotate and flips map into the spatial chain`() {
        val draft = FxDraft(rotateDegrees = 270, flipH = true, flipV = true)
        assertEquals(3, draft.activeCount)
        val spatial = draft.toSpatialFilter()
        assertEquals(270.toUShort(), spatial?.rotateDegrees)
        assertEquals(true, spatial?.flipH)
        assertEquals(true, spatial?.flipV)
    }

    @Test
    fun `trim pairs are validated`() {
        assertTrue(
            FxDraft(temporalStartMs = "100").validationIssues()
                .contains(FxValidationIssue.TrimIncomplete),
        )
        assertTrue(
            FxDraft(temporalStartMs = "200", temporalEndMs = "100").validationIssues()
                .contains(FxValidationIssue.TrimReversed),
        )
        assertTrue(
            FxDraft(audioStartMs = "100", audioEndMs = "100").validationIssues()
                .contains(FxValidationIssue.TrimReversed),
        )
        val valid = FxDraft(temporalStartMs = "100", temporalEndMs = "200")
        assertTrue(valid.validationIssues().isEmpty())
        assertEquals(
            TemporalFilter(startMs = 100uL, endMs = 200uL),
            valid.toTemporalFilter(),
        )
    }

    @Test
    fun `fps speed and volume bounds are enforced`() {
        assertTrue(
            FxDraft(temporalFps = "0")
                .validationIssues()
                .any { it is FxValidationIssue.FpsNotPositiveFinite },
        )
        assertTrue(
            FxDraft(temporalFps = "NaN")
                .validationIssues()
                .any { it is FxValidationIssue.FpsNotPositiveFinite },
        )
        assertTrue(
            FxDraft(audioSpeed = "-1")
                .validationIssues()
                .any { it is FxValidationIssue.SpeedNotPositiveFinite },
        )
        assertTrue(
            FxDraft(audioVolumeDb = "41")
                .validationIssues()
                .any { it is FxValidationIssue.VolumeOutOfRange },
        )
        assertTrue(
            FxDraft(audioVolumeDb = "-121")
                .validationIssues()
                .any { it is FxValidationIssue.VolumeOutOfRange },
        )
        val valid = FxDraft(
            temporalFps = "29.97",
            temporalSpeed = "1.5",
            audioSpeed = "1.5",
            audioVolumeDb = "-6",
        )
        assertTrue(valid.validationIssues().isEmpty())
        assertEquals(29.97, valid.toTemporalFilter()?.fps ?: 0.0, 0.0)
        assertEquals(-6.0, valid.toAudioFilter()?.volumeDb ?: 0.0, 0.0)

        // Native bounds and cross-stage rules are enforced here, not at FFI time.
        assertTrue(
            FxDraft(temporalSpeed = "1.5", audioSpeed = "0.5")
                .validationIssues()
                .contains(FxValidationIssue.TemporalAudioSpeedMismatch),
        )
        assertTrue(
            FxDraft(
                temporalStartMs = "0",
                temporalEndMs = "1000",
                audioStartMs = "0",
                audioEndMs = "500",
            ).validationIssues().contains(FxValidationIssue.TemporalAudioTrimMismatch),
        )
        assertTrue(
            FxDraft(temporalSpeed = "100")
                .validationIssues()
                .any { it is FxValidationIssue.SpeedOutOfRange },
        )
        assertTrue(
            FxDraft(temporalFps = "2000")
                .validationIssues()
                .any { it is FxValidationIssue.FpsOutOfRange },
        )
    }

    @Test
    fun `unparseable numbers are reported instead of silently dropped`() {
        val draft = FxDraft(cropWidth = "abc", cropHeight = "10")
        assertTrue(
            draft.validationIssues().any {
                it is FxValidationIssue.NotANumber && it.field == "crop width"
            },
        )
    }

    @Test
    fun `active count tracks every filled stage`() {
        val draft = FxDraft(
            scaleWidth = "10",
            scaleHeight = "10",
            cropWidth = "5",
            cropHeight = "5",
            padWidth = "6",
            padHeight = "6",
            rotateDegrees = 90,
            flipH = true,
            temporalStartMs = "1",
            temporalEndMs = "2",
            temporalFps = "24",
            audioVolumeDb = "-3",
        )
        assertEquals(8, draft.activeCount)
    }
}
