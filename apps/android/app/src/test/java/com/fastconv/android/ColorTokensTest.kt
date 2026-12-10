package com.fastconv.android

import androidx.compose.ui.graphics.Color
import com.fastconv.android.ui.theme.ColorContrast
import com.fastconv.android.ui.theme.DarkSemanticColors
import com.fastconv.android.ui.theme.ExpressiveTealDarkColorScheme
import com.fastconv.android.ui.theme.ExpressiveTealLightColorScheme
import com.fastconv.android.ui.theme.LightSemanticColors
import com.fastconv.android.ui.theme.SleekDarkColorScheme
import com.fastconv.android.ui.theme.SleekDarkPalette
import com.fastconv.android.ui.theme.SleekWhiteColorScheme
import com.fastconv.android.ui.theme.SleekWhitePalette
import com.fastconv.android.ui.theme.toHexString
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ColorTokensTest {

    private fun assertHex(expected: Long, actual: Color, name: String) {
        assertEquals("$name must be ${Color(expected).toHexString()}", Color(expected), actual)
        assertEquals("$name", Color(expected).toHexString(), actual.toHexString())
    }

    private fun assertContrast(
        name: String,
        foreground: Color,
        background: Color,
        minimum: Float,
    ) {
        val contrast = ColorContrast(foreground, background)
        assertTrue(
            "$name: ${contrast.ratio} (${foreground.toHexString()} on " +
                "${background.toHexString()}) must be >= $minimum",
            contrast.ratio >= minimum,
        )
    }

    @Test
    fun `sleek white palette matches the design tokens`() {
        assertHex(0xFFFFFFFF, SleekWhitePalette.canvas, "Sleek White canvas")
        assertHex(0xFFF6F7F9, SleekWhitePalette.surfaceContainerLow, "Sleek White container low")
        assertHex(0xFFECEFF3, SleekWhitePalette.surfaceContainer, "Sleek White container")
        assertHex(0xFFE5E9F0, SleekWhitePalette.surfaceContainerHigh, "Sleek White container high")
        assertHex(0xFF101216, SleekWhitePalette.ink, "Sleek White ink")
        assertHex(0xFFE2E6EC, SleekWhitePalette.outlineVariant, "Sleek White outline variant")
        assertHex(0xFF007B8A, SleekWhitePalette.primary, "Sleek White primary")
        assertHex(0xFFFFFFFF, SleekWhitePalette.onPrimary, "Sleek White on primary")
    }

    @Test
    fun `sleek dark palette matches the design tokens`() {
        assertHex(0xFF0E0F12, SleekDarkPalette.canvas, "Sleek Dark canvas")
        assertHex(0xFF16181D, SleekDarkPalette.surfaceContainerLow, "Sleek Dark container low")
        assertHex(0xFF1E2128, SleekDarkPalette.surfaceContainer, "Sleek Dark container")
        assertHex(0xFF272B34, SleekDarkPalette.surfaceContainerHigh, "Sleek Dark container high")
        assertHex(0xFFF1F3F7, SleekDarkPalette.ink, "Sleek Dark ink")
        assertHex(0xFF6ED6E4, SleekDarkPalette.primary, "Sleek Dark primary")
        assertHex(0xFF00363D, SleekDarkPalette.onPrimary, "Sleek Dark on primary")
    }

    @Test
    fun `semantic warning tokens match the design specification`() {
        assertHex(0xFF9A6B00, LightSemanticColors.warning, "Light warning")
        assertHex(0xFFE0C06E, DarkSemanticColors.warning, "Dark warning")
        assertHex(0xFFB3261E, LightSemanticColors.error, "Light error")
        assertHex(0xFFFFB4AB, DarkSemanticColors.error, "Dark error")
    }

    @Test
    fun `color schemes map the brand palettes onto material roles`() {
        assertEquals(SleekWhitePalette.canvas, SleekWhiteColorScheme.background)
        assertEquals(SleekWhitePalette.canvas, SleekWhiteColorScheme.surface)
        assertEquals(SleekWhitePalette.ink, SleekWhiteColorScheme.onSurface)
        assertEquals(SleekWhitePalette.surfaceContainerLow, SleekWhiteColorScheme.surfaceContainerLow)
        assertEquals(SleekWhitePalette.surfaceContainer, SleekWhiteColorScheme.surfaceContainer)
        assertEquals(SleekWhitePalette.surfaceContainerHigh, SleekWhiteColorScheme.surfaceContainerHigh)
        assertEquals(SleekWhitePalette.outlineVariant, SleekWhiteColorScheme.outlineVariant)
        assertEquals(SleekWhitePalette.primary, SleekWhiteColorScheme.primary)
        assertEquals(SleekWhitePalette.onPrimary, SleekWhiteColorScheme.onPrimary)
        assertEquals(LightSemanticColors.error, SleekWhiteColorScheme.error)

        assertEquals(SleekDarkPalette.canvas, SleekDarkColorScheme.background)
        assertEquals(SleekDarkPalette.canvas, SleekDarkColorScheme.surface)
        assertEquals(SleekDarkPalette.ink, SleekDarkColorScheme.onSurface)
        assertEquals(SleekDarkPalette.surfaceContainerLow, SleekDarkColorScheme.surfaceContainerLow)
        assertEquals(SleekDarkPalette.surfaceContainer, SleekDarkColorScheme.surfaceContainer)
        assertEquals(SleekDarkPalette.surfaceContainerHigh, SleekDarkColorScheme.surfaceContainerHigh)
        assertEquals(SleekDarkPalette.primary, SleekDarkColorScheme.primary)
        assertEquals(SleekDarkPalette.onPrimary, SleekDarkColorScheme.onPrimary)
        assertEquals(DarkSemanticColors.error, SleekDarkColorScheme.error)
    }

    @Test
    fun `dynamic fallback keeps the teal identity`() {
        assertHex(0xFF00696E, ExpressiveTealLightColorScheme.primary, "Teal light primary")
        assertHex(0xFF80D4DA, ExpressiveTealDarkColorScheme.primary, "Teal dark primary")
        assertHex(0xFFF7FAFA, ExpressiveTealLightColorScheme.background, "Teal light background")
        assertHex(0xFF0E1414, ExpressiveTealDarkColorScheme.background, "Teal dark background")
    }

    @Test
    fun `surface container tones layer away from the canvas`() {
        val canvas = ColorContrast.relativeLuminance(SleekWhitePalette.canvas)
        val low = ColorContrast.relativeLuminance(SleekWhitePalette.surfaceContainerLow)
        val container = ColorContrast.relativeLuminance(SleekWhitePalette.surfaceContainer)
        val high = ColorContrast.relativeLuminance(SleekWhitePalette.surfaceContainerHigh)
        assertTrue("light tones must darken with elevation", canvas > low && low > container && container > high)

        val darkCanvas = ColorContrast.relativeLuminance(SleekDarkPalette.canvas)
        val darkLow = ColorContrast.relativeLuminance(SleekDarkPalette.surfaceContainerLow)
        val darkContainer = ColorContrast.relativeLuminance(SleekDarkPalette.surfaceContainer)
        val darkHigh = ColorContrast.relativeLuminance(SleekDarkPalette.surfaceContainerHigh)
        assertTrue(
            "dark tones must lighten with elevation",
            darkCanvas < darkLow && darkLow < darkContainer && darkContainer < darkHigh,
        )
    }

    @Test
    fun `every text pair passes wcag aa`() {
        assertContrast("White ink on canvas", SleekWhitePalette.ink, SleekWhitePalette.canvas, 4.5f)
        assertContrast("White ink on low", SleekWhitePalette.ink, SleekWhitePalette.surfaceContainerLow, 4.5f)
        assertContrast("White ink on container", SleekWhitePalette.ink, SleekWhitePalette.surfaceContainer, 4.5f)
        assertContrast("White ink on high", SleekWhitePalette.ink, SleekWhitePalette.surfaceContainerHigh, 4.5f)
        assertContrast("White primary on canvas", SleekWhitePalette.primary, SleekWhitePalette.canvas, 4.5f)
        assertContrast("White primary on low", SleekWhitePalette.primary, SleekWhitePalette.surfaceContainerLow, 4.5f)
        assertContrast("White onPrimary", SleekWhitePalette.onPrimary, SleekWhitePalette.primary, 4.5f)
        assertContrast("White onSurfaceVariant", SleekWhiteColorScheme.onSurfaceVariant, SleekWhiteColorScheme.surface, 4.5f)
        assertContrast("White outline (UI)", SleekWhiteColorScheme.outline, SleekWhiteColorScheme.surface, 3f)

        assertContrast("Dark ink on canvas", SleekDarkPalette.ink, SleekDarkPalette.canvas, 4.5f)
        assertContrast("Dark ink on low", SleekDarkPalette.ink, SleekDarkPalette.surfaceContainerLow, 4.5f)
        assertContrast("Dark ink on container", SleekDarkPalette.ink, SleekDarkPalette.surfaceContainer, 4.5f)
        assertContrast("Dark ink on high", SleekDarkPalette.ink, SleekDarkPalette.surfaceContainerHigh, 4.5f)
        assertContrast("Dark primary on canvas", SleekDarkPalette.primary, SleekDarkPalette.canvas, 4.5f)
        assertContrast("Dark onPrimary", SleekDarkPalette.onPrimary, SleekDarkPalette.primary, 4.5f)
        assertContrast("Dark onSurfaceVariant", SleekDarkColorScheme.onSurfaceVariant, SleekDarkColorScheme.surface, 4.5f)
        assertContrast("Dark outline (UI)", SleekDarkColorScheme.outline, SleekDarkColorScheme.surface, 3f)

        assertContrast("Light warning", LightSemanticColors.warning, SleekWhitePalette.canvas, 4.5f)
        assertContrast("Light onWarning", LightSemanticColors.onWarning, LightSemanticColors.warning, 4.5f)
        assertContrast(
            "Light onWarningContainer",
            LightSemanticColors.onWarningContainer,
            LightSemanticColors.warningContainer,
            4.5f,
        )
        assertContrast("Light success", LightSemanticColors.success, SleekWhitePalette.canvas, 4.5f)
        assertContrast("Light onSuccess", LightSemanticColors.onSuccess, LightSemanticColors.success, 4.5f)
        assertContrast(
            "Light onSuccessContainer",
            LightSemanticColors.onSuccessContainer,
            LightSemanticColors.successContainer,
            4.5f,
        )
        assertContrast("Light error", LightSemanticColors.error, SleekWhitePalette.canvas, 4.5f)
        assertContrast("Light onError", LightSemanticColors.onError, LightSemanticColors.error, 4.5f)
        assertContrast(
            "Light onErrorContainer",
            LightSemanticColors.onErrorContainer,
            LightSemanticColors.errorContainer,
            4.5f,
        )

        assertContrast("Dark warning", DarkSemanticColors.warning, SleekDarkPalette.canvas, 4.5f)
        assertContrast("Dark onWarning", DarkSemanticColors.onWarning, DarkSemanticColors.warning, 4.5f)
        assertContrast(
            "Dark onWarningContainer",
            DarkSemanticColors.onWarningContainer,
            DarkSemanticColors.warningContainer,
            4.5f,
        )
        assertContrast("Dark success", DarkSemanticColors.success, SleekDarkPalette.canvas, 4.5f)
        assertContrast("Dark onSuccess", DarkSemanticColors.onSuccess, DarkSemanticColors.success, 4.5f)
        assertContrast(
            "Dark onSuccessContainer",
            DarkSemanticColors.onSuccessContainer,
            DarkSemanticColors.successContainer,
            4.5f,
        )
        assertContrast("Dark error", DarkSemanticColors.error, SleekDarkPalette.canvas, 4.5f)
        assertContrast("Dark onError", DarkSemanticColors.onError, DarkSemanticColors.error, 4.5f)
        assertContrast(
            "Dark onErrorContainer",
            DarkSemanticColors.onErrorContainer,
            DarkSemanticColors.errorContainer,
            4.5f,
        )

        assertContrast(
            "Teal light primary",
            ExpressiveTealLightColorScheme.primary,
            ExpressiveTealLightColorScheme.background,
            4.5f,
        )
        assertContrast(
            "Teal light onPrimary",
            ExpressiveTealLightColorScheme.onPrimary,
            ExpressiveTealLightColorScheme.primary,
            4.5f,
        )
        assertContrast(
            "Teal light onSurface",
            ExpressiveTealLightColorScheme.onSurface,
            ExpressiveTealLightColorScheme.surface,
            4.5f,
        )
        assertContrast(
            "Teal light onSurfaceVariant",
            ExpressiveTealLightColorScheme.onSurfaceVariant,
            ExpressiveTealLightColorScheme.surface,
            4.5f,
        )
        assertContrast(
            "Teal dark primary",
            ExpressiveTealDarkColorScheme.primary,
            ExpressiveTealDarkColorScheme.background,
            4.5f,
        )
        assertContrast(
            "Teal dark onPrimary",
            ExpressiveTealDarkColorScheme.onPrimary,
            ExpressiveTealDarkColorScheme.primary,
            4.5f,
        )
        assertContrast(
            "Teal dark onSurface",
            ExpressiveTealDarkColorScheme.onSurface,
            ExpressiveTealDarkColorScheme.surface,
            4.5f,
        )
        assertContrast(
            "Teal dark onSurfaceVariant",
            ExpressiveTealDarkColorScheme.onSurfaceVariant,
            ExpressiveTealDarkColorScheme.surface,
            4.5f,
        )
    }

    @Test
    fun `accent colors stay legible as ui graphics on every container`() {
        // Dividers are decorative hairlines, but accents used for icons,
        // focus rings and selection indicators still need 3:1 as UI graphics.
        assertContrast("White primary UI on high", SleekWhitePalette.primary, SleekWhitePalette.surfaceContainerHigh, 3f)
        assertContrast("White primary UI on container", SleekWhitePalette.primary, SleekWhitePalette.surfaceContainer, 3f)
        assertContrast("Dark primary UI on high", SleekDarkPalette.primary, SleekDarkPalette.surfaceContainerHigh, 3f)
    }
}
