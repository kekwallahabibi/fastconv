package com.fastconv.android

import androidx.compose.ui.graphics.Color
import com.fastconv.android.ui.theme.ColorContrast
import com.fastconv.android.ui.theme.toHexString
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ColorContrastTest {

    @Test
    fun `black on white is the maximum ratio`() {
        assertFloatEquals(21f, ColorContrast(Color.Black, Color.White).ratio, 0.001f)
        assertFloatEquals(21f, ColorContrast(Color.White, Color.Black).ratio, 0.001f)
    }

    @Test
    fun `identical colors have no contrast`() {
        assertFloatEquals(1f, ColorContrast(Color.White, Color.White).ratio, 0.001f)
        assertFloatEquals(1f, ColorContrast(Color.Black, Color.Black).ratio, 0.001f)
    }

    @Test
    fun `ratio is symmetric`() {
        val color = Color(0xFF007B8A)
        assertFloatEquals(
            ColorContrast(color, Color.White).ratio,
            ColorContrast(Color.White, color).ratio,
            0.0001f,
        )
    }

    @Test
    fun `relative luminance anchors`() {
        assertFloatEquals(0f, ColorContrast.relativeLuminance(Color.Black), 0.0001f)
        assertFloatEquals(1f, ColorContrast.relativeLuminance(Color.White), 0.0001f)
    }

    @Test
    fun `aa thresholds are applied to the ratio`() {
        val passing = ColorContrast(Color(0xFF101216), Color.White)
        assertTrue(passing.passesAaNormalText())
        assertTrue(passing.passesAaLargeText())
        assertTrue(passing.passesAaUiComponent())

        val failing = ColorContrast(Color(0xFFE2E6EC), Color.White)
        assertFalse(failing.passesAaNormalText())
        assertFalse(failing.passesAaLargeText())
    }

    @Test
    fun `translucent foreground is composited over the background`() {
        // sRGB colors store 8-bit channels, so the effective alpha is 128/255
        // rather than exactly 0.5; the expected gray must use the same value.
        val translucentBlack = Color.Black.copy(alpha = 0.5f)
        val expectedGray = 1f - translucentBlack.alpha
        assertFloatEquals(
            ColorContrast(Color(expectedGray, expectedGray, expectedGray), Color.White).ratio,
            ColorContrast(translucentBlack, Color.White).ratio,
            0.001f,
        )

        val translucentTeal = Color(0.1f, 0.6f, 0.7f).copy(alpha = 0.4f)
        val background = Color(0.8f, 0.2f, 0.3f)
        val alpha = translucentTeal.alpha
        val inverse = 1f - alpha
        val expectedComposite = Color(
            red = translucentTeal.red * alpha + background.red * inverse,
            green = translucentTeal.green * alpha + background.green * inverse,
            blue = translucentTeal.blue * alpha + background.blue * inverse,
        )
        assertFloatEquals(
            ColorContrast(expectedComposite, background).ratio,
            ColorContrast(translucentTeal, background).ratio,
            0.001f,
        )
    }

    @Test
    fun `hex rendering is pure and stable`() {
        assertEquals("#007B8A", Color(0xFF007B8A).toHexString())
        assertEquals("#0E0F12", Color(0xFF0E0F12).toHexString())
        assertEquals("#FFFFFF", Color.White.toHexString())
    }
}
