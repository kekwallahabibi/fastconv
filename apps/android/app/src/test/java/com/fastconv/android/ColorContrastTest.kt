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
        val translucentBlack = Color.Black.copy(alpha = 0.5f)
        val composited = ColorContrast(translucentBlack, Color.White).ratio
        val opaqueMidGray = ColorContrast(Color(0.5f, 0.5f, 0.5f), Color.White).ratio
        assertFloatEquals(opaqueMidGray, composited, 0.01f)
    }

    @Test
    fun `hex rendering is pure and stable`() {
        assertEquals("#007B8A", Color(0xFF007B8A).toHexString())
        assertEquals("#0E0F12", Color(0xFF0E0F12).toHexString())
        assertEquals("#FFFFFF", Color.White.toHexString())
    }
}
