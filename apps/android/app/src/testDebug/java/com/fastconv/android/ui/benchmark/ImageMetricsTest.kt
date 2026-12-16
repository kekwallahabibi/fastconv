package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageMetricsTest {

    private val black = 0xFF000000.toInt()
    private val white = 0xFFFFFFFF.toInt()
    private val red = 0xFFFF0000.toInt()
    private val redTransparent = 0x00FF0000

    @Test
    fun identicalPixelsHaveInfinitePsnr() {
        val pixels = intArrayOf(black, white, red)
        assertTrue(ImageMetrics.psnrDb(pixels, pixels.copyOf()).isInfinite())
        assertTrue(ImageMetrics.exactRgb(pixels, pixels.copyOf()))
    }

    @Test
    fun oneFullyDifferentPixelIsZeroDb() {
        assertEquals(0.0, ImageMetrics.psnrDb(intArrayOf(black), intArrayOf(white)), 0.000_1)
    }

    @Test
    fun psnrAveragesOverAllPixels() {
        // One identical pair plus one black/white pair: MSE halves, PSNR +3.01 dB.
        val reference = intArrayOf(black, black)
        val candidate = intArrayOf(black, white)
        assertEquals(10 * kotlin.math.log10(2.0), ImageMetrics.psnrDb(reference, candidate), 0.000_1)
    }

    @Test
    fun exactRgbIgnoresAlpha() {
        assertTrue(ImageMetrics.exactRgb(intArrayOf(redTransparent), intArrayOf(red)))
        assertFalse(ImageMetrics.exactRgb(intArrayOf(red), intArrayOf(white)))
    }

    @Test(expected = IllegalArgumentException::class)
    fun mismatchedSizesAreRejected() {
        ImageMetrics.psnrDb(intArrayOf(black), intArrayOf(black, white))
    }

    @Test
    fun downsampleKeepsDimensionsWhenUnderCap() {
        val pixels = IntArray(4) { it }
        val sampled = ImageMetrics.downsample(pixels, 2, 2, maxPixels = 16)
        assertEquals(2, sampled.width)
        assertEquals(2, sampled.height)
        assertTrue(pixels contentEquals sampled.pixels)
    }

    @Test
    fun downsampleSamplesOnARegularGrid() {
        val width = 4
        val height = 4
        val pixels = IntArray(width * height) { it }
        val sampled = ImageMetrics.downsample(pixels, width, height, maxPixels = 4)
        assertEquals(2, sampled.width)
        assertEquals(2, sampled.height)
        assertEquals(pixels[0], sampled.pixels[0])
        assertEquals(pixels[2], sampled.pixels[1])
        assertEquals(pixels[2 * width], sampled.pixels[2])
        assertEquals(pixels[2 * width + 2], sampled.pixels[3])
    }
}
