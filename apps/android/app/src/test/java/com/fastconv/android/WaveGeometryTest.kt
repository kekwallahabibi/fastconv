package com.fastconv.android

import com.fastconv.android.ui.components.WaveGeometry
import com.fastconv.android.ui.components.WaveProgressPolicy
import kotlin.math.PI
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class WaveGeometryTest {

    @Test
    fun `clamps every drawable dimension`() {
        val tiny = WaveGeometry(amplitude = -3f, wavelength = 1f, strokeWidth = 99f).clamped()
        assertFloatEquals(0f, tiny.amplitude, 0f)
        assertFloatEquals(WaveGeometry.MIN_WAVELENGTH, tiny.wavelength, 0f)
        assertFloatEquals(WaveGeometry.MAX_STROKE_WIDTH, tiny.strokeWidth, 0f)

        val huge = WaveGeometry(amplitude = 99f, wavelength = 9_999f, strokeWidth = 0.1f).clamped()
        assertFloatEquals(WaveGeometry.MAX_AMPLITUDE, huge.amplitude, 0f)
        assertFloatEquals(WaveGeometry.MAX_WAVELENGTH, huge.wavelength, 0f)
        assertFloatEquals(WaveGeometry.MIN_STROKE_WIDTH, huge.strokeWidth, 0f)
    }

    @Test
    fun `companion clamp is equivalent to instance clamp`() {
        val direct = WaveGeometry(3f, 10f, 4f, 0.5f).clamped()
        val viaCompanion = WaveGeometry.clamped(3f, 10f, 4f, 0.5f)
        assertEquals(direct, viaCompanion)
    }

    @Test
    fun `wave is periodic in the wavelength`() {
        val wave = WaveGeometry(amplitude = 4f, wavelength = 16f, strokeWidth = 2f)
        assertFloatEquals(wave.verticalOffsetAt(0f), wave.verticalOffsetAt(16f), 0.001f)
        assertFloatEquals(wave.verticalOffsetAt(3f), wave.verticalOffsetAt(19f), 0.001f)
    }

    @Test
    fun `zero amplitude is flat`() {
        val flat = WaveGeometry(amplitude = 0f, wavelength = 12f, strokeWidth = 2f)
        flat.sampleOffsets(width = 48f, sampleCount = 16).forEach { offset ->
            assertFloatEquals(0f, offset, 0f)
        }
    }

    @Test
    fun `phase shifts the wave`() {
        val base = WaveGeometry(amplitude = 4f, wavelength = 16f, strokeWidth = 2f)
        val shifted = base.copy(phase = (PI / 2).toFloat())
        assertFloatEquals(4f, shifted.verticalOffsetAt(0f), 0.001f)
        assertFloatEquals(0f, base.verticalOffsetAt(0f), 0.001f)
    }

    @Test
    fun `radial offset uses the same wave over arc length`() {
        val wave = WaveGeometry(amplitude = 2f, wavelength = 20f, strokeWidth = 3f, phase = 0.25f)
        assertFloatEquals(wave.verticalOffsetAt(12f), wave.radialOffsetAt(12f), 0f)
    }

    @Test
    fun `non-positive wavelength yields a finite zero offset`() {
        listOf(0f, -8f).forEach { wavelength ->
            val degenerate = WaveGeometry(amplitude = 4f, wavelength = wavelength, strokeWidth = 2f)
            val offset = degenerate.verticalOffsetAt(12f)
            assertFloatEquals(0f, offset, 0f)
            assertTrue("wavelength=$wavelength must be finite", offset.isFinite())
            assertFalse("wavelength=$wavelength must not be NaN", offset.isNaN())
        }
    }

    @Test
    fun `sample offsets span the full width`() {
        val wave = WaveGeometry(amplitude = 2f, wavelength = 10f, strokeWidth = 2f)
        val samples = wave.sampleOffsets(width = 20f, sampleCount = 5)
        assertEquals(5, samples.size)
        assertFloatEquals(wave.verticalOffsetAt(0f), samples.first(), 0.001f)
        assertFloatEquals(wave.verticalOffsetAt(20f), samples.last(), 0.001f)

        assertEquals(1, wave.sampleOffsets(width = 20f, sampleCount = 1).size)
        assertEquals(1, wave.sampleOffsets(width = 20f, sampleCount = 0).size)
        assertEquals(
            WaveGeometry.MAX_SAMPLES,
            wave.sampleOffsets(width = 20f, sampleCount = Int.MAX_VALUE).size,
        )
    }

    @Test
    fun `fraction target clamps and keeps the indeterminate sweep full`() {
        assertFloatEquals(1f, WaveProgressPolicy.fractionTarget(null), 0f)
        assertFloatEquals(0f, WaveProgressPolicy.fractionTarget(-1f), 0f)
        assertFloatEquals(0.25f, WaveProgressPolicy.fractionTarget(0.25f), 0f)
        assertFloatEquals(1f, WaveProgressPolicy.fractionTarget(3f), 0f)
    }
}
