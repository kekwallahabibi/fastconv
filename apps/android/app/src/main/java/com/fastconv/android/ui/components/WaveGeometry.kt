package com.fastconv.android.ui.components

import kotlin.math.PI
import kotlin.math.sin

/**
 * Pure sinusoidal geometry behind the wavy progress indicators.
 *
 * Values are unit-agnostic (the composables feed density-independent pixels),
 * so the clamping rules and the wave math are 100% JVM-testable.
 */
data class WaveGeometry(
    val amplitude: Float,
    val wavelength: Float,
    val strokeWidth: Float,
    val phase: Float = 0f,
) {
    /** Returns a copy with every dimension forced into its drawable range. */
    fun clamped(): WaveGeometry = copy(
        amplitude = amplitude.coerceIn(0f, MAX_AMPLITUDE),
        wavelength = wavelength.coerceIn(MIN_WAVELENGTH, MAX_WAVELENGTH),
        strokeWidth = strokeWidth.coerceIn(MIN_STROKE_WIDTH, MAX_STROKE_WIDTH),
    )

    /** Vertical displacement of the wave at [distance] along its axis. */
    fun verticalOffsetAt(distance: Float): Float {
        // A non-positive wavelength would divide by zero and produce NaN, which
        // poisons every Path coordinate; a flat wave is the safe fallback.
        if (wavelength <= 0f) return 0f
        return amplitude * sin(TWO_PI * (distance / wavelength) + phase)
    }

    /** Radial displacement used when the wave wraps around a circle. */
    fun radialOffsetAt(arcLength: Float): Float = verticalOffsetAt(arcLength)

    /** Samples [sampleCount] vertical offsets across [width]. */
    fun sampleOffsets(width: Float, sampleCount: Int): List<Float> {
        if (sampleCount <= 1) return listOf(verticalOffsetAt(0f))
        val samples = sampleCount.coerceAtMost(MAX_SAMPLES)
        val span = width.coerceAtLeast(0f)
        val step = span / (samples - 1)
        return List(samples) { index -> verticalOffsetAt(index * step) }
    }

    companion object {
        const val MIN_WAVELENGTH: Float = 8f
        const val MAX_WAVELENGTH: Float = 512f
        const val MAX_AMPLITUDE: Float = 12f
        const val MIN_STROKE_WIDTH: Float = 1f
        const val MAX_STROKE_WIDTH: Float = 16f

        /** Hard cap so a caller cannot force an unbounded sample allocation. */
        const val MAX_SAMPLES: Int = 4096

        private val TWO_PI: Float = (2.0 * PI).toFloat()

        fun clamped(
            amplitude: Float,
            wavelength: Float,
            strokeWidth: Float,
            phase: Float = 0f,
        ): WaveGeometry = WaveGeometry(
            amplitude = amplitude,
            wavelength = wavelength,
            strokeWidth = strokeWidth,
            phase = phase,
        ).clamped()
    }
}
