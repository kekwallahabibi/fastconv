package com.fastconv.android.ui.theme

import androidx.compose.ui.graphics.Color
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * WCAG 2.1 contrast math.
 *
 * Kept as a plain value type so the palette invariants can be verified on the
 * JVM without an Android runtime. Colors are assumed to be opaque unless an
 * alpha channel is set, in which case the foreground is composited over the
 * background first.
 */
data class ColorContrast(
    val foreground: Color,
    val background: Color,
) {
    val ratio: Float get() = contrastRatio(foreground, background)

    fun passesAaNormalText(): Boolean = ratio >= AaNormalText

    fun passesAaLargeText(): Boolean = ratio >= AaLargeText

    fun passesAaUiComponent(): Boolean = ratio >= AaUiComponent

    companion object {
        /** WCAG AA for normal text. */
        const val AaNormalText: Float = 4.5f

        /** WCAG AA for large text and meaningful UI graphics. */
        const val AaLargeText: Float = 3.0f

        /** WCAG AA for non-text UI components and graphical objects. */
        const val AaUiComponent: Float = 3.0f

        fun contrastRatio(foreground: Color, background: Color): Float {
            val opaqueForeground = foreground.over(background)
            val first = relativeLuminance(opaqueForeground)
            val second = relativeLuminance(background)
            val lighter = maxOf(first, second)
            val darker = minOf(first, second)
            return (lighter + 0.05f) / (darker + 0.05f)
        }

        /** WCAG relative luminance of an sRGB color. */
        fun relativeLuminance(color: Color): Float {
            val red = linearize(color.red)
            val green = linearize(color.green)
            val blue = linearize(color.blue)
            return 0.2126f * red + 0.7152f * green + 0.0722f * blue
        }

        private fun linearize(channel: Float): Float {
            val clamped = channel.coerceIn(0f, 1f)
            return if (clamped <= 0.04045f) {
                clamped / 12.92f
            } else {
                ((clamped + 0.055f) / 1.055f).pow(2.4f)
            }
        }
    }
}

/** Source-over compositing of a possibly translucent foreground. */
private fun Color.over(background: Color): Color {
    if (alpha >= 1f) return this
    val inverse = 1f - alpha
    return Color(
        red = red * alpha + background.red * inverse,
        green = green * alpha + background.green * inverse,
        blue = blue * alpha + background.blue * inverse,
        alpha = 1f,
    )
}

/** `#RRGGBB` rendering used in assertion messages (pure, no `android.graphics`). */
fun Color.toHexString(): String {
    fun channel(value: Float): String =
        (value * 255f).roundToInt().coerceIn(0, 255).toString(16).padStart(2, '0')
    return "#${channel(red)}${channel(green)}${channel(blue)}".uppercase()
}
