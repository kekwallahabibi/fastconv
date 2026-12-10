package com.fastconv.android.ui.theme

import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.snap
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Shapes
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * M3 Expressive shape scale.
 *
 * Generous 20/28/32 dp corners with pill and squircle extremes, plus the
 * Material [material] scale that is handed to `MaterialExpressiveTheme`.
 */
@Immutable
data class ExpressiveShapes(
    val material: Shapes,
    val mediumCorner: Dp = 20.dp,
    val largeCorner: Dp = 28.dp,
    val extraLargeCorner: Dp = 32.dp,
    val pill: Shape = RoundedCornerShape(50),
    val squircle: Shape = RoundedCornerShape(32.dp),
) {
    companion object {
        val Default: ExpressiveShapes = ExpressiveShapes(
            material = Shapes(
                extraSmall = RoundedCornerShape(8.dp),
                small = RoundedCornerShape(12.dp),
                medium = RoundedCornerShape(20.dp),
                large = RoundedCornerShape(28.dp),
                extraLarge = RoundedCornerShape(32.dp),
            ),
        )
    }
}

/** Linear corner interpolation used by the morphing shape helpers. */
fun morphCorner(collapsed: Dp, expanded: Dp, fraction: Float): Dp {
    val clamped = fraction.coerceIn(0f, 1f)
    return collapsed + (expanded - collapsed) * clamped
}

/**
 * Animates a rounded rectangle toward a squircle/pill when [expanded].
 *
 * Reduced motion snaps straight to the target corner instead of springing.
 */
@Composable
fun rememberExpressiveMorphShape(
    expanded: Boolean,
    pressed: Boolean = false,
    collapsedCorner: Dp = ExpressiveShapes.Default.mediumCorner,
    expandedCorner: Dp = ExpressiveShapes.Default.largeCorner,
    reducedMotion: Boolean = LocalReducedMotion.current,
    label: String = "ExpressiveMorphShape",
): Shape {
    val target = if (expanded || pressed) expandedCorner else collapsedCorner
    val animatedCorner by animateDpAsState(
        targetValue = target,
        animationSpec = if (reducedMotion) {
            snap()
        } else {
            ExpressiveMotion.spatialDefault.animationSpec()
        },
        label = label,
    )
    return remember(animatedCorner) { RoundedCornerShape(animatedCorner) }
}

/** Clips [this] with a shape that morphs when [expanded] changes. */
@Composable
fun Modifier.expressiveMorphClip(
    expanded: Boolean,
    pressed: Boolean = false,
    collapsedCorner: Dp = ExpressiveShapes.Default.mediumCorner,
    expandedCorner: Dp = ExpressiveShapes.Default.largeCorner,
    reducedMotion: Boolean = LocalReducedMotion.current,
): Modifier = clip(
    rememberExpressiveMorphShape(
        expanded = expanded,
        pressed = pressed,
        collapsedCorner = collapsedCorner,
        expandedCorner = expandedCorner,
        reducedMotion = reducedMotion,
    ),
)
