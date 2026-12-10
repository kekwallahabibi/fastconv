package com.fastconv.android.ui.theme

import android.animation.ValueAnimator
import androidx.compose.animation.core.AnimationSpec
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.SpringSpec
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalInspectionMode
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner

/**
 * A named spring configuration.
 *
 * Material 3 Expressive distinguishes *spatial* motion (position, size and
 * shape, slightly bouncy) from *effects* motion (color and opacity, critically
 * damped so nothing overshoots). Keeping the numbers in a plain value type
 * makes the damping invariants testable on the JVM.
 */
data class SpringToken(
    val dampingRatio: Float,
    val stiffness: Float,
) {
    init {
        require(dampingRatio > 0f) { "dampingRatio must be positive, was $dampingRatio" }
        require(stiffness > 0f) { "stiffness must be positive, was $stiffness" }
    }

    /** True for the organic, slightly overshooting spatial springs. */
    val isBouncy: Boolean get() = dampingRatio < 1f

    fun <T> animationSpec(visibilityThreshold: T? = null): SpringSpec<T> = spring(
        dampingRatio = dampingRatio,
        stiffness = stiffness,
        visibilityThreshold = visibilityThreshold,
    )
}

/** Expressive motion tokens. */
object ExpressiveMotion {
    /** Quick spatial response: press feedback, chevrons, selection. */
    val spatialFast: SpringToken = SpringToken(
        dampingRatio = 0.60f,
        stiffness = Spring.StiffnessMediumLow,
    )

    /** Default spatial motion: sheets, cards, morphing shapes. */
    val spatialDefault: SpringToken = SpringToken(
        dampingRatio = 0.65f,
        stiffness = Spring.StiffnessMedium,
    )

    /** Large spatial transitions: page and hero changes. */
    val spatialSlow: SpringToken = SpringToken(
        dampingRatio = 0.70f,
        stiffness = Spring.StiffnessLow,
    )

    /** Color/opacity changes: no overshoot. */
    val effectsFast: SpringToken = SpringToken(
        dampingRatio = 1f,
        stiffness = Spring.StiffnessMedium,
    )

    /** Default color/opacity change: no overshoot. */
    val effectsDefault: SpringToken = SpringToken(
        dampingRatio = 1f,
        stiffness = Spring.StiffnessLow,
    )

    /** Replaces every spring when the system animator scale is zero. */
    val reducedMotionSpec: AnimationSpec<Float> = snap()
}

/**
 * Whether animations should be reduced.
 *
 * Honors the system-wide animator duration scale (accessibility "Remove
 * animations") and can be overridden explicitly for previews and tests. The
 * system value is re-read on every activity resume, because changing it does
 * not otherwise invalidate the composition.
 */
@Composable
fun rememberReducedMotion(explicitValue: Boolean? = null): Boolean {
    if (explicitValue != null) return explicitValue
    if (LocalInspectionMode.current) return false
    val lifecycleOwner = LocalLifecycleOwner.current
    var reducedMotion by remember { mutableStateOf(!ValueAnimator.areAnimatorsEnabled()) }
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                // Authoritative accessibility signal: false when the system
                // animator duration scale is 0 ("Remove animations").
                reducedMotion = !ValueAnimator.areAnimatorsEnabled()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    return reducedMotion
}
