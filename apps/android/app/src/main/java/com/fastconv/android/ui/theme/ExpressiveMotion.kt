package com.fastconv.android.ui.theme

import android.animation.ValueAnimator
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.AnimationSpec
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.SpringSpec
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalInspectionMode
import androidx.compose.ui.unit.IntOffset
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

/**
 * Horizontal direction of a top-level tab switch, derived from destination
 * ordinals (Convert < Frames < Stack < Settings).
 *
 * [NONE] covers same-tab, unknown-route and reduced-motion cases: callers
 * snap with no slide instead of guessing a direction.
 */
enum class TabSlideDirection {
    /** Target ordinal is after the source: enter from the right, exit left. */
    FORWARD,

    /** Target ordinal is before the source: enter from the left, exit right. */
    BACKWARD,

    /** Same/unknown destination or reduced motion: no slide. */
    NONE,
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

    /**
     * Pure direction for a tab switch from [fromIndex] to [toIndex] (destination
     * ordinals). Reduced motion, same index and negative/unknown indices all
     * resolve to [TabSlideDirection.NONE] so the result is a snap, never a
     * guessed slide. JVM-testable without any navigation types.
     */
    fun tabSlideDirection(
        fromIndex: Int,
        toIndex: Int,
        reducedMotion: Boolean,
    ): TabSlideDirection = when {
        reducedMotion || fromIndex < 0 || toIndex < 0 || fromIndex == toIndex ->
            TabSlideDirection.NONE
        toIndex > fromIndex -> TabSlideDirection.FORWARD
        else -> TabSlideDirection.BACKWARD
    }

    /**
     * Route-based overload: resolves both routes against [orderedRoutes]
     * (the destination enum order). Null or unknown routes yield
     * [TabSlideDirection.NONE].
     */
    fun tabSlideDirection(
        fromRoute: String?,
        toRoute: String?,
        orderedRoutes: List<String>,
        reducedMotion: Boolean,
    ): TabSlideDirection = tabSlideDirection(
        fromIndex = orderedRoutes.indexOf(fromRoute),
        toIndex = orderedRoutes.indexOf(toRoute),
        reducedMotion = reducedMotion,
    )

    /** X offset an entering tab starts from, in pixels for a [widthPx]-wide page. */
    fun tabEnterInitialOffset(direction: TabSlideDirection, widthPx: Int): Int = when (direction) {
        TabSlideDirection.FORWARD -> widthPx
        TabSlideDirection.BACKWARD -> -widthPx
        TabSlideDirection.NONE -> 0
    }

    /** X offset an exiting tab ends at, in pixels for a [widthPx]-wide page. */
    fun tabExitTargetOffset(direction: TabSlideDirection, widthPx: Int): Int = when (direction) {
        TabSlideDirection.FORWARD -> -widthPx
        TabSlideDirection.BACKWARD -> widthPx
        TabSlideDirection.NONE -> 0
    }

    /**
     * Shared-axis enter for a tab switch: horizontal slide (direction-aware)
     * plus a critically-damped fade. [TabSlideDirection.NONE] is
     * [EnterTransition.None] — an instant snap with no slide, which is the
     * reduced-motion behaviour.
     */
    fun tabEnterTransition(direction: TabSlideDirection): EnterTransition =
        if (direction == TabSlideDirection.NONE) {
            EnterTransition.None
        } else {
            slideInHorizontally(
                animationSpec = spatialDefault.animationSpec<IntOffset>(),
            ) { widthPx -> tabEnterInitialOffset(direction, widthPx) } +
                fadeIn(animationSpec = effectsFast.animationSpec<Float>())
        }

    /**
     * Shared-axis exit paired with [tabEnterTransition]. For pop transitions
     * callers pass the direction computed from the popped (initial) route to
     * the returning (target) route, which naturally reverses the slide.
     */
    fun tabExitTransition(direction: TabSlideDirection): ExitTransition =
        if (direction == TabSlideDirection.NONE) {
            ExitTransition.None
        } else {
            slideOutHorizontally(
                animationSpec = spatialDefault.animationSpec<IntOffset>(),
            ) { widthPx -> tabExitTargetOffset(direction, widthPx) } +
                fadeOut(animationSpec = effectsFast.animationSpec<Float>())
        }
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
