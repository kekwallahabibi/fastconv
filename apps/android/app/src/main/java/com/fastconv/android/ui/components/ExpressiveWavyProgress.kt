package com.fastconv.android.ui.components

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.res.stringResource
import com.fastconv.android.R
import com.fastconv.android.ui.common.ProgressBarState
import com.fastconv.android.ui.theme.ExpressiveMotion
import com.fastconv.android.ui.theme.LocalReducedMotion
import kotlin.math.PI

/** Determinate wavy linear progress. */
@Composable
fun ExpressiveWavyProgressBar(
    progress: () -> Float,
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.primary,
    trackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest,
    strokeWidth: Dp = 4.dp,
    reducedMotion: Boolean? = null,
    // Settled states (queued, done, failed, cancelled) must not keep marching:
    // only live work animates its phase.
    animate: Boolean = true,
    contentDescription: String? = null,
) {
    WavyProgressBar(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
        animate = animate,
        progress = progress,
        contentDescription = contentDescription,
    )
}

/** Indeterminate wavy linear progress. */
@Composable
fun ExpressiveWavyProgressBar(
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.primary,
    trackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest,
    strokeWidth: Dp = 4.dp,
    reducedMotion: Boolean? = null,
    animate: Boolean = true,
    contentDescription: String? = null,
) {
    WavyProgressBar(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
        animate = animate,
        progress = null,
        contentDescription = contentDescription,
    )
}

/**
 * Bar driven by a pure [ProgressBarState] resolved from real job state:
 * animate variants march, still variants render a straight line (amplitude 0,
 * fraction snapped, phase frozen) even before reduced-motion is considered.
 * The semantics range info follows the state exactly — determinate states
 * report their fraction, only [ProgressBarState.AnimateIndeterminate] is
 * indeterminate.
 */
@Composable
fun ExpressiveWavyProgressBar(
    state: ProgressBarState,
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.primary,
    trackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest,
    strokeWidth: Dp = 4.dp,
    reducedMotion: Boolean? = null,
    contentDescription: String? = null,
) {
    val fraction = state.fraction
    WavyProgressBar(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
        animate = state.animate,
        progress = fraction?.let { value -> { value } },
        contentDescription = contentDescription,
    )
}

@Composable
private fun WavyProgressBar(
    modifier: Modifier,
    color: Color,
    trackColor: Color,
    strokeWidth: Dp,
    reducedMotion: Boolean?,
    animate: Boolean,
    progress: (() -> Float)?,
    contentDescription: String?,
) {
    val reduced = reducedMotion ?: LocalReducedMotion.current
    // Settled or reduced-motion bars are still straight lines: frozen phase,
    // zero amplitude and snapped values, so no spring tail moves a finished
    // bar and no frozen wave survives a terminal transition.
    val still = reduced || !animate
    val phase = rememberWavePhase(still)
    val fraction = progress?.invoke()?.coerceIn(0f, 1f)
    // Keying on determinate/indeterminate restarts the fraction animation when
    // nullability flips, so a bar that becomes determinate starts at the
    // reported fraction instead of springing back from the indeterminate
    // full-track value. Keying on `still` too restarts it when a bar settles,
    // so completion snaps to its final value instead of riding out the
    // remaining spring tail. Successive active determinate values keep one
    // animation and stay smooth.
    val animatedFraction by key(fraction == null, still) {
        animateFloatAsState(
            targetValue = WaveProgressPolicy.fractionTarget(fraction),
            animationSpec = if (still) snap() else ExpressiveMotion.spatialDefault.animationSpec(),
            label = "WavyProgressFraction",
        )
    }
    val amplitude by animateFloatAsState(
        targetValue = waveAmplitudeDp(
            animate = animate,
            reducedMotion = reduced,
            fraction = if (fraction == null) null else animatedFraction,
        ),
        animationSpec = if (still) snap() else ExpressiveMotion.effectsFast.animationSpec(),
        label = "WavyProgressAmplitude",
    )
    val rangeInfo = if (fraction == null) {
        ProgressBarRangeInfo.Indeterminate
    } else {
        // Accessibility reports the real value, not the spring's current frame.
        ProgressBarRangeInfo(fraction, 0f..1f)
    }
    // Clamp in dp before converting so the bound is density-independent and the
    // canvas height matches the stroke that is actually drawn.
    val effectiveStrokeWidth = strokeWidth.coerceIn(
        WaveGeometry.MIN_STROKE_WIDTH.dp,
        WaveGeometry.MAX_STROKE_WIDTH.dp,
    )
    val barHeight = maxOf(16.dp, effectiveStrokeWidth + 10.dp)
    val description = contentDescription ?: stringResource(R.string.progress_content_description)
    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(barHeight)
            .semantics {
                // Range info exposes determinate/indeterminate to TalkBack; the
                // description names what the bar belongs to.
                progressBarRangeInfo = rangeInfo
                this.contentDescription = description
            },
    ) {
        // The stroke is already bounded in dp above; re-clamping it in pixels
        // would make that bound density-dependent, so only the wave shape goes
        // through the unit-agnostic clamp.
        val stroke = effectiveStrokeWidth.toPx()
        val geometry = WaveGeometry(
            amplitude = amplitude.dp.toPx(),
            wavelength = 24.dp.toPx(),
            strokeWidth = stroke,
            phase = phase,
        ).clamped().copy(strokeWidth = stroke)
        drawWaveLine(geometry = geometry, color = trackColor, fraction = 1f)
        drawWaveLine(
            geometry = geometry,
            color = color,
            fraction = if (fraction == null) 1f else animatedFraction,
        )
    }
}

/** Marching phase of the wave; frozen when motion is reduced or settled. */
@Composable
private fun rememberWavePhase(reducedMotion: Boolean): Float {
    if (reducedMotion) return 0f
    val transition = rememberInfiniteTransition(label = "WavePhase")
    val phase by transition.animateFloat(
        initialValue = 0f,
        targetValue = (2.0 * PI).toFloat(),
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1600, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "WavePhaseValue",
    )
    return phase
}

private fun DrawScope.drawWaveLine(
    geometry: WaveGeometry,
    color: Color,
    fraction: Float,
) {
    val width = size.width
    val clampedFraction = fraction.coerceIn(0f, 1f)
    if (width <= 0f || clampedFraction <= 0f) return
    val centerY = size.height / 2f
    val path = Path()
    val step = 2.dp.toPx().coerceAtLeast(1f)
    var x = 0f
    path.moveTo(x, centerY + geometry.verticalOffsetAt(x))
    while (x < width) {
        x = (x + step).coerceAtMost(width)
        path.lineTo(x, centerY + geometry.verticalOffsetAt(x))
    }
    clipRect(right = width * clampedFraction) {
        drawPath(
            path = path,
            color = color,
            style = Stroke(
                width = geometry.strokeWidth,
                cap = StrokeCap.Round,
                join = StrokeJoin.Round,
            ),
        )
    }
}
