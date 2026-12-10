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
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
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
import com.fastconv.android.ui.theme.ExpressiveMotion
import com.fastconv.android.ui.theme.LocalReducedMotion
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

private val DEG_TO_RAD: Float = (PI / 180.0).toFloat()

/** Determinate wavy linear progress. */
@Composable
fun ExpressiveWavyProgressBar(
    progress: () -> Float,
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.primary,
    trackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest,
    strokeWidth: Dp = 4.dp,
    reducedMotion: Boolean? = null,
    contentDescription: String? = null,
) {
    WavyProgressBar(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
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
    contentDescription: String? = null,
) {
    WavyProgressBar(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
        progress = null,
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
    progress: (() -> Float)?,
    contentDescription: String?,
) {
    val reduced = reducedMotion ?: LocalReducedMotion.current
    val phase = rememberWavePhase(reduced)
    val fraction = progress?.invoke()?.coerceIn(0f, 1f)
    val animatedFraction by animateFloatAsState(
        targetValue = fraction ?: 1f,
        animationSpec = if (reduced) snap() else ExpressiveMotion.spatialDefault.animationSpec(),
        label = "WavyProgressFraction",
    )
    val amplitude by animateFloatAsState(
        targetValue = if (fraction == null) 2.5f else 1.5f + 1.5f * animatedFraction,
        animationSpec = if (reduced) snap() else ExpressiveMotion.effectsFast.animationSpec(),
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
    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(barHeight)
            .semantics {
                progressBarRangeInfo = rangeInfo
                if (contentDescription != null) this.contentDescription = contentDescription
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

/** Determinate wavy circular progress. */
@Composable
fun ExpressiveWavyCircularProgress(
    progress: () -> Float,
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.primary,
    trackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest,
    strokeWidth: Dp = 4.dp,
    reducedMotion: Boolean? = null,
    contentDescription: String? = null,
) {
    WavyCircularProgress(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
        progress = progress,
        contentDescription = contentDescription,
    )
}

/** Indeterminate wavy circular progress. */
@Composable
fun ExpressiveWavyCircularProgress(
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.primary,
    trackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest,
    strokeWidth: Dp = 4.dp,
    reducedMotion: Boolean? = null,
    contentDescription: String? = null,
) {
    WavyCircularProgress(
        modifier = modifier,
        color = color,
        trackColor = trackColor,
        strokeWidth = strokeWidth,
        reducedMotion = reducedMotion,
        progress = null,
        contentDescription = contentDescription,
    )
}

@Composable
private fun WavyCircularProgress(
    modifier: Modifier,
    color: Color,
    trackColor: Color,
    strokeWidth: Dp,
    reducedMotion: Boolean?,
    progress: (() -> Float)?,
    contentDescription: String?,
) {
    val reduced = reducedMotion ?: LocalReducedMotion.current
    val phase = rememberWavePhase(reduced)
    val fraction = progress?.invoke()?.coerceIn(0f, 1f)
    val animatedFraction by animateFloatAsState(
        targetValue = fraction ?: 1f,
        animationSpec = if (reduced) snap() else ExpressiveMotion.spatialDefault.animationSpec(),
        label = "WavyCircularFraction",
    )
    val amplitude by animateFloatAsState(
        targetValue = if (fraction == null) 2f else 1f,
        animationSpec = if (reduced) snap() else ExpressiveMotion.effectsFast.animationSpec(),
        label = "WavyCircularAmplitude",
    )
    val rangeInfo = if (fraction == null) {
        ProgressBarRangeInfo.Indeterminate
    } else {
        ProgressBarRangeInfo(fraction, 0f..1f)
    }
    val effectiveStrokeWidth = strokeWidth.coerceIn(
        WaveGeometry.MIN_STROKE_WIDTH.dp,
        WaveGeometry.MAX_STROKE_WIDTH.dp,
    )
    Canvas(
        modifier = modifier
            .size(48.dp)
            .semantics {
                progressBarRangeInfo = rangeInfo
                if (contentDescription != null) this.contentDescription = contentDescription
            },
    ) {
        val stroke = effectiveStrokeWidth.toPx()
        // Same as the linear indicator: keep the dp-bounded stroke instead of
        // letting the pixel clamp make it density-dependent.
        val geometry = WaveGeometry(
            amplitude = amplitude.dp.toPx(),
            wavelength = 20.dp.toPx(),
            strokeWidth = stroke,
        ).clamped().copy(strokeWidth = stroke)
        val maxRadius = size.minDimension / 2f - geometry.strokeWidth / 2f
        val radius = (maxRadius - geometry.amplitude).coerceAtLeast(1f)
        val circleCenter = center
        // Integer wave cycles per revolution: the offset at 0 and 2π is then
        // identical, so neither the indeterminate phase restart nor the end of
        // a full determinate ring causes a seam.
        val circumference = 2f * PI.toFloat() * radius
        val cycles = (circumference / geometry.wavelength).roundToInt().coerceAtLeast(1)
        val circularGeometry = geometry.copy(wavelength = circumference / cycles)
        drawCircle(
            color = trackColor,
            radius = radius,
            center = circleCenter,
            style = Stroke(width = circularGeometry.strokeWidth),
        )
        val sweepDegrees = if (fraction == null) 270f else 360f * animatedFraction.coerceIn(0f, 1f)
        val startDegrees = if (fraction == null) phase / DEG_TO_RAD else -90f
        drawWavyArc(
            center = circleCenter,
            radius = radius,
            geometry = circularGeometry,
            color = color,
            startDegrees = startDegrees,
            sweepDegrees = sweepDegrees,
        )
    }
}

/** Marching phase shared by both indicators; frozen when motion is reduced. */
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

private fun DrawScope.drawWavyArc(
    center: Offset,
    radius: Float,
    geometry: WaveGeometry,
    color: Color,
    startDegrees: Float,
    sweepDegrees: Float,
) {
    if (sweepDegrees <= 0f) return
    val steps = (sweepDegrees / 2f).toInt().coerceIn(8, 360)
    val path = Path()
    for (index in 0..steps) {
        val fraction = index.toFloat() / steps
        val angleDegrees = startDegrees + sweepDegrees * fraction
        val angleRadians = angleDegrees * DEG_TO_RAD
        val arcLength = radius * angleRadians
        val currentRadius = radius + geometry.radialOffsetAt(arcLength)
        val x = center.x + currentRadius * cos(angleRadians)
        val y = center.y + currentRadius * sin(angleRadians)
        if (index == 0) path.moveTo(x, y) else path.lineTo(x, y)
    }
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
