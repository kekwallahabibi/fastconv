package com.fastconv.android.ui.theme

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.material3.ColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.luminance

/**
 * Cross-fades between two [ColorScheme]s with one spring-driven progress
 * animation.
 *
 * A single scalar keeps every color role in sync (no role arrives early), and
 * an interrupted switch restarts from the currently visible colors instead of
 * jumping back to the old scheme. With [animate] false (reduced motion) the
 * target is returned immediately.
 */
@Composable
fun rememberAnimatedColorScheme(target: ColorScheme, animate: Boolean): ColorScheme {
    // Every remember/LaunchedEffect runs unconditionally: an early `return
    // target` before them would change the hook order between compositions
    // and crash the composer when reduced motion toggles at runtime.
    var from by remember { mutableStateOf(target) }
    var to by remember { mutableStateOf(target) }
    val progress = remember { Animatable(1f) }
    LaunchedEffect(target, animate) {
        if (!animate) {
            // Jump straight to the target; the value below returns it anyway.
            from = target
            to = target
            progress.snapTo(1f)
            return@LaunchedEffect
        }
        if (target == to) return@LaunchedEffect
        // Freeze what is on screen right now as the new starting point.
        from = lerpColorScheme(from, to, progress.value)
        to = target
        progress.snapTo(0f)
        progress.animateTo(
            targetValue = 1f,
            animationSpec = spring(
                dampingRatio = Spring.DampingRatioNoBouncy,
                stiffness = Spring.StiffnessMediumLow,
            ),
        )
    }
    if (!animate) return target
    // ColorScheme has no equals(): returning a freshly lerped instance on every
    // idle recomposition would invalidate LocalColorScheme for the whole tree.
    val fraction = progress.value
    if (from === to || fraction >= 1f) return to
    if (fraction <= 0f) return from
    // Never interpolate across opposite brightness modes: foreground and
    // background would cross with near-equal luminance and text becomes
    // unreadable mid-transition. Snap those, keep animating same-mode changes.
    if ((from.background.luminance() < 0.5f) != (to.background.luminance() < 0.5f)) return to
    return lerpColorScheme(from, to, fraction)
}

/** Interpolates every Material 3 color role between [start] and [end]. */
fun lerpColorScheme(start: ColorScheme, end: ColorScheme, fraction: Float): ColorScheme {
    val t = fraction.coerceIn(0f, 1f)
    fun mix(a: androidx.compose.ui.graphics.Color, b: androidx.compose.ui.graphics.Color) = lerp(a, b, t)
    return end.copy(
        primary = mix(start.primary, end.primary),
        onPrimary = mix(start.onPrimary, end.onPrimary),
        primaryContainer = mix(start.primaryContainer, end.primaryContainer),
        onPrimaryContainer = mix(start.onPrimaryContainer, end.onPrimaryContainer),
        inversePrimary = mix(start.inversePrimary, end.inversePrimary),
        secondary = mix(start.secondary, end.secondary),
        onSecondary = mix(start.onSecondary, end.onSecondary),
        secondaryContainer = mix(start.secondaryContainer, end.secondaryContainer),
        onSecondaryContainer = mix(start.onSecondaryContainer, end.onSecondaryContainer),
        tertiary = mix(start.tertiary, end.tertiary),
        onTertiary = mix(start.onTertiary, end.onTertiary),
        tertiaryContainer = mix(start.tertiaryContainer, end.tertiaryContainer),
        onTertiaryContainer = mix(start.onTertiaryContainer, end.onTertiaryContainer),
        background = mix(start.background, end.background),
        onBackground = mix(start.onBackground, end.onBackground),
        surface = mix(start.surface, end.surface),
        onSurface = mix(start.onSurface, end.onSurface),
        surfaceVariant = mix(start.surfaceVariant, end.surfaceVariant),
        onSurfaceVariant = mix(start.onSurfaceVariant, end.onSurfaceVariant),
        surfaceTint = mix(start.surfaceTint, end.surfaceTint),
        inverseSurface = mix(start.inverseSurface, end.inverseSurface),
        inverseOnSurface = mix(start.inverseOnSurface, end.inverseOnSurface),
        error = mix(start.error, end.error),
        onError = mix(start.onError, end.onError),
        errorContainer = mix(start.errorContainer, end.errorContainer),
        onErrorContainer = mix(start.onErrorContainer, end.onErrorContainer),
        outline = mix(start.outline, end.outline),
        outlineVariant = mix(start.outlineVariant, end.outlineVariant),
        scrim = mix(start.scrim, end.scrim),
        surfaceBright = mix(start.surfaceBright, end.surfaceBright),
        surfaceDim = mix(start.surfaceDim, end.surfaceDim),
        surfaceContainer = mix(start.surfaceContainer, end.surfaceContainer),
        surfaceContainerHigh = mix(start.surfaceContainerHigh, end.surfaceContainerHigh),
        surfaceContainerHighest = mix(start.surfaceContainerHighest, end.surfaceContainerHighest),
        surfaceContainerLow = mix(start.surfaceContainerLow, end.surfaceContainerLow),
        surfaceContainerLowest = mix(start.surfaceContainerLowest, end.surfaceContainerLowest),
        primaryFixed = mix(start.primaryFixed, end.primaryFixed),
        primaryFixedDim = mix(start.primaryFixedDim, end.primaryFixedDim),
        onPrimaryFixed = mix(start.onPrimaryFixed, end.onPrimaryFixed),
        onPrimaryFixedVariant = mix(start.onPrimaryFixedVariant, end.onPrimaryFixedVariant),
        secondaryFixed = mix(start.secondaryFixed, end.secondaryFixed),
        secondaryFixedDim = mix(start.secondaryFixedDim, end.secondaryFixedDim),
        onSecondaryFixed = mix(start.onSecondaryFixed, end.onSecondaryFixed),
        onSecondaryFixedVariant = mix(start.onSecondaryFixedVariant, end.onSecondaryFixedVariant),
        tertiaryFixed = mix(start.tertiaryFixed, end.tertiaryFixed),
        tertiaryFixedDim = mix(start.tertiaryFixedDim, end.tertiaryFixedDim),
        onTertiaryFixed = mix(start.onTertiaryFixed, end.onTertiaryFixed),
        onTertiaryFixedVariant = mix(start.onTertiaryFixedVariant, end.onTertiaryFixedVariant),
    )
}
