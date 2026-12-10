package com.fastconv.android.ui.theme

import androidx.compose.material3.ColorScheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.Color

/**
 * Brand palette tokens shared by the sleek themes.
 *
 * The names mirror the Material 3 roles they feed; [canvas] is the page
 * background while the container tones stack from low (closest to the canvas)
 * to high (most elevated).
 */
@Immutable
data class FastconvTonalPalette(
    val canvas: Color,
    val surfaceContainerLow: Color,
    val surfaceContainer: Color,
    val surfaceContainerHigh: Color,
    val ink: Color,
    val outlineVariant: Color,
    val primary: Color,
    val onPrimary: Color,
)

/** Sleek White: pure paper canvas with a surgical cyan-teal accent. */
val SleekWhitePalette: FastconvTonalPalette = FastconvTonalPalette(
    canvas = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF6F7F9),
    surfaceContainer = Color(0xFFECEFF3),
    surfaceContainerHigh = Color(0xFFE5E9F0),
    ink = Color(0xFF101216),
    outlineVariant = Color(0xFFE2E6EC),
    primary = Color(0xFF007B8A),
    onPrimary = Color(0xFFFFFFFF),
)

/** Sleek Dark: deep obsidian canvas with layered charcoal surfaces. */
val SleekDarkPalette: FastconvTonalPalette = FastconvTonalPalette(
    canvas = Color(0xFF0E0F12),
    surfaceContainerLow = Color(0xFF16181D),
    surfaceContainer = Color(0xFF1E2128),
    surfaceContainerHigh = Color(0xFF272B34),
    ink = Color(0xFFF1F3F7),
    outlineVariant = Color(0xFF2E323B),
    primary = Color(0xFF6ED6E4),
    onPrimary = Color(0xFF00363D),
)

/** Extra semantic roles that Material 3 does not model directly. */
@Immutable
data class SemanticColors(
    val warning: Color,
    val onWarning: Color,
    val warningContainer: Color,
    val onWarningContainer: Color,
    val success: Color,
    val onSuccess: Color,
    val successContainer: Color,
    val onSuccessContainer: Color,
    val error: Color,
    val onError: Color,
    val errorContainer: Color,
    val onErrorContainer: Color,
    val divider: Color,
)

val LightSemanticColors: SemanticColors = SemanticColors(
    warning = Color(0xFF9A6B00),
    onWarning = Color(0xFFFFFFFF),
    warningContainer = Color(0xFFFFDF9E),
    onWarningContainer = Color(0xFF3A2800),
    success = Color(0xFF146C2E),
    onSuccess = Color(0xFFFFFFFF),
    successContainer = Color(0xFFB7F0C0),
    onSuccessContainer = Color(0xFF00210B),
    error = Color(0xFFB3261E),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    divider = SleekWhitePalette.outlineVariant,
)

val DarkSemanticColors: SemanticColors = SemanticColors(
    warning = Color(0xFFE0C06E),
    onWarning = Color(0xFF3A2800),
    warningContainer = Color(0xFF5C4700),
    onWarningContainer = Color(0xFFFFE7A8),
    success = Color(0xFF7ED9A0),
    onSuccess = Color(0xFF00210B),
    successContainer = Color(0xFF1D4D2C),
    onSuccessContainer = Color(0xFFB7F5C8),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF6B1F1A),
    onErrorContainer = Color(0xFFFFDAD6),
    divider = SleekDarkPalette.outlineVariant,
)

/** Sleek White Material 3 scheme. */
val SleekWhiteColorScheme: ColorScheme = lightColorScheme(
    primary = SleekWhitePalette.primary,
    onPrimary = SleekWhitePalette.onPrimary,
    primaryContainer = Color(0xFFB6ECF2),
    onPrimaryContainer = Color(0xFF002022),
    inversePrimary = SleekDarkPalette.primary,
    secondary = Color(0xFF4A6365),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFCCE7E9),
    onSecondaryContainer = Color(0xFF051F21),
    tertiary = Color(0xFF4F6067),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFD2E5EE),
    onTertiaryContainer = Color(0xFF0A1E25),
    background = SleekWhitePalette.canvas,
    onBackground = SleekWhitePalette.ink,
    surface = SleekWhitePalette.canvas,
    onSurface = SleekWhitePalette.ink,
    onSurfaceVariant = Color(0xFF3F444B),
    surfaceTint = SleekWhitePalette.primary,
    inverseSurface = SleekWhitePalette.ink,
    inverseOnSurface = SleekWhitePalette.surfaceContainerLow,
    error = LightSemanticColors.error,
    onError = LightSemanticColors.onError,
    errorContainer = LightSemanticColors.errorContainer,
    onErrorContainer = LightSemanticColors.onErrorContainer,
    outline = Color(0xFF71757C),
    outlineVariant = SleekWhitePalette.outlineVariant,
    scrim = Color(0xFF000000),
    surfaceBright = Color(0xFFFFFFFF),
    surfaceDim = SleekWhitePalette.surfaceContainerHigh,
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = SleekWhitePalette.surfaceContainerLow,
    surfaceContainer = SleekWhitePalette.surfaceContainer,
    surfaceContainerHigh = SleekWhitePalette.surfaceContainerHigh,
    surfaceContainerHighest = Color(0xFFDDE2EA),
)

/** Sleek Dark Material 3 scheme. */
val SleekDarkColorScheme: ColorScheme = darkColorScheme(
    primary = SleekDarkPalette.primary,
    onPrimary = SleekDarkPalette.onPrimary,
    primaryContainer = Color(0xFF004F53),
    onPrimaryContainer = Color(0xFF9CF0F6),
    inversePrimary = SleekWhitePalette.primary,
    secondary = Color(0xFFB1CBCD),
    onSecondary = Color(0xFF1B3436),
    secondaryContainer = Color(0xFF324B4D),
    onSecondaryContainer = Color(0xFFCCE7E9),
    tertiary = Color(0xFFB6C9D2),
    onTertiary = Color(0xFF21333A),
    tertiaryContainer = Color(0xFF374A51),
    onTertiaryContainer = Color(0xFFD2E5EE),
    background = SleekDarkPalette.canvas,
    onBackground = SleekDarkPalette.ink,
    surface = SleekDarkPalette.canvas,
    onSurface = SleekDarkPalette.ink,
    onSurfaceVariant = Color(0xFFC3C7CF),
    surfaceTint = SleekDarkPalette.primary,
    inverseSurface = SleekDarkPalette.ink,
    inverseOnSurface = SleekDarkPalette.surfaceContainerLow,
    error = DarkSemanticColors.error,
    onError = DarkSemanticColors.onError,
    errorContainer = DarkSemanticColors.errorContainer,
    onErrorContainer = DarkSemanticColors.onErrorContainer,
    outline = Color(0xFF8A8F98),
    outlineVariant = SleekDarkPalette.outlineVariant,
    scrim = Color(0xFF000000),
    surfaceBright = Color(0xFF3A3F4A),
    surfaceDim = SleekDarkPalette.canvas,
    surfaceContainerLowest = Color(0xFF0E0F12),
    surfaceContainerLow = SleekDarkPalette.surfaceContainerLow,
    surfaceContainer = SleekDarkPalette.surfaceContainer,
    surfaceContainerHigh = SleekDarkPalette.surfaceContainerHigh,
    surfaceContainerHighest = Color(0xFF323743),
)

/**
 * Expressive teal/cyan fallback used for [com.fastconv.android.data.ThemeMode.DYNAMIC]
 * on API 26-30, where the platform has no dynamic color engine.
 */
val ExpressiveTealLightColorScheme: ColorScheme = lightColorScheme(
    primary = Color(0xFF00696E),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFF9CF0F6),
    onPrimaryContainer = Color(0xFF002022),
    inversePrimary = Color(0xFF80D4DA),
    secondary = Color(0xFF4A6365),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFCCE7E9),
    onSecondaryContainer = Color(0xFF051F21),
    tertiary = Color(0xFF4F6067),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFD2E5EE),
    onTertiaryContainer = Color(0xFF0A1E25),
    background = Color(0xFFF7FAFA),
    onBackground = Color(0xFF191C1C),
    surface = Color(0xFFF7FAFA),
    onSurface = Color(0xFF191C1C),
    onSurfaceVariant = Color(0xFF3F4949),
    surfaceTint = Color(0xFF00696E),
    inverseSurface = Color(0xFF2D3131),
    inverseOnSurface = Color(0xFFEFF1F1),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    outline = Color(0xFF6F7979),
    outlineVariant = Color(0xFFBEC8C9),
    scrim = Color(0xFF000000),
    surfaceBright = Color(0xFFF7FAFA),
    surfaceDim = Color(0xFFD7DBDB),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF1F4F4),
    surfaceContainer = Color(0xFFEBEEEE),
    surfaceContainerHigh = Color(0xFFE5E9E9),
    surfaceContainerHighest = Color(0xFFDFE3E3),
)

/** Dark counterpart of [ExpressiveTealLightColorScheme]. */
val ExpressiveTealDarkColorScheme: ColorScheme = darkColorScheme(
    primary = Color(0xFF80D4DA),
    onPrimary = Color(0xFF00363A),
    primaryContainer = Color(0xFF004F53),
    onPrimaryContainer = Color(0xFF9CF0F6),
    inversePrimary = Color(0xFF00696E),
    secondary = Color(0xFFB1CBCD),
    onSecondary = Color(0xFF1B3436),
    secondaryContainer = Color(0xFF324B4D),
    onSecondaryContainer = Color(0xFFCCE7E9),
    tertiary = Color(0xFFB6C9D2),
    onTertiary = Color(0xFF21333A),
    tertiaryContainer = Color(0xFF374A51),
    onTertiaryContainer = Color(0xFFD2E5EE),
    background = Color(0xFF0E1414),
    onBackground = Color(0xFFDDE4E4),
    surface = Color(0xFF0E1414),
    onSurface = Color(0xFFDDE4E4),
    onSurfaceVariant = Color(0xFFBEC8C9),
    surfaceTint = Color(0xFF80D4DA),
    inverseSurface = Color(0xFFDDE4E4),
    inverseOnSurface = Color(0xFF2A3131),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    outline = Color(0xFF889393),
    outlineVariant = Color(0xFF3F4949),
    scrim = Color(0xFF000000),
    surfaceBright = Color(0xFF343B3B),
    surfaceDim = Color(0xFF0E1414),
    surfaceContainerLowest = Color(0xFF090F0F),
    surfaceContainerLow = Color(0xFF161D1D),
    surfaceContainer = Color(0xFF1A2121),
    surfaceContainerHigh = Color(0xFF242B2B),
    surfaceContainerHighest = Color(0xFF2F3636),
)
