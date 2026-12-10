package com.fastconv.android.ui.theme

import androidx.compose.runtime.staticCompositionLocalOf
import com.fastconv.android.data.ThemeMode

/** Extra semantic colors (warning/success/error containers, dividers). */
val LocalSemanticColors = staticCompositionLocalOf { LightSemanticColors }

/** Expressive corner scale and shape helpers. */
val LocalExpressiveShapes = staticCompositionLocalOf { ExpressiveShapes.Default }

/** Base and emphasized type scales plus tabular numerals. */
val LocalExpressiveTypography = staticCompositionLocalOf { ExpressiveTypography.Default }

/** The selected visual identity, for UI that wants to react to it. */
val LocalThemeMode = staticCompositionLocalOf { ThemeMode.DYNAMIC }

/** Whether animations should be reduced (system animator scale or override). */
val LocalReducedMotion = staticCompositionLocalOf { false }
