package com.fastconv.android

import android.content.Context
import android.content.ContextWrapper
import android.graphics.Color as AndroidColor
import android.os.Build
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalInspectionMode
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.ui.theme.DarkSemanticColors
import com.fastconv.android.ui.theme.ExpressiveShapes
import com.fastconv.android.ui.theme.ExpressiveTealDarkColorScheme
import com.fastconv.android.ui.theme.ExpressiveTealLightColorScheme
import com.fastconv.android.ui.theme.ExpressiveTypography
import com.fastconv.android.ui.theme.LightSemanticColors
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import com.fastconv.android.ui.theme.LocalReducedMotion
import com.fastconv.android.ui.theme.LocalSemanticColors
import com.fastconv.android.ui.theme.LocalThemeMode
import com.fastconv.android.ui.theme.ResolvedThemeSpec
import com.fastconv.android.ui.theme.SleekDarkColorScheme
import com.fastconv.android.ui.theme.SleekWhiteColorScheme
import com.fastconv.android.ui.theme.rememberAnimatedColorScheme
import com.fastconv.android.ui.theme.rememberReducedMotion
import com.fastconv.android.ui.theme.resolveTheme

/**
 * Material 3 Expressive theme.
 *
 * Resolves [themeSettings] against the system state, installs the expressive
 * shape/type/semantic tokens as composition locals and keeps the edge-to-edge
 * system bar icons in sync with the resolved light/dark scheme. The expressive
 * entry point is still experimental in `material3:1.5.0-alpha04`, hence the
 * explicit opt-in.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun FastconvTheme(
    themeSettings: ThemeSettings = ThemeSettings(),
    content: @Composable () -> Unit,
) {
    // Provided before anything else so every animated decision below (and in
    // the app's screens) can read the same LocalReducedMotion value.
    val reducedMotion = rememberReducedMotion()
    CompositionLocalProvider(LocalReducedMotion provides reducedMotion) {
        FastconvThemeBody(themeSettings = themeSettings, content = content)
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun FastconvThemeBody(
    themeSettings: ThemeSettings,
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val isInspectionMode = LocalInspectionMode.current
    val reducedMotion = LocalReducedMotion.current
    val resolved = resolveTheme(
        settings = themeSettings,
        systemDark = isSystemInDarkTheme(),
        sdkInt = Build.VERSION.SDK_INT,
    )
    val colorScheme = rememberAnimatedColorScheme(
        target = remember(context, resolved, isInspectionMode) {
            resolveColorScheme(context, resolved, isInspectionMode)
        },
        animate = !reducedMotion,
    )
    val baseSemanticColors = if (resolved.effectiveDark) DarkSemanticColors else LightSemanticColors
    // Dynamic schemes own the error roles, so keep the semantic error tokens in
    // sync with whatever color scheme is actually active.
    val semanticColors = remember(baseSemanticColors, colorScheme, themeSettings.mode) {
        val synced = baseSemanticColors.copy(
            error = colorScheme.error,
            onError = colorScheme.onError,
            errorContainer = colorScheme.errorContainer,
            onErrorContainer = colorScheme.onErrorContainer,
        )
        if (themeSettings.mode == ThemeMode.DYNAMIC) {
            // The fixed brand success/warning hues can clash with an arbitrary
            // Material You palette; blend them toward the dynamic roles so
            // badges, banners and progress colors read as one scheme while
            // still keeping their green/amber intent.
            synced.copy(
                success = lerp(synced.success, colorScheme.primary, DYNAMIC_SEMANTIC_BLEND),
                onSuccess = lerp(synced.onSuccess, colorScheme.onPrimary, DYNAMIC_SEMANTIC_BLEND),
                successContainer = lerp(
                    synced.successContainer,
                    colorScheme.primaryContainer,
                    DYNAMIC_SEMANTIC_BLEND,
                ),
                onSuccessContainer = lerp(
                    synced.onSuccessContainer,
                    colorScheme.onPrimaryContainer,
                    DYNAMIC_SEMANTIC_BLEND,
                ),
                warning = lerp(synced.warning, colorScheme.tertiary, DYNAMIC_SEMANTIC_BLEND),
                onWarning = lerp(synced.onWarning, colorScheme.onTertiary, DYNAMIC_SEMANTIC_BLEND),
                warningContainer = lerp(
                    synced.warningContainer,
                    colorScheme.tertiaryContainer,
                    DYNAMIC_SEMANTIC_BLEND,
                ),
                onWarningContainer = lerp(
                    synced.onWarningContainer,
                    colorScheme.onTertiaryContainer,
                    DYNAMIC_SEMANTIC_BLEND,
                ),
            )
        } else {
            synced
        }
    }
    val shapes = remember { ExpressiveShapes.Default }
    val typography = remember { ExpressiveTypography.Default }
    val activity = remember(context) { context.findComponentActivity() }

    // SideEffect (not LaunchedEffect) so the system bars are styled in the same
    // frame as the theme instead of flashing the previous style for one frame.
    // Follow the colors actually on screen, not the target mode: during a
    // light<->dark transition the target's icon style would sit on the old
    // background for a frame (white icons on white, or the reverse).
    val displayedDark = colorScheme.background.luminance() < 0.5f
    val view = LocalView.current
    val window = activity?.window
    SideEffect {
        activity?.enableEdgeToEdge(
            statusBarStyle = systemBarStyle(displayedDark),
            navigationBarStyle = systemBarStyle(displayedDark),
        )
    }
    // enableEdgeToEdge() alone does not survive every configuration change
    // (font scale, rotation recreating the Activity): re-assert the icon
    // appearance explicitly whenever the displayed scheme or the view changes,
    // so status/navigation icons can never end up white-on-white.
    DisposableEffect(displayedDark, view, window) {
        if (window != null) {
            WindowCompat.getInsetsController(window, view).apply {
                isAppearanceLightStatusBars = !displayedDark
                isAppearanceLightNavigationBars = !displayedDark
            }
        }
        onDispose { }
    }

    CompositionLocalProvider(
        LocalSemanticColors provides semanticColors,
        LocalExpressiveShapes provides shapes,
        LocalExpressiveTypography provides typography,
        LocalThemeMode provides themeSettings.mode,
    ) {
        MaterialExpressiveTheme(
            colorScheme = colorScheme,
            shapes = shapes.material,
            typography = typography.material,
            content = content,
        )
    }
}

private fun resolveColorScheme(
    context: Context,
    resolved: ResolvedThemeSpec,
    inspectionMode: Boolean,
): ColorScheme = when {
    // dynamic*ColorScheme reads the platform resources and is illegal in
    // Compose preview/inspection mode, so previews use the expressive palette.
    // The explicit SDK check keeps Android lint's NewApi analysis happy; the
    // resolver already guarantees this combination is false below API 31.
    resolved.usesDynamicColor &&
        !inspectionMode &&
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S ->
        if (resolved.effectiveDark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)

    resolved.mode == ThemeMode.SLEEK_WHITE -> SleekWhiteColorScheme
    resolved.mode == ThemeMode.SLEEK_DARK -> SleekDarkColorScheme
    resolved.effectiveDark -> ExpressiveTealDarkColorScheme
    else -> ExpressiveTealLightColorScheme
}

private fun systemBarStyle(dark: Boolean): SystemBarStyle = if (dark) {
    SystemBarStyle.dark(AndroidColor.TRANSPARENT)
} else {
    SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
}

/**
 * Finds the hosting [ComponentActivity] through any [ContextWrapper] chain.
 *
 * Previews and non-Activity hosts return null, so edge-to-edge styling simply
 * does nothing there instead of crashing.
 */
private tailrec fun Context.findComponentActivity(): ComponentActivity? = when (this) {
    is ComponentActivity -> this
    is ContextWrapper -> baseContext.findComponentActivity()
    else -> null
}

/** How far Dynamic mode pulls the fixed semantic hues toward the You palette. */
private const val DYNAMIC_SEMANTIC_BLEND = 0.35f
