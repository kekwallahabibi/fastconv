package com.fastconv.android.ui.theme

import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemeSettings

/**
 * Fully resolved theme decision for one frame.
 *
 * This is deliberately free of Android and Compose types so every rule can be
 * exercised by plain JVM tests.
 */
data class ResolvedThemeSpec(
    val mode: ThemeMode,
    val effectiveDark: Boolean,
    val usesDynamicColor: Boolean,
)

/** `Build.VERSION_CODES.S`: the first release with Material You dynamic color. */
const val DYNAMIC_COLOR_MIN_SDK: Int = 31

/**
 * Resolves the persisted [settings] against the system state.
 *
 * - [ThemeMode.SLEEK_WHITE] / [ThemeMode.SLEEK_DARK] are fixed brand palettes
 *   and ignore both the system darkness and the SDK level.
 * - [ThemeMode.DYNAMIC] honors [DarkThemePreference] and only uses the platform
 *   dynamic palette on API 31+; older releases fall back to fastconv's own
 *   teal/cyan expressive schemes.
 */
fun resolveTheme(
    settings: ThemeSettings,
    systemDark: Boolean,
    sdkInt: Int,
): ResolvedThemeSpec = when (settings.mode) {
    ThemeMode.SLEEK_WHITE -> ResolvedThemeSpec(
        mode = ThemeMode.SLEEK_WHITE,
        effectiveDark = false,
        usesDynamicColor = false,
    )

    ThemeMode.SLEEK_DARK -> ResolvedThemeSpec(
        mode = ThemeMode.SLEEK_DARK,
        effectiveDark = true,
        usesDynamicColor = false,
    )

    ThemeMode.DYNAMIC -> ResolvedThemeSpec(
        mode = ThemeMode.DYNAMIC,
        effectiveDark = when (settings.darkPreference) {
            DarkThemePreference.SYSTEM -> systemDark
            DarkThemePreference.LIGHT -> false
            DarkThemePreference.DARK -> true
        },
        usesDynamicColor = sdkInt >= DYNAMIC_COLOR_MIN_SDK,
    )
}
