package com.fastconv.android

import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.ui.theme.DYNAMIC_COLOR_MIN_SDK
import com.fastconv.android.ui.theme.resolveTheme
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ThemeResolutionTest {

    private val sdkLevels = listOf(26, 30, 31, 35)

    @Test
    fun `full theme resolution matrix`() {
        for (mode in ThemeMode.entries) {
            for (preference in DarkThemePreference.entries) {
                for (systemDark in listOf(false, true)) {
                    for (sdkInt in sdkLevels) {
                        val resolved = resolveTheme(
                            settings = ThemeSettings(mode = mode, darkPreference = preference),
                            systemDark = systemDark,
                            sdkInt = sdkInt,
                        )
                        assertEquals(mode, resolved.mode)
                        when (mode) {
                            ThemeMode.SLEEK_WHITE -> {
                                assertFalse(
                                    "SLEEK_WHITE must stay light (systemDark=$systemDark, sdk=$sdkInt)",
                                    resolved.effectiveDark,
                                )
                                assertFalse(resolved.usesDynamicColor)
                            }

                            ThemeMode.SLEEK_DARK -> {
                                assertTrue(
                                    "SLEEK_DARK must stay dark (systemDark=$systemDark, sdk=$sdkInt)",
                                    resolved.effectiveDark,
                                )
                                assertFalse(resolved.usesDynamicColor)
                            }

                            ThemeMode.DYNAMIC -> {
                                val expectedDark = when (preference) {
                                    DarkThemePreference.SYSTEM -> systemDark
                                    DarkThemePreference.LIGHT -> false
                                    DarkThemePreference.DARK -> true
                                }
                                assertEquals(
                                    "DYNAMIC dark preference=$preference systemDark=$systemDark",
                                    expectedDark,
                                    resolved.effectiveDark,
                                )
                                assertEquals(
                                    "DYNAMIC dynamic color at sdk=$sdkInt",
                                    sdkInt >= DYNAMIC_COLOR_MIN_SDK,
                                    resolved.usesDynamicColor,
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    @Test
    fun `defaults follow the system in dynamic mode`() {
        val light = resolveTheme(ThemeSettings(), systemDark = false, sdkInt = 31)
        assertEquals(ThemeMode.DYNAMIC, light.mode)
        assertFalse(light.effectiveDark)
        assertTrue(light.usesDynamicColor)

        val dark = resolveTheme(ThemeSettings(), systemDark = true, sdkInt = 31)
        assertTrue(dark.effectiveDark)
        assertTrue(dark.usesDynamicColor)
    }

    @Test
    fun `dynamic color only starts at api 31`() {
        assertFalse(
            resolveTheme(ThemeSettings(), systemDark = false, sdkInt = 30).usesDynamicColor,
        )
        assertTrue(
            resolveTheme(ThemeSettings(), systemDark = false, sdkInt = 31).usesDynamicColor,
        )
    }

    @Test
    fun `sleek modes ignore system darkness and dark preference`() {
        val white = resolveTheme(
            ThemeSettings(ThemeMode.SLEEK_WHITE, DarkThemePreference.DARK),
            systemDark = true,
            sdkInt = 35,
        )
        assertFalse(white.effectiveDark)
        assertFalse(white.usesDynamicColor)

        val dark = resolveTheme(
            ThemeSettings(ThemeMode.SLEEK_DARK, DarkThemePreference.LIGHT),
            systemDark = false,
            sdkInt = 35,
        )
        assertTrue(dark.effectiveDark)
        assertFalse(dark.usesDynamicColor)
    }
}
