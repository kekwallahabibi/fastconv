package com.fastconv.android.ui.navigation

/**
 * Width bucket used to choose the navigation component.
 *
 * Mirrors the Material 3 window size classes for the only breakpoint that
 * matters here: compact (< 600dp) gets a bottom bar, medium and expanded get a
 * rail so content keeps the full height on tablets and foldables.
 */
enum class NavigationWidthClass {
    COMPACT,
    MEDIUM,
    EXPANDED,
    ;

    val usesNavigationRail: Boolean get() = this != COMPACT

    companion object {
        const val RAIL_BREAKPOINT_DP = 600

        fun classify(widthDp: Int): NavigationWidthClass = when {
            widthDp < RAIL_BREAKPOINT_DP -> COMPACT
            widthDp < EXPANDED_BREAKPOINT_DP -> MEDIUM
            else -> EXPANDED
        }

        private const val EXPANDED_BREAKPOINT_DP = 840
    }
}
