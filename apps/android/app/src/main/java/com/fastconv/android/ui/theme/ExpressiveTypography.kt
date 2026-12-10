package com.fastconv.android.ui.theme

import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.Typography
import androidx.compose.runtime.Immutable
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight

/**
 * Tabular-figure styles for values that must not jitter while they update:
 * percentages, bitrates, frame rates and byte sizes.
 *
 * `tnum` forces fixed-advance digits; the surrounding typography stays the
 * expressive brand scale.
 */
@Immutable
data class TabularNumerals(
    val percentage: TextStyle,
    val bitrate: TextStyle,
    val fps: TextStyle,
    val byteSize: TextStyle,
)

/**
 * The Material 3 type scale plus its emphasized counterparts.
 *
 * M3 Expressive "emphasized" styles use a heavier weight for the same size;
 * keeping them as a second scale lets callers opt in per element instead of
 * relying on alpha-only Material APIs.
 */
@Immutable
data class ExpressiveTypography(
    val material: Typography,
    val emphasized: Typography,
    val tabular: TabularNumerals,
) {
    companion object {
        val Default: ExpressiveTypography = buildExpressiveTypography()
    }
}

/** Heavier weight for display/headline/title/body/label emphasis. */
fun TextStyle.emphasized(): TextStyle = copy(fontWeight = FontWeight.SemiBold)

/** Fixed-advance digits for live numeric readouts. */
fun TextStyle.tabularNumerals(): TextStyle = copy(fontFeatureSettings = "tnum")

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
private fun buildExpressiveTypography(): ExpressiveTypography {
    val base = Typography()
    val emphasized = Typography(
        displayLarge = base.displayLarge.emphasized(),
        displayMedium = base.displayMedium.emphasized(),
        displaySmall = base.displaySmall.emphasized(),
        headlineLarge = base.headlineLarge.emphasized(),
        headlineMedium = base.headlineMedium.emphasized(),
        headlineSmall = base.headlineSmall.emphasized(),
        titleLarge = base.titleLarge.emphasized(),
        titleMedium = base.titleMedium.emphasized(),
        titleSmall = base.titleSmall.emphasized(),
        bodyLarge = base.bodyLarge.emphasized(),
        bodyMedium = base.bodyMedium.emphasized(),
        bodySmall = base.bodySmall.emphasized(),
        labelLarge = base.labelLarge.emphasized(),
        labelMedium = base.labelMedium.emphasized(),
        labelSmall = base.labelSmall.emphasized(),
    )
    val tabular = TabularNumerals(
        percentage = base.titleMedium.tabularNumerals(),
        bitrate = base.bodyMedium.tabularNumerals(),
        fps = base.labelLarge.tabularNumerals(),
        byteSize = base.labelMedium.tabularNumerals(),
    )
    return ExpressiveTypography(material = base, emphasized = emphasized, tabular = tabular)
}
