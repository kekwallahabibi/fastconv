package com.fastconv.android

import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import com.fastconv.android.ui.theme.ExpressiveTypography
import com.fastconv.android.ui.theme.emphasized
import com.fastconv.android.ui.theme.tabularNumerals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ExpressiveTypographyTest {

    @Test
    fun `tabular styles use fixed advance digits`() {
        val tabular = ExpressiveTypography.Default.tabular
        listOf(
            "percentage" to tabular.percentage,
            "bitrate" to tabular.bitrate,
            "fps" to tabular.fps,
            "byteSize" to tabular.byteSize,
        ).forEach { (name, style) ->
            assertEquals("$name must use tnum", "tnum", style.fontFeatureSettings)
        }
    }

    @Test
    fun `emphasized scale is at least as heavy for every role`() {
        val base = ExpressiveTypography.Default.material
        val emphasized = ExpressiveTypography.Default.emphasized
        val pairs = listOf(
            "displayLarge" to (base.displayLarge to emphasized.displayLarge),
            "displayMedium" to (base.displayMedium to emphasized.displayMedium),
            "displaySmall" to (base.displaySmall to emphasized.displaySmall),
            "headlineLarge" to (base.headlineLarge to emphasized.headlineLarge),
            "headlineMedium" to (base.headlineMedium to emphasized.headlineMedium),
            "headlineSmall" to (base.headlineSmall to emphasized.headlineSmall),
            "titleLarge" to (base.titleLarge to emphasized.titleLarge),
            "titleMedium" to (base.titleMedium to emphasized.titleMedium),
            "titleSmall" to (base.titleSmall to emphasized.titleSmall),
            "bodyLarge" to (base.bodyLarge to emphasized.bodyLarge),
            "bodyMedium" to (base.bodyMedium to emphasized.bodyMedium),
            "bodySmall" to (base.bodySmall to emphasized.bodySmall),
            "labelLarge" to (base.labelLarge to emphasized.labelLarge),
            "labelMedium" to (base.labelMedium to emphasized.labelMedium),
            "labelSmall" to (base.labelSmall to emphasized.labelSmall),
        )
        pairs.forEach { (name, styles) ->
            val (baseStyle, emphasizedStyle) = styles
            val baseWeight = baseStyle.fontWeight ?: FontWeight.Normal
            val emphasizedWeight = requireNotNull(emphasizedStyle.fontWeight) {
                "$name emphasized weight must be set"
            }
            assertTrue(
                "$name: ${baseWeight.weight} -> ${emphasizedWeight.weight}",
                emphasizedWeight.weight >= baseWeight.weight,
            )
            assertTrue(
                "$name must be emphasized",
                emphasizedWeight.weight >= FontWeight.SemiBold.weight,
            )
        }
    }

    @Test
    fun `helpers copy only the requested attribute`() {
        val style = TextStyle(fontWeight = FontWeight.Normal)
        assertEquals(FontWeight.SemiBold, style.emphasized().fontWeight)
        assertEquals("tnum", style.tabularNumerals().fontFeatureSettings)
        assertEquals(FontWeight.Normal, style.tabularNumerals().fontWeight)
    }
}
