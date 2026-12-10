package com.fastconv.android

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import com.fastconv.android.ui.theme.ExpressiveShapes
import com.fastconv.android.ui.theme.morphCorner
import org.junit.Assert.assertEquals
import org.junit.Test

class ExpressiveShapesTest {

    private val unitDensity = Density(1f)
    private val shapeSize = Size(100f, 100f)

    @Test
    fun `corner tokens match the expressive scale`() {
        val shapes = ExpressiveShapes.Default
        assertEquals(20.dp, shapes.mediumCorner)
        assertEquals(28.dp, shapes.largeCorner)
        assertEquals(32.dp, shapes.extraLargeCorner)
        assertFloatEquals(
            20f,
            (shapes.material.medium as RoundedCornerShape).topStart.toPx(shapeSize, unitDensity),
            0.01f,
        )
        assertFloatEquals(
            28f,
            (shapes.material.large as RoundedCornerShape).topStart.toPx(shapeSize, unitDensity),
            0.01f,
        )
        assertFloatEquals(
            32f,
            (shapes.material.extraLarge as RoundedCornerShape).topStart.toPx(shapeSize, unitDensity),
            0.01f,
        )
    }

    @Test
    fun `pill is fully round and squircle is the largest corner`() {
        val shapes = ExpressiveShapes.Default
        val pill = shapes.pill as RoundedCornerShape
        val squircle = shapes.squircle as RoundedCornerShape
        assertFloatEquals(50f, pill.topStart.toPx(shapeSize, unitDensity), 0.01f)
        assertFloatEquals(32f, squircle.topStart.toPx(shapeSize, unitDensity), 0.01f)
    }

    @Test
    fun `morph corner interpolates and clamps`() {
        assertEquals(20.dp, morphCorner(20.dp, 32.dp, 0f))
        assertEquals(26.dp, morphCorner(20.dp, 32.dp, 0.5f))
        assertEquals(32.dp, morphCorner(20.dp, 32.dp, 1f))
        assertEquals(20.dp, morphCorner(20.dp, 32.dp, -1f))
        assertEquals(32.dp, morphCorner(20.dp, 32.dp, 2f))
    }
}
