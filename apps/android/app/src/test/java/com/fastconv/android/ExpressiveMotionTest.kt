package com.fastconv.android

import androidx.compose.animation.core.SnapSpec
import androidx.compose.animation.core.SpringSpec
import com.fastconv.android.ui.theme.ExpressiveMotion
import com.fastconv.android.ui.theme.SpringToken
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ExpressiveMotionTest {

    @Test
    fun `spatial springs are underdamped`() {
        listOf(
            ExpressiveMotion.spatialFast,
            ExpressiveMotion.spatialDefault,
            ExpressiveMotion.spatialSlow,
        ).forEach { token ->
            assertTrue("damping ${token.dampingRatio} must be < 1", token.dampingRatio < 1f)
            assertTrue(token.isBouncy)
        }
    }

    @Test
    fun `effect springs are critically damped`() {
        listOf(ExpressiveMotion.effectsFast, ExpressiveMotion.effectsDefault).forEach { token ->
            assertFloatEquals(1f, token.dampingRatio, 0f)
            assertFalse(token.isBouncy)
        }
    }

    @Test
    fun `tokens build spring specs`() {
        // animationSpec statically returns SpringSpec, so assert the specs
        // carry the token values instead of an always-true type check.
        val spatial = ExpressiveMotion.spatialDefault.animationSpec<Float>()
        assertFloatEquals(ExpressiveMotion.spatialDefault.dampingRatio, spatial.dampingRatio, 0f)
        assertFloatEquals(ExpressiveMotion.spatialDefault.stiffness, spatial.stiffness, 0f)
        val effects: SpringSpec<Float> = ExpressiveMotion.effectsFast.animationSpec()
        assertFloatEquals(ExpressiveMotion.effectsFast.dampingRatio, effects.dampingRatio, 0f)
        assertFloatEquals(ExpressiveMotion.effectsFast.stiffness, effects.stiffness, 0f)
    }

    @Test
    fun `reduced motion snaps`() {
        assertTrue(ExpressiveMotion.reducedMotionSpec is SnapSpec<*>)
    }

    @Test
    fun `invalid tokens are rejected`() {
        assertThrows(IllegalArgumentException::class.java) {
            SpringToken(dampingRatio = 0f, stiffness = 1f)
        }
        assertThrows(IllegalArgumentException::class.java) {
            SpringToken(dampingRatio = 1f, stiffness = 0f)
        }
    }
}
