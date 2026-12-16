package com.fastconv.android.ui.theme

import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class TabTransitionTest {

    private val orderedRoutes = listOf("convert", "frames", "stack", "settings")

    @Test
    fun `forward tab switches slide forward by ordinal`() {
        assertEquals(
            TabSlideDirection.FORWARD,
            ExpressiveMotion.tabSlideDirection(0, 1, reducedMotion = false),
        )
        assertEquals(
            TabSlideDirection.FORWARD,
            ExpressiveMotion.tabSlideDirection(0, 3, reducedMotion = false),
        )
        assertEquals(
            TabSlideDirection.FORWARD,
            ExpressiveMotion.tabSlideDirection(1, 2, reducedMotion = false),
        )
    }

    @Test
    fun `backward tab switches slide backward by ordinal`() {
        assertEquals(
            TabSlideDirection.BACKWARD,
            ExpressiveMotion.tabSlideDirection(3, 0, reducedMotion = false),
        )
        assertEquals(
            TabSlideDirection.BACKWARD,
            ExpressiveMotion.tabSlideDirection(2, 1, reducedMotion = false),
        )
    }

    @Test
    fun `same tab resolves to none`() {
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(2, 2, reducedMotion = false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("stack", "stack", orderedRoutes, false),
        )
    }

    @Test
    fun `unknown or null routes resolve to none`() {
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("nope", "settings", orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("convert", "nope", orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(null, "frames", orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("convert", null, orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(null, null, orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("", "frames", orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(-1, 2, reducedMotion = false),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(0, -1, reducedMotion = false),
        )
    }

    @Test
    fun `route overload follows destination ordinal order`() {
        assertEquals(
            TabSlideDirection.FORWARD,
            ExpressiveMotion.tabSlideDirection("convert", "settings", orderedRoutes, false),
        )
        assertEquals(
            TabSlideDirection.BACKWARD,
            ExpressiveMotion.tabSlideDirection("settings", "frames", orderedRoutes, false),
        )
    }

    @Test
    fun `reduced motion resolves to none in both directions`() {
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(0, 3, reducedMotion = true),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection(3, 0, reducedMotion = true),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("convert", "settings", orderedRoutes, true),
        )
        assertEquals(
            TabSlideDirection.NONE,
            ExpressiveMotion.tabSlideDirection("settings", "convert", orderedRoutes, true),
        )
    }

    @Test
    fun `enter and exit offsets follow direction signs`() {
        val width = 1080
        // Forward: enter from the right (+width), exit to the left (-width).
        assertEquals(width, ExpressiveMotion.tabEnterInitialOffset(TabSlideDirection.FORWARD, width))
        assertEquals(-width, ExpressiveMotion.tabExitTargetOffset(TabSlideDirection.FORWARD, width))
        // Backward: enter from the left (-width), exit to the right (+width).
        assertEquals(-width, ExpressiveMotion.tabEnterInitialOffset(TabSlideDirection.BACKWARD, width))
        assertEquals(width, ExpressiveMotion.tabExitTargetOffset(TabSlideDirection.BACKWARD, width))
        // None (same/unknown/reduced): no offset at all.
        assertEquals(0, ExpressiveMotion.tabEnterInitialOffset(TabSlideDirection.NONE, width))
        assertEquals(0, ExpressiveMotion.tabExitTargetOffset(TabSlideDirection.NONE, width))
    }

    @Test
    fun `none direction snaps with no transition`() {
        assertEquals(EnterTransition.None, ExpressiveMotion.tabEnterTransition(TabSlideDirection.NONE))
        assertEquals(ExitTransition.None, ExpressiveMotion.tabExitTransition(TabSlideDirection.NONE))
    }

    @Test
    fun `forward and backward directions produce sliding transitions`() {
        assertNotEquals(
            EnterTransition.None,
            ExpressiveMotion.tabEnterTransition(TabSlideDirection.FORWARD),
        )
        assertNotEquals(
            EnterTransition.None,
            ExpressiveMotion.tabEnterTransition(TabSlideDirection.BACKWARD),
        )
        assertNotEquals(
            ExitTransition.None,
            ExpressiveMotion.tabExitTransition(TabSlideDirection.FORWARD),
        )
        assertNotEquals(
            ExitTransition.None,
            ExpressiveMotion.tabExitTransition(TabSlideDirection.BACKWARD),
        )
    }
}
