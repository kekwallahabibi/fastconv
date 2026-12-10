package com.fastconv.android.ui.navigation

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NavigationWidthClassTest {

    @Test
    fun `phone widths are compact and use the bottom bar`() {
        for (width in listOf(0, 320, 360, 411, 599)) {
            val bucket = NavigationWidthClass.classify(width)
            assertEquals("width=$width", NavigationWidthClass.COMPACT, bucket)
            assertFalse(bucket.usesNavigationRail)
        }
    }

    @Test
    fun `tablet and foldable widths switch to the rail at 600dp`() {
        assertEquals(NavigationWidthClass.MEDIUM, NavigationWidthClass.classify(600))
        assertEquals(NavigationWidthClass.MEDIUM, NavigationWidthClass.classify(720))
        assertEquals(NavigationWidthClass.MEDIUM, NavigationWidthClass.classify(839))
        assertTrue(NavigationWidthClass.classify(600).usesNavigationRail)
    }

    @Test
    fun `large screens are expanded and still use the rail`() {
        assertEquals(NavigationWidthClass.EXPANDED, NavigationWidthClass.classify(840))
        assertEquals(NavigationWidthClass.EXPANDED, NavigationWidthClass.classify(1280))
        assertTrue(NavigationWidthClass.classify(1280).usesNavigationRail)
    }
}
