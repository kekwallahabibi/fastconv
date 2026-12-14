package com.fastconv.android.ui.sheets

import com.fastconv.android.speedIssues
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FxSpeedTest {

    @Test
    fun `slider minimum survives rounding and validates`() {
        val minimum = roundSpeed(0.0625)
        assertEquals(0.0625, minimum, 0.0)
        assertTrue(speedIssues(minimum).isEmpty())
    }

    @Test
    fun `rounded speed never leaves the validated range`() {
        assertEquals(64.0, roundSpeed(100.0), 0.0)
        assertTrue(speedIssues(roundSpeed(100.0)).isEmpty())
    }
}
