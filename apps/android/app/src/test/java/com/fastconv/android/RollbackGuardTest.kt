package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException

class RollbackGuardTest {

    @Test
    fun `successful block releases nothing`() {
        val released = mutableListOf<String>()
        val guard = RollbackGuard<String> { released += it }
        val result = guard.guarding {
            guard.track("a")
            guard.track("b")
            "done"
        }
        assertEquals("done", result)
        assertEquals(emptyList<String>(), released)
        assertEquals(2, guard.size)
    }

    @Test
    fun `failure releases every tracked item newest first`() {
        val released = mutableListOf<String>()
        val guard = RollbackGuard<String> { released += it }
        val error = IOException("frame 3 failed")

        val thrown = assertThrows(IOException::class.java) {
            guard.guarding {
                guard.track("frame1")
                guard.track("frame2")
                guard.track("frame3")
                throw error
            }
        }

        assertSame(error, thrown)
        assertEquals(listOf("frame3", "frame2", "frame1"), released)
    }

    @Test
    fun `release failures are suppressed and never mask the original error`() {
        val guard = RollbackGuard<String> { item ->
            throw IllegalStateException("cannot delete $item")
        }
        val error = IOException("write failed")

        val thrown = assertThrows(IOException::class.java) {
            guard.guarding {
                guard.track("frame1")
                throw error
            }
        }

        assertSame(error, thrown)
        assertEquals(1, thrown.suppressed.size)
        assertTrue(thrown.suppressed.single() is IllegalStateException)
    }
}
