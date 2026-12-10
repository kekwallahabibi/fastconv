package com.fastconv.android

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class StagingQuotaGuardTest {

    @get:Rule
    val temporary = TemporaryFolder()

    private var clock = 0L

    private fun guard(root: File, maxBytes: Long, interval: Long = 100): StagingQuotaGuard =
        StagingQuotaGuard(root, maxBytes, interval) { clock }

    @Test
    fun `under the budget stays clear`() {
        val root = temporary.newFolder("job")
        File(root, "input.bin").writeBytes(ByteArray(32))
        val guard = guard(root, maxBytes = 1024)

        assertFalse(guard.check())
        assertFalse(guard.isExceeded)
    }

    @Test
    fun `over the budget trips and stays tripped`() {
        val root = temporary.newFolder("job")
        File(root, "frame.png").writeBytes(ByteArray(2048))
        val guard = guard(root, maxBytes = 1024)

        assertTrue(guard.check())
        assertTrue(guard.isExceeded)
        // Stays tripped even if the files disappear afterwards.
        File(root, "frame.png").delete()
        clock += 1000
        assertTrue(guard.check())
    }

    @Test
    fun `checks are throttled between directory walks`() {
        val root = temporary.newFolder("job")
        val guard = guard(root, maxBytes = 1024, interval = 100)
        assertFalse(guard.check())

        File(root, "frame.png").writeBytes(ByteArray(2048))
        // Same instant: throttled, no walk, still reported clear.
        assertFalse(guard.check())

        clock += 100
        assertTrue(guard.check())
    }
}
