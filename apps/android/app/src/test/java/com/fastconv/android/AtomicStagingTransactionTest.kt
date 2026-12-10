package com.fastconv.android

import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.UUID
import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows

class AtomicStagingTransactionTest {

    @get:Rule
    val temporary = TemporaryFolder()

    private fun root(): File = File(temporary.root, "job-${UUID.randomUUID()}")

    private fun transaction(
        maxBytes: Long = 4096,
        isCancelled: () -> Boolean = { false },
    ): AtomicStagingTransaction = AtomicStagingTransaction(root(), maxBytes, isCancelled)

    @Test
    fun `stage file creation is exclusive`() {
        transaction().use { staging ->
            val file = staging.stageFile("input.bin")
            assertTrue(file.isFile)
            assertThrows(IOException::class.java) { staging.stageFile("input.bin") }
        }
    }

    @Test
    fun `stage directory creation is exclusive`() {
        transaction().use { staging ->
            val directory = staging.stageDirectory("frames")
            assertTrue(directory.isDirectory)
            assertThrows(IOException::class.java) { staging.stageDirectory("frames") }
        }
    }

    @Test
    fun `entry names must stay a single path segment`() {
        transaction().use { staging ->
            for (name in listOf("../escape", "a/b", "a\\b", ".", "..", " ")) {
                assertThrows("name=$name", IllegalArgumentException::class.java) {
                    staging.stageFile(name)
                }
            }
        }
    }

    @Test
    fun `existing staging root is rejected`() {
        val root = root()
        assertTrue(root.mkdirs())
        assertThrows(IOException::class.java) { AtomicStagingTransaction(root, 1024) }
    }

    @Test
    fun `copy enforces the byte budget`() {
        transaction(maxBytes = 1024).use { staging ->
            val target = staging.stageFile("blob.bin")
            val input = ByteArrayInputStream(ByteArray(2048))
            val error = assertThrows(StagingLimitExceededException::class.java) {
                staging.copyInto(input, target)
            }
            assertEquals(1024L, error.maxStagedBytes)
        }
    }

    @Test
    fun `copy polls cancellation between chunks`() {
        var cancelled = false
        transaction(isCancelled = { cancelled }).use { staging ->
            val target = staging.stageFile("blob.bin")
            val input = object : InputStream() {
                override fun read(): Int = error("single-byte read is never used")
                override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                    // Flip the flag mid-copy: the next loop iteration must stop.
                    cancelled = true
                    return 1
                }
            }
            assertThrows(CancellationException::class.java) {
                staging.copyInto(input, target)
            }
        }
    }

    @Test
    fun `commit runs the write back exactly once`() {
        transaction().use { staging ->
            val output = staging.stageFile("output.bin")
            output.writeBytes(byteArrayOf(1, 2, 3))
            var runs = 0
            staging.commit { runs += 1 }
            assertTrue(staging.isCommitted)
            assertEquals(1, runs)
            assertThrows(IllegalStateException::class.java) { staging.commit { runs += 1 } }
            assertEquals(1, runs)
        }
    }

    @Test
    fun `close without commit rolls back and cleans recursively`() {
        val root = root()
        val staging = AtomicStagingTransaction(root, 4096)
        val directory = staging.stageDirectory("frames")
        val nested = File(directory, "frame1.png").apply { writeBytes(byteArrayOf(9)) }
        assertTrue(nested.isFile)
        staging.close()
        assertFalse(root.exists())
    }

    @Test
    fun `close is idempotent`() {
        val staging = transaction()
        staging.close()
        staging.close()
    }

    @Test
    fun `commit after close is rejected`() {
        val staging = transaction()
        staging.close()
        assertThrows(IllegalStateException::class.java) { staging.commit { } }
    }

    @Test
    fun `commit enforces the budget on native output files`() {
        transaction(maxBytes = 16).use { staging ->
            val output = staging.stageFile("output.bin")
            output.writeBytes(ByteArray(32))
            assertThrows(StagingLimitExceededException::class.java) {
                staging.commit { }
            }
            assertFalse(staging.isCommitted)
        }
    }

    @Test
    fun `failed write back stays uncommitted and is cleaned up`() {
        val root = root()
        val staging = AtomicStagingTransaction(root, 4096)
        val output = staging.stageFile("output.bin")
        output.writeBytes(byteArrayOf(1))
        assertThrows(IOException::class.java) {
            staging.commit { throw IOException("target gone") }
        }
        assertFalse(staging.isCommitted)
        staging.close()
        assertFalse(root.exists())
    }
}
