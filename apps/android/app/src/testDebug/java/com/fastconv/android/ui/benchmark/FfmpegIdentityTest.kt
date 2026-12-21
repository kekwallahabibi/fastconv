package com.fastconv.android.ui.benchmark

import java.io.File
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class FfmpegIdentityTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun binary(name: String, content: ByteArray): File =
        tempFolder.newFile(name).apply { writeBytes(content) }

    @Test
    fun identityMatchesTheUnchangedBinary() {
        val file = binary("ffmpeg", byteArrayOf(0x7F, 0x45, 0x4C, 0x46, 1, 2, 3))
        val identity = FfmpegIdentity.of(file)
        assertNotNull(identity)
        assertEquals(file.length(), identity?.length)
        assertEquals(64, identity?.sha256?.length)
        assertTrue(FfmpegIdentity.matches(file, identity))
    }

    @Test
    fun replacedBinaryWithSameLengthIsRejectedByTheDigest() {
        val file = binary("ffmpeg", byteArrayOf(1, 2, 3, 4))
        val identity = FfmpegIdentity.of(file)
        // Same length, same mtime, different payload: only the digest can tell.
        val mtime = file.lastModified()
        file.writeBytes(byteArrayOf(9, 9, 9, 9))
        file.setLastModified(mtime)
        assertFalse(FfmpegIdentity.matches(file, identity))
        assertNotEquals(identity?.sha256, FfmpegIdentity.of(file)?.sha256)
    }

    @Test
    fun missingFileOrNullIdentityNeverMatches() {
        val file = binary("ffmpeg", byteArrayOf(1, 2))
        val identity = FfmpegIdentity.of(file)
        assertNull(FfmpegIdentity.of(File(tempFolder.root, "absent")))
        assertFalse(FfmpegIdentity.matches(file, null))
        assertTrue(file.delete())
        assertFalse(FfmpegIdentity.matches(file, identity))
    }

    @Test
    fun stableProbeRejectsReplacementDuringProbe() = runTest {
        val file = binary("ffmpeg", byteArrayOf(1, 2, 3))
        val mtime = file.lastModified()
        val outcome = FfmpegIdentity.stableProbe(file) {
            file.writeBytes(byteArrayOf(7, 7, 7))
            file.setLastModified(mtime)
            FfmpegVersionProbe.Success("ffmpeg version probe")
        }
        assertNull(outcome.identity)
        assertTrue(outcome.probe is FfmpegVersionProbe.Threw)
    }

    @Test
    fun stableProbeKeepsIdentityWhenUnchanged() = runTest {
        val file = binary("ffmpeg", byteArrayOf(1, 2, 3))
        val outcome = FfmpegIdentity.stableProbe(file) {
            FfmpegVersionProbe.Success("ffmpeg version probe")
        }
        assertNotNull(outcome.identity)
        assertTrue(outcome.probe is FfmpegVersionProbe.Success)
    }

    @Test
    fun identityBoundExecutorRefusesReplacementBetweenRepeats() = runTest {
        val file = binary("ffmpeg", byteArrayOf(1, 2, 3, 4))
        val delegate = RecordingSuiteFfmpegExecutor()
        val executor = IdentityBoundSuiteFfmpegExecutor(FfmpegIdentity.of(file), delegate)
        executor.run(file.absolutePath, listOf("-version"), 1_000)
        assertEquals(1, delegate.calls)
        // Same length and mtime, different payload: only the digest detects it.
        val mtime = file.lastModified()
        file.writeBytes(byteArrayOf(9, 9, 9, 9))
        file.setLastModified(mtime)
        val failure = runCatching {
            executor.run(file.absolutePath, listOf("-version"), 1_000)
        }.exceptionOrNull()
        assertTrue(failure is BenchmarkToolException)
        assertEquals(1, delegate.calls)
    }

    private class RecordingSuiteFfmpegExecutor : SuiteFfmpegExecutor {
        var calls: Int = 0

        override suspend fun run(binaryPath: String, args: List<String>, timeoutMs: Long): FfmpegResult {
            calls += 1
            return FfmpegResult(exitCode = 0, output = "", timedOut = false)
        }
    }

    @Test
    fun probePolicyGatesAppDataAndRestoredPaths() {
        // Explicitly typed/picked in this session: probed immediately.
        assertTrue(FfmpegSource.USER_INPUT.mayProbeBeforeExplicitRun(restoredUserPath = false))
        // Restored from persistence: no exec until the user acts.
        assertFalse(FfmpegSource.USER_INPUT.mayProbeBeforeExplicitRun(restoredUserPath = true))
        // Locations the app does not control: only an explicit run probes them.
        assertFalse(FfmpegSource.EXTERNAL_FILES.mayProbeBeforeExplicitRun(restoredUserPath = false))
        assertFalse(FfmpegSource.PATH_LOOKUP.mayProbeBeforeExplicitRun(restoredUserPath = false))
        // App-shipped / tmp candidates keep their existing discovery behavior.
        assertTrue(FfmpegSource.BUNDLED_LIB.mayProbeBeforeExplicitRun(restoredUserPath = true))
        assertTrue(FfmpegSource.TMP.mayProbeBeforeExplicitRun(restoredUserPath = true))
    }
}
