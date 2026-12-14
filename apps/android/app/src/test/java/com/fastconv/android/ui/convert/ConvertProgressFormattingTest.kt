package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionProgress
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConvertProgressFormattingTest {

    private fun job(
        status: JobStatus,
        completed: ULong = 0uL,
        total: ULong? = null,
        kind: MediaKind? = MediaKind.VIDEO,
    ) = ConvertJob(
        id = "job",
        uri = "content://doc/job",
        displayName = "clip.mp4",
        kind = kind,
        probe = ProbeState.Ready(),
        targetFormat = "mp4",
        status = status,
        progress = ConversionProgress(completed, total),
    )

    @Test
    fun `static states use exact labels`() {
        assertEquals("Queued", job(JobStatus.QUEUED).statusLabel())
        assertEquals("Preparing…", job(JobStatus.STAGING).statusLabel())
        assertEquals("Saving…", job(JobStatus.COMMITTING).statusLabel())
        assertEquals("Done", job(JobStatus.COMPLETED).statusLabel())
        assertEquals("Failed", job(JobStatus.FAILED).statusLabel())
        assertEquals("Cancelled", job(JobStatus.CANCELLED).statusLabel())
    }

    @Test
    fun `running without progress is never running zero percent`() {
        assertEquals("Running…", job(JobStatus.RUNNING).statusLabel())
        assertEquals("Running…", job(JobStatus.RUNNING, completed = 0uL, total = 10uL).statusLabel())
        assertEquals("Running…", job(JobStatus.RUNNING, completed = 0uL, total = 0uL).statusLabel())
        assertNull(job(JobStatus.RUNNING, completed = 0uL, total = 10uL).progressPercent())
    }

    @Test
    fun `running with a known total renders a determinate percentage`() {
        assertEquals("Running 50%", job(JobStatus.RUNNING, completed = 5uL, total = 10uL).statusLabel())
        assertEquals("Running 100%", job(JobStatus.RUNNING, completed = 10uL, total = 10uL).statusLabel())
    }

    @Test
    fun `tiny progress is clamped to one percent`() {
        assertEquals("Running 1%", job(JobStatus.RUNNING, completed = 1uL, total = 100_000uL).statusLabel())
    }

    @Test
    fun `unknown total with completed work shows the processed count`() {
        assertEquals("Processing (120)", job(JobStatus.RUNNING, completed = 120uL, total = null).statusLabel())
    }

    @Test
    fun `no running combination ever renders frozen running zero percent`() {
        for (total in listOf(null, 0uL, 1uL, 7uL, 100uL)) {
            for (completed in 0uL..(total ?: 200uL)) {
                val label = job(JobStatus.RUNNING, completed = completed, total = total).statusLabel()
                assertTrue(
                    "completed=$completed total=$total rendered '$label'",
                    label != "Running 0%",
                )
            }
        }
    }

    @Test
    fun `failed and cancelled jobs always render zero progress`() {
        val failed = job(JobStatus.FAILED, completed = 3uL, total = 5uL)
        assertEquals(0f, failed.displayProgressFraction(), 0.0f)
        val cancelled = job(JobStatus.CANCELLED, completed = 3uL, total = 5uL)
        assertEquals(0f, cancelled.displayProgressFraction(), 0.0f)
        assertEquals(1f, job(JobStatus.COMPLETED, completed = 3uL, total = 5uL).displayProgressFraction(), 0.0f)
        assertEquals(0.6f, job(JobStatus.RUNNING, completed = 3uL, total = 5uL).displayProgressFraction(), 0.001f)
    }

    @Test
    fun `indeterminate flag matches the rendered bar`() {
        assertTrue(job(JobStatus.RUNNING).isIndeterminate)
        assertTrue(job(JobStatus.RUNNING, completed = 3uL, total = null).isIndeterminate)
        assertFalse(job(JobStatus.RUNNING, completed = 3uL, total = 10uL).isIndeterminate)
        assertFalse(job(JobStatus.COMPLETED, completed = 10uL, total = 10uL).isIndeterminate)
    }
}
