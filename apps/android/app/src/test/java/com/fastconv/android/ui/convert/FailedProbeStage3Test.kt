package com.fastconv.android.ui.convert

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class FailedProbeStage3Test {

    private fun job(probe: ProbeState, status: JobStatus = JobStatus.QUEUED) = ConvertJob(
        id = "job-1",
        uri = "content://media/1",
        displayName = "clip.mp4",
        probe = probe,
        status = status,
    )

    @Test
    fun `failed probe reads as Failed and never Queued`() {
        val failed = job(ProbeState.Failed("could not read media"))
        assertEquals(JobStatus.FAILED, failed.displayStatus)
        assertEquals("Failed", failed.statusLabel())
        assertFalse(failed.canChangeTarget)
    }

    @Test
    fun `healthy queued job still reads Queued`() {
        val queued = job(ProbeState.Pending)
        assertEquals(JobStatus.QUEUED, queued.displayStatus)
        assertEquals("Queued", queued.statusLabel())
    }

    @Test
    fun `failed probes count toward the header failed count`() {
        val state = ConvertScreenState(
            queue = ConvertQueueState(
                orderedIds = listOf("a", "b", "c"),
                jobsById = mapOf(
                    "a" to job(ProbeState.Failed("bad")).copy(id = "a"),
                    "b" to job(ProbeState.Ready()).copy(id = "b"),
                    "c" to job(ProbeState.Ready(), JobStatus.FAILED).copy(id = "c"),
                ),
            ),
        )
        assertEquals(3, state.statusSummary.totalFiles)
        assertEquals(2, state.statusSummary.failedFiles)
    }
}
