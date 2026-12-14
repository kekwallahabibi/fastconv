package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionProgress
import com.fastconv.android.MediaRef
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConvertScreenStateTest {

    private fun job(
        id: String,
        kind: MediaKind?,
        status: JobStatus = JobStatus.QUEUED,
        completed: ULong = 0uL,
        total: ULong? = null,
    ) = ConvertJob(
        id = id,
        uri = "content://doc/$id",
        displayName = "$id.bin",
        kind = kind,
        probe = if (kind == null) ProbeState.Pending else ProbeState.Ready(),
        targetFormat = if (kind == null) null else "png",
        status = status,
        progress = ConversionProgress(completed, total),
    )

    private fun queue() = ConvertQueueState(
        orderedIds = listOf("a", "b", "c", "d"),
        jobsById = listOf(
            job("a", MediaKind.VIDEO),
            job("b", MediaKind.IMAGE),
            job("c", MediaKind.AUDIO),
            job("d", null),
        ).associateBy { it.id },
    )

    @Test
    fun `filter counts are live for every chip`() {
        val state = convertScreenState(
            queue = queue(),
            filter = ConvertFilter.ALL,
            batch = ConvertBatchState.IDLE,
            outputTarget = MediaRef("content://out"),
            options = ConvertOptions(),
        )
        assertEquals(4, state.counts.getValue(ConvertFilter.ALL))
        assertEquals(1, state.counts.getValue(ConvertFilter.VIDEO))
        assertEquals(1, state.counts.getValue(ConvertFilter.IMAGES))
        assertEquals(1, state.counts.getValue(ConvertFilter.AUDIO))
        assertEquals(4, state.visibleJobs.size)

        val video = state.copy(filter = ConvertFilter.VIDEO)
        assertEquals(1, video.visibleJobs.size)
        assertEquals(listOf("a"), video.visibleJobs.map { it.id })
    }

    @Test
    fun `status summary stays in sync across filter switches`() {
        val state = convertScreenState(
            queue = queue(),
            filter = ConvertFilter.ALL,
            batch = ConvertBatchState.IDLE,
            outputTarget = MediaRef("content://out"),
            options = ConvertOptions(),
        )
        assertEquals(4, state.statusSummary.totalFiles)
        assertEquals(4, state.statusSummary.visibleFiles)

        for (filter in ConvertFilter.entries) {
            val switched = state.copy(filter = filter)
            assertEquals("total must never depend on the filter", 4, switched.statusSummary.totalFiles)
            assertEquals(
                switched.visibleJobs.size,
                switched.statusSummary.visibleFiles,
            )
        }
    }

    @Test
    fun `status summary tracks running progress`() {
        val running = job("a", MediaKind.VIDEO, JobStatus.RUNNING, completed = 42uL, total = 100uL)
        val state = convertScreenState(
            queue = ConvertQueueState(listOf("a"), mapOf("a" to running)),
            filter = ConvertFilter.ALL,
            batch = ConvertBatchState.RUNNING,
            outputTarget = MediaRef("content://out"),
            options = ConvertOptions(),
        )
        assertEquals(1, state.statusSummary.activeFiles)
        assertEquals(42u, state.statusSummary.runningPercent)
        assertEquals(QueueStatusTone.INFO, state.statusSummary.tone)
    }

    @Test
    fun `status summary reports failures and completed queues`() {
        val failed = job("a", MediaKind.IMAGE, JobStatus.FAILED)
        val failedState = convertScreenState(
            ConvertQueueState(listOf("a"), mapOf("a" to failed)),
            ConvertFilter.ALL,
            ConvertBatchState.IDLE,
            MediaRef("content://out"),
            ConvertOptions(),
        )
        assertEquals(QueueStatusTone.ERROR, failedState.statusSummary.tone)

        val completed = failed.copy(status = JobStatus.COMPLETED)
        val completedState = convertScreenState(
            ConvertQueueState(listOf("a"), mapOf("a" to completed)),
            ConvertFilter.ALL,
            ConvertBatchState.IDLE,
            MediaRef("content://out"),
            ConvertOptions(),
        )
        assertEquals(QueueStatusTone.SUCCESS, completedState.statusSummary.tone)
    }

    @Test
    fun `start requires a target and a probed queued job`() {
        val ready = job("a", MediaKind.IMAGE)
        val withTarget = convertScreenState(
            ConvertQueueState(listOf("a"), mapOf("a" to ready)),
            ConvertFilter.ALL,
            ConvertBatchState.IDLE,
            MediaRef("content://out"),
            ConvertOptions(),
        )
        assertTrue(withTarget.canStart)
        assertEquals("Convert (1)", withTarget.primaryActionLabel)

        assertFalse(withTarget.copy(outputTarget = null).canStart)
        assertFalse(withTarget.copy(batch = ConvertBatchState.RUNNING).canStart)
        assertFalse(
            withTarget.copy(
                queue = ConvertQueueState(listOf("a"), mapOf("a" to ready.copy(probe = ProbeState.Probing))),
            ).canStart,
        )
    }

    @Test
    fun `primary label flips to cancel while a batch is active`() {
        val running = job("a", MediaKind.VIDEO, JobStatus.RUNNING, completed = 1uL, total = 10uL)
        val state = convertScreenState(
            ConvertQueueState(listOf("a"), mapOf("a" to running)),
            ConvertFilter.ALL,
            ConvertBatchState.RUNNING,
            MediaRef("content://out"),
            ConvertOptions(),
        )
        assertTrue(state.canCancel)
        assertEquals("Cancel", state.primaryActionLabel)
        assertEquals(10u, state.runningPercent)
    }

    @Test
    fun `completed job keeps its output for the open and share actions`() {
        val completed = job("a", MediaKind.IMAGE, JobStatus.COMPLETED)
            .copy(outputUris = listOf("content://out/a.png"))
        val state = convertScreenState(
            ConvertQueueState(listOf("a"), mapOf("a" to completed)),
            ConvertFilter.ALL,
            ConvertBatchState.IDLE,
            MediaRef("content://out"),
            ConvertOptions(),
        )
        assertEquals(listOf("content://out/a.png"), state.jobs.single().outputUris)
        assertNull(state.runningPercent)
    }
}
