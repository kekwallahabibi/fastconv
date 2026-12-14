package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionProgress
import com.fastconv.android.testMediaInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConvertQueueStoreTest {

    private fun job(id: String = "job-1", uri: String = "content://doc/$id") = ConvertJob(
        id = id,
        uri = uri,
        displayName = "clip.png",
    )

    @Test
    fun `add keeps insertion order in the normalized queue`() {
        val store = ConvertQueueStore()
        assertTrue(store.add(job("a")))
        assertTrue(store.add(job("b")))
        assertTrue(store.add(job("c")))

        assertEquals(listOf("a", "b", "c"), store.current.orderedIds)
        assertEquals(listOf("a", "b", "c"), store.current.jobs.map { it.id })
    }

    @Test
    fun `duplicate ids are rejected instead of overwriting`() {
        val store = ConvertQueueStore()
        assertTrue(store.add(job("a")))
        assertFalse(store.add(job("a").copy(displayName = "other.png")))
        assertEquals("clip.png", store.current.job("a")?.displayName)
    }

    @Test
    fun `running jobs cannot be removed`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        assertTrue(store.markDispatched("a"))
        assertTrue(store.markPhase("a", JobStatus.RUNNING))

        assertFalse(store.remove("a"))
        assertTrue(store.current.job("a") != null)

        assertTrue(store.markCompleted("a", ConversionOutcome("ok")))
        assertTrue(store.remove("a"))
        assertNull(store.current.job("a"))
    }

    @Test
    fun `running jobs cannot be retargeted`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markProbed("a", testMediaInfo(), targetFormat = "png")
        assertTrue(store.setTarget("a", "webp"))
        store.markDispatched("a")
        store.markPhase("a", JobStatus.STAGING)

        assertFalse(store.setTarget("a", "jpeg"))
        assertEquals("webp", store.current.job("a")?.targetFormat)

        store.markCompleted("a", ConversionOutcome("ok", listOf("content://out/a.webp")))
        assertTrue(store.setTarget("a", "jpeg"))
        val retargeted = store.current.job("a")
        assertEquals("jpeg", retargeted?.targetFormat)
        // The old output belongs to the old format: retargeting re-queues.
        assertEquals(JobStatus.QUEUED, retargeted?.status)
        assertTrue(retargeted?.outputUris?.isEmpty() == true)
    }

    @Test
    fun `jobs whose probe failed can be requeued`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markProbing("a")
        store.markProbeFailed("a", "unreadable")

        assertTrue(store.requeue("a"))
        val requeued = store.current.job("a")
        assertEquals(ProbeState.Pending, requeued?.probe)
        assertEquals(JobStatus.QUEUED, requeued?.status)
        assertNull(requeued?.failureReason)
    }

    @Test
    fun `probe stores the narrow kind, metadata and default target`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markProbing("a")
        assertTrue(
            store.markProbed(
                "a",
                testMediaInfo(
                    kind = "video",
                    format = "mp4",
                    streams = 3u,
                    width = 1920u,
                    height = 1080u,
                    videoCodec = "h264",
                    audioCodec = "aac",
                ),
                targetFormat = "mkv",
            ),
        )
        val probed = store.current.job("a")
        assertEquals(MediaKind.VIDEO, probed?.kind)
        assertEquals("mp4", probed?.sourceFormat)
        assertEquals("h264", probed?.videoCodec)
        assertEquals("aac", probed?.audioCodec)
        assertEquals(ProbeState.Ready("h264", "aac"), probed?.probe)
        assertEquals(1920u, probed?.width)
        assertEquals(1080u, probed?.height)
        assertEquals(3u, probed?.streams)
        assertEquals("mkv", probed?.targetFormat)
        assertTrue(probed?.hasResolution == true)
    }

    @Test
    fun `zero dimensions are never shown as a resolution`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markProbed("a", testMediaInfo(width = 0u, height = 1080u), targetFormat = "png")
        assertFalse(store.current.job("a")?.hasResolution == true)
    }

    @Test
    fun `unknown probe kind becomes a failed probe`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markProbed("a", testMediaInfo(kind = "subtitle"), targetFormat = null)
        val failed = store.current.job("a")?.probe
        assertTrue(failed is ProbeState.Failed)
        assertNull(store.current.job("a")?.kind)
    }

    @Test
    fun `progress only applies to the active job`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        assertFalse(store.markProgress("a", ConversionProgress(5uL, 10uL)))

        store.markDispatched("a")
        assertTrue(store.markProgress("a", ConversionProgress(5uL, 10uL)))
        val running = store.current.job("a")
        assertEquals(JobStatus.RUNNING, running?.status)
        assertEquals(ConversionProgress(5uL, 10uL), running?.progress)

        store.markCompleted("a", ConversionOutcome("ok"))
        assertFalse(store.markProgress("a", ConversionProgress(9uL, 10uL)))
    }

    @Test
    fun `terminal jobs can be requeued`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markDispatched("a")
        store.markFailed("a", "boom")
        store.markProgress("a", ConversionProgress(1uL, 2uL))

        assertTrue(store.requeue("a"))
        val requeued = store.current.job("a")
        assertEquals(JobStatus.QUEUED, requeued?.status)
        assertEquals(ConversionProgress(), requeued?.progress)
        assertNull(requeued?.failureReason)
    }

    @Test
    fun `requeue resets cancelled jobs and ignores active jobs`() {
        val store = ConvertQueueStore()
        store.add(job("a"))
        store.markDispatched("a")
        store.markPhase("a", JobStatus.RUNNING)

        assertFalse(store.requeue("a"))
        assertEquals(JobStatus.RUNNING, store.current.job("a")?.status)

        store.markCancelled("a")
        assertTrue(store.requeue("a"))
        assertEquals(JobStatus.QUEUED, store.current.job("a")?.status)
    }
}
