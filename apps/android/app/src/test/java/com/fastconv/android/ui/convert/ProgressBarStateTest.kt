package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionProgress
import com.fastconv.android.ConversionRequest
import com.fastconv.android.MediaRef
import com.fastconv.android.ui.common.ProgressBarState
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.common.progressBarState
import com.fastconv.android.ui.common.resolveProgressBarState
import com.fastconv.android.ui.components.WaveProgressPolicy
import com.fastconv.android.ui.components.waveAmplitudeDp
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ProgressBarStateTest {

    private fun job(
        status: JobStatus,
        completed: ULong = 0uL,
        total: ULong? = null,
        probe: ProbeState = ProbeState.Ready(),
    ) = ConvertJob(
        id = "job",
        uri = "content://doc/job",
        displayName = "clip.mp4",
        kind = MediaKind.VIDEO,
        probe = probe,
        targetFormat = "mp4",
        status = status,
        progress = ConversionProgress(completed, total),
    )

    private fun assertState(
        actual: ProgressBarState,
        animate: Boolean,
        fraction: Float?,
    ) {
        assertEquals("animate", animate, actual.animate)
        if (fraction == null) {
            assertNull("indeterminate fraction", actual.fraction)
            assertEquals(ProgressBarState.AnimateIndeterminate, actual)
        } else {
            assertEquals("fraction", fraction, actual.fraction)
        }
        assertEquals(
            "animate flag must match variant",
            actual is ProgressBarState.AnimateDeterminate ||
                actual is ProgressBarState.AnimateIndeterminate,
            actual.animate,
        )
    }

    @Test
    fun `queued is a still determinate zero line`() {
        assertState(job(JobStatus.QUEUED).progressBarState(), animate = false, fraction = 0f)
        // Even a stale fraction on a queued job never animates or shows.
        assertState(
            job(JobStatus.QUEUED, completed = 3uL, total = 5uL).progressBarState(),
            animate = false,
            fraction = 0f,
        )
        assertFalse(job(JobStatus.QUEUED).isIndeterminate)
    }

    @Test
    fun `failed probe queued job is still zero via display status`() {
        val failedProbe = job(
            JobStatus.QUEUED,
            completed = 3uL,
            total = 5uL,
            probe = ProbeState.Failed("unreadable"),
        )
        assertEquals(JobStatus.FAILED, failedProbe.displayStatus)
        assertState(failedProbe.progressBarState(), animate = false, fraction = 0f)
    }

    @Test
    fun `staging and committing animate indeterminate only without a fraction`() {
        for (status in listOf(JobStatus.STAGING, JobStatus.COMMITTING)) {
            assertState(
                job(status).progressBarState(),
                animate = true,
                fraction = null,
            )
            assertState(
                job(status, completed = 3uL, total = null).progressBarState(),
                animate = true,
                fraction = null,
            )
            assertState(
                job(status, completed = 3uL, total = 5uL).progressBarState(),
                animate = true,
                fraction = 0.6f,
            )
            // Zero completed with a known total is determinate 0f, never indeterminate.
            assertState(
                job(status, completed = 0uL, total = 5uL).progressBarState(),
                animate = true,
                fraction = 0f,
            )
        }
    }

    @Test
    fun `running with a fraction animates determinate including zero completed`() {
        assertState(
            job(JobStatus.RUNNING, completed = 0uL, total = 10uL).progressBarState(),
            animate = true,
            fraction = 0f,
        )
        assertState(
            job(JobStatus.RUNNING, completed = 3uL, total = 5uL).progressBarState(),
            animate = true,
            fraction = 0.6f,
        )
        assertState(
            job(JobStatus.RUNNING, completed = 5uL, total = 5uL).progressBarState(),
            animate = true,
            fraction = 1f,
        )
        // Overflow clamps inside ConversionProgress.fraction.
        assertState(
            job(JobStatus.RUNNING, completed = 9uL, total = 5uL).progressBarState(),
            animate = true,
            fraction = 1f,
        )
        assertFalse(job(JobStatus.RUNNING, completed = 0uL, total = 10uL).isIndeterminate)
    }

    @Test
    fun `running without a known total animates indeterminate`() {
        assertState(job(JobStatus.RUNNING).progressBarState(), animate = true, fraction = null)
        assertState(
            job(JobStatus.RUNNING, completed = 3uL, total = null).progressBarState(),
            animate = true,
            fraction = null,
        )
        assertState(
            job(JobStatus.RUNNING, completed = 3uL, total = 0uL).progressBarState(),
            animate = true,
            fraction = null,
        )
        assertTrue(job(JobStatus.RUNNING).isIndeterminate)
        assertTrue(job(JobStatus.RUNNING, completed = 3uL, total = null).isIndeterminate)
    }

    @Test
    fun `terminal jobs are still straight lines at fixed fractions`() {
        assertState(
            job(JobStatus.COMPLETED, completed = 3uL, total = 5uL).progressBarState(),
            animate = false,
            fraction = 1f,
        )
        assertState(
            job(JobStatus.COMPLETED).progressBarState(),
            animate = false,
            fraction = 1f,
        )
        assertState(
            job(JobStatus.FAILED, completed = 3uL, total = 5uL).progressBarState(),
            animate = false,
            fraction = 0f,
        )
        assertState(
            job(JobStatus.CANCELLED, completed = 3uL, total = 5uL).progressBarState(),
            animate = false,
            fraction = 0f,
        )
    }

    @Test
    fun `isIndeterminate always matches the resolved bar`() {
        for (status in JobStatus.entries) {
            for (total in listOf(null, 0uL, 1uL, 10uL)) {
                for (completed in listOf(0uL, 3uL, 10uL)) {
                    val candidate = job(status, completed = completed, total = total)
                    val state = candidate.progressBarState()
                    assertEquals(
                        "status=$status completed=$completed total=$total",
                        state is ProgressBarState.AnimateIndeterminate,
                        candidate.isIndeterminate,
                    )
                    if (state.fraction != null) {
                        assertFalse(
                            "fraction ${state.fraction} must never be indeterminate",
                            candidate.isIndeterminate,
                        )
                    }
                }
            }
        }
    }

    @Test
    fun `resolver clamps fractions and gates on active`() {
        assertEquals(
            ProgressBarState.AnimateDeterminate(1f),
            resolveProgressBarState(isActive = true, fraction = 1.7f, stillFraction = 0f),
        )
        assertEquals(
            ProgressBarState.AnimateDeterminate(0f),
            resolveProgressBarState(isActive = true, fraction = -0.2f, stillFraction = 1f),
        )
        assertEquals(
            ProgressBarState.AnimateIndeterminate,
            resolveProgressBarState(isActive = true, fraction = null, stillFraction = 1f),
        )
        assertEquals(
            ProgressBarState.StillDeterminate(1f),
            resolveProgressBarState(isActive = false, fraction = 1.7f, stillFraction = 1f),
        )
    }

    @Test
    fun `determinate variants reject out of range fractions`() {
        assertThrows(IllegalArgumentException::class.java) {
            ProgressBarState.AnimateDeterminate(1.5f)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ProgressBarState.StillDeterminate(-0.1f)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ProgressBarState.StillDeterminate(Float.NaN)
        }
    }

    @Test
    fun `workspace running animates determinate first`() {
        assertState(
            WorkspaceRunState.Running(ConversionProgress(0uL, 10uL)).progressBarState(),
            animate = true,
            fraction = 0f,
        )
        assertState(
            WorkspaceRunState.Running(ConversionProgress(3uL, 5uL)).progressBarState(),
            animate = true,
            fraction = 0.6f,
        )
        assertState(
            WorkspaceRunState.Running(ConversionProgress(3uL, null)).progressBarState(),
            animate = true,
            fraction = null,
        )
        assertState(
            WorkspaceRunState.Running().progressBarState(),
            animate = true,
            fraction = null,
        )
    }

    @Test
    fun `workspace settled states are still lines`() {
        assertState(WorkspaceRunState.Idle.progressBarState(), animate = false, fraction = 0f)
        assertState(
            WorkspaceRunState.Failed("boom").progressBarState(),
            animate = false,
            fraction = 0f,
        )
        assertState(
            WorkspaceRunState.Cancelled.progressBarState(),
            animate = false,
            fraction = 0f,
        )
        val completed = WorkspaceRunState.Completed(
            request = ConversionRequest.ExtractFrames(
                source = MediaRef(uri = "content://video"),
                target = MediaRef(uri = "content://out"),
            ),
            outcome = ConversionOutcome(message = "ok"),
        )
        assertState(completed.progressBarState(), animate = false, fraction = 1f)
    }

    @Test
    fun `amplitude is zero whenever still or reduced and positive only when animating`() {
        assertEquals(0f, waveAmplitudeDp(animate = false, reducedMotion = false, fraction = 0.6f), 0f)
        assertEquals(0f, waveAmplitudeDp(animate = false, reducedMotion = false, fraction = null), 0f)
        assertEquals(0f, waveAmplitudeDp(animate = false, reducedMotion = true, fraction = 0.6f), 0f)
        assertEquals(0f, waveAmplitudeDp(animate = true, reducedMotion = true, fraction = 0.6f), 0f)
        assertEquals(0f, waveAmplitudeDp(animate = true, reducedMotion = true, fraction = null), 0f)
        assertEquals(
            WaveProgressPolicy.DETERMINATE_MIN_AMPLITUDE + WaveProgressPolicy.DETERMINATE_AMPLITUDE_RANGE * 0.5f,
            waveAmplitudeDp(animate = true, reducedMotion = false, fraction = 0.5f),
            0.001f,
        )
        assertEquals(
            WaveProgressPolicy.DETERMINATE_MIN_AMPLITUDE,
            waveAmplitudeDp(animate = true, reducedMotion = false, fraction = 0f),
            0.001f,
        )
        assertEquals(
            WaveProgressPolicy.DETERMINATE_MIN_AMPLITUDE + WaveProgressPolicy.DETERMINATE_AMPLITUDE_RANGE,
            waveAmplitudeDp(animate = true, reducedMotion = false, fraction = 1f),
            0.001f,
        )
        assertEquals(
            WaveProgressPolicy.INDETERMINATE_AMPLITUDE,
            waveAmplitudeDp(animate = true, reducedMotion = false, fraction = null),
            0.001f,
        )
        // Out-of-range fractions clamp instead of exceeding the wave band.
        assertEquals(3f, waveAmplitudeDp(animate = true, reducedMotion = false, fraction = 9f), 0.001f)
        assertEquals(1.5f, waveAmplitudeDp(animate = true, reducedMotion = false, fraction = -9f), 0.001f)
    }

    @Test
    fun `resolved states drive amplitude including reduced motion override`() {
        val states = listOf(
            job(JobStatus.QUEUED).progressBarState(),
            job(JobStatus.RUNNING, completed = 0uL, total = 10uL).progressBarState(),
            job(JobStatus.RUNNING).progressBarState(),
            job(JobStatus.STAGING).progressBarState(),
            job(JobStatus.COMPLETED, completed = 3uL, total = 5uL).progressBarState(),
            job(JobStatus.FAILED, completed = 3uL, total = 5uL).progressBarState(),
            job(JobStatus.CANCELLED, completed = 3uL, total = 5uL).progressBarState(),
            WorkspaceRunState.Running(ConversionProgress(1uL, 4uL)).progressBarState(),
            WorkspaceRunState.Cancelled.progressBarState(),
        )
        for (state in states) {
            val fullMotion = waveAmplitudeDp(
                animate = state.animate,
                reducedMotion = false,
                fraction = state.fraction,
            )
            val reduced = waveAmplitudeDp(
                animate = state.animate,
                reducedMotion = true,
                fraction = state.fraction,
            )
            assertEquals("reduced motion must flatten $state", 0f, reduced, 0f)
            if (state.animate) {
                assertTrue("animating $state must wave at full motion", fullMotion > 0f)
            } else {
                assertEquals("still $state must be flat", 0f, fullMotion, 0f)
                assertTrue("still $state must be determinate", state.fraction != null)
            }
        }
    }
}
