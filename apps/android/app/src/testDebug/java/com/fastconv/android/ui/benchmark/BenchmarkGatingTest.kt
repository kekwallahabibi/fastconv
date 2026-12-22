package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkGatingTest {

    private fun lookup(setup: FfmpegSetupState): FfmpegLookup {
        val status = FfmpegCandidateStatus(
            FfmpegCandidate("/data/local/tmp/ffmpeg", FfmpegSource.TMP),
            setup,
        )
        return FfmpegLookup(
            tool = if (setup is FfmpegSetupState.Valid) FfmpegTool(status.path, status.source) else null,
            ffprobe = null,
            notes = emptyList(),
            candidateStatuses = listOf(status),
        )
    }

    private fun state(
        mode: BenchmarkMode,
        fixture: FixtureKind = FixtureKind.IMAGE,
        lookup: FfmpegLookup?,
        running: Boolean = false,
    ): BenchmarkUiState {
        val presets = BenchmarkPresets.forFixture(fixture)
        return BenchmarkUiState(
            fixture = fixture,
            presets = presets,
            preset = presets.firstOrNull(),
            mode = mode,
            ffmpegLookup = lookup,
            running = running,
        )
    }

    @Test
    fun comparisonWithoutFfmpegIsBlockedWithTheDetectionState() {
        val notFound = FfmpegSetupState.NotFound("no file at this path")
        assertEquals(
            RunBlocker.FfmpegUnavailable(notFound),
            state(BenchmarkMode.COMPARISON, lookup = lookup(notFound)).runBlockReason(),
        )
        val wrongAbi = FfmpegSetupState.WrongAbi("binary is x86_64, device needs arm64-v8a")
        assertEquals(
            RunBlocker.FfmpegUnavailable(wrongAbi),
            state(BenchmarkMode.COMPARISON, lookup = lookup(wrongAbi)).runBlockReason(),
        )
    }

    @Test
    fun comparisonWithDeferredCandidateCanRunAndProbesOnRun() {
        // Gates passed but the version probe waits for the explicit run action.
        val deferred = FfmpegSetupState.NotProbed("ffmpeg -version not probed yet")
        val ui = state(BenchmarkMode.COMPARISON, lookup = lookup(deferred))
        assertNull(ui.runBlockReason())
        assertTrue(ui.canRun)
    }

    @Test
    fun comparisonWithValidFfmpegCanRun() {
        val ui = state(BenchmarkMode.COMPARISON, lookup = lookup(FfmpegSetupState.Valid("ffmpeg version 6.1")))
        assertNull(ui.runBlockReason())
        assertTrue(ui.canRun)
    }

    @Test
    fun fastconvOnlyRunsWithoutFfmpegForNonVideoFixtures() {
        val ui = state(BenchmarkMode.FASTCONV_ONLY, lookup = lookup(FfmpegSetupState.NotFound("no file")))
        assertNull(ui.runBlockReason())
        assertTrue(ui.canRun)
    }

    @Test
    fun fastconvOnlyVideoStillNeedsFfmpegForGeneration() {
        val ui = state(
            BenchmarkMode.FASTCONV_ONLY,
            fixture = FixtureKind.VIDEO,
            lookup = lookup(FfmpegSetupState.NotFound("no file")),
        )
        assertEquals(RunBlocker.VideoFixtureNeedsFfmpeg, ui.runBlockReason())
        assertFalse(ui.canRun)
    }

    @Test
    fun fastconvOnlyVideoRunsWhenFfmpegIsValid() {
        val ui = state(
            BenchmarkMode.FASTCONV_ONLY,
            fixture = FixtureKind.VIDEO,
            lookup = lookup(FfmpegSetupState.Valid("ffmpeg version 6.1")),
        )
        assertNull(ui.runBlockReason())
        assertTrue(ui.canRun)
    }

    @Test
    fun noPresetIsItsOwnBlocker() {
        val ui = BenchmarkUiState(preset = null)
        assertEquals(RunBlocker.NoPreset, ui.runBlockReason())
        assertFalse(ui.canRun)
    }

    @Test
    fun runningDisablesRunEvenWhenNothingBlocks() {
        val ui = state(
            BenchmarkMode.FASTCONV_ONLY,
            lookup = lookup(FfmpegSetupState.NotFound("no file")),
            running = true,
        )
        assertNull(ui.runBlockReason())
        assertFalse(ui.canRun)
    }

    @Test
    fun aLookupThatHasNotRunYetHasNoStateToExplain() {
        assertEquals(
            RunBlocker.FfmpegUnavailable(null),
            state(BenchmarkMode.COMPARISON, lookup = null).runBlockReason(),
        )
    }

    @Test
    fun initDiscoveryNeverSupersedesAConcurrentSelection() {
        // The preference read is IO: a picker selection may land first.
        assertEquals(
            InitDiscovery.SKIP_USER_SELECTION,
            initDiscoveryDecision(restoredPath = "/saved/ffmpeg", currentInput = "/picked/ffmpeg"),
        )
        assertEquals(
            InitDiscovery.PROBE_RESTORED,
            initDiscoveryDecision(restoredPath = "/saved/ffmpeg", currentInput = ""),
        )
        assertEquals(
            InitDiscovery.LOOKUP_BLANK,
            initDiscoveryDecision(restoredPath = null, currentInput = ""),
        )
    }
}
