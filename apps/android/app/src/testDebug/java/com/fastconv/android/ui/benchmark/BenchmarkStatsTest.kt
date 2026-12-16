package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkStatsTest {

    @Test
    fun medianUsesMiddleSampleForOddCount() {
        val stats = TimingStats.of(listOf(30.0, 10.0, 20.0))
        assertNotNull(stats)
        stats!!
        assertEquals(20.0, stats.medianMs, 0.000_1)
        assertEquals(10.0, stats.minMs, 0.000_1)
        assertEquals(30.0, stats.maxMs, 0.000_1)
        assertEquals(20.0, stats.meanMs, 0.000_1)
        assertEquals(3, stats.runs)
    }

    @Test
    fun medianAveragesTwoMiddleSamplesForEvenCount() {
        val stats = TimingStats.of(listOf(40.0, 10.0, 30.0, 20.0))!!
        assertEquals(25.0, stats.medianMs, 0.000_1)
    }

    @Test
    fun emptySamplesHaveNoStats() {
        assertNull(TimingStats.of(emptyList()))
    }

    @Test
    fun speedupIsFfmpegMedianOverFastconvMedian() {
        val fastconv = TimingStats.of(listOf(100.0, 100.0, 100.0))
        val ffmpeg = TimingStats.of(listOf(200.0, 250.0, 200.0))
        assertEquals(2.0, speedup(fastconv, ffmpeg)!!, 0.000_1)
    }

    @Test
    fun speedupNeedsBothSidesAndPositiveMedian() {
        assertNull(speedup(null, TimingStats.of(listOf(1.0))))
        assertNull(speedup(TimingStats.of(listOf(1.0)), null))
        assertNull(speedup(TimingStats.of(listOf(0.0)), TimingStats.of(listOf(1.0))))
    }

    @Test
    fun interleavedPlanAlternatesEnginesIncludingWarmups() {
        val plan = BenchmarkRunOrder.interleaved(warmup = 1, repeats = 2)
        assertEquals(
            listOf(
                PlannedRun(EngineKind.FASTCONV, 0, warmup = true),
                PlannedRun(EngineKind.FFMPEG, 0, warmup = true),
                PlannedRun(EngineKind.FASTCONV, 0, warmup = false),
                PlannedRun(EngineKind.FFMPEG, 0, warmup = false),
                PlannedRun(EngineKind.FASTCONV, 1, warmup = false),
                PlannedRun(EngineKind.FFMPEG, 1, warmup = false),
            ),
            plan,
        )
    }

    @Test
    fun interleavedPlanWithoutWarmupIsPairsPerRepeat() {
        val plan = BenchmarkRunOrder.interleaved(warmup = 0, repeats = 3)
        assertEquals(6, plan.size)
        assertEquals(EngineKind.FASTCONV, plan[0].engine)
        assertEquals(EngineKind.FFMPEG, plan[1].engine)
        assertEquals(false, plan.any { it.warmup })
    }

    @Test
    fun interleavedPlanRejectsInvalidBounds() {
        val negativeWarmup = runCatching { BenchmarkRunOrder.interleaved(-1, 1) }
        val zeroRepeats = runCatching { BenchmarkRunOrder.interleaved(0, 0) }
        assertEquals(true, negativeWarmup.isFailure)
        assertEquals(true, zeroRepeats.isFailure)
    }

    @Test
    fun fastconvOnlyPlanDropsEveryFfmpegSlot() {
        val plan = BenchmarkRunOrder.fastconvOnly(warmup = 1, repeats = 2)
        assertEquals(
            listOf(
                PlannedRun(EngineKind.FASTCONV, 0, warmup = true),
                PlannedRun(EngineKind.FASTCONV, 0, warmup = false),
                PlannedRun(EngineKind.FASTCONV, 1, warmup = false),
            ),
            plan,
        )
        assertTrue(plan.none { it.engine == EngineKind.FFMPEG })
    }

    @Test
    fun describeMarksWarmupsExplicitly() {
        val text = BenchmarkRunOrder.describe(BenchmarkRunOrder.interleaved(warmup = 1, repeats = 1))
        assertEquals("warmup:fastconv, warmup:ffmpeg, fastconv, ffmpeg", text)
    }

    @Test
    fun formattingRoundTrips() {
        assertEquals("12.3 ms", formatMs(12.34))
        assertEquals("1.42x", formatSpeedup(1.42))
        assertEquals("n/a", formatSpeedup(null))
        assertEquals("512 B", formatBytes(512))
        assertEquals("1 KiB", formatBytes(1024))
        assertEquals("1.5 KiB", formatBytes(1536))
        assertEquals("n/a", formatBytes(null))
    }
}
