package com.fastconv.android.ui.benchmark

import kotlin.math.roundToLong

/**
 * Wall-time summary of one contender's measured repeats.
 *
 * Median is the headline number (robust against a single scheduling spike),
 * min/max show the spread; the desktop `xtask` bench prints the same shape.
 */
data class TimingStats(
    val runs: Int,
    val medianMs: Double,
    val minMs: Double,
    val maxMs: Double,
    val meanMs: Double,
) {
    companion object {
        /** Returns null for an empty sample set instead of a fake zero. */
        fun of(samplesMs: List<Double>): TimingStats? {
            if (samplesMs.isEmpty()) return null
            val sorted = samplesMs.sorted()
            val median = if (sorted.size % 2 == 1) {
                sorted[sorted.size / 2]
            } else {
                (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
            }
            return TimingStats(
                runs = sorted.size,
                medianMs = median,
                minMs = sorted.first(),
                maxMs = sorted.last(),
                meanMs = sorted.sum() / sorted.size,
            )
        }
    }
}

/**
 * Speedup of fastconv over ffmpeg (`ffmpeg median / fastconv median`, so > 1
 * means fastconv is faster). Null when either side has no usable samples.
 */
fun speedup(fastconv: TimingStats?, ffmpeg: TimingStats?): Double? {
    if (fastconv == null || ffmpeg == null) return null
    if (fastconv.medianMs <= 0.0) return null
    return ffmpeg.medianMs / fastconv.medianMs
}

/** One slot in the interleaved execution order. [repeatIndex] is 0-based within its phase. */
data class PlannedRun(
    val engine: EngineKind,
    val repeatIndex: Int,
    val warmup: Boolean,
)

/**
 * Interleaved execution order for one session.
 *
 * Both contenders run one slot at a time - fastconv, ffmpeg, fastconv, ffmpeg,
 * ... - instead of finishing one whole set before the other, so slow thermal
 * drift, background load and throttling over the session hit both engines
 * roughly equally. Warm-ups are interleaved too, so the thermal state at the
 * first measured run is symmetric. Pure on purpose: the order is unit-tested
 * on the host and the runner executes exactly this plan.
 */
object BenchmarkRunOrder {

    fun interleaved(warmup: Int, repeats: Int): List<PlannedRun> {
        require(warmup >= 0) { "warmup must not be negative, was $warmup" }
        require(repeats >= 1) { "repeats must be at least 1, was $repeats" }
        val plan = mutableListOf<PlannedRun>()
        for (index in 0 until warmup) {
            plan += PlannedRun(EngineKind.FASTCONV, index, warmup = true)
            plan += PlannedRun(EngineKind.FFMPEG, index, warmup = true)
        }
        for (index in 0 until repeats) {
            plan += PlannedRun(EngineKind.FASTCONV, index, warmup = false)
            plan += PlannedRun(EngineKind.FFMPEG, index, warmup = false)
        }
        return plan
    }

    /** fastconv-only plan: the same fastconv slots without any ffmpeg slot. */
    fun fastconvOnly(warmup: Int, repeats: Int): List<PlannedRun> =
        interleaved(warmup, repeats).filter { it.engine == EngineKind.FASTCONV }

    /** Human-readable order for the report, e.g. "fastconv, ffmpeg, fastconv, ffmpeg". */
    fun describe(plan: List<PlannedRun>): String =
        plan.joinToString(", ") { run ->
            val name = if (run.engine == EngineKind.FASTCONV) "fastconv" else "ffmpeg"
            if (run.warmup) "warmup:$name" else name
        }
}

/** "12.3 ms"; sub-millisecond values keep one significant decimal. */
fun formatMs(ms: Double): String = "${(ms * 10).roundToLong() / 10.0} ms"

/** "1.42x"; the report spells out the direction next to it. */
fun formatSpeedup(value: Double?): String =
    if (value == null) "n/a" else "${(value * 100).roundToLong() / 100.0}x"

/** "123 KiB" style size for the report table. */
fun formatBytes(bytes: Long?): String {
    if (bytes == null) return "n/a"
    if (bytes < 1024) return "$bytes B"
    val units = listOf("KiB", "MiB", "GiB")
    var value = bytes / 1024.0
    var unit = 0
    while (value >= 1024.0 && unit < units.size - 1) {
        value /= 1024.0
        unit += 1
    }
    val rounded = (value * 10).roundToLong() / 10.0
    val text = if (rounded % 1.0 == 0.0) rounded.toLong().toString() else rounded.toString()
    return "$text ${units[unit]}"
}
