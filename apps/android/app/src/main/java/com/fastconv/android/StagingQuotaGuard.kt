package com.fastconv.android

import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Enforces the staging byte budget while a native writer is still producing
 * output, not only at commit time.
 *
 * The native frame extractor and encoders poll the [ConversionObserver]'s
 * cancellation between frames, so flipping that check once the staging tree
 * grows past the budget stops the run at the next frame boundary. The walk is
 * throttled to one directory scan per [checkIntervalNanos] because the check
 * runs on the native worker threads, and the commit-time `stagedBytes()` check
 * stays as the final safeguard.
 */
internal class StagingQuotaGuard(
    private val root: File,
    private val maxStagedBytes: Long,
    private val checkIntervalNanos: Long = DEFAULT_CHECK_INTERVAL_NANOS,
    private val now: () -> Long = System::nanoTime,
) {
    private val lastCheck = AtomicLong(NEVER)
    @Volatile
    private var exceeded = false

    /** True once the staging tree has been observed above the budget. */
    val isExceeded: Boolean get() = exceeded

    /** True when the staging tree exceeds the budget; throttled between walks. */
    fun check(): Boolean {
        if (exceeded) return true
        val timestamp = now()
        val previous = lastCheck.get()
        if (previous != NEVER && timestamp - previous < checkIntervalNanos) return false
        if (!lastCheck.compareAndSet(previous, timestamp)) return false
        if (currentBytes() > maxStagedBytes) {
            exceeded = true
        }
        return exceeded
    }

    private fun currentBytes(): Long =
        runCatching { root.walkTopDown().filter { it.isFile }.sumOf { it.length() } }
            .getOrDefault(0L)

    companion object {
        const val DEFAULT_CHECK_INTERVAL_NANOS = 250_000_000L
        private const val NEVER = Long.MIN_VALUE
    }
}
