package com.fastconv.android

/**
 * Tracks resources created during a multi-step operation and releases them in
 * reverse creation order if the operation fails.
 *
 * Kept free of Android types so the rollback contract (release every tracked
 * item exactly once, newest first, original error preserved) is unit-tested on
 * the plain JVM.
 */
internal class RollbackGuard<T>(private val release: (T) -> Unit) {
    private val tracked = mutableListOf<T>()

    /** Registers [item] for rollback and returns it unchanged. */
    fun track(item: T): T {
        tracked += item
        return item
    }

    /** Number of items currently tracked. */
    val size: Int get() = tracked.size

    /**
     * Runs [block]; if it throws, every tracked item is released in reverse
     * order and the original error is rethrown. Release failures never mask the
     * original error: they are attached as suppressed exceptions instead.
     */
    fun <R> guarding(block: () -> R): R = try {
        block()
    } catch (error: Throwable) {
        tracked.asReversed().forEach { item ->
            try {
                release(item)
            } catch (cleanup: Throwable) {
                error.addSuppressed(cleanup)
            }
        }
        throw error
    }
}
