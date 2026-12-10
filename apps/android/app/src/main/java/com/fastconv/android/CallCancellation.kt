package com.fastconv.android

import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Cancellation handshake for native calls.
 *
 * A cancel that arrives just before a call registers (or while it is entering)
 * must not be lost: it is remembered and applied to the next call. Every call
 * gets its own [Token], so a cancel aimed at one call never leaks into a later
 * one. Kept free of Android and FFI types so the race is unit-tested on the JVM.
 */
internal class CallCancellation {

    /** One native call's cancellation flag; identity is the generation. */
    class Token internal constructor(val generation: Long) {
        private val cancelled = AtomicBoolean(false)

        val isCancelled: Boolean get() = cancelled.get()

        internal fun cancel() {
            cancelled.set(true)
        }
    }

    private val lock = Any()
    private var generation = 0L
    private var active: Token? = null
    private var pendingCancel = false

    /** Cancels the active call, or the next call when none is running. */
    fun cancel() {
        synchronized(lock) {
            val token = active
            if (token != null) {
                token.cancel()
            } else {
                pendingCancel = true
            }
        }
    }

    /**
     * Registers a new call. A cancel that arrived while no call was active is
     * applied here (never wiped), and completion of the calling coroutine also
     * cancels the token.
     */
    suspend fun begin(): Token {
        val token: Token
        synchronized(lock) {
            generation += 1
            token = Token(generation)
            if (pendingCancel) token.cancel()
            pendingCancel = false
            active = token
        }
        currentCoroutineContext()[Job]?.invokeOnCompletion { token.cancel() }
        return token
    }

    /** Unregisters [token]; later cancels no longer target it. */
    fun end(token: Token) {
        synchronized(lock) {
            if (active === token) active = null
        }
    }
}
