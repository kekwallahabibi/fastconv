package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionRequest
import com.fastconv.android.ConversionState
import kotlinx.coroutines.flow.StateFlow
import uniffi.fastconv_ffi.FfiMediaInfo

/**
 * Probes one SAF document. The Android implementation wraps
 * [com.fastconv.android.SafMediaBridge.probeMedia]; JVM tests use a scripted
 * fake, so the batch coordinator never needs an Android framework mock.
 */
fun interface MediaProber {
    suspend fun probe(uri: String, displayName: String?): FfiMediaInfo
}

/**
 * Starts and cancels conversions and exposes their lifecycle.
 *
 * Production binds this to [com.fastconv.android.ConversionForegroundService]
 * (process-wide state), tests to a [com.fastconv.android.ConversionCoordinator].
 */
/** Why [ConversionExecutionDriver.start] refused a request. */
enum class StartRejection {
    /** Another conversion owns the driver; retry once it finishes. */
    Busy,

    /** The service could not be started at all; this is an error, not a wait. */
    Failed,
}

interface ConversionExecutionDriver {
    val state: StateFlow<ConversionState>

    /** Dispatches [request]; false when another job still owns the driver. */
    fun start(request: ConversionRequest): Boolean

    /** Requests cooperative cancellation; false when nothing is active. */
    fun cancel(): Boolean

    /** Reason the last [start] returned false; null when accepted or unknown. */
    fun startRejection(): StartRejection? = null
}

/** The request a lifecycle state belongs to, or null for Idle. */
val ConversionState.request: ConversionRequest?
    get() = when (this) {
        ConversionState.Idle -> null
        is ConversionState.Staging -> request
        is ConversionState.Running -> request
        is ConversionState.Committing -> request
        is ConversionState.Completed -> request
        is ConversionState.Cancelled -> request
        is ConversionState.Failed -> request
    }

val ConversionState.isTerminal: Boolean
    get() = this is ConversionState.Completed ||
        this is ConversionState.Cancelled ||
        this is ConversionState.Failed

val ConversionState.isActive: Boolean
    get() = this is ConversionState.Staging ||
        this is ConversionState.Running ||
        this is ConversionState.Committing
