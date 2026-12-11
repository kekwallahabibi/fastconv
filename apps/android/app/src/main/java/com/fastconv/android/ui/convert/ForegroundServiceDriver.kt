package com.fastconv.android.ui.convert

import android.content.Context
import android.os.Build
import android.provider.MediaStore
import com.fastconv.android.ConversionForegroundService
import com.fastconv.android.ConversionExecutionSettings
import com.fastconv.android.ConversionRequest
import com.fastconv.android.ConversionState
import com.fastconv.android.MediaRef
import kotlinx.coroutines.flow.StateFlow

/**
 * Binds the pure batch coordinator to the foreground service that actually
 * runs conversions. [ConversionForegroundService.state] is process-wide, so
 * the coordinator can correlate every dispatched request with its lifecycle.
 */
class ForegroundServiceDriver(
    private val context: Context,
    private val settingsProvider: () -> ConversionExecutionSettings,
) : ConversionExecutionDriver {

    override val state: StateFlow<ConversionState>
        get() = ConversionForegroundService.state

    override fun start(request: ConversionRequest): Boolean {
        // A busy service would ignore this request while the coordinator waited
        // forever for a terminal state it can never receive: refuse up front.
        val current = ConversionForegroundService.state.value
        if (current.isActive) return false
        return try {
            ConversionForegroundService.start(context, request, settingsProvider())
            true
        } catch (_: IllegalStateException) {
            // Background-start restrictions (e.g. Android 12+ start
            // restrictions) or a lost foreground slot: the batch records the
            // job as failed instead of crashing the coordinator.
            false
        }
    }

    override fun cancel(): Boolean {
        // Never gate this on the current state: ACTION_START may still be
        // queued ahead of ACTION_CANCEL in Android's onStartCommand FIFO, so a
        // cancel arriving in the start window must reach the service.
        return try {
            ConversionForegroundService.cancel(context)
            true
        } catch (_: IllegalStateException) {
            false
        }
    }
}

/**
 * Default output for API 29+: the public Downloads collection, written
 * through MediaStore with an atomic pending row. Older releases have no
 * scoped MediaStore write, so the user must pick a SAF tree first.
 */
fun defaultOutputTarget(): MediaRef? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
    MediaRef(MediaStore.Downloads.EXTERNAL_CONTENT_URI.toString())
} else {
    null
}
