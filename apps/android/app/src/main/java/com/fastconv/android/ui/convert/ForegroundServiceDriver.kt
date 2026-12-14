package com.fastconv.android.ui.convert

import android.content.Context
import com.fastconv.android.ConversionForegroundService
import com.fastconv.android.ConversionExecutionSettings
import com.fastconv.android.ConversionRequest
import com.fastconv.android.ConversionState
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

    private var rejection: StartRejection? = null

    override fun start(request: ConversionRequest): Boolean {
        rejection = null
        // A busy service would ignore this request while the coordinator waited
        // forever for a terminal state it can never receive: refuse up front.
        val current = ConversionForegroundService.state.value
        if (current.isActive) {
            rejection = StartRejection.Busy
            return false
        }
        // The service state only turns active after onStartCommand runs, so two
        // rapid taps could both pass the check above. Reserve the slot first and
        // let the service release it once the intent is processed.
        if (!ConversionForegroundService.tryAdmitStart()) {
            rejection = StartRejection.Busy
            return false
        }
        return try {
            ConversionForegroundService.start(context, request, settingsProvider())
            true
        } catch (_: IllegalStateException) {
            // Background-start restrictions (e.g. Android 12+ start
            // restrictions) or a lost foreground slot: the batch records the
            // job as failed instead of crashing the coordinator.
            ConversionForegroundService.releaseStartAdmission()
            rejection = StartRejection.Failed
            false
        }
    }

    override fun startRejection(): StartRejection? = rejection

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
