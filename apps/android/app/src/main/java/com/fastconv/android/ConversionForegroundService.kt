package com.fastconv.android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import com.fastconv.android.data.BreadcrumbCategory
import com.fastconv.android.data.BreadcrumbStore
import com.fastconv.android.data.ConversionBreadcrumbs
import com.fastconv.android.data.HistoryRecorder
import com.fastconv.android.data.HistoryRepository
import com.fastconv.android.data.historyPreferencesDataStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch

/**
 * Runs one conversion in the foreground with a live progress notification and
 * a Cancel action. The [ConversionCoordinator] owns the job lifecycle; this
 * service only renders it and keeps the process alive.
 */
class ConversionForegroundService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private lateinit var engine: NativeFastconvEngine
    private lateinit var coordinator: ConversionCoordinator
    private lateinit var breadcrumbs: BreadcrumbStore

    /**
     * Settings of the latest start intent. The coordinator and the bridge read
     * them through lambdas because they are created once in [onCreate] while
     * the values arrive with every [ACTION_START].
     */
    @Volatile
    private var executionSettings: ConversionExecutionSettings? = null

    /** Serializes conversion starts with terminal cleanup (see [stopForTerminal]). */
    private val lifecycleLock = Any()
    private var foregroundStartId = 0

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        engine = NativeFastconvEngine(applicationContext)
        val bridge = SafMediaBridge(
            context = applicationContext,
            engine = engine,
            collisionStrategy = { requireNotNull(executionSettings).collisionStrategy },
        )
        // History is recorded here, not in the Activity: the service outlives
        // its ViewModel, so a finished conversion still leaves one entry even
        // when the user navigates away mid-run.
        breadcrumbs = BreadcrumbStore.get(applicationContext)
        val historyRecorder = HistoryRecorder(
            repository = HistoryRepository(applicationContext.historyPreferencesDataStore),
            scope = serviceScope,
            breadcrumbs = breadcrumbs,
        )
        coordinator = ConversionCoordinator(
            executor = bridge,
            budget = { requireNotNull(executionSettings).budget },
            scope = serviceScope,
            initialState = runtimeState,
            onCompleted = { request, outcome -> historyRecorder.record(request, outcome) },
            // Terminal breadcrumbs hang off the publication itself, not the
            // StateFlow collector: the flow conflates and a fast next start
            // could otherwise replace a terminal value before it is read.
            onTerminal = ::recordTerminalBreadcrumb,
        )
        // A previous foreground session may have left a terminal state behind;
        // the coordinator clears it (never an active job) so the collector does
        // not stop the new service instantly.
        coordinator.resetIfTerminal()
        serviceScope.launch {
            coordinator.state.collect { state ->
                when (state) {
                    is ConversionState.Completed,
                    is ConversionState.Cancelled,
                    is ConversionState.Failed -> stopForTerminal(state)
                    is ConversionState.Idle -> Unit
                    else -> updateNotification(state)
                }
            }
        }
    }

    /**
     * Records the terminal conversion summary for the crash report. Completed
     * conversions are breadcrumbed by the history recorder; failures and
     * cancels have no history entry, so they are recorded here
     * (kind/format/error class only, never names or paths).
     */
    private fun recordTerminalBreadcrumb(state: ConversionState) {
        when (state) {
            is ConversionState.Cancelled -> breadcrumbs.record(
                BreadcrumbCategory.CONVERSION,
                "conversion_cancelled",
                ConversionBreadcrumbs.cancelledDetail(state.request),
            )
            is ConversionState.Failed -> breadcrumbs.record(
                BreadcrumbCategory.CONVERSION,
                "conversion_failed",
                ConversionBreadcrumbs.failedDetail(state.request, state.failure),
            )
            else -> Unit
        }
    }

    /**
     * Removes the foreground notification and stops the service only when the
     * terminal state still belongs to the current start. A newer conversion
     * accepted after this event must keep its notification and its scope.
     */
    private fun stopForTerminal(state: ConversionState) {
        synchronized(lifecycleLock) {
            if (coordinator.state.value !== state) return
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf(foregroundStartId)
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent == null) {
            releaseStartAdmission()
            rejectStart(startId)
            return START_NOT_STICKY
        }
        when (intent.action) {
            ACTION_START -> {
                try {
                    val request = ConversionRequestIntentCodec.read(intent)
                    if (request == null) {
                        rejectStart(startId)
                        return START_NOT_STICKY
                    }
                    // Settings are part of the start contract: a replayed intent
                    // without them must not silently run with a guessed budget or
                    // naming rule.
                    val settings = ConversionSettingsIntentCodec.read(intent)
                    if (settings == null) {
                        // The request decoded, so a batch waiting on it must still
                        // see a terminal state.
                        rejectStart(
                            startId,
                            ConversionState.Failed(
                                request,
                                FastconvFailure.Pipeline(
                                    "Conversion service rejected request: missing settings",
                                ),
                            ),
                        )
                        return START_NOT_STICKY
                    }
                    handleStart(request, settings, startId)
                } finally {
                    // The intent has been processed (accepted or rejected):
                    // from now on the runtime state decides admission.
                    releaseStartAdmission()
                }
            }
            ACTION_CANCEL -> {
                // The cancel owns the latest start id: once the active job
                // reaches a terminal state the service may stop with it.
                synchronized(lifecycleLock) {
                    foregroundStartId = startId
                }
                if (!coordinator.cancel()) {
                    stopSelf(startId)
                }
            }
            else -> rejectStart(startId)
        }
        return START_NOT_STICKY
    }

    /**
     * Rejects a start command that cannot run a job.
     *
     * While another job is active it only records the newest start id: that
     * job owns the foreground notification and its state must never be
     * clobbered by a terminal state for the rejected request. Otherwise it
     * satisfies the `startForegroundService()` contract (startForeground is
     * mandatory before stopping), publishes [failed] if supplied, and stops.
     */
    private fun rejectStart(startId: Int, failed: ConversionState? = null) {
        synchronized(lifecycleLock) {
            foregroundStartId = startId
            if (isActive(coordinator.state.value)) return
            startForegroundWithType(buildNotification(failed ?: ConversionState.Idle))
            if (failed != null) {
                runtimeState.value = failed
                recordTerminalBreadcrumb(failed)
            }
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf(startId)
        }
    }

    private fun handleStart(request: ConversionRequest, settings: ConversionExecutionSettings, startId: Int) {
        synchronized(lifecycleLock) {
            foregroundStartId = startId
            // A second start while a job is active must not replace the live
            // notification; the running job owns the foreground. The rejected
            // duplicate still owns the latest id, so terminal cleanup can stop
            // the service afterwards.
            if (isActive(coordinator.state.value)) return
            // Assign only after the active-job guard: a rejected duplicate
            // start must not retarget the running job's budget or collision
            // strategy at commit time.
            executionSettings = settings
            startForegroundWithType(buildNotification(ConversionState.Staging(request)))
            val accepted = coordinator.submit(request)
            if (accepted) {
                breadcrumbs.record(
                    BreadcrumbCategory.CONVERSION,
                    "conversion_started",
                    ConversionBreadcrumbs.startedDetail(request),
                )
            }
            if (!accepted) {
                // Another job won the submit race and owns the foreground
                // notification: restore its state instead of tearing it down.
                // Only stop when nothing active owns the foreground.
                if (isActive(coordinator.state.value)) {
                    updateNotification(coordinator.state.value)
                } else {
                    // Publish a terminal state for this request first: a batch
                    // coroutine waiting on it must never hang when the service
                    // refuses the job and stops.
                    runtimeState.value = ConversionState.Failed(
                        request,
                        FastconvFailure.Pipeline("Conversion service could not accept request"),
                    ).also(::recordTerminalBreadcrumb)
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf(startId)
                }
            }
        }
    }

    /**
     * Android 15+ enforces a time limit on `dataSync` foreground services and
     * calls this when the grace period ends. Stop promptly and let the
     * coordinator's cancellation reach the native observer; never wait for the
     * conversion to finish.
     */
    override fun onTimeout(startId: Int, fgsType: Int) {
        coordinator.cancel()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf(startId)
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        // Cancelling the scope cancels the active job; the coordinator turns
        // that cancellation into ConversionState.Cancelled itself.
        serviceScope.cancel()
        super.onDestroy()
    }

    private fun startForegroundWithType(notification: Notification) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.conversion_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.conversion_channel_description)
            setShowBadge(false)
        }
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    private fun updateNotification(state: ConversionState) {
        getSystemService(NotificationManager::class.java)
            .notify(NOTIFICATION_ID, buildNotification(state))
    }

    private fun buildNotification(state: ConversionState): Notification {
        val progress = (state as? ConversionState.Running)?.progress
        val percent = progress?.fraction?.let { (it * 100).toInt() }
        val text = when (state) {
            is ConversionState.Running ->
                if (percent != null) "$percent%" else getString(R.string.conversion_notification_preparing)
            is ConversionState.Committing -> getString(R.string.conversion_notification_committing)
            else -> getString(R.string.conversion_notification_preparing)
        }
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_fastconv)
            .setContentTitle(getString(R.string.conversion_notification_title))
            .setContentText(text)
            .setContentIntent(contentIntent())
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, percent ?: 0, percent == null)
            .addAction(
                R.drawable.ic_stat_fastconv,
                getString(R.string.cancel),
                cancelIntent(),
            )
            .build()
    }

    private fun contentIntent(): PendingIntent {
        val intent = Intent(this, MainActivity::class.java)
        return PendingIntent.getActivity(
            this,
            CONTENT_REQUEST_CODE,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    private fun cancelIntent(): PendingIntent {
        val intent = Intent(this, ConversionForegroundService::class.java).setAction(ACTION_CANCEL)
        return PendingIntent.getService(
            this,
            CANCEL_REQUEST_CODE,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    private fun isActive(state: ConversionState): Boolean = when (state) {
        is ConversionState.Staging,
        is ConversionState.Running,
        is ConversionState.Committing -> true
        else -> false
    }

    companion object {
        const val ACTION_START = "com.fastconv.android.action.START"
        const val ACTION_CANCEL = "com.fastconv.android.action.CANCEL"

        private const val CHANNEL_ID = "conversion"
        private const val NOTIFICATION_ID = 1
        private const val CONTENT_REQUEST_CODE = 10
        private const val CANCEL_REQUEST_CODE = 11

        private val runtimeState = MutableStateFlow<ConversionState>(ConversionState.Idle)

        /**
         * Reserves the execution slot for an in-flight start intent. The UI
         * driver admits a request here before [start] returns true, and
         * [onStartCommand] releases it once the intent has been processed, so
         * two rapid Start taps cannot both be reported as accepted.
         */
        private val startAdmission = AtomicBoolean(false)

        /** Shared with the UI; one flow for the whole process. */
        val state: StateFlow<ConversionState> = runtimeState.asStateFlow()

        /** Reserves the slot for a start intent; false while one is pending. */
        fun tryAdmitStart(): Boolean = startAdmission.compareAndSet(false, true)

        /** Releases the slot when the start intent was not (or no longer) queued. */
        fun releaseStartAdmission() {
            startAdmission.set(false)
        }

        /** Starts a conversion in the foreground service. */
        fun start(context: Context, request: ConversionRequest, settings: ConversionExecutionSettings) {
            val intent = ConversionSettingsIntentCodec.write(
                ConversionRequestIntentCodec.write(
                    Intent(context, ConversionForegroundService::class.java)
                        .setAction(ACTION_START),
                    request,
                ),
                settings,
            )
            context.startForegroundService(intent)
        }

        /** Requests cancellation of the running conversion. */
        fun cancel(context: Context) {
            context.startService(
                Intent(context, ConversionForegroundService::class.java).setAction(ACTION_CANCEL),
            )
        }
    }
}
