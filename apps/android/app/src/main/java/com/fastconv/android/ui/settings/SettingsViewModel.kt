package com.fastconv.android.ui.settings

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import com.fastconv.android.data.AppPreferences
import com.fastconv.android.data.BreadcrumbCategory
import com.fastconv.android.data.BreadcrumbStore
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.CrashReportFormatter
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.DeviceBuildInfo
import com.fastconv.android.data.HistoricalExitSource
import com.fastconv.android.data.LastExitInfo
import com.fastconv.android.data.MemoryBudget
import com.fastconv.android.data.MemoryPreset
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.data.SaveLocationMode
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemePreferences
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.data.androidDeviceInfo
import com.fastconv.android.data.appPreferencesDataStore
import com.fastconv.android.data.themePreferencesDataStore
import java.io.IOException
import java.util.Locale
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiResourceBudget

/** Result of probing the native engine for the Hardware & Codecs card. */
sealed interface HardwareInspectorState {
    /** Not probed yet (the card is collapsed or just opened). */
    data object Idle : HardwareInspectorState

    data object Loading : HardwareInspectorState

    data class Ready(
        val hardware: FfiHardwareInfo,
        val capabilities: FfiCompiledCapabilities,
    ) : HardwareInspectorState

    data class Failed(val message: String) : HardwareInspectorState
}

/**
 * Probes hardware information and compiled capabilities off the main thread.
 *
 * Both FFI calls touch `/proc` and device files on Android, so they run on
 * [dispatcher]; the injectable dispatcher keeps the state machine testable on
 * the JVM.
 */
class HardwareInspector(
    private val engine: FastconvEngine,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    suspend fun inspect(): HardwareInspectorState = withContext(dispatcher) {
        try {
            HardwareInspectorState.Ready(
                hardware = engine.probeHardware(),
                capabilities = engine.compiledCapabilities(),
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: FastconvFailure) {
            HardwareInspectorState.Failed(failure.userMessage)
        } catch (error: Exception) {
            // A provider/driver bug must not take the settings screen down:
            // surface it as a retryable error state instead.
            HardwareInspectorState.Failed(FastconvFailure.userMessageOf(error))
        }
    }
}

/**
 * One-shot user-facing events of the Settings screen, rendered as snackbars.
 *
 * The ViewModel emits intents, not localized text: the Compose layer owns the
 * string resources.
 */
enum class SettingsMessage { WriteFailed }

/** Everything the Settings screen renders from one snapshot. */
data class SettingsUiState(
    /** False until the first persisted snapshot arrived. */
    val loaded: Boolean = false,
    val theme: ThemeSettings = ThemeSettings(),
    val output: OutputSettings = OutputSettings(),
    /** Card preview of the budget the current preset resolves to. */
    val budgetPreview: FfiResourceBudget? = null,
    val hardware: HardwareInspectorState = HardwareInspectorState.Idle,
    /** Previous process exit, loaded once off the main thread; null = none recorded. */
    val lastExit: LastExitInfo? = null,
    /** Breadcrumbs currently held by the crash-report store. */
    val breadcrumbCount: Int = 0,
    /**
     * True once the previous-exit, device-info and breadcrumb reads finished.
     * The export buttons stay disabled until then so a slow binder read is
     * never reported as "none recorded".
     */
    val diagnosticsReady: Boolean = false,
)

/**
 * Settings state holder.
 *
 * One [StateFlow] combines the theme preferences, the output/performance
 * preferences, the resolved budget preview and the lazily probed hardware
 * snapshot, so the screen renders a single source of truth. Writes go straight
 * to the DataStore-backed preference classes.
 */
class SettingsViewModel(
    private val themePreferences: ThemePreferences,
    private val appPreferences: AppPreferences,
    private val engine: FastconvEngine,
    private val hardwareInspector: HardwareInspector,
    private val scope: CoroutineScope,
    private val ownsScope: Boolean = false,
    /** Dispatcher for the budget preview; tests inject their scheduler. */
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    /** Crash-report breadcrumb store; null in tests that do not exercise it. */
    private val breadcrumbs: BreadcrumbStore? = null,
    /** Blocking previous-exit reader, always invoked on [ioDispatcher]. */
    private val lastExitReader: HistoricalExitSource = HistoricalExitSource { null },
    /** Blocking device/build facts, always resolved on [ioDispatcher] once. */
    private val deviceInfoProvider: () -> DeviceBuildInfo = { DeviceBuildInfo.unknown() },
    private val clock: () -> Long = System::currentTimeMillis,
) : ViewModel() {

    private val hardwareRefreshes = MutableStateFlow<Int?>(null)
    // A channel buffers an undelivered failure until the screen collects it
    // again, while still delivering each message exactly once (no replay).
    private val _messages = Channel<SettingsMessage>(capacity = Channel.BUFFERED)

    /** One-shot snackbar events; consumed once, never replayed. */
    val messages: Flow<SettingsMessage> = _messages.receiveAsFlow()

    /**
     * Hardware is probed lazily: collapsing the card never pays for it, and a
     * retry increments [hardwareRefreshes] to run the probe again.
     */
    @OptIn(ExperimentalCoroutinesApi::class)
    private val hardwareState: Flow<HardwareInspectorState> = hardwareRefreshes.flatMapLatest { generation ->
        if (generation == null) {
            flowOf<HardwareInspectorState>(HardwareInspectorState.Idle)
        } else {
            flow<HardwareInspectorState> {
                emit(HardwareInspectorState.Loading)
                emit(hardwareInspector.inspect())
            }
        }
    }

    private val budgetPreview: Flow<FfiResourceBudget> = appPreferences.settings
        .map { settings -> MemoryBudget.resolve(settings.memoryPreset, engine) }
        .flowOn(ioDispatcher)

    /** Plain settings snapshot for wiring converters and the theme. */
    val outputSettings: StateFlow<OutputSettings> = appPreferences.settings.stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = OutputSettings(),
    )

    private val lastExitState = MutableStateFlow<LastExitInfo?>(null)
    private val deviceInfoState = MutableStateFlow(DeviceBuildInfo.unknown())
    private val diagnosticsReadyState = MutableStateFlow(false)
    private val breadcrumbCountFlow: Flow<Int> = breadcrumbs?.count ?: flowOf(0)

    private val baseState: Flow<SettingsUiState> = combine(
        themePreferences.settings,
        appPreferences.settings,
        hardwareState,
        budgetPreview,
    ) { theme, output, hardware, budget ->
        SettingsUiState(
            loaded = true,
            theme = theme,
            output = output,
            budgetPreview = budget,
            hardware = hardware,
        )
    }

    val uiState: StateFlow<SettingsUiState> = combine(
        baseState,
        lastExitState,
        breadcrumbCountFlow,
        diagnosticsReadyState,
    ) { base, lastExit, breadcrumbCount, diagnosticsReady ->
        base.copy(
            lastExit = lastExit,
            breadcrumbCount = breadcrumbCount,
            diagnosticsReady = diagnosticsReady,
        )
    }.stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = SettingsUiState(),
    )

    init {
        // Previous-exit detection and the persisted breadcrumb load are
        // binder/disk work: resolve them once on IO, never on the main
        // thread, and record what the platform reported as evidence.
        scope.launch {
            val loaded = withContext(ioDispatcher) {
                try {
                    breadcrumbs?.load()
                } catch (cancellation: CancellationException) {
                    throw cancellation
                } catch (_: Exception) {
                    // An unreadable log must not block Settings; the store
                    // counts the failure for the next export.
                }
                val exit = try {
                    lastExitReader.readLastExit()
                } catch (cancellation: CancellationException) {
                    throw cancellation
                } catch (_: Exception) {
                    null
                }
                val device = try {
                    deviceInfoProvider()
                } catch (cancellation: CancellationException) {
                    throw cancellation
                } catch (_: Exception) {
                    DeviceBuildInfo.unknown()
                }
                exit to device
            }
            deviceInfoState.value = loaded.second
            val exit = loaded.first
            lastExitState.value = exit
            if (exit != null) {
                breadcrumbs?.record(
                    BreadcrumbCategory.APP,
                    if (exit.isAbnormal) "previous_exit_abnormal" else "previous_exit",
                    "reason=${exit.kind.name.lowercase(Locale.ROOT)}" +
                        " code=${exit.reasonCode} pid=${exit.pid} importance=${exit.importance}",
                )
            }
            // Both reads finished (successfully or not): the export may now
            // report their results instead of a not-yet-loaded default.
            diagnosticsReadyState.value = true
        }
    }

    /**
     * Builds the plain-text crash report from the in-memory snapshot. Cheap
     * and bounded (the ring caps at [BreadcrumbStore.DEFAULT_CAPACITY]), so
     * the UI may call it from a click handler; the export itself is recorded
     * as a breadcrumb after the snapshot is taken.
     */
    fun crashReport(): String {
        val report = CrashReportFormatter.format(
            breadcrumbs = breadcrumbs?.snapshot().orEmpty(),
            lastExit = lastExitState.value,
            device = deviceInfoState.value,
            generatedAtEpochMs = clock(),
            persistFailureCount = breadcrumbs?.persistFailureCount ?: 0L,
        )
        breadcrumbs?.record(
            BreadcrumbCategory.DIAGNOSTICS,
            "crash_report_exported",
            "breadcrumbs=${breadcrumbs?.snapshot()?.size ?: 0}",
        )
        return report
    }

    /** Budget the current preset resolves to right now, read at conversion time. */
    fun currentBudget(): FfiResourceBudget =
        MemoryBudget.resolve(outputSettings.value.memoryPreset, engine)

    fun currentCollisionStrategy(): CollisionStrategy = outputSettings.value.collisionStrategy

    fun setThemeMode(mode: ThemeMode) = persist("theme_mode_changed", "mode=${mode.name.lowercase(Locale.ROOT)}") {
        themePreferences.setThemeMode(mode)
    }

    fun setDarkPreference(preference: DarkThemePreference) =
        persist("dark_preference_changed", "preference=${preference.name.lowercase(Locale.ROOT)}") {
            themePreferences.setDarkThemePreference(preference)
        }

    fun setSaveLocationMode(mode: SaveLocationMode) =
        persist("save_location_changed", "mode=${mode.storageKey}") { appPreferences.setSaveLocationMode(mode) }

    fun setCustomFolder(uri: String, name: String?) =
        // The folder URI/name never reach the breadcrumb: only that a folder
        // was picked. The report stays free of user paths.
        persist("custom_folder_changed", "folder_picked=true") { appPreferences.setCustomFolder(uri, name) }

    fun resetCustomFolder() =
        persist("custom_folder_changed", "folder_picked=false") { appPreferences.clearCustomFolder() }

    fun setCollisionStrategy(strategy: CollisionStrategy) =
        persist("collision_strategy_changed", "strategy=${strategy.storageKey}") {
            appPreferences.setCollisionStrategy(strategy)
        }

    fun setKeepScreenAwake(enabled: Boolean) =
        persist("keep_screen_awake_changed", "enabled=$enabled") { appPreferences.setKeepScreenAwake(enabled) }

    fun setMemoryPreset(preset: MemoryPreset) =
        persist("memory_preset_changed", "preset=${preset.storageKey}") { appPreferences.setMemoryPreset(preset) }

    /**
     * Runs one preference write without letting a storage I/O failure crash
     * the process (the scope has no exception handler). The in-memory flow
     * keeps its previous value, which is the honest state after a failed write.
     * A successful write leaves a path-free breadcrumb summary.
     */
    private fun persist(event: String, detail: String, block: suspend () -> Unit) {
        scope.launch {
            try {
                block()
                breadcrumbs?.record(BreadcrumbCategory.SETTINGS, event, detail)
            } catch (cancellation: CancellationException) {
                throw cancellation
            } catch (_: IOException) {
                // The write failed: the setting stays at its last persisted
                // value, and the user is told instead of being misled.
                _messages.trySend(SettingsMessage.WriteFailed)
            }
        }
    }

    /** Re-runs the hardware probe after a failure or a device change. */
    fun refreshHardware() {
        hardwareRefreshes.update { current -> (current ?: 0) + 1 }
    }

    override fun onCleared() {
        if (ownsScope) scope.cancel()
    }

    companion object {
        fun factory(context: Context, engine: FastconvEngine): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    require(modelClass.isAssignableFrom(SettingsViewModel::class.java)) {
                        "Unknown ViewModel class: ${modelClass.name}"
                    }
                    val appContext = context.applicationContext
                    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
                    return SettingsViewModel(
                        themePreferences = ThemePreferences(appContext.themePreferencesDataStore),
                        appPreferences = AppPreferences(appContext.appPreferencesDataStore),
                        engine = engine,
                        hardwareInspector = HardwareInspector(engine),
                        scope = scope,
                        ownsScope = true,
                        breadcrumbs = BreadcrumbStore.get(appContext),
                        lastExitReader = com.fastconv.android.data.AndroidHistoricalExitReader(appContext),
                        deviceInfoProvider = { androidDeviceInfo(appContext) },
                    ) as T
                }
            }
    }
}
