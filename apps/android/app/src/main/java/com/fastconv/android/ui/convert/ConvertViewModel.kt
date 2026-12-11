package com.fastconv.android.ui.convert

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.ConversionExecutionSettings
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafMediaBridge
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.HistoryRecorder
import com.fastconv.android.data.HistoryRepository
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.ui.common.OutputTargets
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Thin Android lifecycle adapter around [ConvertBatchCoordinator].
 *
 * All queue, probe and batch logic lives in the pure coordinator/store; this
 * class only owns UI-only state (active filter, encoder options, output target)
 * and folds everything into one [ConvertScreenState] flow.
 */
class ConvertViewModel(
    private val coordinator: ConvertBatchCoordinator,
    private val store: ConvertQueueStore,
    private val scope: CoroutineScope,
    private val outputTarget: MutableStateFlow<MediaRef?>,
    private val options: MutableStateFlow<ConvertOptions>,
    private val outputSettings: StateFlow<OutputSettings>,
    /** Short label of the automatic target, or null when none resolves. */
    private val automaticOutputLabel: (OutputSettings) -> String?,
    val capabilities: FfiCompiledCapabilities,
    private val ownsScope: Boolean = false,
) : ViewModel() {

    private val filter = MutableStateFlow(ConvertFilter.ALL)

    val state: StateFlow<ConvertScreenState> = combine(
        combine(store.state, filter, coordinator.batch) { queue, activeFilter, batch ->
            Triple(queue, activeFilter, batch)
        },
        combine(outputTarget, options, outputSettings) { target, currentOptions, settings ->
            Triple(target, currentOptions, settings)
        },
    ) { (queue, activeFilter, batch), (target, currentOptions, settings) ->
        convertScreenState(queue, activeFilter, batch, target, currentOptions).copy(
            automaticOutputLabel = if (target == null) automaticOutputLabel(settings) else null,
            hasAudioExtractionWarning = TargetFormatResolver.shouldWarnAudioExtraction(
                jobs = queue.jobs,
                pendingFormat = null,
                capabilities = capabilities,
            ),
        )
    }.stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = convertScreenState(
            queue = store.current,
            filter = filter.value,
            batch = coordinator.batch.value,
            outputTarget = outputTarget.value,
            options = options.value,
        ).copy(
            automaticOutputLabel = if (outputTarget.value == null) {
                automaticOutputLabel(outputSettings.value)
            } else {
                null
            },
            hasAudioExtractionWarning = TargetFormatResolver.shouldWarnAudioExtraction(
                jobs = store.current.jobs,
                pendingFormat = null,
                capabilities = capabilities,
            ),
        ),
    )

    fun setFilter(value: ConvertFilter) {
        filter.value = value
    }

    fun addIntake(items: List<IntakeMedia>) {
        coordinator.enqueueMedia(items)
    }

    fun remove(id: String) {
        coordinator.remove(id)
    }

    /** Puts a failed or cancelled job back into the queue. */
    fun requeue(id: String) {
        coordinator.requeue(id)
    }

    fun setTarget(id: String, format: String?) {
        coordinator.setTarget(id, format)
    }

    fun setTargetForAll(format: String) {
        coordinator.setTargetForAll(format)
    }

    fun setOutputTarget(uri: String) {
        outputTarget.value = MediaRef(uri)
    }

    fun updateOptions(transform: (ConvertOptions) -> ConvertOptions) {
        options.update(transform)
    }

    /**
     * Runs accepted picker results in the ViewModel scope: a rotation disposes
     * the composition scope, and ActivityResultRegistry does not replay a
     * delivered result.
     */
    fun runRetained(block: suspend () -> Unit) {
        scope.launch { block() }
    }

    /** Primary dock action: start a batch, or cancel the running one. */
    fun startOrCancel() {
        if (state.value.canCancel) {
            coordinator.cancelBatch()
        } else {
            coordinator.startBatch()
        }
    }

    override fun onCleared() {
        if (ownsScope) scope.cancel()
    }

    companion object {
        fun factory(
            context: Context,
            engine: FastconvEngine,
            capabilities: FfiCompiledCapabilities,
            outputSettings: StateFlow<OutputSettings>,
            budgetProvider: () -> FfiResourceBudget,
            collisionStrategyProvider: () -> CollisionStrategy,
            historyRepository: HistoryRepository? = null,
        ): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    require(modelClass.isAssignableFrom(ConvertViewModel::class.java)) {
                        "Unknown ViewModel class: ${modelClass.name}"
                    }
                    val appContext = context.applicationContext
                    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
                    val historyRecorder = historyRepository?.let { repository ->
                        HistoryRecorder(repository, scope)
                    }
                    val bridge = SafMediaBridge(
                        context = appContext,
                        engine = engine,
                        collisionStrategy = collisionStrategyProvider,
                    )
                    val prober = MediaProber { uri, displayName ->
                        bridge.probeMedia(MediaRef(uri, displayName))
                    }
                    val store = ConvertQueueStore()
                    val outputTarget = MutableStateFlow<MediaRef?>(null)
                    val options = MutableStateFlow(ConvertOptions())
                    val coordinator = ConvertBatchCoordinator(
                        scope = scope,
                        prober = prober,
                        driver = ForegroundServiceDriver(appContext) {
                            ConversionExecutionSettings(
                                budget = budgetProvider(),
                                collisionStrategy = collisionStrategyProvider(),
                            )
                        },
                        store = store,
                        capabilities = { capabilities },
                        targetProvider = { job ->
                            outputTarget.value ?: OutputTargets.resolveForOutput(
                                format = job.targetFormat,
                                displayName = job.displayName,
                                settings = outputSettings.value,
                            )
                        },
                        optionsProvider = { options.value },
                        onCompleted = { job, request, outcome ->
                            historyRecorder?.record(
                                request = request,
                                outcome = outcome,
                                sourceFormat = job.sourceFormat,
                            )
                        },
                    )
                    return ConvertViewModel(
                        coordinator = coordinator,
                        store = store,
                        scope = scope,
                        outputTarget = outputTarget,
                        options = options,
                        outputSettings = outputSettings,
                        automaticOutputLabel = { settings ->
                            if (OutputTargets.isAvailable(settings)) {
                                OutputTargets.label(settings)
                            } else {
                                null
                            }
                        },
                        capabilities = capabilities,
                        ownsScope = true,
                    ) as T
                }
            }
    }
}
