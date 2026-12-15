package com.fastconv.android.ui.convert

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.ConversionExecutionSettings
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafMediaBridge
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.ConvertDraft
import com.fastconv.android.data.ConvertJobDraft
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.data.WorkspaceDraftStore
import com.fastconv.android.data.workspaceDraftDataStore
import com.fastconv.android.ui.common.OutputTargets
import com.fastconv.android.ui.sheets.OptionsDraft
import java.io.IOException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.first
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
    private val draftStore: WorkspaceDraftStore? = null,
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

    private val restoredGate = CompletableDeferred<Unit>()

    init {
        if (draftStore != null) {
            scope.launch {
                try {
                    restoreDraft(draftStore)
                    restoredGate.complete(Unit)
                } catch (failure: IOException) {
                    // The stored draft could not be read: keep automatic saving
                    // disabled instead of overwriting it with initial state.
                }
            }
            scope.launch {
                restoredGate.await()
                var last: ConvertDraft? = null
                state.collect { snapshot ->
                    val draft = snapshot.toDraft()
                    if (draft != last) {
                        try {
                            draftStore.saveConvertDraft(draft)
                            // Advance only after a successful write so a failed
                            // draft is retried on the next state change.
                            last = draft
                        } catch (failure: IOException) {
                            // Draft persistence is best-effort; the run itself
                            // is unaffected and cancellation still propagates.
                        }
                    }
                }
            }
        } else {
            restoredGate.complete(Unit)
        }
    }

    private fun ConvertScreenState.toDraft(): ConvertDraft = ConvertDraft(
        // Completed conversions must not come back as queued work after a
        // restart; unfinished jobs stay in the draft for recovery.
        jobs = jobs.filter { it.status != JobStatus.COMPLETED }.map { job ->
            ConvertJobDraft(
                id = job.id,
                uri = job.uri,
                displayName = job.displayName,
                targetFormat = job.targetFormat,
                sourceSizeBytes = job.sourceSizeBytes,
            )
        },
        outputTargetUri = outputTarget?.uri,
        outputTargetName = outputTarget?.displayName,
        optionsEncoded = options.encodeForDraft(),
    )

    private suspend fun restoreDraft(store: WorkspaceDraftStore) {
        val draft = store.convertDraft.first() ?: return
        if (draft.outputTargetUri != null && outputTarget.value == null) {
            outputTarget.value = MediaRef(draft.outputTargetUri, draft.outputTargetName)
        }
        val restoredOptions = decodeConvertOptions(draft.optionsEncoded)
        if (options.value == ConvertOptions()) {
            options.value = restoredOptions
        }
        if (draft.jobs.isNotEmpty()) {
            coordinator.restoreJobs(draft.jobs)
        }
    }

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
        if (state.value.canCancel) return
        coordinator.setTarget(id, format)
        clearInapplicableImageLossless()
    }

    fun setTargetForAll(format: String) {
        if (state.value.canCancel) return
        coordinator.setTargetForAll(format)
        clearInapplicableImageLossless()
    }

    /**
     * Clears a persisted image `lossless` flag once every queued image target
     * forbids lossless (e.g. switching from JXL to AVIF), preventing a hidden
     * validation dead-end in the options sheet.
     */
    private fun clearInapplicableImageLossless() {
        if (!options.value.lossless) return
        val imageTargets = store.current.jobs
            .filter { it.kind == MediaKind.IMAGE }
            .mapNotNull { it.targetFormat }
            .toSet()
        if (imageTargets.isNotEmpty() && !OptionsDraft.imageShowsLossless(imageTargets)) {
            options.update { it.copy(lossless = false) }
        }
    }

    fun setOutputTarget(uri: String) {
        if (state.value.canCancel) return
        outputTarget.value = MediaRef(uri)
    }

    fun updateOptions(transform: (ConvertOptions) -> ConvertOptions) {
        if (state.value.canCancel) return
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
        ): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    require(modelClass.isAssignableFrom(ConvertViewModel::class.java)) {
                        "Unknown ViewModel class: ${modelClass.name}"
                    }
                    val appContext = context.applicationContext
                    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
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
                        // History is recorded by ConversionForegroundService,
                        // which outlives this ViewModel; recording here too
                        // would duplicate every foreground completion.
                        onCompleted = { _, _, _ -> },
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
                        draftStore = WorkspaceDraftStore(appContext.workspaceDraftDataStore),
                    ) as T
                }
            }
    }
}
