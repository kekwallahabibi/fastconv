package com.fastconv.android.ui.convert

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafMediaBridge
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
    val capabilities: FfiCompiledCapabilities,
    private val ownsScope: Boolean = false,
) : ViewModel() {

    private val filter = MutableStateFlow(ConvertFilter.ALL)

    val state: StateFlow<ConvertScreenState> = combine(
        store.state,
        filter,
        coordinator.batch,
        outputTarget,
        options,
    ) { queue, activeFilter, batch, target, currentOptions ->
        convertScreenState(queue, activeFilter, batch, target, currentOptions).copy(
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
        ): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    require(modelClass.isAssignableFrom(ConvertViewModel::class.java)) {
                        "Unknown ViewModel class: ${modelClass.name}"
                    }
                    val appContext = context.applicationContext
                    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
                    val bridge = SafMediaBridge(appContext, engine)
                    val prober = MediaProber { uri, displayName ->
                        bridge.probeMedia(MediaRef(uri, displayName))
                    }
                    val store = ConvertQueueStore()
                    val outputTarget = MutableStateFlow(defaultOutputTarget())
                    val options = MutableStateFlow(ConvertOptions())
                    val coordinator = ConvertBatchCoordinator(
                        scope = scope,
                        prober = prober,
                        driver = ForegroundServiceDriver(appContext),
                        store = store,
                        capabilities = { capabilities },
                        targetProvider = { outputTarget.value },
                        optionsProvider = { options.value },
                    )
                    return ConvertViewModel(
                        coordinator = coordinator,
                        store = store,
                        scope = scope,
                        outputTarget = outputTarget,
                        options = options,
                        capabilities = capabilities,
                        ownsScope = true,
                    ) as T
                }
            }
    }
}
