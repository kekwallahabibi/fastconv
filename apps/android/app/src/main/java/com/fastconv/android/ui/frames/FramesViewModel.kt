package com.fastconv.android.ui.frames

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.ConversionMediaExecutor
import com.fastconv.android.ConversionRequest
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafMediaBridge
import com.fastconv.android.ConversionState
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.FramesDraft
import com.fastconv.android.data.HistoryRecorder
import com.fastconv.android.data.HistoryRepository
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.data.WorkspaceDraftStore
import com.fastconv.android.data.decodeFxDraft
import com.fastconv.android.data.encodeFxDraft
import com.fastconv.android.data.workspaceDraftDataStore
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.common.toWorkspaceRunState
import com.fastconv.android.ui.convert.ConversionExecutionDriver
import com.fastconv.android.ui.convert.StartRejection
import com.fastconv.android.ui.convert.isActive
import com.fastconv.android.ui.convert.request
import java.io.IOException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Frames workspace state holder.
 *
 * Owns only the extraction configuration; [com.fastconv.android.ConversionCoordinator]
 * runs the request through the same SAF bridge and lifecycle as the Convert
 * queue. It is deliberately free of Compose types so JVM tests can drive it
 * with a fake executor.
 */
class FramesViewModel(
    executor: ConversionMediaExecutor,
    budget: () -> FfiResourceBudget,
    val capabilities: FfiCompiledCapabilities,
    private val scope: CoroutineScope,
    private val ownsScope: Boolean = false,
    outputSettings: StateFlow<OutputSettings> = MutableStateFlow(OutputSettings()),
    defaultOutputDirectory: (OutputSettings) -> MediaRef? = { null },
    historyRecorder: HistoryRecorder? = null,
    private val driver: ConversionExecutionDriver? = null,
    private val draftStore: WorkspaceDraftStore? = null,
) : ViewModel() {

    private val coordinator = com.fastconv.android.ConversionCoordinator(
        executor = executor,
        budget = budget,
        scope = scope,
        onCompleted = { request, outcome -> historyRecorder?.record(request, outcome) },
    )
    private val source = MutableStateFlow<MediaRef?>(null)
    private val outputDirectory = MutableStateFlow<MediaRef?>(null)
    private val options = MutableStateFlow(FramesOptions(format = defaultFormat()))
    private val runDismissed = MutableStateFlow(false)
    private val restoredGate = CompletableDeferred<Unit>()

    /**
     * True when the last Start tap lost the foreground service to another
     * workspace's conversion. Surfaced in the UI instead of silently dropping
     * the tap; cleared as soon as that other run finishes.
     */
    private val startBlocked = MutableStateFlow(false)
    val startBlockedState: StateFlow<Boolean> = startBlocked

    /** True when the start failed for a reason other than a busy service. */
    private val startFailed = MutableStateFlow(false)
    val startFailedState: StateFlow<Boolean> = startFailed

    /**
     * A user-picked folder always wins over the automatic default. A flow, not
     * a plain flag: picking the folder Settings already resolved leaves
     * [outputDirectory] equal, and only this emission lets the draft persist
     * the new manual origin.
     */
    private val pickedDirectory = MutableStateFlow(false)

    /**
     * Any options edit made before the persisted draft arrives. The restore
     * must not overwrite it: the user acted first, so their choice wins over
     * stale process-death state (the same rule as source/target above).
     */
    private var optionsEditedByUser = false

    private val conversionState: StateFlow<ConversionState> = driver?.state ?: coordinator.state

    // Declared before `init` so eager coroutines on Dispatchers.Main.immediate
    // never observe an uninitialized `state` reference when draft restore completes.
    val state: StateFlow<FramesScreenState> = combine(
        source,
        outputDirectory,
        options,
        conversionState,
        runDismissed,
    ) { currentSource, currentOutput, currentOptions, conversion, dismissed ->
        FramesScreenState(
            source = currentSource,
            outputDirectory = currentOutput,
            options = currentOptions,
            run = visibleRunState(conversion, dismissed),
        )
    }.stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = FramesScreenState(options = options.value),
    )

    init {
        // Follow the default save location until the user picks a folder.
        // Always recompute while auto: the StateFlow seed emission used to
        // freeze the first value and hide the persisted folder arriving later.
        scope.launch {
            outputSettings.collect { settings ->
                if (!pickedDirectory.value) {
                    outputDirectory.value = defaultOutputDirectory(settings)
                }
            }
        }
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
                var last: FramesDraft? = null
                // The origin is not part of the rendered state, so combine it
                // separately: picking the folder Settings already resolved
                // changes no screen state but must still persist.
                combine(state, pickedDirectory) { snapshot, picked -> snapshot.toDraft(picked) }
                    .collect { draft ->
                        if (draft != last) {
                            try {
                                draftStore.saveFramesDraft(draft)
                                // Advance only after a successful write so a
                                // failed draft is retried on the next change.
                                last = draft
                            } catch (failure: IOException) {
                                // Draft persistence is best-effort; the run
                                // itself is unaffected and cancellation still
                                // propagates.
                            }
                        }
                    }
            }
        } else {
            restoredGate.complete(Unit)
        }
        // The blocked-start notice only makes sense while the competing run is
        // still active: clear it once the service goes idle or terminal. The
        // sawActive guard keeps an already-idle driver from clearing it before
        // the competing run is even observed.
        scope.launch {
            var sawActive = false
            conversionState.collect { conversion ->
                if (conversion.isActive) sawActive = true
                if (sawActive && !conversion.isActive) startBlocked.value = false
            }
        }
    }

    /** Image outputs this build can write, in capability order. */
    val imageFormats: List<String> get() = capabilities.imageOutputs

    private fun visibleRunState(conversion: ConversionState, dismissed: Boolean): WorkspaceRunState {
        if (
            driver != null &&
            conversion !is ConversionState.Idle &&
            conversion.request !is ConversionRequest.ExtractFrames
        ) {
            return WorkspaceRunState.Idle
        }
        val mapped = conversion.toWorkspaceRunState()
        return if (dismissed && mapped !is WorkspaceRunState.Running) {
            WorkspaceRunState.Idle
        } else {
            mapped
        }
    }

    private fun FramesScreenState.toDraft(picked: Boolean): FramesDraft = FramesDraft(
        sourceUri = source?.uri,
        sourceName = source?.displayName,
        outputUri = outputDirectory?.uri,
        outputName = outputDirectory?.displayName,
        format = options.format,
        quality = options.quality.toInt(),
        cadence = when (val cadence = options.cadence) {
            FrameCadence.All -> "all"
            is FrameCadence.EveryN -> "every:${cadence.count}"
            is FrameCadence.TargetFps -> "fps:${cadence.fps}"
        },
        startFrame = options.startFrame,
        endFrame = options.endFrame,
        fx = options.fx.encodeFxDraft(),
        outputPicked = picked,
    )

    private suspend fun restoreDraft(store: WorkspaceDraftStore) {
        val draft = store.framesDraft.first() ?: return
        if (draft.sourceUri != null && source.value == null) {
            source.value = MediaRef(draft.sourceUri, draft.sourceName)
        }
        if (draft.outputUri != null && !pickedDirectory.value) {
            // Only an explicitly picked folder becomes a manual override;
            // an automatically resolved one is recomputed from Settings.
            pickedDirectory.value = draft.outputPicked
            if (draft.outputPicked) {
                outputDirectory.value = MediaRef(draft.outputUri, draft.outputName)
            }
        }
        val cadence = when {
            draft.cadence.startsWith("every:") ->
                draft.cadence.removePrefix("every:").toUIntOrNull()
                    ?.takeIf { it > 0u }?.let(FrameCadence::EveryN)
            draft.cadence.startsWith("fps:") ->
                draft.cadence.removePrefix("fps:").toDoubleOrNull()
                    ?.takeIf { it.isFinite() && it > 0.0 }?.let(FrameCadence::TargetFps)
            else -> null
        } ?: FrameCadence.All
        if (!optionsEditedByUser) {
            options.value = FramesOptions(
                format = draft.format
                    ?.takeIf { saved -> imageFormats.any { it.equals(saved, true) } }
                    ?: defaultFormat(),
                quality = draft.quality.coerceIn(1, 100).toUByte(),
                cadence = cadence,
                startFrame = draft.startFrame,
                endFrame = draft.endFrame,
                fx = draft.fx.decodeFxDraft(),
            )
        }
    }

    /** Runs picker work in the ViewModel scope so rotation cannot drop it. */
    fun runRetained(block: suspend () -> Unit) {
        scope.launch { block() }
    }

    fun setSource(uri: String, displayName: String? = null) {
        if (state.value.run.isRunning) return
        source.value = MediaRef(uri = uri, displayName = displayName)
    }

    fun setOutputDirectory(uri: String) {
        if (state.value.run.isRunning) return
        pickedDirectory.value = true
        outputDirectory.value = MediaRef(uri)
    }

    /** Only formats compiled into this build are accepted. */
    fun setFormat(format: String?): Boolean {
        if (state.value.run.isRunning) return false
        if (format != null && imageFormats.none { it.equals(format, ignoreCase = true) }) {
            return false
        }
        optionsEditedByUser = true
        options.update { it.copy(format = format) }
        return true
    }

    fun setQuality(quality: UByte) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(quality = quality.coerceIn(1u, 100u)) }
    }

    fun setCadence(cadence: FrameCadence) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(cadence = cadence) }
    }

    fun setStartFrame(start: ULong) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(startFrame = start) }
    }

    fun setEndFrame(end: ULong?) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(endFrame = end) }
    }

    fun updateFx(transform: (com.fastconv.android.ui.sheets.FxDraft) -> com.fastconv.android.ui.sheets.FxDraft) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(fx = transform(it.fx)) }
    }

    /** Submits the extraction when the current configuration is valid. */
    fun start(): Boolean {
        val request = buildRequest(state.value) ?: return false
        runDismissed.value = false
        val started = if (driver != null) driver.start(request) else coordinator.submit(request)
        // A refused start is either "someone else is running" (wait) or a
        // real failure to start the service (show an error, not a busy hint).
        val failed = !started && driver?.startRejection() == StartRejection.Failed
        startBlocked.value = !started && !failed
        startFailed.value = failed
        return started
    }

    fun cancel(): Boolean {
        startBlocked.value = false
        startFailed.value = false
        return if (driver != null) driver.cancel() else coordinator.cancel()
    }

    /** Clears a terminal result so the card disappears before the next run. */
    fun resetRun() {
        runDismissed.value = true
        startBlocked.value = false
        startFailed.value = false
        coordinator.resetIfTerminal()
    }

    /** Builds the native request for [snapshot], or null when it cannot run. */
    fun buildRequest(snapshot: FramesScreenState): ConversionRequest? {
        if (!snapshot.canStart) return null
        val sourceRef = snapshot.source ?: return null
        val target = snapshot.outputDirectory ?: return null
        val current = snapshot.options
        val format = current.format ?: return null
        val cadence = current.cadence
        return ConversionRequest.ExtractFrames(
            source = sourceRef,
            target = target,
            format = format,
            quality = current.effectiveQuality,
            every = (cadence as? FrameCadence.EveryN)?.count,
            fps = (cadence as? FrameCadence.TargetFps)?.fps,
            start = current.startFrame,
            end = current.endFrame,
            spatialFilter = current.fx.toSpatialFilter(),
        )
    }

    private fun defaultFormat(): String? = capabilities.imageOutputs.firstOrNull()

    override fun onCleared() {
        if (ownsScope) scope.cancel()
    }

    companion object {
        fun factory(
            context: Context,
            engine: FastconvEngine,
            capabilities: FfiCompiledCapabilities,
            outputSettings: StateFlow<OutputSettings> = MutableStateFlow(OutputSettings()),
            budgetProvider: () -> FfiResourceBudget = { engine.deviceResourceBudget() },
            collisionStrategyProvider: () -> CollisionStrategy = { CollisionStrategy.AUTO_NUMBER },
            historyRepository: HistoryRepository? = null,
        ): ViewModelProvider.Factory = object : ViewModelProvider.Factory {
            @Suppress("UNCHECKED_CAST")
            override fun <T : ViewModel> create(modelClass: Class<T>): T {
                require(modelClass.isAssignableFrom(FramesViewModel::class.java)) {
                    "Unknown ViewModel class: ${modelClass.name}"
                }
                val appContext = context.applicationContext
                val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
                return FramesViewModel(
                    executor = SafMediaBridge(
                        context = appContext,
                        engine = engine,
                        collisionStrategy = collisionStrategyProvider,
                    ),
                    budget = budgetProvider,
                    capabilities = capabilities,
                    scope = scope,
                    ownsScope = true,
                    outputSettings = outputSettings,
                    // Frame extraction writes a directory: only a persisted
                    // custom folder can be its default target.
                    defaultOutputDirectory = { settings ->
                        settings.customFolderUri
                            ?.takeIf {
                                settings.effectiveSaveLocation ==
                                    com.fastconv.android.data.SaveLocationMode.CUSTOM_FOLDER
                            }
                            ?.let { uri -> MediaRef(uri) }
                    },
                    historyRecorder = historyRepository?.let { repository ->
                        HistoryRecorder(
                            repository,
                            scope,
                            com.fastconv.android.data.BreadcrumbStore.get(appContext),
                        )
                    },
                    driver = com.fastconv.android.ui.convert.ForegroundServiceDriver(appContext) {
                        com.fastconv.android.ConversionExecutionSettings(
                            budget = budgetProvider(),
                            collisionStrategy = collisionStrategyProvider(),
                        )
                    },
                    draftStore = WorkspaceDraftStore(appContext.workspaceDraftDataStore),
                ) as T
            }
        }
    }
}
