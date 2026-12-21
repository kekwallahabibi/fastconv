package com.fastconv.android.ui.stack

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.ConversionMediaExecutor
import com.fastconv.android.ConversionRequest
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafMediaBridge
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.HistoryRecorder
import com.fastconv.android.data.HistoryRepository
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.ConversionState
import com.fastconv.android.data.StackDraft
import com.fastconv.android.data.StackItemDraft
import com.fastconv.android.data.WorkspaceDraftStore
import com.fastconv.android.data.workspaceDraftDataStore
import com.fastconv.android.data.decodeFxDraft
import com.fastconv.android.data.encodeFxDraft
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.common.toWorkspaceRunState
import com.fastconv.android.ui.convert.ConversionExecutionDriver
import com.fastconv.android.ui.convert.StartRejection
import com.fastconv.android.ui.convert.isActive
import com.fastconv.android.ui.convert.request
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.FxDraft
import com.fastconv.android.ui.sheets.OptionsDraft
import java.io.IOException
import java.util.Locale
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
 * Stack workspace state holder: an ordered image list plus the encoding
 * options. Reordering is bounds-checked and identity-preserving, so the list
 * always keeps its exact multiset of items.
 */
class StackViewModel(
    executor: ConversionMediaExecutor,
    budget: () -> FfiResourceBudget,
    val capabilities: FfiCompiledCapabilities,
    private val scope: CoroutineScope,
    private val ownsScope: Boolean = false,
    outputSettings: StateFlow<OutputSettings> = MutableStateFlow(OutputSettings()),
    defaultTarget: (OutputSettings, String?) -> MediaRef? = { _, _ -> null },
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
    private val items = MutableStateFlow<List<StackItem>>(emptyList())
    private val target = MutableStateFlow<MediaRef?>(null)
    private val defaultFormatValue = defaultFormat()
    private val options = MutableStateFlow(
        StackOptions(
            format = defaultFormatValue,
            vcodec = OptionsDraft.stackDefaultCodec(defaultFormatValue, capabilities),
        ),
    )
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
     * A user-picked target always wins; until then the automatic target keeps
     * following both the save-location settings and the output format (a video
     * container must not resolve to the Images collection). The previous
     * `if (target.value == null)` froze on the first StateFlow seed emission
     * and silently ignored the persisted folder that arrived later.
     */
    private val pickedTarget = MutableStateFlow(false)

    /**
     * Any options edit made before the persisted draft arrives. The restore
     * must not overwrite it: the user acted first, so their choice wins over
     * stale process-death state (the same rule as the target above).
     */
    private var optionsEditedByUser = false

    /** A local Start/reset changed dismissal; a delayed draft must not undo it. */
    private var dismissalEditedByUser = false

    /** A local list edit wins over a delayed draft restore. */
    private var itemsEditedByUser = false

    private val conversionState: StateFlow<ConversionState> = driver?.state ?: coordinator.state

    // Declared before `init` so eager coroutines on Dispatchers.Main.immediate
    // never observe an uninitialized `state` reference when draft restore completes.
    val state: StateFlow<StackScreenState> = combine(
        items,
        target,
        options,
        conversionState,
        runDismissed,
    ) { currentItems, currentTarget, currentOptions, conversion, dismissed ->
        StackScreenState(
            items = currentItems,
            options = currentOptions,
            target = currentTarget,
            run = visibleRunState(conversion, dismissed),
            issues = currentOptions.validationIssues(
                capabilities = capabilities,
                hasSources = currentItems.isNotEmpty(),
                hasTarget = currentTarget != null,
            ),
        )
    }.stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = StackScreenState(options = options.value),
    )

    init {
        scope.launch {
            combine(outputSettings, options) { settings, opts -> settings to opts.format }
                .collect { (settings, format) ->
                    if (!pickedTarget.value) {
                        target.value = defaultTarget(settings, format)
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
                var last: StackDraft? = null
                // The target origin is not part of the rendered state, so
                // combine it separately: picking the target Settings already
                // resolved changes no screen state but must still persist.
                combine(state, pickedTarget) { snapshot, picked ->
                    snapshot.toDraft(runDismissed.value, picked)
                }.collect { draft ->
                    if (draft != last) {
                        try {
                            draftStore.saveStackDraft(draft)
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

    /**
     * Selectable outputs with no dead ends: video containers that have at
     * least one compatible compiled encoder, followed by animation outputs.
     */
    val outputFormats: List<String>
        get() = OptionsDraft.stackSelectableContainers(capabilities)

    /** Compiled codecs valid for the currently selected format. */
    val codecs: List<String> get() = codecsFor(options.value.format)

    /** Compiled codecs strictly valid for [format] (never e.g. MJPEG in MP4). */
    fun codecsFor(format: String?): List<String> =
        OptionsDraft.compiledVideoCodecsFor(format, capabilities)

    private fun visibleRunState(conversion: ConversionState, dismissed: Boolean): WorkspaceRunState {
        // The foreground service state is process-wide: another workspace's
        // run (Convert/Frames) must not render as this workspace's card.
        if (
            driver != null &&
            conversion !is ConversionState.Idle &&
            conversion.request !is ConversionRequest.StackImages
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

    private fun StackScreenState.toDraft(dismissed: Boolean, picked: Boolean): StackDraft {
        val loop = options.loop
        return StackDraft(
            items = items.map { StackItemDraft(it.uri, it.displayName) },
            targetUri = target?.uri,
            targetName = target?.displayName,
            format = options.format,
            vcodec = options.vcodec,
            fps = options.fps,
            loop = when (loop) {
                StackLoopMode.Infinite -> "infinite"
                StackLoopMode.Once -> "once"
                is StackLoopMode.Custom -> "custom:${loop.count}"
            },
            quality = options.quality,
            backendName = options.backend.backendName,
            fx = options.fx.encodeFxDraft(),
            dismissed = dismissed,
            targetPicked = picked,
        )
    }

    private suspend fun restoreDraft(store: WorkspaceDraftStore) {
        val draft = store.stackDraft.first() ?: return
        if (draft.items.isNotEmpty() && items.value.isEmpty() && !itemsEditedByUser) {
            items.value = draft.items.map { StackItem(it.uri, it.displayName) }
        }
        if (draft.targetUri != null && !pickedTarget.value) {
            // Only an explicitly picked target becomes a manual override; an
            // automatically resolved one follows Settings and the format again.
            pickedTarget.value = draft.targetPicked
            if (draft.targetPicked) {
                target.value = MediaRef(draft.targetUri, draft.targetName)
            }
        }
        val format = draft.format
            ?.takeIf { saved -> outputFormats.any { it.equals(saved, true) } }
            ?: defaultFormat()
        val animation = OptionsDraft.isAnimationContainer(format, capabilities)
        val codec = if (animation) {
            null
        } else {
            draft.vcodec
                ?.takeIf { saved -> codecsFor(format).any { it.equals(saved, true) } }
                ?: OptionsDraft.stackDefaultCodec(format, capabilities)
        }
        if (!optionsEditedByUser) {
            options.value = StackOptions(
                format = format,
                vcodec = codec,
                fps = draft.fps.takeIf { it.isFinite() && it > 0.0 } ?: 30.0,
                loop = when {
                    draft.loop == "once" -> StackLoopMode.Once
                    draft.loop.startsWith("custom:") ->
                        draft.loop.removePrefix("custom:").toUShortOrNull()
                            ?.takeIf { it > 0.toUShort() }
                            ?.let(StackLoopMode::Custom) ?: StackLoopMode.Infinite
                    else -> StackLoopMode.Infinite
                },
                quality = draft.quality.coerceIn(1u, 100u),
                // Animation encoders are CPU-only and their backend section is
                // hidden: a restored MediaCodec choice could never be cleared.
                backend = if (animation) {
                    EncodeBackend.Cpu
                } else {
                    EncodeBackend.all.firstOrNull {
                        it.backendName.equals(draft.backendName, true)
                    } ?: EncodeBackend.Cpu
                },
                fx = draft.fx.decodeFxDraft(),
            )
        }
        if (!dismissalEditedByUser) runDismissed.value = draft.dismissed
    }

    /** Runs picker work in the ViewModel scope so rotation cannot drop it. */
    fun runRetained(block: suspend () -> Unit) {
        scope.launch { block() }
    }

    /** Appends images in order, skipping duplicates of already listed ones. */
    fun add(itemsToAdd: List<StackItem>): List<StackItem> {
        if (state.value.run.isRunning) return emptyList()
        val seen = items.value.map { it.uri }.toMutableList()
        val accepted = itemsToAdd.filter { candidate ->
            if (candidate.uri.isBlank() || seen.contains(candidate.uri)) {
                false
            } else {
                seen += candidate.uri
                true
            }
        }
        if (accepted.isNotEmpty()) {
            items.update { it + accepted }
            itemsEditedByUser = true
        }
        return accepted
    }

    /** Moves the item at [index] one slot earlier; boundary indices are refused. */
    fun moveUp(index: Int): Boolean = move(from = index, to = index - 1)

    /** Moves the item at [index] one slot later; boundary indices are refused. */
    fun moveDown(index: Int): Boolean = move(from = index, to = index + 1)

    private fun move(from: Int, to: Int): Boolean {
        if (state.value.run.isRunning) return false
        val current = items.value
        if (from !in current.indices || to !in current.indices) return false
        val reordered = current.toMutableList()
        val moved = reordered.removeAt(from)
        reordered.add(to, moved)
        items.value = reordered
        itemsEditedByUser = true
        return true
    }

    fun sortAscending() {
        if (state.value.run.isRunning) return
        items.update { it.sortedWith(itemOrder(true)) }
        itemsEditedByUser = true
    }

    fun sortDescending() {
        if (state.value.run.isRunning) return
        items.update { it.sortedWith(itemOrder(false)) }
        itemsEditedByUser = true
    }

    fun reverse() {
        if (state.value.run.isRunning) return
        items.update { it.reversed() }
        itemsEditedByUser = true
    }

    fun remove(id: String): Boolean {
        if (state.value.run.isRunning) return false
        val current = items.value
        if (current.none { it.id == id }) return false
        items.value = current.filterNot { it.id == id }
        itemsEditedByUser = true
        return true
    }

    fun clear() {
        if (state.value.run.isRunning) return
        items.value = emptyList()
        itemsEditedByUser = true
    }

    fun setTarget(uri: String) {
        if (state.value.run.isRunning) return
        pickedTarget.value = true
        target.value = MediaRef(uri)
    }

    /** Only selectable formats (compatible compiled encoder) are accepted. */
    fun setFormat(format: String?): Boolean {
        if (state.value.run.isRunning) return false
        if (format != null && outputFormats.none { it.equals(format, ignoreCase = true) }) {
            return false
        }
        optionsEditedByUser = true
        options.update { current ->
            var next = current.copy(format = format)
            when {
                // Animation targets ignore the codec (and are CPU-only): a
                // stale hidden choice must not block Start, and the backend
                // section is hidden so it can never be cleared there either.
                next.isAnimation(capabilities) ->
                    next = next.copy(vcodec = null, backend = EncodeBackend.Cpu)
                // A video container has no animation loop; keeping a stale
                // custom loop would be silently dropped at request time.
                format != null &&
                    capabilities.videoContainers.any { it.equals(format, ignoreCase = true) } &&
                    next.loop != StackLoopMode.Infinite ->
                    next = next.copy(loop = StackLoopMode.Infinite)
                else -> Unit
            }
            // A codec the new container cannot carry (or that this build does
            // not compile) is replaced by the first compatible one instead of
            // leaving a dead-end validation error the user cannot clear.
            if (!next.isAnimation(capabilities)) {
                val compatible = codecsFor(format)
                val kept = next.vcodec?.takeIf { codec ->
                    compatible.any { it.equals(codec, true) }
                }
                next = next.copy(vcodec = kept ?: compatible.firstOrNull())
            }
            next
        }
        return true
    }

    fun setCodec(codec: String?): Boolean {
        if (state.value.run.isRunning) return false
        if (codec != null && codecs.none { it.equals(codec, ignoreCase = true) }) return false
        optionsEditedByUser = true
        options.update { it.copy(vcodec = codec) }
        return true
    }

    fun setFps(fps: Double) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(fps = fps) }
    }

    fun setLoop(loop: StackLoopMode) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(loop = loop) }
    }

    fun setQuality(quality: UByte) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(quality = quality.coerceIn(1u, 100u)) }
    }

    fun setBackend(backend: EncodeBackend) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(backend = backend) }
    }

    fun updateFx(transform: (FxDraft) -> FxDraft) {
        if (state.value.run.isRunning) return
        optionsEditedByUser = true
        options.update { it.copy(fx = transform(it.fx)) }
    }

    /** Submits the stack when the current configuration is valid. */
    fun start(): Boolean {
        val request = buildRequest(state.value) ?: return false
        runDismissed.value = false
        dismissalEditedByUser = true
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
        dismissalEditedByUser = true
        startBlocked.value = false
        startFailed.value = false
        coordinator.resetIfTerminal()
    }

    /** Builds the native request for [snapshot], or null when it cannot run. */
    fun buildRequest(snapshot: StackScreenState): ConversionRequest? {
        if (!snapshot.canStart) return null
        val output = snapshot.target ?: return null
        val format = snapshot.options.format ?: return null
        val extension = format.trim().lowercase(Locale.ROOT).removePrefix(".")
        // A SAF tree target exposes no file name; without a clean display name
        // the tree id (which may contain dots) is mistaken for the extension.
        val target = output.copy(displayName = output.displayName ?: "stack.$extension")
        return ConversionRequest.StackImages(
            sources = snapshot.items.map { MediaRef(uri = it.uri, displayName = it.displayName) },
            target = target,
            fps = snapshot.options.fps,
            format = format,
            // Animation containers are image encoders: a stray video codec
            // would be rejected by the native planner. Video targets send the
            // same effective codec validation checked.
            vcodec = snapshot.options.effectiveVideoCodec(capabilities),
            quality = snapshot.options.quality,
            loopCount = snapshot.options.effectiveLoopCount(capabilities),
            // Animation encoders are CPU image encoders; video targets send
            // the backend the user picked.
            backendName = if (snapshot.options.isAnimation(capabilities)) {
                EncodeBackend.Cpu.backendName
            } else {
                snapshot.options.backend.backendName
            },
            spatialFilter = snapshot.options.fx.toSpatialFilter(),
        )
    }

    private fun itemOrder(ascending: Boolean): Comparator<StackItem> {
        val byName = compareBy(String.CASE_INSENSITIVE_ORDER) { item: StackItem ->
            item.displayName ?: item.uri
        }
        return if (ascending) byName else byName.reversed()
    }

    private fun defaultFormat(): String? = OptionsDraft.stackDefaultFormat(capabilities)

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
                require(modelClass.isAssignableFrom(StackViewModel::class.java)) {
                    "Unknown ViewModel class: ${modelClass.name}"
                }
                val appContext = context.applicationContext
                val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
                return StackViewModel(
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
                    defaultTarget = { settings, format ->
                        com.fastconv.android.ui.common.OutputTargets.resolveForOutput(
                            format = format,
                            displayName = "stack.${format ?: "out"}",
                            settings = settings,
                        )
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
