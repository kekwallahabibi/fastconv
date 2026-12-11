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
import com.fastconv.android.ui.common.toWorkspaceRunState
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.FxDraft
import com.fastconv.android.ui.sheets.OptionsDraft
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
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
) : ViewModel() {

    private val coordinator = com.fastconv.android.ConversionCoordinator(
        executor = executor,
        budget = budget,
        scope = scope,
        onCompleted = { request, outcome -> historyRecorder?.record(request, outcome) },
    )
    private val items = MutableStateFlow<List<StackItem>>(emptyList())
    private val target = MutableStateFlow<MediaRef?>(null)
    private val options = MutableStateFlow(StackOptions(format = defaultFormat()))

    /**
     * A user-picked target always wins; until then the automatic target keeps
     * following both the save-location settings and the output format (a video
     * container must not resolve to the Images collection). The previous
     * `if (target.value == null)` froze on the first StateFlow seed emission
     * and silently ignored the persisted folder that arrived later.
     */
    private var userPickedTarget = false

    init {
        scope.launch {
            combine(outputSettings, options) { settings, opts -> settings to opts.format }
                .collect { (settings, format) ->
                    if (!userPickedTarget) {
                        target.value = defaultTarget(settings, format)
                    }
                }
        }
    }

    val state: StateFlow<StackScreenState> = combine(
        items,
        target,
        options,
        coordinator.state,
    ) { currentItems, currentTarget, currentOptions, conversion ->
        StackScreenState(
            items = currentItems,
            options = currentOptions,
            target = currentTarget,
            run = conversion.toWorkspaceRunState(),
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

    /** Video containers followed by animation-only outputs, deduplicated. */
    val outputFormats: List<String>
        get() = (capabilities.videoContainers + capabilities.animatedOutputs).distinct()

    val codecs: List<String> get() = OptionsDraft.selectableVideoCodecs(capabilities)

    /** Appends images in order, skipping duplicates of already listed ones. */
    fun add(itemsToAdd: List<StackItem>): List<StackItem> {
        val seen = items.value.map { it.uri }.toMutableList()
        val accepted = itemsToAdd.filter { candidate ->
            if (candidate.uri.isBlank() || seen.contains(candidate.uri)) {
                false
            } else {
                seen += candidate.uri
                true
            }
        }
        if (accepted.isNotEmpty()) items.update { it + accepted }
        return accepted
    }

    /** Moves the item at [index] one slot earlier; boundary indices are refused. */
    fun moveUp(index: Int): Boolean = move(from = index, to = index - 1)

    /** Moves the item at [index] one slot later; boundary indices are refused. */
    fun moveDown(index: Int): Boolean = move(from = index, to = index + 1)

    private fun move(from: Int, to: Int): Boolean {
        val current = items.value
        if (from !in current.indices || to !in current.indices) return false
        val reordered = current.toMutableList()
        val moved = reordered.removeAt(from)
        reordered.add(to, moved)
        items.value = reordered
        return true
    }

    fun sortAscending() {
        items.update { it.sortedWith(itemOrder(true)) }
    }

    fun sortDescending() {
        items.update { it.sortedWith(itemOrder(false)) }
    }

    fun reverse() {
        items.update { it.reversed() }
    }

    fun remove(id: String): Boolean {
        val current = items.value
        if (current.none { it.id == id }) return false
        items.value = current.filterNot { it.id == id }
        return true
    }

    fun clear() {
        items.value = emptyList()
    }

    fun setTarget(uri: String) {
        userPickedTarget = true
        target.value = MediaRef(uri)
    }

    /** Only formats compiled into this build are accepted. */
    fun setFormat(format: String?): Boolean {
        if (format != null && outputFormats.none { it.equals(format, ignoreCase = true) }) {
            return false
        }
        options.update { current ->
            val next = current.copy(format = format)
            when {
                // Animation targets ignore the codec (and are CPU-only): a
                // stale hidden choice must not block Start.
                next.isAnimation(capabilities) -> next.copy(vcodec = null)
                // A video container has no animation loop; keeping a stale
                // custom loop would be silently dropped at request time.
                format != null &&
                    capabilities.videoContainers.any { it.equals(format, ignoreCase = true) } &&
                    next.loop != StackLoopMode.Infinite -> next.copy(loop = StackLoopMode.Infinite)
                else -> next
            }
        }
        return true
    }

    fun setCodec(codec: String?): Boolean {
        if (codec != null && codecs.none { it.equals(codec, ignoreCase = true) }) return false
        options.update { it.copy(vcodec = codec) }
        return true
    }

    fun setFps(fps: Double) {
        options.update { it.copy(fps = fps) }
    }

    fun setLoop(loop: StackLoopMode) {
        options.update { it.copy(loop = loop) }
    }

    fun setQuality(quality: UByte) {
        options.update { it.copy(quality = quality.coerceIn(1u, 100u)) }
    }

    fun setBackend(backend: EncodeBackend) {
        options.update { it.copy(backend = backend) }
    }

    fun updateFx(transform: (FxDraft) -> FxDraft) {
        options.update { it.copy(fx = transform(it.fx)) }
    }

    /** Submits the stack when the current configuration is valid. */
    fun start(): Boolean {
        val request = buildRequest(state.value) ?: return false
        return coordinator.submit(request)
    }

    fun cancel(): Boolean = coordinator.cancel()

    /** Clears a terminal result so the card disappears before the next run. */
    fun resetRun() {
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
            // would be rejected by the native planner.
            vcodec = if (snapshot.options.isAnimation(capabilities)) {
                null
            } else {
                snapshot.options.vcodec
            },
            quality = snapshot.options.quality,
            loopCount = snapshot.options.effectiveLoopCount(capabilities),
            backendName = snapshot.options.backend.backendName,
            spatialFilter = snapshot.options.fx.toSpatialFilter(),
        )
    }

    private fun itemOrder(ascending: Boolean): Comparator<StackItem> {
        val byName = compareBy(String.CASE_INSENSITIVE_ORDER) { item: StackItem ->
            item.displayName ?: item.uri
        }
        return if (ascending) byName else byName.reversed()
    }

    private fun defaultFormat(): String? = capabilities.videoContainers.firstOrNull()
        ?: capabilities.animatedOutputs.firstOrNull()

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
                        HistoryRecorder(repository, scope)
                    },
                ) as T
            }
        }
    }
}
