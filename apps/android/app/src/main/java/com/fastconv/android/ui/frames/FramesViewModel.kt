package com.fastconv.android.ui.frames

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.ConversionMediaExecutor
import com.fastconv.android.ConversionRequest
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafMediaBridge
import com.fastconv.android.ui.common.toWorkspaceRunState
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
) : ViewModel() {

    private val coordinator = com.fastconv.android.ConversionCoordinator(executor, budget, scope)
    private val source = MutableStateFlow<MediaRef?>(null)
    private val outputDirectory = MutableStateFlow<MediaRef?>(null)
    private val options = MutableStateFlow(FramesOptions(format = defaultFormat()))

    val state: StateFlow<FramesScreenState> = combine(
        source,
        outputDirectory,
        options,
        coordinator.state,
    ) { currentSource, currentOutput, currentOptions, conversion ->
        FramesScreenState(
            source = currentSource,
            outputDirectory = currentOutput,
            options = currentOptions,
            run = conversion.toWorkspaceRunState(),
        )
    }.stateIn(
        scope = scope,
        started = SharingStarted.Eagerly,
        initialValue = FramesScreenState(options = options.value),
    )

    /** Image outputs this build can write, in capability order. */
    val imageFormats: List<String> get() = capabilities.imageOutputs

    fun setSource(uri: String, displayName: String? = null) {
        source.value = MediaRef(uri = uri, displayName = displayName)
    }

    fun setOutputDirectory(uri: String) {
        outputDirectory.value = MediaRef(uri)
    }

    /** Only formats compiled into this build are accepted. */
    fun setFormat(format: String?): Boolean {
        if (format != null && imageFormats.none { it.equals(format, ignoreCase = true) }) {
            return false
        }
        options.update { it.copy(format = format) }
        return true
    }

    fun setQuality(quality: UByte) {
        options.update { it.copy(quality = quality.coerceIn(1u, 100u)) }
    }

    fun setCadence(cadence: FrameCadence) {
        options.update { it.copy(cadence = cadence) }
    }

    fun setStartFrame(start: ULong) {
        options.update { it.copy(startFrame = start) }
    }

    fun setEndFrame(end: ULong?) {
        options.update { it.copy(endFrame = end) }
    }

    fun updateFx(transform: (com.fastconv.android.ui.sheets.FxDraft) -> com.fastconv.android.ui.sheets.FxDraft) {
        options.update { it.copy(fx = transform(it.fx)) }
    }

    /** Submits the extraction when the current configuration is valid. */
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
        ): ViewModelProvider.Factory = object : ViewModelProvider.Factory {
            @Suppress("UNCHECKED_CAST")
            override fun <T : ViewModel> create(modelClass: Class<T>): T {
                require(modelClass.isAssignableFrom(FramesViewModel::class.java)) {
                    "Unknown ViewModel class: ${modelClass.name}"
                }
                val appContext = context.applicationContext
                val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
                return FramesViewModel(
                    executor = SafMediaBridge(appContext, engine),
                    budget = { engine.deviceResourceBudget() },
                    capabilities = capabilities,
                    scope = scope,
                    ownsScope = true,
                ) as T
            }
        }
    }
}
