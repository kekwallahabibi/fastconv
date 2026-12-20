package com.fastconv.android

import android.app.ActivityManager
import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiAudioFilter
import uniffi.fastconv_ffi.FfiAudioOptions
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiConvertAudioRequest
import uniffi.fastconv_ffi.FfiException
import uniffi.fastconv_ffi.FfiExecutionObserver
import uniffi.fastconv_ffi.FfiExtractFramesRequest
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiImageOptions
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiMediaInfo
import uniffi.fastconv_ffi.FfiResourceBudget
import uniffi.fastconv_ffi.FfiSpatialFilter
import uniffi.fastconv_ffi.FfiStackImagesRequest
import uniffi.fastconv_ffi.FfiTemporalFilter
import uniffi.fastconv_ffi.FfiTranscodeVideoRequest
import uniffi.fastconv_ffi.FfiVideoOptions
import uniffi.fastconv_ffi.compiledCapabilities as ffiCompiledCapabilities
import uniffi.fastconv_ffi.convertAudio as ffiConvertAudio
import uniffi.fastconv_ffi.convertImage as ffiConvertImage
import uniffi.fastconv_ffi.defaultResourceBudget as ffiDefaultResourceBudget
import uniffi.fastconv_ffi.extractFrames as ffiExtractFrames
import uniffi.fastconv_ffi.mobileResourceBudget as ffiMobileResourceBudget
import uniffi.fastconv_ffi.probeHardware as ffiProbeHardware
import uniffi.fastconv_ffi.probeMedia as ffiProbeMedia
import uniffi.fastconv_ffi.remuxVideo as ffiRemuxVideo
import uniffi.fastconv_ffi.stackImages as ffiStackImages
import uniffi.fastconv_ffi.transcodeVideo as ffiTranscodeVideo

/**
 * Production engine: every FFI call runs on [Dispatchers.IO], progress is
 * published on a thread-safe [StateFlow], cancellation is a per-call atomic
 * token the native observer polls, and every [FfiException] is mapped
 * losslessly to [FastconvFailure].
 */
class NativeFastconvEngine(
    private val context: Context,
    private val progressState: MutableStateFlow<ConversionProgress> = MutableStateFlow(ConversionProgress()),
) : FastconvEngine {

    private val calls = CallCancellation()

    /** Latest progress of the active conversion, safe to collect from the UI. */
    val progress: StateFlow<ConversionProgress> = progressState.asStateFlow()

    /**
     * Fans progress out to the engine's own [StateFlow] and to the caller,
     * and merges both cancellation sources.
     */
    private fun observerFor(
        caller: ConversionObserver?,
        token: CallCancellation.Token,
    ): FfiExecutionObserver =
        object : FfiExecutionObserver {
            override fun onProgress(completed: ULong, total: ULong?) {
                progressState.value = ConversionProgress(completed, total)
                caller?.onProgress(completed, total)
            }

            override fun isCancelled(): Boolean =
                token.isCancelled || caller?.isCancelled() == true
        }

    /** Requests cancellation of the active native call at its next boundary. */
    fun cancel() {
        calls.cancel()
    }

    override fun compiledCapabilities(): FfiCompiledCapabilities = runFfi { ffiCompiledCapabilities() }

    override fun probeHardware(): FfiHardwareInfo = runFfi { ffiProbeHardware() }

    override fun defaultResourceBudget(): FfiResourceBudget = runFfi { ffiDefaultResourceBudget() }

    override fun mobileResourceBudget(totalMemoryBytes: ULong?): FfiResourceBudget =
        runFfi { ffiMobileResourceBudget(totalMemoryBytes) }

    override fun deviceResourceBudget(): FfiResourceBudget {
        val manager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memoryInfo = ActivityManager.MemoryInfo()
        manager?.getMemoryInfo(memoryInfo)
        val total = if (memoryInfo.totalMem > 0L) memoryInfo.totalMem.toULong() else null
        return runFfi { ffiMobileResourceBudget(total) }
    }

    // Probing is lightweight metadata work: it must never queue behind a
    // running conversion or consume the conversion's progress/cancel slot.
    override suspend fun probeMedia(endpoint: FfiMediaEndpoint): FfiMediaInfo = runFfi {
        withContext(Dispatchers.IO) { ffiProbeMedia(endpoint) }
    }

    override suspend fun convertImage(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        quality: UByte?,
        lossless: Boolean,
        imageOptions: FfiImageOptions?,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = nativeCall(observer) { token ->
        withContext(Dispatchers.IO) {
            ffiConvertImage(
                source,
                target,
                format,
                quality,
                lossless,
                imageOptions,
                spatialFilter,
                budget,
                observerFor(observer, token),
            )
        }
    }

    override suspend fun convertAudio(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        codec: String?,
        quality: UByte?,
        options: FfiAudioOptions?,
        audioFilter: FfiAudioFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = nativeCall(observer) { token ->
        withContext(Dispatchers.IO) {
            ffiConvertAudio(
                FfiConvertAudioRequest(
                    source = source,
                    target = target,
                    format = format,
                    codec = codec,
                    quality = quality,
                    options = options,
                    audioFilter = audioFilter,
                    budget = budget,
                ),
                observerFor(observer, token),
            )
        }
    }

    override suspend fun remuxVideo(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = nativeCall(observer) { token ->
        withContext(Dispatchers.IO) {
            ffiRemuxVideo(source, target, format, budget, observerFor(observer, token))
        }
    }

    override suspend fun transcodeVideo(
        source: FfiMediaEndpoint,
        target: FfiMediaEndpoint,
        format: String?,
        vcodec: String?,
        acodec: String?,
        quality: UByte?,
        vbitrate: UInt?,
        backendName: String,
        hwdecode: String,
        videoOptions: FfiVideoOptions?,
        spatialFilter: FfiSpatialFilter?,
        temporalFilter: FfiTemporalFilter?,
        audioFilter: FfiAudioFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = nativeCall(observer) { token ->
        withContext(Dispatchers.IO) {
            ffiTranscodeVideo(
                FfiTranscodeVideoRequest(
                    source = source,
                    target = target,
                    format = format,
                    vcodec = vcodec,
                    acodec = acodec,
                    quality = quality,
                    vbitrate = vbitrate,
                    backendName = backendName,
                    hwdecode = hwdecode,
                    videoOptions = videoOptions,
                    spatialFilter = spatialFilter,
                    temporalFilter = temporalFilter,
                    audioFilter = audioFilter,
                    budget = budget,
                ),
                observerFor(observer, token),
            )
        }
    }

    override suspend fun extractFrames(
        source: FfiMediaEndpoint,
        outputDir: String,
        format: String?,
        quality: UByte?,
        every: UInt?,
        fps: Double?,
        start: ULong,
        end: ULong?,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = nativeCall(observer) { token ->
        withContext(Dispatchers.IO) {
            ffiExtractFrames(
                FfiExtractFramesRequest(
                    source = source,
                    outputDir = outputDir,
                    format = format,
                    quality = quality,
                    every = every,
                    fps = fps,
                    start = start,
                    end = end,
                    spatialFilter = spatialFilter,
                    budget = budget,
                ),
                observerFor(observer, token),
            )
        }
    }

    override suspend fun stackImages(
        sources: List<String>,
        target: String,
        fps: Double,
        format: String?,
        vcodec: String?,
        quality: UByte?,
        loopCount: UShort?,
        backendName: String,
        spatialFilter: FfiSpatialFilter?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = nativeCall(observer) { token ->
        withContext(Dispatchers.IO) {
            ffiStackImages(
                FfiStackImagesRequest(
                    sources = sources,
                    target = target,
                    fps = fps,
                    format = format,
                    vcodec = vcodec,
                    quality = quality,
                    loopCount = loopCount,
                    spatialFilter = spatialFilter,
                    backendName = backendName,
                    budget = budget,
                ),
                observerFor(observer, token),
            )
        }
    }

    /**
     * Registers one call's cancellation token, runs [block], and always
     * unregisters it. A cancel racing the call entry is preserved by
     * [CallCancellation].
     */
    private suspend fun <T> nativeCall(
        observer: ConversionObserver?,
        block: suspend (CallCancellation.Token) -> T,
    ): T {
        // One native pipeline at a time: the Frames, Stack and Convert
        // workspaces may use different engine instances (the foreground
        // service builds its own), so the lock is process-wide. Each call
        // would otherwise claim the full device budget.
        while (!CONVERSION_MUTEX.tryLock()) {
            // A queued job must react to Cancel and to scope cancellation
            // instead of waiting for the running conversion to finish. A
            // pending cancel was aimed at this queued call; consume it so it
            // cannot leak into a later one.
            val pending = calls.hasPendingCancel()
            if (observer?.isCancelled() == true || pending || !currentCoroutineContext().isActive) {
                if (pending) calls.clearPendingCancel()
                throw CancellationException("conversion cancelled while queued")
            }
            delay(QUEUE_POLL_MS)
        }
        try {
            return runFfi {
                progressState.update { ConversionProgress() }
                val token = calls.begin()
                try {
                    block(token)
                } finally {
                    calls.end(token)
                }
            }
        } finally {
            CONVERSION_MUTEX.unlock()
        }
    }

    private inline fun <T> runFfi(block: () -> T): T = try {
        block()
    } catch (error: FfiException) {
        throw FastconvFailure.from(error)
    } catch (error: UnsatisfiedLinkError) {
        nativeInitFailed = true
        throw FastconvFailure.Unsupported(nativeUnavailable(error))
    } catch (error: ExceptionInInitializerError) {
        nativeInitFailed = true
        throw FastconvFailure.Unsupported(nativeUnavailable(error))
    } catch (error: NoClassDefFoundError) {
        // A failed native registration poisons the generated initializer: the
        // first access throws UnsatisfiedLinkError, every later one (even from
        // a fresh engine after activity recreation) throws NoClassDefFoundError.
        // Map only that follow-up failure; an unrelated missing class escapes.
        if (!nativeInitFailed) throw error
        throw FastconvFailure.Unsupported(nativeUnavailable(error))
    }

    private fun nativeUnavailable(error: Throwable): String =
        "native library unavailable: ${error.message ?: error.toString()}"

    private companion object {
        /** Process-wide: a failed native load stays failed for this JVM. */
        @Volatile
        var nativeInitFailed = false

        /**
         * Serializes native conversion pipelines across every engine instance
         * in the process, so two workspaces can never each claim the full
         * device memory budget at once.
         */
        val CONVERSION_MUTEX = Mutex()

        /** How often a queued conversion re-checks its cancellation flag. */
        private const val QUEUE_POLL_MS = 50L
    }
}
