package com.fastconv.android

/**
 * How a request reaches the native engine.
 *
 * [DirectFd] keeps the SAF descriptor open for the whole FFI call; the staged
 * variants copy through the app cache because the native path needs a real
 * filesystem path or a directory.
 */
sealed interface IoRoutingDecision {
    data object DirectFd : IoRoutingDecision
    data object StagedFile : IoRoutingDecision
    data object StagedDirectory : IoRoutingDecision
    data object StagedMultiInput : IoRoutingDecision
}

/**
 * Pure routing policy: the single place that decides between descriptor I/O
 * and staged file I/O. No Android types, exhaustively unit-tested.
 *
 * Direct descriptors are only safe when the native side consumes one input
 * and one output stream. Audio additionally requires a WAV target (a plain
 * PCM container) and track 0/unspecified: selecting another track needs a
 * staged file so the pipeline can probe and demux it.
 */
object SafRoutingPolicy {
    fun decide(request: ConversionRequest): IoRoutingDecision = when (request) {
        is ConversionRequest.ConvertImage -> IoRoutingDecision.DirectFd
        is ConversionRequest.RemuxVideo -> IoRoutingDecision.DirectFd
        is ConversionRequest.ConvertAudio ->
            if (isWavTarget(request) && isDefaultTrack(request.options)) {
                IoRoutingDecision.DirectFd
            } else {
                IoRoutingDecision.StagedFile
            }
        is ConversionRequest.TranscodeVideo -> IoRoutingDecision.StagedFile
        is ConversionRequest.ExtractFrames -> IoRoutingDecision.StagedDirectory
        is ConversionRequest.StackImages -> IoRoutingDecision.StagedMultiInput
    }

    /** Probing only reads the source descriptor; no staging is ever needed. */
    fun decideProbe(): IoRoutingDecision = IoRoutingDecision.DirectFd

    /** Resolves the audio container from the explicit format or the target name. */
    fun resolveAudioFormat(request: ConversionRequest.ConvertAudio): String? {
        val explicit = canonicalAudioFormat(request.format)
        if (explicit != null) return explicit
        val name = request.target.displayName ?: request.target.uri.substringAfterLast('/')
        return canonicalAudioFormat(name.substringAfterLast('.', ""))
    }

    /**
     * Normalizes an audio container to the spelling the native parser accepts:
     * trimmed, lowercase, no leading dot, and the `wave` alias mapped to `wav`.
     * Routing and execution both go through this so they never disagree.
     */
    fun canonicalAudioFormat(format: String?): String? = format
        ?.trim()
        ?.lowercase()
        ?.removePrefix(".")
        ?.takeIf { it.isNotEmpty() }
        ?.let { if (it == "wave") "wav" else it }

    fun isWavTarget(request: ConversionRequest.ConvertAudio): Boolean =
        resolveAudioFormat(request) == "wav"

    private fun isDefaultTrack(options: AudioOptions?): Boolean {
        val trackIndex = options?.trackIndex
        return trackIndex == null || trackIndex == 0u
    }
}
