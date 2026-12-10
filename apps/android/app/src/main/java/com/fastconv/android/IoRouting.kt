package com.fastconv.android

import java.net.URI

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
    private val MEDIA_STORE_COLLECTIONS = setOf("images", "video", "audio", "file", "files", "downloads")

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

    /**
     * Refines [decide] with the target shape. A MediaStore collection or a
     * SAF tree is not a document: `openFileDescriptor(target, "rw")` would
     * fail, so the output must be staged and published by `SafTargetWriter`.
     */
    fun decideTargetAware(request: ConversionRequest): IoRoutingDecision {
        val base = decide(request)
        if (base == IoRoutingDecision.StagedDirectory || base == IoRoutingDecision.StagedMultiInput) {
            return base
        }
        val target = request.target.uri
        return if (isMediaStoreCollection(target) || isTreeUri(target)) {
            IoRoutingDecision.StagedFile
        } else {
            base
        }
    }

    /**
     * True for a MediaStore collection URI (`content://media/external/images/media`)
     * as opposed to a single item URI that appends a numeric id.
     */
    fun isMediaStoreCollection(uri: String): Boolean {
        val parsed = parseContentUri(uri) ?: return false
        if (parsed.authority != "media") return false
        val segments = parsed.segments
        val last = segments.lastOrNull() ?: return false
        if (last in MEDIA_STORE_COLLECTIONS) return true
        return last == "media" &&
            segments.size >= 2 &&
            segments[segments.size - 2] in MEDIA_STORE_COLLECTIONS
    }

    /** True for a SAF tree URI (`content://.../tree/<treeId>`). */
    fun isTreeUri(uri: String): Boolean {
        val segments = parseContentUri(uri)?.segments ?: return false
        // Same shape DocumentsContract.isTreeUri accepts: a "tree" root
        // segment followed by at least the tree id. A document *inside* a
        // tree (`.../tree/<treeId>/document/<docId>`) is a file, not a tree:
        // treating it as a tree would route a single document through the
        // directory writer.
        return segments.size >= 2 && segments.first() == "tree" && "document" !in segments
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

    private data class ParsedContentUri(
        val authority: String,
        val segments: List<String>,
    )

    private fun parseContentUri(uri: String): ParsedContentUri? {
        val parsed = try {
            URI(uri)
        } catch (invalid: Exception) {
            return null
        }
        if (parsed.scheme != "content") return null
        val authority = parsed.authority ?: return null
        val segments = parsed.rawPath
            ?.split('/')
            ?.filter { it.isNotEmpty() }
            .orEmpty()
        return ParsedContentUri(authority, segments)
    }
}
