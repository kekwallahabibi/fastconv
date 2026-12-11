package com.fastconv.android.ui.convert

import com.fastconv.android.sameDocument

/** One document entering the queue, already stripped of Android types. */
data class IntakeMedia(
    val uri: String,
    val displayName: String? = null,
    val mimeType: String? = null,
    /** Document size when the provider already exposed it. */
    val sizeBytes: Long? = null,
)

/**
 * Share-sheet intake handed from [com.fastconv.android.MainActivity] to the
 * Compose shell. The monotonically increasing [sequence] makes repeated shares
 * of the same URI observable (StateFlow would otherwise conflate them).
 */
data class SharedIntake(
    val sequence: Long = 0L,
    val items: List<IntakeMedia> = emptyList(),
)

/**
 * Platform-neutral share payload. [MainActivity] fills it from the Android
 * intent (typed API 33+ reads, legacy fallback and clipData), so the extraction
 * rules below stay JVM-testable.
 */
data class SharePayload(
    val action: String?,
    val mimeType: String?,
    val streamUri: String? = null,
    val streamUris: List<String> = emptyList(),
    val clipUris: List<String> = emptyList(),
)

/** Pure share-sheet rules: accepted actions, MIME filter and clip fallback. */
object ShareIntentExtractor {
    const val ACTION_SEND = "android.intent.action.SEND"
    const val ACTION_SEND_MULTIPLE = "android.intent.action.SEND_MULTIPLE"

    private val supportedMimePrefixes = listOf("image/", "video/", "audio/")

    /** Text shares and unknown payloads are ignored instead of queued. */
    fun isSupportedMimeType(mimeType: String?): Boolean = mimeType == null ||
        mimeType == "*/*" ||
        supportedMimePrefixes.any { prefix -> mimeType.startsWith(prefix) }

    /**
     * Extracts shared media URIs. `EXTRA_STREAM`/`EXTRA_STREAM`-list wins;
     * `clipData` is only the fallback when the extras are absent.
     */
    fun extract(payload: SharePayload): List<IntakeMedia> {
        if (!isSupportedMimeType(payload.mimeType)) return emptyList()
        val primary = when (payload.action) {
            ACTION_SEND -> listOfNotNull(payload.streamUri)
            ACTION_SEND_MULTIPLE -> payload.streamUris
            else -> return emptyList()
        }
        val uris = primary.ifEmpty { payload.clipUris }
        return MediaIntakePlanner.accept(
            candidates = uris.map { uri -> IntakeMedia(uri, mimeType = payload.mimeType) },
            existingUris = emptyList(),
        )
    }
}

/** Deduplicates incoming documents against the queue and against each other. */
object MediaIntakePlanner {
    fun accept(candidates: List<IntakeMedia>, existingUris: List<String>): List<IntakeMedia> {
        val seen = existingUris.toMutableList()
        return candidates.filter { candidate ->
            if (candidate.uri.isBlank()) {
                false
            } else if (seen.any { existing -> sameDocument(existing, candidate.uri) }) {
                false
            } else {
                seen += candidate.uri
                true
            }
        }
    }
}
