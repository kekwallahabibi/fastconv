package com.fastconv.android

/** Longest display name kept when staging or writing back a document. */
internal const val MAX_DISPLAY_NAME_LENGTH = 96

/**
 * Reduces a provider-supplied display name to one safe path segment:
 * no separators, no control characters, no leading/trailing dots that could
 * turn into `.`/`..`, and bounded length. Never returns an empty string.
 */
internal fun sanitizeDisplayName(raw: String?, fallback: String): String {
    val base = raw
        ?.substringAfterLast('/')
        ?.substringAfterLast('\\')
        ?.trim()
        .orEmpty()
    val cleaned = base
        .map { character ->
            when {
                character.isLetterOrDigit() -> character
                character in "._- " -> character
                else -> '_'
            }
        }
        .joinToString("")
        .trim('.', ' ')
    if (cleaned.isEmpty()) return fallback
    if (cleaned.length <= MAX_DISPLAY_NAME_LENGTH) return cleaned
    // Keep the extension: native target inference needs it when no explicit
    // format is supplied. Shorten only the stem so the whole name stays bounded.
    val extension = cleaned
        .substringAfterLast('.', "")
        .takeIf { it.isNotEmpty() && it.length < MAX_DISPLAY_NAME_LENGTH }
        ?: return cleaned.take(MAX_DISPLAY_NAME_LENGTH)
    val suffix = ".$extension"
    val stemBudget = MAX_DISPLAY_NAME_LENGTH - suffix.length
    return cleaned.substring(0, stemBudget).trimEnd('.', ' ') + suffix
}

private val MIME_BY_EXTENSION = mapOf(
    "png" to "image/png",
    "jpg" to "image/jpeg",
    "jpeg" to "image/jpeg",
    "webp" to "image/webp",
    "avif" to "image/avif",
    "heic" to "image/heic",
    "heif" to "image/heif",
    "gif" to "image/gif",
    "apng" to "image/apng",
    "jxl" to "image/jxl",
    "bmp" to "image/bmp",
    "tif" to "image/tiff",
    "tiff" to "image/tiff",
    "ico" to "image/x-icon",
    "mp4" to "video/mp4",
    "m4v" to "video/mp4",
    "mkv" to "video/x-matroska",
    "webm" to "video/webm",
    "mov" to "video/quicktime",
    "avi" to "video/x-msvideo",
    "ts" to "video/mp2t",
    "wav" to "audio/wav",
    "flac" to "audio/flac",
    "mp3" to "audio/mpeg",
    "aac" to "audio/aac",
    "opus" to "audio/opus",
    "ogg" to "audio/ogg",
    "m4a" to "audio/mp4",
    "aiff" to "audio/aiff",
)

/** Best-effort MIME type from an explicit format or the document extension. */
internal fun mimeTypeFor(format: String?, displayName: String): String {
    val key = (format ?: displayName.substringAfterLast('.', ""))
        .trim()
        .lowercase()
        .removePrefix(".")
    return MIME_BY_EXTENSION[key] ?: "application/octet-stream"
}
