package com.fastconv.android.data

import java.net.URLDecoder
import java.net.URLEncoder
import kotlin.math.roundToInt

/**
 * One completed conversion kept in the recent-conversions history.
 *
 * Sizes are nullable because a provider may not expose them; the savings badge
 * is only rendered when both are known (see [savingsPercent]).
 */
data class HistoryEntry(
    val id: String,
    val timestampMillis: Long,
    val displayName: String,
    val mimeType: String,
    val outputUris: List<String>,
    val sourceFormat: String? = null,
    val targetFormat: String? = null,
    val sourceSizeBytes: Long? = null,
    val outputSizeBytes: Long? = null,
) {
    /** First written document, for one-tap Open/Share. */
    val primaryUri: String? get() = outputUris.firstOrNull()

    /** Positive means the output is smaller; null when a size is unknown. */
    val savingsPercent: Int? get() = savingsPercent(sourceSizeBytes, outputSizeBytes)

    /** True when the entry has a document that can still be opened. */
    val isOpenable: Boolean get() = primaryUri != null
}

/**
 * Size delta in percent, rounded. Negative values mean the output grew (e.g.
 * PNG -> lossless WebP); callers render the sign.
 */
fun savingsPercent(sourceSizeBytes: Long?, outputSizeBytes: Long?): Int? {
    if (sourceSizeBytes == null || outputSizeBytes == null) return null
    if (sourceSizeBytes <= 0L) return null
    val ratio = (sourceSizeBytes - outputSizeBytes).toDouble() / sourceSizeBytes.toDouble()
    return (ratio * 100.0).roundToInt()
}

/** Human byte size for the history rows: `1.4 MiB`, `860 KiB`, `12 B`. */
fun formatBytes(bytes: Long): String {
    if (bytes < 1024L) return "$bytes B"
    val units = listOf("KiB", "MiB", "GiB", "TiB")
    var value = bytes.toDouble() / 1024.0
    var unit = 0
    while (value >= 1024.0 && unit < units.lastIndex) {
        value /= 1024.0
        unit += 1
    }
    return if (value >= 100.0) {
        "${value.roundToInt()} ${units[unit]}"
    } else {
        String.format(java.util.Locale.US, "%.1f %s", value, units[unit])
    }
}

/**
 * Line-oriented history encoding: one record per line, `|`-separated fields,
 * every free-form value URL-encoded.
 *
 * A version tag lets a future format change be detected instead of
 * mis-parsed, and a malformed record is skipped individually: one corrupt line
 * never discards the rest of the history. Null fields encode as an empty
 * string; an empty real value is indistinguishable from null, which is fine
 * for formats, names and MIME types (never legitimately empty).
 */
object HistoryCodec {
    private const val VERSION = "v1"
    private const val FIELD_SEPARATOR = "|"
    private const val URI_SEPARATOR = " "
    private const val FIELD_COUNT = 10

    fun encode(entries: List<HistoryEntry>): String = entries
        .mapNotNull(::encodeEntry)
        .joinToString("\n")

    fun decode(raw: String?): List<HistoryEntry> {
        if (raw.isNullOrBlank()) return emptyList()
        return raw.lineSequence()
            .filter { line -> line.isNotBlank() }
            .mapNotNull(::decodeEntry)
            .toList()
    }

    private fun encodeEntry(entry: HistoryEntry): String? {
        val uris = entry.outputUris
            .filter { it.isNotBlank() }
            .joinToString(URI_SEPARATOR) { uri -> escape(uri) }
        if (entry.id.isBlank() || uris.isEmpty()) return null
        return listOf(
            VERSION,
            escape(entry.id),
            entry.timestampMillis.toString(),
            entry.sourceSizeBytes?.toString().orEmpty(),
            entry.outputSizeBytes?.toString().orEmpty(),
            escape(entry.sourceFormat),
            escape(entry.targetFormat),
            escape(entry.mimeType),
            escape(entry.displayName),
            uris,
        ).joinToString(FIELD_SEPARATOR)
    }

    private fun decodeEntry(line: String): HistoryEntry? = try {
        decodeEntryFields(line)
    } catch (_: IllegalArgumentException) {
        // A malformed `%` escape (URLDecoder) makes this one line corrupt;
        // skip it instead of crashing the whole history composition.
        null
    }

    private fun decodeEntryFields(line: String): HistoryEntry? {
        val fields = line.split(FIELD_SEPARATOR)
        if (fields.size != FIELD_COUNT) return null
        if (fields[0] != VERSION) return null
        val id = unescape(fields[1])?.takeIf { it.isNotBlank() } ?: return null
        val timestamp = fields[2].toLongOrNull() ?: return null
        if (!isValidSize(fields[3]) || !isValidSize(fields[4])) return null
        val sourceSize = fields[3].toLongOrNull()
        val outputSize = fields[4].toLongOrNull()
        val uris = fields[9]
            .split(URI_SEPARATOR)
            .filter { part -> part.isNotBlank() }
            .mapNotNull(::unescape)
            .filter { uri -> uri.isNotBlank() }
        if (uris.isEmpty()) return null
        return HistoryEntry(
            id = id,
            timestampMillis = timestamp,
            displayName = unescape(fields[8]) ?: uris.first().substringAfterLast('/'),
            mimeType = unescape(fields[7]) ?: "application/octet-stream",
            outputUris = uris,
            sourceFormat = unescape(fields[5]),
            targetFormat = unescape(fields[6]),
            sourceSizeBytes = sourceSize,
            outputSizeBytes = outputSize,
        )
    }

    /** An empty field is "unknown"; a non-numeric one makes the record invalid. */
    private fun isValidSize(field: String): Boolean =
        field.isBlank() || field.toLongOrNull()?.let { it >= 0L } == true

    private fun escape(value: String?): String =
        value?.takeIf { it.isNotBlank() }
            ?.let { URLEncoder.encode(it, CHARSET) }
            .orEmpty()

    private fun unescape(field: String): String? =
        field.takeIf { it.isNotBlank() }
            ?.let { URLDecoder.decode(it, CHARSET) }
            ?.takeIf { it.isNotBlank() }

    private const val CHARSET = "UTF-8"
}
