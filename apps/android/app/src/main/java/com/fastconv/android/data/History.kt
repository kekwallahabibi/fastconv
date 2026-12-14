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
    /**
     * Outputs the conversion actually produced. [outputUris] is capped per
     * entry, so a frame extraction with thousands of files would otherwise
     * silently look like it wrote twenty.
     */
    val totalOutputCount: Int = outputUris.size,
    /** True when the outputs live in one picked folder instead of files. */
    val isFolderOutput: Boolean = false,
    /** The folder behind [isFolderOutput], kept so Open still works. */
    val folderUri: String? = null,
) {
    /** First written document (or the folder), for one-tap Open/Share. */
    val primaryUri: String?
        get() = if (isFolderOutput) {
            folderUri ?: outputUris.firstOrNull()
        } else {
            outputUris.firstOrNull()
        }

    /** Positive means the output is smaller; null when a size is unknown. */
    val savingsPercent: Int? get() = savingsPercent(sourceSizeBytes, outputSizeBytes)

    /** True when the entry has a document that can still be opened. */
    val isOpenable: Boolean get() = primaryUri != null

    /** True when some outputs were dropped by the per-entry URI cap. */
    val outputsTruncated: Boolean get() = totalOutputCount > outputUris.size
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
 *
 * `v2` appends the total output count, the folder flag and the folder URI.
 * `v1` records (already on users' devices) still decode with those fields
 * derived from the stored URIs, so upgrading never drops the history.
 */
object HistoryCodec {
    private const val VERSION_V1 = "v1"
    private const val VERSION = "v2"
    private const val FIELD_SEPARATOR = "|"
    private const val URI_SEPARATOR = " "
    private const val FIELD_COUNT_V1 = 10
    private const val FIELD_COUNT = 13
    private const val FLAG_TRUE = "1"
    private const val FLAG_FALSE = ""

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
            entry.totalOutputCount.coerceAtLeast(entry.outputUris.size).toString(),
            if (entry.isFolderOutput) FLAG_TRUE else FLAG_FALSE,
            escape(entry.folderUri),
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
        val legacy = when {
            fields[0] == VERSION && fields.size == FIELD_COUNT -> false
            fields[0] == VERSION_V1 && fields.size == FIELD_COUNT_V1 -> true
            else -> return null
        }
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
        val totalCount = if (legacy) {
            uris.size
        } else {
            fields[10].toIntOrNull()?.coerceAtLeast(uris.size) ?: uris.size
        }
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
            totalOutputCount = totalCount,
            isFolderOutput = !legacy && fields[11] == FLAG_TRUE,
            folderUri = if (legacy) null else unescape(fields[12]),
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
