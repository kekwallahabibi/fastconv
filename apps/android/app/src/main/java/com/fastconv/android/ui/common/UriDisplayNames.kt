package com.fastconv.android.ui.common

import java.net.URLDecoder

/**
 * Turns a raw SAF/MediaStore URI into a short label a user can recognize.
 *
 * Providers hand out opaque strings like
 * `content://com.android.externalstorage.documents/tree/primary%3ADownload%2Ffastconv-audit`
 * or `content://media/external/video/media/1000000034`; showing them verbatim
 * is technical noise. This maps the known provider shapes onto
 * `Downloads/fastconv-audit` / `MediaStore (Videos)` and ellipsizes anything
 * long. Pure string parsing (no `android.net.Uri`) so it stays unit-testable.
 */
fun friendlyUriLabel(raw: String, maxLength: Int = 48): String {
    val uri = raw.trim()
    if (uri.isEmpty()) return ""
    val schemeStripped = uri.substringAfter("://", missingDelimiterValue = uri)
    val authority = schemeStripped.substringBefore('/')
    val segments = schemeStripped.substringAfter('/', "")
        .split('/')
        .filter { it.isNotEmpty() }
        .map(::decodeSegment)
    val label = when {
        authority == "media" -> mediaStoreLabel(segments)
        authority.endsWith("documents") -> documentLabel(segments)
        else -> segments.lastOrNull()?.takeIf { it.isNotBlank() }
            ?: authority.takeIf { it.isNotBlank() }
            ?: uri
    }
    return ellipsize(label, maxLength)
}

private fun mediaStoreLabel(segments: List<String>): String {
    // content://media/external/<family>/media/<id>
    val family = segments.getOrNull(1) ?: segments.firstOrNull()
    val collection = when (family?.lowercase()) {
        "images" -> "Pictures"
        "video" -> "Videos"
        "audio" -> "Music"
        "downloads" -> "Downloads"
        "files" -> "Files"
        else -> family?.replaceFirstChar { it.uppercase() } ?: "Media"
    }
    return "MediaStore ($collection)"
}

private fun documentLabel(segments: List<String>): String {
    // content://<provider>/tree/<id>, .../document/<id> or .../downloads/<id>
    // A URI can carry both a tree id and a document id; the document id names
    // the actual file, so prefer it and use the tree id only for tree-only URIs.
    val documentIndex = segments.indexOfFirst { it.equals("document", ignoreCase = true) }
    val documentId = if (documentIndex >= 0) {
        segments.getOrNull(documentIndex + 1) ?: return segments.lastOrNull().orEmpty()
    } else {
        segments.drop(1).firstOrNull { it.contains(':') || it.startsWith("/") }
            ?: segments.getOrNull(1)
            ?: return segments.lastOrNull().orEmpty()
    }
    val path = documentId
        .substringAfter(':', documentId)
        .removePrefix("raw:")
        .trimStart('/')
        .removePrefix("storage/emulated/0/")
        .removePrefix("storage/")
    val parts = path.split('/').filter { it.isNotBlank() }
    if (parts.isEmpty()) return documentId
    val normalized = if (parts.first().equals("Download", ignoreCase = true)) {
        listOf("Downloads") + parts.drop(1)
    } else {
        parts
    }
    return normalized.joinToString("/")
}

private fun decodeSegment(segment: String): String = try {
    // URLDecoder is form-decoding: escape a literal '+' first so
    // "frame+1.png" does not become "frame 1.png".
    URLDecoder.decode(segment.replace("+", "%2B"), "UTF-8")
} catch (_: IllegalArgumentException) {
    segment
}

private fun ellipsize(value: String, maxLength: Int): String {
    val limit = maxLength.coerceAtLeast(4)
    if (value.length <= limit) return value
    return value.take(limit - 1).trimEnd() + "…"
}
