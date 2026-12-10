package com.fastconv.android

import java.io.File
import java.net.URI

/**
 * True when [first] and [second] address the same document.
 *
 * Exact URI strings always match. For `file:` URIs the canonical path is
 * compared as well, so `file:///a/../b.png` or a symlinked alias cannot slip
 * past the source/target check at the Android boundary.
 */
internal fun sameDocument(first: String, second: String): Boolean {
    if (first == second) return true
    val canonicalFirst = canonicalFileUri(first) ?: return false
    val canonicalSecond = canonicalFileUri(second) ?: return false
    return canonicalFirst == canonicalSecond
}

/** Canonical `file:` form of [uri], or null when it is not a usable file URI. */
internal fun canonicalFileUri(uri: String): String? {
    if (!uri.startsWith("file:")) return null
    return try {
        val parsed = URI(uri)
        if (!parsed.isAbsolute || parsed.scheme != "file") return null
        File(parsed).canonicalFile.toURI().toString()
    } catch (invalid: Exception) {
        null
    }
}
