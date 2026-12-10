package com.fastconv.android

import java.io.File
import java.net.URI
import java.net.URLDecoder

/**
 * True when [first] and [second] address the same document.
 *
 * Exact URI strings always match. `file:` URIs compare their canonical path,
 * so `file:///a/../b.png` or a symlinked alias cannot slip past the
 * source/target check. SAF `content:` URIs compare the authority plus the
 * document id, so a document URI and its tree-based form of the same document
 * are recognized as identical.
 */
internal fun sameDocument(first: String, second: String): Boolean {
    if (first == second) return true
    val canonicalFirst = canonicalFileUri(first)
    val canonicalSecond = canonicalFileUri(second)
    if (canonicalFirst != null || canonicalSecond != null) {
        return canonicalFirst != null && canonicalFirst == canonicalSecond
    }
    val safFirst = safDocumentIdentity(first) ?: return false
    val safSecond = safDocumentIdentity(second) ?: return false
    return safFirst == safSecond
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

private data class SafDocumentIdentity(val authority: String, val documentId: String)

/**
 * Authority + document id of a SAF URI, or null when [uri] is not a SAF
 * document/tree URI. Both `content://a/document/<id>` and
 * `content://a/tree/<tree>/document/<id>` yield the same id, which is exactly
 * the identity [android.provider.DocumentsContract] uses.
 */
private fun safDocumentIdentity(uri: String): SafDocumentIdentity? {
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
        ?: return null
    val documentIndex = segments.indexOf("document")
    val documentId = when {
        // content://authority/document/<id>
        segments.size == 2 && documentIndex == 0 -> segments[1]
        // content://authority/tree/<treeId>/document/<id>
        segments.size == 4 && segments[0] == "tree" && documentIndex == 2 -> segments[3]
        else -> return null
    }
    return SafDocumentIdentity(authority, percentDecode(documentId))
}

/** Decodes %XX escapes like [android.net.Uri] does, without treating '+' as a space. */
private fun percentDecode(value: String): String {
    if ('%' !in value) return value
    return try {
        URLDecoder.decode(value.replace("+", "%2B"), Charsets.UTF_8.name())
    } catch (invalid: IllegalArgumentException) {
        value
    }
}
