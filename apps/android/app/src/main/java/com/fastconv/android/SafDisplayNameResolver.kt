package com.fastconv.android

import android.content.ContentResolver
import android.net.Uri
import android.provider.OpenableColumns

/**
 * The one safe display-name query used by every workspace.
 *
 * Providers refuse `DISPLAY_NAME` queries in more ways than the happy path:
 * revoked grants (`SecurityException`), collection/tree URIs
 * (`IllegalArgumentException`, `UnsupportedOperationException`) and providers
 * in a bad state (`IllegalStateException`) all mean "no name known", never a
 * crash. Every other failure still propagates so real bugs stay visible.
 */
object SafDisplayNameResolver {

    fun queryDisplayName(resolver: ContentResolver, uri: Uri): String? =
        querySafely {
            resolver
                .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
        }

    fun queryDisplayName(resolver: ContentResolver, uri: String): String? =
        querySafely { queryDisplayName(resolver, Uri.parse(uri)) }

    /** File size column with the same provider-refusal tolerance. */
    fun querySize(resolver: ContentResolver, uri: Uri): Long? =
        querySafely {
            resolver
                .query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst() && !cursor.isNull(0)) {
                        // Providers may report -1 for an unknown size; a
                        // negative size would poison downstream records.
                        cursor.getLong(0).takeIf { it >= 0L }
                    } else {
                        null
                    }
                }
        }

    /**
     * Runs a provider [query], mapping every known refusal to null. Kept
     * framework-free so JVM unit tests exercise the exact catch set.
     */
    internal fun <T> querySafely(query: () -> T?): T? = try {
        query()
    } catch (_: SecurityException) {
        null
    } catch (_: IllegalArgumentException) {
        null
    } catch (_: UnsupportedOperationException) {
        null
    } catch (_: IllegalStateException) {
        null
    }
}
