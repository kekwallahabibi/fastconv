package com.fastconv.android

import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import androidx.documentfile.provider.DocumentFile
import java.io.File
import java.io.IOException

/**
 * Publishes a fully-written staging file to its SAF target. Three target
 * shapes are supported:
 *
 * - a document URI (the common ACTION_CREATE_DOCUMENT result): streamed
 *   through [ContentResolver.openOutputStream] with `"wt"`, so the target is
 *   only truncated once the native conversion has already succeeded;
 * - a [MediaStore] collection: insert with `IS_PENDING=1` on API 29+, publish
 *   by clearing the flag, delete the row if publishing fails;
 * - a directory tree URI (frame extraction): one document per staged file via
 *   [DocumentFile].
 */
internal class SafTargetWriter(private val context: Context) {

    private val resolver: ContentResolver get() = context.contentResolver

    /** Writes one staged file and returns the URI that now holds the result. */
    fun writeFile(target: Uri, staged: File, displayName: String, mimeType: String): Uri {
        if (isMediaStoreCollection(target)) {
            return writeMediaStore(target, staged, displayName, mimeType)
        }
        writeDocument(target, staged)
        return target
    }

    /** Writes every staged file into a target tree and returns the new URIs. */
    fun writeDirectory(tree: Uri, files: List<File>, mimeTypeFor: (File) -> String): List<Uri> {
        val directory = DocumentFile.fromTreeUri(context, tree)
            ?: throw IOException("cannot open output tree: $tree")
        if (!directory.isDirectory) {
            throw IOException("output target is not a directory: $tree")
        }
        // A tree write is many visible documents, not one atomic replace: if
        // frame N fails (or the job is cancelled) every earlier document must
        // be deleted so the output tree never keeps a partial frame sequence.
        val guard = RollbackGuard<DocumentFile> { it.delete() }
        return guard.guarding {
            files.map { file ->
                val document = guard.track(
                    directory.createFile(mimeTypeFor(file), file.name)
                        ?: throw IOException("cannot create ${file.name} in $tree"),
                )
                writeDocument(document.uri, file)
                document.uri
            }
        }
    }

    private fun writeDocument(target: Uri, staged: File) {
        val output = resolver.openOutputStream(target, "wt")
            ?: throw IOException("cannot open output stream for $target")
        output.use { sink ->
            staged.inputStream().use { source -> source.copyTo(sink) }
        }
    }

    private fun isMediaStoreCollection(uri: Uri): Boolean {
        if (uri.authority != MediaStore.AUTHORITY) return false
        val segments = uri.pathSegments
        val last = segments.lastOrNull() ?: return false
        if (last in MEDIA_STORE_COLLECTIONS) return true
        // Collection URIs look like content://media/external/images/media;
        // item URIs append a numeric id after "media".
        return last == "media" &&
            segments.size >= 2 &&
            segments[segments.size - 2] in MEDIA_STORE_COLLECTIONS
    }

    private fun writeMediaStore(
        collection: Uri,
        staged: File,
        displayName: String,
        mimeType: String,
    ): Uri {
        // Below API 29 a MediaStore insert needs WRITE_EXTERNAL_STORAGE, which
        // this app does not request (and scoped storage makes unnecessary).
        // Fail with a typed error instead of a SecurityException at write time;
        // the caller's SAF document target keeps working on every API level.
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            throw FastconvFailure.Unsupported(
                "MediaStore output requires Android 10 (API 29) or newer; choose a document target instead",
            )
        }
        val pending = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
            put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val item = resolver.insert(collection, pending)
            ?: throw IOException("MediaStore rejected the insert into $collection")
        try {
            writeDocument(item, staged)
            val published = ContentValues().apply {
                put(MediaStore.MediaColumns.IS_PENDING, 0)
            }
            val updated = resolver.update(item, published, null, null)
            if (updated != 1) {
                throw IOException("failed to publish MediaStore item $item")
            }
        } catch (error: Throwable) {
            // Never leave a half-written pending row behind.
            resolver.delete(item, null, null)
            throw error
        }
        return item
    }

    private companion object {
        val MEDIA_STORE_COLLECTIONS = setOf("images", "video", "audio", "file", "files", "downloads")
    }
}
