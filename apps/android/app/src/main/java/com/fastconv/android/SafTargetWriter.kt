package com.fastconv.android

import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import androidx.documentfile.provider.DocumentFile
import kotlinx.coroutines.CancellationException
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
 *
 * Every copy polls [isCancelled] so a cancel accepted by the coordinator stops
 * publication; directory writes roll back the documents they already created.
 */
internal class SafTargetWriter(private val context: Context) {

    private val resolver: ContentResolver get() = context.contentResolver

    /** Writes one staged file and returns the URI that now holds the result. */
    fun writeFile(
        target: Uri,
        staged: File,
        displayName: String,
        mimeType: String,
        isCancelled: () -> Boolean = { false },
    ): Uri {
        val targetString = target.toString()
        if (SafRoutingPolicy.isMediaStoreCollection(targetString)) {
            return writeMediaStore(target, staged, displayName, mimeType, isCancelled)
        }
        if (SafRoutingPolicy.isTreeUri(targetString)) {
            return writeTreeFile(target, staged, displayName, mimeType, isCancelled)
        }
        // An existing document cannot be restored once `"wt"` truncates it, so
        // honor cancellation only before the stream is opened, then finish the
        // copy instead of leaving the user's document half written.
        writeDocument(target, staged, isCancelled, abortable = false)
        return target
    }

    /**
     * Creates one child document inside a SAF output tree (the
     * `OpenDocumentTree` result used on API 26-28 or for a custom folder).
     */
    private fun writeTreeFile(
        tree: Uri,
        staged: File,
        displayName: String,
        mimeType: String,
        isCancelled: () -> Boolean,
    ): Uri {
        val directory = DocumentFile.fromTreeUri(context, tree)
            ?: throw IOException("cannot open output tree: $tree")
        if (!directory.isDirectory) {
            throw IOException("output target is not a directory: $tree")
        }
        if (isCancelled()) {
            throw CancellationException("write-back cancelled")
        }
        val document = directory.createFile(mimeType, displayName)
            ?: throw IOException("cannot create $displayName in $tree")
        try {
            writeDocument(document.uri, staged, isCancelled, abortable = true)
        } catch (error: Throwable) {
            // Never leave a half-written child behind, and never let a failed
            // cleanup replace the original write error.
            try {
                if (!document.delete()) {
                    error.addSuppressed(
                        IOException("cannot delete partially written document: ${document.uri}"),
                    )
                }
            } catch (cleanup: Throwable) {
                error.addSuppressed(cleanup)
            }
            throw error
        }
        return document.uri
    }

    /** Writes every staged file into a target tree and returns the new URIs. */
    fun writeDirectory(
        tree: Uri,
        files: List<File>,
        mimeTypeFor: (File) -> String,
        isCancelled: () -> Boolean = { false },
    ): List<Uri> {
        val directory = DocumentFile.fromTreeUri(context, tree)
            ?: throw IOException("cannot open output tree: $tree")
        if (!directory.isDirectory) {
            throw IOException("output target is not a directory: $tree")
        }
        // A tree write is many visible documents, not one atomic replace: if
        // frame N fails (or the job is cancelled) every earlier document must
        // be deleted so the output tree never keeps a partial frame sequence.
        val guard = RollbackGuard<DocumentFile> { document ->
            if (!document.delete()) {
                throw IOException("cannot delete partially written document: ${document.uri}")
            }
        }
        return guard.guarding {
            files.map { file ->
                if (isCancelled()) {
                    throw CancellationException("write-back cancelled")
                }
                val document = guard.track(
                    directory.createFile(mimeTypeFor(file), file.name)
                        ?: throw IOException("cannot create ${file.name} in $tree"),
                )
                writeDocument(document.uri, file, isCancelled, abortable = true)
                document.uri
            }
        }
    }

    private fun writeDocument(
        target: Uri,
        staged: File,
        isCancelled: () -> Boolean,
        abortable: Boolean,
    ) {
        if (isCancelled()) {
            throw CancellationException("write-back cancelled")
        }
        val output = resolver.openOutputStream(target, "wt")
            ?: throw IOException("cannot open output stream for $target")
        output.use { sink ->
            staged.inputStream().use { source ->
                val buffer = ByteArray(COPY_BUFFER_SIZE)
                while (true) {
                    // Only newly created documents (tree frames, pending
                    // MediaStore rows) can be rolled back, so only they are
                    // aborted mid-copy; an existing document is finished once
                    // it has been truncated.
                    if (abortable && isCancelled()) {
                        throw CancellationException("write-back cancelled")
                    }
                    val read = source.read(buffer)
                    if (read < 0) break
                    sink.write(buffer, 0, read)
                }
                sink.flush()
            }
        }
    }

    private fun isMediaStoreCollection(uri: Uri): Boolean =
        SafRoutingPolicy.isMediaStoreCollection(uri.toString())

    private fun writeMediaStore(
        collection: Uri,
        staged: File,
        displayName: String,
        mimeType: String,
        isCancelled: () -> Boolean,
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
            writeDocument(item, staged, isCancelled, abortable = true)
            val published = ContentValues().apply {
                put(MediaStore.MediaColumns.IS_PENDING, 0)
            }
            val updated = resolver.update(item, published, null, null)
            if (updated != 1) {
                throw IOException("failed to publish MediaStore item $item")
            }
        } catch (error: Throwable) {
            // Never leave a half-written pending row behind, and never let a
            // cleanup failure replace the original publication error.
            try {
                resolver.delete(item, null, null)
            } catch (cleanup: Throwable) {
                error.addSuppressed(cleanup)
            }
            throw error
        }
        return item
    }

    private companion object {
        const val COPY_BUFFER_SIZE = 64 * 1024
    }
}
