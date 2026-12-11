package com.fastconv.android

import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import androidx.documentfile.provider.DocumentFile
import com.fastconv.android.data.CollisionStrategy
import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.IOException

/** A published document plus the exact number of bytes written into it. */
data class WrittenDocument(val uri: Uri, val sizeBytes: Long)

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
 * [CollisionStrategy] is applied here, at the commit boundary, because this is
 * the only place that knows the target's existing names: AUTO_NUMBER picks the
 * first free `name (n).ext`, OVERWRITE replaces the existing document. For
 * MediaStore the overwrite happens only after the new row was fully written
 * and published, so a failed write never destroys the previous output.
 *
 * Every copy polls [isCancelled] so a cancel accepted by the coordinator stops
 * publication; directory writes roll back the documents they already created.
 */
internal class SafTargetWriter(
    private val context: Context,
    private val collisionStrategy: CollisionStrategy = CollisionStrategy.AUTO_NUMBER,
) {

    private val resolver: ContentResolver get() = context.contentResolver

    /** Writes one staged file and returns the URI that now holds the result. */
    fun writeFile(
        target: Uri,
        staged: File,
        displayName: String,
        mimeType: String,
        isCancelled: () -> Boolean = { false },
    ): WrittenDocument {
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
        val written = writeDocument(target, staged, isCancelled, abortable = false)
        return WrittenDocument(target, written)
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
    ): WrittenDocument {
        val directory = outputDirectory(tree)
        if (isCancelled()) {
            throw CancellationException("write-back cancelled")
        }
        val existing = directory.listFiles()
        val resolved = OutputNaming.resolve(
            displayName = displayName,
            existingNames = existing.mapNotNull { it.name }.toSet(),
            strategy = collisionStrategy,
        ) ?: throw IOException("no free output name for $displayName in $tree")
        val overwriteTarget = if (collisionStrategy == CollisionStrategy.OVERWRITE) {
            existing.firstOrNull { it.name == resolved }
        } else {
            null
        }
        val document = overwriteTarget
            ?: directory.createFile(mimeType, resolved)
            ?: throw IOException("cannot create $resolved in $tree")
        try {
            // Reusing an existing document cannot be rolled back (it was
            // already truncated), so only a freshly created one is abortable.
            val written = writeDocument(
                document.uri,
                staged,
                isCancelled,
                abortable = overwriteTarget == null,
            )
            return WrittenDocument(document.uri, written)
        } catch (error: Throwable) {
            // Never leave a half-written child behind, and never let a failed
            // cleanup replace the original write error.
            if (overwriteTarget == null) {
                try {
                    if (!document.delete()) {
                        error.addSuppressed(
                            IOException("cannot delete partially written document: ${document.uri}"),
                        )
                    }
                } catch (cleanup: Throwable) {
                    error.addSuppressed(cleanup)
                }
            }
            throw error
        }
    }

    /** Writes every staged file into a target tree and returns the new URIs. */
    fun writeDirectory(
        tree: Uri,
        files: List<File>,
        mimeTypeFor: (File) -> String,
        isCancelled: () -> Boolean = { false },
    ): List<WrittenDocument> {
        val directory = outputDirectory(tree)
        // A tree write is many visible documents, not one atomic replace: if
        // frame N fails (or the job is cancelled) every earlier document must
        // be deleted so the output tree never keeps a partial frame sequence.
        val guard = RollbackGuard<DocumentFile> { document ->
            if (!document.delete()) {
                throw IOException("cannot delete partially written document: ${document.uri}")
            }
        }
        val reservedNames = directory.listFiles().mapNotNull { it.name }.toMutableSet()
        return guard.guarding {
            files.map { file ->
                if (isCancelled()) {
                    throw CancellationException("write-back cancelled")
                }
                val resolved = OutputNaming.resolve(
                    displayName = file.name,
                    existingNames = reservedNames,
                    strategy = collisionStrategy,
                ) ?: throw IOException("no free output name for ${file.name} in $tree")
                reservedNames += resolved
                val overwriteTarget = if (collisionStrategy == CollisionStrategy.OVERWRITE) {
                    directory.findFile(resolved)
                } else {
                    null
                }
                val created = overwriteTarget
                    ?: directory.createFile(mimeTypeFor(file), resolved)
                    ?: throw IOException("cannot create $resolved in $tree")
                // An overwritten document already existed and must survive a
                // later rollback; only newly created ones are tracked.
                val document = if (overwriteTarget != null) created else guard.track(created)
                val written = writeDocument(
                    document.uri,
                    file,
                    isCancelled,
                    abortable = overwriteTarget == null,
                )
                WrittenDocument(document.uri, written)
            }
        }
    }

    private fun outputDirectory(tree: Uri): DocumentFile {
        val directory = DocumentFile.fromTreeUri(context, tree)
            ?: throw IOException("cannot open output tree: $tree")
        if (!directory.isDirectory) {
            throw IOException("output target is not a directory: $tree")
        }
        return directory
    }

    /** Copies [staged] into [target] and returns the number of bytes written. */
    private fun writeDocument(
        target: Uri,
        staged: File,
        isCancelled: () -> Boolean,
        abortable: Boolean,
    ): Long {
        if (isCancelled()) {
            throw CancellationException("write-back cancelled")
        }
        val output = resolver.openOutputStream(target, "wt")
            ?: throw IOException("cannot open output stream for $target")
        output.use { sink ->
            staged.inputStream().use { source ->
                val buffer = ByteArray(COPY_BUFFER_SIZE)
                var copied = 0L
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
                    copied += read
                }
                sink.flush()
                return copied
            }
        }
    }

    private fun writeMediaStore(
        collection: Uri,
        staged: File,
        displayName: String,
        mimeType: String,
        isCancelled: () -> Boolean,
    ): WrittenDocument {
        // Below API 29 a MediaStore insert needs WRITE_EXTERNAL_STORAGE, which
        // this app does not request (and scoped storage makes unnecessary).
        // Fail with a typed error instead of a SecurityException at write time;
        // the caller's SAF document target keeps working on every API level.
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            throw FastconvFailure.Unsupported(
                "MediaStore output requires Android 10 (API 29) or newer; choose a document target instead",
            )
        }
        val resolvedName = when (collisionStrategy) {
            CollisionStrategy.AUTO_NUMBER -> OutputNaming.resolve(
                displayName = displayName,
                existingNames = existingMediaStoreNames(collection),
                strategy = collisionStrategy,
            ) ?: throw IOException("no free MediaStore name for $displayName")

            CollisionStrategy.OVERWRITE -> displayName
        }
        val pending = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, resolvedName)
            put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val item = resolver.insert(collection, pending)
            ?: throw IOException("MediaStore rejected the insert into $collection")
        val written = try {
            val copied = writeDocument(item, staged, isCancelled, abortable = true)
            val published = ContentValues().apply {
                put(MediaStore.MediaColumns.IS_PENDING, 0)
            }
            val updated = resolver.update(item, published, null, null)
            if (updated != 1) {
                throw IOException("failed to publish MediaStore item $item")
            }
            copied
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
        if (collisionStrategy == CollisionStrategy.OVERWRITE) {
            // Only after the replacement is safely published: a failed write
            // above leaves the previous output untouched. This cleanup runs
            // outside the publication try/catch so a provider failure while
            // deleting stale rows can never delete the new output row.
            try {
                deleteMediaStoreRowsExcept(collection, resolvedName, keep = item)
            } catch (_: Exception) {
                // Best effort: the new output is already complete and visible,
                // stale rows are only cosmetic duplicates.
            }
        }
        return WrittenDocument(item, written)
    }

    /**
     * Every display name already present in [collection], read with one binder
     * query instead of one query per numbered candidate. The result contains
     * the base name too, so [OutputNaming.resolve] sees an existing
     * `photo.png` and not only its numbered variants. A provider that cannot
     * list the collection fails the write instead of guessing that a name is
     * free (which would overwrite an existing output).
     */
    private fun existingMediaStoreNames(collection: Uri): Set<String> {
        val names = mutableSetOf<String>()
        try {
            resolver.query(
                collection,
                arrayOf(MediaStore.MediaColumns.DISPLAY_NAME),
                null,
                null,
                null,
            )?.use { cursor ->
                val column = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DISPLAY_NAME)
                while (cursor.moveToNext()) {
                    cursor.getString(column)?.takeIf { it.isNotBlank() }?.let(names::add)
                }
            } ?: throw IOException("MediaStore returned no cursor for $collection")
        } catch (error: IllegalArgumentException) {
            throw IOException("cannot list MediaStore names in $collection", error)
        } catch (error: SecurityException) {
            throw IOException("cannot list MediaStore names in $collection", error)
        }
        return names
    }

    private fun deleteMediaStoreRowsExcept(collection: Uri, displayName: String, keep: Uri) {
        val keepId = keep.lastPathSegment
        try {
            resolver.query(
                collection,
                arrayOf(MediaStore.MediaColumns._ID),
                "${MediaStore.MediaColumns.DISPLAY_NAME} = ?",
                arrayOf(displayName),
                null,
            )?.use { cursor ->
                val idColumn = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns._ID)
                while (cursor.moveToNext()) {
                    val id = cursor.getString(idColumn)
                    if (id == keepId) continue
                    val row = Uri.withAppendedPath(collection, id)
                    resolver.delete(row, null, null)
                }
            }
        } catch (_: IllegalArgumentException) {
            // Nothing to clean up when the collection cannot be queried.
        }
    }

    private companion object {
        const val COPY_BUFFER_SIZE = 64 * 1024
    }
}
