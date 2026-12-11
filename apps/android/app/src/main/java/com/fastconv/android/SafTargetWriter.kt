package com.fastconv.android

import android.content.ContentResolver
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.documentfile.provider.DocumentFile
import com.fastconv.android.data.CollisionStrategy
import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.IOException
import java.util.Locale

/** A published document plus the exact number of bytes written into it. */
data class WrittenDocument(
    val uri: Uri,
    val sizeBytes: Long,
    /** Actual provider-side name; AUTO_NUMBER/MediaStore may have changed it. */
    val displayName: String? = null,
)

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
    /** Source documents that must never be an OVERWRITE candidate. */
    private val protectedUris: Set<String> = emptySet(),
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
        return WrittenDocument(target, written, displayName)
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
            // Match like the AUTO_NUMBER path does: providers backed by FAT /
            // case-insensitive storage treat "IMG.PNG" and "img.png" as one
            // document, so an exact comparison would attempt a doomed create.
            val matches = existing.filter {
                it.isFile && it.name?.equals(resolved, ignoreCase = true) == true
            }
            chooseOverwriteTarget(matches, resolved, tree)?.also(::requireNotSource)
        } else {
            null
        }
        if (overwriteTarget == null) {
            val document = directory.createFile(mimeType, resolved)
                ?: throw IOException("cannot create $resolved in $tree")
            try {
                val written = writeDocument(document.uri, staged, isCancelled, abortable = true)
                return WrittenDocument(document.uri, written, resolved)
            } catch (error: Throwable) {
                // Never leave a half-written child behind, and never let a
                // failed cleanup replace the original write error.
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
        }
        // OVERWRITE: finish the copy in a temporary sibling first. The old
        // document is only truncated/replaced after the new bytes are complete,
        // so a failed write never destroys the previous output.
        val nonce = System.nanoTime().toString(36)
        val temporary = directory.createFile(mimeType, "$resolved.tmp-$nonce")
            ?: throw IOException("cannot create a temporary file for $resolved in $tree")
        val originalName = overwriteTarget.name ?: resolved
        var originalRenamed = false
        var replaced = false
        try {
            val written = writeDocument(temporary.uri, staged, isCancelled, abortable = true)
            if (isCancelled()) throw CancellationException("write-back cancelled")
            if (!overwriteTarget.renameTo("$resolved.old-$nonce")) {
                throw IOException("cannot back up $resolved in $tree")
            }
            // TreeDocumentFile.renameTo mutates this handle's URI in place, so
            // the same handle now addresses the backup.
            originalRenamed = true
            if (!temporary.renameTo(resolved)) {
                throw IOException("cannot replace $resolved in $tree")
            }
            replaced = true
            if (!overwriteTarget.delete()) {
                // The new output is complete: a uniquely named leftover backup
                // is preferable to failing the conversion, and it can never
                // block the next run.
            }
            return WrittenDocument(temporary.uri, written, resolved)
        } catch (error: Throwable) {
            if (!replaced) {
                try {
                    if (!temporary.delete()) {
                        error.addSuppressed(
                            IOException("cannot delete temporary document ${temporary.uri}"),
                        )
                    }
                } catch (cleanup: Throwable) {
                    error.addSuppressed(cleanup)
                }
                if (originalRenamed) {
                    try {
                        if (!overwriteTarget.renameTo(originalName)) {
                            error.addSuppressed(IOException("cannot restore $originalName"))
                        }
                    } catch (cleanup: Throwable) {
                        error.addSuppressed(cleanup)
                    }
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
        // One listing for the whole batch: the previous code re-listed the
        // directory for every frame (O(N^2) binder IPC on a frame sequence).
        // The folded set keeps directories too: a same-named directory also
        // occupies the name for AUTO_NUMBER.
        val entries = directory.listFiles()
        // Keep every case variant: collapsing them by folded key would silently
        // pick one sibling by listing order.
        val existingByName = mutableMapOf<String, MutableList<DocumentFile>>()
        entries.filter { it.isFile }.forEach { document ->
            val name = document.name ?: return@forEach
            existingByName.getOrPut(name.lowercase(Locale.ROOT)) { mutableListOf() } += document
        }
        // Folded once and updated per frame: resolving against the growing raw
        // set re-lowercased it every time (O(N^2) for a frame sequence).
        val reservedLowercase = entries
            .mapNotNullTo(mutableSetOf()) { it.name?.lowercase(Locale.ROOT) }
        val nonce = System.nanoTime().toString(36)
        // OVERWRITE entries are written under a temporary name and swapped in
        // only after every frame was written, so a mid-batch failure keeps the
        // originals instead of leaving a mixed-generation sequence.
        val replacements = mutableListOf<Replacement>()
        // New, non-replacement documents. Kept as handles so the post-swap
        // rollback deletes the real documents (ContentResolver.delete refuses
        // SAF document URIs) and never touches a restored original.
        val plainCreated = mutableListOf<DocumentFile>()
        val written = guard.guarding {
            files.mapIndexed { index, file ->
                if (isCancelled()) {
                    throw CancellationException("write-back cancelled")
                }
                val resolved = OutputNaming.resolveFolded(
                    displayName = file.name,
                    existingLowercase = reservedLowercase,
                    strategy = collisionStrategy,
                ) ?: throw IOException("no free output name for ${file.name} in $tree")
                reservedLowercase += resolved.lowercase(Locale.ROOT)
                val existing = if (collisionStrategy == CollisionStrategy.OVERWRITE) {
                    chooseOverwriteTarget(
                        existingByName[resolved.lowercase(Locale.ROOT)].orEmpty(),
                        resolved,
                        tree,
                    )?.also(::requireNotSource)
                } else {
                    null
                }
                val createName = if (existing != null) "$resolved.tmp-$nonce-$index" else resolved
                val created = directory.createFile(mimeTypeFor(file), createName)
                    ?: throw IOException("cannot create $createName in $tree")
                guard.track(created)
                val bytes = writeDocument(created.uri, file, isCancelled, abortable = true)
                if (existing != null) {
                    // Keep the real handles: providers may alter the requested
                    // name (MIME suffix, de-duplication), so re-finding by name
                    // would miss the document or hit a leftover.
                    replacements += Replacement(
                        original = existing,
                        originalName = existing.name ?: resolved,
                        temporary = created,
                        finalName = resolved,
                        index = index,
                    )
                } else {
                    plainCreated += created
                }
                WrittenDocument(created.uri, bytes, resolved)
            }
        }
        if (replacements.isEmpty()) return written
        try {
            swapInReplacements(replacements, nonce, isCancelled)
        } catch (error: Throwable) {
            // The guard already returned successfully. The swap restored every
            // replaced original, so only the plain new documents are left to
            // delete - through their handles, never by stale URI.
            plainCreated.forEach { document ->
                try {
                    if (!document.delete()) {
                        error.addSuppressed(
                            IOException("cannot delete document ${document.uri}"),
                        )
                    }
                } catch (cleanup: Throwable) {
                    error.addSuppressed(cleanup)
                }
            }
            throw error
        }
        val replacementsByIndex = replacements.associateBy { it.index }
        return written.mapIndexed { index, document ->
            val replacement = replacementsByIndex[index] ?: return@mapIndexed document
            WrittenDocument(replacement.temporary.uri, document.sizeBytes, replacement.finalName)
        }
    }

    /**
     * A frame written to [temporary] that must replace [original] under
     * [finalName]. Both are the real [DocumentFile] handles from the listing
     * and from `createFile`, never names re-resolved through the provider.
     */
    private data class Replacement(
        val original: DocumentFile?,
        /** Name the original had before the backup rename (rollback target). */
        val originalName: String,
        val temporary: DocumentFile,
        val finalName: String,
        val index: Int,
    )

    /**
     * Renames each temporary frame over its original. Originals move to a
     * backup first and are deleted only after every swap succeeded, so a
     * failure restores them instead of destroying both generations.
     */
    private fun swapInReplacements(
        replacements: List<Replacement>,
        nonce: String,
        isCancelled: () -> Boolean,
    ) {
        // Pair each swapped frame with its backup (the renamed original).
        val swapped = mutableListOf<Pair<Replacement, DocumentFile?>>()
        try {
            for (replacement in replacements) {
                if (isCancelled()) throw CancellationException("write-back cancelled")
                var backup: DocumentFile? = null
                if (replacement.original != null) {
                    val backupName = "${replacement.finalName}.old-$nonce"
                    if (!replacement.original.renameTo(backupName)) {
                        throw IOException("cannot back up ${replacement.finalName}")
                    }
                    // renameTo updates the TreeDocumentFile URI in place.
                    backup = replacement.original
                }
                if (!replacement.temporary.renameTo(replacement.finalName)) {
                    // Hand this entry to the rollback below: it deletes the
                    // temporary and retries the backup restore, so a single
                    // failed restore never strands the original as `.old-*`.
                    if (backup != null) swapped += replacement to backup
                    throw IOException("cannot replace ${replacement.finalName}")
                }
                swapped += replacement to backup
            }
            // Last cancellation point before the backups are dropped: a cancel
            // accepted here still rolls back instead of reporting Completed.
            if (isCancelled()) throw CancellationException("write-back cancelled")
        } catch (error: Throwable) {
            // Roll the already-swapped frames back: delete the new document and
            // restore the original from its backup, checking every result.
            swapped.asReversed().forEach { (replacement, backup) ->
                try {
                    if (!replacement.temporary.delete()) {
                        error.addSuppressed(
                            IOException("cannot delete ${replacement.temporary.uri}"),
                        )
                    }
                } catch (cleanup: Throwable) {
                    error.addSuppressed(cleanup)
                }
                if (backup != null) {
                    try {
                        // Restore the name the original actually had, not the
                        // requested output name (they can differ by case).
                        if (!backup.renameTo(replacement.originalName)) {
                            error.addSuppressed(
                                IOException("cannot restore ${replacement.originalName}"),
                            )
                        }
                    } catch (cleanup: Throwable) {
                        error.addSuppressed(cleanup)
                    }
                }
            }
            // Unswapped temporaries (the failed one and any not reached) still
            // carry their own names.
            val rolledBack = swapped.mapTo(HashSet()) { it.first }
            replacements.filterNot { it in rolledBack }.forEach { replacement ->
                try {
                    if (!replacement.temporary.delete()) {
                        error.addSuppressed(
                            IOException("cannot delete ${replacement.temporary.uri}"),
                        )
                    }
                } catch (cleanup: Throwable) {
                    error.addSuppressed(cleanup)
                }
            }
            throw error
        }
        // Every replacement is in place: drop the backups. Best effort - a
        // uniquely named leftover must never fail a completed swap.
        swapped.forEach { (_, backup) ->
            try {
                backup?.delete()
            } catch (_: Exception) {
                // Nothing useful to report: the new output is already in place.
            }
        }
    }

    /**
     * Picks the document an OVERWRITE replaces: the exact name wins, a single
     * case-insensitive match is accepted, and several variants are rejected
     * instead of choosing by listing order.
     */
    private fun chooseOverwriteTarget(
        matches: List<DocumentFile>,
        resolved: String,
        tree: Uri,
    ): DocumentFile? {
        if (matches.isEmpty()) return null
        matches.firstOrNull { it.name == resolved }?.let { return it }
        if (matches.size > 1) {
            throw IOException("ambiguous case-insensitive output name $resolved in $tree")
        }
        return matches.single()
    }

    /** Never let OVERWRITE replace one of the job's own input documents. */
    private fun requireNotSource(document: DocumentFile) {
        val uri = document.uri.toString()
        if (protectedUris.any { source -> sameDocument(source, uri) }) {
            throw IOException("refusing to overwrite a source document: $uri")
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
        // Scope every query and insert to one relative path: MediaStore
        // uniqueness is per (relative path, display name), and a name-only
        // lookup would delete same-named files in unrelated subfolders.
        val relativePath = relativePathFor(collection)
        // Rows to replace, collected BEFORE the insert. Deleting by name after
        // publishing could match (and delete) the new row itself when the
        // provider had to de-duplicate the name.
        val overwriteRows = if (collisionStrategy == CollisionStrategy.OVERWRITE) {
            mediaStoreRows(collection, displayName, relativePath)
        } else {
            emptyList()
        }
        val resolvedName = when (collisionStrategy) {
            CollisionStrategy.AUTO_NUMBER -> OutputNaming.resolve(
                displayName = displayName,
                existingNames = existingMediaStoreNames(collection, relativePath),
                strategy = collisionStrategy,
            ) ?: throw IOException("no free MediaStore name for $displayName")

            CollisionStrategy.OVERWRITE -> displayName
        }
        val pending = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, resolvedName)
            put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
            put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
        }
        val item = resolver.insert(collection, pending)
            ?: throw IOException("MediaStore rejected the insert into $collection")
        val written = try {
            val copied = writeDocument(item, staged, isCancelled, abortable = true)
            // A cancel that arrived during the final chunk must not publish
            // the row (or delete the previous output below).
            if (isCancelled()) throw CancellationException("write-back cancelled")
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
            // above leaves the previous output untouched.
            overwriteRows.forEach { row ->
                try {
                    resolver.delete(row, null, null)
                } catch (_: Exception) {
                    // Best effort per row; keep deleting the others.
                }
            }
            // While the old row still existed the provider may have renamed
            // the fresh one to "name (1).ext". Restore the requested name now
            // that the old rows are gone.
            try {
                resolver.update(
                    item,
                    ContentValues().apply { put(MediaStore.MediaColumns.DISPLAY_NAME, resolvedName) },
                    null,
                    null,
                )
            } catch (_: Exception) {
                // Best effort: the output is complete, only its name may differ.
            }
        }
        return WrittenDocument(item, written, resolvedName)
    }

    /** Public directory MediaStore stores this collection under, with slash. */
    private fun relativePathFor(collection: Uri): String {
        val directory = when (collection) {
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI -> Environment.DIRECTORY_PICTURES
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI -> Environment.DIRECTORY_MOVIES
            MediaStore.Audio.Media.EXTERNAL_CONTENT_URI -> Environment.DIRECTORY_MUSIC
            else -> Environment.DIRECTORY_DOWNLOADS
        }
        return "$directory/"
    }

    /** Every row with [displayName] in [relativePath], as deletable item URIs. */
    private fun mediaStoreRows(collection: Uri, displayName: String, relativePath: String): List<Uri> {
        val rows = mutableListOf<Uri>()
        try {
            resolver.query(
                collection,
                arrayOf(MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DISPLAY_NAME),
                "${MediaStore.MediaColumns.RELATIVE_PATH} = ?",
                arrayOf(relativePath),
                null,
            )?.use { cursor ->
                val idColumn = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns._ID)
                val nameColumn = cursor.getColumnIndexOrThrow(MediaStore.MediaColumns.DISPLAY_NAME)
                while (cursor.moveToNext()) {
                    // SQLite's = is case-sensitive while the backing storage is
                    // not: match in Kotlin so "Photo.PNG" is replaced by
                    // "photo.png".
                    if (cursor.getString(nameColumn)?.equals(displayName, ignoreCase = true) == true) {
                        rows += Uri.withAppendedPath(collection, cursor.getString(idColumn))
                    }
                }
            } ?: throw IOException("MediaStore returned no cursor for $collection")
        } catch (error: IllegalArgumentException) {
            // A failed lookup must not be mistaken for "nothing to replace":
            // the caller would publish a duplicate and report an overwrite.
            throw IOException("cannot list MediaStore rows in $collection", error)
        } catch (error: SecurityException) {
            throw IOException("cannot list MediaStore rows in $collection", error)
        }
        return rows
    }

    /**
     * Every display name already present in [collection], read with one binder
     * query instead of one query per numbered candidate. The result contains
     * the base name too, so [OutputNaming.resolve] sees an existing
     * `photo.png` and not only its numbered variants. A provider that cannot
     * list the collection fails the write instead of guessing that a name is
     * free (which would overwrite an existing output).
     */
    private fun existingMediaStoreNames(collection: Uri, relativePath: String): Set<String> {
        val names = mutableSetOf<String>()
        try {
            resolver.query(
                collection,
                arrayOf(MediaStore.MediaColumns.DISPLAY_NAME),
                "${MediaStore.MediaColumns.RELATIVE_PATH} = ?",
                arrayOf(relativePath),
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

    private companion object {
        const val COPY_BUFFER_SIZE = 64 * 1024
    }
}
