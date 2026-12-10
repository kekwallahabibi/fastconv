package com.fastconv.android

import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream

/** Thrown when staged bytes would exceed the transaction's byte budget. */
class StagingLimitExceededException(
    val maxStagedBytes: Long,
) : IOException("staging byte budget exceeded (max $maxStagedBytes bytes)")

/**
 * Owns one job's staging directory: exclusive file/directory creation, a hard
 * byte budget for streamed copies, cancellation checks while copying, and an
 * explicit [commit] that runs the write-back only after the native call
 * succeeded. [close] always removes the staging tree recursively, so a job that
 * fails, is cancelled, or never commits leaves nothing behind.
 *
 * A SAF target cannot be updated atomically across providers; the transaction
 * still guarantees that the target is only touched after the native conversion
 * succeeded (never pre-truncated) and that partial staging is always discarded.
 */
class AtomicStagingTransaction(
    val stagingRoot: File,
    private val maxStagedBytes: Long,
    private val isCancelled: () -> Boolean = { false },
) : AutoCloseable {

    private var committed = false
    private var closed = false
    private var copiedBytes = 0L
    private val stagedEntries = mutableListOf<File>()

    init {
        require(maxStagedBytes > 0L) { "maxStagedBytes must be positive" }
        val parent = stagingRoot.parentFile
        if (parent != null && !parent.isDirectory && !parent.mkdirs()) {
            throw IOException("cannot create staging parent directory: $parent")
        }
        if (!stagingRoot.mkdir()) {
            throw IOException("staging directory already exists or cannot be created: $stagingRoot")
        }
    }

    val isCommitted: Boolean get() = committed

    /** Creates a new staging file; fails if the name is already taken. */
    fun stageFile(name: String): File {
        checkOpen()
        val file = File(stagingRoot, requireSimpleName(name))
        if (!file.createNewFile()) {
            throw IOException("staging file already exists: $file")
        }
        stagedEntries += file
        return file
    }

    /** Creates a new staging directory; fails if the name is already taken. */
    fun stageDirectory(name: String): File {
        checkOpen()
        val directory = File(stagingRoot, requireSimpleName(name))
        if (!directory.mkdir()) {
            throw IOException("staging directory already exists or cannot be created: $directory")
        }
        stagedEntries += directory
        return directory
    }

    /**
     * Streams [input] into [target] in bounded chunks, enforcing the byte budget
     * and polling cancellation between chunks. The caller keeps ownership of
     * [input]; [target] must have been created by [stageFile].
     */
    fun copyInto(input: InputStream, target: File) {
        checkOpen()
        require(stagedEntries.any { it == target }) { "target was not created by this transaction: $target" }
        val buffer = ByteArray(COPY_BUFFER_SIZE)
        FileOutputStream(target, /* append = */ true).use { output ->
            while (true) {
                if (isCancelled()) {
                    throw CancellationException("staging copy cancelled")
                }
                val read = input.read(buffer)
                if (read < 0) break
                if (read == 0) continue
                copiedBytes += read
                if (copiedBytes > maxStagedBytes) {
                    throw StagingLimitExceededException(maxStagedBytes)
                }
                output.write(buffer, 0, read)
            }
            output.flush()
        }
    }

    /** Total bytes currently on disk under the staging root. */
    fun stagedBytes(): Long = stagedEntries.sumOf { entry ->
        if (entry.isDirectory) {
            entry.walkTopDown().filter { it.isFile }.sumOf { it.length() }
        } else {
            entry.length()
        }
    }

    /**
     * Runs [writeBack] exactly once, after the native operation succeeded. A
     * failed write-back leaves the transaction uncommitted, so [close] still
     * performs the rollback.
     */
    fun commit(writeBack: () -> Unit) {
        checkOpen()
        check(!committed) { "staging transaction already committed" }
        if (isCancelled()) {
            throw CancellationException("staging commit cancelled")
        }
        val bytes = stagedBytes()
        if (bytes > maxStagedBytes) {
            throw StagingLimitExceededException(maxStagedBytes)
        }
        writeBack()
        committed = true
    }

    override fun close() {
        if (closed) return
        closed = true
        val existed = stagingRoot.exists()
        val removed = stagingRoot.deleteRecursively()
        // After commit the output is already published: a cleanup failure must
        // not turn a successful conversion into a failure. The staging root
        // lives in the cache directory, so the OS reclaims it anyway. Before
        // commit the rollback is the only cleanup, so its failure must surface.
        if (!committed && existed && !removed && stagingRoot.exists()) {
            throw IOException("failed to clean staging directory: $stagingRoot")
        }
    }

    private fun checkOpen() {
        check(!closed) { "staging transaction is closed" }
    }

    private fun requireSimpleName(name: String): String {
        require(name.isNotBlank()) { "staging entry name must not be blank" }
        require(name != "." && name != "..") { "staging entry name must not be a dot entry: $name" }
        require('/' !in name && '\\' !in name && '\u0000' !in name) {
            "staging entry name must be a single path segment: $name"
        }
        return name
    }

    companion object {
        /** 64 KiB: matches typical SAF pipe buffers and keeps RSS flat. */
        const val COPY_BUFFER_SIZE = 64 * 1024
    }
}
