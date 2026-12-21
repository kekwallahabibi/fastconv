package com.fastconv.android.data

import android.content.Context
import java.io.File
import java.io.IOException
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/** Where a breadcrumb came from; the exported report groups by this label. */
enum class BreadcrumbCategory {
    CONVERSION,
    SETTINGS,
    APP,
    BENCHMARK,
    DIAGNOSTICS,
    ;
}

/**
 * One timestamped diagnostic event. [event] and [detail] are short, sanitized
 * summaries only: callers pass operation kinds, parameter summaries without
 * file contents, and results/errors - never file bytes, URIs or display names.
 */
data class Breadcrumb(
    val timestampEpochMs: Long,
    val category: BreadcrumbCategory,
    val event: String,
    val detail: String,
)

/** Sink injected into producers (history, settings, service, benchmark). */
fun interface BreadcrumbSink {
    fun record(category: BreadcrumbCategory, event: String, detail: String)
}

/**
 * Field sanitizing and tab-separated line escaping for the persisted log.
 * Pure JVM logic so the bounded-log contract is unit-testable without Android.
 */
object BreadcrumbText {

    /** Replaces control characters with spaces, trims, and caps the length. */
    fun sanitize(value: String, maxChars: Int): String {
        require(maxChars > 0) { "maxChars must be positive" }
        val builder = StringBuilder(minOf(value.length, maxChars))
        for (char in value) {
            if (builder.length >= maxChars) break
            builder.append(if (char < ' ' || char == '\u007f') ' ' else char)
        }
        return builder.toString().trim()
    }

    /** Escapes one field so an embedded tab or newline can never forge a line. */
    fun escapeField(value: String): String = buildString(value.length) {
        for (char in value) {
            when (char) {
                '\\' -> append("\\\\")
                '\t' -> append("\\t")
                '\n' -> append("\\n")
                '\r' -> append("\\r")
                else -> append(char)
            }
        }
    }

    fun unescapeField(value: String): String = buildString(value.length) {
        var index = 0
        while (index < value.length) {
            val char = value[index]
            if (char == '\\' && index + 1 < value.length) {
                when (value[index + 1]) {
                    't' -> append('\t')
                    'n' -> append('\n')
                    'r' -> append('\r')
                    '\\' -> append('\\')
                    else -> append(value[index + 1])
                }
                index += 2
            } else {
                append(char)
                index += 1
            }
        }
    }

    fun encodeLine(breadcrumb: Breadcrumb): String = listOf(
        breadcrumb.timestampEpochMs.toString(),
        breadcrumb.category.name,
        escapeField(breadcrumb.event),
        escapeField(breadcrumb.detail),
    ).joinToString("\t")

    /** Decodes one persisted line, or null for a malformed/foreign line. */
    fun decodeLine(line: String): Breadcrumb? {
        val parts = line.split('\t')
        if (parts.size != 4) return null
        val timestamp = parts[0].toLongOrNull() ?: return null
        val category = BreadcrumbCategory.entries.firstOrNull { it.name == parts[1] } ?: return null
        return Breadcrumb(
            timestampEpochMs = timestamp,
            category = category,
            event = sanitize(unescapeField(parts[2]), BreadcrumbStore.MAX_EVENT_CHARS),
            detail = sanitize(unescapeField(parts[3]), BreadcrumbStore.MAX_DETAIL_CHARS),
        )
    }
}

/** Bounded in-memory ring: oldest entries fall out first, never grows past [capacity]. */
class BreadcrumbRingBuffer(private val capacity: Int = BreadcrumbStore.DEFAULT_CAPACITY) {

    init {
        require(capacity > 0) { "capacity must be positive" }
    }

    private val lock = Any()
    private val entries = ArrayDeque<Breadcrumb>()

    // Size is published from inside the same critical section as every
    // mutation: reading it after releasing the lock would let two callers
    // assign 1 and 2 in the wrong order and leave a stale count visible.
    private val mutableSize = MutableStateFlow(0)

    /** Number of entries currently held, updated under [lock]. */
    val size: StateFlow<Int> = mutableSize.asStateFlow()

    fun add(breadcrumb: Breadcrumb) {
        synchronized(lock) {
            entries.addLast(breadcrumb)
            while (entries.size > capacity) entries.removeFirst()
            mutableSize.value = entries.size
        }
    }

    /** Replaces the buffer with [recovered] followed by current entries, capped. */
    fun restore(recovered: List<Breadcrumb>) {
        synchronized(lock) {
            val merged = (recovered + entries).takeLast(capacity)
            entries.clear()
            entries.addAll(merged)
            mutableSize.value = entries.size
        }
    }

    /**
     * Drops oldest entries until the encoded lines fit [maxBytes] (keeps at
     * least one) and returns that exact byte-trimmed snapshot. Trimming and
     * capturing happen under one lock so a concurrent [add] can never slip an
     * untrimmed entry into the persisted snapshot.
     */
    fun trimmedSnapshot(maxBytes: Int, encode: (Breadcrumb) -> String): List<Breadcrumb> {
        fun encodedBytes(breadcrumb: Breadcrumb): Int =
            encode(breadcrumb).toByteArray(Charsets.UTF_8).size + 1
        synchronized(lock) {
            var bytes = entries.sumOf { encodedBytes(it) }
            while (entries.size > 1 && bytes > maxBytes) {
                val removed = entries.removeFirst()
                bytes -= encodedBytes(removed)
            }
            mutableSize.value = entries.size
            return entries.toList()
        }
    }

    fun snapshot(): List<Breadcrumb> = synchronized(lock) { entries.toList() }
}

/**
 * App-level breadcrumb store: a bounded ring buffer persisted to internal
 * storage ([directory]/breadcrumbs.log) with rotation by byte budget - the
 * oldest entries are dropped, the file never grows without bound.
 *
 * [record] only touches memory synchronously and launches the disk write on
 * [scope] (IO), so callers on the main thread never block on log I/O
 * (R-ANDROID-02). Writes are serialized by [persistMutex] and published by
 * writing a uniquely named temp file and renaming it over the log, so a
 * crash mid-write leaves the previous log intact.
 */
class BreadcrumbStore(
    private val directory: File,
    private val capacity: Int = DEFAULT_CAPACITY,
    private val maxBytes: Int = DEFAULT_MAX_BYTES,
    private val clock: () -> Long = System::currentTimeMillis,
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO),
) : BreadcrumbSink {

    private val ring = BreadcrumbRingBuffer(capacity)
    private val persistMutex = Mutex()

    @Volatile
    private var loaded = false

    private val tempSequence = AtomicLong(0)
    private val failures = AtomicLong(0)

    /** Number of breadcrumbs currently held, for the diagnostics card. */
    val count: StateFlow<Int> = ring.size

    /** Failed persisted writes; surfaced in the exported report, never silent. */
    val persistFailureCount: Long get() = failures.get()

    init {
        require(capacity > 0) { "capacity must be positive" }
        require(maxBytes >= MIN_MAX_BYTES) { "maxBytes must be at least $MIN_MAX_BYTES" }
    }

    override fun record(category: BreadcrumbCategory, event: String, detail: String) {
        ring.add(
            Breadcrumb(
                timestampEpochMs = clock(),
                category = category,
                event = BreadcrumbText.sanitize(event, MAX_EVENT_CHARS),
                detail = BreadcrumbText.sanitize(detail, MAX_DETAIL_CHARS),
            ),
        )
        scope.launch { persistQuietly() }
    }

    /** Records and persists inline; for tests and callers already on IO. */
    suspend fun recordAndPersist(category: BreadcrumbCategory, event: String, detail: String) {
        ring.add(
            Breadcrumb(
                timestampEpochMs = clock(),
                category = category,
                event = BreadcrumbText.sanitize(event, MAX_EVENT_CHARS),
                detail = BreadcrumbText.sanitize(detail, MAX_DETAIL_CHARS),
            ),
        )
        persistMutex.withLock { persistLocked() }
    }

    /** Loads the persisted log once; later calls are no-ops. */
    suspend fun load() {
        persistMutex.withLock { loadLocked() }
    }

    /** Rewrites the persisted log from the in-memory ring. */
    suspend fun persistNow() {
        persistMutex.withLock { persistLocked() }
    }

    fun snapshot(): List<Breadcrumb> = ring.snapshot()

    private suspend fun persistQuietly() {
        try {
            persistMutex.withLock { persistLocked() }
        } catch (cancellation: CancellationException) {
            throw cancellation
        } catch (_: Exception) {
            // Diagnostics must never crash the operation it describes; the
            // failure is counted and reported in the export instead.
            failures.incrementAndGet()
        }
    }

    private val logFile: File get() = File(directory, FILE_NAME)

    private fun persistLocked() {
        loadLocked()
        // One ring operation: the snapshot written is exactly the byte-trimmed
        // one, so a concurrent record() cannot enter the file untrimmed.
        val snapshot = ring.trimmedSnapshot(maxBytes) { BreadcrumbText.encodeLine(it) }
        if (!directory.isDirectory && !directory.mkdirs()) {
            throw IOException("cannot create breadcrumb directory: $directory")
        }
        val text = snapshot.joinToString(separator = "\n", postfix = "\n") {
            BreadcrumbText.encodeLine(it)
        }
        // Unique temp inside the same directory: rename within one filesystem
        // is atomic, so readers (including the next process) see either the
        // whole old log or the whole new one.
        val temp = File(directory, "breadcrumbs-${tempSequence.incrementAndGet()}.tmp")
        try {
            temp.writeText(text)
            if (!temp.renameTo(logFile)) {
                throw IOException("cannot publish breadcrumb log: $logFile")
            }
        } catch (failure: Exception) {
            if (temp.exists()) temp.delete()
            throw failure
        }
    }

    private fun loadLocked() {
        if (loaded) return
        val file = logFile
        if (!file.isFile) {
            loaded = true
            return
        }
        val recovered = ArrayDeque<Breadcrumb>(capacity)
        // Read at most the byte budget: our own writes never exceed it, so a
        // larger file is corrupt/foreign and a single newline-free line must
        // not be materialized unbounded before the caps apply.
        for (line in readCappedText(file, maxBytes).lineSequence()) {
            val parsed = BreadcrumbText.decodeLine(line) ?: continue
            recovered.addLast(parsed)
            while (recovered.size > capacity) recovered.removeFirst()
        }
        ring.restore(recovered.toList())
        loaded = true
        // Stale temp files from a crashed write are still private bounded
        // litter; clear them so repeated crashes cannot accumulate files.
        directory.listFiles()?.forEach { candidate ->
            if (candidate.name.startsWith("breadcrumbs-") && candidate.name.endsWith(".tmp")) {
                candidate.delete()
            }
        }
    }

    /** Reads at most [limit] bytes of [file] as UTF-8 (the tail is discarded). */
    private fun readCappedText(file: File, limit: Int): String {
        val buffer = ByteArray(limit)
        var total = 0
        file.inputStream().use { stream ->
            while (total < buffer.size) {
                val read = stream.read(buffer, total, buffer.size - total)
                if (read <= 0) break
                total += read
            }
        }
        return String(buffer, 0, total, Charsets.UTF_8)
    }

    companion object {
        const val DEFAULT_CAPACITY = 200
        const val DEFAULT_MAX_BYTES = 64 * 1024
        const val MAX_EVENT_CHARS = 80
        const val MAX_DETAIL_CHARS = 240
        const val FILE_NAME = "breadcrumbs.log"

        private const val MIN_MAX_BYTES = 1024

        @Volatile
        private var instance: BreadcrumbStore? = null

        /** Process-wide store under the app-private `crash-reports` directory. */
        fun get(context: Context): BreadcrumbStore =
            instance ?: synchronized(this) {
                instance ?: BreadcrumbStore(File(context.applicationContext.filesDir, "crash-reports"))
                    .also { instance = it }
            }
    }
}
