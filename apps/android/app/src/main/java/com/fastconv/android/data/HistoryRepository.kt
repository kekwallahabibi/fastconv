package com.fastconv.android.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import java.io.IOException
import java.util.UUID
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.receiveAsFlow

/**
 * Persisted recent-conversions history with a hard entry cap.
 *
 * Entries are stored newest-first in a single preferences string (see
 * [HistoryCodec]); every mutation re-reads and rewrites the whole list inside
 * one `edit`, so concurrent records can never lose each other or exceed
 * [maxEntries].
 */
class HistoryRepository(
    private val dataStore: DataStore<Preferences>,
    private val maxEntries: Int = DEFAULT_MAX_ENTRIES,
    private val newId: () -> String = { UUID.randomUUID().toString() },
    private val clock: () -> Long = System::currentTimeMillis,
) {

    init {
        require(maxEntries > 0) { "maxEntries must be positive" }
    }

    /** Called by [HistoryRecorder] when a best-effort write failed. */
    internal fun reportWriteFailure() {
        _writeFailures.trySend(Unit)
    }

    val entries: Flow<List<HistoryEntry>> = dataStore.data
        .catch { failure ->
            if (failure is IOException) {
                emit(emptyPreferences())
            } else {
                throw failure
            }
        }
        .map { preferences ->
            HistoryCodec.decode(preferences[HISTORY_KEY]).take(maxEntries)
        }

    /** Creates an entry stamped now; the caller supplies the conversion facts. */
    fun newEntry(
        displayName: String,
        mimeType: String,
        outputUris: List<String>,
        sourceFormat: String? = null,
        targetFormat: String? = null,
        sourceSizeBytes: Long? = null,
        outputSizeBytes: Long? = null,
        /** Folder that received the outputs, when the target was a SAF tree. */
        outputFolderUri: String? = null,
    ): HistoryEntry {
        val clean = outputUris.filter { it.isNotBlank() }
        return HistoryEntry(
            id = newId(),
            timestampMillis = clock(),
            displayName = displayName,
            mimeType = mimeType,
            // One frame-extraction outcome can carry thousands of URIs; the
            // entry cap alone would not stop a single entry from bloating the
            // DataStore string (rewritten on every history mutation).
            outputUris = clean.take(MAX_OUTPUT_URIS_PER_ENTRY),
            sourceFormat = sourceFormat,
            targetFormat = targetFormat,
            sourceSizeBytes = sourceSizeBytes,
            outputSizeBytes = outputSizeBytes,
            // The full count survives the cap so the sheet can say
            // "Showing 20 of 240 outputs" instead of lying.
            totalOutputCount = clean.size,
            isFolderOutput = outputFolderUri != null,
            folderUri = outputFolderUri,
        )
    }

    /** Prepends [entry] and trims the oldest entries beyond the cap. */
    suspend fun record(entry: HistoryEntry) {
        dataStore.edit { preferences ->
            val current = HistoryCodec.decode(preferences[HISTORY_KEY])
            val next = (listOf(entry) + current.filterNot { it.id == entry.id })
                .take(maxEntries)
            preferences[HISTORY_KEY] = HistoryCodec.encode(next)
        }
    }

    suspend fun delete(id: String) {
        dataStore.edit { preferences ->
            val current = HistoryCodec.decode(preferences[HISTORY_KEY])
            val next = current.filterNot { it.id == id }
            if (next.size == current.size) return@edit
            preferences[HISTORY_KEY] = HistoryCodec.encode(next)
        }
    }

    suspend fun clear() {
        dataStore.edit { preferences -> preferences.remove(HISTORY_KEY) }
    }

    companion object {
        const val DEFAULT_MAX_ENTRIES = 50

        // One channel for the whole process: the foreground service records
        // history with its own repository instance while the visible shell
        // collects the failure, so the event cannot live on one instance. A
        // channel (not a SharedFlow) retains an undelivered failure while no
        // shell collector exists, e.g. when the Activity is destroyed mid-run.
        private val _writeFailures = Channel<Unit>(capacity = Channel.BUFFERED)

        /** Emits once per failed background write so the UI can show a snackbar. */
        val failures: Flow<Unit> = _writeFailures.receiveAsFlow()

        /** Hard per-entry URI cap keeping one frame-extraction entry small. */
        const val MAX_OUTPUT_URIS_PER_ENTRY = 20

        internal val HISTORY_KEY = stringPreferencesKey("history_entries")
    }
}

/** Process-wide DataStore used by the app; tests construct their own store. */
val Context.historyPreferencesDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "conversion_history",
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
)
