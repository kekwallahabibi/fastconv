package com.fastconv.android

import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import com.fastconv.android.InMemoryPreferencesDataStore
import com.fastconv.android.data.HistoryCodec
import com.fastconv.android.data.HistoryEntry
import com.fastconv.android.data.HistoryRepository
import com.fastconv.android.data.formatBytes
import com.fastconv.android.data.savingsPercent
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class HistoryRepositoryTest {

    private fun entry(
        id: String,
        timestamp: Long = 1L,
        name: String = "$id.png",
        source: Long? = 1_000L,
        output: Long? = 250L,
    ): HistoryEntry = HistoryEntry(
        id = id,
        timestampMillis = timestamp,
        displayName = name,
        mimeType = "image/png",
        outputUris = listOf("content://out/$id"),
        sourceFormat = "png",
        targetFormat = "webp",
        sourceSizeBytes = source,
        outputSizeBytes = output,
    )

    @Test
    fun `recorded entries persist across repository instances`() = runTest {
        val store = InMemoryPreferencesDataStore()
        HistoryRepository(store).record(entry("a"))

        val reopened = HistoryRepository(store).entries.first()

        assertEquals(listOf("a"), reopened.map { it.id })
        assertEquals("content://out/a", reopened.single().primaryUri)
    }

    @Test
    fun `entries are newest first`() = runTest {
        val repository = HistoryRepository(InMemoryPreferencesDataStore())
        repository.record(entry("old", timestamp = 10L))
        repository.record(entry("new", timestamp = 20L))

        assertEquals(listOf("new", "old"), repository.entries.first().map { it.id })
    }

    @Test
    fun `the entry cap keeps the newest entries`() = runTest {
        val repository = HistoryRepository(InMemoryPreferencesDataStore(), maxEntries = 3)
        (1..5).forEach { index -> repository.record(entry("e$index", timestamp = index.toLong())) }

        assertEquals(listOf("e5", "e4", "e3"), repository.entries.first().map { it.id })
    }

    @Test
    fun `recording the same id again replaces it`() = runTest {
        val repository = HistoryRepository(InMemoryPreferencesDataStore())
        repository.record(entry("a", name = "first.png"))
        repository.record(entry("a", name = "second.png"))

        val entries = repository.entries.first()
        assertEquals(1, entries.size)
        assertEquals("second.png", entries.single().displayName)
    }

    @Test
    fun `delete removes one entry and clear removes all`() = runTest {
        val repository = HistoryRepository(InMemoryPreferencesDataStore())
        repository.record(entry("a"))
        repository.record(entry("b"))
        repository.delete("a")
        assertEquals(listOf("b"), repository.entries.first().map { it.id })

        repository.clear()
        assertEquals(emptyList<HistoryEntry>(), repository.entries.first())
    }

    @Test
    fun `newEntry stamps the injected clock and id`() = runTest {
        val repository = HistoryRepository(
            InMemoryPreferencesDataStore(),
            newId = { "fixed-id" },
            clock = { 42L },
        )
        val created = repository.newEntry(
            displayName = "x.png",
            mimeType = "image/png",
            outputUris = listOf("content://out/x"),
        )
        assertEquals("fixed-id", created.id)
        assertEquals(42L, created.timestampMillis)
    }

    @Test
    fun `savings percent is positive when smaller and negative when larger`() {
        assertEquals(75, savingsPercent(1_000L, 250L))
        assertEquals(0, savingsPercent(1_000L, 1_000L))
        assertEquals(-50, savingsPercent(1_000L, 1_500L))
        assertNull(savingsPercent(null, 250L))
        assertNull(savingsPercent(1_000L, null))
        assertNull(savingsPercent(0L, 250L))
    }

    @Test
    fun `entry exposes its savings badge`() {
        assertEquals(75, entry("a", source = 1_000L, output = 250L).savingsPercent)
        assertNull(entry("b", source = null, output = 250L).savingsPercent)
    }

    @Test
    fun `codec round-trips separator and unicode characters`() {
        val original = listOf(
            entry("a", name = "a | b ü.png"),
            entry("b", name = "with spaces.webp").copy(
                outputUris = listOf("content://out/x?name=a b&mime=image/png"),
                sourceFormat = "M4A",
                targetFormat = null,
            ),
        )

        assertEquals(original, HistoryCodec.decode(HistoryCodec.encode(original)))
    }

    @Test
    fun `malformed records are skipped individually`() = runTest {
        val store = InMemoryPreferencesDataStore()
        val valid = HistoryCodec.encode(listOf(entry("good")))
        store.edit { preferences ->
            preferences[stringPreferencesKey("history_entries")] = listOf(
                "v1|wrong",
                "not-a-record",
                "v2|${valid.removePrefix("v1|")}",
                valid,
            ).joinToString("\n")
        }

        assertEquals(listOf("good"), HistoryRepository(store).entries.first().map { it.id })
    }

    @Test
    fun `a malformed percent escape is skipped instead of crashing`() = runTest {
        val store = InMemoryPreferencesDataStore()
        val valid = HistoryCodec.encode(listOf(entry("good")))
        store.edit { preferences ->
            preferences[stringPreferencesKey("history_entries")] = listOf(
                "v1|bad%|1||||png|webp|image/png|name.png|content%3A%2F%2Fout%2Fa",
                valid,
            ).joinToString("\n")
        }

        assertEquals(listOf("good"), HistoryRepository(store).entries.first().map { it.id })
    }

    @Test
    fun `decoded entries are capped to maxEntries`() = runTest {
        val store = InMemoryPreferencesDataStore()
        val encoded = HistoryCodec.encode((1..5).map { index -> entry("e$index") })
        store.edit { preferences ->
            preferences[stringPreferencesKey("history_entries")] = encoded
        }

        assertEquals(2, HistoryRepository(store, maxEntries = 2).entries.first().size)
    }

    @Test
    fun `a record without output uris is dropped`() {
        val line = "v1|id|1|||png|webp|image/png|name.png|"
        assertEquals(emptyList<HistoryEntry>(), HistoryCodec.decode(line))
    }

    @Test
    fun `invalid sizes drop the record instead of guessing`() {
        val line = "v1|id|1|-5||png|webp|image/png|name.png|content%3A%2F%2Fout%2Fa"
        assertEquals(emptyList<HistoryEntry>(), HistoryCodec.decode(line))
    }

    @Test
    fun `empty history decodes to an empty list`() {
        assertEquals(emptyList<HistoryEntry>(), HistoryCodec.decode(null))
        assertEquals(emptyList<HistoryEntry>(), HistoryCodec.decode(""))
        assertEquals(emptyList<HistoryEntry>(), HistoryCodec.decode("\n\n"))
    }

    @Test
    fun `byte sizes are human readable`() {
        assertEquals("512 B", formatBytes(512))
        assertEquals("1.0 KiB", formatBytes(1024))
        assertEquals("1.5 KiB", formatBytes(1536))
        assertEquals("1.0 MiB", formatBytes(1024L * 1024L))
        assertEquals("150 MiB", formatBytes(150L * 1024L * 1024L))
    }
}
