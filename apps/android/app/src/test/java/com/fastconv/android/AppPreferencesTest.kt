package com.fastconv.android

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import com.fastconv.android.data.AppPreferences
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.MemoryPreset
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.data.SaveLocationMode
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AppPreferencesTest {

    @Test
    fun `defaults when nothing is stored`() = runTest {
        val preferences = AppPreferences(InMemoryPreferencesDataStore())
        assertEquals(OutputSettings(), preferences.settings.first())
        assertEquals(SaveLocationMode.MEDIA_STORE, OutputSettings().effectiveSaveLocation)
    }

    @Test
    fun `setters round-trip through the store`() = runTest {
        val store = InMemoryPreferencesDataStore()
        val preferences = AppPreferences(store)

        preferences.setCollisionStrategy(CollisionStrategy.OVERWRITE)
        preferences.setKeepScreenAwake(true)
        preferences.setMemoryPreset(MemoryPreset.HIGH_THROUGHPUT)
        preferences.setSaveLocationMode(SaveLocationMode.CUSTOM_FOLDER)
        preferences.setCustomFolder("content://tree/output", "Output")

        assertEquals(
            OutputSettings(
                saveLocation = SaveLocationMode.CUSTOM_FOLDER,
                customFolderUri = "content://tree/output",
                customFolderName = "Output",
                collisionStrategy = CollisionStrategy.OVERWRITE,
                keepScreenAwake = true,
                memoryPreset = MemoryPreset.HIGH_THROUGHPUT,
            ),
            preferences.settings.first(),
        )
    }

    @Test
    fun `clearing the custom folder returns to media store`() = runTest {
        val preferences = AppPreferences(InMemoryPreferencesDataStore())
        preferences.setCustomFolder("content://tree/output", "Output")
        preferences.clearCustomFolder()

        val settings = preferences.settings.first()
        assertEquals(SaveLocationMode.MEDIA_STORE, settings.saveLocation)
        assertNull(settings.customFolderUri)
        assertNull(settings.customFolderName)
        assertEquals(SaveLocationMode.MEDIA_STORE, settings.effectiveSaveLocation)
    }

    @Test
    fun `a custom mode without a picked folder falls back to media store`() {
        val settings = OutputSettings(saveLocation = SaveLocationMode.CUSTOM_FOLDER)
        assertEquals(SaveLocationMode.MEDIA_STORE, settings.effectiveSaveLocation)
    }

    @Test
    fun `a custom mode with a folder is honored`() {
        val settings = OutputSettings(
            saveLocation = SaveLocationMode.CUSTOM_FOLDER,
            customFolderUri = "content://tree/output",
        )
        assertEquals(SaveLocationMode.CUSTOM_FOLDER, settings.effectiveSaveLocation)
    }

    @Test
    fun `unknown stored values fall back per field`() = runTest {
        val store = InMemoryPreferencesDataStore()
        store.edit { preferences ->
            preferences[stringPreferencesKey("save_location_mode")] = "cloud"
            preferences[stringPreferencesKey("collision_strategy")] = "random"
            preferences[stringPreferencesKey("memory_preset")] = "turbo"
            preferences[stringPreferencesKey("custom_folder_name")] = "Stale"
        }
        val settings = AppPreferences(store).settings.first()
        assertEquals(OutputSettings(), settings)
    }

    @Test
    fun `a folder name without a uri is dropped`() = runTest {
        val store = InMemoryPreferencesDataStore()
        store.edit { preferences ->
            preferences[stringPreferencesKey("custom_folder_name")] = "Ghost"
        }
        val settings = AppPreferences(store).settings.first()
        assertNull(settings.customFolderName)
    }

    @Test
    fun `io failures fall back to defaults`() = runTest {
        val preferences = AppPreferences(ThrowingDataStore(IOException("disk on fire")))
        assertEquals(OutputSettings(), preferences.settings.first())
    }

    @Test
    fun `storage keys are stable`() {
        assertEquals("media_store", SaveLocationMode.MEDIA_STORE.storageKey)
        assertEquals("custom_folder", SaveLocationMode.CUSTOM_FOLDER.storageKey)
        assertEquals("auto_number", CollisionStrategy.AUTO_NUMBER.storageKey)
        assertEquals("overwrite", CollisionStrategy.OVERWRITE.storageKey)
        assertEquals("auto", MemoryPreset.AUTO.storageKey)
        assertEquals("low_ram", MemoryPreset.LOW_RAM.storageKey)
        assertEquals("high_throughput", MemoryPreset.HIGH_THROUGHPUT.storageKey)
    }

    private class ThrowingDataStore(private val failure: Throwable) : DataStore<Preferences> {
        override val data: Flow<Preferences> = flow { throw failure }

        override suspend fun updateData(
            transform: suspend (t: Preferences) -> Preferences,
        ): Preferences = throw failure
    }
}
