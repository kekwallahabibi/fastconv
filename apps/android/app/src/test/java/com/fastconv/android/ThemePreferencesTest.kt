package com.fastconv.android

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.stringPreferencesKey
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemePreferences
import com.fastconv.android.data.ThemeSettings
import java.io.File
import java.io.IOException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ThemePreferencesTest {

    @get:Rule
    val temporaryFolder = TemporaryFolder()

    private fun newStoreFile(): File =
        File(temporaryFolder.newFolder(), "theme.preferences_pb")

    private fun newScope(): CoroutineScope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    private fun createDataStore(file: File, scope: CoroutineScope): DataStore<Preferences> =
        PreferenceDataStoreFactory.create(scope = scope, produceFile = { file })

    private suspend fun CoroutineScope.close() {
        coroutineContext[Job]?.let { job ->
            job.cancel()
            job.join()
        }
    }

    @Test
    fun `defaults when nothing is stored`() = runTest {
        val scope = newScope()
        try {
            val preferences = ThemePreferences(createDataStore(newStoreFile(), scope))
            assertEquals(ThemeSettings(), preferences.settings.first())
        } finally {
            scope.close()
        }
    }

    @Test
    fun `setters round-trip through a real data store`() = runTest {
        val scope = newScope()
        try {
            val preferences = ThemePreferences(createDataStore(newStoreFile(), scope))
            preferences.setThemeMode(ThemeMode.SLEEK_DARK)
            preferences.setDarkThemePreference(DarkThemePreference.LIGHT)
            assertEquals(
                ThemeSettings(ThemeMode.SLEEK_DARK, DarkThemePreference.LIGHT),
                preferences.settings.first(),
            )

            preferences.setThemeMode(ThemeMode.SLEEK_WHITE)
            preferences.setDarkThemePreference(DarkThemePreference.DARK)
            assertEquals(
                ThemeSettings(ThemeMode.SLEEK_WHITE, DarkThemePreference.DARK),
                preferences.settings.first(),
            )
        } finally {
            scope.close()
        }
    }

    @Test
    fun `settings survive reopening the store`() = runTest {
        val file = newStoreFile()
        val writingScope = newScope()
        try {
            val writer = ThemePreferences(createDataStore(file, writingScope))
            writer.setThemeMode(ThemeMode.SLEEK_WHITE)
            writer.setDarkThemePreference(DarkThemePreference.DARK)
        } finally {
            writingScope.close()
        }

        val readingScope = newScope()
        try {
            val reader = ThemePreferences(createDataStore(file, readingScope))
            assertEquals(
                ThemeSettings(ThemeMode.SLEEK_WHITE, DarkThemePreference.DARK),
                reader.settings.first(),
            )
        } finally {
            readingScope.close()
        }
    }

    @Test
    fun `unknown stored strings fall back per field`() = runTest {
        val scope = newScope()
        try {
            val dataStore = createDataStore(newStoreFile(), scope)
            dataStore.edit { preferences ->
                preferences[stringPreferencesKey("theme_mode")] = "neon"
                preferences[stringPreferencesKey("dark_theme_preference")] = "sideways"
            }
            assertEquals(ThemeSettings(), ThemePreferences(dataStore).settings.first())
        } finally {
            scope.close()
        }
    }

    @Test
    fun `a corrupt field does not discard the valid one`() = runTest {
        val scope = newScope()
        try {
            val dataStore = createDataStore(newStoreFile(), scope)
            dataStore.edit { preferences ->
                preferences[stringPreferencesKey("theme_mode")] = ThemeMode.SLEEK_DARK.storageKey
                preferences[stringPreferencesKey("dark_theme_preference")] = "sideways"
            }
            assertEquals(
                ThemeSettings(ThemeMode.SLEEK_DARK, DarkThemePreference.SYSTEM),
                ThemePreferences(dataStore).settings.first(),
            )
        } finally {
            scope.close()
        }
    }

    @Test
    fun `storage keys are stable`() {
        assertEquals("dynamic", ThemeMode.DYNAMIC.storageKey)
        assertEquals("sleek_white", ThemeMode.SLEEK_WHITE.storageKey)
        assertEquals("sleek_dark", ThemeMode.SLEEK_DARK.storageKey)
        assertEquals("system", DarkThemePreference.SYSTEM.storageKey)
        assertEquals("light", DarkThemePreference.LIGHT.storageKey)
        assertEquals("dark", DarkThemePreference.DARK.storageKey)
    }

    @Test
    fun `unknown storage keys fall back to defaults`() {
        assertEquals(ThemeMode.DYNAMIC, ThemeMode.fromStorageKey("neon"))
        assertEquals(ThemeMode.DYNAMIC, ThemeMode.fromStorageKey(null))
        assertEquals(DarkThemePreference.SYSTEM, DarkThemePreference.fromStorageKey("sideways"))
        assertEquals(DarkThemePreference.SYSTEM, DarkThemePreference.fromStorageKey(null))
    }

    @Test
    fun `decode of an empty snapshot is the default`() {
        assertEquals(ThemeSettings(), ThemePreferences.decode(emptyPreferences()))
    }

    @Test
    fun `io failures fall back to defaults`() = runTest {
        val preferences = ThemePreferences(ThrowingDataStore(IOException("disk on fire")))
        assertEquals(ThemeSettings(), preferences.settings.first())
    }

    @Test
    fun `non io failures still propagate`() = runTest {
        val preferences = ThemePreferences(ThrowingDataStore(IllegalStateException("bug")))
        try {
            preferences.settings.first()
            fail("expected IllegalStateException")
        } catch (expected: IllegalStateException) {
            assertEquals("bug", expected.message)
        }
    }

    private class ThrowingDataStore(private val failure: Throwable) : DataStore<Preferences> {
        override val data: Flow<Preferences> = flow { throw failure }

        override suspend fun updateData(
            transform: suspend (t: Preferences) -> Preferences,
        ): Preferences = throw failure
    }
}
