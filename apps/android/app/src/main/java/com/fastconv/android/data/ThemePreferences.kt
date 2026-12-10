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
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map

/**
 * Visual identity of the app.
 *
 * [DYNAMIC] follows the platform (Material You on API 31+, fastconv's own
 * teal/cyan expressive palette below that), while the two SLEEK modes are
 * fixed brand palettes.
 */
enum class ThemeMode(val storageKey: String) {
    DYNAMIC("dynamic"),
    SLEEK_WHITE("sleek_white"),
    SLEEK_DARK("sleek_dark"),
    ;

    companion object {
        /** Unknown or missing keys fall back to the default instead of failing. */
        fun fromStorageKey(key: String?): ThemeMode =
            ThemeMode.entries.firstOrNull { it.storageKey == key } ?: DYNAMIC
    }
}

/** Light/dark choice applied while [ThemeMode.DYNAMIC] is active. */
enum class DarkThemePreference(val storageKey: String) {
    SYSTEM("system"),
    LIGHT("light"),
    DARK("dark"),
    ;

    companion object {
        fun fromStorageKey(key: String?): DarkThemePreference =
            DarkThemePreference.entries.firstOrNull { it.storageKey == key } ?: SYSTEM
    }
}

/** Immutable snapshot of the persisted theme selection. */
data class ThemeSettings(
    val mode: ThemeMode = ThemeMode.DYNAMIC,
    val darkPreference: DarkThemePreference = DarkThemePreference.SYSTEM,
)

/**
 * DataStore-backed theme persistence.
 *
 * The class takes the [DataStore] instead of a [Context] so JVM unit tests can
 * use a real file-backed store via `PreferenceDataStoreFactory`. Production
 * code uses [themePreferencesDataStore].
 */
class ThemePreferences(private val dataStore: DataStore<Preferences>) {

    val settings: Flow<ThemeSettings> = dataStore.data
        .catch { failure ->
            // A broken file must not take the UI down; unreadable state is
            // equivalent to "nothing stored yet". Everything else (bug,
            // cancellation) still propagates.
            if (failure is IOException) {
                emit(emptyPreferences())
            } else {
                throw failure
            }
        }
        .map { preferences -> decode(preferences) }

    suspend fun setThemeMode(mode: ThemeMode) {
        dataStore.edit { preferences -> preferences[THEME_MODE_KEY] = mode.storageKey }
    }

    suspend fun setDarkThemePreference(preference: DarkThemePreference) {
        dataStore.edit { preferences -> preferences[DARK_PREFERENCE_KEY] = preference.storageKey }
    }

    companion object {
        internal val THEME_MODE_KEY = stringPreferencesKey("theme_mode")
        internal val DARK_PREFERENCE_KEY = stringPreferencesKey("dark_theme_preference")

        /**
         * Decodes a stored snapshot. Each field falls back independently, so a
         * corrupt mode never discards a valid dark-theme preference.
         */
        fun decode(preferences: Preferences): ThemeSettings = ThemeSettings(
            mode = ThemeMode.fromStorageKey(preferences[THEME_MODE_KEY]),
            darkPreference = DarkThemePreference.fromStorageKey(preferences[DARK_PREFERENCE_KEY]),
        )
    }
}

/** Process-wide DataStore used by the app; tests construct their own store. */
val Context.themePreferencesDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "theme_preferences",
    // A corrupt preferences file is replaced with empty preferences instead of
    // crashing the app on first read.
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
)
