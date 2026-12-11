package com.fastconv.android.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import java.io.IOException
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.retryWhen

/**
 * Where conversion outputs go when the user has not picked a one-off target.
 *
 * [MEDIA_STORE] routes every job to the public collection matching its media
 * type (Pictures/Movies/Music/Downloads); [CUSTOM_FOLDER] writes into the SAF
 * tree the user selected and persisted.
 */
enum class SaveLocationMode(val storageKey: String) {
    MEDIA_STORE("media_store"),
    CUSTOM_FOLDER("custom_folder"),
    ;

    companion object {
        fun fromStorageKey(key: String?): SaveLocationMode =
            entries.firstOrNull { it.storageKey == key } ?: MEDIA_STORE
    }
}

/**
 * What happens when the resolved output name already exists.
 *
 * [AUTO_NUMBER] keeps both documents (`name (1).ext`, `name (2).ext`, ...),
 * [OVERWRITE] replaces the existing one. A narrow enum instead of a boolean so
 * a future strategy is a compile error at every `when`.
 */
enum class CollisionStrategy(val storageKey: String) {
    AUTO_NUMBER("auto_number"),
    OVERWRITE("overwrite"),
    ;

    companion object {
        fun fromStorageKey(key: String?): CollisionStrategy =
            entries.firstOrNull { it.storageKey == key } ?: AUTO_NUMBER
    }
}

/**
 * Mobile memory budget preset.
 *
 * [AUTO] uses the RAM-aware budget of the actual device, [LOW_RAM] pins the
 * smallest mobile tier and [HIGH_THROUGHPUT] the largest; [MemoryBudget]
 * documents the exact mapping.
 */
enum class MemoryPreset(val storageKey: String) {
    AUTO("auto"),
    LOW_RAM("low_ram"),
    HIGH_THROUGHPUT("high_throughput"),
    ;

    companion object {
        fun fromStorageKey(key: String?): MemoryPreset =
            entries.firstOrNull { it.storageKey == key } ?: AUTO
    }
}

/** Immutable snapshot of the persisted output/storage/performance settings. */
data class OutputSettings(
    val saveLocation: SaveLocationMode = SaveLocationMode.MEDIA_STORE,
    val customFolderUri: String? = null,
    val customFolderName: String? = null,
    val collisionStrategy: CollisionStrategy = CollisionStrategy.AUTO_NUMBER,
    val keepScreenAwake: Boolean = false,
    val memoryPreset: MemoryPreset = MemoryPreset.AUTO,
) {
    /**
     * The mode actually honored: a custom folder that was never picked (or was
     * reset) cannot be an output target, so writes fall back to MediaStore
     * instead of failing at conversion time.
     */
    val effectiveSaveLocation: SaveLocationMode
        get() = if (saveLocation == SaveLocationMode.CUSTOM_FOLDER && customFolderUri == null) {
            SaveLocationMode.MEDIA_STORE
        } else {
            saveLocation
        }
}

/**
 * DataStore-backed persistence for everything that is not the theme.
 *
 * Like [ThemePreferences] this takes the [DataStore] rather than a [Context],
 * so JVM unit tests can use a real file-backed store.
 */
class AppPreferences(private val dataStore: DataStore<Preferences>) {

    val settings: Flow<OutputSettings> = dataStore.data
        // `catch` completes the flow after an I/O error, which would freeze
        // every eager subscriber on defaults forever. Retry the upstream read
        // with a bounded backoff instead; non-I/O failures still propagate.
        .retryWhen { cause, attempt ->
            if (cause is IOException && attempt < MAX_READ_RETRIES) {
                delay((1_000L * (attempt + 1)).coerceAtMost(30_000L))
                true
            } else {
                false
            }
        }
        .catch { failure ->
            if (failure is IOException) {
                emit(emptyPreferences())
            } else {
                throw failure
            }
        }
        .map(::decode)

    suspend fun setSaveLocationMode(mode: SaveLocationMode) {
        dataStore.edit { preferences -> preferences[SAVE_LOCATION_KEY] = mode.storageKey }
    }

    suspend fun setCustomFolder(uri: String, name: String?) {
        dataStore.edit { preferences ->
            preferences[CUSTOM_FOLDER_URI_KEY] = uri
            preferences[CUSTOM_FOLDER_NAME_KEY] = name.orEmpty()
            preferences[SAVE_LOCATION_KEY] = SaveLocationMode.CUSTOM_FOLDER.storageKey
        }
    }

    suspend fun clearCustomFolder() {
        dataStore.edit { preferences ->
            preferences.remove(CUSTOM_FOLDER_URI_KEY)
            preferences.remove(CUSTOM_FOLDER_NAME_KEY)
            preferences[SAVE_LOCATION_KEY] = SaveLocationMode.MEDIA_STORE.storageKey
        }
    }

    suspend fun setCollisionStrategy(strategy: CollisionStrategy) {
        dataStore.edit { preferences ->
            preferences[COLLISION_STRATEGY_KEY] = strategy.storageKey
        }
    }

    suspend fun setKeepScreenAwake(enabled: Boolean) {
        dataStore.edit { preferences -> preferences[KEEP_SCREEN_AWAKE_KEY] = enabled }
    }

    suspend fun setMemoryPreset(preset: MemoryPreset) {
        dataStore.edit { preferences -> preferences[MEMORY_PRESET_KEY] = preset.storageKey }
    }

    companion object {
        /** Bounded retries before the flow falls back to documented defaults. */
        private const val MAX_READ_RETRIES = 5L

        internal val SAVE_LOCATION_KEY = stringPreferencesKey("save_location_mode")
        internal val CUSTOM_FOLDER_URI_KEY = stringPreferencesKey("custom_folder_uri")
        internal val CUSTOM_FOLDER_NAME_KEY = stringPreferencesKey("custom_folder_name")
        internal val COLLISION_STRATEGY_KEY = stringPreferencesKey("collision_strategy")
        internal val KEEP_SCREEN_AWAKE_KEY = booleanPreferencesKey("keep_screen_awake")
        internal val MEMORY_PRESET_KEY = stringPreferencesKey("memory_preset")

        /**
         * Decodes a stored snapshot; every field falls back independently so a
         * corrupt value never discards the rest of the settings.
         */
        fun decode(preferences: Preferences): OutputSettings {
            val customUri = preferences[CUSTOM_FOLDER_URI_KEY]?.takeIf { it.isNotBlank() }
            return OutputSettings(
                saveLocation = SaveLocationMode.fromStorageKey(preferences[SAVE_LOCATION_KEY]),
                customFolderUri = customUri,
                customFolderName = preferences[CUSTOM_FOLDER_NAME_KEY]
                    ?.takeIf { it.isNotBlank() }
                    ?.takeIf { customUri != null },
                collisionStrategy = CollisionStrategy.fromStorageKey(
                    preferences[COLLISION_STRATEGY_KEY],
                ),
                keepScreenAwake = preferences[KEEP_SCREEN_AWAKE_KEY] ?: false,
                memoryPreset = MemoryPreset.fromStorageKey(preferences[MEMORY_PRESET_KEY]),
            )
        }
    }
}

/** Process-wide DataStore used by the app; tests construct their own store. */
val Context.appPreferencesDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "app_preferences",
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
)
