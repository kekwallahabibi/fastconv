package com.fastconv.android

import android.content.Intent
import com.fastconv.android.data.CollisionStrategy
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Everything the conversion executor needs beyond the request itself.
 *
 * The batch coordinator resolves the target document in the UI process, but
 * the actual write happens in the foreground service (Convert) or a workspace
 * ViewModel (Frames/Stack); both must see the same memory budget and collision
 * strategy the user configured.
 */
data class ConversionExecutionSettings(
    val budget: FfiResourceBudget,
    val collisionStrategy: CollisionStrategy = CollisionStrategy.AUTO_NUMBER,
)

/**
 * Moves [ConversionExecutionSettings] through service intent extras.
 *
 * Unsigned 64-bit values are transported as decimal strings: an `u64` does not
 * fit into an Android `Long` extra without overflow, and the pure request codec
 * uses the same string-map approach.
 */
internal object ConversionSettingsIntentCodec {
    internal const val PREFIX = "com.fastconv.android.SETTINGS_"
    private const val HEAVY_WORKERS = "${PREFIX}HEAVY_WORKERS"
    private const val ANIMATION_WORKERS = "${PREFIX}ANIMATION_WORKERS"
    private const val CPU_VIDEO_WORKERS = "${PREFIX}CPU_VIDEO_WORKERS"
    private const val SCRATCH_BYTES = "${PREFIX}SCRATCH_BYTES"
    private const val FRAME_POOL_BYTES = "${PREFIX}FRAME_POOL_BYTES"
    private const val PREFER_PERFORMANCE_CORES = "${PREFIX}PREFER_PERFORMANCE_CORES"
    private const val COLLISION_STRATEGY = "${PREFIX}COLLISION_STRATEGY"

    fun write(intent: Intent, settings: ConversionExecutionSettings): Intent {
        val budget = settings.budget
        intent.putExtra(HEAVY_WORKERS, budget.maxHeavyImageWorkers.toString())
        intent.putExtra(ANIMATION_WORKERS, budget.maxAnimationWorkers.toString())
        intent.putExtra(CPU_VIDEO_WORKERS, budget.maxCpuVideoFileWorkers.toString())
        intent.putExtra(SCRATCH_BYTES, budget.maxScratchBytes.toString())
        intent.putExtra(FRAME_POOL_BYTES, budget.maxDecodedVideoFramePoolBytes.toString())
        intent.putExtra(PREFER_PERFORMANCE_CORES, budget.preferPerformanceCores)
        intent.putExtra(COLLISION_STRATEGY, settings.collisionStrategy.storageKey)
        return intent
    }

    fun read(intent: Intent): ConversionExecutionSettings? {
        val extras = intent.extras ?: return null
        fun unsigned(key: String): ULong? = extras.getString(key)?.toULongOrNull()
        // Every field fails closed: a partially present bundle must be
        // rejected instead of running with a guessed strategy or core setting.
        if (!extras.containsKey(PREFER_PERFORMANCE_CORES)) return null
        val collisionKey = extras.getString(COLLISION_STRATEGY) ?: return null
        val collision = CollisionStrategy.entries.firstOrNull { it.storageKey == collisionKey }
            ?: return null
        val budget = FfiResourceBudget(
            maxHeavyImageWorkers = unsigned(HEAVY_WORKERS) ?: return null,
            maxAnimationWorkers = unsigned(ANIMATION_WORKERS) ?: return null,
            maxCpuVideoFileWorkers = unsigned(CPU_VIDEO_WORKERS) ?: return null,
            maxScratchBytes = unsigned(SCRATCH_BYTES) ?: return null,
            maxDecodedVideoFramePoolBytes = unsigned(FRAME_POOL_BYTES) ?: return null,
            preferPerformanceCores = extras.getBoolean(PREFER_PERFORMANCE_CORES),
        )
        return ConversionExecutionSettings(
            budget = budget,
            collisionStrategy = collision,
        )
    }
}
