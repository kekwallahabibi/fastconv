package com.fastconv.android.data

import com.fastconv.android.FastconvEngine
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Maps the persisted [MemoryPreset] onto a concrete native budget.
 *
 * `AUTO` asks the engine for the RAM-aware budget of this device. The two
 * explicit presets call `mobileResourceBudget` with the reference total memory
 * of the smallest/largest mobile tier: the native preset buckets at 4 GiB and
 * 8 GiB, so 2 GiB always resolves to the low tier (2 workers, 64 MiB scratch)
 * and 12 GiB to the high tier (4 workers, 128 MiB scratch). This keeps the
 * preset deterministic across devices instead of silently depending on RAM.
 */
object MemoryBudget {
    /** Reference total memory that selects the low mobile tier. */
    val LOW_RAM_REFERENCE_BYTES: ULong = 2uL * 1024uL * 1024uL * 1024uL

    /** Reference total memory that selects the high mobile tier. */
    val HIGH_THROUGHPUT_REFERENCE_BYTES: ULong = 12uL * 1024uL * 1024uL * 1024uL

    fun resolve(preset: MemoryPreset, engine: FastconvEngine): FfiResourceBudget = when (preset) {
        MemoryPreset.AUTO -> engine.deviceResourceBudget()
        MemoryPreset.LOW_RAM -> engine.mobileResourceBudget(LOW_RAM_REFERENCE_BYTES)
        MemoryPreset.HIGH_THROUGHPUT -> engine.mobileResourceBudget(HIGH_THROUGHPUT_REFERENCE_BYTES)
    }
}
