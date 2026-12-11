package com.fastconv.android

import com.fastconv.android.data.MemoryBudget
import com.fastconv.android.data.MemoryPreset
import org.junit.Assert.assertEquals
import org.junit.Test

class MemoryBudgetTest {

    @Test
    fun `auto uses the RAM-aware device budget`() {
        val engine = FakeFastconvEngine()

        MemoryBudget.resolve(MemoryPreset.AUTO, engine)

        assertEquals(listOf("deviceResourceBudget"), engine.calls)
    }

    @Test
    fun `low ram pins the smallest mobile tier`() {
        val engine = FakeFastconvEngine()

        MemoryBudget.resolve(MemoryPreset.LOW_RAM, engine)

        assertEquals(
            listOf("mobileResourceBudget(${MemoryBudget.LOW_RAM_REFERENCE_BYTES})"),
            engine.calls,
        )
    }

    @Test
    fun `high throughput pins the largest mobile tier`() {
        val engine = FakeFastconvEngine()

        MemoryBudget.resolve(MemoryPreset.HIGH_THROUGHPUT, engine)

        assertEquals(
            listOf("mobileResourceBudget(${MemoryBudget.HIGH_THROUGHPUT_REFERENCE_BYTES})"),
            engine.calls,
        )
    }

    @Test
    fun `reference sizes sit in the documented native tiers`() {
        // The native preset buckets at 4 GiB and 8 GiB.
        val fourGib = 4uL * 1024uL * 1024uL * 1024uL
        val eightGib = 8uL * 1024uL * 1024uL * 1024uL
        assertEquals(true, MemoryBudget.LOW_RAM_REFERENCE_BYTES < fourGib)
        assertEquals(true, MemoryBudget.HIGH_THROUGHPUT_REFERENCE_BYTES >= eightGib)
    }

    @Test
    fun `preset storage keys round-trip`() {
        MemoryPreset.entries.forEach { preset ->
            assertEquals(preset, MemoryPreset.fromStorageKey(preset.storageKey))
        }
        assertEquals(MemoryPreset.AUTO, MemoryPreset.fromStorageKey("turbo"))
        assertEquals(MemoryPreset.AUTO, MemoryPreset.fromStorageKey(null))
    }
}
