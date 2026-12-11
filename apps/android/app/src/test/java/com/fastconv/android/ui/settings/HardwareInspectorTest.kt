package com.fastconv.android.ui.settings

import com.fastconv.android.FakeFastconvEngine
import com.fastconv.android.FastconvFailure
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.fastconv_ffi.FfiDetectedBackend
import uniffi.fastconv_ffi.FfiHardwareInfo

@OptIn(ExperimentalCoroutinesApi::class)
class HardwareInspectorTest {

    @Test
    fun `inspect reports hardware and capabilities together`() = runTest {
        val engine = FakeFastconvEngine(
            hardware = FfiHardwareInfo(
                cpuModel = "Tensor G4",
                architecture = "aarch64",
                backends = listOf(
                    FfiDetectedBackend(
                        name = "mediacodec",
                        capability = "hardware",
                        deviceName = "QCOM Venus",
                        evidence = "libmediandk",
                    ),
                ),
            ),
        )

        val state = HardwareInspector(engine, UnconfinedTestDispatcher(testScheduler)).inspect()

        assertTrue(state is HardwareInspectorState.Ready)
        val ready = state as HardwareInspectorState.Ready
        assertEquals("Tensor G4", ready.hardware.cpuModel)
        assertEquals("mediacodec", ready.hardware.backends.single().name)
        assertEquals(listOf("probeHardware", "compiledCapabilities"), engine.calls)
    }

    @Test
    fun `inspect maps a native failure to a retryable error state`() = runTest {
        val engine = FakeFastconvEngine(
            hardwareFailure = FastconvFailure.Unsupported("no mediandk"),
        )

        val state = HardwareInspector(engine, UnconfinedTestDispatcher(testScheduler)).inspect()

        assertEquals(HardwareInspectorState.Failed("no mediandk"), state)
    }
}
