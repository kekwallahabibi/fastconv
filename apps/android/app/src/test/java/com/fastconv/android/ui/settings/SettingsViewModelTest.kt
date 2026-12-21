package com.fastconv.android.ui.settings

import com.fastconv.android.FakeFastconvEngine
import com.fastconv.android.InMemoryPreferencesDataStore
import com.fastconv.android.data.AppPreferences
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.MemoryBudget
import com.fastconv.android.data.MemoryPreset
import com.fastconv.android.data.SaveLocationMode
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemePreferences
import com.fastconv.android.data.BreadcrumbCategory
import com.fastconv.android.data.BreadcrumbStore
import com.fastconv.android.data.ExitKind
import com.fastconv.android.data.HistoricalExitSource
import com.fastconv.android.data.LastExitInfo
import com.fastconv.android.data.ThemeSettings
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class SettingsViewModelTest {

    @get:Rule
    val temporary = TemporaryFolder()

    private fun CoroutineScope.newViewModel(
        engine: FakeFastconvEngine = FakeFastconvEngine(),
        themeStore: InMemoryPreferencesDataStore = InMemoryPreferencesDataStore(),
        appStore: InMemoryPreferencesDataStore = InMemoryPreferencesDataStore(),
        dispatcher: CoroutineDispatcher,
        breadcrumbs: BreadcrumbStore? = null,
        lastExit: LastExitInfo? = null,
    ): SettingsViewModel = SettingsViewModel(
        themePreferences = ThemePreferences(themeStore),
        appPreferences = AppPreferences(appStore),
        engine = engine,
        hardwareInspector = HardwareInspector(engine, dispatcher),
        scope = this,
        ioDispatcher = dispatcher,
        breadcrumbs = breadcrumbs,
        lastExitReader = HistoricalExitSource { lastExit },
    )

    @Test
    fun `hardware stays idle and unprobed until the card asks for it`() = runTest {
        val engine = FakeFastconvEngine()
        val viewModel = backgroundScope.newViewModel(
            engine = engine,
            dispatcher = UnconfinedTestDispatcher(testScheduler),
        )
        runCurrent()

        assertTrue(viewModel.uiState.value.loaded)
        assertEquals(HardwareInspectorState.Idle, viewModel.uiState.value.hardware)
        assertFalse(engine.calls.contains("probeHardware"))
    }

    @Test
    fun `the auto preset previews the RAM-aware device budget`() = runTest {
        val engine = FakeFastconvEngine()
        val viewModel = backgroundScope.newViewModel(
            engine = engine,
            dispatcher = UnconfinedTestDispatcher(testScheduler),
        )
        runCurrent()

        assertEquals(engine.budget, viewModel.uiState.value.budgetPreview)
        assertEquals(listOf("deviceResourceBudget"), engine.calls)
    }

    @Test
    fun `refresh probes the hardware once and exposes it`() = runTest {
        val engine = FakeFastconvEngine()
        val viewModel = backgroundScope.newViewModel(
            engine = engine,
            dispatcher = UnconfinedTestDispatcher(testScheduler),
        )
        runCurrent()

        viewModel.refreshHardware()
        runCurrent()

        val hardware = viewModel.uiState.value.hardware
        assertTrue(hardware is HardwareInspectorState.Ready)
        assertEquals("fake-cpu", (hardware as HardwareInspectorState.Ready).hardware.cpuModel)
        assertEquals(1, engine.calls.count { it == "probeHardware" })
    }

    @Test
    fun `a failed probe is retried on the next refresh`() = runTest {
        val engine = FakeFastconvEngine()
        engine.hardwareFailure = com.fastconv.android.FastconvFailure.Pipeline("boom")
        val viewModel = backgroundScope.newViewModel(
            engine = engine,
            dispatcher = UnconfinedTestDispatcher(testScheduler),
        )
        runCurrent()

        viewModel.refreshHardware()
        runCurrent()
        assertTrue(viewModel.uiState.value.hardware is HardwareInspectorState.Failed)

        engine.hardwareFailure = null
        viewModel.refreshHardware()
        runCurrent()
        assertTrue(viewModel.uiState.value.hardware is HardwareInspectorState.Ready)
        assertEquals(2, engine.calls.count { it == "probeHardware" })
    }

    @Test
    fun `switching the memory preset updates preview and runtime budget`() = runTest {
        val engine = FakeFastconvEngine()
        val viewModel = backgroundScope.newViewModel(
            engine = engine,
            dispatcher = UnconfinedTestDispatcher(testScheduler),
        )
        runCurrent()

        viewModel.setMemoryPreset(MemoryPreset.LOW_RAM)
        runCurrent()

        assertEquals(MemoryPreset.LOW_RAM, viewModel.outputSettings.value.memoryPreset)
        assertEquals(
            "mobileResourceBudget(${MemoryBudget.LOW_RAM_REFERENCE_BYTES})",
            engine.calls.last(),
        )
        assertEquals(engine.budget, viewModel.currentBudget())
    }

    @Test
    fun `theme and output writes reach their stores`() = runTest {
        val themeStore = InMemoryPreferencesDataStore()
        val appStore = InMemoryPreferencesDataStore()
        val viewModel = backgroundScope.newViewModel(
            themeStore = themeStore,
            appStore = appStore,
            dispatcher = UnconfinedTestDispatcher(testScheduler),
        )
        runCurrent()

        viewModel.setThemeMode(ThemeMode.SLEEK_DARK)
        viewModel.setDarkPreference(DarkThemePreference.LIGHT)
        viewModel.setCollisionStrategy(CollisionStrategy.OVERWRITE)
        viewModel.setKeepScreenAwake(true)
        viewModel.setCustomFolder("content://tree/out", "Out")
        runCurrent()

        assertEquals(
            ThemeSettings(ThemeMode.SLEEK_DARK, DarkThemePreference.LIGHT),
            ThemePreferences(themeStore).settings.first(),
        )
        val output = AppPreferences(appStore).settings.first()
        assertEquals(CollisionStrategy.OVERWRITE, output.collisionStrategy)
        assertTrue(output.keepScreenAwake)
        assertEquals(SaveLocationMode.CUSTOM_FOLDER, output.saveLocation)
        assertEquals("content://tree/out", output.customFolderUri)
        assertEquals(CollisionStrategy.OVERWRITE, viewModel.currentCollisionStrategy())

        viewModel.resetCustomFolder()
        runCurrent()
        assertEquals(SaveLocationMode.MEDIA_STORE, viewModel.outputSettings.value.saveLocation)
    }

    @Test
    fun `settings writes leave path-free breadcrumbs`() = runTest {
        val store = BreadcrumbStore(
            directory = temporary.newFolder("crash-reports"),
            scope = backgroundScope,
        )
        val viewModel = backgroundScope.newViewModel(
            dispatcher = UnconfinedTestDispatcher(testScheduler),
            breadcrumbs = store,
        )
        runCurrent()

        viewModel.setMemoryPreset(MemoryPreset.LOW_RAM)
        viewModel.setCustomFolder("content://tree/secret-folder", "Secret Folder")
        runCurrent()

        val recorded = store.snapshot()
        assertTrue(
            recorded.any {
                it.category == BreadcrumbCategory.SETTINGS &&
                    it.event == "memory_preset_changed" &&
                    it.detail == "preset=low_ram"
            },
        )
        assertTrue(
            recorded.any {
                it.event == "custom_folder_changed" && it.detail == "folder_picked=true"
            },
        )
        assertFalse(recorded.any { it.detail.contains("secret-folder") || it.detail.contains("Secret") })
    }

    @Test
    fun `abnormal previous exit loads into state and leaves a breadcrumb`() = runTest {
        val store = BreadcrumbStore(
            directory = temporary.newFolder("crash-reports"),
            scope = backgroundScope,
        )
        val crash = LastExitInfo(
            kind = ExitKind.CRASH_NATIVE,
            reasonCode = ExitKind.CRASH_NATIVE.reasonCode,
            timestampEpochMs = 1_700_000_000_000L,
            pid = 4242,
            importance = 100,
        )
        val viewModel = backgroundScope.newViewModel(
            dispatcher = UnconfinedTestDispatcher(testScheduler),
            breadcrumbs = store,
            lastExit = crash,
        )
        runCurrent()

        assertEquals(crash, viewModel.uiState.value.lastExit)
        assertTrue(
            store.snapshot().any {
                it.event == "previous_exit_abnormal" && it.detail.contains("pid=4242")
            },
        )
        assertTrue(viewModel.crashReport().contains("reason: CRASH_NATIVE (5)"))
    }
}
