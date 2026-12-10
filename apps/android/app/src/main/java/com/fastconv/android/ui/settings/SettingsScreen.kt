package com.fastconv.android.ui.settings

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import com.fastconv.android.R
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.ThemePreviewCard
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiResourceBudget

/** Snapshot of the native engine rendered by the settings screen. */
internal sealed interface NativeSnapshot {
    data object Loading : NativeSnapshot

    data class Unavailable(val message: String) : NativeSnapshot

    data class Ready(
        val capabilities: FfiCompiledCapabilities,
        val hardware: FfiHardwareInfo,
        val budget: FfiResourceBudget,
    ) : NativeSnapshot
}

@Composable
internal fun rememberNativeSnapshot(engine: FastconvEngine): NativeSnapshot {
    val snapshot by produceState<NativeSnapshot>(initialValue = NativeSnapshot.Loading) {
        // Hardware probing can touch /proc and /dev; never on the main thread.
        value = withContext(Dispatchers.IO) {
            try {
                NativeSnapshot.Ready(
                    capabilities = engine.compiledCapabilities(),
                    hardware = engine.probeHardware(),
                    budget = engine.deviceResourceBudget(),
                )
            } catch (failure: FastconvFailure) {
                NativeSnapshot.Unavailable(failure.message ?: failure.toString())
            }
        }
    }
    return snapshot
}

/**
 * Settings workspace: the native engine snapshot, the persisted appearance
 * selection and the device/capability/budget summary.
 */
@Composable
fun SettingsScreen(
    engine: FastconvEngine,
    themeSettings: ThemeSettings,
    onThemeModeSelected: (ThemeMode) -> Unit,
    onDarkPreferenceSelected: (DarkThemePreference) -> Unit,
) {
    val snapshot = rememberNativeSnapshot(engine)
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        Column(
            modifier = Modifier
                .fillMaxHeight()
                .widthIn(max = 840.dp)
                .verticalScroll(rememberScrollState())
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text(
                text = stringResource(R.string.nav_settings),
                style = LocalExpressiveTypography.current.emphasized.headlineLarge,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = stringResource(R.string.settings_subtitle),
                style = MaterialTheme.typography.bodyLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            AppearanceSection(
                themeSettings = themeSettings,
                onThemeModeSelected = onThemeModeSelected,
                onDarkPreferenceSelected = onDarkPreferenceSelected,
            )
            NativeSnapshotSection(snapshot)
        }
    }
}

@Composable
private fun AppearanceSection(
    themeSettings: ThemeSettings,
    onThemeModeSelected: (ThemeMode) -> Unit,
    onDarkPreferenceSelected: (DarkThemePreference) -> Unit,
) {
    ExpressiveSectionCard(
        title = stringResource(R.string.settings_appearance),
        subtitle = stringResource(R.string.settings_appearance_subtitle),
    ) {
        Row(
            modifier = Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            ThemeMode.entries.forEach { mode ->
                ThemePreviewCard(
                    label = mode.label(),
                    mode = mode,
                    selected = themeSettings.mode == mode,
                    onClick = { onThemeModeSelected(mode) },
                    modifier = Modifier.width(160.dp),
                )
            }
        }
        if (themeSettings.mode == ThemeMode.DYNAMIC) {
            Text(
                text = stringResource(R.string.settings_dark_mode),
                style = MaterialTheme.typography.titleSmall,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                DarkThemePreference.entries.forEach { preference ->
                    FilterChip(
                        selected = themeSettings.darkPreference == preference,
                        onClick = { onDarkPreferenceSelected(preference) },
                        label = { Text(preference.label()) },
                    )
                }
            }
        }
    }
}

@Composable
private fun NativeSnapshotSection(snapshot: NativeSnapshot) {
    when (snapshot) {
        NativeSnapshot.Loading -> ExpressiveSectionCard(
            title = stringResource(R.string.settings_native_engine),
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CircularProgressIndicator()
                Text(stringResource(R.string.main_loading))
            }
        }
        is NativeSnapshot.Unavailable -> ExpressiveSectionCard(
            title = stringResource(R.string.settings_native_engine),
        ) {
            Text(stringResource(R.string.main_native_error, snapshot.message))
        }
        is NativeSnapshot.Ready -> ReadySnapshot(snapshot)
    }
}

@Composable
private fun ReadySnapshot(snapshot: NativeSnapshot.Ready) {
    ExpressiveSectionCard(
        title = stringResource(R.string.main_capabilities),
        subtitle = stringResource(R.string.main_profile, snapshot.capabilities.profileName),
    ) {
        Text(
            stringResource(
                R.string.settings_capabilities_images,
                snapshot.capabilities.imageInputs.size,
                snapshot.capabilities.imageOutputs.size,
            ),
        )
        Text(
            stringResource(
                R.string.settings_capabilities_audio,
                snapshot.capabilities.audioInputs.size,
                snapshot.capabilities.audioOutputs.size,
            ),
        )
        Text(
            stringResource(
                R.string.settings_capabilities_video,
                snapshot.capabilities.videoDecodeCodecs.size,
                snapshot.capabilities.videoEncodeCodecs.size,
            ),
        )
        Text(
            stringResource(
                R.string.settings_capabilities_containers,
                snapshot.capabilities.videoContainers.joinToString(", "),
            ),
        )
    }
    ExpressiveSectionCard(title = stringResource(R.string.main_hardware)) {
        Text(
            stringResource(
                R.string.main_cpu,
                snapshot.hardware.cpuModel,
                snapshot.hardware.architecture,
            ),
        )
        if (snapshot.hardware.backends.isEmpty()) {
            Text(stringResource(R.string.main_no_backends))
        } else {
            snapshot.hardware.backends.forEach { backend ->
                Text("${backend.name}: ${backend.capability} (${backend.deviceName})")
            }
        }
    }
    ExpressiveSectionCard(title = stringResource(R.string.main_budget)) {
        Text(
            stringResource(
                R.string.main_worker_budget,
                snapshot.budget.maxHeavyImageWorkers.toLong(),
            ),
        )
        Text(
            stringResource(
                R.string.main_scratch_budget,
                snapshot.budget.maxScratchBytes.toLong() / (1024L * 1024L),
            ),
        )
    }
}

@Composable
private fun ThemeMode.label(): String = when (this) {
    ThemeMode.DYNAMIC -> stringResource(R.string.settings_theme_dynamic)
    ThemeMode.SLEEK_WHITE -> stringResource(R.string.settings_theme_sleek_white)
    ThemeMode.SLEEK_DARK -> stringResource(R.string.settings_theme_sleek_dark)
}

@Composable
private fun DarkThemePreference.label(): String = when (this) {
    DarkThemePreference.SYSTEM -> stringResource(R.string.settings_dark_system)
    DarkThemePreference.LIGHT -> stringResource(R.string.settings_dark_light)
    DarkThemePreference.DARK -> stringResource(R.string.settings_dark_dark)
}
