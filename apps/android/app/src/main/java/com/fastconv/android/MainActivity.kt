package com.fastconv.android

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.data.ThemePreferences
import com.fastconv.android.data.themePreferencesDataStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiResourceBudget

class MainActivity : ComponentActivity() {
    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestNotificationPermissionIfNeeded()
        val engine = NativeFastconvEngine(applicationContext)
        // Edge-to-edge (including the system bar icon contrast) is applied by
        // FastconvTheme once the resolved light/dark scheme is known.
        val themePreferences = ThemePreferences(applicationContext.themePreferencesDataStore)
        setContent {
            // Unloaded is a distinct state: rendering with defaults first would
            // flash the wrong theme (and system bar contrast) when the saved
            // settings differ from the system state.
            val themeSettings by themePreferences.settings.collectAsStateWithLifecycle(
                initialValue = null,
            )
            themeSettings?.let { settings ->
                FastconvTheme(themeSettings = settings) {
                    FastconvHomeScreen(engine)
                }
            }
        }
    }

    /** The foreground conversion notification needs POST_NOTIFICATIONS on Android 13+. */
    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.POST_NOTIFICATIONS,
        ) == PackageManager.PERMISSION_GRANTED
        if (!granted) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }
}

/** Snapshot of the native engine rendered by the home screen. */
private sealed interface NativeSnapshot {
    data object Loading : NativeSnapshot

    data class Unavailable(val message: String) : NativeSnapshot

    data class Ready(
        val capabilities: FfiCompiledCapabilities,
        val hardware: FfiHardwareInfo,
        val budget: FfiResourceBudget,
    ) : NativeSnapshot
}

@Composable
private fun rememberNativeSnapshot(engine: FastconvEngine): NativeSnapshot {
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

@Composable
internal fun FastconvHomeScreen(engine: FastconvEngine) {
    val snapshot = rememberNativeSnapshot(engine)
    Scaffold(modifier = Modifier.fillMaxSize()) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text(stringResource(R.string.main_title), style = MaterialTheme.typography.headlineLarge)
            Text(stringResource(R.string.main_subtitle), style = MaterialTheme.typography.bodyLarge)
            when (val current = snapshot) {
                NativeSnapshot.Loading -> Row(
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    CircularProgressIndicator()
                    Text(stringResource(R.string.main_loading))
                }
                is NativeSnapshot.Unavailable -> Text(
                    stringResource(R.string.main_native_error, current.message),
                )
                is NativeSnapshot.Ready -> NativeSummary(current)
            }
        }
    }
}

@Composable
private fun NativeSummary(snapshot: NativeSnapshot.Ready) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.main_capabilities), style = MaterialTheme.typography.titleMedium)
            Text(stringResource(R.string.main_profile, snapshot.capabilities.profileName))
            Text(
                "Images: ${snapshot.capabilities.imageInputs.size} in / " +
                    "${snapshot.capabilities.imageOutputs.size} out",
            )
            Text(
                "Audio: ${snapshot.capabilities.audioInputs.size} in / " +
                    "${snapshot.capabilities.audioOutputs.size} out",
            )
            Text(
                "Video: ${snapshot.capabilities.videoDecodeCodecs.size} decode / " +
                    "${snapshot.capabilities.videoEncodeCodecs.size} encode",
            )
        }
    }
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.main_hardware), style = MaterialTheme.typography.titleMedium)
            Text(stringResource(R.string.main_cpu, snapshot.hardware.cpuModel, snapshot.hardware.architecture))
            if (snapshot.hardware.backends.isEmpty()) {
                Text(stringResource(R.string.main_no_backends))
            } else {
                snapshot.hardware.backends.forEach { backend ->
                    Text("${backend.name}: ${backend.capability} (${backend.deviceName})")
                }
            }
        }
    }
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.main_budget), style = MaterialTheme.typography.titleMedium)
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
}
