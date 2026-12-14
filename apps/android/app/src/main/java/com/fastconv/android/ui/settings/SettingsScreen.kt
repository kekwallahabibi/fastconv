package com.fastconv.android.ui.settings

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.data.CollisionStrategy
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.MemoryPreset
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.data.SaveLocationMode
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.ui.common.friendlyUriLabel
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.ThemePreviewCard
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import com.fastconv.android.ui.theme.LocalReducedMotion
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiHardwareInfo
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Settings workspace.
 *
 * Everything is driven by one [SettingsUiState] snapshot: theme studio,
 * output/storage, memory budget, the collapsible Hardware & Codecs card and
 * the recent-conversions entry. All writes go through the callbacks into
 * [SettingsViewModel].
 */
@Composable
fun SettingsScreen(
    state: SettingsUiState,
    historyCount: Int,
    messages: kotlinx.coroutines.flow.Flow<SettingsMessage> =
        kotlinx.coroutines.flow.emptyFlow(),
    onThemeModeSelected: (ThemeMode) -> Unit,
    onDarkPreferenceSelected: (DarkThemePreference) -> Unit,
    onSaveLocationSelected: (SaveLocationMode) -> Unit,
    onCustomFolderPicked: (String, String?) -> Unit,
    onResetCustomFolder: () -> Unit,
    onCollisionStrategySelected: (CollisionStrategy) -> Unit,
    onKeepScreenAwakeChanged: (Boolean) -> Unit,
    onMemoryPresetSelected: (MemoryPreset) -> Unit,
    onRefreshHardware: () -> Unit,
    onOpenHistory: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    val writeFailed = stringResource(R.string.settings_write_failed)
    // A preference write that failed on disk stays at its old value; say so
    // instead of silently pretending the toggle took effect.
    LaunchedEffect(messages, writeFailed) {
        messages.collect { message ->
            snackbarHostState.showSnackbar(
                when (message) {
                    SettingsMessage.WriteFailed -> writeFailed
                },
            )
        }
    }
    val folderPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri ->
        if (uri != null) {
            scope.launch {
                val persisted = withContext(Dispatchers.IO) { persistTreeAccess(context, uri) }
                if (!persisted) {
                    // Without the persistable grant the folder stops working
                    // after process death; keep the previous location instead
                    // of presenting a folder that will fail later.
                    Toast.makeText(
                        context,
                        R.string.settings_folder_permission_denied,
                        Toast.LENGTH_SHORT,
                    ).show()
                    return@launch
                }
                val name = withContext(Dispatchers.IO) { queryDisplayName(context, uri) }
                onCustomFolderPicked(uri.toString(), name)
            }
        }
    }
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
                // Same display size as Convert/Frames/Stack top bars.
                style = LocalExpressiveTypography.current.emphasized.headlineMedium,
                color = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.semantics { heading() },
            )
            Text(
                text = stringResource(R.string.settings_subtitle),
                style = MaterialTheme.typography.bodyLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            AppearanceSection(
                themeSettings = state.theme,
                onThemeModeSelected = onThemeModeSelected,
                onDarkPreferenceSelected = onDarkPreferenceSelected,
            )
            OutputStorageSection(
                settings = state.output,
                onSaveLocationSelected = onSaveLocationSelected,
                onPickFolder = { folderPicker.launch(null) },
                onResetCustomFolder = onResetCustomFolder,
                onCollisionStrategySelected = onCollisionStrategySelected,
                onKeepScreenAwakeChanged = onKeepScreenAwakeChanged,
            )
            PerformanceSection(
                settings = state.output,
                budget = state.budgetPreview,
                onMemoryPresetSelected = onMemoryPresetSelected,
            )
            HardwareSection(
                hardware = state.hardware,
                onRefreshHardware = onRefreshHardware,
            )
            HistoryEntry(count = historyCount, onOpenHistory = onOpenHistory)
        }
        SnackbarHost(
            hostState = snackbarHostState,
            modifier = Modifier.align(Alignment.BottomCenter),
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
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
        // All three cards share one row of equal height: IntrinsicSize.Max
        // measures the tallest card (2.0x font scale wraps labels), weight
        // splits the width evenly and fillMaxHeight keeps the borders aligned.
        // No horizontal scroll, so no card is clipped at the right edge.
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(IntrinsicSize.Max),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            ThemeMode.entries.forEach { mode ->
                ThemePreviewCard(
                    label = mode.label(),
                    mode = mode,
                    selected = themeSettings.mode == mode,
                    onClick = { onThemeModeSelected(mode) },
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight(),
                    darkPreference = themeSettings.darkPreference,
                )
            }
        }
        if (themeSettings.mode == ThemeMode.DYNAMIC) {
            Text(
                text = stringResource(R.string.settings_dark_mode),
                style = MaterialTheme.typography.titleSmall,
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun OutputStorageSection(
    settings: OutputSettings,
    onSaveLocationSelected: (SaveLocationMode) -> Unit,
    onPickFolder: () -> Unit,
    onResetCustomFolder: () -> Unit,
    onCollisionStrategySelected: (CollisionStrategy) -> Unit,
    onKeepScreenAwakeChanged: (Boolean) -> Unit,
) {
    ExpressiveSectionCard(
        title = stringResource(R.string.settings_output_storage),
        subtitle = stringResource(R.string.settings_output_storage_subtitle),
    ) {
        Text(
            text = stringResource(R.string.settings_save_location),
            style = MaterialTheme.typography.titleSmall,
        )
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            SaveLocationMode.entries.forEach { mode ->
                FilterChip(
                    selected = settings.saveLocation == mode,
                    onClick = {
                        // Choosing the custom folder without one picked can
                        // never take effect: open the picker first and only
                        // persist the mode once a folder exists. Persisting it
                        // up front would leave "Custom folder" selected after
                        // the user cancels the picker while writes still fall
                        // back to MediaStore.
                        if (mode == SaveLocationMode.CUSTOM_FOLDER && settings.customFolderUri == null) {
                            onPickFolder()
                        } else {
                            onSaveLocationSelected(mode)
                        }
                    },
                    label = { Text(mode.label()) },
                )
            }
        }
        Text(
            text = when (settings.saveLocation) {
                SaveLocationMode.MEDIA_STORE ->
                    stringResource(R.string.settings_save_media_store_detail)
                SaveLocationMode.CUSTOM_FOLDER ->
                    settings.customFolderName
                        ?: settings.customFolderUri?.let(::friendlyUriLabel)
                        ?: stringResource(R.string.settings_save_custom_none)
            },
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        // MediaStore needs no folder picker: the system collection is the
        // target, so offering "Choose folder" there only invites a no-op.
        if (settings.saveLocation == SaveLocationMode.CUSTOM_FOLDER) {
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(onClick = onPickFolder) {
                    Text(stringResource(R.string.settings_pick_folder))
                }
                if (settings.customFolderUri != null) {
                    TextButton(onClick = onResetCustomFolder) {
                        Text(stringResource(R.string.settings_reset_folder))
                    }
                }
            }
        }
        Text(
            text = stringResource(R.string.settings_collision),
            style = MaterialTheme.typography.titleSmall,
        )
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            CollisionStrategy.entries.forEach { strategy ->
                FilterChip(
                    selected = settings.collisionStrategy == strategy,
                    onClick = { onCollisionStrategySelected(strategy) },
                    label = { Text(strategy.label()) },
                )
            }
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text(
                    text = stringResource(R.string.settings_keep_awake),
                    style = MaterialTheme.typography.titleSmall,
                )
                Text(
                    text = stringResource(R.string.settings_keep_awake_detail),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Switch(
                checked = settings.keepScreenAwake,
                onCheckedChange = onKeepScreenAwakeChanged,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PerformanceSection(
    settings: OutputSettings,
    budget: FfiResourceBudget?,
    onMemoryPresetSelected: (MemoryPreset) -> Unit,
) {
    ExpressiveSectionCard(
        title = stringResource(R.string.settings_performance),
        subtitle = stringResource(R.string.settings_performance_subtitle),
    ) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            MemoryPreset.entries.forEach { preset ->
                FilterChip(
                    selected = settings.memoryPreset == preset,
                    onClick = { onMemoryPresetSelected(preset) },
                    label = { Text(preset.label()) },
                )
            }
        }
        if (budget != null) {
            Text(
                text = stringResource(
                    R.string.settings_memory_preview,
                    budget.maxHeavyImageWorkers.toLong(),
                    (budget.maxScratchBytes / MIB).toLong(),
                    (budget.maxDecodedVideoFramePoolBytes / MIB).toLong(),
                ),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun HardwareSection(
    hardware: HardwareInspectorState,
    onRefreshHardware: () -> Unit,
) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    val reducedMotion = LocalReducedMotion.current
    val toggleLabel = stringResource(
        if (expanded) R.string.settings_hardware_collapse else R.string.settings_hardware_expand,
    )
    val chevronRotation by animateFloatAsState(
        targetValue = if (expanded) 180f else 0f,
        animationSpec = if (reducedMotion) {
            snap()
        } else {
            spring(dampingRatio = Spring.DampingRatioMediumBouncy)
        },
        label = "HardwareChevron",
    )
    // Probing is lazy: only an expanded card pays for the FFI calls.
    LaunchedEffect(expanded, hardware) {
        if (expanded && hardware is HardwareInspectorState.Idle) onRefreshHardware()
    }
    Surface(
        shape = RoundedCornerShape(LocalExpressiveShapes.current.largeCorner),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            // Collapsed this is exactly one compact row: title + chevron.
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(role = Role.Button, onClickLabel = toggleLabel) { expanded = !expanded },
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.settings_hardware_toggle),
                    style = LocalExpressiveTypography.current.emphasized.titleLarge,
                    modifier = Modifier
                        .weight(1f)
                        .semantics { heading() },
                )
                Icon(
                    imageVector = FastconvIcons.ChevronSolidDown,
                    contentDescription = null,
                    modifier = Modifier
                        .size(24.dp)
                        .rotate(chevronRotation),
                )
            }
            AnimatedVisibility(
                visible = expanded,
                enter = if (reducedMotion) {
                    fadeIn(animationSpec = snap())
                } else {
                    expandVertically(spring(dampingRatio = Spring.DampingRatioNoBouncy)) + fadeIn()
                },
                exit = if (reducedMotion) {
                    fadeOut(animationSpec = snap())
                } else {
                    shrinkVertically(spring()) + fadeOut()
                },
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    HardwareContent(hardware = hardware, onRetry = onRefreshHardware)
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun HardwareContent(
    hardware: HardwareInspectorState,
    onRetry: () -> Unit,
) {
    when (hardware) {
        HardwareInspectorState.Idle,
        HardwareInspectorState.Loading -> Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
            Text(stringResource(R.string.settings_hardware_probing))
        }

        is HardwareInspectorState.Failed -> Column {
            Text(
                text = hardware.message,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.error,
            )
            TextButton(onClick = onRetry) {
                Text(stringResource(R.string.settings_hardware_retry))
            }
        }

        is HardwareInspectorState.Ready -> ReadyHardware(
            hardware = hardware.hardware,
            profileName = hardware.capabilities.profileName,
            encoders = hardware.capabilities.videoEncodeCodecs,
            decoders = hardware.capabilities.videoDecodeCodecs,
            // Detected on the device OR compiled into this build.
            mediaCodecAvailable = hardware.capabilities.mediacodecCompiled ||
                hardware.hardware.backends.any { backend ->
                    backend.name.contains("mediacodec", ignoreCase = true)
                },
            capabilityChips = hardware.capabilityChips(),
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ReadyHardware(
    hardware: FfiHardwareInfo,
    profileName: String,
    encoders: List<String>,
    decoders: List<String>,
    mediaCodecAvailable: Boolean,
    capabilityChips: List<Pair<String, List<String>>>,
) {
    Text(
        text = stringResource(R.string.main_cpu, hardware.cpuModel, hardware.architecture),
        style = MaterialTheme.typography.bodyMedium,
    )
    Text(
        text = stringResource(R.string.main_profile, profileName),
        style = MaterialTheme.typography.labelLarge,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    val mediaCodecBackends = hardware.backends.filter {
        it.name.contains("mediacodec", ignoreCase = true)
    }
    val otherBackends = hardware.backends.filterNot {
        it.name.contains("mediacodec", ignoreCase = true)
    }
    if (hardware.backends.isEmpty()) {
        Text(
            text = stringResource(R.string.main_no_backends),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    } else if (otherBackends.isNotEmpty()) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            otherBackends.forEach { backend ->
                CapabilityChip("${backend.name}: ${backend.capability}")
            }
        }
    }
    if (mediaCodecAvailable) {
        Text(
            text = stringResource(R.string.settings_hardware_media_codec),
            style = MaterialTheme.typography.titleSmall,
        )
        if (mediaCodecBackends.isEmpty()) {
            Text(
                text = stringResource(R.string.settings_hardware_media_codec_not_detected),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                mediaCodecBackends.forEach { backend ->
                    CapabilityChip("${backend.name}: ${backend.capability}")
                }
            }
        }
    } else {
        Text(
            text = stringResource(R.string.settings_hardware_no_media_codec),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
    Text(
        text = stringResource(R.string.settings_hardware_matrix),
        style = MaterialTheme.typography.titleSmall,
    )
    // These come from the compiled CPU codec matrix, not MediaCodec.
    CodecLine(label = stringResource(R.string.settings_hardware_decoders), codecs = decoders)
    CodecLine(label = stringResource(R.string.settings_hardware_encoders), codecs = encoders)
    capabilityChips.forEach { (title, values) ->
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (values.isEmpty()) {
                Text(
                    text = stringResource(R.string.settings_hardware_none),
                    style = MaterialTheme.typography.bodySmall,
                )
            } else {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    values.forEach { value ->
                        CapabilityChip(com.fastconv.android.formatDisplayName(value))
                    }
                }
            }
        }
    }
}

@Composable
private fun CodecLine(label: String, codecs: List<String>) {
    Text(
        text = if (codecs.isEmpty()) {
            stringResource(R.string.settings_hardware_codecs_empty, label)
        } else {
            stringResource(R.string.settings_hardware_codecs, label, codecs.joinToString(", "))
        },
        style = MaterialTheme.typography.bodySmall,
    )
}

/**
 * Read-only capability badge.
 *
 * Deliberately flatter than a [FilterChip] (no selected container, no
 * interaction): a static fact must not look tappable.
 */
@Composable
private fun CapabilityChip(label: String) {
    Surface(
        shape = MaterialTheme.shapes.small,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            MaterialTheme.colorScheme.outlineVariant,
        ),
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
        )
    }
}

@Composable
private fun HistoryEntry(count: Int, onOpenHistory: () -> Unit) {
    ExpressiveSectionCard(
        title = stringResource(R.string.settings_history),
        subtitle = pluralStringResource(R.plurals.settings_history_detail, count, count),
    ) {
        OutlinedButton(onClick = onOpenHistory, modifier = Modifier.fillMaxWidth()) {
            Icon(imageVector = FastconvIcons.History, contentDescription = null)
            Text(
                text = stringResource(R.string.settings_history_open),
                modifier = Modifier.padding(start = 8.dp),
            )
        }
    }
}

/**
 * Flattens the compiled capability snapshot into labeled chip groups.
 *
 * Video decoders/encoders are omitted here: [CodecLine] already prints them
 * once above. NVENC does not exist on Android and is never advertised.
 */
@Composable
private fun HardwareInspectorState.Ready.capabilityChips(): List<Pair<String, List<String>>> =
    listOf(
        stringResource(R.string.settings_hardware_images_in) to capabilities.imageInputs,
        stringResource(R.string.settings_hardware_images_out) to capabilities.imageOutputs,
        stringResource(R.string.settings_hardware_audio_in) to capabilities.audioInputs,
        stringResource(R.string.settings_hardware_audio_out) to capabilities.audioOutputs,
        stringResource(R.string.settings_hardware_video_containers) to capabilities.videoContainers,
        stringResource(R.string.settings_hardware_animated_out) to capabilities.animatedOutputs,
    )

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

@Composable
private fun SaveLocationMode.label(): String = when (this) {
    SaveLocationMode.MEDIA_STORE -> stringResource(R.string.settings_save_media_store)
    SaveLocationMode.CUSTOM_FOLDER -> stringResource(R.string.settings_save_custom)
}

@Composable
private fun CollisionStrategy.label(): String = when (this) {
    CollisionStrategy.AUTO_NUMBER -> stringResource(R.string.settings_collision_auto)
    CollisionStrategy.OVERWRITE -> stringResource(R.string.settings_collision_overwrite)
}

@Composable
private fun MemoryPreset.label(): String = when (this) {
    MemoryPreset.AUTO -> stringResource(R.string.settings_memory_auto)
    MemoryPreset.LOW_RAM -> stringResource(R.string.settings_memory_low)
    MemoryPreset.HIGH_THROUGHPUT -> stringResource(R.string.settings_memory_high)
}

/**
 * Persists the tree grant and reports whether it succeeded. A transient-only
 * grant would silently stop working after process death, so the caller must
 * not persist the folder as the default output location without it.
 */
private fun persistTreeAccess(context: Context, uri: Uri): Boolean = try {
    context.contentResolver.takePersistableUriPermission(
        uri,
        Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION,
    )
    true
} catch (_: SecurityException) {
    false
}

/**
 * Resolves the picked folder's display name. A tree URI is not a document:
 * querying it directly can throw [UnsupportedOperationException] on providers
 * (the external storage provider among them), so tree URIs go through
 * [androidx.documentfile.provider.DocumentFile].
 */
private fun queryDisplayName(context: Context, uri: Uri): String? {
    if (android.provider.DocumentsContract.isTreeUri(uri)) {
        return com.fastconv.android.SafDisplayNameResolver.querySafely {
            androidx.documentfile.provider.DocumentFile.fromTreeUri(context, uri)?.name
        }
    }
    return com.fastconv.android.SafDisplayNameResolver.queryDisplayName(
        context.contentResolver,
        uri,
    )
}

private val MIB: ULong = 1024uL * 1024uL
