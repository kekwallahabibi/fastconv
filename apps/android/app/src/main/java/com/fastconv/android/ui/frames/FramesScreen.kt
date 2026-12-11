package com.fastconv.android.ui.frames

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.R
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.common.openFolder
import com.fastconv.android.ui.common.requestedFormat
import com.fastconv.android.ui.common.shareOutputs
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.ExpressiveWavyProgressBar
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.components.TonalStatusPill
import com.fastconv.android.ui.sheets.FxSheet
import com.fastconv.android.ui.sheets.FxTab
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import kotlin.math.roundToInt

/** Frames workspace entry point: hosts the SAF pickers and the FX sheet. */
@Composable
fun FramesRoute(viewModel: FramesViewModel) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var showFxSheet by rememberSaveable { mutableStateOf(false) }

    val videoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            // Grant persistence and name lookup are Binder IPC.
            scope.launch {
                val name = withContext(Dispatchers.IO) {
                    context.persistRead(uri)
                    context.displayName(uri)
                }
                viewModel.setSource(uri.toString(), name)
            }
        }
    }
    val outputPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri ->
        if (uri != null) {
            scope.launch {
                withContext(Dispatchers.IO) { context.persistTree(uri) }
                viewModel.setOutputDirectory(uri.toString())
            }
        }
    }

    FramesContent(
        state = state,
        capabilities = viewModel.capabilities,
        onPickVideo = { videoPicker.launch(arrayOf("video/*")) },
        onPickOutput = { outputPicker.launch(null) },
        onFormat = viewModel::setFormat,
        onQuality = viewModel::setQuality,
        onCadence = viewModel::setCadence,
        onStartFrame = viewModel::setStartFrame,
        onEndFrame = viewModel::setEndFrame,
        onFx = { showFxSheet = true },
        onStart = viewModel::start,
        onCancel = viewModel::cancel,
        onReset = viewModel::resetRun,
    )

    if (showFxSheet) {
        FxSheet(
            initial = state.options.fx,
            onApply = { draft -> viewModel.updateFx { draft } },
            onDismiss = { showFxSheet = false },
            // Extraction only applies the spatial stage.
            allowedTabs = listOf(FxTab.SPATIAL),
        )
    }
}

@Composable
private fun FramesContent(
    state: FramesScreenState,
    capabilities: FfiCompiledCapabilities,
    onPickVideo: () -> Unit,
    onPickOutput: () -> Unit,
    onFormat: (String) -> Boolean,
    onQuality: (UByte) -> Unit,
    onCadence: (FrameCadence) -> Unit,
    onStartFrame: (ULong) -> Unit,
    onEndFrame: (ULong?) -> Unit,
    onFx: () -> Unit,
    onStart: () -> Boolean,
    onCancel: () -> Boolean,
    onReset: () -> Unit,
) {
    var cadenceMode by rememberSaveable {
        mutableIntStateOf(
            when (state.options.cadence) {
                FrameCadence.All -> 0
                is FrameCadence.EveryN -> 1
                is FrameCadence.TargetFps -> 2
            },
        )
    }
    var everyText by rememberSaveable {
        mutableStateOf((state.options.cadence as? FrameCadence.EveryN)?.count?.toString() ?: "2")
    }
    var fpsText by rememberSaveable {
        mutableStateOf((state.options.cadence as? FrameCadence.TargetFps)?.fps?.toString() ?: "30")
    }
    // After process death the ViewModel restarts at its defaults while the
    // saveable text fields restore the old edit; resync once so the UI can
    // never show a cadence different from the one that will run.
    LaunchedEffect(Unit) {
        cadenceMode = when (state.options.cadence) {
            FrameCadence.All -> 0
            is FrameCadence.EveryN -> 1
            is FrameCadence.TargetFps -> 2
        }
        everyText = (state.options.cadence as? FrameCadence.EveryN)?.count?.toString()
            ?: everyText
        fpsText = (state.options.cadence as? FrameCadence.TargetFps)?.fps?.toString()
            ?: fpsText
    }
    val cadenceValid = when (cadenceMode) {
        1 -> everyText.toUIntOrNull()?.let { it > 0u } == true
        2 -> fpsText.toDoubleOrNull()?.let { it.isFinite() && it > 0.0 } == true
        else -> true
    }
    // Raw trim text can be unparseable while the ViewModel still holds the
    // previous bound; block Start until both fields parse.
    var startTextValid by rememberSaveable { mutableStateOf(true) }
    var endTextValid by rememberSaveable { mutableStateOf(true) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text(
            text = stringResource(R.string.nav_frames),
            style = LocalExpressiveTypography.current.emphasized.headlineLarge,
        )
        Text(
            text = stringResource(R.string.frames_subtitle),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        ExpressiveSectionCard(title = stringResource(R.string.frames_source_title)) {
            Text(
                text = state.source?.displayName
                    ?: state.source?.uri
                    ?: stringResource(R.string.frames_source_none),
                style = MaterialTheme.typography.bodyMedium,
            )
            OutlinedButton(onClick = onPickVideo, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.frames_pick_video))
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.frames_output_title)) {
            Text(
                text = state.outputDirectory?.uri ?: stringResource(R.string.frames_output_none),
                style = MaterialTheme.typography.bodyMedium,
            )
            OutlinedButton(onClick = onPickOutput, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.frames_pick_output))
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.frames_format_title)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                capabilities.imageOutputs.forEach { format ->
                    FilterChip(
                        selected = state.options.format?.equals(format, true) == true,
                        onClick = { onFormat(format) },
                        label = { Text(format.uppercase()) },
                    )
                }
            }
            if (state.options.showsQuality) {
                Text(
                    text = stringResource(
                        R.string.frames_quality,
                        state.options.effectiveQuality?.toInt() ?: 0,
                    ),
                    style = MaterialTheme.typography.titleSmall,
                )
                Slider(
                    value = state.options.quality.toFloat(),
                    onValueChange = { onQuality(it.roundToInt().toUByte()) },
                    valueRange = 1f..100f,
                )
            } else {
                Text(
                    text = stringResource(R.string.frames_lossless_note),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.frames_cadence_title)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(
                    selected = cadenceMode == 0,
                    onClick = {
                        cadenceMode = 0
                        onCadence(FrameCadence.All)
                    },
                    label = { Text(stringResource(R.string.frames_cadence_all)) },
                )
                FilterChip(
                    selected = cadenceMode == 1,
                    onClick = {
                        cadenceMode = 1
                        everyText.toUIntOrNull()?.takeIf { it > 0u }?.let {
                            onCadence(FrameCadence.EveryN(it))
                        }
                    },
                    label = { Text(stringResource(R.string.frames_cadence_every)) },
                )
                FilterChip(
                    selected = cadenceMode == 2,
                    onClick = {
                        cadenceMode = 2
                        fpsText.toDoubleOrNull()?.takeIf { it.isFinite() && it > 0.0 }?.let {
                            onCadence(FrameCadence.TargetFps(it))
                        }
                    },
                    label = { Text(stringResource(R.string.frames_cadence_fps)) },
                )
            }
            when (cadenceMode) {
                1 -> OutlinedTextField(
                    value = everyText,
                    onValueChange = { text ->
                        everyText = text
                        text.toUIntOrNull()?.takeIf { it > 0u }?.let {
                            onCadence(FrameCadence.EveryN(it))
                        }
                    },
                    label = { Text(stringResource(R.string.frames_every_n)) },
                    singleLine = true,
                    isError = !cadenceValid,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    modifier = Modifier.fillMaxWidth(),
                )
                2 -> OutlinedTextField(
                    value = fpsText,
                    onValueChange = { text ->
                        fpsText = text
                        text.toDoubleOrNull()?.takeIf { it.isFinite() && it > 0.0 }?.let {
                            onCadence(FrameCadence.TargetFps(it))
                        }
                    },
                    label = { Text(stringResource(R.string.frames_target_fps)) },
                    singleLine = true,
                    isError = !cadenceValid,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.frames_trim_title)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FrameNumberField(
                    label = stringResource(R.string.frames_trim_start),
                    value = state.options.startFrame,
                    onValue = onStartFrame,
                    onValidity = { startTextValid = it },
                    modifier = Modifier.weight(1f),
                )
                FrameEndField(
                    value = state.options.endFrame,
                    onValue = onEndFrame,
                    onValidity = { endTextValid = it },
                    modifier = Modifier.weight(1f),
                )
            }
            if (!state.options.trimIsValid) {
                TonalStatusPill(
                    label = stringResource(R.string.frames_trim_invalid),
                    tone = StatusTone.ERROR,
                )
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.fx_sheet_title)) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                TonalStatusPill(
                    label = stringResource(R.string.fx_active_count, state.options.fx.activeCount),
                    tone = if (state.options.fx.activeCount > 0) {
                        StatusTone.INFO
                    } else {
                        StatusTone.NEUTRAL
                    },
                )
                OutlinedButton(onClick = onFx) {
                    Text(stringResource(R.string.fx_edit))
                }
            }
        }

        Button(
            onClick = { if (state.canCancel) onCancel() else onStart() },
            modifier = Modifier.fillMaxWidth(),
            enabled = state.canCancel ||
                (state.canStart && cadenceValid && startTextValid && endTextValid),
        ) {
            Text(
                stringResource(if (state.canCancel) R.string.cancel else R.string.frames_start),
            )
        }

        RunCard(state = state, onCancel = onCancel, onReset = onReset)
    }
}

@Composable
private fun FrameNumberField(
    label: String,
    value: ULong,
    onValue: (ULong) -> Unit,
    onValidity: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    var text by rememberSaveable(value) { mutableStateOf(value.toString()) }
    OutlinedTextField(
        value = text,
        onValueChange = {
            text = it
            val parsed = it.toULongOrNull()
            onValidity(parsed != null)
            parsed?.let(onValue)
        },
        label = { Text(label) },
        singleLine = true,
        isError = text.toULongOrNull() == null,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
        modifier = modifier,
    )
}

@Composable
private fun FrameEndField(
    value: ULong?,
    onValue: (ULong?) -> Unit,
    onValidity: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    var text by rememberSaveable(value) { mutableStateOf(value?.toString().orEmpty()) }
    OutlinedTextField(
        value = text,
        onValueChange = {
            text = it
            if (it.isEmpty()) {
                onValidity(true)
                onValue(null)
            } else {
                val parsed = it.toULongOrNull()
                onValidity(parsed != null)
                parsed?.let(onValue)
            }
        },
        label = { Text(stringResource(R.string.frames_trim_end)) },
        singleLine = true,
        isError = text.isNotEmpty() && text.toULongOrNull() == null,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
        modifier = modifier,
    )
}

@Composable
private fun RunCard(
    state: FramesScreenState,
    onCancel: () -> Boolean,
    onReset: () -> Unit,
) {
    val context = LocalContext.current
    when (val run = state.run) {
        WorkspaceRunState.Idle -> Unit
        is WorkspaceRunState.Running -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_extracting),
        ) {
            val fraction = run.progress.fraction
            if (fraction != null) {
                val progress = fraction
                ExpressiveWavyProgressBar(progress = { progress })
            } else {
                ExpressiveWavyProgressBar()
            }
            Text(
                text = stringResource(
                    R.string.workspace_frame_count,
                    run.progress.completed.toString(),
                    run.progress.total?.toString() ?: "?",
                ),
                style = MaterialTheme.typography.titleMedium,
            )
            OutlinedButton(onClick = { onCancel() }, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.cancel))
            }
        }
        is WorkspaceRunState.Completed -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_completed),
        ) {
            TonalStatusPill(
                label = stringResource(R.string.workspace_outputs, run.outcome.outputUris.size),
                tone = StatusTone.SUCCESS,
            )
            // The completed run's own target, not whatever was picked since.
            val output = run.request.target
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { openFolder(context, output.uri) }) {
                    Text(stringResource(R.string.convert_output))
                }
                if (run.outcome.outputUris.isNotEmpty()) {
                    OutlinedButton(
                        onClick = {
                            shareOutputs(
                                context,
                                run.outcome.outputUris,
                                mimeTypeFor(
                                    run.request.requestedFormat,
                                    output.displayName ?: "frame.png",
                                ),
                            )
                        },
                    ) {
                        Text(stringResource(R.string.convert_share))
                    }
                }
            }
            TextButton(onClick = onReset) {
                Text(stringResource(R.string.workspace_dismiss))
            }
        }
        is WorkspaceRunState.Failed -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_failed),
        ) {
            TonalStatusPill(label = run.reason, tone = StatusTone.ERROR)
            TextButton(onClick = onReset) {
                Text(stringResource(R.string.workspace_dismiss))
            }
        }
        WorkspaceRunState.Cancelled -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_cancelled),
        ) {
            TextButton(onClick = onReset) {
                Text(stringResource(R.string.workspace_dismiss))
            }
        }
    }
}

/** Persists the read grant when the provider allows it; transient grants still work. */
private fun Context.persistRead(uri: Uri) {
    try {
        contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (_: SecurityException) {
        // Some pickers only grant a transient permission; the URI stays usable.
    }
}

private fun Context.persistTree(uri: Uri) {
    try {
        contentResolver.takePersistableUriPermission(
            uri,
            Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION,
        )
    } catch (_: SecurityException) {
        // Tree access remains transient; writing still works in this process.
    }
}

private fun Context.displayName(uri: Uri): String? = try {
    contentResolver
        .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
} catch (_: SecurityException) {
    null
} catch (_: IllegalArgumentException) {
    null
}
