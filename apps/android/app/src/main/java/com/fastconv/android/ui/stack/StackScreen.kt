package com.fastconv.android.ui.stack

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.MAX_STACK_FPS
import com.fastconv.android.MIN_STACK_FPS
import com.fastconv.android.R
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.common.openOutput
import com.fastconv.android.ui.common.requestedFormat
import com.fastconv.android.ui.common.shareOutputs
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.ExpressiveWavyProgressBar
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.components.TonalStatusPill
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.FxSheet
import com.fastconv.android.ui.sheets.FxTab
import com.fastconv.android.ui.sheets.formatNumber
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import kotlin.math.roundToInt

/** Stack workspace entry point: SAF pickers, ordered list and FX sheet. */
@Composable
fun StackRoute(viewModel: StackViewModel) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var showFxSheet by rememberSaveable { mutableStateOf(false) }

    val imagePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            // Persisting grants and querying display names is Binder IPC: keep
            // it off the main thread for large sequences and cloud providers.
            scope.launch {
                val items = withContext(Dispatchers.IO) {
                    uris.forEach(context::persistRead)
                    uris.map { uri ->
                        StackItem(
                            uri = uri.toString(),
                            displayName = context.displayName(uri),
                        )
                    }
                }
                viewModel.add(items)
            }
        }
    }
    val outputPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri ->
        if (uri != null) {
            scope.launch {
                withContext(Dispatchers.IO) { context.persistTree(uri) }
                viewModel.setTarget(uri.toString())
            }
        }
    }

    StackContent(
        state = state,
        capabilities = viewModel.capabilities,
        outputFormats = viewModel.outputFormats,
        codecs = viewModel.codecs,
        onPickImages = { imagePicker.launch(arrayOf("image/*")) },
        onPickOutput = { outputPicker.launch(null) },
        onMoveUp = viewModel::moveUp,
        onMoveDown = viewModel::moveDown,
        onRemove = viewModel::remove,
        onSortAscending = viewModel::sortAscending,
        onSortDescending = viewModel::sortDescending,
        onReverse = viewModel::reverse,
        onClear = viewModel::clear,
        onFormat = viewModel::setFormat,
        onCodec = viewModel::setCodec,
        onFps = viewModel::setFps,
        onLoop = viewModel::setLoop,
        onQuality = viewModel::setQuality,
        onBackend = viewModel::setBackend,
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
            // Stacking only applies the spatial stage.
            allowedTabs = listOf(FxTab.SPATIAL),
        )
    }
}

@Composable
private fun StackContent(
    state: StackScreenState,
    capabilities: FfiCompiledCapabilities,
    outputFormats: List<String>,
    codecs: List<String>,
    onPickImages: () -> Unit,
    onPickOutput: () -> Unit,
    onMoveUp: (Int) -> Boolean,
    onMoveDown: (Int) -> Boolean,
    onRemove: (String) -> Boolean,
    onSortAscending: () -> Unit,
    onSortDescending: () -> Unit,
    onReverse: () -> Unit,
    onClear: () -> Unit,
    onFormat: (String) -> Boolean,
    onCodec: (String?) -> Boolean,
    onFps: (Double) -> Unit,
    onLoop: (StackLoopMode) -> Unit,
    onQuality: (UByte) -> Unit,
    onBackend: (EncodeBackend) -> Unit,
    onFx: () -> Unit,
    onStart: () -> Boolean,
    onCancel: () -> Boolean,
    onReset: () -> Unit,
) {
    var fpsText by rememberSaveable { mutableStateOf(formatNumber(state.options.fps)) }
    var customLoopText by rememberSaveable {
        mutableStateOf((state.options.loop as? StackLoopMode.Custom)?.count?.toString() ?: "2")
    }
    // Sync once after process death, where the ViewModel restarts at defaults
    // but the saveable fields restore the previous edit.
    LaunchedEffect(Unit) {
        fpsText = formatNumber(state.options.fps)
        customLoopText = (state.options.loop as? StackLoopMode.Custom)?.count?.toString()
            ?: customLoopText
    }
    val fpsValid = fpsText.toDoubleOrNull()?.let {
        it.isFinite() && it >= MIN_STACK_FPS && it <= MAX_STACK_FPS
    } == true
    val customLoopValid = customLoopText.toUShortOrNull()?.let { it > 0.toUShort() } == true
    val animation = state.options.isAnimation(capabilities)
    // Derived from the ViewModel so the chip and the submitted loop can never
    // diverge after a format switch or process death.
    val loopNeedsCount = animation && state.options.loop is StackLoopMode.Custom
    val canStart = state.canStart && fpsValid && (!loopNeedsCount || customLoopValid)
    // Missing-input issues are obvious from the empty pickers; show the rest
    // so a disabled Start button always has a visible reason.
    val visibleIssues = state.issues.filter {
        it != StackValidationIssue.NoSources &&
            it != StackValidationIssue.NoTarget &&
            it != StackValidationIssue.NoFormat
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text(
            text = stringResource(R.string.nav_stack),
            style = LocalExpressiveTypography.current.emphasized.headlineLarge,
        )
        Text(
            text = stringResource(R.string.stack_subtitle),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        ExpressiveSectionCard(title = stringResource(R.string.stack_sources_title)) {
            if (state.items.isEmpty()) {
                Text(
                    text = stringResource(R.string.stack_sources_empty),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            // Bounded lazy list: hundreds of picked frames must not compose
            // every row (and its buttons) at once.
            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 320.dp),
            ) {
                itemsIndexed(state.items, key = { _, item -> item.id }) { index, item ->
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "${index + 1}.",
                            style = MaterialTheme.typography.labelLarge,
                        )
                        Text(
                            text = item.displayName ?: item.uri,
                            style = MaterialTheme.typography.bodyMedium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f),
                        )
                        IconButton(
                            onClick = { onMoveUp(index) },
                            enabled = index > 0,
                        ) {
                            Icon(
                                imageVector = FastconvIcons.ChevronSolidUp,
                                contentDescription = stringResource(R.string.stack_move_up),
                            )
                        }
                        IconButton(
                            onClick = { onMoveDown(index) },
                            enabled = index < state.items.lastIndex,
                        ) {
                            Icon(
                                imageVector = FastconvIcons.ChevronSolidDown,
                                contentDescription = stringResource(R.string.stack_move_down),
                            )
                        }
                        IconButton(onClick = { onRemove(item.id) }) {
                            Icon(
                                imageVector = Icons.Filled.Close,
                                contentDescription = stringResource(R.string.stack_remove),
                            )
                        }
                    }
                }
            }
            OutlinedButton(onClick = onPickImages, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.stack_add_images))
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                TextButton(onClick = onSortAscending, enabled = state.items.size > 1) {
                    Text(stringResource(R.string.stack_sort_asc))
                }
                TextButton(onClick = onSortDescending, enabled = state.items.size > 1) {
                    Text(stringResource(R.string.stack_sort_desc))
                }
                TextButton(onClick = onReverse, enabled = state.items.size > 1) {
                    Text(stringResource(R.string.stack_reverse))
                }
                TextButton(onClick = onClear, enabled = state.items.isNotEmpty()) {
                    Text(stringResource(R.string.stack_clear))
                }
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.stack_output_title)) {
            Text(
                text = state.target?.uri ?: stringResource(R.string.frames_output_none),
                style = MaterialTheme.typography.bodyMedium,
            )
            OutlinedButton(onClick = onPickOutput, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.frames_pick_output))
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.stack_format_title)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                outputFormats.forEach { format ->
                    FilterChip(
                        selected = state.options.format?.equals(format, true) == true,
                        onClick = { onFormat(format) },
                        label = { Text(format.uppercase()) },
                    )
                }
            }
            if (state.options.format?.let { format ->
                    capabilities.videoContainers.any { it.equals(format, true) }
                } == true
            ) {
                Text(
                    text = stringResource(R.string.stack_codec_title),
                    style = MaterialTheme.typography.titleSmall,
                )
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    FilterChip(
                        selected = state.options.vcodec == null,
                        onClick = { onCodec(null) },
                        label = { Text(stringResource(R.string.options_auto)) },
                    )
                    codecs.forEach { codec ->
                        FilterChip(
                            selected = state.options.vcodec?.equals(codec, true) == true,
                            onClick = { onCodec(codec) },
                            label = { Text(codec.uppercase()) },
                        )
                    }
                }
            }
        }

        ExpressiveSectionCard(title = stringResource(R.string.stack_timing_title)) {
            OutlinedTextField(
                value = fpsText,
                onValueChange = { text ->
                    fpsText = text
                    text.toDoubleOrNull()?.takeIf { it.isFinite() && it > 0.0 }?.let(onFps)
                },
                label = { Text(stringResource(R.string.frames_target_fps)) },
                singleLine = true,
                isError = !fpsValid,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                modifier = Modifier.fillMaxWidth(),
            )
            if (animation) {
                Text(
                    text = stringResource(R.string.stack_loop_title),
                    style = MaterialTheme.typography.titleSmall,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(
                        selected = state.options.loop == StackLoopMode.Infinite,
                        onClick = { onLoop(StackLoopMode.Infinite) },
                        label = { Text(stringResource(R.string.stack_loop_infinite)) },
                    )
                    FilterChip(
                        selected = state.options.loop == StackLoopMode.Once,
                        onClick = { onLoop(StackLoopMode.Once) },
                        label = { Text(stringResource(R.string.stack_loop_once)) },
                    )
                    FilterChip(
                        selected = loopNeedsCount,
                        onClick = {
                            // Always commit a valid count so the field appears.
                            val count = customLoopText.toUShortOrNull()
                                ?.takeIf { it > 0.toUShort() }
                                ?: 2.toUShort()
                            if (count.toString() != customLoopText) {
                                customLoopText = count.toString()
                            }
                            onLoop(StackLoopMode.Custom(count))
                        },
                        label = { Text(stringResource(R.string.stack_loop_custom)) },
                    )
                }
                if (loopNeedsCount) {
                    OutlinedTextField(
                        value = customLoopText,
                        onValueChange = { text ->
                            customLoopText = text
                            text.toUShortOrNull()?.takeIf { it > 0.toUShort() }?.let {
                                onLoop(StackLoopMode.Custom(it))
                            }
                        },
                        label = { Text(stringResource(R.string.stack_loop_count)) },
                        singleLine = true,
                        isError = !customLoopValid,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }
            Text(
                text = stringResource(R.string.frames_quality, state.options.quality.toInt()),
                style = MaterialTheme.typography.titleSmall,
            )
            Slider(
                value = state.options.quality.toFloat(),
                onValueChange = { onQuality(it.roundToInt().toUByte()) },
                valueRange = 1f..100f,
            )
        }

        ExpressiveSectionCard(title = stringResource(R.string.options_video_backend)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                EncodeBackend.all.forEach { backend ->
                    FilterChip(
                        selected = state.options.backend == backend,
                        onClick = { onBackend(backend) },
                        label = {
                            Text(
                                stringResource(
                                    when (backend) {
                                        EncodeBackend.Auto -> R.string.options_backend_auto
                                        EncodeBackend.Cpu -> R.string.options_backend_cpu
                                        EncodeBackend.MediaCodec -> R.string.options_backend_mediacodec
                                    },
                                ),
                            )
                        },
                    )
                }
            }
        }

        if (visibleIssues.isNotEmpty()) {
            ExpressiveSectionCard(title = stringResource(R.string.fx_validation_title)) {
                visibleIssues.distinct().forEach { issue ->
                    TonalStatusPill(
                        label = issue.message,
                        tone = StatusTone.ERROR,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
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
            enabled = state.canCancel || canStart,
        ) {
            Text(stringResource(if (state.canCancel) R.string.cancel else R.string.stack_start))
        }

        RunCard(state = state, onCancel = onCancel, onReset = onReset)
    }
}

@Composable
private fun RunCard(
    state: StackScreenState,
    onCancel: () -> Boolean,
    onReset: () -> Unit,
) {
    val context = LocalContext.current
    when (val run = state.run) {
        WorkspaceRunState.Idle -> Unit
        is WorkspaceRunState.Running -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_encoding),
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
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                val first = run.outcome.outputUris.firstOrNull()
                if (first != null) {
                    // The completed run's format, not the current picker state.
                    val mimeType = mimeTypeFor(run.request.requestedFormat, "stack")
                    OutlinedButton(onClick = { openOutput(context, first, mimeType) }) {
                        Text(stringResource(R.string.convert_open))
                    }
                    OutlinedButton(
                        onClick = { shareOutputs(context, run.outcome.outputUris, mimeType) },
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

private fun Context.persistRead(uri: Uri) {
    try {
        contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (_: SecurityException) {
        // Transient grants still work for this process.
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
