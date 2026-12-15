package com.fastconv.android.ui.stack

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.MAX_STACK_FPS
import com.fastconv.android.MIN_STACK_FPS
import com.fastconv.android.R
import com.fastconv.android.formatDisplayName
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.ui.common.OutputActionButtons
import com.fastconv.android.ui.common.WorkspaceRunState
import com.fastconv.android.ui.common.progressBarState
import com.fastconv.android.ui.common.friendlyUriLabel
import com.fastconv.android.ui.common.openOutput
import com.fastconv.android.requestedFormat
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
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import kotlin.math.roundToInt

/** Stack workspace entry point: SAF pickers, ordered list and FX sheet. */
@Composable
fun StackRoute(viewModel: StackViewModel) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val startBlocked by viewModel.startBlockedState.collectAsStateWithLifecycle()
    val startFailed by viewModel.startFailedState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    var showFxSheet by rememberSaveable { mutableStateOf(false) }

    val imagePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            // Persisting grants and querying display names is Binder IPC: keep
            // it off the main thread, and retain it in the ViewModel scope so
            // a rotation cannot drop a large sequence.
            viewModel.runRetained {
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
            viewModel.runRetained {
                withContext(Dispatchers.IO) { context.persistTree(uri) }
                viewModel.setTarget(uri.toString())
            }
        }
    }

    StackContent(
        state = state,
        startBlocked = startBlocked,
        startFailed = startFailed,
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun StackContent(
    state: StackScreenState,
    startBlocked: Boolean,
    startFailed: Boolean,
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
    // Sync after process death / draft restore, where the ViewModel restarts
    // at defaults but the saveable fields restore the previous edit. Guarded
    // so a half-typed value is never reformatted under the user's fingers.
    LaunchedEffect(state.options.fps) {
        if (fpsText.toDoubleOrNull() != state.options.fps) {
            fpsText = formatNumber(state.options.fps)
        }
    }
    LaunchedEffect(state.options.loop) {
        (state.options.loop as? StackLoopMode.Custom)?.let { custom ->
            if (customLoopText.toUShortOrNull() != custom.count) {
                customLoopText = custom.count.toString()
            }
        }
    }
    val listState = rememberLazyListState()
    val runKind = state.run::class
    LaunchedEffect(runKind) {
        if (state.run !is WorkspaceRunState.Idle) {
            // One frame so the run card is measured into the list first.
            withFrameNanos { }
            val last = (listState.layoutInfo.totalItemsCount - 1).coerceAtLeast(0)
            listState.animateScrollToItem(last)
        }
    }
    val controlsEnabled = state.controlsEnabled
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

    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        // One LazyColumn for the whole page: no nested lazy list inside a
        // verticalScroll, so every row scrolls smoothly and filenames keep the
        // full width at 2.0x font scale.
        LazyColumn(
            state = listState,
            modifier = Modifier
                .fillMaxHeight()
                // Same readable measure as Convert and Settings.
                .widthIn(max = 840.dp),
            contentPadding = PaddingValues(horizontal = 24.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            item {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = stringResource(R.string.nav_stack),
                        style = LocalExpressiveTypography.current.emphasized.headlineMedium,
                        modifier = Modifier.semantics { heading() },
                    )
                    Text(
                        text = stringResource(R.string.stack_subtitle),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            item {
                ExpressiveSectionCard(title = stringResource(R.string.stack_sources_title)) {
                    if (state.items.isEmpty()) {
                        Text(
                            text = stringResource(R.string.stack_sources_empty),
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    OutlinedButton(
                        onClick = onPickImages,
                        enabled = controlsEnabled,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(stringResource(R.string.stack_add_images))
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        TextButton(
                            onClick = onSortAscending,
                            enabled = controlsEnabled && state.items.size > 1,
                        ) {
                            Text(stringResource(R.string.stack_sort_asc))
                        }
                        TextButton(
                            onClick = onSortDescending,
                            enabled = controlsEnabled && state.items.size > 1,
                        ) {
                            Text(stringResource(R.string.stack_sort_desc))
                        }
                        TextButton(
                            onClick = onReverse,
                            enabled = controlsEnabled && state.items.size > 1,
                        ) {
                            Text(stringResource(R.string.stack_reverse))
                        }
                        TextButton(
                            onClick = onClear,
                            enabled = controlsEnabled && state.items.isNotEmpty(),
                        ) {
                            Text(stringResource(R.string.stack_clear))
                        }
                    }
                }
            }

            itemsIndexed(state.items, key = { _, item -> item.id }) { index, item ->
                SourceRow(
                    index = index,
                    item = item,
                    lastIndex = state.items.lastIndex,
                    enabled = controlsEnabled,
                    onMoveUp = { onMoveUp(index) },
                    onMoveDown = { onMoveDown(index) },
                    onRemove = { onRemove(item.id) },
                )
            }

            item {
                ExpressiveSectionCard(title = stringResource(R.string.stack_output_title)) {
                    Text(
                        text = state.target?.uri?.let(::friendlyUriLabel)
                            ?: stringResource(R.string.frames_output_none),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    OutlinedButton(
                        onClick = onPickOutput,
                        enabled = controlsEnabled,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(stringResource(R.string.frames_pick_output))
                    }
                }
            }

            item {
                ExpressiveSectionCard(title = stringResource(R.string.stack_format_title)) {
                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        outputFormats.forEach { format ->
                            FilterChip(
                                selected = state.options.format?.equals(format, true) == true,
                                onClick = { onFormat(format) },
                                enabled = controlsEnabled,
                                label = { Text(formatDisplayName(format)) },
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
                        FlowRow(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            FilterChip(
                                selected = state.options.vcodec == null,
                                onClick = { onCodec(null) },
                                enabled = controlsEnabled,
                                label = { Text(stringResource(R.string.options_auto)) },
                            )
                            codecs.forEach { codec ->
                                FilterChip(
                                    selected = state.options.vcodec?.equals(codec, true) == true,
                                    onClick = { onCodec(codec) },
                                    enabled = controlsEnabled,
                                    label = { Text(formatDisplayName(codec)) },
                                )
                            }
                        }
                    }
                }
            }

            item {
                ExpressiveSectionCard(title = stringResource(R.string.stack_timing_title)) {
                    OutlinedTextField(
                        value = fpsText,
                        onValueChange = { text ->
                            fpsText = text
                            text.toDoubleOrNull()
                                ?.takeIf { it.isFinite() && it > 0.0 }
                                ?.let(onFps)
                        },
                        label = { Text(stringResource(R.string.frames_target_fps)) },
                        singleLine = true,
                        enabled = controlsEnabled,
                        isError = !fpsValid,
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                        modifier = Modifier.fillMaxWidth(),
                    )
                    if (animation) {
                        Text(
                            text = stringResource(R.string.stack_loop_title),
                            style = MaterialTheme.typography.titleSmall,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            FilterChip(
                                selected = state.options.loop == StackLoopMode.Infinite,
                                onClick = { onLoop(StackLoopMode.Infinite) },
                                enabled = controlsEnabled,
                                label = { Text(stringResource(R.string.stack_loop_infinite)) },
                            )
                            FilterChip(
                                selected = state.options.loop == StackLoopMode.Once,
                                onClick = { onLoop(StackLoopMode.Once) },
                                enabled = controlsEnabled,
                                label = { Text(stringResource(R.string.stack_loop_once)) },
                            )
                            FilterChip(
                                selected = loopNeedsCount,
                                enabled = controlsEnabled,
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
                                    text.toUShortOrNull()
                                        ?.takeIf { it > 0.toUShort() }
                                        ?.let { onLoop(StackLoopMode.Custom(it)) }
                                },
                                label = { Text(stringResource(R.string.stack_loop_count)) },
                                singleLine = true,
                                enabled = controlsEnabled,
                                isError = !customLoopValid,
                                keyboardOptions = KeyboardOptions(
                                    keyboardType = KeyboardType.Number,
                                ),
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
                        enabled = controlsEnabled,
                        valueRange = 1f..100f,
                    )
                }
            }

            // Animation encoders are CPU-only: the backend section (and its
            // MediaCodec dead end) is hidden entirely for animated formats.
            if (!animation) {
                item {
                    ExpressiveSectionCard(title = stringResource(R.string.options_video_backend)) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            EncodeBackend.all.forEach { backend ->
                                // The Stack planner has no MediaCodec encode
                                // executor, so the backend is disabled instead
                                // of a tappable dead end. While selected it
                                // stays tappable so the user can switch away.
                                val mediaCodecUnavailable = backend == EncodeBackend.MediaCodec &&
                                    state.options.backend != EncodeBackend.MediaCodec
                                FilterChip(
                                    selected = state.options.backend == backend,
                                    onClick = { onBackend(backend) },
                                    enabled = controlsEnabled && !mediaCodecUnavailable,
                                    label = {
                                        Text(
                                            stringResource(
                                                when (backend) {
                                                    EncodeBackend.Auto ->
                                                        R.string.options_backend_auto
                                                    EncodeBackend.Cpu ->
                                                        R.string.options_backend_cpu
                                                    EncodeBackend.MediaCodec ->
                                                        R.string.options_backend_mediacodec
                                                },
                                            ),
                                        )
                                    },
                                )
                            }
                        }
                        Text(
                            text = stringResource(R.string.stack_mediacodec_unavailable),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            if (visibleIssues.isNotEmpty()) {
                item {
                    ExpressiveSectionCard(
                        title = stringResource(R.string.stack_validation_title),
                    ) {
                        visibleIssues.distinct().forEach { issue ->
                            TonalStatusPill(
                                label = issue.message,
                                tone = StatusTone.ERROR,
                                modifier = Modifier.fillMaxWidth(),
                            )
                        }
                    }
                }
            }

            item {
                ExpressiveSectionCard(title = stringResource(R.string.fx_sheet_title)) {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        TonalStatusPill(
                            label = stringResource(
                                R.string.fx_active_count,
                                state.options.fx.activeCount,
                            ),
                            tone = if (state.options.fx.activeCount > 0) {
                                StatusTone.INFO
                            } else {
                                StatusTone.NEUTRAL
                            },
                        )
                        OutlinedButton(onClick = onFx, enabled = controlsEnabled) {
                            Text(stringResource(R.string.fx_edit))
                        }
                    }
                }
            }

            item {
                Button(
                    onClick = { if (state.canCancel) onCancel() else onStart() },
                    modifier = Modifier.fillMaxWidth(),
                    enabled = state.canCancel || canStart,
                ) {
                    Text(
                        stringResource(if (state.canCancel) R.string.cancel else R.string.stack_start),
                    )
                }
            }

            if (startBlocked || startFailed) {
                item {
                    TonalStatusPill(
                        label = stringResource(
                            if (startFailed) {
                                R.string.workspace_start_failed
                            } else {
                                R.string.workspace_start_blocked_busy
                            },
                        ),
                        tone = StatusTone.ERROR,
                    )
                }
            }

            // The primary button above is the single Cancel while running.
            item { RunCard(state = state, onReset = onReset) }
        }
    }
}

/** One reorderable source image row inside the page list. */
@Composable
private fun SourceRow(
    index: Int,
    item: StackItem,
    lastIndex: Int,
    enabled: Boolean,
    onMoveUp: () -> Unit,
    onMoveDown: () -> Unit,
    onRemove: () -> Unit,
) {
    val name = item.displayName ?: friendlyUriLabel(item.uri)
    Surface(
        shape = RoundedCornerShape(LocalExpressiveShapes.current.mediumCorner),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 16.dp, end = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "${index + 1}.",
                style = MaterialTheme.typography.labelLarge,
            )
            Text(
                text = name,
                style = MaterialTheme.typography.bodyMedium,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            IconButton(onClick = onMoveUp, enabled = enabled && index > 0) {
                Icon(
                    imageVector = FastconvIcons.ChevronSolidUp,
                    contentDescription = stringResource(R.string.stack_move_up_named, name),
                )
            }
            IconButton(onClick = onMoveDown, enabled = enabled && index < lastIndex) {
                Icon(
                    imageVector = FastconvIcons.ChevronSolidDown,
                    contentDescription = stringResource(R.string.stack_move_down_named, name),
                )
            }
            IconButton(onClick = onRemove, enabled = enabled) {
                Icon(
                    imageVector = FastconvIcons.Delete,
                    contentDescription = stringResource(R.string.stack_remove),
                )
            }
        }
    }
}

@Composable
private fun RunCard(
    state: StackScreenState,
    onReset: () -> Unit,
) {
    val context = LocalContext.current
    when (val run = state.run) {
        WorkspaceRunState.Idle -> Unit
        is WorkspaceRunState.Running -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_encoding),
        ) {
            // Running branch only: the resolver animates determinate-first
            // (fraction != null) and falls back to indeterminate solely when
            // no total is known yet.
            ExpressiveWavyProgressBar(state = run.progressBarState())
            Text(
                text = stringResource(
                    R.string.workspace_frame_count,
                    run.progress.completed.toString(),
                    run.progress.total?.toString() ?: "?",
                ),
                style = MaterialTheme.typography.titleMedium,
            )
        }
        is WorkspaceRunState.Completed -> ExpressiveSectionCard(
            title = stringResource(R.string.workspace_completed),
        ) {
            val count = run.outcome.outputUris.size
            TonalStatusPill(
                label = pluralStringResource(R.plurals.workspace_outputs, count, count),
                tone = StatusTone.SUCCESS,
            )
            val first = run.outcome.outputUris.firstOrNull()
            if (first != null) {
                // The completed run's format, not the current picker state.
                val mimeType = mimeTypeFor(run.request.requestedFormat, "stack")
                OutputActionButtons(
                    onOpen = { openOutput(context, first, mimeType) },
                    onShare = { shareOutputs(context, run.outcome.outputUris, mimeType) },
                )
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

private fun Context.displayName(uri: Uri): String? =
    com.fastconv.android.SafDisplayNameResolver.queryDisplayName(contentResolver, uri)
