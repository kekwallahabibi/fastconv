package com.fastconv.android.ui.convert

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material3.Button
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.R
import com.fastconv.android.ui.components.CapabilityChip
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.ExpressiveWarningBanner
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.components.TonalStatusPill
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import com.fastconv.android.ui.theme.rememberExpressiveMorphShape
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Convert workspace entry point: hosts the SAF pickers and the modal sheets,
 * while the queue itself lives in the shared [ConvertViewModel].
 */
@Composable
fun ConvertRoute(
    viewModel: ConvertViewModel,
    sharedIntake: SharedIntake,
    onSharedIntakeConsumed: (Int) -> Unit,
    historyCount: Int = 0,
    onOpenHistory: () -> Unit = {},
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    // Survive rotation: an open sheet and its pending format choice are state,
    // not transient composition state.
    var targetSheetJobId by rememberSaveable { mutableStateOf<String?>(null) }
    var targetSheetOpen by rememberSaveable { mutableStateOf(false) }
    var showFxSheet by rememberSaveable { mutableStateOf(false) }
    var showEncodingSheet by rememberSaveable { mutableStateOf(false) }

    val addMediaLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            // Grant persistence and name lookup are Binder IPC, and the
            // result must survive a rotation: run it in the ViewModel scope.
            val appContext = context.applicationContext
            viewModel.runRetained {
                val intake = withContext(Dispatchers.IO) {
                    uris.map { uri -> appContext.toIntakeMedia(uri) }
                }
                viewModel.addIntake(intake)
            }
        }
    }
    val outputTreeLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocumentTree(),
    ) { uri ->
        if (uri != null) {
            val appContext = context.applicationContext
            viewModel.runRetained {
                withContext(Dispatchers.IO) { appContext.persistTreePermission(uri) }
                viewModel.setOutputTarget(uri.toString())
            }
        }
    }

    LaunchedEffect(sharedIntake.sequence) {
        val queued = sharedIntake.items
        if (queued.isNotEmpty()) {
            viewModel.addIntake(queued)
            // Consume only what this effect enqueued: a share appended while
            // the effect was pending must stay pending.
            onSharedIntakeConsumed(queued.size)
        }
    }

    ConvertContent(
        state = state,
        capabilities = viewModel.capabilities,
        targetSheetOpen = targetSheetOpen,
        onAddMedia = {
            addMediaLauncher.launch(arrayOf("image/*", "video/*", "audio/*"))
        },
        onOpenHistory = onOpenHistory,
        historyCount = historyCount,
        onPickOutput = { outputTreeLauncher.launch(null) },
        onFilter = viewModel::setFilter,
        onRemove = viewModel::remove,
        onRetry = viewModel::requeue,
        onTarget = { job ->
            targetSheetJobId = job.id
            targetSheetOpen = true
        },
        onPrimary = viewModel::startOrCancel,
        onTrailing = {
            targetSheetJobId = null
            targetSheetOpen = true
        },
        onFx = { showFxSheet = true },
        onEncoding = { showEncodingSheet = true },
    )

    if (targetSheetOpen) {
        val jobId = targetSheetJobId
        val affected = jobId
            ?.let { id -> state.jobs.filter { it.id == id } }
            ?: state.jobs
        val currentFormat = if (jobId == null) {
            state.jobs.mapNotNull { it.targetFormat }.distinct().singleOrNull()
        } else {
            affected.firstOrNull()?.targetFormat
        }
        TargetFormatSheet(
            jobs = affected,
            currentFormat = currentFormat,
            capabilities = viewModel.capabilities,
            onDismiss = { targetSheetOpen = false },
            onApply = { format ->
                if (jobId == null) {
                    viewModel.setTargetForAll(format)
                } else {
                    viewModel.setTarget(jobId, format)
                }
            },
        )
    }
    if (showFxSheet) {
        com.fastconv.android.ui.sheets.FxSheet(
            initial = state.options.fx,
            onApply = { draft -> viewModel.updateOptions { it.copy(fx = draft) } },
            onDismiss = { showFxSheet = false },
            allowedTabs = fxTabs(state.jobs, viewModel.capabilities),
        )
    }
    if (showEncodingSheet) {
        com.fastconv.android.ui.sheets.OptionsSheet(
            targets = optionsTargets(state.jobs, viewModel.capabilities),
            initial = state.options.toOptionsDraft(),
            capabilities = viewModel.capabilities,
            onApply = { draft -> viewModel.updateOptions { draft.toConvertOptions(it) } },
            onDismiss = { showEncodingSheet = false },
            formats = targetFormatsFor(state.jobs, viewModel.capabilities),
        )
    }
}

/** Families present in the queue drive the shared sheet's sections. */
private fun optionsTargets(
    jobs: List<ConvertJob>,
    capabilities: FfiCompiledCapabilities,
): Set<com.fastconv.android.ui.sheets.OptionsTarget> {
    val targets = jobs.mapNotNull { job ->
        val kind = job.kind ?: return@mapNotNull null
        val format = job.targetFormat
        when {
            // A video extracted to audio runs the audio path: show the audio
            // controls, not video ones the request never reads.
            kind == MediaKind.VIDEO &&
                format != null &&
                TargetFormatResolver.isAudioExtraction(kind, format, capabilities) ->
                com.fastconv.android.ui.sheets.OptionsTarget.AUDIO
            kind == MediaKind.IMAGE -> com.fastconv.android.ui.sheets.OptionsTarget.IMAGE
            kind == MediaKind.AUDIO -> com.fastconv.android.ui.sheets.OptionsTarget.AUDIO
            else -> com.fastconv.android.ui.sheets.OptionsTarget.VIDEO
        }
    }.toSet()
    return targets.ifEmpty { com.fastconv.android.ui.sheets.OptionsTarget.entries.toSet() }
}

/**
 * Pending target formats grouped by the request family that will consume
 * them. Terminal jobs are excluded so a finished batch never narrows the next
 * one's codec list, and a video extracted to audio counts as audio.
 */
private fun targetFormatsFor(
    jobs: List<ConvertJob>,
    capabilities: FfiCompiledCapabilities,
): com.fastconv.android.ui.sheets.TargetFormats {
    fun ConvertJob.canonical(): String? =
        targetFormat?.let(TargetFormatResolver::canonicalFormat)

    val pending = jobs.filter { job -> job.status == JobStatus.QUEUED }
    val isExtraction = { job: ConvertJob ->
        job.kind == MediaKind.VIDEO &&
            job.targetFormat != null &&
            TargetFormatResolver.isAudioExtraction(
                MediaKind.VIDEO,
                job.targetFormat,
                capabilities,
            )
    }
    return com.fastconv.android.ui.sheets.TargetFormats(
        image = pending.filter { it.kind == MediaKind.IMAGE }
            .mapNotNull { it.canonical() }.toSet(),
        audio = pending.filter { it.kind == MediaKind.AUDIO || isExtraction(it) }
            .mapNotNull { it.canonical() }.toSet(),
        video = pending.filter { it.kind == MediaKind.VIDEO && !isExtraction(it) }
            .mapNotNull { it.canonical() }.toSet(),
    )
}

/** FX stages the queue's resolved request paths can actually carry. */
private fun fxTabs(
    jobs: List<ConvertJob>,
    capabilities: FfiCompiledCapabilities,
): List<com.fastconv.android.ui.sheets.FxTab> {
    val targets = optionsTargets(jobs, capabilities)
    return buildList {
        if (
            com.fastconv.android.ui.sheets.OptionsTarget.IMAGE in targets ||
            com.fastconv.android.ui.sheets.OptionsTarget.VIDEO in targets
        ) {
            add(com.fastconv.android.ui.sheets.FxTab.SPATIAL)
        }
        if (com.fastconv.android.ui.sheets.OptionsTarget.VIDEO in targets) {
            add(com.fastconv.android.ui.sheets.FxTab.TEMPORAL)
        }
        if (
            com.fastconv.android.ui.sheets.OptionsTarget.AUDIO in targets ||
            com.fastconv.android.ui.sheets.OptionsTarget.VIDEO in targets
        ) {
            add(com.fastconv.android.ui.sheets.FxTab.AUDIO)
        }
    }.ifEmpty { listOf(com.fastconv.android.ui.sheets.FxTab.SPATIAL) }
}

@Composable
private fun ConvertContent(
    state: ConvertScreenState,
    capabilities: FfiCompiledCapabilities,
    targetSheetOpen: Boolean,
    onAddMedia: () -> Unit,
    onOpenHistory: () -> Unit,
    historyCount: Int,
    onPickOutput: () -> Unit,
    onFilter: (ConvertFilter) -> Unit,
    onRemove: (String) -> Unit,
    onRetry: (String) -> Unit,
    onTarget: (ConvertJob) -> Unit,
    onPrimary: () -> Unit,
    onTrailing: () -> Unit,
    onFx: () -> Unit,
    onEncoding: () -> Unit,
) {
    Column(
        Modifier.fillMaxSize(),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        ConvertTopBar(state.statusSummary, onAddMedia, onOpenHistory, historyCount)
        // "All 0 / Video 0 / Images 0 / Audio 0" is noise on an empty queue.
        if (state.jobs.isNotEmpty()) {
            FilterChipRow(
                counts = state.counts,
                selected = state.filter,
                onSelected = onFilter,
            )
        }
        // Surface the destructive target choice outside the sheet too: the
        // user must see that the video stream will be dropped before starting.
        if (state.hasAudioExtractionWarning) {
            ExpressiveWarningBanner(
                message = stringResource(R.string.convert_audio_extraction_screen_warning),
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
            )
        }
        if (state.jobs.isEmpty()) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .widthIn(max = TabletContentWidth)
                    .verticalScroll(rememberScrollState())
                    .padding(16.dp),
            ) {
                EmptyStateCard(capabilities = capabilities, onAddMedia = onAddMedia)
            }
        } else {
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .widthIn(max = TabletContentWidth),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(state.visibleJobs, key = { it.id }) { job ->
                    ExpressiveJobCard(
                        job = job,
                        capabilities = capabilities,
                        onRemove = { onRemove(job.id) },
                        onRetry = { onRetry(job.id) },
                        onTargetClick = { onTarget(job) },
                        controlsEnabled = state.controlsEnabled,
                    )
                }
                if (state.visibleJobs.isEmpty()) {
                    item { FilterEmptyCard(filter = state.filter) }
                }
            }
        }
        ConvertActionDock(
            state = state,
            targetSheetOpen = targetSheetOpen,
            onPrimary = onPrimary,
            onTrailing = onTrailing,
            onFx = onFx,
            onEncoding = onEncoding,
            onPickOutput = onPickOutput,
        )
    }
}

@Composable
private fun ConvertTopBar(
    summary: QueueStatusSummary,
    onAddMedia: () -> Unit,
    onOpenHistory: () -> Unit,
    historyCount: Int,
) {
    val typography = LocalExpressiveTypography.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 24.dp, end = 24.dp, top = 16.dp, bottom = 8.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = stringResource(R.string.app_name),
            style = typography.emphasized.headlineMedium,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.semantics { heading() },
        )
        Row(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            TonalStatusPill(
                label = statusPillLabel(summary),
                // Weighted so a long, wrapping status can never push the
                // trailing action off-screen.
                modifier = Modifier.weight(1f, fill = false),
                tone = summary.tone.toStatusTone(),
            )
            IconButton(onClick = onOpenHistory) {
                BadgedBox(
                    badge = {
                        if (historyCount > 0) {
                            Badge { Text(historyCount.toString()) }
                        }
                    },
                ) {
                    Icon(
                        imageVector = FastconvIcons.History,
                        contentDescription = stringResource(R.string.history_title),
                    )
                }
            }
            // The empty state has its own big action; once the queue is
            // nonempty this is the only in-app way to append media.
            if (summary.totalFiles > 0) {
                IconButton(onClick = onAddMedia) {
                    Icon(
                        imageVector = Icons.Filled.Add,
                        contentDescription = stringResource(R.string.convert_add_media),
                    )
                }
            }
        }
    }
}

@Composable
private fun statusPillLabel(summary: QueueStatusSummary): String {
    if (summary.totalFiles == 0) return stringResource(R.string.convert_status_empty)
    val parts = mutableListOf(
        pluralStringResource(R.plurals.convert_status_files, summary.totalFiles, summary.totalFiles),
    )
    if (summary.visibleFiles != summary.totalFiles) {
        parts += stringResource(R.string.convert_status_shown, summary.visibleFiles)
    }
    if (summary.activeFiles > 0) {
        parts += summary.runningPercent
            ?.let { percent -> stringResource(R.string.convert_status_percent, percent.toInt()) }
            ?: stringResource(R.string.convert_status_active, summary.activeFiles)
    }
    if (summary.failedFiles > 0) {
        parts += stringResource(R.string.convert_status_failed, summary.failedFiles)
    }
    return parts.joinToString(" · ")
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FilterChipRow(
    counts: Map<ConvertFilter, Int>,
    selected: ConvertFilter,
    onSelected: (ConvertFilter) -> Unit,
) {
    val shapes = LocalExpressiveShapes.current
    // Wraps instead of scrolling: at 2.0x font scale a horizontal row hides
    // the trailing filters with no affordance that they exist.
    FlowRow(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        ConvertFilter.entries.forEach { filter ->
            val isSelected = filter == selected
            val shape = rememberExpressiveMorphShape(
                expanded = isSelected,
                collapsedCorner = shapes.mediumCorner,
                expandedCorner = shapes.largeCorner,
                label = "ConvertFilterChip",
            )
            FilterChip(
                selected = isSelected,
                onClick = { onSelected(filter) },
                label = { Text("${filter.label()} ${counts[filter] ?: 0}") },
                shape = shape,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EmptyStateCard(capabilities: FfiCompiledCapabilities, onAddMedia: () -> Unit) {
    // Every compiled format is listed (no per-family truncation): the empty
    // state is the user's only overview before adding media.
    val highlights = remember(capabilities) {
        TargetFormatResolver.highlights(
            capabilities,
            limitPerFamily = null,
            includeAnimation = true,
        )
    }
    ExpressiveSectionCard(
        title = stringResource(R.string.convert_empty_title),
        subtitle = stringResource(R.string.convert_empty_subtitle),
    ) {
        Button(onClick = onAddMedia, modifier = Modifier.fillMaxWidth()) {
            Icon(imageVector = Icons.Filled.Add, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(stringResource(R.string.convert_add_media))
        }
        Text(
            text = stringResource(R.string.convert_empty_formats),
            style = MaterialTheme.typography.titleSmall,
        )
        if (highlights.isEmpty()) {
            Text(stringResource(R.string.convert_no_targets))
        }
        highlights.forEach { highlight ->
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(
                        imageVector = familyIcon(highlight.family),
                        contentDescription = null,
                        modifier = Modifier.size(18.dp),
                        tint = MaterialTheme.colorScheme.primary,
                    )
                    Text(
                        text = highlight.family.label(),
                        style = MaterialTheme.typography.labelLarge,
                    )
                }
                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    highlight.formats.forEach { format -> CapabilityChip(format) }
                }
            }
        }
        Text(
            text = stringResource(R.string.convert_empty_source_note),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun FilterEmptyCard(filter: ConvertFilter) {
    ExpressiveSectionCard(
        title = stringResource(R.string.convert_filter_empty_title),
        subtitle = stringResource(R.string.convert_filter_empty_subtitle, filter.label()),
    ) {
        Text(stringResource(R.string.convert_filter_empty_hint))
    }
}

@Composable
internal fun ConvertFilter.label(): String = when (this) {
    ConvertFilter.ALL -> stringResource(R.string.convert_filter_all)
    ConvertFilter.VIDEO -> stringResource(R.string.convert_filter_video)
    ConvertFilter.IMAGES -> stringResource(R.string.convert_filter_images)
    ConvertFilter.AUDIO -> stringResource(R.string.convert_filter_audio)
}

@Composable
internal fun FormatFamily.label(): String = when (this) {
    FormatFamily.IMAGE -> stringResource(R.string.convert_family_image)
    FormatFamily.AUDIO -> stringResource(R.string.convert_family_audio)
    FormatFamily.VIDEO -> stringResource(R.string.convert_family_video)
    FormatFamily.ANIMATION -> stringResource(R.string.convert_family_animation)
}

internal fun familyIcon(family: FormatFamily) = when (family) {
    FormatFamily.IMAGE -> FastconvIcons.Image
    FormatFamily.AUDIO -> FastconvIcons.MusicNote
    FormatFamily.VIDEO -> FastconvIcons.Movie
    FormatFamily.ANIMATION -> FastconvIcons.Frames
}

private fun QueueStatusTone.toStatusTone(): StatusTone = when (this) {
    QueueStatusTone.NEUTRAL -> StatusTone.NEUTRAL
    QueueStatusTone.INFO -> StatusTone.INFO
    QueueStatusTone.SUCCESS -> StatusTone.SUCCESS
    QueueStatusTone.WARNING -> StatusTone.WARNING
    QueueStatusTone.ERROR -> StatusTone.ERROR
}

/** Persists the read grant when the provider allows it; transient grants still work. */
private fun Context.toIntakeMedia(uri: Uri): IntakeMedia {
    try {
        contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (_: SecurityException) {
        // Some pickers only grant a transient permission; the URI stays usable
        // for this process, so it is queued anyway.
    }
    return IntakeMedia(
        uri = uri.toString(),
        displayName = queryDisplayName(uri),
        sizeBytes = querySize(uri),
    )
}

private fun Context.querySize(uri: Uri): Long? =
    com.fastconv.android.SafDisplayNameResolver.querySize(contentResolver, uri)

private fun Context.persistTreePermission(uri: Uri) {
    try {
        contentResolver.takePersistableUriPermission(
            uri,
            Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION,
        )
    } catch (_: SecurityException) {
        // Tree access remains transient; writing still works in this process.
    }
}

private fun Context.queryDisplayName(uri: Uri): String? =
    com.fastconv.android.SafDisplayNameResolver.queryDisplayName(contentResolver, uri)

/** Keeps cards readable on tablets instead of stretching edge to edge. */
private val TabletContentWidth = 840.dp
