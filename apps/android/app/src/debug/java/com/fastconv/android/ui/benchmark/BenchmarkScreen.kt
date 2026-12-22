package com.fastconv.android.ui.benchmark

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.ui.common.WorkspaceLayout
import com.fastconv.android.ui.common.WorkspaceTitle
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.ExpressiveWarningBanner
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Debug benchmark workspace. Renders one [BenchmarkUiState] snapshot and
 * forwards every tap to the ViewModel - no run, validation or report logic
 * lives in these composables.
 */
@Composable
fun BenchmarkScreenContent(
    state: BenchmarkUiState,
    onSelectFixture: (FixtureKind) -> Unit,
    onSelectPreset: (String) -> Unit,
    onSelectMode: (BenchmarkMode) -> Unit,
    onWarmupDelta: (Int) -> Unit,
    onRepeatsDelta: (Int) -> Unit,
    onFfmpegPathChange: (String) -> Unit,
    onFfmpegPathPicked: (String) -> Unit,
    onRefreshFfmpeg: () -> Unit,
    onRun: () -> Unit,
    onRunSuite: () -> Unit,
    onSelectSuiteSource: (SuiteSource) -> Unit,
    onCancel: () -> Unit,
    onBack: () -> Unit,
) {
    val context = LocalContext.current
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        Column(
            modifier = Modifier
                .widthIn(max = 840.dp)
                .verticalScroll(rememberScrollState())
                .padding(
                    horizontal = WorkspaceLayout.horizontalPadding,
                    vertical = WorkspaceLayout.verticalPadding,
                ),
            verticalArrangement = Arrangement.spacedBy(WorkspaceLayout.sectionSpacing),
        ) {
            Row(verticalAlignment = Alignment.Top) {
                WorkspaceTitle(
                    title = stringResource(R.string.benchmark_title),
                    subtitle = stringResource(R.string.benchmark_subtitle),
                    modifier = Modifier.weight(1f),
                )
                TextButton(onClick = onBack) {
                    Text(stringResource(R.string.benchmark_back))
                }
            }
            SuiteSection(state, onRunSuite, onSelectSuiteSource, onCancel)
            FixtureSection(state, onSelectFixture)
            PresetSection(state, onSelectPreset)
            TimingSection(state, onWarmupDelta, onRepeatsDelta)
            FfmpegSection(state, onFfmpegPathChange, onRefreshFfmpeg, onFfmpegPathPicked)
            RunSection(state, onSelectMode, onRun, onCancel)
            ResultsSection(state)
            ReportSection(state, context)
        }
    }
}

/**
 * One-click suite card: runs every [BenchmarkSuite] row sequentially on
 * device for the selected source (fastconv only, ffmpeg only, or both -
 * grouped per row, fastconv first) and renders per-row fastconv median,
 * live ffmpeg median when it ran, stored ffmpeg reference, the live
 * speedup (both-complete only) or the stored-reference ratio (labelled,
 * live absent only) and validation. Debug builds may bundle ffmpeg (see
 * the ffmpeg section below); live rows need a binary from discovery, and
 * the report labels every ffmpeg row bundled or user-supplied (the setup
 * card shows the accepted binary; rows render its medians).
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SuiteSection(
    state: BenchmarkUiState,
    onRunSuite: () -> Unit,
    onSelectSuiteSource: (SuiteSource) -> Unit,
    onCancel: () -> Unit,
) {
    val context = LocalContext.current
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_suite_title)) {
        Text(
            text = stringResource(R.string.benchmark_suite_intro),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = stringResource(R.string.benchmark_suite_note_no_ffmpeg),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = stringResource(R.string.benchmark_suite_note_reference),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = stringResource(R.string.benchmark_suite_source_label),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SuiteSource.entries.forEach { source ->
                FilterChip(
                    selected = state.suiteSource == source,
                    onClick = { onSelectSuiteSource(source) },
                    enabled = !state.running,
                    label = { Text(stringResource(suiteSourceLabelRes(source))) },
                )
            }
        }
        if (state.suiteSource.includesFfmpeg && state.ffmpegTool == null) {
            Text(
                text = stringResource(R.string.benchmark_suite_ffmpeg_missing_hint),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error,
            )
        }
        if (state.suiteRunning) {
            val total = BenchmarkSuite.all.size
            val currentLabel = state.suiteCurrentRowId
                ?.let { BenchmarkSuite.byId(it) }
                ?.let { stringResource(it.labelRes) }
                ?: stringResource(R.string.benchmark_suite_running_row)
            val currentIndex = (state.suiteCompletedRows + 1).coerceAtMost(total)
            Text(stringResource(R.string.benchmark_suite_running, currentLabel, currentIndex, total))
            LinearProgressIndicator(
                progress = { state.suiteCompletedRows.toFloat() / total },
                modifier = Modifier.fillMaxWidth(),
            )
            OutlinedButton(onClick = onCancel, enabled = !state.cancelling) {
                Text(stringResource(R.string.benchmark_cancel))
            }
            if (state.cancelling) {
                Text(
                    text = stringResource(R.string.benchmark_cancel_requested),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        } else {
            Button(onClick = onRunSuite, enabled = !state.running) {
                Text(stringResource(R.string.benchmark_suite_run))
            }
        }
        if (state.suiteResults.isNotEmpty()) {
            Text(
                text = stringResource(R.string.benchmark_suite_results),
                style = MaterialTheme.typography.titleSmall,
            )
            state.suiteResults.forEach { result -> SuiteResultRow(result) }
            val passedCount = state.suiteResults.count { it.passed }
            Text(
                text = stringResource(
                    R.string.benchmark_suite_summary,
                    passedCount,
                    state.suiteResults.size - passedCount,
                    state.suiteResults.size,
                ),
                style = MaterialTheme.typography.titleSmall,
            )
        }
        state.suiteReportText?.let { report ->
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { copyReport(context, report) }) {
                    Text(stringResource(R.string.benchmark_copy_report))
                }
                OutlinedButton(onClick = { shareReport(context, report) }) {
                    Text(stringResource(R.string.benchmark_share_report))
                }
            }
        }
        state.suiteReportJson?.let { json ->
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(
                    onClick = {
                        copyReport(
                            context = context,
                            report = json,
                            label = "benchmark results JSON",
                            copiedMessageRes = R.string.benchmark_suite_json_copied,
                        )
                    },
                ) {
                    Text(stringResource(R.string.benchmark_suite_copy_json))
                }
                OutlinedButton(
                    onClick = {
                        shareReport(
                            context = context,
                            report = json,
                            mimeType = "application/json",
                            chooserRes = R.string.benchmark_suite_share_chooser_json,
                        )
                    },
                ) {
                    Text(stringResource(R.string.benchmark_suite_share_json))
                }
            }
        }
        state.suiteReportPath?.let { path ->
            Text(
                text = stringResource(R.string.benchmark_report_saved, path),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        state.suiteJsonPath?.let { path ->
            Text(
                text = stringResource(R.string.benchmark_suite_saved_json, path),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        (state.error as? BenchmarkError.Failure)?.takeIf { state.suiteResults.isEmpty() }?.let { failure ->
            Text(
                text = stringResource(R.string.benchmark_error_generic, failure.message),
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

@Composable
private fun SuiteResultRow(result: SuiteRowResult) {
    val row = BenchmarkSuite.byId(result.rowId)
    val label = row?.let { stringResource(it.labelRes) } ?: result.rowId
    val status = if (result.passed) {
        stringResource(R.string.benchmark_validation_pass)
    } else {
        stringResource(R.string.benchmark_validation_fail)
    }
    Text(
        text = "$label · $status",
        style = MaterialTheme.typography.bodyMedium,
        color = if (result.passed) {
            MaterialTheme.colorScheme.onSurface
        } else {
            MaterialTheme.colorScheme.error
        },
    )
    val device = result.stats?.let { formatMs(it.medianMs) } ?: "n/a"
    val reference = result.reference
    val referenceText = reference?.let {
        "${formatMs(it.ffmpegMedianMs)} (${it.desktopWorkload})"
    } ?: stringResource(R.string.benchmark_suite_no_reference)
    val live = result.ffmpegStats?.let { formatMs(it.medianMs) }
    val ratioText = if (result.liveSpeedup != null) {
        "${stringResource(R.string.benchmark_suite_live_speedup)} ${formatSpeedup(result.liveSpeedup)}"
    } else {
        "${stringResource(R.string.benchmark_suite_ratio)} ${formatSpeedup(result.ratioAgainst(reference))} " +
            if (result.usesStoredReference && reference != null) {
                "(${stringResource(R.string.benchmark_suite_stored_ref_indicator)})"
            } else {
                ""
            }
    }
    Text(
        text = "${stringResource(R.string.benchmark_suite_device)} $device · " +
            "${stringResource(R.string.benchmark_suite_ffmpeg_live)} ${live ?: "n/a"} · " +
            "${stringResource(R.string.benchmark_suite_reference)} $referenceText · $ratioText",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    result.failure?.let { failure ->
        Text(
            text = failure,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.error,
        )
    }
    result.ffmpegFailure?.let { failure ->
        Text(
            text = "ffmpeg: $failure",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.error,
        )
    }
    // Failed ffmpeg validation checks (not execution errors) carry their own
    // concrete reason; without this the row only showed a bare FAIL in
    // ffmpeg-only mode. Execution failures are already shown above.
    if (result.ffmpegFailure == null) {
        result.ffmpegChecks.filter { !it.passed }.forEach { check ->
            Text(
                text = "FAIL · ffmpeg: ${check.label}" +
                    if (check.detail.isEmpty()) "" else " (${check.detail})",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error,
            )
        }
    }
    result.checks.filter { !it.passed }.forEach { check ->
        Text(
            text = "FAIL · ${check.label}" + if (check.detail.isEmpty()) "" else " (${check.detail})",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.error,
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FixtureSection(state: BenchmarkUiState, onSelect: (FixtureKind) -> Unit) {
    ExpressiveSectionCard(
        title = stringResource(R.string.benchmark_section_fixture),
        subtitle = stringResource(R.string.benchmark_section_fixture_subtitle),
    ) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FixtureKind.entries.forEach { kind ->
                FilterChip(
                    selected = state.fixture == kind,
                    onClick = { onSelect(kind) },
                    enabled = !state.running,
                    label = { Text(stringResource(kind.labelRes)) },
                )
            }
        }
        Text(
            text = stringResource(fixtureDetailRes(state.fixture)),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PresetSection(state: BenchmarkUiState, onSelect: (String) -> Unit) {
    ExpressiveSectionCard(
        title = stringResource(R.string.benchmark_section_preset),
        subtitle = stringResource(R.string.benchmark_section_preset_subtitle),
    ) {
        if (state.presets.isEmpty()) {
            Text(stringResource(R.string.benchmark_no_preset))
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            state.presets.forEach { preset ->
                FilterChip(
                    selected = state.preset?.id == preset.id,
                    onClick = { onSelect(preset.id) },
                    enabled = !state.running,
                    label = { Text(stringResource(preset.labelRes)) },
                )
            }
        }
        state.preset?.let { preset ->
            Text(
                text = stringResource(preset.fairnessNoteRes),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun TimingSection(
    state: BenchmarkUiState,
    onWarmupDelta: (Int) -> Unit,
    onRepeatsDelta: (Int) -> Unit,
) {
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_section_timing)) {
        StepperRow(
            label = stringResource(R.string.benchmark_warmup),
            value = state.warmupRuns,
            enabled = !state.running,
            onDelta = onWarmupDelta,
        )
        StepperRow(
            label = stringResource(R.string.benchmark_repeats),
            value = state.repeats,
            enabled = !state.running,
            onDelta = onRepeatsDelta,
        )
        Text(
            text = stringResource(R.string.benchmark_timing_hint),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun StepperRow(label: String, value: Int, enabled: Boolean, onDelta: (Int) -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, style = MaterialTheme.typography.bodyMedium)
        Row(verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = { onDelta(-1) }, enabled = enabled) { Text("−") }
            Text(
                text = stringResource(R.string.benchmark_count, value),
                style = MaterialTheme.typography.titleMedium,
            )
            TextButton(onClick = { onDelta(+1) }, enabled = enabled) { Text("+") }
        }
    }
}

@Composable
private fun FfmpegSection(
    state: BenchmarkUiState,
    onPathChange: (String) -> Unit,
    onRefresh: () -> Unit,
    onPathPicked: (String) -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var pickerError by remember { mutableStateOf<String?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) {
            // The callback runs on the main thread; resolving the Uri does
            // binder IPC and file stats, so keep it off the UI thread.
            scope.launch {
                val path = withContext(Dispatchers.IO) { resolvePickedPath(context, uri) }
                if (path == null) {
                    pickerError = context.getString(R.string.benchmark_ffmpeg_picker_unresolved)
                } else {
                    pickerError = null
                    onPathPicked(path)
                }
            }
        }
    }
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_section_ffmpeg)) {
        FfmpegSetupStatus(state)

        val userInputStatus = state.ffmpegLookup?.candidateStatuses
            // Only the verdict for the path currently in the field: a previous
            // lookup's rejection must not stay under a newly typed path.
            ?.firstOrNull {
                it.source == FfmpegSource.USER_INPUT && it.path == state.ffmpegPathInput.trim()
            }
        val inlineError = userInputStatus?.takeIf { !it.valid }
        val supporting: (@Composable () -> Unit)? = if (inlineError != null) {
            { Text(stringResource(R.string.benchmark_ffmpeg_inline_validation, stateLabel(inlineError.state), inlineError.detail)) }
        } else {
            null
        }
        OutlinedTextField(
            value = state.ffmpegPathInput,
            onValueChange = onPathChange,
            modifier = Modifier.fillMaxWidth(),
            label = { Text(stringResource(R.string.benchmark_ffmpeg_path_label)) },
            singleLine = true,
            enabled = !state.running,
            isError = inlineError != null,
            supportingText = supporting,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            TextButton(onClick = onRefresh, enabled = !state.running) {
                Text(stringResource(R.string.benchmark_ffmpeg_recheck))
            }
            OutlinedButton(
                onClick = { picker.launch(arrayOf("*/*")) },
                enabled = !state.running,
            ) {
                Text(stringResource(R.string.benchmark_ffmpeg_pick))
            }
        }
        pickerError?.let { message ->
            Text(
                text = message,
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
            )
        }
        if (state.ffmpegTool == null) {
            Text(
                text = stringResource(R.string.benchmark_ffmpeg_instructions),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/** Detected state prominently: valid tool with version/source, or the primary rejection. */
@Composable
private fun FfmpegSetupStatus(state: BenchmarkUiState) {
    val lookup = state.ffmpegLookup ?: return
    val primary = lookup.primaryStatus
    val tool = lookup.tool
    if (tool != null) {
        Text(
            text = stringResource(R.string.benchmark_ffmpeg_found, tool.path),
            style = MaterialTheme.typography.bodyMedium,
        )
        primary?.versionLine?.let { version ->
            Text(
                text = version,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Text(
            text = stringResource(R.string.benchmark_ffmpeg_source, sourceLabel(tool.source)),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = if (lookup.ffprobe != null) {
                stringResource(R.string.benchmark_ffmpeg_probe_present)
            } else {
                stringResource(R.string.benchmark_ffmpeg_probe_absent)
            },
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    } else {
        ExpressiveWarningBanner(
            title = if (primary != null) {
                stringResource(R.string.benchmark_ffmpeg_invalid_title)
            } else {
                stringResource(R.string.benchmark_ffmpeg_missing_title)
            },
            message = primary?.let { status ->
                stringResource(R.string.benchmark_ffmpeg_candidate_line, stateLabel(status.state), status.path, status.detail)
            } ?: stringResource(R.string.benchmark_ffmpeg_missing_body),
        )
        if (state.fixture == FixtureKind.VIDEO) {
            Text(
                text = stringResource(R.string.benchmark_ffmpeg_required_video),
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

@Composable
private fun stateLabel(state: FfmpegSetupState): String = stringResource(
    when (state) {
        is FfmpegSetupState.Valid -> R.string.benchmark_ffmpeg_state_valid
        is FfmpegSetupState.NotFound -> R.string.benchmark_ffmpeg_state_not_found
        is FfmpegSetupState.NotExecutable -> R.string.benchmark_ffmpeg_state_not_executable
        is FfmpegSetupState.WrongAbi -> R.string.benchmark_ffmpeg_state_wrong_abi
        is FfmpegSetupState.VersionFailed -> R.string.benchmark_ffmpeg_state_version_failed
        is FfmpegSetupState.NotProbed -> R.string.benchmark_ffmpeg_state_not_probed
    },
)

/**
 * SAF Uris rarely map to a filesystem path: try the plain path, the
 * (deprecated) `_data` column and finally an absolute provider path. Null means
 * "cannot resolve", which the screen shows inline instead of failing silently.
 */
private fun resolvePickedPath(context: Context, uri: Uri): String? {
    if (uri.scheme == ContentResolver.SCHEME_FILE) return uri.path
    val dataColumn = try {
        context.contentResolver.query(uri, arrayOf(MediaStore.MediaColumns.DATA), null, null, null)
            ?.use { cursor ->
                if (!cursor.moveToFirst()) {
                    null
                } else {
                    val index = cursor.getColumnIndex(MediaStore.MediaColumns.DATA)
                    if (index >= 0) cursor.getString(index) else null
                }
            }
    } catch (failure: RuntimeException) {
        // Providers may reject the query; that is "unresolvable", reported inline.
        null
    }
    if (!dataColumn.isNullOrBlank()) return dataColumn
    return uri.path?.takeIf { it.startsWith("/") && File(it).exists() }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RunSection(
    state: BenchmarkUiState,
    onSelectMode: (BenchmarkMode) -> Unit,
    onRun: () -> Unit,
    onCancel: () -> Unit,
) {
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_run)) {
        Text(
            text = stringResource(R.string.benchmark_mode_label),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            BenchmarkMode.entries.forEach { mode ->
                FilterChip(
                    selected = state.mode == mode,
                    onClick = { onSelectMode(mode) },
                    enabled = !state.running,
                    label = { Text(stringResource(modeLabelRes(mode))) },
                )
            }
        }
        if (state.mode == BenchmarkMode.FASTCONV_ONLY) {
            Text(
                text = stringResource(R.string.benchmark_mode_fastconv_only_hint),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        if (state.running) {
            OutlinedButton(onClick = onCancel, enabled = !state.cancelling) {
                Text(stringResource(R.string.benchmark_cancel))
            }
            if (state.cancelling) {
                Text(
                    text = stringResource(R.string.benchmark_cancel_requested),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        } else {
            Button(onClick = onRun, enabled = state.canRun) {
                Text(stringResource(R.string.benchmark_run))
            }
            state.runBlockReason()?.let { blocker -> RunBlockerLine(blocker) }
        }
        if (state.running) {
            EngineProgressLine(EngineKind.FASTCONV, state)
            EngineProgressLine(EngineKind.FFMPEG, state)
        }
        PhaseProgress(state)
        (state.error as? BenchmarkError.Failure)?.let { failure ->
            Text(
                text = stringResource(R.string.benchmark_error_generic, failure.message),
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

/** Inline reason under the disabled Run button; never a silent disabled button. */
@Composable
private fun RunBlockerLine(blocker: RunBlocker) {
    val text = when (blocker) {
        RunBlocker.NoPreset -> stringResource(R.string.benchmark_blocker_no_preset)
        RunBlocker.VideoFixtureNeedsFfmpeg -> stringResource(R.string.benchmark_blocker_video_fixture)
        is RunBlocker.FfmpegUnavailable -> {
            val setup = blocker.state
            if (setup == null) {
                stringResource(R.string.benchmark_blocker_ffmpeg)
            } else {
                stringResource(R.string.benchmark_blocker_ffmpeg_state, stateLabel(setup), setup.detail)
            }
        }
    }
    Text(
        text = text,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

private fun modeLabelRes(mode: BenchmarkMode): Int = when (mode) {
    BenchmarkMode.COMPARISON -> R.string.benchmark_mode_comparison
    BenchmarkMode.FASTCONV_ONLY -> R.string.benchmark_mode_fastconv_only
}

/**
 * Per-engine progress: waiting, running (with the current run index) or done
 * with the contender's median. Both engines are always listed while a run is
 * active, so the sequential order is visible.
 */
@Composable
private fun EngineProgressLine(engine: EngineKind, state: BenchmarkUiState) {
    val label = engineLabel(engine)
    val finished = if (engine == EngineKind.FASTCONV) state.fastconv else state.ffmpeg
    val phase = state.phase
    val status = when {
        engine == EngineKind.FFMPEG && state.mode == BenchmarkMode.FASTCONV_ONLY ->
            stringResource(R.string.benchmark_engine_skipped)

        finished != null -> {
            // A failed run keeps its earlier samples: never show them as a median.
            val stats = finished.takeIf { it.failure == null }?.let { TimingStats.of(it.samplesMs) }
            val value = stats?.let { formatMs(it.medianMs) }
                ?: stringResource(R.string.benchmark_engine_failed)
            "${stringResource(R.string.benchmark_engine_done)} $value"
        }

        phase is BenchmarkPhase.RunningEngine && phase.engine == engine ->
            stringResource(
                R.string.benchmark_running_engine,
                label,
                phase.completedRuns.coerceAtLeast(1),
                phase.totalRuns,
            )

        else -> stringResource(R.string.benchmark_engine_waiting)
    }
    Text(
        text = "$label: $status",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@Composable
private fun PhaseProgress(state: BenchmarkUiState) {
    val phase = state.phase
    when (phase) {
        BenchmarkPhase.Idle -> Unit
        BenchmarkPhase.PreparingFixtures -> Text(stringResource(R.string.benchmark_preparing))
        is BenchmarkPhase.RunningEngine -> {
            val label = stringResource(
                R.string.benchmark_running_engine,
                engineLabel(phase.engine),
                phase.completedRuns.coerceAtLeast(1),
                phase.totalRuns,
            )
            Text(label, style = MaterialTheme.typography.bodySmall)
            val base = (phase.completedRuns - 1).coerceAtLeast(0).toFloat()
            val fraction = ((base + (phase.nativeFraction ?: 0f)) / phase.totalRuns)
                .coerceIn(0f, 1f)
            LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
        }

        BenchmarkPhase.Validating -> Text(stringResource(R.string.benchmark_validating))
        // The suite section owns its own per-row progress; this card stays quiet.
        is BenchmarkPhase.RunningSuite -> Unit
        BenchmarkPhase.Finished -> Unit
    }
}

@Composable
private fun ResultsSection(state: BenchmarkUiState) {
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_section_results)) {
        if (state.fastconv == null && state.ffmpeg == null) {
            Text(
                text = stringResource(R.string.benchmark_results_empty),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            return@ExpressiveSectionCard
        }
        val header = listOf(
            stringResource(R.string.benchmark_col_engine),
            stringResource(R.string.benchmark_col_median),
            stringResource(R.string.benchmark_col_min),
            stringResource(R.string.benchmark_col_max),
            stringResource(R.string.benchmark_col_runs),
            stringResource(R.string.benchmark_col_size),
            stringResource(R.string.benchmark_col_validation),
        )
        Text(header.joinToString(" | "), fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall)
        state.fastconv?.let { ResultRow(EngineKind.FASTCONV, it, state.checks) }
        state.ffmpeg?.let { ResultRow(EngineKind.FFMPEG, it, state.checks) }
        if (state.mode == BenchmarkMode.FASTCONV_ONLY) {
            Text(
                text = stringResource(R.string.benchmark_results_ffmpeg_skipped),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Text(
            text = "${stringResource(R.string.benchmark_speedup_label)}: ${formatSpeedup(state.speedup)}",
            style = MaterialTheme.typography.titleSmall,
        )
        if (state.checks.isNotEmpty()) {
            state.checks.forEach { check ->
                Text(
                    text = "${if (check.passed) "PASS" else "FAIL"} · ${check.label}" +
                        if (check.detail.isEmpty()) "" else " (${check.detail})",
                    style = MaterialTheme.typography.bodySmall,
                    color = if (check.passed) {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    } else {
                        MaterialTheme.colorScheme.error
                    },
                )
            }
        }
    }
}

@Composable
private fun ResultRow(engine: EngineKind, run: EngineRun, checks: List<ValidationCheck>) {
    // Withhold the median of a failed run (partial samples are not a result).
    val stats = run.takeIf { it.failure == null }?.let { TimingStats.of(it.samplesMs) }
    val passed = engineValidationPassed(engine, run, checks)
    val validation = when (passed) {
        true -> stringResource(R.string.benchmark_validation_pass)
        false -> stringResource(R.string.benchmark_validation_fail)
        null -> stringResource(R.string.benchmark_validation_none)
    }
    val line = listOf(
        engineLabel(engine),
        stats?.let { formatMs(it.medianMs) } ?: "n/a",
        stats?.let { formatMs(it.minMs) } ?: "n/a",
        stats?.let { formatMs(it.maxMs) } ?: "n/a",
        stats?.runs?.toString() ?: "0",
        formatBytes(run.outputBytes),
        validation,
    )
    Text(
        text = line.joinToString(" | "),
        fontFamily = FontFamily.Monospace,
        style = MaterialTheme.typography.bodySmall,
        color = if (passed == false) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface,
    )
}

@Composable
private fun ReportSection(state: BenchmarkUiState, context: Context) {
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_section_report)) {
        val report = state.report
        if (report == null) {
            Text(
                text = stringResource(R.string.benchmark_report_none),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            return@ExpressiveSectionCard
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { copyReport(context, report) }) {
                Text(stringResource(R.string.benchmark_copy_report))
            }
            OutlinedButton(onClick = { shareReport(context, report) }) {
                Text(stringResource(R.string.benchmark_share_report))
            }
        }
        state.reportPath?.let { path ->
            Text(
                text = stringResource(R.string.benchmark_report_saved, path),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private fun copyReport(
    context: Context,
    report: String,
    label: String = "benchmark report",
    copiedMessageRes: Int = R.string.benchmark_report_copied,
) {
    val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        ?: return
    clipboard.setPrimaryClip(ClipData.newPlainText(label, report))
    Toast.makeText(context, copiedMessageRes, Toast.LENGTH_SHORT).show()
}

private fun shareReport(
    context: Context,
    report: String,
    mimeType: String = "text/plain",
    chooserRes: Int = R.string.benchmark_share_chooser,
) {
    val send = Intent(Intent.ACTION_SEND).apply {
        type = mimeType
        putExtra(Intent.EXTRA_TEXT, report)
    }
    context.startActivity(
        Intent.createChooser(send, context.getString(chooserRes)),
    )
}

@Composable
private fun engineLabel(engine: EngineKind): String = stringResource(
    when (engine) {
        EngineKind.FASTCONV -> R.string.benchmark_engine_fastconv
        EngineKind.FFMPEG -> R.string.benchmark_engine_ffmpeg
    },
)

@Composable
private fun sourceLabel(source: FfmpegSource): String = stringResource(
    when (source) {
        FfmpegSource.USER_INPUT -> R.string.benchmark_ffmpeg_source_user
        FfmpegSource.EXTERNAL_FILES -> R.string.benchmark_ffmpeg_source_external
        FfmpegSource.BUNDLED_LIB -> R.string.benchmark_ffmpeg_source_bundled
        FfmpegSource.TMP -> R.string.benchmark_ffmpeg_source_tmp
        FfmpegSource.PATH_LOOKUP -> R.string.benchmark_ffmpeg_source_path
    },
)

private fun suiteSourceLabelRes(source: SuiteSource): Int = when (source) {
    SuiteSource.FASTCONV_ONLY -> R.string.benchmark_suite_source_fastconv_only
    SuiteSource.FFMPEG_ONLY -> R.string.benchmark_suite_source_ffmpeg_only
    SuiteSource.BOTH -> R.string.benchmark_suite_source_both
}

private fun fixtureDetailRes(kind: FixtureKind): Int = when (kind) {
    FixtureKind.IMAGE -> R.string.benchmark_fixture_detail_image
    FixtureKind.AUDIO -> R.string.benchmark_fixture_detail_audio
    FixtureKind.VIDEO -> R.string.benchmark_fixture_detail_video
    FixtureKind.ANIMATED -> R.string.benchmark_fixture_detail_animated
    FixtureKind.STACK -> R.string.benchmark_fixture_detail_stack
}
