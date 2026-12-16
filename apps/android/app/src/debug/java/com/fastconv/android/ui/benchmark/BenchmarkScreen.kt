package com.fastconv.android.ui.benchmark

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.widget.Toast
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
    onWarmupDelta: (Int) -> Unit,
    onRepeatsDelta: (Int) -> Unit,
    onFfmpegPathChange: (String) -> Unit,
    onRefreshFfmpeg: () -> Unit,
    onRun: () -> Unit,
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
            FixtureSection(state, onSelectFixture)
            PresetSection(state, onSelectPreset)
            TimingSection(state, onWarmupDelta, onRepeatsDelta)
            FfmpegSection(state, onFfmpegPathChange, onRefreshFfmpeg)
            RunSection(state, onRun, onCancel)
            ResultsSection(state)
            ReportSection(state, context)
        }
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
) {
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_section_ffmpeg)) {
        OutlinedTextField(
            value = state.ffmpegPathInput,
            onValueChange = onPathChange,
            modifier = Modifier.fillMaxWidth(),
            label = { Text(stringResource(R.string.benchmark_ffmpeg_path_label)) },
            singleLine = true,
            enabled = !state.running,
        )
        TextButton(onClick = onRefresh, enabled = !state.running) {
            Text(stringResource(R.string.benchmark_ffmpeg_recheck))
        }
        val lookup = state.ffmpegLookup
        val tool = lookup?.tool
        if (tool != null) {
            Text(
                text = stringResource(R.string.benchmark_ffmpeg_found, tool.path),
                style = MaterialTheme.typography.bodyMedium,
            )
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
        } else if (lookup != null) {
            ExpressiveWarningBanner(
                title = stringResource(R.string.benchmark_ffmpeg_missing_title),
                message = stringResource(R.string.benchmark_ffmpeg_missing_body),
            )
            if (state.fixture == FixtureKind.VIDEO) {
                Text(
                    text = stringResource(R.string.benchmark_ffmpeg_required_video),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
}

@Composable
private fun RunSection(state: BenchmarkUiState, onRun: () -> Unit, onCancel: () -> Unit) {
    ExpressiveSectionCard(title = stringResource(R.string.benchmark_run)) {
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
        finished != null -> {
            val stats = TimingStats.of(finished.samplesMs)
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
    val stats = TimingStats.of(run.samplesMs)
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

private fun copyReport(context: Context, report: String) {
    val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        ?: return
    clipboard.setPrimaryClip(ClipData.newPlainText("benchmark report", report))
    Toast.makeText(context, R.string.benchmark_report_copied, Toast.LENGTH_SHORT).show()
}

private fun shareReport(context: Context, report: String) {
    val send = Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"
        putExtra(Intent.EXTRA_TEXT, report)
    }
    context.startActivity(
        Intent.createChooser(send, context.getString(R.string.benchmark_share_chooser)),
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
        FfmpegSource.DEBUG_ASSET -> R.string.benchmark_ffmpeg_source_asset
        FfmpegSource.FILES_DIR -> R.string.benchmark_ffmpeg_source_files
        FfmpegSource.TMP -> R.string.benchmark_ffmpeg_source_tmp
    },
)

private fun fixtureDetailRes(kind: FixtureKind): Int = when (kind) {
    FixtureKind.IMAGE -> R.string.benchmark_fixture_detail_image
    FixtureKind.AUDIO -> R.string.benchmark_fixture_detail_audio
    FixtureKind.VIDEO -> R.string.benchmark_fixture_detail_video
    FixtureKind.ANIMATED -> R.string.benchmark_fixture_detail_animated
    FixtureKind.STACK -> R.string.benchmark_fixture_detail_stack
}
