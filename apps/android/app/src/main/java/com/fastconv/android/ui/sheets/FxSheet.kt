package com.fastconv.android.ui.sheets

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.fastconv.android.MAX_SPEED
import com.fastconv.android.MIN_SPEED
import com.fastconv.android.R
import com.fastconv.android.ScaleFit
import com.fastconv.android.message
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.components.TonalStatusPill

/** FX sheet sections; each workspace allows only the ones it consumes. */
enum class FxTab { SPATIAL, TEMPORAL, AUDIO }

/**
 * FX sheet shared by Convert, Frames and Stack.
 *
 * [allowedTabs] narrows the sections to what the calling workspace actually
 * applies: Frames and Stack only honour spatial filters, so they never offer
 * Temporal or Audio stages whose edits would be silently dropped. With a
 * single allowed tab the tab bar is hidden entirely.
 *
 * The draft is edited locally and applied atomically: cancelling never
 * mutates the workspace state, and Apply stays disabled while the domain
 * validation reports any issue.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FxSheet(
    initial: FxDraft,
    onApply: (FxDraft) -> Unit,
    onDismiss: () -> Unit,
    allowedTabs: List<FxTab> = FxTab.entries,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    // Saveable so a rotation mid-edit does not silently discard the draft.
    var draft by rememberSaveable(stateSaver = FxDraft.Saver) {
        mutableStateOf(initial)
    }
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val tabs = remember(allowedTabs) {
        FxTab.entries.filter { it in allowedTabs }.ifEmpty { listOf(FxTab.SPATIAL) }
    }
    val activeTab = tab.coerceIn(0, tabs.lastIndex)
    val issues = draft.validationIssues(tabs)

    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .imePadding()
                .padding(horizontal = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            // Sticky header: the title and reset never scroll away with the
            // tab content, and the tab strip stays transparent so it does not
            // flash a pure-white band over the sheet surface.
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.fx_sheet_title),
                    style = MaterialTheme.typography.headlineSmall,
                    modifier = Modifier.semantics { heading() },
                )
                TextButton(onClick = { draft = FxDraft() }) {
                    Text(stringResource(R.string.fx_reset))
                }
            }
            if (tabs.size > 1) {
                PrimaryTabRow(
                    selectedTabIndex = activeTab,
                    containerColor = Color.Transparent,
                ) {
                    tabs.forEachIndexed { index, fxTab ->
                        Tab(
                            selected = activeTab == index,
                            onClick = { tab = index },
                            text = { Text(fxTab.label()) },
                        )
                    }
                }
            }
            Column(
                modifier = Modifier
                    .weight(1f, fill = false)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                when (tabs[activeTab]) {
                    FxTab.SPATIAL -> SpatialTab(draft) { draft = it }
                    FxTab.TEMPORAL -> TemporalTab(draft) { draft = it }
                    FxTab.AUDIO -> AudioTab(draft) { draft = it }
                }
                if (issues.isNotEmpty()) {
                    Text(
                        text = stringResource(R.string.fx_validation_title),
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                    issues.distinct().forEach { issue ->
                        TonalStatusPill(
                            label = issue.message,
                            tone = StatusTone.ERROR,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
            }
            HorizontalDivider()
            Row(
                modifier = Modifier.padding(vertical = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(onClick = onDismiss, modifier = Modifier.weight(1f)) {
                    Text(stringResource(R.string.cancel))
                }
                Button(
                    onClick = {
                        onApply(draft)
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f),
                    enabled = issues.isEmpty(),
                ) {
                    Text(stringResource(R.string.fx_apply))
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SpatialTab(draft: FxDraft, onChange: (FxDraft) -> Unit) {
    SectionTitle(stringResource(R.string.fx_scale))
    FlowRow(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        SCALE_PRESETS.forEach { (width, height) ->
            FilterChip(
                selected = draft.scaleWidth == width.toString() &&
                    draft.scaleHeight == height.toString(),
                onClick = {
                    onChange(
                        draft.copy(
                            scaleWidth = width.toString(),
                            scaleHeight = height.toString(),
                            scaleFit = ScaleFit.EXACT,
                        ),
                    )
                },
                label = { Text(scalePresetLabel(width, height)) },
            )
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = stringResource(R.string.fx_width),
            value = draft.scaleWidth,
            onValueChange = { onChange(draft.copy(scaleWidth = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = stringResource(R.string.fx_height),
            value = draft.scaleHeight,
            onValueChange = { onChange(draft.copy(scaleHeight = it)) },
            modifier = Modifier.weight(1f),
        )
    }
    ChipRow(
        values = ScaleFit.entries,
        selected = draft.scaleFit,
        label = { it.label() },
        onSelect = { onChange(draft.copy(scaleFit = it)) },
    )

    SectionTitle(stringResource(R.string.fx_crop))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = stringResource(R.string.fx_width),
            value = draft.cropWidth,
            onValueChange = { onChange(draft.copy(cropWidth = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = stringResource(R.string.fx_height),
            value = draft.cropHeight,
            onValueChange = { onChange(draft.copy(cropHeight = it)) },
            modifier = Modifier.weight(1f),
        )
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = "X",
            value = draft.cropX,
            onValueChange = { onChange(draft.copy(cropX = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = "Y",
            value = draft.cropY,
            onValueChange = { onChange(draft.copy(cropY = it)) },
            modifier = Modifier.weight(1f),
        )
    }

    SectionTitle(stringResource(R.string.fx_pad))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = stringResource(R.string.fx_width),
            value = draft.padWidth,
            onValueChange = { onChange(draft.copy(padWidth = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = stringResource(R.string.fx_height),
            value = draft.padHeight,
            onValueChange = { onChange(draft.copy(padHeight = it)) },
            modifier = Modifier.weight(1f),
        )
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = "X",
            value = draft.padX,
            onValueChange = { onChange(draft.copy(padX = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = "Y",
            value = draft.padY,
            onValueChange = { onChange(draft.copy(padY = it)) },
            modifier = Modifier.weight(1f),
        )
    }
    OutlinedTextField(
        value = draft.padColorHex,
        onValueChange = { onChange(draft.copy(padColorHex = it)) },
        label = { Text(stringResource(R.string.fx_pad_color_hex)) },
        singleLine = true,
        modifier = Modifier.fillMaxWidth(),
    )
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = "R",
            value = draft.padColorR,
            onValueChange = { onChange(draft.copy(padColorR = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = "G",
            value = draft.padColorG,
            onValueChange = { onChange(draft.copy(padColorG = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = "B",
            value = draft.padColorB,
            onValueChange = { onChange(draft.copy(padColorB = it)) },
            modifier = Modifier.weight(1f),
        )
    }

    SectionTitle(stringResource(R.string.fx_rotate))
    ChipRow(
        values = listOf(0, 90, 180, 270),
        selected = draft.rotateDegrees,
        label = { "$it°" },
        onSelect = { onChange(draft.copy(rotateDegrees = it)) },
    )
    FlowRow(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        FilterChip(
            selected = draft.flipH,
            onClick = { onChange(draft.copy(flipH = !draft.flipH)) },
            label = { Text(stringResource(R.string.fx_flip_h)) },
        )
        FilterChip(
            selected = draft.flipV,
            onClick = { onChange(draft.copy(flipV = !draft.flipV)) },
            label = { Text(stringResource(R.string.fx_flip_v)) },
        )
    }
}

@Composable
private fun TemporalTab(draft: FxDraft, onChange: (FxDraft) -> Unit) {
    SectionTitle(stringResource(R.string.fx_trim))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = stringResource(R.string.fx_trim_start_ms),
            value = draft.temporalStartMs,
            onValueChange = { onChange(draft.copy(temporalStartMs = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = stringResource(R.string.fx_trim_end_ms),
            value = draft.temporalEndMs,
            onValueChange = { onChange(draft.copy(temporalEndMs = it)) },
            modifier = Modifier.weight(1f),
        )
    }
    SectionTitle(stringResource(R.string.fx_fps))
    NumberField(
        label = stringResource(R.string.fx_fps),
        value = draft.temporalFps,
        onValueChange = { onChange(draft.copy(temporalFps = it)) },
        modifier = Modifier.fillMaxWidth(),
        keyboardType = KeyboardType.Decimal,
    )
    // The slider itself is labeled Speed; a section title on top of it would
    // duplicate the label.
    SliderRow(
        label = stringResource(R.string.fx_speed),
        display = draft.temporalSpeed.ifBlank { "1.0" },
        value = draft.temporalSpeed.toDoubleOrNull()?.takeIf(Double::isFinite)
            ?.coerceIn(MIN_SPEED, MAX_SPEED)?.toFloat() ?: 1f,
        // Same domain bounds the field validates against, so the slider can
        // never produce a value the text field would reject.
        range = MIN_SPEED.toFloat()..MAX_SPEED.toFloat(),
        onValueChange = { value ->
            onChange(draft.copy(temporalSpeed = formatNumber(roundSpeed(value.toDouble()))))
        },
    )
    NumberField(
        label = stringResource(R.string.fx_speed),
        value = draft.temporalSpeed,
        onValueChange = { onChange(draft.copy(temporalSpeed = it)) },
        modifier = Modifier.fillMaxWidth(),
        keyboardType = KeyboardType.Decimal,
    )
}

@Composable
private fun AudioTab(draft: FxDraft, onChange: (FxDraft) -> Unit) {
    SectionTitle(stringResource(R.string.fx_trim))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        NumberField(
            label = stringResource(R.string.fx_trim_start_ms),
            value = draft.audioStartMs,
            onValueChange = { onChange(draft.copy(audioStartMs = it)) },
            modifier = Modifier.weight(1f),
        )
        NumberField(
            label = stringResource(R.string.fx_trim_end_ms),
            value = draft.audioEndMs,
            onValueChange = { onChange(draft.copy(audioEndMs = it)) },
            modifier = Modifier.weight(1f),
        )
    }
    SliderRow(
        label = stringResource(R.string.fx_speed),
        display = draft.audioSpeed.ifBlank { "1.0" },
        value = draft.audioSpeed.toDoubleOrNull()?.takeIf(Double::isFinite)
            ?.coerceIn(MIN_SPEED, MAX_SPEED)?.toFloat() ?: 1f,
        range = MIN_SPEED.toFloat()..MAX_SPEED.toFloat(),
        onValueChange = { value ->
            onChange(draft.copy(audioSpeed = formatNumber(roundSpeed(value.toDouble()))))
        },
    )
    NumberField(
        label = stringResource(R.string.fx_speed),
        value = draft.audioSpeed,
        onValueChange = { onChange(draft.copy(audioSpeed = it)) },
        modifier = Modifier.fillMaxWidth(),
        keyboardType = KeyboardType.Decimal,
    )
    SliderRow(
        label = stringResource(R.string.fx_volume),
        display = "${draft.audioVolumeDb.ifBlank { "0" }} dB",
        value = draft.audioVolumeDb.toDoubleOrNull()?.takeIf(Double::isFinite)
            ?.coerceIn(
                com.fastconv.android.AudioFilter.MIN_VOLUME_DB,
                com.fastconv.android.AudioFilter.MAX_VOLUME_DB,
            )?.toFloat() ?: 0f,
        range = com.fastconv.android.AudioFilter.MIN_VOLUME_DB.toFloat()..
            com.fastconv.android.AudioFilter.MAX_VOLUME_DB.toFloat(),
        onValueChange = { value ->
            onChange(draft.copy(audioVolumeDb = formatNumber(round2(value.toDouble()))))
        },
    )
}

@Composable
private fun ScaleFit.label(): String = when (this) {
    ScaleFit.EXACT -> stringResource(R.string.fx_scale_exact)
    ScaleFit.FIT_WIDTH -> stringResource(R.string.fx_scale_fit_width)
    ScaleFit.FIT_HEIGHT -> stringResource(R.string.fx_scale_fit_height)
    ScaleFit.FIT_BOX -> stringResource(R.string.fx_scale_fit_box)
}

/** Compact decimal spelling: `1.0` stays `1`, `0.25` keeps its fraction. */
internal fun formatNumber(value: Double): String =
    if (value == value.toLong().toDouble()) value.toLong().toString() else value.toString()

/** Keeps slider-produced drafts readable (two decimals) instead of long floats. */
internal fun round2(value: Double): Double = kotlin.math.round(value * 100.0) / 100.0

/**
 * Rounds slider-produced speed values without leaving the validated range:
 * the minimum `0.0625` would otherwise round to the rejected `0.06`.
 */
internal fun roundSpeed(value: Double): Double = round2(value).coerceIn(MIN_SPEED, MAX_SPEED)

@Composable
private fun FxTab.label(): String = stringResource(
    when (this) {
        FxTab.SPATIAL -> R.string.fx_tab_spatial
        FxTab.TEMPORAL -> R.string.fx_tab_temporal
        FxTab.AUDIO -> R.string.fx_tab_audio
    },
)

// Ascending resolution presets: 720p, 1080p, 4K.
private val SCALE_PRESETS = listOf(1280u to 720u, 1920u to 1080u, 3840u to 2160u)

/** Concise chip label; a non-preset resolution keeps its exact dimensions. */
private fun scalePresetLabel(width: UInt, height: UInt): String = when (height) {
    720u -> "720p"
    1080u -> "1080p"
    2160u -> "4K"
    else -> "$width × $height"
}
