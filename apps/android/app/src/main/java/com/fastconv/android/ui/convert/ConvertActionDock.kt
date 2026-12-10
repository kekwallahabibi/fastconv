package com.fastconv.android.ui.convert

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Build
import androidx.compose.material3.Badge
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.ui.components.ExpressiveSplitButton
import com.fastconv.android.ui.components.ExpressiveWarningBanner
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import kotlin.math.roundToInt

/**
 * Floating action dock: compact option pills above the primary split button.
 * The trailing segment morphs into the target-format sheet trigger.
 */
@Composable
fun ConvertActionDock(
    state: ConvertScreenState,
    targetSheetOpen: Boolean,
    onPrimary: () -> Unit,
    onTrailing: () -> Unit,
    onFx: () -> Unit,
    onEncoding: () -> Unit,
    onPickOutput: () -> Unit,
) {
    val shapes = LocalExpressiveShapes.current
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.BottomCenter,
    ) {
        Surface(
            shape = RoundedCornerShape(shapes.largeCorner),
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
            tonalElevation = 4.dp,
            shadowElevation = 6.dp,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    DockPill(
                        icon = FastconvIcons.Tune,
                        label = stringResource(R.string.convert_fx),
                        badgeCount = state.options.fxBadgeCount,
                        onClick = onFx,
                    )
                    DockPill(
                        icon = Icons.Filled.Build,
                        label = stringResource(R.string.convert_encoding),
                        badgeCount = state.options.encodingBadgeCount,
                        onClick = onEncoding,
                    )
                    DockPill(
                        icon = FastconvIcons.FolderOpen,
                        label = stringResource(R.string.convert_output),
                        badgeCount = 0,
                        onClick = onPickOutput,
                    )
                }
                ExpressiveSplitButton(
                    label = state.primaryActionLabel,
                    onClick = onPrimary,
                    expanded = targetSheetOpen,
                    onTrailingClick = onTrailing,
                    modifier = Modifier.fillMaxWidth(),
                    enabled = state.canCancel || state.canStart,
                )
                if (!state.canCancel && state.outputTarget == null && state.jobs.isNotEmpty()) {
                    Text(
                        text = stringResource(R.string.convert_output_missing),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
            }
        }
    }
}

@Composable
private fun DockPill(
    icon: ImageVector,
    label: String,
    badgeCount: Int,
    onClick: () -> Unit,
) {
    val shapes = LocalExpressiveShapes.current
    Surface(
        shape = shapes.pill,
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        contentColor = MaterialTheme.colorScheme.onSurface,
        modifier = Modifier.clickable(role = Role.Button, onClick = onClick),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(imageVector = icon, contentDescription = null, modifier = Modifier.size(16.dp))
            Text(text = label, style = MaterialTheme.typography.labelLarge)
            if (badgeCount > 0) {
                Badge { Text(badgeCount.toString()) }
            }
        }
    }
}

/** Target format selector, strictly limited to compiled capabilities. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TargetFormatSheet(
    jobs: List<ConvertJob>,
    currentFormat: String?,
    capabilities: FfiCompiledCapabilities,
    onDismiss: () -> Unit,
    onApply: (String) -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val kinds = remember(jobs) { jobs.mapNotNull { it.kind }.distinct() }
    val options = remember(kinds, capabilities) {
        if (kinds.size == 1) {
            TargetFormatResolver.optionsFor(kinds.single(), capabilities)
        } else {
            TargetFormatResolver.globalOptions(capabilities)
        }
    }
    // A probe finishing or another job's target changing must not discard the
    // user's choice: keep the selection and only clamp it when it disappears.
    var pending by rememberSaveable {
        mutableStateOf(
            currentFormat?.takeIf { current -> options.any { it.id == current } }
                ?: options.firstOrNull()?.id,
        )
    }
    LaunchedEffect(options) {
        pending = pending?.takeIf { selected -> options.any { it.id == selected } }
            ?: options.firstOrNull()?.id
    }
    val warn = TargetFormatResolver.shouldWarnAudioExtraction(jobs, pending, capabilities)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 24.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = stringResource(R.string.convert_target_format),
                style = MaterialTheme.typography.headlineSmall,
            )
            if (warn) {
                ExpressiveWarningBanner(
                    message = stringResource(R.string.convert_audio_extraction_warning),
                )
            }
            if (options.isEmpty()) {
                Text(stringResource(R.string.convert_no_targets))
            } else {
                LazyColumn(
                    modifier = Modifier.heightIn(max = 360.dp),
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    items(options, key = { "${it.family}-${it.id}" }) { option ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .selectable(
                                    selected = pending == option.id,
                                    role = Role.RadioButton,
                                    onClick = { pending = option.id },
                                )
                                .padding(vertical = 6.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            RadioButton(selected = pending == option.id, onClick = null)
                            Icon(
                                imageVector = familyIcon(option.family),
                                contentDescription = null,
                                modifier = Modifier.size(20.dp),
                                tint = MaterialTheme.colorScheme.primary,
                            )
                            Column(Modifier.weight(1f)) {
                                Text(
                                    text = option.label,
                                    style = MaterialTheme.typography.titleSmall,
                                )
                                Text(
                                    text = if (option.extractsAudioFromVideo) {
                                        "${option.family.label()} · " +
                                            stringResource(R.string.convert_target_audio_only)
                                    } else {
                                        option.family.label()
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                    }
                }
                Button(
                    onClick = {
                        pending?.let(onApply)
                        onDismiss()
                    },
                    enabled = pending != null,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(stringResource(R.string.convert_target_apply))
                }
            }
        }
    }
}

/** Post-processing flags; wired straight into [ConvertOptions.fx]. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FxSheet(
    options: ConvertOptions,
    onUpdate: ((ConvertOptions) -> ConvertOptions) -> Unit,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 24.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = stringResource(R.string.convert_fx_title),
                style = MaterialTheme.typography.headlineSmall,
            )
            Text(
                text = stringResource(R.string.convert_fx_staged_note),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            ConvertFx.entries.forEach { fx ->
                val checked = fx in options.fx
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .toggleable(
                            value = checked,
                            role = Role.Checkbox,
                            onValueChange = { enabled ->
                                onUpdate { current ->
                                    current.copy(
                                        fx = if (enabled) current.fx + fx else current.fx - fx,
                                    )
                                }
                            },
                        )
                        .padding(vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(text = fx.label(), modifier = Modifier.weight(1f))
                    Checkbox(checked = checked, onCheckedChange = null)
                }
            }
        }
    }
}

/** Encoder options: quality, lossless, audio and video re-encode settings. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EncodingSheet(
    options: ConvertOptions,
    capabilities: FfiCompiledCapabilities,
    audioTargets: Set<String>,
    onUpdate: ((ConvertOptions) -> ConvertOptions) -> Unit,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 24.dp)
                .padding(bottom = 24.dp)
                // In landscape or with enlarged text the controls exceed the
                // sheet height; every option must stay reachable.
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = stringResource(R.string.convert_encoding_title),
                style = MaterialTheme.typography.headlineSmall,
            )
            Text(
                text = stringResource(
                    R.string.convert_image_quality,
                    options.imageQuality?.toInt() ?: 0,
                ),
                style = MaterialTheme.typography.titleSmall,
            )
            Slider(
                value = (options.imageQuality ?: 0.toUByte()).toFloat(),
                onValueChange = { value ->
                    onUpdate { it.copy(imageQuality = value.roundToInt().coerceIn(0, 100).toUByte()) }
                },
                valueRange = 0f..100f,
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(stringResource(R.string.convert_lossless))
                Switch(
                    checked = options.lossless,
                    onCheckedChange = { checked -> onUpdate { it.copy(lossless = checked) } },
                )
            }
            Text(
                text = stringResource(
                    R.string.convert_audio_quality,
                    options.audioQuality?.toInt() ?: 0,
                ),
                style = MaterialTheme.typography.titleSmall,
            )
            Slider(
                value = (options.audioQuality ?: 0.toUByte()).toFloat(),
                onValueChange = { value ->
                    // One rate-control mode at a time: the native encoder
                    // rejects quality and bitrate together.
                    onUpdate {
                        it.copy(
                            audioQuality = value.roundToInt().coerceIn(0, 100).toUByte(),
                            audioBitrateKbps = null,
                        )
                    }
                },
                valueRange = 0f..100f,
            )
            Text(
                text = stringResource(
                    R.string.convert_audio_bitrate,
                    (options.audioBitrateKbps ?: DefaultAudioBitrateKbps).toInt(),
                ),
                style = MaterialTheme.typography.titleSmall,
            )
            Slider(
                value = (options.audioBitrateKbps ?: DefaultAudioBitrateKbps).toFloat(),
                onValueChange = { value ->
                    onUpdate {
                        it.copy(
                            audioBitrateKbps = value.roundToInt().toUInt(),
                            audioQuality = null,
                        )
                    }
                },
                valueRange = 64f..320f,
            )
            Text(
                text = stringResource(R.string.convert_sample_rate),
                style = MaterialTheme.typography.titleSmall,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                // Only collapse the display when every pending target is
                // Opus: a mixed queue keeps the stored rate, since the WAV
                // job still uses it while the Opus job is forced to 48 kHz.
                val opusTarget = "opus" in audioTargets
                val opusOnly = audioTargets.isNotEmpty() && audioTargets.all { it == "opus" }
                val effectiveRate = if (opusOnly) 48_000u else options.audioSampleRate
                listOf(44_100u, 48_000u).forEach { rate ->
                    FilterChip(
                        selected = effectiveRate == rate,
                        // Opus only encodes 48 kHz.
                        enabled = rate != 44_100u || !opusTarget,
                        onClick = { onUpdate { it.copy(audioSampleRate = rate) } },
                        label = { Text(sampleRateLabel(rate)) },
                    )
                }
            }
            // Without a compiled video encoder the request would silently
            // degrade to a remux: do not offer the switch at all.
            if (capabilities.videoEncodeCodecs.isNotEmpty()) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(stringResource(R.string.convert_video_reencode))
                    Switch(
                        checked = options.wantsVideoTranscode,
                        onCheckedChange = { enabled ->
                            onUpdate {
                                if (enabled) {
                                    it.copy(
                                        videoQuality = it.videoQuality ?: DefaultVideoQuality.toUByte(),
                                    )
                                } else {
                                    it.copy(
                                        videoQuality = null,
                                        videoBitrateKbps = null,
                                        videoBackend = "auto",
                                        videoHwDecode = "auto",
                                    )
                                }
                            }
                        },
                    )
                }
            }
            if (capabilities.videoEncodeCodecs.isNotEmpty() && options.wantsVideoTranscode) {
                Text(
                    text = stringResource(
                        R.string.convert_video_quality,
                        options.videoQuality?.toInt() ?: DefaultVideoQuality,
                    ),
                    style = MaterialTheme.typography.titleSmall,
                )
                Slider(
                    value = (options.videoQuality ?: DefaultVideoQuality.toUByte()).toFloat(),
                    onValueChange = { value ->
                        onUpdate {
                            it.copy(videoQuality = value.roundToInt().coerceIn(0, 100).toUByte())
                        }
                    },
                    valueRange = 0f..100f,
                )
                Text(
                    text = stringResource(R.string.convert_video_backend),
                    style = MaterialTheme.typography.titleSmall,
                )
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    videoBackends(capabilities).forEach { backend ->
                        FilterChip(
                            selected = options.videoBackend == backend,
                            onClick = { onUpdate { it.copy(videoBackend = backend) } },
                            label = { Text(videoBackendLabel(backend)) },
                        )
                    }
                }
            }
        }
    }
}

/** Encode backends this build can actually offer, always starting with auto. */
private fun videoBackends(capabilities: FfiCompiledCapabilities): List<String> = buildList {
    add("auto")
    add("cpu")
    if (capabilities.mediacodecCompiled) add("mediacodec")
    if (capabilities.nvencCompiled) add("nvenc")
}

private fun videoBackendLabel(id: String): String = when (id) {
    "auto" -> "Auto"
    "cpu" -> "CPU"
    "mediacodec" -> "MediaCodec"
    "nvenc" -> "NVENC"
    else -> id
}

@Composable
private fun ConvertFx.label(): String = when (this) {
    ConvertFx.SHARPEN -> stringResource(R.string.convert_fx_sharpen)
    ConvertFx.DENOISE -> stringResource(R.string.convert_fx_denoise)
    ConvertFx.NORMALIZE_AUDIO -> stringResource(R.string.convert_fx_normalize_audio)
}

/** "44.1 kHz" / "48 kHz": never truncate 44,100 to 44. */
private fun sampleRateLabel(rate: UInt): String {
    val kHz = rate / 1000u
    val tenths = (rate % 1000u) / 100u
    return if (tenths == 0u) "$kHz kHz" else "$kHz.$tenths kHz"
}

/** Defaults shared by the option labels and their sliders. */
private const val DefaultAudioBitrateKbps = 192u
private const val DefaultVideoQuality = 80
