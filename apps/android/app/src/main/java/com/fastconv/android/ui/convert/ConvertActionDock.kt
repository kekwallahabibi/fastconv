package com.fastconv.android.ui.convert

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Build
import androidx.compose.material3.Badge
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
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
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.ui.components.ExpressiveSplitButton
import com.fastconv.android.ui.components.ExpressiveWarningBanner
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/**
 * Floating action dock: compact option pills above the primary split button.
 * The trailing segment morphs into the target-format sheet trigger.
 */
@OptIn(ExperimentalLayoutApi::class)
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
        // Bottom padding leaves room for the dock's drop shadow so it is not
        // clipped by the NavigationBar right below it.
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 12.dp),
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
                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    DockPill(
                        icon = FastconvIcons.Tune,
                        label = stringResource(R.string.convert_fx),
                        badgeCount = state.options.fxBadgeCount,
                        enabled = state.controlsEnabled,
                        onClick = onFx,
                    )
                    DockPill(
                        icon = Icons.Filled.Build,
                        label = stringResource(R.string.convert_encoding),
                        badgeCount = state.options.encodingBadgeCount,
                        enabled = state.controlsEnabled,
                        onClick = onEncoding,
                    )
                    DockPill(
                        icon = FastconvIcons.FolderOpen,
                        label = stringResource(R.string.convert_output),
                        badgeCount = 0,
                        enabled = state.controlsEnabled,
                        onClick = onPickOutput,
                    )
                }
                ExpressiveSplitButton(
                    // Localized rendering of the model's primaryActionLabel.
                    label = if (state.canCancel) {
                        stringResource(R.string.cancel)
                    } else {
                        stringResource(
                            R.string.convert_start_count,
                            state.jobs.count {
                                it.status == JobStatus.QUEUED && it.isProbeReady
                            },
                        )
                    },
                    onClick = onPrimary,
                    expanded = targetSheetOpen,
                    onTrailingClick = onTrailing,
                    modifier = Modifier.fillMaxWidth(),
                    enabled = state.canCancel || state.canStart,
                    // Choosing a target is independent of starting: keep the
                    // chevron usable while anything is queued even when the
                    // batch cannot start yet (e.g. no output folder). A
                    // running batch locks it: the apply would be a no-op.
                    trailingEnabled = state.controlsEnabled &&
                        state.jobs.any { it.status == JobStatus.QUEUED },
                    menuContentDescription = stringResource(R.string.convert_choose_target_format),
                )
                if (
                    !state.canCancel &&
                    state.outputTarget == null &&
                    state.automaticOutputLabel == null &&
                    state.jobs.isNotEmpty()
                ) {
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
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    val shapes = LocalExpressiveShapes.current
    Surface(
        shape = shapes.pill,
        // One tone below the dock's surfaceContainerHigh so the pills read as
        // controls on the dock instead of melting into it.
        color = MaterialTheme.colorScheme.surfaceContainerLowest,
        contentColor = MaterialTheme.colorScheme.onSurface,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        modifier = Modifier
            .minimumInteractiveComponentSize()
            .clickable(
                enabled = enabled,
                role = Role.Button,
                onClick = onClick,
            ),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(imageVector = icon, contentDescription = null, modifier = Modifier.size(16.dp))
            Text(text = label, style = MaterialTheme.typography.labelLarge)
            if (badgeCount > 0) {
                // A count is information, not an error: never the default
                // error-red badge.
                Badge(
                    containerColor = MaterialTheme.colorScheme.primary,
                    contentColor = MaterialTheme.colorScheme.onPrimary,
                ) {
                    Text(badgeCount.toString())
                }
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
                .navigationBarsPadding()
                .imePadding()
                .padding(horizontal = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = stringResource(R.string.convert_target_format),
                style = MaterialTheme.typography.headlineSmall,
                modifier = Modifier.semantics { heading() },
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
                    modifier = Modifier.weight(1f, fill = false),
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
                        pending?.let(onApply)
                        onDismiss()
                    },
                    enabled = pending != null,
                    modifier = Modifier.weight(1f),
                ) {
                    Text(stringResource(R.string.convert_target_apply))
                }
            }
        }
    }
}
