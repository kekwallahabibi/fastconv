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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Build
import androidx.compose.material3.Badge
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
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
                    label = state.primaryActionLabel,
                    onClick = onPrimary,
                    expanded = targetSheetOpen,
                    onTrailingClick = onTrailing,
                    modifier = Modifier.fillMaxWidth(),
                    enabled = state.canCancel || state.canStart,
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
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        contentColor = MaterialTheme.colorScheme.onSurface,
        modifier = Modifier.clickable(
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
