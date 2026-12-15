package com.fastconv.android.ui.convert

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.SwipeToDismissBox
import androidx.compose.material3.SwipeToDismissBoxValue
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.material3.rememberSwipeToDismissBoxState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.formatDisplayName
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.ui.common.OutputActionButtons
import com.fastconv.android.ui.components.ExpressiveWavyProgressBar
import com.fastconv.android.ui.common.openOutput
import com.fastconv.android.ui.common.shareOutputs
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import com.fastconv.android.ui.theme.LocalSemanticColors
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/**
 * One queued conversion: probe metadata, target chip, live progress and the
 * terminal actions. Swipe-to-dismiss and the remove button are both refused
 * while the native pipeline owns the job.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Suppress("DEPRECATION")
@Composable
fun ExpressiveJobCard(
    job: ConvertJob,
    capabilities: FfiCompiledCapabilities,
    onRemove: () -> Unit,
    onRetry: () -> Unit,
    onTargetClick: () -> Unit,
    controlsEnabled: Boolean = true,
) {
    val shapes = LocalExpressiveShapes.current
    // rememberSwipeToDismissBoxState captures its lambda once; the latest
    // canRemove keeps a job that became active from being dismissed.
    // confirmValueChange is deprecated in favor of dynamic anchors; the veto
    // must hold for a job that turns active mid-gesture, which the anchors
    // migration would need on-device gesture verification to prove, so the
    // suppression stays scoped to this card until then.
    val canRemoveLatest by rememberUpdatedState(job.canRemove)
    val dismissState = rememberSwipeToDismissBoxState(
        confirmValueChange = { value ->
            value == SwipeToDismissBoxValue.Settled || canRemoveLatest
        },
    )
    LaunchedEffect(dismissState.currentValue, job.canRemove) {
        if (dismissState.currentValue != SwipeToDismissBoxValue.Settled) {
            if (job.canRemove) onRemove() else dismissState.reset()
        }
    }
    SwipeToDismissBox(
        state = dismissState,
        enableDismissFromStartToEnd = job.canRemove,
        enableDismissFromEndToStart = job.canRemove,
        backgroundContent = {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 24.dp),
                contentAlignment = if (dismissState.dismissDirection == SwipeToDismissBoxValue.StartToEnd) {
                    Alignment.CenterStart
                } else {
                    Alignment.CenterEnd
                },
            ) {
                Icon(
                    imageVector = FastconvIcons.Delete,
                    contentDescription = stringResource(R.string.convert_remove),
                    tint = MaterialTheme.colorScheme.error,
                )
            }
        },
    ) {
        Surface(
            shape = RoundedCornerShape(shapes.largeCorner),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            tonalElevation = 1.dp,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                JobHeader(
                    job = job,
                    capabilities = capabilities,
                    onRemove = onRemove,
                    onTargetClick = onTargetClick,
                    controlsEnabled = controlsEnabled,
                )
                JobProgress(job)
                if (job.displayStatus == JobStatus.FAILED && job.failureReason != null) {
                    Text(
                        text = job.failureReason,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
                // Retry belongs to jobs that did not produce output: a Done
                // card only offers the balanced Open/Share pair. A failed
                // probe can be retried too, without re-adding the document.
                if (
                    job.status == JobStatus.FAILED ||
                    job.status == JobStatus.CANCELLED ||
                    job.probe is ProbeState.Failed
                ) {
                    OutlinedButton(onClick = onRetry, modifier = Modifier.fillMaxWidth()) {
                        Text(stringResource(R.string.convert_retry))
                    }
                }
                if (job.status == JobStatus.COMPLETED && job.outputUris.isNotEmpty()) {
                    CompletedActions(job = job)
                }
            }
        }
    }
}

@Composable
private fun JobHeader(
    job: ConvertJob,
    capabilities: FfiCompiledCapabilities,
    onRemove: () -> Unit,
    onTargetClick: () -> Unit,
    controlsEnabled: Boolean,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.Top,
    ) {
        MediaKindPill(kind = job.kind)
        Column(
            modifier = Modifier.weight(1f),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text(
                text = job.displayName,
                style = MaterialTheme.typography.titleMedium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                text = job.metadataLabel(),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
            TargetFormatChip(
                job = job,
                capabilities = capabilities,
                onClick = onTargetClick,
                controlsEnabled = controlsEnabled,
            )
        }
        IconButton(onClick = onRemove, enabled = job.canRemove) {
            Icon(
                // Same trash glyph as Stack and History: one remove icon app-wide.
                imageVector = FastconvIcons.Delete,
                contentDescription = stringResource(R.string.convert_remove),
            )
        }
    }
}

@Composable
private fun MediaKindPill(kind: MediaKind?) {
    val icon = when (kind) {
        MediaKind.VIDEO -> FastconvIcons.Movie
        MediaKind.IMAGE -> FastconvIcons.Image
        MediaKind.AUDIO -> FastconvIcons.MusicNote
        null -> Icons.Filled.Info
    }
    val description = when (kind) {
        MediaKind.VIDEO -> stringResource(R.string.convert_family_video)
        MediaKind.IMAGE -> stringResource(R.string.convert_family_image)
        MediaKind.AUDIO -> stringResource(R.string.convert_family_audio)
        null -> null
    }
    Surface(
        modifier = Modifier.size(40.dp),
        shape = CircleShape,
        color = MaterialTheme.colorScheme.secondaryContainer,
        contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = description,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}

@Composable
private fun TargetFormatChip(
    job: ConvertJob,
    capabilities: FfiCompiledCapabilities,
    onClick: () -> Unit,
    controlsEnabled: Boolean,
) {
    val shapes = LocalExpressiveShapes.current
    val format = job.targetFormat
    val extraction = TargetFormatResolver.isAudioExtraction(job.kind, format, capabilities)
    val scheme = MaterialTheme.colorScheme
    // A failed probe or a running batch locks the target: the chip must look
    // disabled, not just ignore taps.
    val canEdit = job.canChangeTarget && controlsEnabled
    val baseContent = if (extraction) {
        LocalSemanticColors.current.onWarningContainer
    } else {
        scheme.onSecondaryContainer
    }
    Surface(
        shape = shapes.pill,
        color = if (extraction) {
            LocalSemanticColors.current.warningContainer
        } else {
            scheme.secondaryContainer
        },
        contentColor = if (canEdit) baseContent else baseContent.copy(alpha = 0.5f),
        modifier = Modifier
            // The chip sits directly under the metadata line: the extra top
            // padding keeps its 48dp touch target from crowding that text.
            .padding(top = 4.dp)
            .minimumInteractiveComponentSize()
            .clickable(
                enabled = canEdit,
                role = Role.Button,
                onClick = onClick,
            ),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (extraction) {
                Icon(
                    imageVector = FastconvIcons.MusicNote,
                    contentDescription = null,
                    modifier = Modifier.size(14.dp),
                )
            }
            Text(
                text = format?.let { TargetFormatResolver.conciseLabel(it) }
                    ?: stringResource(R.string.convert_target_none),
                style = MaterialTheme.typography.labelMedium,
            )
            if (canEdit) {
                // Affordance that the chip opens the target sheet.
                Icon(
                    imageVector = Icons.Filled.KeyboardArrowDown,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp),
                )
            }
        }
    }
}

@Composable
private fun JobProgress(job: ConvertJob) {
    val typography = LocalExpressiveTypography.current
    val status = job.displayStatus
    val statusColor = status.statusColor()
    // Only actual encoding animates: staging, committing, queued and settled
    // jobs keep a static wave.
    val animateWave = status == JobStatus.RUNNING
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            when {
                status == JobStatus.QUEUED -> ExpressiveWavyProgressBar(
                    progress = { 0f },
                    modifier = Modifier.weight(1f),
                    color = statusColor,
                    animate = false,
                )
                job.isIndeterminate ||
                    status == JobStatus.STAGING ||
                    status == JobStatus.COMMITTING -> ExpressiveWavyProgressBar(
                    modifier = Modifier.weight(1f),
                    color = statusColor,
                    animate = animateWave,
                )
                else -> ExpressiveWavyProgressBar(
                    progress = {
                        // Completed is always 100%; failed/cancelled are
                        // always exactly 0f, never their last fraction.
                        job.displayProgressFraction()
                    },
                    modifier = Modifier.weight(1f),
                    color = statusColor,
                    animate = animateWave,
                )
            }
            if (status == JobStatus.FAILED) {
                Icon(
                    imageVector = FastconvIcons.ErrorOutline,
                    contentDescription = null,
                    tint = statusColor,
                    modifier = Modifier.size(16.dp),
                )
            }
            Text(
                text = jobStatusLabel(job),
                style = typography.tabular.percentage,
                color = statusColor,
                maxLines = 1,
            )
        }
        val total = job.progress.total
        if (status == JobStatus.RUNNING && total != null) {
            Text(
                text = "${job.progress.completed} / $total",
                style = typography.tabular.byteSize,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/**
 * Localized status line for the card. The pure [ConvertJob.statusLabel] stays
 * the tested source of the state machine; this is its Compose rendering.
 */
@Composable
private fun jobStatusLabel(job: ConvertJob): String = when (val status = job.displayStatus) {
    JobStatus.QUEUED -> stringResource(R.string.job_status_queued)
    JobStatus.STAGING -> stringResource(R.string.job_status_preparing)
    JobStatus.RUNNING -> {
        val percent = job.progressPercent()
        when {
            percent != null -> stringResource(R.string.job_status_running_percent, percent.toInt())
            job.progress.total == null && job.progress.completed > 0uL ->
                stringResource(R.string.job_status_processing, job.progress.completed.toString())
            else -> stringResource(R.string.job_status_running)
        }
    }
    JobStatus.COMMITTING -> stringResource(R.string.job_status_saving)
    JobStatus.COMPLETED -> stringResource(R.string.job_status_done)
    JobStatus.FAILED -> stringResource(R.string.job_status_failed)
    JobStatus.CANCELLED -> stringResource(R.string.job_status_cancelled)
}

@Composable
private fun CompletedActions(job: ConvertJob) {
    val context = LocalContext.current
    val mimeType = mimeTypeFor(job.targetFormat, job.displayName)
    val outputs = job.outputUris
    val output = outputs.first()
    OutputActionButtons(
        onOpen = { openOutput(context, output, mimeType) },
        onShare = { shareOutputs(context, outputs, mimeType) },
    )
}

@Composable
private fun JobStatus.statusColor(): Color {
    val semantic = LocalSemanticColors.current
    return when (this) {
        JobStatus.COMPLETED -> semantic.success
        JobStatus.FAILED -> semantic.error
        JobStatus.CANCELLED -> semantic.warning
        JobStatus.STAGING,
        JobStatus.RUNNING,
        JobStatus.COMMITTING -> MaterialTheme.colorScheme.primary
        JobStatus.QUEUED -> MaterialTheme.colorScheme.onSurfaceVariant
    }
}
