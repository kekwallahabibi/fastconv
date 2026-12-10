package com.fastconv.android.ui.convert

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.widget.Toast
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.SwipeToDismissBox
import androidx.compose.material3.SwipeToDismissBoxValue
import androidx.compose.material3.Text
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
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.ui.components.ExpressiveWavyProgressBar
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
@Composable
fun ExpressiveJobCard(
    job: ConvertJob,
    capabilities: FfiCompiledCapabilities,
    onRemove: () -> Unit,
    onRetry: () -> Unit,
    onTargetClick: () -> Unit,
) {
    val shapes = LocalExpressiveShapes.current
    // rememberSwipeToDismissBoxState captures its lambda once; the latest
    // canRemove keeps a job that became active from being dismissed.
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
                    imageVector = Icons.Filled.Delete,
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
                )
                JobProgress(job)
                if (job.status == JobStatus.FAILED && job.failureReason != null) {
                    Text(
                        text = job.failureReason,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
                // A terminal job can be put back in the queue with one tap
                // instead of forcing the user to re-add the document; completed
                // jobs need this after changing encoder or FX settings.
                if (
                    job.status == JobStatus.FAILED ||
                    job.status == JobStatus.CANCELLED ||
                    job.status == JobStatus.COMPLETED ||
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
            )
        }
        IconButton(onClick = onRemove, enabled = job.canRemove) {
            Icon(
                imageVector = Icons.Filled.Delete,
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
    Surface(
        modifier = Modifier.size(40.dp),
        shape = CircleShape,
        color = MaterialTheme.colorScheme.secondaryContainer,
        contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = kind?.label,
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
) {
    val shapes = LocalExpressiveShapes.current
    val format = job.targetFormat
    val extraction = TargetFormatResolver.isAudioExtraction(job.kind, format, capabilities)
    val scheme = MaterialTheme.colorScheme
    Surface(
        shape = shapes.pill,
        color = if (extraction) {
            LocalSemanticColors.current.warningContainer
        } else {
            scheme.secondaryContainer
        },
        contentColor = if (extraction) {
            LocalSemanticColors.current.onWarningContainer
        } else {
            scheme.onSecondaryContainer
        },
        modifier = Modifier.clickable(
            enabled = job.canChangeTarget,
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
        }
    }
}

@Composable
private fun JobProgress(job: ConvertJob) {
    val typography = LocalExpressiveTypography.current
    val statusColor = job.status.statusColor()
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            when {
                job.status == JobStatus.QUEUED -> ExpressiveWavyProgressBar(
                    progress = { 0f },
                    modifier = Modifier.weight(1f),
                    color = statusColor,
                )
                job.isIndeterminate ||
                    job.status == JobStatus.STAGING ||
                    job.status == JobStatus.COMMITTING -> ExpressiveWavyProgressBar(
                    modifier = Modifier.weight(1f),
                    color = statusColor,
                )
                else -> ExpressiveWavyProgressBar(
                    progress = {
                        // A completed job is always 100%, even when it never
                        // emitted an intermediate progress update.
                        if (job.status == JobStatus.COMPLETED) 1f else job.progress.fraction ?: 0f
                    },
                    modifier = Modifier.weight(1f),
                    color = statusColor,
                )
            }
            Text(
                text = job.statusLabel(),
                style = typography.tabular.percentage,
                color = statusColor,
                maxLines = 1,
            )
        }
        val total = job.progress.total
        if (job.status == JobStatus.RUNNING && total != null) {
            Text(
                text = "${job.progress.completed} / $total",
                style = typography.tabular.byteSize,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun CompletedActions(job: ConvertJob) {
    val context = LocalContext.current
    val mimeType = mimeTypeFor(job.targetFormat, job.displayName)
    val outputs = job.outputUris
    val output = outputs.first()
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        FilledTonalButton(onClick = { openOutput(context, output, mimeType) }) {
            Icon(
                imageVector = FastconvIcons.OpenInNew,
                contentDescription = null,
                modifier = Modifier.size(16.dp),
            )
            Spacer(Modifier.width(6.dp))
            Text(stringResource(R.string.convert_open))
        }
        OutlinedButton(onClick = { shareOutput(context, outputs, mimeType) }) {
            Icon(
                imageVector = Icons.Filled.Share,
                contentDescription = null,
                modifier = Modifier.size(16.dp),
            )
            Spacer(Modifier.width(6.dp))
            Text(stringResource(R.string.convert_share))
        }
    }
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

private fun openOutput(context: Context, uri: String, mimeType: String) {
    val intent = Intent(Intent.ACTION_VIEW)
        .setDataAndType(Uri.parse(uri), mimeType)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    try {
        context.startActivity(intent)
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, R.string.convert_no_app, Toast.LENGTH_SHORT).show()
    }
}

private fun shareOutput(context: Context, uris: List<String>, mimeType: String) {
    if (uris.isEmpty()) return
    val urisParcelable = ArrayList(uris.map { uri -> Uri.parse(uri) })
    val send = (
        if (urisParcelable.size == 1) {
            Intent(Intent.ACTION_SEND)
                .setType(mimeType)
                .putExtra(Intent.EXTRA_STREAM, urisParcelable.first())
        } else {
            Intent(Intent.ACTION_SEND_MULTIPLE)
                .setType(mimeType)
                .putParcelableArrayListExtra(Intent.EXTRA_STREAM, urisParcelable)
        }
        ).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    val chooser = Intent.createChooser(send, context.getString(R.string.convert_share_chooser))
    try {
        context.startActivity(chooser)
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, R.string.convert_no_app, Toast.LENGTH_SHORT).show()
    }
}
