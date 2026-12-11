package com.fastconv.android.ui.history

import android.net.Uri
import android.provider.DocumentsContract
import android.text.format.DateUtils
import com.fastconv.android.SafRoutingPolicy
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.data.HistoryEntry
import com.fastconv.android.data.formatBytes
import com.fastconv.android.ui.common.openFolder
import com.fastconv.android.ui.common.openOutput
import com.fastconv.android.ui.common.shareOutputs
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.components.TonalStatusPill
import com.fastconv.android.ui.icons.FastconvIcons
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Recent-conversions sheet: one row per completed conversion with Open/Share
 * for its outputs and per-entry or bulk deletion.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HistorySheet(
    entries: List<HistoryEntry>,
    onDismiss: () -> Unit,
    onDelete: (String) -> Unit,
    onClear: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        text = stringResource(R.string.history_title),
                        style = MaterialTheme.typography.headlineSmall,
                    )
                    Text(
                        text = stringResource(R.string.history_subtitle),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (entries.isNotEmpty()) {
                    TextButton(onClick = onClear) {
                        Text(stringResource(R.string.history_clear))
                    }
                }
            }
            if (entries.isEmpty()) {
                Text(
                    text = stringResource(R.string.history_empty),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                LazyColumn(
                    modifier = Modifier.heightIn(max = 480.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    items(entries, key = { entry -> entry.id }) { entry ->
                        HistoryRow(entry = entry, onDelete = { onDelete(entry.id) })
                    }
                }
            }
        }
    }
}

@Composable
private fun HistoryRow(entry: HistoryEntry, onDelete: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val scheme = MaterialTheme.colorScheme
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = scheme.surfaceContainerLow,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(start = 14.dp, end = 6.dp, top = 12.dp, bottom = 4.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = entry.displayName,
                style = MaterialTheme.typography.titleMedium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = formatTransition(entry),
                    style = MaterialTheme.typography.labelLarge,
                    color = scheme.primary,
                )
                EntrySavingsPill(entry)
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = sizeSummary(entry),
                    style = MaterialTheme.typography.bodySmall,
                    color = scheme.onSurfaceVariant,
                )
                Text(
                    text = relativeTime(entry.timestampMillis),
                    style = MaterialTheme.typography.bodySmall,
                    color = scheme.onSurfaceVariant,
                )
            }
            HorizontalDivider(color = scheme.outlineVariant)
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(
                    onClick = {
                        entry.primaryUri?.let { uri ->
                            scope.launch {
                                val parsed = Uri.parse(uri)
                                // DocumentsContract.isTreeUri also matches a document
                                // *inside* a tree (`.../tree/<id>/document/<id>`), which
                                // is a file. SafRoutingPolicy excludes that shape.
                                // getType is Binder IPC: never on the main thread.
                                val type = withContext(Dispatchers.IO) {
                                    try {
                                        context.contentResolver.getType(parsed)
                                    } catch (_: Exception) {
                                        null
                                    }
                                }
                                val isDirectory = SafRoutingPolicy.isTreeUri(uri) ||
                                    type == DocumentsContract.Document.MIME_TYPE_DIR
                                if (isDirectory) {
                                    openFolder(context, uri)
                                } else {
                                    openOutput(context, uri, entry.mimeType)
                                }
                            }
                        }
                    },
                    enabled = entry.isOpenable,
                ) {
                    Icon(imageVector = FastconvIcons.OpenInNew, contentDescription = null)
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(R.string.convert_open))
                }
                TextButton(
                    onClick = { shareOutputs(context, entry.outputUris, entry.mimeType) },
                    enabled = entry.outputUris.isNotEmpty(),
                ) {
                    Icon(imageVector = FastconvIcons.Share, contentDescription = null)
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(R.string.convert_share))
                }
                Spacer(Modifier.weight(1f))
                IconButton(onClick = onDelete) {
                    Icon(
                        imageVector = FastconvIcons.Delete,
                        contentDescription = stringResource(R.string.history_delete),
                    )
                }
            }
        }
    }
}

@Composable
private fun EntrySavingsPill(entry: HistoryEntry) {
    val percent = entry.savingsPercent ?: return
    if (percent >= 0) {
        TonalStatusPill(
            label = stringResource(R.string.history_saved, percent),
            tone = StatusTone.SUCCESS,
        )
    } else {
        TonalStatusPill(
            label = stringResource(R.string.history_grew, -percent),
            tone = StatusTone.WARNING,
        )
    }
}

private fun formatTransition(entry: HistoryEntry): String {
    val source = entry.sourceFormat?.uppercase()
    val target = entry.targetFormat?.uppercase()
        ?: entry.displayName.substringAfterLast('.', "").uppercase().takeIf { it.isNotEmpty() }
    return when {
        source != null && target != null -> "$source → $target"
        target != null -> target
        source != null -> source
        else -> entry.mimeType.substringAfter('/').uppercase()
    }
}

private fun sizeSummary(entry: HistoryEntry): String {
    val output = entry.outputSizeBytes?.let(::formatBytes) ?: return ""
    val source = entry.sourceSizeBytes?.let(::formatBytes) ?: return output
    return "$source → $output"
}

private fun relativeTime(timestampMillis: Long): String = DateUtils.getRelativeTimeSpanString(
    timestampMillis,
    System.currentTimeMillis(),
    DateUtils.MINUTE_IN_MILLIS,
).toString()
