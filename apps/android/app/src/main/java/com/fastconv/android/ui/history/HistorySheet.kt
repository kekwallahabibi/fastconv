package com.fastconv.android.ui.history

import android.net.Uri
import android.provider.DocumentsContract
import android.text.format.DateUtils
import com.fastconv.android.SafRoutingPolicy
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.data.HistoryEntry
import com.fastconv.android.data.formatBytes
import com.fastconv.android.formatDisplayName
import com.fastconv.android.ui.common.OutputActionButtons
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
    snackbarHostState: SnackbarHostState = remember { SnackbarHostState() },
    /** Failure waiting to be shown inside the sheet; survives closing it. */
    pendingMessage: String? = null,
    onMessageShown: () -> Unit = {},
) {
    // The host only exists while the sheet is open, so its timeout is cancelled
    // with the sheet; clearing the pending message afterwards keeps the shell
    // collector from staying suspended on a host that no longer renders.
    LaunchedEffect(snackbarHostState, pendingMessage) {
        if (pendingMessage != null) {
            snackbarHostState.showSnackbar(pendingMessage)
            onMessageShown()
        }
    }
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var confirmClear by remember { mutableStateOf(false) }
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        text = stringResource(R.string.history_title),
                        style = MaterialTheme.typography.headlineSmall,
                        modifier = Modifier.semantics { heading() },
                    )
                    Text(
                        text = stringResource(R.string.history_subtitle),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (entries.isNotEmpty()) {
                    TextButton(onClick = { confirmClear = true }) {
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
            // Rendered inside the sheet's own window so a failure snackbar is
            // visible above the sheet instead of behind it.
            SnackbarHost(hostState = snackbarHostState, modifier = Modifier.fillMaxWidth())
        }
    }
    // Clearing is destructive and not undoable: confirm first.
    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text(stringResource(R.string.history_clear_confirm_title)) },
            text = { Text(stringResource(R.string.history_clear_confirm_body)) },
            confirmButton = {
                TextButton(
                    onClick = {
                        confirmClear = false
                        onClear()
                    },
                ) {
                    Text(stringResource(R.string.history_clear_confirm))
                }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) {
                    Text(stringResource(R.string.cancel))
                }
            },
        )
    }
}

@Composable
private fun HistoryRow(entry: HistoryEntry, onDelete: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val scheme = MaterialTheme.colorScheme
    Surface(
        shape = RoundedCornerShape(16.dp),
        // One step above the sheet surface plus a hairline border: the card
        // keeps clear contrast against the ModalBottomSheet background.
        color = scheme.surfaceContainerHigh,
        border = BorderStroke(1.dp, scheme.outlineVariant),
        tonalElevation = 1.dp,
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
            if (entry.outputsTruncated) {
                Text(
                    text = stringResource(
                        R.string.history_outputs_truncated,
                        entry.outputUris.size,
                        entry.totalOutputCount,
                    ),
                    style = MaterialTheme.typography.bodySmall,
                    color = scheme.onSurfaceVariant,
                )
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutputActionButtons(
                    onOpen = if (entry.isOpenable) {
                        {
                            entry.primaryUri?.let { uri ->
                                if (entry.isFolderOutput) {
                                    openFolder(context, uri)
                                } else {
                                    scope.launch { openDocument(context, uri, entry.mimeType) }
                                }
                            }
                        }
                    } else {
                        null
                    },
                    onShare = if (entry.outputUris.isNotEmpty()) {
                        { shareOutputs(context, entry.outputUris, entry.mimeType) }
                    } else {
                        null
                    },
                )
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

/** Resolves a stored output URI's type off the main thread, then opens it. */
private suspend fun openDocument(context: android.content.Context, uri: String, mimeType: String) {
    val parsed = Uri.parse(uri)
    // DocumentsContract.isTreeUri also matches a document *inside* a tree
    // (`.../tree/<id>/document/<id>`), which is a file. SafRoutingPolicy
    // excludes that shape. getType is Binder IPC: never on the main thread.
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
        openOutput(context, uri, mimeType)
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
        // Lossless or audio-extraction targets legitimately grow (video ->
        // WAV/FLAC, JPEG -> PNG): a warning tone would imply a problem where
        // there is none. Only unexpected growth stays a warning.
        val expected = entry.targetFormat?.lowercase() in EXPECTED_GROWTH_FORMATS
        TonalStatusPill(
            label = stringResource(R.string.history_grew, -percent),
            tone = if (expected) StatusTone.NEUTRAL else StatusTone.WARNING,
        )
    }
}

/** Targets where a larger output is the expected, lossless result. */
private val EXPECTED_GROWTH_FORMATS: Set<String> = setOf(
    "wav", "flac", "aiff", "aif", "alac", "pcm", "png", "bmp", "tiff", "tif", "qoi", "jxl",
)

private fun formatTransition(entry: HistoryEntry): String {
    val source = entry.sourceFormat?.let(::formatDisplayName)?.takeIf { it.isNotEmpty() }
    val target = entry.targetFormat?.let(::formatDisplayName)?.takeIf { it.isNotEmpty() }
        ?: entry.displayName
            .substringAfterLast('.', "")
            .takeIf { it.isNotEmpty() }
            ?.let(::formatDisplayName)
    return when {
        source != null && target != null -> "$source → $target"
        target != null -> target
        source != null -> source
        else -> formatDisplayName(entry.mimeType.substringAfter('/'))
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
