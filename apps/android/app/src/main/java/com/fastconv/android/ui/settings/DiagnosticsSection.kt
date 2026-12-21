package com.fastconv.android.ui.settings

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.widget.Toast
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.data.LastExitInfo
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import java.text.DateFormat
import java.util.Date
import java.util.Locale

/**
 * Settings card for crash-report diagnostics.
 *
 * Shows the previous process exit (or that none was recorded), how many
 * breadcrumbs are kept, and the Copy/Share actions for the plain-text
 * report. [crashReportProvider] only formats the bounded in-memory snapshot,
 * so calling it from a click handler never performs disk or binder I/O on
 * the main thread. The honest limits are stated on the card itself.
 */
@Composable
fun DiagnosticsSection(
    lastExit: LastExitInfo?,
    breadcrumbCount: Int,
    crashReportProvider: () -> String,
    exportEnabled: Boolean = true,
) {
    val context = LocalContext.current
    val copiedMessage = stringResource(R.string.settings_diagnostics_copied)
    val noAppMessage = stringResource(R.string.convert_no_app)
    val shareSubject = stringResource(R.string.settings_diagnostics_share_subject)
    val shareChooser = stringResource(R.string.settings_diagnostics_share)
    ExpressiveSectionCard(
        title = stringResource(R.string.settings_diagnostics),
        subtitle = stringResource(R.string.settings_diagnostics_subtitle),
    ) {
        Text(
            text = if (lastExit == null) {
                stringResource(R.string.settings_diagnostics_no_exit)
            } else {
                stringResource(
                    R.string.settings_diagnostics_last_exit,
                    lastExit.kind.name,
                    formatExitTimestamp(lastExit.timestampEpochMs),
                )
            },
            style = MaterialTheme.typography.bodyMedium,
        )
        Text(
            text = pluralStringResource(
                R.plurals.settings_diagnostics_breadcrumbs,
                breadcrumbCount,
                breadcrumbCount,
            ),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OutlinedButton(
                onClick = {
                    copyCrashReport(context, crashReportProvider())
                    Toast.makeText(context, copiedMessage, Toast.LENGTH_SHORT).show()
                },
                enabled = exportEnabled,
                modifier = Modifier.weight(1f, fill = false),
            ) {
                Text(stringResource(R.string.settings_diagnostics_copy))
            }
            Button(
                onClick = {
                    shareCrashReport(context, crashReportProvider(), shareSubject, shareChooser, noAppMessage)
                },
                enabled = exportEnabled,
                modifier = Modifier.weight(1f, fill = false),
            ) {
                Text(stringResource(R.string.settings_diagnostics_share))
            }
        }
        Text(
            text = stringResource(R.string.settings_diagnostics_limits),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/**
 * Non-blocking banner shown once after an abnormal previous exit. It never
 * blocks the UI: sharing and dismissing both invoke [onAcknowledge] for this
 * exact exit, so the banner is not repeated on the next launch.
 */
@Composable
fun PreviousExitBanner(
    info: LastExitInfo,
    crashReportProvider: () -> String,
    onAcknowledge: () -> Unit,
) {
    val context = LocalContext.current
    val noAppMessage = stringResource(R.string.convert_no_app)
    val shareSubject = stringResource(R.string.settings_diagnostics_share_subject)
    val shareChooser = stringResource(R.string.settings_diagnostics_share)
    Surface(
        shape = androidx.compose.foundation.shape.RoundedCornerShape(
            LocalExpressiveShapes.current.largeCorner,
        ),
        color = MaterialTheme.colorScheme.errorContainer,
        contentColor = MaterialTheme.colorScheme.onErrorContainer,
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 8.dp),
    ) {
        Row(
            modifier = Modifier
                .statusBarsPadding()
                .padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Icon(
                imageVector = FastconvIcons.ErrorOutline,
                contentDescription = null,
                modifier = Modifier.size(24.dp),
            )
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = stringResource(R.string.crash_banner_title),
                    style = MaterialTheme.typography.titleSmall,
                )
                Text(
                    text = stringResource(
                        R.string.crash_banner_body,
                        info.kind.name,
                        formatExitTimestamp(info.timestampEpochMs),
                    ),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            Column {
                TextButton(onClick = {
                    shareCrashReport(context, crashReportProvider(), shareSubject, shareChooser, noAppMessage)
                    onAcknowledge()
                }) {
                    Text(stringResource(R.string.settings_diagnostics_share))
                }
                TextButton(onClick = onAcknowledge) {
                    Text(stringResource(R.string.expressive_dismiss))
                }
            }
        }
    }
}

@Composable
private fun formatExitTimestamp(epochMs: Long): String {
    val context = LocalContext.current
    return remember(epochMs, context) {
        if (epochMs > 0L) {
            DateFormat.getDateTimeInstance(
                DateFormat.MEDIUM,
                DateFormat.MEDIUM,
                Locale.getDefault(),
            ).format(Date(epochMs))
        } else {
            context.getString(R.string.settings_diagnostics_no_exit)
        }
    }
}

private fun copyCrashReport(context: Context, report: String) {
    val clipboard = context.getSystemService(ClipboardManager::class.java) ?: return
    clipboard.setPrimaryClip(ClipData.newPlainText("fastconv crash report", report))
}

private fun shareCrashReport(
    context: Context,
    report: String,
    subject: String,
    chooserTitle: String,
    noAppMessage: String,
) {
    val intent = Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"
        putExtra(Intent.EXTRA_SUBJECT, subject)
        putExtra(Intent.EXTRA_TEXT, report)
    }
    try {
        context.startActivity(Intent.createChooser(intent, chooserTitle))
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, noAppMessage, Toast.LENGTH_LONG).show()
    }
}
