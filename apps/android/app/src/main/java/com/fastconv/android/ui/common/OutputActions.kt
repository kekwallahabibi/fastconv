package com.fastconv.android.ui.common

import android.content.ActivityNotFoundException
import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.FileUriExposedException
import android.os.TransactionTooLargeException
import android.provider.DocumentsContract
import android.widget.Toast
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.fastconv.android.R
import com.fastconv.android.ui.icons.FastconvIcons
import java.io.File

/**
 * Maps a raw `file://` output through the app's [FileProvider] so receivers get
 * a readable `content://` URI; SAF/media-store URIs pass through unchanged.
 *
 * Since Android 7 a bare `file://` in an Intent throws
 * [android.os.FileUriExposedException], and providers may revoke their own
 * grants once the app is gone - the history keeps URIs that outlive the
 * conversion, so both cases must resolve to something the receiver may read.
 */
internal fun Context.shareableUri(uri: String): Uri {
    val parsed = Uri.parse(uri)
    if (parsed.scheme != ContentResolver.SCHEME_FILE) return parsed
    // An empty `file://` path has no file behind it; keep the URI so the
    // caller's launch guard shows a toast instead of the provider crashing.
    val path = parsed.path?.takeIf { it.isNotBlank() } ?: return parsed
    return try {
        FileProvider.getUriForFile(this, "$packageName.fileprovider", File(path))
    } catch (_: IllegalArgumentException) {
        // Outside the configured provider roots or no longer on disk: the
        // viewer cannot open it anyway, so leave the original URI to fail
        // through the launch guard's toast instead of crashing here.
        parsed
    }
}

/** Opens one output document with the best matching viewer. */
internal fun openOutput(context: Context, uri: String, mimeType: String) {
    val intent = Intent(Intent.ACTION_VIEW)
        .setDataAndType(context.shareableUri(uri), mimeType)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    launchGuard(context, R.string.convert_no_app) { context.startActivity(intent) }
}

/** Opens a SAF tree/document directory, falling back to a clear message. */
internal fun openFolder(context: Context, treeUri: String) {
    val uri = Uri.parse(treeUri)
    // A tree URI is not a document URI: viewers need the document behind the
    // tree root, otherwise ACTION_VIEW has nothing it can open.
    val documentUri = if (DocumentsContract.isTreeUri(uri)) {
        DocumentsContract.buildDocumentUriUsingTree(uri, DocumentsContract.getTreeDocumentId(uri))
    } else {
        uri
    }
    val intent = Intent(Intent.ACTION_VIEW)
        .setDataAndType(documentUri, DocumentsContract.Document.MIME_TYPE_DIR)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    launchGuard(context, R.string.workspace_no_folder_app) { context.startActivity(intent) }
}

/** Shares one or many output documents through the system chooser. */
internal fun shareOutputs(context: Context, uris: List<String>, mimeType: String) {
    if (uris.isEmpty()) return
    val parsed = ArrayList(uris.map(context::shareableUri))
    val send = (
        if (parsed.size == 1) {
            Intent(Intent.ACTION_SEND)
                .setType(mimeType)
                .putExtra(Intent.EXTRA_STREAM, parsed.first())
        } else {
            Intent(Intent.ACTION_SEND_MULTIPLE)
                .setType(mimeType)
                .putParcelableArrayListExtra(Intent.EXTRA_STREAM, parsed)
        }
        ).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    launchGuard(context, R.string.convert_no_app) {
        context.startActivity(
            Intent.createChooser(send, context.getString(R.string.convert_share_chooser)),
        )
    }
}

/**
 * The one Open/Share pair used by Convert, Frames, Stack and History.
 *
 * Open is the filled tonal primary action (with icon), Share the outlined
 * counterpart, so a completed conversion always looks the same no matter
 * which workspace produced it. Null callbacks hide the respective button
 * (for example Share when no output URIs survived).
 */
@Composable
fun OutputActionButtons(
    onOpen: (() -> Unit)?,
    onShare: (() -> Unit)?,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (onOpen != null) {
            FilledTonalButton(onClick = onOpen) {
                Icon(
                    imageVector = FastconvIcons.OpenInNew,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp),
                )
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.convert_open))
            }
        }
        if (onShare != null) {
            OutlinedButton(onClick = onShare) {
                Icon(
                    imageVector = FastconvIcons.Share,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp),
                )
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.convert_share))
            }
        }
    }
}

/**
 * Runs a startActivity and turns expected external failures into a toast.
 *
 * A too-large Binder transaction surfaces as a [RuntimeException] whose cause
 * is [TransactionTooLargeException] (the platform wraps the checked
 * RemoteException), so the direct catch alone would miss it. A revoked SAF
 * grant throws [SecurityException]. Unrelated runtime errors still propagate.
 */
private inline fun launchGuard(context: Context, message: Int, block: () -> Unit) {
    try {
        block()
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, message, Toast.LENGTH_SHORT).show()
    } catch (_: SecurityException) {
        Toast.makeText(context, R.string.workspace_share_denied, Toast.LENGTH_LONG).show()
    } catch (_: TransactionTooLargeException) {
        Toast.makeText(context, R.string.workspace_share_too_many, Toast.LENGTH_LONG).show()
    } catch (_: FileUriExposedException) {
        // A bare `file://` URI that could not be mapped to a provider (empty
        // path or missing file) would crash the app on Android 7+.
        Toast.makeText(context, message, Toast.LENGTH_SHORT).show()
    } catch (error: RuntimeException) {
        val cause = generateSequence<Throwable>(error) { it.cause }
            .firstOrNull { it is TransactionTooLargeException }
        if (cause != null) {
            Toast.makeText(context, R.string.workspace_share_too_many, Toast.LENGTH_LONG).show()
        } else {
            throw error
        }
    }
}
