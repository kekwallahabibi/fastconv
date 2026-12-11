package com.fastconv.android.ui.common

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.TransactionTooLargeException
import android.provider.DocumentsContract
import android.widget.Toast
import com.fastconv.android.R

/** Opens one output document with the best matching viewer. */
internal fun openOutput(context: Context, uri: String, mimeType: String) {
    val intent = Intent(Intent.ACTION_VIEW)
        .setDataAndType(Uri.parse(uri), mimeType)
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
    val parsed = ArrayList(uris.map(Uri::parse))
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
