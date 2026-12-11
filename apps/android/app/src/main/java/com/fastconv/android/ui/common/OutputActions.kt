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
    try {
        context.startActivity(intent)
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, R.string.convert_no_app, Toast.LENGTH_SHORT).show()
    }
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
    try {
        context.startActivity(intent)
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, R.string.workspace_no_folder_app, Toast.LENGTH_SHORT).show()
    }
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
    try {
        context.startActivity(
            Intent.createChooser(send, context.getString(R.string.convert_share_chooser)),
        )
    } catch (_: ActivityNotFoundException) {
        Toast.makeText(context, R.string.convert_no_app, Toast.LENGTH_SHORT).show()
    } catch (_: TransactionTooLargeException) {
        // Hundreds of frame URIs exceed the Binder transaction limit.
        Toast.makeText(context, R.string.workspace_share_too_many, Toast.LENGTH_LONG).show()
    } catch (_: SecurityException) {
        // A revoked or ungrantable SAF grant must not crash the app.
        Toast.makeText(context, R.string.workspace_share_denied, Toast.LENGTH_LONG).show()
    }
}
