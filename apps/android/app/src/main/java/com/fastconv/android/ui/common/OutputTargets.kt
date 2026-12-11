package com.fastconv.android.ui.common

import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import com.fastconv.android.FastconvFailure
import com.fastconv.android.MediaRef
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.data.SaveLocationMode
import com.fastconv.android.ui.convert.MediaKind

/**
 * Resolves where a conversion goes when the user has not picked a one-off
 * target.
 *
 * MediaStore routes by media type into the public collections (Pictures,
 * Music, Movies, Downloads); a persisted custom folder overrides that for
 * every type. Below API 29 MediaStore writes are not possible without the
 * legacy storage permission this app does not request, so no automatic target
 * exists and the UI keeps requiring an explicit SAF document.
 */
object OutputTargets {

    fun resolve(kind: MediaKind?, settings: OutputSettings): MediaRef? {
        if (settings.effectiveSaveLocation == SaveLocationMode.CUSTOM_FOLDER) {
            return settings.customFolderUri?.let { uri -> MediaRef(uri) }
        }
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return null
        return MediaRef(mediaStoreCollection(kind).toString())
    }

    /**
     * Resolves the automatic target from the *output* type, not the source:
     * extracting audio from a video or stacking images into a video container
     * must land in the collection matching the produced MIME type, otherwise
     * MediaProvider rejects the insert on Android 10+.
     */
    fun resolveForOutput(
        format: String?,
        displayName: String,
        settings: OutputSettings,
    ): MediaRef? = resolve(kindForOutput(format, displayName), settings)

    /** Media family of the produced file; unknown types fall back to Downloads. */
    fun kindForOutput(format: String?, displayName: String): MediaKind? =
        when (mimeTypeFor(format, displayName).substringBefore('/')) {
            "image" -> MediaKind.IMAGE
            "video" -> MediaKind.VIDEO
            "audio" -> MediaKind.AUDIO
            else -> null
        }

    /** True when an automatic target can be resolved for this configuration. */
    fun isAvailable(settings: OutputSettings): Boolean =
        settings.effectiveSaveLocation == SaveLocationMode.CUSTOM_FOLDER ||
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q

    /** Short human label for the settings/dock summary. */
    fun label(settings: OutputSettings): String =
        if (settings.effectiveSaveLocation == SaveLocationMode.CUSTOM_FOLDER) {
            settings.customFolderName ?: settings.customFolderUri ?: "Custom folder"
        } else {
            "MediaStore"
        }

    /** Public collection for one media family; unknown kinds land in Downloads. */
    fun mediaStoreCollection(kind: MediaKind?): Uri = when (kind) {
        MediaKind.IMAGE -> MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        MediaKind.AUDIO -> MediaStore.Audio.Media.EXTERNAL_CONTENT_URI
        MediaKind.VIDEO -> MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        // Downloads only exists from API 29. resolve() refuses this case below
        // that level; throwing here keeps a direct caller from silently writing
        // into a collection that does not exist.
        null -> if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            MediaStore.Downloads.EXTERNAL_CONTENT_URI
        } else {
            throw FastconvFailure.Unsupported(
                "MediaStore output requires Android 10 (API 29) or newer",
            )
        }
    }
}
