package com.fastconv.android.data

import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionRequest
import com.fastconv.android.SafRoutingPolicy
import com.fastconv.android.mimeTypeFor
import com.fastconv.android.requestedFormat
import java.net.URLDecoder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch

/**
 * Shared bridge from a finished conversion to the recent-conversions history.
 *
 * Every workspace (Convert, Frames, Stack) records through this one helper, so
 * the derived display name, MIME type, formats and sizes stay identical no
 * matter which screen produced the result. The write is launched on the
 * caller's scope: history is best-effort bookkeeping and must never delay or
 * fail the conversion result itself.
 */
class HistoryRecorder(
    private val repository: HistoryRepository,
    private val scope: CoroutineScope,
    /** Optional crash-report breadcrumb sink for completed conversions. */
    private val breadcrumbs: BreadcrumbSink? = null,
) {

    /** Records [outcome] if it wrote at least one document. */
    fun record(
        request: ConversionRequest,
        outcome: ConversionOutcome,
        sourceFormat: String? = null,
        targetFormat: String? = request.requestedFormat,
    ) {
        // Recorded for every completed operation, even one that wrote no
        // document (cancelled write-back): the crash report needs the
        // operation trail, not only the history-worthy outcomes. The summary
        // is kind/format/sizes only - never names, URIs or file contents.
        breadcrumbs?.record(
            BreadcrumbCategory.CONVERSION,
            "conversion_completed",
            ConversionBreadcrumbs.completedDetail(request, outcome),
        )
        val entry = buildEntry(request, outcome, sourceFormat, targetFormat) ?: return
        // NonCancellable: a completed conversion's history write must not be
        // dropped because the ViewModel scope is torn down right after.
        scope.launch(NonCancellable) {
            try {
                repository.record(entry)
            } catch (cancellation: CancellationException) {
                throw cancellation
            } catch (_: Exception) {
                // Best effort by contract: a failed history write (disk full,
                // corrupt store) must never crash the app or fail a conversion
                // that already completed. It is still reported so the shell
                // can show a snackbar instead of pretending it was saved.
                repository.reportWriteFailure()
            }
        }
    }

    /**
     * Derives the history entry for one finished conversion, or null when
     * nothing was written (a cancelled write-back, for example).
     */
    fun buildEntry(
        request: ConversionRequest,
        outcome: ConversionOutcome,
        sourceFormat: String? = null,
        targetFormat: String? = request.requestedFormat,
    ): HistoryEntry? {
        val outputUris = outcome.outputUris.filter { it.isNotBlank() }
        if (outputUris.isEmpty()) return null
        // Prefer the name the provider actually published (AUTO_NUMBER may have
        // appended " (n)"), then the requested target name, then the URI.
        val primaryName = outcome.outputDisplayName
            ?.takeIf { it.isNotBlank() }
            ?: request.target.displayName?.takeIf { it.isNotBlank() }
            ?: fallbackDisplayName(outputUris.first())
        // Negative sizes mean "unknown" from some providers; the codec treats
        // them as corrupt and would drop the whole entry on reload.
        val sourceSizes = request.sources.mapNotNull { it.sizeBytes?.takeIf { size -> size >= 0L } }
        val sourceSize = outcome.sourceSizeBytes?.takeIf { it >= 0L }
            ?: sourceSizes.takeIf { it.size == request.sources.size }?.sum()
        // A SAF-tree target is one folder that received many files: keep the
        // folder so History can open it even after the URI cap drops the rest.
        val outputFolderUri = request.target.uri.takeIf { target ->
            outputUris.size > HistoryRepository.MAX_OUTPUT_URIS_PER_ENTRY ||
                // Same tree-root classification as the writer: a document
                // inside a tree also contains "/tree/" but is a file.
                SafRoutingPolicy.isTreeUri(target)
        }
        return repository.newEntry(
            displayName = primaryName,
            mimeType = mimeTypeFor(targetFormat, primaryName),
            outputUris = outputUris,
            sourceFormat = sourceFormat ?: request.sources.firstOrNull()
                ?.displayName
                ?.substringAfterLast('.', "")
                ?.takeIf { it.isNotBlank() },
            targetFormat = targetFormat,
            sourceSizeBytes = sourceSize,
            outputSizeBytes = outcome.outputSizeBytes?.takeIf { it >= 0L },
            outputFolderUri = outputFolderUri,
        )
    }

    /**
     * A SAF tree-child document id is percent-encoded and can contain slashes
     * (`primary%3AFrames%2Fframe_00001.png`); decode it and keep only the file
     * name so the history headline is readable.
     */
    private fun fallbackDisplayName(uri: String): String {
        val raw = uri.substringAfterLast('/')
        val decoded = try {
            // URLDecoder is form-decoding: escape a literal '+' first so
            // "frame+1.png" does not become "frame 1.png".
            URLDecoder.decode(raw.replace("+", "%2B"), "UTF-8")
        } catch (_: IllegalArgumentException) {
            raw
        }
        return decoded.substringAfterLast('/').substringAfterLast(':').takeIf { it.isNotBlank() }
            ?: "fastconv-output"
    }
}
