package com.fastconv.android.data

import com.fastconv.android.ConversionOutcome
import com.fastconv.android.ConversionRequest
import com.fastconv.android.FastconvFailure
import com.fastconv.android.requestedFormat

/**
 * Builds the bounded, path-free summaries recorded for conversion operations.
 *
 * A summary carries the operation kind, the source count, the requested
 * target format and outcome sizes/errors only. Source/target URIs, display
 * names and outcome messages are deliberately excluded: the crash report
 * must never leak file contents or user paths beyond what the user already
 * sees, and these summaries are the single place that rule is enforced for
 * conversions. The exhaustive `when` makes a new request kind a compile
 * error until it gets a breadcrumb label.
 */
object ConversionBreadcrumbs {

    fun kindLabel(request: ConversionRequest): String = when (request) {
        is ConversionRequest.ConvertImage -> "convert_image"
        is ConversionRequest.ConvertAudio -> "convert_audio"
        is ConversionRequest.RemuxVideo -> "remux_video"
        is ConversionRequest.TranscodeVideo -> "transcode_video"
        is ConversionRequest.ExtractFrames -> "extract_frames"
        is ConversionRequest.StackImages -> "stack_images"
    }

    fun startedDetail(request: ConversionRequest): String = buildString {
        append("kind=").append(kindLabel(request))
        append(" sources=").append(request.sources.size)
        append(" target=").append(request.requestedFormat ?: "auto")
    }

    fun completedDetail(request: ConversionRequest, outcome: ConversionOutcome): String =
        startedDetail(request) +
            " outputs=${outcome.outputUris.size}" +
            " outputBytes=${outcome.outputSizeBytes ?: -1}" +
            " sourceBytes=${outcome.sourceSizeBytes ?: -1}"

    fun failedDetail(request: ConversionRequest, failure: FastconvFailure): String =
        // userMessage is already stripped of staging paths and build hints,
        // but SAF errors embed the source content:// URI, whose percent-encoded
        // document ID is the user's file/folder path. The store sanitizes
        // length/control characters on top of this redaction.
        startedDetail(request) +
            " error=${failure::class.simpleName}: ${redactUris(failure.userMessage)}"

    fun cancelledDetail(request: ConversionRequest): String =
        startedDetail(request) + " cancelled=true"

    /**
     * Replaces every URI - the only place document IDs appear. One or two
     * slashes: the frozen user message may already have had path segments
     * collapsed (`content:/primary%3ADCIM...`), and a percent-encoded
     * document ID is still the user's path.
     */
    private fun redactUris(message: String): String = URI_REGEX.replace(message, "<uri>")

    private val URI_REGEX = Regex("""[A-Za-z][A-Za-z0-9+.\-]*:/{1,2}\S+""")
}
