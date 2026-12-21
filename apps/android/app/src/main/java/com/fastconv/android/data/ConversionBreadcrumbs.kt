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

    /**
     * Name-free failure summary: the failure class only. The user-facing
     * message is deliberately excluded - it can retain display names (e.g.
     * `cannot create PrivateHoliday.png in <tree>`) or paths that no
     * sanitizer reliably removes, and this detail is exported and shared.
     */
    fun failedDetail(request: ConversionRequest, failure: FastconvFailure): String =
        startedDetail(request) + " error=${failure::class.simpleName}"

    fun cancelledDetail(request: ConversionRequest): String =
        startedDetail(request) + " cancelled=true"
}
