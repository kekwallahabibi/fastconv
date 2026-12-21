package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.ConversionRequest
import com.fastconv.android.FastconvEngine
import com.fastconv.android.MediaRef
import com.fastconv.android.SafRoutingPolicy
import com.fastconv.android.data.ConversionBreadcrumbs
import com.fastconv.android.toFfi
import com.fastconv.android.ui.convert.ConvertJob
import com.fastconv.android.ui.convert.ConversionRequestFactory
import com.fastconv.android.ui.convert.MediaKind
import com.fastconv.android.ui.convert.ProbeState
import java.io.File
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Real-entry-path dispatch for suite rows. Factory rows build their
 * [ConversionRequest] through [ConversionRequestFactory] exactly like the
 * Convert workspace (ConvertJob + ConvertOptions + compiled capabilities);
 * stack and extract rows build the same request shapes as the Stack and
 * Frames workspaces (`StackViewModel.buildRequest` /
 * `FramesViewModel.buildRequest`).
 *
 * Execution mirrors `SafMediaBridge.callNative` variant-for-variant (same
 * engine calls, same `toFfi` mappings, same audio-format resolution) with
 * [FfiMediaEndpoint.Path] endpoints instead of SAF descriptors: suite
 * fixtures are app-cache files, so SAF staging/write-back is bypassed
 * deliberately while the dispatch decision and the native call stay the
 * production ones. That is the layer a dispatch-level crash (e.g. a speed
 * edit flipping `wantsVideoTranscode`) lives in.
 */

/** Media family a suite input belongs to, for the Convert job model. */
fun suiteMediaKind(input: SuiteInput): MediaKind = when (input) {
    SuiteInput.PNG_IMAGE, SuiteInput.JPEG_IMAGE, SuiteInput.FRAMES -> MediaKind.IMAGE
    SuiteInput.WAV_AUDIO -> MediaKind.AUDIO
    SuiteInput.VIDEO_CLIP, SuiteInput.AV_CLIP -> MediaKind.VIDEO
}

/**
 * Builds the Convert-workspace request for a factory row, or null when the
 * factory refuses it (the caller records the factory's own user-facing
 * error, never a fabricated one). [input] is the single generated fixture.
 */
fun buildSuiteFactoryRequest(
    row: SuiteRow,
    input: File,
    output: File,
    capabilities: FfiCompiledCapabilities,
): ConversionRequest? {
    val options = row.factoryOptions ?: return null
    val format = row.factoryFormat ?: return null
    val job = ConvertJob(
        id = row.id,
        uri = input.absolutePath,
        displayName = input.name,
        kind = suiteMediaKind(row.input),
        probe = ProbeState.Ready(),
        targetFormat = format,
        sourceSizeBytes = input.length(),
    )
    val target = MediaRef(uri = output.absolutePath, displayName = output.name)
    return ConversionRequestFactory.create(job, target, capabilities, options)
}

/** Stack-to-video request in the Stack workspace's shape (multi-image sources). */
fun buildSuiteStackRequest(row: SuiteRow, frameInputs: List<File>, output: File): ConversionRequest.StackImages {
    val plan = row.plan as FastconvPlan.Stack
    return ConversionRequest.StackImages(
        sources = frameInputs.map { MediaRef(uri = it.absolutePath, displayName = it.name) },
        target = MediaRef(uri = output.absolutePath, displayName = output.name),
        fps = plan.fps,
        format = plan.format,
        vcodec = when (plan.format.lowercase()) {
            "mp4" -> "h264"
            "mov" -> "mjpeg"
            else -> null
        },
        quality = plan.quality,
        loopCount = plan.loopCount,
        backendName = "cpu",
        spatialFilter = null,
    )
}

/** Video-to-frames request in the Frames workspace's shape. */
fun buildSuiteExtractRequest(row: SuiteRow, input: File, framesDir: File): ConversionRequest.ExtractFrames {
    val plan = row.plan as FastconvPlan.Image
    return ConversionRequest.ExtractFrames(
        source = MediaRef(uri = input.absolutePath, displayName = input.name),
        target = MediaRef(uri = framesDir.absolutePath, displayName = framesDir.name),
        format = plan.format,
        quality = plan.quality,
        every = null,
        fps = null,
        start = 0uL,
        end = null,
        spatialFilter = null,
    )
}

/** Request-kind label for reports/breadcrumbs (single dispatch vocabulary). */
fun suiteDispatchKind(request: ConversionRequest): String = ConversionBreadcrumbs.kindLabel(request)

/**
 * Executes one suite [ConversionRequest] on generated files. [inputFiles]
 * are the row's generated inputs (one, or the frame sequence for stack);
 * [output] is the per-repeat output file and [outputDir] the per-repeat
 * directory (frame extraction target).
 */
suspend fun executeSuiteRequest(
    engine: FastconvEngine,
    request: ConversionRequest,
    inputFiles: List<File>,
    output: File,
    outputDir: File,
    budget: FfiResourceBudget,
    observer: ConversionObserver,
) {
    val source = FfiMediaEndpoint.Path(inputFiles.first().absolutePath)
    val target = FfiMediaEndpoint.Path(output.absolutePath)
    when (request) {
        is ConversionRequest.ConvertImage -> engine.convertImage(
            source = source,
            target = target,
            format = request.format,
            quality = request.quality,
            lossless = request.lossless,
            imageOptions = request.imageOptions?.toFfi(),
            spatialFilter = request.spatialFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )

        is ConversionRequest.ConvertAudio -> engine.convertAudio(
            source = source,
            target = target,
            format = SafRoutingPolicy.resolveAudioFormat(request),
            codec = request.codec,
            quality = request.quality,
            options = request.options?.toFfi(),
            audioFilter = request.audioFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )

        is ConversionRequest.RemuxVideo -> engine.remuxVideo(
            source = source,
            target = target,
            format = request.format,
            budget = budget,
            observer = observer,
        )

        is ConversionRequest.TranscodeVideo -> engine.transcodeVideo(
            source = source,
            target = target,
            format = request.format,
            vcodec = request.vcodec,
            acodec = request.acodec,
            quality = request.quality,
            vbitrate = request.vbitrate,
            backendName = request.backendName,
            hwdecode = request.hwdecode,
            videoOptions = request.videoOptions?.toFfi(),
            spatialFilter = request.spatialFilter?.toFfi(),
            temporalFilter = request.temporalFilter?.toFfi(),
            audioFilter = request.audioFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )

        is ConversionRequest.ExtractFrames -> engine.extractFrames(
            source = source,
            outputDir = outputDir.absolutePath,
            format = request.format,
            quality = request.quality,
            every = request.every,
            fps = request.fps,
            start = request.start,
            end = request.end,
            spatialFilter = request.spatialFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )

        is ConversionRequest.StackImages -> engine.stackImages(
            sources = inputFiles.map { it.absolutePath },
            target = output.absolutePath,
            fps = request.fps,
            format = request.format,
            vcodec = request.vcodec,
            quality = request.quality,
            loopCount = request.loopCount,
            backendName = request.backendName,
            spatialFilter = request.spatialFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )
    }
}
