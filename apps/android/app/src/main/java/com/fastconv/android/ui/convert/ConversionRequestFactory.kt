package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionRequest
import com.fastconv.android.MediaRef
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/**
 * Turns one queued job plus the current output target into a validated
 * [ConversionRequest].
 *
 * The request variant is chosen from the probed kind and the resolved target
 * family: a video job pointed at an audio-only format becomes an audio
 * extraction, everything else is an image/audio conversion or a video remux.
 */
object ConversionRequestFactory {

    fun create(
        job: ConvertJob,
        target: MediaRef,
        capabilities: FfiCompiledCapabilities,
        options: ConvertOptions = ConvertOptions(),
    ): ConversionRequest? {
        val format = job.targetFormat ?: return null
        val kind = job.kind ?: return null
        if (job.probe !is ProbeState.Ready) return null
        val source = MediaRef(uri = job.uri, displayName = job.displayName)
        val targetRef = target.copy(displayName = target.displayName ?: outputName(job, format))
        return when (kind) {
            MediaKind.IMAGE -> ConversionRequest.ConvertImage(
                source = source,
                target = targetRef,
                format = format,
                quality = options.imageQuality,
                lossless = options.lossless,
            )
            MediaKind.AUDIO -> ConversionRequest.ConvertAudio(
                source = source,
                target = targetRef,
                format = format,
                quality = options.audioQuality,
                options = options.audioOptions,
            )
            MediaKind.VIDEO -> if (
                TargetFormatResolver.isAudioExtraction(kind, format, capabilities)
            ) {
                ConversionRequest.ConvertAudio(
                    source = source,
                    target = targetRef,
                    format = format,
                    quality = options.audioQuality,
                    options = options.audioOptions,
                )
            } else if (options.wantsVideoTranscode && capabilities.videoEncodeCodecs.isNotEmpty()) {
                ConversionRequest.TranscodeVideo(
                    source = source,
                    target = targetRef,
                    format = format,
                    quality = options.videoQuality,
                    vbitrate = options.videoBitrateKbps,
                    backendName = options.videoBackend,
                    hwdecode = options.videoHwDecode,
                )
            } else {
                // No video override, or no encoder compiled for this build:
                // stream-copy the tracks instead of asking for a transcode the
                // native pipeline would reject.
                ConversionRequest.RemuxVideo(
                    source = source,
                    target = targetRef,
                    format = format,
                )
            }
        }
    }

    /** Output document name keeping the requested format's extension. */
    fun outputName(job: ConvertJob, format: String): String {
        val stem = job.displayName
            .substringBeforeLast('.', job.displayName)
            .ifBlank { "fastconv-output" }
        return "$stem.${TargetFormatResolver.canonicalFormat(format)}"
    }
}
