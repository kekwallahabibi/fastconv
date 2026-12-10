package com.fastconv.android.ui.convert

import com.fastconv.android.AudioOptions
import com.fastconv.android.ConversionRequest
import com.fastconv.android.MediaRef
import com.fastconv.android.VideoOptions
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
                spatialFilter = options.fx.toSpatialFilter(),
            )
            MediaKind.AUDIO -> audioRequest(source, targetRef, format, options)
            MediaKind.VIDEO -> if (
                TargetFormatResolver.isAudioExtraction(kind, format, capabilities)
            ) {
                audioRequest(source, targetRef, format, options)
            } else if (options.wantsVideoTranscode && capabilities.videoEncodeCodecs.isNotEmpty()) {
                ConversionRequest.TranscodeVideo(
                    source = source,
                    target = targetRef,
                    format = format,
                    vcodec = options.videoCodec,
                    acodec = options.videoAudioCodec,
                    quality = options.videoQuality,
                    vbitrate = options.videoBitrateKbps,
                    backendName = options.videoBackend,
                    hwdecode = options.videoHwDecode,
                    videoOptions = videoOptions(options),
                    spatialFilter = options.fx.toSpatialFilter(),
                    temporalFilter = options.fx.toTemporalFilter(),
                    audioFilter = options.fx.toAudioFilter(),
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

    /**
     * Audio request with rate control the native encoder accepts: at most one
     * of quality/bitrate. Lossless targets reject both, AAC only exposes
     * bitrate, and every other lossy target takes whichever the user set.
     */
    private fun audioRequest(
        source: MediaRef,
        target: MediaRef,
        format: String,
        options: ConvertOptions,
    ): ConversionRequest.ConvertAudio {
        val canonical = TargetFormatResolver.canonicalFormat(format)
        val lossless = canonical in LOSSLESS_AUDIO_FORMATS
        val bitrateOnly = canonical == "aac" || canonical == "m4a"
        val bitrate = if (lossless) null else options.audioBitrateKbps
        val quality = when {
            lossless -> null
            bitrateOnly -> null
            bitrate != null -> null
            else -> options.audioQuality
        }
        val effectiveBitrate = when {
            lossless -> null
            bitrate != null -> bitrate
            bitrateOnly -> DEFAULT_AAC_BITRATE_KBPS
            else -> null
        }
        // Opus only encodes 48 kHz; the UI disables 44.1 kHz for it, and this
        // guard also covers a target changed after the rate was picked.
        val sampleRate = if (canonical == "opus") 48_000u else options.audioSampleRate
        val audioOptions = if (
            sampleRate == null &&
            effectiveBitrate == null &&
            options.audioChannels == null &&
            options.audioBitDepth == null &&
            options.audioTrackIndex == null
        ) {
            null
        } else {
            AudioOptions(
                sampleRate = sampleRate,
                channels = options.audioChannels,
                bitDepth = options.audioBitDepth,
                bitrateKbps = effectiveBitrate,
                trackIndex = options.audioTrackIndex,
            )
        }
        return ConversionRequest.ConvertAudio(
            source = source,
            target = target,
            format = format,
            codec = options.audioCodec,
            quality = quality,
            options = audioOptions,
            audioFilter = options.fx.toAudioFilter(),
        )
    }

    /** Audio overrides of a video re-encode, or null when none were set. */
    private fun videoOptions(options: ConvertOptions): VideoOptions? {
        if (
            options.videoAudioBitrateKbps == null &&
            options.videoAudioSampleRate == null &&
            options.videoAudioChannels == null
        ) {
            return null
        }
        return VideoOptions(
            audioBitrateKbps = options.videoAudioBitrateKbps,
            audioSampleRate = options.videoAudioSampleRate,
            audioChannels = options.videoAudioChannels,
        )
    }

    /** Output document name keeping the requested format's extension. */
    fun outputName(job: ConvertJob, format: String): String {
        val stem = job.displayName
            .substringBeforeLast('.', job.displayName)
            .ifBlank { "fastconv-output" }
        return "$stem.${TargetFormatResolver.canonicalFormat(format)}"
    }

    /** Targets that store PCM unchanged and reject any rate control. */
    private val LOSSLESS_AUDIO_FORMATS = setOf("wav", "flac", "alac", "aiff", "aif")

    /** AAC exposes only bitrate; used when the user left it unset. */
    private const val DEFAULT_AAC_BITRATE_KBPS = 192u
}
