package com.fastconv.android.ui.convert

import com.fastconv.android.AudioOptions
import com.fastconv.android.ConversionRequest
import com.fastconv.android.MediaRef
import com.fastconv.android.VideoOptions
import com.fastconv.android.ui.sheets.OptionsDraft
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
        val source = MediaRef(uri = job.uri, displayName = job.displayName, sizeBytes = job.sourceSizeBytes)
        val targetRef = target.copy(displayName = target.displayName ?: outputName(job, format))
        return when (kind) {
            MediaKind.IMAGE -> {
                val canonical = TargetFormatResolver.canonicalFormat(format)
                // Never silently downgrade an explicit lossless request.
                if (options.lossless && canonical in IMAGE_NO_LOSSLESS) return null
                ConversionRequest.ConvertImage(
                    source = source,
                    target = targetRef,
                    format = format,
                    // Only lossy-capable encoders take quality; GIF rejects
                    // both quality and lossless. Sending them fails the job.
                    quality = options.imageQuality.takeIf { canonical in IMAGE_QUALITY_FORMATS },
                    lossless = options.lossless && canonical !in IMAGE_NO_LOSSLESS,
                    spatialFilter = options.fx.toSpatialFilter(),
                )
            }
            MediaKind.AUDIO -> audioRequest(source, targetRef, format, options)
            MediaKind.VIDEO -> if (
                TargetFormatResolver.isAudioExtraction(kind, format, capabilities)
            ) {
                audioRequest(source, targetRef, format, options)
            } else if (
                options.wantsVideoTranscode &&
                (capabilities.videoEncodeCodecs.isNotEmpty() || capabilities.mediacodecCompiled)
            ) {
                val temporal = options.fx.toTemporalFilter()
                val audio = options.fx.toAudioFilter()
                // The video clock drives audio timing: an independent audio
                // speed is rejected natively. Refuse it instead of running a
                // doomed job (standalone audio still accepts its own speed).
                val audioSpeed = audio?.speed
                if (
                    audioSpeed != null &&
                    kotlin.math.abs(audioSpeed - 1.0) > 1e-6 &&
                    audioSpeed != temporal?.speed
                ) {
                    return null
                }
                ConversionRequest.TranscodeVideo(
                    source = source,
                    target = targetRef,
                    format = format,
                    vcodec = options.videoCodec,
                    acodec = options.videoAudioCodec,
                    // The sheet edits kbps; the FFI takes bits per second. The
                    // native encoder rejects quality and bitrate together, so
                    // bitrate wins if a stale snapshot holds both.
                    quality = options.videoQuality
                        .takeIf { options.videoBitrateKbps == null },
                    vbitrate = options.videoBitrateKbps?.times(1_000u),
                    backendName = resolvedVideoBackend(format, options, capabilities),
                    hwdecode = resolvedHwDecode(options),
                    videoOptions = videoOptions(options),
                    spatialFilter = options.fx.toSpatialFilter(),
                    temporalFilter = temporal,
                    audioFilter = audio,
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
        // The container is not the codec: an explicit codec (e.g. FLAC into
        // ogg) changes which rate control and sample rate the encoder accepts.
        val codec = options.audioCodec?.lowercase() ?: DEFAULT_AUDIO_CODEC[canonical]
        val lossless = codec in LOSSLESS_AUDIO_CODECS || canonical in LOSSLESS_AUDIO_FORMATS
        val bitrateOnly = codec == "aac"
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
        // Opus only encodes 48 kHz, whatever container or codec chip picked it.
        val sampleRate = if (codec == "opus") 48_000u else options.audioSampleRate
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
        // A copied or dropped audio track cannot carry encoder overrides.
        if (options.videoAudioCodec in VIDEO_AUDIO_PASSTHROUGH) return null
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

    /**
     * Resolves the sheet's `Auto` backend to a concrete one. Unlike image
     * stacking, the video transcode FFI has no `auto` backend, so the app must
     * decide: MediaCodec when it is compiled and can serve the codec, CPU
     * otherwise. This is a capability-based choice, not a retry after failure.
     */
    private fun resolvedVideoBackend(
        format: String,
        options: ConvertOptions,
        capabilities: FfiCompiledCapabilities,
    ): String {
        if (options.videoBackend != "auto") return options.videoBackend
        val canonical = TargetFormatResolver.canonicalFormat(format)
        // Animation encoders are CPU-only; never hand them to MediaCodec.
        val isAnimation = capabilities.animatedOutputs.any { it.equals(format, true) } &&
            capabilities.videoContainers.none { it.equals(format, true) }
        if (isAnimation) return "cpu"
        // The effective codec includes the container default (WebM is VP9),
        // which MediaCodec cannot encode.
        val effectiveCodec = options.videoCodec?.lowercase()
            ?: if (canonical == "webm") "vp9" else "h264"
        // Prefer a CPU encoder when one is compiled: MediaCodec video output
        // has no container muxer yet, so Auto must not route there needlessly.
        if (capabilities.videoEncodeCodecs.any { it.equals(effectiveCodec, true) }) {
            return "cpu"
        }
        // MediaCodec video output has no container muxer yet, so Auto must
        // never route there until that is implemented.
        val mediaCodecServes = OptionsDraft.MEDIACODEC_VIDEO_OUTPUT_SUPPORTED &&
            capabilities.mediacodecCompiled &&
            effectiveCodec in MEDIACODEC_VIDEO_CODECS
        return if (mediaCodecServes) "mediacodec" else "cpu"
    }

    /**
     * Resolves `auto` decode. MediaCodec zero-copy surfaces cannot carry a CPU
     * spatial filter, and the pipeline rejects that pair outright.
     */
    private fun resolvedHwDecode(options: ConvertOptions): String {
        if (options.videoHwDecode != "auto") return options.videoHwDecode
        return if (options.fx.toSpatialFilter() != null) "cpu" else options.videoHwDecode
    }

    /** Targets that store PCM unchanged and reject any rate control. */
    private val LOSSLESS_AUDIO_FORMATS = setOf("wav", "flac", "alac", "aiff", "aif")

    /** Audio codecs that reject quality and bitrate. */
    private val LOSSLESS_AUDIO_CODECS = setOf("flac", "pcm")

    /** Container's default audio codec, used when the user picks none. */
    private val DEFAULT_AUDIO_CODEC = mapOf(
        "mp3" to "mp3",
        "opus" to "opus",
        "flac" to "flac",
        "wav" to "pcm",
        "aiff" to "pcm",
        "aif" to "pcm",
        "ogg" to "vorbis",
        "aac" to "aac",
        "m4a" to "aac",
    )

    /** Image formats whose encoder accepts a quality value. */
    private val IMAGE_QUALITY_FORMATS = setOf(
        "jpg", "jpeg", "webp", "avif", "heic", "heif", "jxl",
    )

    /** Image formats whose encoder rejects `lossless = true`. */
    private val IMAGE_NO_LOSSLESS = setOf("gif", "jpeg", "avif", "heic", "heif")

    /** Codecs the MediaCodec encoder can serve. */
    private val MEDIACODEC_VIDEO_CODECS = setOf("h264", "hevc", "av1")

    /** Video-audio actions that carry no encoder options. */
    private val VIDEO_AUDIO_PASSTHROUGH = setOf("copy", "none")

    /** AAC exposes only bitrate; used when the user left it unset. */
    private const val DEFAULT_AAC_BITRATE_KBPS = 192u
}
