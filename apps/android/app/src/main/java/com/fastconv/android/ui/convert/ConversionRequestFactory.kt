package com.fastconv.android.ui.convert

import com.fastconv.android.AudioOptions
import com.fastconv.android.ConversionRequest
import com.fastconv.android.ImageEncodeOptions
import com.fastconv.android.MediaRef
import com.fastconv.android.VideoOptions
import com.fastconv.android.ui.sheets.ImageFormatCapabilities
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
                val image = ImageFormatCapabilities.of(canonical)
                // Never silently downgrade an explicit lossless request.
                if (options.lossless && image.rejectsLossless) return null
                ConversionRequest.ConvertImage(
                    source = source,
                    target = targetRef,
                    format = format,
                    // Only lossy-capable encoders take quality; GIF rejects
                    // both quality and lossless. Sending them fails the job.
                    quality = options.imageQuality.takeIf { image.supportsQuality },
                    lossless = options.lossless && !image.rejectsLossless,
                    imageOptions = imageEncodeOptions(canonical, options),
                    spatialFilter = options.fx.toSpatialFilter(),
                )
            }
            MediaKind.AUDIO -> audioRequest(source, targetRef, format, options)
            MediaKind.VIDEO -> if (
                TargetFormatResolver.isAudioExtraction(kind, format, capabilities)
            ) {
                audioRequest(source, targetRef, format, options)
            } else if (OptionsDraft.isAnimationContainer(format, capabilities)) {
                // Animated image targets are CPU image encoders fed by decoded
                // video frames: always a transcode, never a remux, even when
                // the user set no video override. They carry no audio track.
                ConversionRequest.TranscodeVideo(
                    source = source,
                    target = targetRef,
                    format = format,
                    vcodec = null,
                    acodec = null,
                    quality = options.videoQuality,
                    vbitrate = null,
                    backendName = "cpu",
                    hwdecode = resolvedHwDecode(options),
                    videoOptions = null,
                    spatialFilter = options.fx.toSpatialFilter(),
                    temporalFilter = options.fx.toTemporalFilter(),
                    audioFilter = null,
                )
            } else if (options.wantsVideoTranscode) {
                // Pick the first container-compatible compiled codec (mjpeg
                // for mov/mkv/avi on the slim build) instead of assuming
                // h264. No compatible encoder means a clean user-facing
                // preflight error, never an uncompiled-feature failure.
                val pickedCodec = pickedVideoCodec(format, options, capabilities)
                    ?: return null
                val backend = resolvedVideoBackend(format, options, capabilities)
                // A codec only MediaCodec can serve must never be dispatched
                // to CPU: the native CPU encoder for it is not compiled (e.g.
                // slim build + H.264), so the job would fail after starting.
                if (
                    backend == "cpu" &&
                    capabilities.videoEncodeCodecs.none { it.equals(pickedCodec, true) }
                ) {
                    return null
                }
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
                    vcodec = pickedCodec,
                    acodec = options.videoAudioCodec,
                    // The sheet edits kbps; the FFI takes bits per second. The
                    // native encoder rejects quality and bitrate together, so
                    // bitrate wins if a stale snapshot holds both.
                    quality = options.videoQuality
                        .takeIf { options.videoBitrateKbps == null },
                    vbitrate = options.videoBitrateKbps?.times(1_000u),
                    backendName = backend,
                    hwdecode = resolvedHwDecode(options),
                    videoOptions = videoOptions(options),
                    spatialFilter = options.fx.toSpatialFilter(),
                    temporalFilter = temporal,
                    audioFilter = audio,
                )
            } else {
                // No video override: stream-copy the tracks instead of asking
                // for a transcode the native pipeline would reject.
                ConversionRequest.RemuxVideo(
                    source = source,
                    target = targetRef,
                    format = format,
                )
            }
        }
    }

    /**
     * Video codec for a transcode into [format]: the user's pick when it is
     * both compiled and container-compatible, otherwise the first such
     * compiled codec. Null when this build has no encoder for the container
     * (and MediaCodec cannot serve it either).
     */
    fun pickedVideoCodec(
        format: String,
        options: ConvertOptions,
        capabilities: FfiCompiledCapabilities,
    ): String? {
        val compatible = OptionsDraft.compiledVideoCodecsFor(format, capabilities)
        val userCodec = options.videoCodec
        if (userCodec != null) {
            val carried = userCodec.lowercase() in
                OptionsDraft.videoCodecsFor(setOf(format))
            val compiled = compatible.any { it.equals(userCodec, true) }
            return when {
                compiled && carried -> compatible.first { it.equals(userCodec, true) }
                // A container-incompatible pick is a preflight error even
                // when another compiled codec could be substituted.
                !carried -> null
                else -> mediaCodecCodec(userCodec, capabilities)
            }
        }
        // MJPEG is quality-only, so a bitrate request must use another encoder
        // when one is compiled. Prefer the container default (h264 for MP4,
        // MOV, MKV) over whatever happens to be first in the capability list.
        val default = defaultCodecName(format)
        val autoCapable = if (options.videoBitrateKbps == null) {
            compatible
        } else {
            compatible.filterNot { it.equals("mjpeg", ignoreCase = true) }
        }
        val auto = autoCapable.firstOrNull { it.equals(default, ignoreCase = true) }
            ?: autoCapable.firstOrNull()
            // Last resort: MJPEG still handles quality-only requests on slim
            // builds; a bitrate request then fails natively with a clear reason.
            ?: compatible.firstOrNull()
        if (auto != null) return auto
        // MediaCodec fallback: the container default first, then every other
        // codec the container carries that MediaCodec can serve (WebM carries
        // AV1 even though its default is VP9).
        return (listOf(default) + OptionsDraft.videoCodecsFor(setOf(format)))
            .firstNotNullOfOrNull { mediaCodecCodec(it, capabilities) }
    }

    /** MediaCodec-servable codec, or null when this build cannot encode it. */
    private fun mediaCodecCodec(
        codec: String?,
        capabilities: FfiCompiledCapabilities,
    ): String? {
        if (codec == null) return null
        val serves = capabilities.mediacodecVideoOutputSupported &&
            capabilities.mediacodecCompiled &&
            codec.lowercase() in OptionsDraft.MEDIACODEC_VIDEO_CODECS
        return codec.takeIf { serves }
    }

    private fun defaultCodecName(format: String): String =
        if (TargetFormatResolver.canonicalFormat(format) == "webm") "vp9" else "h264"

    /**
     * Strictly filters the sheet's image extras through the target format's
     * descriptor: a TIFF compression only for TIFF, an effort only where the
     * encoder accepts one (TIFF only with Deflate/Auto), a chroma only for
     * JPEG/AVIF. An all-null result collapses to null so the native side keeps
     * its defaults.
     */
    private fun imageEncodeOptions(
        canonical: String,
        options: ConvertOptions,
    ): ImageEncodeOptions? {
        val image = ImageFormatCapabilities.of(canonical)
        val filtered = ImageEncodeOptions(
            compressionLevel = options.imageCompressionLevel
                .takeIf { image.acceptsCompressionLevel(options.tiffCompression) },
            tiffCompression = options.tiffCompression
                .takeIf { image.supportsTiffCompression },
            chroma = options.imageChroma.takeIf { image.supportsChroma },
        )
        return filtered.takeUnless { it.isEmpty() }
    }

    /**
     * Clean, user-facing reason [create] would refuse this job, or null when
     * the job can run. Today that is the video-FX preflight: the user asked
     * for a re-encode (quality/FX/backend) into a container this build has
     * no compatible encoder for.
     */
    fun userFacingError(
        job: ConvertJob,
        capabilities: FfiCompiledCapabilities,
        options: ConvertOptions = ConvertOptions(),
    ): String? {
        val format = job.targetFormat ?: return null
        if (job.kind != MediaKind.VIDEO || !options.wantsVideoTranscode) return null
        if (TargetFormatResolver.isAudioExtraction(job.kind, format, capabilities)) return null
        // Animation targets are CPU image encoders and need no video codec.
        if (OptionsDraft.isAnimationContainer(format, capabilities)) return null
        if (pickedVideoCodec(format, options, capabilities) != null) return null
        val label = TargetFormatResolver.canonicalFormat(format).uppercase()
        return "No video encoder in this build can encode $label. " +
            "Pick MOV or MKV (MJPEG on this build) or an animated format."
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
        val codec = options.audioCodec?.lowercase() ?: OptionsDraft.defaultAudioCodec(canonical)
        val lossless = codec in OptionsDraft.LOSSLESS_AUDIO_CODECS ||
            canonical in LOSSLESS_AUDIO_FORMATS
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
        // A depth retained from a previous target is dropped when the resolved
        // codec cannot store it (e.g. INT24 for ALAC or MP3), instead of
        // failing native validation for a control the sheet no longer shows.
        val bitDepth = options.audioBitDepth?.takeIf {
            it in OptionsDraft.audioBitDepthChoices(codec, setOf(canonical))
        }
        val audioOptions = if (
            sampleRate == null &&
            effectiveBitrate == null &&
            options.audioChannels == null &&
            bitDepth == null &&
            options.audioTrackIndex == null
        ) {
            null
        } else {
            AudioOptions(
                sampleRate = sampleRate,
                channels = options.audioChannels,
                bitDepth = bitDepth,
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
        val canonical = TargetFormatResolver.canonicalFormat(format)
        // ALAC is carried inside MP4: fastconv-domain accepts both `.alac` and
        // `.m4a`, and Android's MediaProvider/Files app only reliably handle
        // `.m4a` with the audio/mp4 MIME type.
        val extension = if (canonical == "alac") "m4a" else canonical
        return "$stem.$extension"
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
        // Animation encoders are CPU-only; never hand them to MediaCodec.
        val isAnimation = capabilities.animatedOutputs.any { it.equals(format, true) } &&
            capabilities.videoContainers.none { it.equals(format, true) }
        if (isAnimation) return "cpu"
        // The effective codec is the first container-compatible compiled
        // codec (never a hardcoded h264 a slim build does not compile).
        val effectiveCodec = pickedVideoCodec(format, options, capabilities)?.lowercase()
            ?: defaultCodecName(format).lowercase()
        // Prefer a CPU encoder when one is compiled: it is the native default
        // and needs no hardware encoder.
        if (capabilities.videoEncodeCodecs.any { it.equals(effectiveCodec, true) }) {
            return "cpu"
        }
        // No CPU encoder serves this codec: route to MediaCodec when this
        // build can produce video through it (container muxing landed in #87).
        val mediaCodecServes = capabilities.mediacodecVideoOutputSupported &&
            capabilities.mediacodecCompiled &&
            effectiveCodec in OptionsDraft.MEDIACODEC_VIDEO_CODECS
        return if (mediaCodecServes) "mediacodec" else "cpu"
    }

    /**
     * Resolves `auto` decode. MediaCodec zero-copy surfaces cannot carry a CPU
     * spatial filter, and the pipeline rejects that pair outright.
     */
    private fun resolvedHwDecode(options: ConvertOptions): String {
        if (options.videoHwDecode != "auto") return options.videoHwDecode
        // A MediaCodec Surface cannot carry CPU spatial or temporal filters,
        // and the pipeline rejects that pair outright: Auto decode must fall
        // back to CPU whenever either filter is active.
        val filtered = options.fx.toSpatialFilter() != null ||
            options.fx.toTemporalFilter() != null
        return if (filtered) "cpu" else options.videoHwDecode
    }

    /** Targets that store PCM unchanged and reject any rate control. */
    private val LOSSLESS_AUDIO_FORMATS = setOf("wav", "flac", "alac", "aiff", "aif")

    /** Video-audio actions that carry no encoder options. */
    private val VIDEO_AUDIO_PASSTHROUGH = setOf("copy", "none")

    /** AAC exposes only bitrate; used when the user left it unset. */
    private const val DEFAULT_AAC_BITRATE_KBPS = 192u
}
