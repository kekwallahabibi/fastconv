package com.fastconv.android.ui.sheets

import com.fastconv.android.AudioBitDepth
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/**
 * Encoding options shared by the Convert, Frames and Stack workspaces.
 *
 * Rate control and the encode backend are sealed: quality and bitrate can
 * never be set at once, and the backend is always exactly one concrete choice
 * (never a silent hardware-to-CPU rewrite).
 */

/** Exactly one rate-control strategy. */
sealed interface RateControlMode {
    data class Quality(val value: UByte) : RateControlMode

    data class Bitrate(val kbps: UInt) : RateControlMode
}

/** Concrete encode backend; [backendName] is what the FFI expects. */
sealed interface EncodeBackend {
    /** Lets the native planner choose; the default for a fresh batch. */
    data object Auto : EncodeBackend

    data object Cpu : EncodeBackend

    data object MediaCodec : EncodeBackend

    val backendName: String
        get() = when (this) {
            Auto -> "auto"
            Cpu -> "cpu"
            MediaCodec -> "mediacodec"
        }

    companion object {
        /** Every selectable backend, in display order. */
        val all: List<EncodeBackend> = listOf(Auto, Cpu, MediaCodec)
    }
}

/** Media family a sheet section applies to. */
enum class OptionsTarget { IMAGE, AUDIO, VIDEO }

/** Pending output formats grouped by the request family that consumes them. */
data class TargetFormats(
    val image: Set<String> = emptySet(),
    val audio: Set<String> = emptySet(),
    val video: Set<String> = emptySet(),
)

/** One validation finding of an [OptionsDraft]. */
sealed interface OptionsValidationIssue {
    data class QualityOutOfRange(val target: OptionsTarget, val value: Int) :
        OptionsValidationIssue

    data class BitrateOutOfRange(val target: OptionsTarget, val kbps: UInt) :
        OptionsValidationIssue

    data class SampleRateInvalid(val value: UInt) : OptionsValidationIssue
    data class ChannelsInvalid(val value: UShort) : OptionsValidationIssue
    data class CodecNotCompiled(val target: OptionsTarget, val codec: String) :
        OptionsValidationIssue

    /** Audio overrides cannot be combined with a copied or dropped track. */
    data class AudioOverrideWithPassthrough(val codec: String) : OptionsValidationIssue

    /** The codec is compiled but the pending output container cannot carry it. */
    data class CodecUnsupportedForTarget(val target: OptionsTarget, val codec: String) :
        OptionsValidationIssue

    /** Lossless was requested for an image format that only encodes lossy. */
    data object LosslessUnsupportedForTarget : OptionsValidationIssue

    /** MediaCodec was selected but cannot serve the current codec/build. */
    data class MediaCodecUnavailable(val codec: String?) : OptionsValidationIssue

    /** Human-readable text for pills and banners. */
    val message: String
        get() = when (this) {
            is QualityOutOfRange -> "${target.name.lowercase()} quality must be 1..100, got $value"
            is BitrateOutOfRange -> "${target.name.lowercase()} bitrate out of range: $kbps kbps"
            is SampleRateInvalid -> "Sample rate must be greater than zero, got $value"
            is ChannelsInvalid -> "Channel count must be 1..8, got $value"
            is CodecNotCompiled -> "$codec is not compiled into this build"
            is AudioOverrideWithPassthrough ->
                "Clear the audio bitrate, sample rate and channels when the track is $codec"
            is CodecUnsupportedForTarget ->
                "$codec cannot be carried by the selected output container"
            OptionsValidationIssue.LosslessUnsupportedForTarget ->
                "Lossless is not supported for the selected image format"
            is MediaCodecUnavailable ->
                "MediaCodec is unavailable${codec?.let { " for $it" } ?: ""}; pick CPU or another codec"
        }
}

/** Full option snapshot of the shared encoding sheet. */
data class OptionsDraft(
    // Image
    val imageQuality: UByte = 82u,
    val lossless: Boolean = false,
    // Audio
    val audioCodec: String? = null,
    // Null means "no explicit rate control": the native encoder keeps its
    // default (a stream copy for video). The sheet never fabricates a mode.
    val audioRateControl: RateControlMode? = null,
    // Auto: the native encoder keeps the source sample rate unless the user
    // explicitly resamples.
    val audioSampleRate: UInt? = null,
    val audioChannels: UShort? = null,
    val audioBitDepth: AudioBitDepth? = null,
    val audioTrackIndex: UInt? = null,
    // Video
    val videoCodec: String? = null,
    val videoRateControl: RateControlMode? = null,
    val videoAudioCodec: String? = null,
    val videoAudioBitrateKbps: UInt? = null,
    val videoAudioSampleRate: UInt? = null,
    val videoAudioChannels: UShort? = null,
    val videoBackend: EncodeBackend = EncodeBackend.Auto,
) {
    /** Every finding for [targets], in image/audio/video order. */
    fun validationIssues(
        capabilities: FfiCompiledCapabilities,
        targets: Set<OptionsTarget>,
        formats: TargetFormats = TargetFormats(),
    ): List<OptionsValidationIssue> = buildList {
        if (OptionsTarget.IMAGE in targets) {
            if (imageQuality.toInt() !in QUALITY_RANGE) {
                add(OptionsValidationIssue.QualityOutOfRange(OptionsTarget.IMAGE, imageQuality.toInt()))
            }
            if (
                lossless &&
                formats.image.isNotEmpty() &&
                formats.image.any { it in IMAGE_LOSSLESS_UNSUPPORTED }
            ) {
                add(OptionsValidationIssue.LosslessUnsupportedForTarget)
            }
        }
        if (OptionsTarget.AUDIO in targets) {
            when (val mode = audioRateControl) {
                null -> Unit
                is RateControlMode.Quality -> if (mode.value.toInt() !in QUALITY_RANGE) {
                    add(
                        OptionsValidationIssue.QualityOutOfRange(
                            OptionsTarget.AUDIO,
                            mode.value.toInt(),
                        ),
                    )
                }
                is RateControlMode.Bitrate -> if (mode.kbps !in BITRATE_RANGE) {
                    add(OptionsValidationIssue.BitrateOutOfRange(OptionsTarget.AUDIO, mode.kbps))
                }
            }
            audioSampleRate?.let {
                if (it == 0u) add(OptionsValidationIssue.SampleRateInvalid(it))
            }
            audioChannels?.let {
                if (it.toInt() !in CHANNEL_RANGE) add(OptionsValidationIssue.ChannelsInvalid(it))
            }
            audioCodec?.let {
                if (it !in supportedAudioCodecs(capabilities)) {
                    add(OptionsValidationIssue.CodecNotCompiled(OptionsTarget.AUDIO, it))
                } else if (
                    formats.audio.isNotEmpty() &&
                    it !in audioCodecsFor(formats.audio, capabilities)
                ) {
                    add(OptionsValidationIssue.CodecUnsupportedForTarget(OptionsTarget.AUDIO, it))
                }
            }
        }
        if (OptionsTarget.VIDEO in targets) {
            when (val mode = videoRateControl) {
                null -> Unit
                is RateControlMode.Quality -> if (mode.value.toInt() !in QUALITY_RANGE) {
                    add(
                        OptionsValidationIssue.QualityOutOfRange(
                            OptionsTarget.VIDEO,
                            mode.value.toInt(),
                        ),
                    )
                }
                is RateControlMode.Bitrate -> if (mode.kbps !in VIDEO_BITRATE_RANGE) {
                    add(OptionsValidationIssue.BitrateOutOfRange(OptionsTarget.VIDEO, mode.kbps))
                }
            }
            videoCodec?.let {
                // An explicit CPU backend can only serve CPU-compiled codecs;
                // MediaCodec-only codecs (e.g. HEVC) would fail natively.
                val allowed = if (videoBackend == EncodeBackend.Cpu) {
                    cpuVideoCodecs(capabilities)
                } else {
                    selectableVideoCodecs(capabilities)
                }
                if (it !in allowed) {
                    add(OptionsValidationIssue.CodecNotCompiled(OptionsTarget.VIDEO, it))
                } else if (
                    formats.video.isNotEmpty() &&
                    it !in videoCodecsFor(formats.video)
                ) {
                    add(OptionsValidationIssue.CodecUnsupportedForTarget(OptionsTarget.VIDEO, it))
                }
            }
            videoAudioCodec?.let {
                if (it !in supportedAudioCodecs(capabilities) && it !in VIDEO_AUDIO_PASSTHROUGH) {
                    add(OptionsValidationIssue.CodecNotCompiled(OptionsTarget.AUDIO, it))
                } else if (
                    it !in VIDEO_AUDIO_PASSTHROUGH &&
                    formats.video.isNotEmpty() &&
                    it !in videoAudioCodecsFor(formats.video, capabilities)
                ) {
                    add(OptionsValidationIssue.CodecUnsupportedForTarget(OptionsTarget.AUDIO, it))
                }
            }
            if (
                videoAudioCodec in VIDEO_AUDIO_PASSTHROUGH &&
                (
                    videoAudioBitrateKbps != null ||
                        videoAudioSampleRate != null ||
                        videoAudioChannels != null
                    )
            ) {
                add(OptionsValidationIssue.AudioOverrideWithPassthrough(videoAudioCodec ?: ""))
            }
            videoAudioBitrateKbps?.let {
                // 0 kbps would mute the track; the slider never offers it either.
                if (it !in BITRATE_RANGE) {
                    add(OptionsValidationIssue.BitrateOutOfRange(OptionsTarget.VIDEO, it))
                }
            }
            videoAudioSampleRate?.let {
                if (it == 0u) add(OptionsValidationIssue.SampleRateInvalid(it))
            }
            videoAudioChannels?.let {
                if (it.toInt() !in CHANNEL_RANGE) add(OptionsValidationIssue.ChannelsInvalid(it))
            }
            if (videoBackend == EncodeBackend.MediaCodec && !mediaCodecAvailable(capabilities)) {
                add(OptionsValidationIssue.MediaCodecUnavailable(videoCodec))
            }
        }
    }

    /**
     * Whether MediaCodec can serve this build and codec. A missing native
     * MediaCodec backend or an uncompiled codec keeps the choice visible but
     * blocks the start; it is never rewritten to CPU.
     */
    fun mediaCodecAvailable(capabilities: FfiCompiledCapabilities): Boolean =
        MEDIACODEC_VIDEO_OUTPUT_SUPPORTED &&
            capabilities.mediacodecCompiled &&
            videoCodec != null &&
            MEDIACODEC_VIDEO_CODECS.any { it.equals(videoCodec, true) }

    companion object {
        /** Persists the draft across configuration changes (rotation). */
        val Saver: androidx.compose.runtime.saveable.Saver<OptionsDraft, Any> =
            androidx.compose.runtime.saveable.listSaver(
                save = { draft ->
                    listOf(
                        draft.imageQuality.toInt(),
                        draft.lossless,
                        draft.audioCodec,
                        draft.audioRateControl?.encode(),
                        draft.audioSampleRate?.toLong(),
                        draft.audioChannels?.toInt(),
                        draft.audioBitDepth?.name,
                        draft.audioTrackIndex?.toLong(),
                        draft.videoCodec,
                        draft.videoRateControl?.encode(),
                        draft.videoAudioCodec,
                        draft.videoAudioBitrateKbps?.toLong(),
                        draft.videoAudioSampleRate?.toLong(),
                        draft.videoAudioChannels?.toInt(),
                        draft.videoBackend.backendName,
                    )
                },
                restore = { values ->
                    OptionsDraft(
                        imageQuality = (values[0] as Int).toUByte(),
                        lossless = values[1] as Boolean,
                        audioCodec = values[2] as String?,
                        audioRateControl = decodeRate(values[3] as String?),
                        audioSampleRate = (values[4] as Long?)?.toUInt(),
                        audioChannels = (values[5] as Int?)?.toUShort(),
                        audioBitDepth = (values[6] as String?)?.let { name ->
                            AudioBitDepth.entries.firstOrNull { it.name == name }
                        },
                        audioTrackIndex = (values[7] as Long?)?.toUInt(),
                        videoCodec = values[8] as String?,
                        videoRateControl = decodeRate(values[9] as String?),
                        videoAudioCodec = values[10] as String?,
                        videoAudioBitrateKbps = (values[11] as Long?)?.toUInt(),
                        videoAudioSampleRate = (values[12] as Long?)?.toUInt(),
                        videoAudioChannels = (values[13] as Int?)?.toUShort(),
                        videoBackend = EncodeBackend.all.firstOrNull {
                            it.backendName == values[14]
                        } ?: EncodeBackend.Auto,
                    )
                },
            )

        private fun RateControlMode.encode(): String = when (this) {
            is RateControlMode.Quality -> "q:$value"
            is RateControlMode.Bitrate -> "b:$kbps"
        }

        private fun decodeRate(raw: String?): RateControlMode? = when {
            raw == null -> null
            raw.startsWith("q:") -> raw.removePrefix("q:").toUByteOrNull()
                ?.let { RateControlMode.Quality(it) }
            raw.startsWith("b:") -> raw.removePrefix("b:").toUIntOrNull()
                ?.let { RateControlMode.Bitrate(it) }
            else -> null
        }

        val QUALITY_RANGE: IntRange = 1..100
        val BITRATE_RANGE: UIntRange = 8u..512u

        // The FFI takes bits per second; the sheet shows kbps. 50 kbps..500 Mbps
        // mirrors `VideoBitrate`'s 50_000..=500_000_000 bps domain range.
        val VIDEO_BITRATE_RANGE: UIntRange = 50u..500_000u
        val CHANNEL_RANGE: IntRange = 1..8

        /**
         * Video codecs the MediaCodec encoder path supports. This is the
         * hardware encoder's contract, deliberately independent of the CPU
         * `videoEncodeCodecs` capability list (which on mobile profiles can be
         * just `mjpeg`).
         */
        val MEDIACODEC_VIDEO_CODECS: Set<String> = setOf("h264", "hevc", "av1")

        /**
         * fastconv-pipeline has no MediaCodec video container muxer yet, so the
         * backend cannot produce a video output. Flip this when that lands;
         * until then the choice is kept but explained, never rewritten to CPU.
         */
        const val MEDIACODEC_VIDEO_OUTPUT_SUPPORTED: Boolean = false

        /** `copy`/`none` are valid video-audio actions, not encoders. */
        val VIDEO_AUDIO_PASSTHROUGH: Set<String> = setOf("copy", "none")

        /**
         * Audio codecs the native encoders accept, derived from the compiled
         * output containers. Containers are not codecs: offering `wav`/`ogg`
         * directly would fail inside the FFI parser.
         */
        fun supportedAudioCodecs(capabilities: FfiCompiledCapabilities): List<String> =
            capabilities.audioOutputs
                .mapNotNull { CONTAINER_AUDIO_CODEC[it.lowercase()] }
                .distinct()

        /**
         * Codecs a standalone audio target can carry, intersected across every
         * pending target. Mirrors the native container/codec matrix; Auto is
         * always offered separately.
         */
        fun audioCodecsFor(
            targetFormats: Set<String>,
            capabilities: FfiCompiledCapabilities,
        ): List<String> {
            val supported = supportedAudioCodecs(capabilities).toSet()
            val allowed = targetFormats
                .mapNotNull { AUDIO_CONTAINER_CODECS[it.lowercase()] }
                .reduceOrNull { a, b -> a intersect b }
                ?: supported
            return (allowed intersect supported).sorted()
        }

        /**
         * Video-audio codecs the pending video containers can carry. Animation
         * containers map to an empty set (no audio track).
         */
        fun videoAudioCodecsFor(
            targetFormats: Set<String>,
            capabilities: FfiCompiledCapabilities,
        ): List<String> {
            val supported = supportedAudioCodecs(capabilities).toSet()
            val videoTargets = targetFormats
                .map { it.lowercase() }
                .filter { it in VIDEO_CONTAINER_AUDIO_CODECS || it in ANIMATION_CONTAINERS }
            if (videoTargets.isEmpty()) return supported.sorted()
            // Animation containers drop audio entirely.
            if (videoTargets.any { it in ANIMATION_CONTAINERS }) return emptyList()
            val allowed = videoTargets
                .mapNotNull { VIDEO_CONTAINER_AUDIO_CODECS[it] }
                .reduceOrNull { a, b -> a intersect b }
                ?: supported
            return (allowed intersect supported).sorted()
        }

        /**
         * True when [container] can carry [audioCodec] at all (independent of
         * which encoders this build compiles): a source audio track can be
         * copied even when its encoder is absent.
         */
        fun containerCarriesAudioCodec(container: String, audioCodec: String): Boolean =
            VIDEO_CONTAINER_AUDIO_CODECS[container.lowercase()]
                ?.contains(audioCodec.lowercase()) ?: true

        /** Codecs the CPU encoder path supports. */
        fun cpuVideoCodecs(capabilities: FfiCompiledCapabilities): List<String> =
            capabilities.videoEncodeCodecs

        /** Every codec the user may pick, whichever backend ends up serving it. */
        fun selectableVideoCodecs(capabilities: FfiCompiledCapabilities): List<String> {
            val hardware = if (
                capabilities.mediacodecCompiled && MEDIACODEC_VIDEO_OUTPUT_SUPPORTED
            ) {
                MEDIACODEC_VIDEO_CODECS
            } else {
                emptySet()
            }
            return (capabilities.videoEncodeCodecs + hardware).distinct()
        }

        /** Video codecs the pending video containers can carry, intersected. */
        fun videoCodecsFor(targetFormats: Set<String>): Set<String> =
            targetFormats
                .mapNotNull { VIDEO_CONTAINER_CODECS[it.lowercase()] }
                .reduceOrNull { a, b -> a intersect b }
                ?: VIDEO_CONTAINER_CODECS.values.flatten().toSet()

        /**
         * Compiled-in CPU video codecs that [format] can actually carry.
         * The intersection is strict in both directions: `mjpeg` is compiled
         * on the slim build but `mp4` cannot carry it, while `h264` is a
         * valid MP4 codec in the abstract but is not compiled there. A null
         * or unknown [format] falls back to every compiled codec.
         */
        fun compiledVideoCodecsFor(
            format: String?,
            capabilities: FfiCompiledCapabilities,
        ): List<String> {
            val allowed = format?.let { VIDEO_CONTAINER_CODECS[it.lowercase()] }
                ?: return capabilities.videoEncodeCodecs
            return capabilities.videoEncodeCodecs.filter { it.lowercase() in allowed }
        }

        /** First compiled codec [format] can carry, or null for a dead end. */
        fun firstCompatibleVideoCodec(
            format: String?,
            capabilities: FfiCompiledCapabilities,
        ): String? = compiledVideoCodecsFor(format, capabilities).firstOrNull()

        /** True when [format] is an animated image container, not a video. */
        fun isAnimationContainer(
            format: String?,
            capabilities: FfiCompiledCapabilities,
        ): Boolean {
            val current = format ?: return false
            return capabilities.animatedOutputs.any { it.equals(current, true) } &&
                capabilities.videoContainers.none { it.equals(current, true) }
        }

        /**
         * Stack-selectable outputs: video containers with at least one
         * compatible compiled encoder (a container with zero would be a
         * dead-end trap), followed by every compiled animation output.
         */
        fun stackSelectableContainers(capabilities: FfiCompiledCapabilities): List<String> {
            val video = capabilities.videoContainers.filter {
                compiledVideoCodecsFor(it, capabilities).isNotEmpty()
            }
            return (video + capabilities.animatedOutputs).distinct()
        }

        /**
         * First Stack output that can start with zero codec/format findings:
         * `mp4`+`h264` when compiled, then the other video containers in a
         * fixed preference order (`mov`+`mjpeg` on the slim build), then the
         * animation outputs, preferring `gif`.
         */
        fun stackDefaultFormat(capabilities: FfiCompiledCapabilities): String? {
            val selectable = stackSelectableContainers(capabilities)
            if (selectable.isEmpty()) return null
            val preference = listOf("mp4", "mov", "mkv", "avi", "m4v", "ts", "webm", "gif")
            return preference.firstOrNull { wanted ->
                selectable.any { it.equals(wanted, true) }
            } ?: selectable.first()
        }

        /** Codec paired with [stackDefaultFormat]; null for animation. */
        fun stackDefaultCodec(
            format: String?,
            capabilities: FfiCompiledCapabilities,
        ): String? {
            if (format == null || isAnimationContainer(format, capabilities)) return null
            val compiled = compiledVideoCodecsFor(format, capabilities)
            return compiled.firstOrNull { it.equals("h264", true) } ?: compiled.firstOrNull()
        }

        /** Native standalone audio container -> carried codecs. */
        private val AUDIO_CONTAINER_CODECS: Map<String, Set<String>> = mapOf(
            "wav" to setOf("pcm"),
            "aiff" to setOf("pcm"),
            "aif" to setOf("pcm"),
            "flac" to setOf("flac"),
            "opus" to setOf("opus"),
            "ogg" to setOf("vorbis", "opus", "flac"),
            "mp3" to setOf("mp3"),
            "aac" to setOf("aac"),
            "m4a" to setOf("aac"),
            "alac" to emptySet(),
        )

        /** Native video container -> carried audio codecs. */
        private val VIDEO_CONTAINER_AUDIO_CODECS: Map<String, Set<String>> = mapOf(
            "mp4" to setOf("aac", "opus", "mp3", "flac"),
            "m4v" to setOf("aac", "opus", "mp3", "flac"),
            "mov" to setOf("aac", "opus", "mp3", "flac", "pcm"),
            "mkv" to setOf("aac", "opus", "mp3", "vorbis", "flac", "pcm"),
            "webm" to setOf("opus", "vorbis"),
            "avi" to setOf("aac", "opus", "mp3", "pcm"),
            "ts" to setOf("aac", "opus", "mp3"),
        )

        /** Native video container -> carried video codecs. */
        private val VIDEO_CONTAINER_CODECS: Map<String, Set<String>> = mapOf(
            "mp4" to setOf("h264", "hevc", "av1", "vp9"),
            "m4v" to setOf("h264", "hevc", "av1", "vp9"),
            "mov" to setOf("h264", "hevc", "av1", "vp9", "mjpeg"),
            "mkv" to setOf("h264", "hevc", "av1", "vp9", "mjpeg"),
            "avi" to setOf("h264", "hevc", "av1", "vp9", "mjpeg"),
            "webm" to setOf("vp9", "av1"),
            "ts" to setOf("h264", "hevc", "av1"),
            "gif" to setOf("gif"),
            "webp" to setOf("webp"),
            "apng" to setOf("apng"),
            "jxl" to setOf("jxl"),
            "avif" to setOf("avif"),
            "heic" to setOf("heic"),
            "heif" to setOf("heic"),
        )

        /** Image targets that reject `lossless = true`. */
        val IMAGE_LOSSLESS_UNSUPPORTED: Set<String> =
            setOf("jpg", "jpeg", "avif", "heic", "heif", "gif")

        /** Animation containers carry no audio track. */
        private val ANIMATION_CONTAINERS: Set<String> =
            setOf("gif", "webp", "apng", "jxl", "avif", "heic", "heif")

        private val CONTAINER_AUDIO_CODEC: Map<String, String> = mapOf(
            "wav" to "pcm",
            "aiff" to "pcm",
            "flac" to "flac",
            "opus" to "opus",
            "ogg" to "vorbis",
            "mp3" to "mp3",
            "aac" to "aac",
            "m4a" to "aac",
        )
    }
}
