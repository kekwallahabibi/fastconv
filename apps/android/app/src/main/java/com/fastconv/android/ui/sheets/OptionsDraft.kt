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
    val audioRateControl: RateControlMode = RateControlMode.Quality(80u),
    val audioSampleRate: UInt? = 48_000u,
    val audioChannels: UShort? = null,
    val audioBitDepth: AudioBitDepth? = null,
    val audioTrackIndex: UInt? = null,
    // Video
    val videoCodec: String? = null,
    val videoRateControl: RateControlMode = RateControlMode.Quality(80u),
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
    ): List<OptionsValidationIssue> = buildList {
        if (OptionsTarget.IMAGE in targets) {
            if (imageQuality.toInt() !in QUALITY_RANGE) {
                add(OptionsValidationIssue.QualityOutOfRange(OptionsTarget.IMAGE, imageQuality.toInt()))
            }
        }
        if (OptionsTarget.AUDIO in targets) {
            when (val mode = audioRateControl) {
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
                if (capabilities.audioOutputs.none { output -> output.equals(it, true) }) {
                    add(OptionsValidationIssue.CodecNotCompiled(OptionsTarget.AUDIO, it))
                }
            }
        }
        if (OptionsTarget.VIDEO in targets) {
            when (val mode = videoRateControl) {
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
                if (capabilities.videoEncodeCodecs.none { codec -> codec.equals(it, true) }) {
                    add(OptionsValidationIssue.CodecNotCompiled(OptionsTarget.VIDEO, it))
                }
            }
            videoAudioCodec?.let {
                if (capabilities.audioOutputs.none { output -> output.equals(it, true) }) {
                    add(OptionsValidationIssue.CodecNotCompiled(OptionsTarget.AUDIO, it))
                }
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
        capabilities.mediacodecCompiled &&
            (
                videoCodec == null ||
                    capabilities.videoEncodeCodecs.any { it.equals(videoCodec, true) }
                )

    companion object {
        val QUALITY_RANGE: IntRange = 1..100
        val BITRATE_RANGE: UIntRange = 8u..512u
        val VIDEO_BITRATE_RANGE: UIntRange = 1u..100_000u
        val CHANNEL_RANGE: IntRange = 1..8
    }
}
