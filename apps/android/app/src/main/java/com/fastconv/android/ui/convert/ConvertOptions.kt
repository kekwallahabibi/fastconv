package com.fastconv.android.ui.convert

import com.fastconv.android.AudioOptions

/** Basic post-processing flags offered by the FX sheet. */
enum class ConvertFx {
    SHARPEN,
    DENOISE,
    NORMALIZE_AUDIO,
}

/**
 * User-tunable encoder settings for the next batch.
 *
 * Only fields the native [com.fastconv.android.ConversionRequest] surface
 * actually supports are forwarded; FX flags are kept as UI state so a future
 * pipeline option can consume them without changing the screen contract.
 */
data class ConvertOptions(
    val imageQuality: UByte? = 82.toUByte(),
    val lossless: Boolean = false,
    val audioQuality: UByte? = 80.toUByte(),
    // Quality and bitrate are mutually exclusive at the native boundary: the
    // UI sets at most one, and quality is the default mode.
    val audioBitrateKbps: UInt? = null,
    val audioSampleRate: UInt? = 48_000u,
    val videoQuality: UByte? = null,
    val videoBitrateKbps: UInt? = null,
    val videoBackend: String = "auto",
    val videoHwDecode: String = "auto",
    val fx: Set<ConvertFx> = emptySet(),
) {
    /** Audio settings forwarded to the FFI, or null when nothing was chosen. */
    val audioOptions: AudioOptions?
        get() {
            if (audioBitrateKbps == null && audioSampleRate == null) return null
            return AudioOptions(
                sampleRate = audioSampleRate,
                bitrateKbps = audioBitrateKbps,
            )
        }

    /**
     * True when at least one video setting departs from the remux defaults,
     * i.e. the user asked for a real video re-encode.
     */
    val wantsVideoTranscode: Boolean
        get() = videoQuality != null ||
            videoBitrateKbps != null ||
            videoBackend != "auto" ||
            videoHwDecode != "auto"

    /** Number of non-default encoder choices, rendered as the pill badge. */
    val encodingBadgeCount: Int
        get() {
            val defaults = ConvertOptions()
            var count = 0
            if (imageQuality != defaults.imageQuality) count += 1
            if (lossless != defaults.lossless) count += 1
            if (audioQuality != defaults.audioQuality) count += 1
            if (audioBitrateKbps != defaults.audioBitrateKbps) count += 1
            if (audioSampleRate != defaults.audioSampleRate) count += 1
            if (videoQuality != defaults.videoQuality) count += 1
            if (videoBitrateKbps != defaults.videoBitrateKbps) count += 1
            if (videoBackend != defaults.videoBackend) count += 1
            if (videoHwDecode != defaults.videoHwDecode) count += 1
            return count
        }

    val fxBadgeCount: Int get() = fx.size
}
