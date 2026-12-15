package com.fastconv.android.ui.convert

import com.fastconv.android.AudioBitDepth
import com.fastconv.android.AudioOptions
import com.fastconv.android.ChromaSubsampling
import com.fastconv.android.CompressionLevel
import com.fastconv.android.TiffCompression
import com.fastconv.android.data.DraftFieldCodec
import com.fastconv.android.data.decodeFxDraft
import com.fastconv.android.data.encodeFxDraft
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.FxDraft
import com.fastconv.android.ui.sheets.OptionsDraft
import com.fastconv.android.ui.sheets.RateControlMode

/**
 * User-tunable encoder settings for the next batch.
 *
 * Quality and bitrate stay mutually exclusive per track: the UI sets at most
 * one, and the native encoder rejects both together. [fx] is the shared FX
 * draft, so the badge and the request mapping come from the same source as the
 * Frames and Stack workspaces.
 */
data class ConvertOptions(
    val imageQuality: UByte? = 82.toUByte(),
    val lossless: Boolean = false,
    // Per-format image encoder extras; null means "encoder default".
    val imageCompressionLevel: CompressionLevel? = null,
    val tiffCompression: TiffCompression? = null,
    val imageChroma: ChromaSubsampling? = null,
    // Null means "let the encoder pick", matching OptionsDraft's null default
    // so a Reset+Apply never fabricates a non-default badge.
    val audioQuality: UByte? = null,
    // Quality and bitrate are mutually exclusive at the native boundary: the
    // UI sets at most one, and quality is the default mode.
    val audioBitrateKbps: UInt? = null,
    // Null = Auto (keep the source rate), matching OptionsDraft's default.
    val audioSampleRate: UInt? = null,
    val audioCodec: String? = null,
    val audioChannels: UShort? = null,
    val audioBitDepth: AudioBitDepth? = null,
    val audioTrackIndex: UInt? = null,
    val videoQuality: UByte? = null,
    val videoBitrateKbps: UInt? = null,
    val videoBackend: String = "auto",
    val videoHwDecode: String = "auto",
    val videoCodec: String? = null,
    val videoAudioCodec: String? = null,
    val videoAudioBitrateKbps: UInt? = null,
    val videoAudioSampleRate: UInt? = null,
    val videoAudioChannels: UShort? = null,
    val fx: FxDraft = FxDraft(),
) {
    /** Audio settings forwarded to the FFI, or null when nothing was chosen. */
    val audioOptions: AudioOptions?
        get() {
            if (
                audioBitrateKbps == null &&
                audioSampleRate == null &&
                audioChannels == null &&
                audioBitDepth == null &&
                audioTrackIndex == null
            ) {
                return null
            }
            return AudioOptions(
                sampleRate = audioSampleRate,
                channels = audioChannels,
                bitDepth = audioBitDepth,
                bitrateKbps = audioBitrateKbps,
                trackIndex = audioTrackIndex,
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
            videoHwDecode != "auto" ||
            videoCodec != null ||
            // Filters and audio overrides only exist on the transcode request;
            // a remux would silently drop them.
            fx.activeCount > 0 ||
            videoAudioCodec != null ||
            videoAudioBitrateKbps != null ||
            videoAudioSampleRate != null ||
            videoAudioChannels != null

    /** Number of non-default encoder choices, rendered as the pill badge. */
    val encodingBadgeCount: Int
        get() {
            val defaults = ConvertOptions()
            var count = 0
            if (imageQuality != defaults.imageQuality) count += 1
            if (lossless != defaults.lossless) count += 1
            if (imageCompressionLevel != defaults.imageCompressionLevel) count += 1
            if (tiffCompression != defaults.tiffCompression) count += 1
            if (imageChroma != defaults.imageChroma) count += 1
            if (audioQuality != defaults.audioQuality) count += 1
            if (audioBitrateKbps != defaults.audioBitrateKbps) count += 1
            if (audioSampleRate != defaults.audioSampleRate) count += 1
            if (audioCodec != defaults.audioCodec) count += 1
            if (audioChannels != defaults.audioChannels) count += 1
            if (audioBitDepth != defaults.audioBitDepth) count += 1
            if (audioTrackIndex != defaults.audioTrackIndex) count += 1
            if (videoQuality != defaults.videoQuality) count += 1
            if (videoBitrateKbps != defaults.videoBitrateKbps) count += 1
            if (videoBackend != defaults.videoBackend) count += 1
            if (videoHwDecode != defaults.videoHwDecode) count += 1
            if (videoCodec != defaults.videoCodec) count += 1
            if (videoAudioCodec != defaults.videoAudioCodec) count += 1
            if (videoAudioBitrateKbps != defaults.videoAudioBitrateKbps) count += 1
            if (videoAudioSampleRate != defaults.videoAudioSampleRate) count += 1
            if (videoAudioChannels != defaults.videoAudioChannels) count += 1
            return count
        }

    val fxBadgeCount: Int get() = fx.activeCount
}

/** Opaque draft encoding so Convert options survive process death. */
fun ConvertOptions.encodeForDraft(): String = DraftFieldCodec.encode(
    listOf(
        imageQuality?.toString(),
        lossless.toString(),
        audioQuality?.toString(),
        audioBitrateKbps?.toString(),
        audioSampleRate?.toString(),
        audioCodec,
        audioChannels?.toString(),
        audioBitDepth?.name,
        audioTrackIndex?.toString(),
        videoQuality?.toString(),
        videoBitrateKbps?.toString(),
        videoBackend,
        videoHwDecode,
        videoCodec,
        videoAudioCodec,
        videoAudioBitrateKbps?.toString(),
        videoAudioSampleRate?.toString(),
        videoAudioChannels?.toString(),
        fx.encodeFxDraft(),
        // Appended after the FX field so older drafts keep their indices.
        imageCompressionLevel?.name,
        tiffCompression?.name,
        imageChroma?.name,
    ),
)

/** Inverse of [encodeForDraft]; malformed payloads fall back per field. */
fun decodeConvertOptions(raw: String?): ConvertOptions {
    val fields = DraftFieldCodec.decode(raw)
    if (fields.size < 19) return ConvertOptions()
    fun ubyte(index: Int): UByte? =
        fields[index]?.toIntOrNull()?.coerceIn(0, 255)?.toUByte()
    fun uint(index: Int): UInt? = fields[index]?.toUIntOrNull()
    fun ushort(index: Int): UShort? = fields[index]?.toUShortOrNull()
    return ConvertOptions(
        imageQuality = ubyte(0),
        lossless = fields[1]?.toBoolean() ?: false,
        audioQuality = ubyte(2),
        audioBitrateKbps = uint(3),
        audioSampleRate = uint(4),
        audioCodec = fields[5],
        audioChannels = ushort(6),
        audioBitDepth = fields[7]?.let { name ->
            AudioBitDepth.entries.firstOrNull { it.name == name }
        },
        audioTrackIndex = uint(8),
        videoQuality = ubyte(9),
        videoBitrateKbps = uint(10),
        videoBackend = fields[11] ?: "auto",
        videoHwDecode = fields[12] ?: "auto",
        videoCodec = fields[13],
        videoAudioCodec = fields[14],
        videoAudioBitrateKbps = uint(15),
        videoAudioSampleRate = uint(16),
        videoAudioChannels = ushort(17),
        fx = fields[18].decodeFxDraft(),
        // Tolerant of drafts written before the image extras existed.
        imageCompressionLevel = fields.getOrNull(19)?.let { name ->
            CompressionLevel.entries.firstOrNull { it.name == name }
        },
        tiffCompression = fields.getOrNull(20)?.let { name ->
            TiffCompression.entries.firstOrNull { it.name == name }
        },
        imageChroma = fields.getOrNull(21)?.let { name ->
            ChromaSubsampling.entries.firstOrNull { it.name == name }
        },
    )
}

/** Projects the batch options onto the shared options sheet. */
fun ConvertOptions.toOptionsDraft(): OptionsDraft = OptionsDraft(
    imageQuality = imageQuality ?: 82u,
    lossless = lossless,
    imageCompressionLevel = imageCompressionLevel,
    tiffCompression = tiffCompression,
    imageChroma = imageChroma,
    audioCodec = audioCodec,
    // Null stays null: a no-op Apply must not invent rate control.
    audioRateControl = audioBitrateKbps
        ?.let { RateControlMode.Bitrate(it) }
        ?: audioQuality?.let { RateControlMode.Quality(it) },
    audioSampleRate = audioSampleRate,
    audioChannels = audioChannels,
    audioBitDepth = audioBitDepth,
    audioTrackIndex = audioTrackIndex,
    videoCodec = videoCodec,
    // Null stays null so a no-op Apply keeps a stream copy instead of
    // fabricating `quality = 80` and flipping the job into a transcode.
    videoRateControl = videoBitrateKbps
        ?.let { RateControlMode.Bitrate(it) }
        ?: videoQuality?.let { RateControlMode.Quality(it) },
    videoAudioCodec = videoAudioCodec,
    videoAudioBitrateKbps = videoAudioBitrateKbps,
    videoAudioSampleRate = videoAudioSampleRate,
    videoAudioChannels = videoAudioChannels,
    videoBackend = when {
        videoBackend.equals(EncodeBackend.MediaCodec.backendName, ignoreCase = true) ->
            EncodeBackend.MediaCodec
        // "auto" must survive a no-op Apply: the sheet never upgrades it to a
        // concrete backend behind the user's back.
        videoBackend.equals(EncodeBackend.Auto.backendName, ignoreCase = true) ->
            EncodeBackend.Auto
        else -> EncodeBackend.Cpu
    },
)

/** Applies an edited sheet draft back onto the batch options. */
fun OptionsDraft.toConvertOptions(base: ConvertOptions): ConvertOptions = base.copy(
    imageQuality = imageQuality,
    lossless = lossless,
    imageCompressionLevel = imageCompressionLevel,
    tiffCompression = tiffCompression,
    imageChroma = imageChroma,
    audioCodec = audioCodec,
    audioQuality = (audioRateControl as? RateControlMode.Quality)?.value,
    audioBitrateKbps = (audioRateControl as? RateControlMode.Bitrate)?.kbps,
    audioSampleRate = audioSampleRate,
    audioChannels = audioChannels,
    audioBitDepth = audioBitDepth,
    audioTrackIndex = audioTrackIndex,
    videoCodec = videoCodec,
    videoQuality = (videoRateControl as? RateControlMode.Quality)?.value,
    videoBitrateKbps = (videoRateControl as? RateControlMode.Bitrate)?.kbps,
    videoAudioCodec = videoAudioCodec,
    videoAudioBitrateKbps = videoAudioBitrateKbps,
    videoAudioSampleRate = videoAudioSampleRate,
    videoAudioChannels = videoAudioChannels,
    videoBackend = videoBackend.backendName,
)
