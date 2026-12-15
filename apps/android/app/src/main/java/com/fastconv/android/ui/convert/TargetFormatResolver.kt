package com.fastconv.android.ui.convert

import uniffi.fastconv_ffi.FfiCompiledCapabilities

/** Codec family of one selectable target. */
enum class FormatFamily {
    IMAGE,
    AUDIO,
    VIDEO,
    /** Animated image target (GIF/WebP/APNG/JXL/AVIF/HEIC). */
    ANIMATION,
}

/** One target format offered by the compiled build. */
data class TargetFormatOption(
    val id: String,
    val label: String,
    val family: FormatFamily,
    /** True when a video source is demuxed and only its audio track kept. */
    val extractsAudioFromVideo: Boolean = false,
    /** True when a video source is decoded to frames for an animated image. */
    val isAnimation: Boolean = false,
)

/** Grouped capability highlight for the empty state. */
data class FormatHighlight(
    val family: FormatFamily,
    val formats: List<String>,
)

/**
 * Single source of truth for target formats.
 *
 * Every list is derived strictly from [FfiCompiledCapabilities]; the UI never
 * hard-codes a codec that the native build does not contain.
 */
object TargetFormatResolver {

    /** Normalizes aliases (`jpg`/`jpeg`, `wave`/`wav`) and casing. */
    fun canonicalFormat(format: String): String = format
        .trim()
        .lowercase()
        .removePrefix(".")
        .let {
            when (it) {
                "jpg" -> "jpeg"
                "wave" -> "wav"
                else -> it
            }
        }

    /**
     * Codec label from the probe/FFI (`"H.264"`, `"HEVC"`) as a container-table
     * id (`"h264"`, `"hevc"`): lowercasing alone leaves `"h.264"`.
     */
    fun canonicalCodecName(codec: String): String = when (val name = codec.trim().lowercase()) {
        "h.264", "h264", "avc" -> "h264"
        "h.265", "h265", "hevc" -> "hevc"
        else -> name
    }

    /** Short label used on chips and sheets, with the shared brand casing. */
    fun conciseLabel(format: String): String =
        com.fastconv.android.formatDisplayName(canonicalFormat(format))

    fun optionsFor(
        kind: MediaKind?,
        capabilities: FfiCompiledCapabilities,
    ): List<TargetFormatOption> = when (kind) {
        MediaKind.IMAGE -> capabilities.imageOutputs.map { imageOption(it) }
        MediaKind.AUDIO -> capabilities.audioOutputs.map { audioOption(it) }
        MediaKind.VIDEO -> {
            // A container offered by both lists must stay a video target: a
            // duplicate audio-extraction entry would make isAudioExtraction
            // ambiguous for the same id (and show the format twice).
            val videoOptions = capabilities.videoContainers.map { videoOption(it) }
            val videoFormats = videoOptions.map { it.id }.toSet()
            val audioOptions = capabilities.audioOutputs
                .map { audioOption(it, extractsAudioFromVideo = true) }
                .filterNot { it.id in videoFormats }
            val audioFormats = audioOptions.map { it.id }.toSet()
            // Animated JXL/AVIF/HEIC/APNG/GIF/WebP are opt-in video outputs for
            // turning a clip into an animation; a container of the same id
            // already covers the format.
            val animationOptions = capabilities.animatedOutputs
                .map { animationOption(it) }
                .filterNot { it.id in videoFormats || it.id in audioFormats }
                .distinctBy { it.id }
            videoOptions + audioOptions + animationOptions
        }
        null -> emptyList()
    }

    /** Union offered by the dock's global target sheet. */
    fun globalOptions(capabilities: FfiCompiledCapabilities): List<TargetFormatOption> {
        val all = capabilities.imageOutputs.map { imageOption(it) } +
            capabilities.videoContainers.map { videoOption(it) } +
            capabilities.audioOutputs.map { audioOption(it) } +
            capabilities.animatedOutputs.map { animationOption(it) }
        return all.distinctBy { it.id }
    }

    /**
     * Smart default that avoids a no-op same-format target: when the build
     * offers another format of the source's family the default is the first
     * such format (`png` -> `jpeg`, `wav` -> `flac`/`mp3`/`opus`, `mp4` ->
     * `mov`/`mkv`). A video source codec narrows containers to ones that can
     * carry it (`h264` never defaults to `webm`). Video never defaults to
     * audio extraction, and a lone same-format option is still returned so
     * FX-only conversions remain possible.
     */
    fun defaultTargetFor(
        kind: MediaKind?,
        sourceFormat: String?,
        displayName: String,
        capabilities: FfiCompiledCapabilities,
        sourceVideoCodec: String? = null,
        sourceAudioCodec: String? = null,
    ): String? {
        val options = optionsFor(kind, capabilities)
        if (options.isEmpty()) return null
        // A video source defaults to a real video container: audio extraction
        // and animation targets are opt-in. Only when neither a container nor
        // an audio extraction exists may the first animation become default.
        val defaults = if (kind == MediaKind.VIDEO) {
            options.filter { it.family == FormatFamily.VIDEO }.ifEmpty {
                options.filter { it.isAnimation }
                    .takeIf { options.none { option -> option.extractsAudioFromVideo } }
                    .orEmpty()
            }
        } else {
            options
        }
        if (defaults.isEmpty()) return null
        // Probe formats are codec names ("Vorbis"), not container ids ("ogg"):
        // try the file extension as a second candidate before falling back.
        val candidates = buildList {
            sourceFormat?.takeIf { it.isNotBlank() }?.let(::add)
            val extension = displayName.substringAfterLast('.', "")
            if (extension.isNotBlank()) add(extension)
        }.map(::canonicalFormat)
        // The source's own format/codec labels, canonicalized, that a target
        // must differ from to be a real conversion.
        val sourceAliases = candidates.toSet() + listOfNotNull(
            sourceVideoCodec?.let(::canonicalFormat),
            sourceAudioCodec?.let(::canonicalFormat),
        )
        val different = defaults.filter { canonicalFormat(it.id) !in sourceAliases }
        val preferred = when {
            kind == MediaKind.VIDEO && (sourceVideoCodec != null || sourceAudioCodec != null) -> {
                val video = sourceVideoCodec?.let(::canonicalCodecName)
                val audio = sourceAudioCodec?.lowercase()
                val compatible = different.filter { option ->
                    val carriesVideo = video == null ||
                        video in com.fastconv.android.ui.sheets.OptionsDraft
                            .videoCodecsFor(setOf(option.id))
                    val carriesAudio = audio == null ||
                        com.fastconv.android.ui.sheets.OptionsDraft
                            .containerCarriesAudioCodec(option.id, audio)
                    carriesVideo && carriesAudio
                }
                // No other container carries both tracks: keep the source
                // container instead of silently dropping one of them.
                compatible.ifEmpty {
                    defaults.filter { canonicalFormat(it.id) in sourceAliases }
                }.ifEmpty { different }
            }
            else -> different
        }
        if (preferred.isNotEmpty()) {
            // MP4 inputs frequently carry ISO BMFF edit-list preroll (e.g. AAC)
            // that Matroska cannot represent; prefer MOV over MKV when available.
            if (kind == MediaKind.VIDEO && "mp4" in sourceAliases) {
                preferred.firstOrNull { canonicalFormat(it.id) == "mov" }?.let { return it.id }
            }
            return preferred.first().id
        }
        // Only same-format options exist: keep the historic match behaviour.
        val match = candidates.firstNotNullOfOrNull { candidate ->
            defaults.firstOrNull { canonicalFormat(it.id) == candidate }
        }
        return (match ?: defaults.first()).id
    }

    /** Family of an explicit format in this build, or null when unknown. */
    fun familyOf(format: String?, capabilities: FfiCompiledCapabilities): FormatFamily? {
        val canonical = format?.let(::canonicalFormat) ?: return null
        return when {
            capabilities.imageOutputs.any { canonicalFormat(it) == canonical } -> FormatFamily.IMAGE
            capabilities.videoContainers.any { canonicalFormat(it) == canonical } -> FormatFamily.VIDEO
            capabilities.audioOutputs.any { canonicalFormat(it) == canonical } -> FormatFamily.AUDIO
            capabilities.animatedOutputs.any { canonicalFormat(it) == canonical } ->
                FormatFamily.ANIMATION
            else -> null
        }
    }

    /** True when converting this source to [format] would drop the video. */
    fun isAudioExtraction(
        kind: MediaKind?,
        format: String?,
        capabilities: FfiCompiledCapabilities,
    ): Boolean {
        if (kind != MediaKind.VIDEO || format == null) return false
        val canonical = canonicalFormat(format)
        val isAudio = capabilities.audioOutputs.any { canonicalFormat(it) == canonical }
        val isVideo = capabilities.videoContainers.any { canonicalFormat(it) == canonical }
        return isAudio && !isVideo
    }

    /**
     * Whether the warm warning banner must be visible. Passing the pending
     * selection covers the sheet before it is applied; passing null evaluates
     * the already queued targets. A non-audio format clears the warning.
     */
    fun shouldWarnAudioExtraction(
        jobs: List<ConvertJob>,
        pendingFormat: String?,
        capabilities: FfiCompiledCapabilities,
    ): Boolean {
        if (pendingFormat != null) {
            return jobs.any { job ->
                job.kind == MediaKind.VIDEO &&
                    isAudioExtraction(job.kind, pendingFormat, capabilities)
            }
        }
        return jobs.any { job ->
            isAudioExtraction(job.kind, job.targetFormat, capabilities)
        }
    }

    /** Capability highlights for the empty state, grouped and bounded. */
    fun highlights(
        capabilities: FfiCompiledCapabilities,
        limitPerFamily: Int? = 4,
        includeAnimation: Boolean = false,
    ): List<FormatHighlight> {
        fun bounded(formats: List<String>): List<String> =
            formats.take(limitPerFamily ?: formats.size).map(::conciseLabel)
        return buildList {
            capabilities.imageOutputs.takeIf { it.isNotEmpty() }?.let {
                add(FormatHighlight(FormatFamily.IMAGE, bounded(it)))
            }
            if (includeAnimation) {
                capabilities.animatedOutputs.takeIf { it.isNotEmpty() }?.let {
                    add(FormatHighlight(FormatFamily.ANIMATION, bounded(it)))
                }
            }
            capabilities.videoContainers.takeIf { it.isNotEmpty() }?.let {
                add(FormatHighlight(FormatFamily.VIDEO, bounded(it)))
            }
            capabilities.audioOutputs.takeIf { it.isNotEmpty() }?.let {
                add(FormatHighlight(FormatFamily.AUDIO, bounded(it)))
            }
        }
    }

    private fun imageOption(format: String) = TargetFormatOption(
        id = canonicalFormat(format),
        label = conciseLabel(format),
        family = FormatFamily.IMAGE,
    )

    private fun videoOption(format: String) = TargetFormatOption(
        id = canonicalFormat(format),
        label = conciseLabel(format),
        family = FormatFamily.VIDEO,
    )

    private fun animationOption(format: String) = TargetFormatOption(
        id = canonicalFormat(format),
        label = conciseLabel(format),
        family = FormatFamily.ANIMATION,
        isAnimation = true,
    )

    private fun audioOption(
        format: String,
        extractsAudioFromVideo: Boolean = false,
    ) = TargetFormatOption(
        id = canonicalFormat(format),
        label = conciseLabel(format),
        family = FormatFamily.AUDIO,
        extractsAudioFromVideo = extractsAudioFromVideo,
    )
}
