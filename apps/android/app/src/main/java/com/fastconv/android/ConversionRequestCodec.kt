package com.fastconv.android

/**
 * Pure extras codec for [ConversionRequest]: encodes to and decodes from a
 * `Map<String, String?>` so every variant round-trips on the plain JVM.
 * [ConversionRequestIntentCodec] only moves these values in and out of an
 * Android [android.content.Intent].
 *
 * Source URIs are joined with a newline: a URI never contains a raw line break.
 * Display names are transported too (escaped) because native target inference
 * needs the target extension when no explicit format is supplied. Filter and
 * video-option records use a `*_ACTIVE` marker so a present-but-empty record
 * stays distinguishable from an absent one.
 */
internal object ConversionRequestCodec {
    private const val OPERATION = "com.fastconv.android.OPERATION"
    private const val SOURCES = "com.fastconv.android.SOURCES"
    private const val SOURCE_NAMES = "com.fastconv.android.SOURCE_NAMES"
    private const val SOURCE_SIZES = "com.fastconv.android.SOURCE_SIZES"
    private const val TARGET = "com.fastconv.android.TARGET"
    private const val TARGET_NAME = "com.fastconv.android.TARGET_NAME"
    private const val TARGET_SIZE = "com.fastconv.android.TARGET_SIZE"
    private const val FORMAT = "com.fastconv.android.FORMAT"
    private const val QUALITY = "com.fastconv.android.QUALITY"
    private const val LOSSLESS = "com.fastconv.android.LOSSLESS"
    private const val IMAGE_COMPRESSION_LEVEL = "com.fastconv.android.IMAGE_COMPRESSION_LEVEL"
    private const val IMAGE_TIFF_COMPRESSION = "com.fastconv.android.IMAGE_TIFF_COMPRESSION"
    private const val IMAGE_CHROMA = "com.fastconv.android.IMAGE_CHROMA"
    private const val CODEC = "com.fastconv.android.CODEC"
    private const val AUDIO_OPTIONS = "com.fastconv.android.AUDIO_OPTIONS"
    private const val SAMPLE_RATE = "com.fastconv.android.SAMPLE_RATE"
    private const val CHANNELS = "com.fastconv.android.CHANNELS"
    private const val BIT_DEPTH = "com.fastconv.android.BIT_DEPTH"
    private const val BITRATE_KBPS = "com.fastconv.android.BITRATE_KBPS"
    private const val TRACK_INDEX = "com.fastconv.android.TRACK_INDEX"
    private const val VCODEC = "com.fastconv.android.VCODEC"
    private const val ACODEC = "com.fastconv.android.ACODEC"
    private const val VBITRATE = "com.fastconv.android.VBITRATE"
    private const val BACKEND = "com.fastconv.android.BACKEND"
    private const val HWDECODE = "com.fastconv.android.HWDECODE"
    private const val EVERY = "com.fastconv.android.EVERY"
    private const val FPS = "com.fastconv.android.FPS"
    private const val START = "com.fastconv.android.START"
    private const val END = "com.fastconv.android.END"
    private const val LOOP_COUNT = "com.fastconv.android.LOOP_COUNT"

    // Spatial filter
    private const val SPATIAL_ACTIVE = "com.fastconv.android.SPATIAL_ACTIVE"
    private const val SPATIAL_SCALE_ACTIVE = "com.fastconv.android.SPATIAL_SCALE_ACTIVE"
    private const val SPATIAL_SCALE_WIDTH = "com.fastconv.android.SPATIAL_SCALE_WIDTH"
    private const val SPATIAL_SCALE_HEIGHT = "com.fastconv.android.SPATIAL_SCALE_HEIGHT"
    private const val SPATIAL_SCALE_FIT = "com.fastconv.android.SPATIAL_SCALE_FIT"
    private const val SPATIAL_CROP_WIDTH = "com.fastconv.android.SPATIAL_CROP_WIDTH"
    private const val SPATIAL_CROP_HEIGHT = "com.fastconv.android.SPATIAL_CROP_HEIGHT"
    private const val SPATIAL_CROP_X = "com.fastconv.android.SPATIAL_CROP_X"
    private const val SPATIAL_CROP_Y = "com.fastconv.android.SPATIAL_CROP_Y"
    private const val SPATIAL_PAD_WIDTH = "com.fastconv.android.SPATIAL_PAD_WIDTH"
    private const val SPATIAL_PAD_HEIGHT = "com.fastconv.android.SPATIAL_PAD_HEIGHT"
    private const val SPATIAL_PAD_X = "com.fastconv.android.SPATIAL_PAD_X"
    private const val SPATIAL_PAD_Y = "com.fastconv.android.SPATIAL_PAD_Y"
    private const val SPATIAL_PAD_COLOR_HEX = "com.fastconv.android.SPATIAL_PAD_COLOR_HEX"
    private const val SPATIAL_PAD_COLOR_R = "com.fastconv.android.SPATIAL_PAD_COLOR_R"
    private const val SPATIAL_PAD_COLOR_G = "com.fastconv.android.SPATIAL_PAD_COLOR_G"
    private const val SPATIAL_PAD_COLOR_B = "com.fastconv.android.SPATIAL_PAD_COLOR_B"
    private const val SPATIAL_ROTATE = "com.fastconv.android.SPATIAL_ROTATE"
    private const val SPATIAL_FLIP_H = "com.fastconv.android.SPATIAL_FLIP_H"
    private const val SPATIAL_FLIP_V = "com.fastconv.android.SPATIAL_FLIP_V"

    // Temporal filter
    private const val TEMPORAL_ACTIVE = "com.fastconv.android.TEMPORAL_ACTIVE"
    private const val TEMPORAL_START_MS = "com.fastconv.android.TEMPORAL_START_MS"
    private const val TEMPORAL_END_MS = "com.fastconv.android.TEMPORAL_END_MS"
    private const val TEMPORAL_FPS = "com.fastconv.android.TEMPORAL_FPS"
    private const val TEMPORAL_SPEED = "com.fastconv.android.TEMPORAL_SPEED"

    // Audio filter
    private const val AUDIO_FILTER_ACTIVE = "com.fastconv.android.AUDIO_FILTER_ACTIVE"
    private const val AUDIO_FILTER_START_MS = "com.fastconv.android.AUDIO_FILTER_START_MS"
    private const val AUDIO_FILTER_END_MS = "com.fastconv.android.AUDIO_FILTER_END_MS"
    private const val AUDIO_FILTER_SPEED = "com.fastconv.android.AUDIO_FILTER_SPEED"
    private const val AUDIO_FILTER_VOLUME_DB = "com.fastconv.android.AUDIO_FILTER_VOLUME_DB"

    // Video options
    private const val VIDEO_OPTIONS_ACTIVE = "com.fastconv.android.VIDEO_OPTIONS_ACTIVE"
    private const val VIDEO_AUDIO_BITRATE = "com.fastconv.android.VIDEO_AUDIO_BITRATE"
    private const val VIDEO_AUDIO_SAMPLE_RATE = "com.fastconv.android.VIDEO_AUDIO_SAMPLE_RATE"
    private const val VIDEO_AUDIO_CHANNELS = "com.fastconv.android.VIDEO_AUDIO_CHANNELS"
    private const val VIDEO_LOOP_COUNT = "com.fastconv.android.VIDEO_LOOP_COUNT"

    private const val OP_IMAGE = "image"
    private const val OP_AUDIO = "audio"
    private const val OP_REMUX = "remux"
    private const val OP_TRANSCODE = "transcode"
    private const val OP_EXTRACT = "extract"
    private const val OP_STACK = "stack"

    private const val SOURCE_SEPARATOR = "\n"

    fun encode(request: ConversionRequest): Map<String, String?> {
        val values = linkedMapOf<String, String?>(
            OPERATION to operationOf(request),
            SOURCES to request.sources.joinToString(SOURCE_SEPARATOR) { it.uri },
            // Display names carry the target extension native inference needs
            // (StackImages with format = null, staged audio/video outputs); they
            // are escaped so a name containing a separator round-trips.
            SOURCE_NAMES to request.sources.joinToString(SOURCE_SEPARATOR) { escapeName(it.displayName) },
            // Sizes are part of MediaRef equality: dropping them here makes the
            // service's decoded request unequal to the dispatched one, so the
            // batch coordinator would never observe its terminal state.
            SOURCE_SIZES to request.sources.joinToString(SOURCE_SEPARATOR) {
                it.sizeBytes?.toString().orEmpty()
            },
            TARGET to request.target.uri,
            TARGET_NAME to escapeName(request.target.displayName),
            TARGET_SIZE to request.target.sizeBytes?.toString(),
        )
        when (request) {
            is ConversionRequest.ConvertImage -> {
                values[FORMAT] = request.format
                values[QUALITY] = request.quality?.toString()
                values[LOSSLESS] = request.lossless.toString()
                // An all-null record is indistinguishable from an absent one
                // after decoding, so encode it as absent.
                request.imageOptions?.takeUnless { it.isEmpty() }?.let { options ->
                    values[IMAGE_COMPRESSION_LEVEL] = options.compressionLevel?.name
                    values[IMAGE_TIFF_COMPRESSION] = options.tiffCompression?.name
                    values[IMAGE_CHROMA] = options.chroma?.name
                }
                values += encodeSpatial(request.spatialFilter)
            }
            is ConversionRequest.ConvertAudio -> {
                values[FORMAT] = request.format
                values[CODEC] = request.codec
                values[QUALITY] = request.quality?.toString()
                request.options?.let { options ->
                    // Marker so an all-null AudioOptions() still round-trips as
                    // "present" instead of collapsing to null.
                    values[AUDIO_OPTIONS] = "true"
                    values[SAMPLE_RATE] = options.sampleRate?.toString()
                    values[CHANNELS] = options.channels?.toString()
                    values[BIT_DEPTH] = options.bitDepth?.name
                    values[BITRATE_KBPS] = options.bitrateKbps?.toString()
                    values[TRACK_INDEX] = options.trackIndex?.toString()
                }
                values += encodeAudioFilter(request.audioFilter)
            }
            is ConversionRequest.RemuxVideo -> {
                values[FORMAT] = request.format
            }
            is ConversionRequest.TranscodeVideo -> {
                values[FORMAT] = request.format
                values[VCODEC] = request.vcodec
                values[ACODEC] = request.acodec
                values[QUALITY] = request.quality?.toString()
                values[VBITRATE] = request.vbitrate?.toString()
                values[BACKEND] = request.backendName
                values[HWDECODE] = request.hwdecode
                values += encodeVideoOptions(request.videoOptions)
                values += encodeSpatial(request.spatialFilter)
                values += encodeTemporal(request.temporalFilter)
                values += encodeAudioFilter(request.audioFilter)
            }
            is ConversionRequest.ExtractFrames -> {
                values[FORMAT] = request.format
                values[QUALITY] = request.quality?.toString()
                values[EVERY] = request.every?.toString()
                values[FPS] = request.fps?.toString()
                values[START] = request.start.toString()
                values[END] = request.end?.toString()
                values += encodeSpatial(request.spatialFilter)
            }
            is ConversionRequest.StackImages -> {
                values[FPS] = request.fps.toString()
                values[FORMAT] = request.format
                values[VCODEC] = request.vcodec
                values[QUALITY] = request.quality?.toString()
                values[LOOP_COUNT] = request.loopCount?.toString()
                values[BACKEND] = request.backendName
                values += encodeSpatial(request.spatialFilter)
            }
        }
        return values
    }

    fun decode(values: Map<String, String?>): ConversionRequest? {
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }

        // A present but unparseable value means the extras are corrupt or from
        // an incompatible version: fail the whole decode instead of silently
        // running with a dropped or defaulted parameter.
        val quality = text(QUALITY)?.let { it.toUByteOrNull() ?: return null }
        val lossless = text(LOSSLESS)?.let { it.toBooleanStrictOrNull() ?: return null } ?: false
        // Any present-but-unrecognized enum value fails the whole decode; the
        // partial record is never applied.
        val imageOptions = if (
            text(IMAGE_COMPRESSION_LEVEL) != null ||
            text(IMAGE_TIFF_COMPRESSION) != null ||
            text(IMAGE_CHROMA) != null
        ) {
            ImageEncodeOptions(
                compressionLevel = text(IMAGE_COMPRESSION_LEVEL)?.let { name ->
                    CompressionLevel.entries.firstOrNull { it.name == name } ?: return null
                },
                tiffCompression = text(IMAGE_TIFF_COMPRESSION)?.let { name ->
                    TiffCompression.entries.firstOrNull { it.name == name } ?: return null
                },
                chroma = text(IMAGE_CHROMA)?.let { name ->
                    ChromaSubsampling.entries.firstOrNull { it.name == name } ?: return null
                },
            )
        } else {
            null
        }
        val vbitrate = text(VBITRATE)?.let { it.toUIntOrNull() ?: return null }
        val every = text(EVERY)?.let { it.toUIntOrNull() ?: return null }
        val fps = text(FPS)?.let { it.toDoubleOrNull()?.takeIf(Double::isFinite) ?: return null }
        val start = text(START)?.let { it.toULongOrNull() ?: return null } ?: 0uL
        val end = text(END)?.let { it.toULongOrNull() ?: return null }
        val loopCount = text(LOOP_COUNT)?.let { it.toUShortOrNull() ?: return null }
        val spatial = if (values[SPATIAL_ACTIVE] == "true") {
            decodeSpatial(values) ?: return null
        } else {
            null
        }
        val temporal = decodeTemporal(values) ?: if (values[TEMPORAL_ACTIVE] == "true") {
            return null
        } else {
            null
        }
        val audioFilter = decodeAudioFilter(values) ?: if (values[AUDIO_FILTER_ACTIVE] == "true") {
            return null
        } else {
            null
        }
        val videoOptions = decodeVideoOptions(values) ?: if (values[VIDEO_OPTIONS_ACTIVE] == "true") {
            return null
        } else {
            null
        }
        val audioOptions = audioOptions(values) ?: if (values[AUDIO_OPTIONS] != null) {
            return null
        } else {
            null
        }

        val sourceUris = values[SOURCES]
            ?.split(SOURCE_SEPARATOR)
            ?.filter { it.isNotEmpty() }
            .orEmpty()
        val sourceNames = values[SOURCE_NAMES]
            ?.split(SOURCE_SEPARATOR)
            ?.map(::unescapeName)
            .orEmpty()
        val sourceSizes = values[SOURCE_SIZES]
            ?.split(SOURCE_SEPARATOR)
            ?.map { token -> token.takeIf { it.isNotEmpty() }?.let { it.toLongOrNull() ?: return null } }
            .orEmpty()
        val sources = sourceUris.mapIndexed { index, uri ->
            MediaRef(
                uri,
                sourceNames.getOrNull(index)?.takeIf { it.isNotEmpty() },
                sourceSizes.getOrNull(index),
            )
        }
        val targetSize = text(TARGET_SIZE)?.let { it.toLongOrNull() ?: return null }
        val target = text(TARGET)
            ?.let {
                MediaRef(
                    it,
                    unescapeName(values[TARGET_NAME]).takeIf { name -> name.isNotEmpty() },
                    targetSize,
                )
            }
            ?: return null
        return when (values[OPERATION]) {
            OP_IMAGE -> ConversionRequest.ConvertImage(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                quality = quality,
                lossless = lossless,
                imageOptions = imageOptions,
                spatialFilter = spatial,
            )
            OP_AUDIO -> ConversionRequest.ConvertAudio(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                codec = text(CODEC),
                quality = quality,
                options = audioOptions,
                audioFilter = audioFilter,
            )
            OP_REMUX -> ConversionRequest.RemuxVideo(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
            )
            OP_TRANSCODE -> ConversionRequest.TranscodeVideo(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                vcodec = text(VCODEC),
                acodec = text(ACODEC),
                quality = quality,
                vbitrate = vbitrate,
                backendName = text(BACKEND) ?: "auto",
                hwdecode = text(HWDECODE) ?: "auto",
                videoOptions = videoOptions,
                spatialFilter = spatial,
                temporalFilter = temporal,
                audioFilter = audioFilter,
            )
            OP_EXTRACT -> ConversionRequest.ExtractFrames(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                quality = quality,
                every = every,
                fps = fps,
                start = start,
                end = end,
                spatialFilter = spatial,
            )
            OP_STACK -> {
                if (sources.isEmpty()) return null
                ConversionRequest.StackImages(
                    sources = sources,
                    target = target,
                    fps = fps ?: 30.0,
                    format = text(FORMAT),
                    vcodec = text(VCODEC),
                    quality = quality,
                    loopCount = loopCount,
                    backendName = text(BACKEND) ?: "auto",
                    spatialFilter = spatial,
                )
            }
            else -> null
        }
    }

    private fun audioOptions(values: Map<String, String?>): AudioOptions? {
        if (values[AUDIO_OPTIONS] != "true") return null
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }
        return AudioOptions(
            sampleRate = text(SAMPLE_RATE)?.let { it.toUIntOrNull() ?: return null },
            channels = text(CHANNELS)?.let { it.toUShortOrNull() ?: return null },
            bitDepth = text(BIT_DEPTH)?.let { name ->
                AudioBitDepth.entries.firstOrNull { it.name == name } ?: return null
            },
            bitrateKbps = text(BITRATE_KBPS)?.let { it.toUIntOrNull() ?: return null },
            trackIndex = text(TRACK_INDEX)?.let { it.toUIntOrNull() ?: return null },
        )
    }

    // ------------------------------------------------------------------
    // Filter records
    // ------------------------------------------------------------------

    private fun encodeSpatial(filter: SpatialFilter?): Map<String, String?> {
        if (filter == null) return emptyMap()
        val values = linkedMapOf<String, String?>(SPATIAL_ACTIVE to "true")
        filter.scale?.let { scale ->
            values[SPATIAL_SCALE_ACTIVE] = "true"
            values[SPATIAL_SCALE_WIDTH] = scale.width?.toString()
            values[SPATIAL_SCALE_HEIGHT] = scale.height?.toString()
            values[SPATIAL_SCALE_FIT] = scale.fit.name
        }
        filter.crop?.let { crop ->
            values[SPATIAL_CROP_WIDTH] = crop.width.toString()
            values[SPATIAL_CROP_HEIGHT] = crop.height.toString()
            values[SPATIAL_CROP_X] = crop.x.toString()
            values[SPATIAL_CROP_Y] = crop.y.toString()
        }
        filter.pad?.let { pad ->
            values[SPATIAL_PAD_WIDTH] = pad.width.toString()
            values[SPATIAL_PAD_HEIGHT] = pad.height.toString()
            values[SPATIAL_PAD_X] = pad.x?.toString()
            values[SPATIAL_PAD_Y] = pad.y?.toString()
            values[SPATIAL_PAD_COLOR_HEX] = pad.colorHex
            values[SPATIAL_PAD_COLOR_R] = pad.colorRgb?.r?.toString()
            values[SPATIAL_PAD_COLOR_G] = pad.colorRgb?.g?.toString()
            values[SPATIAL_PAD_COLOR_B] = pad.colorRgb?.b?.toString()
        }
        values[SPATIAL_ROTATE] = filter.rotateDegrees?.toString()
        values[SPATIAL_FLIP_H] = filter.flipH.toString()
        values[SPATIAL_FLIP_V] = filter.flipV.toString()
        return values
    }

    private fun decodeSpatial(values: Map<String, String?>): SpatialFilter? {
        if (values[SPATIAL_ACTIVE] != "true") return null
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }

        // Corrupt or legacy extras must fail the whole decode instead of
        // silently running with different dimensions, fit or colour.
        val scale = if (values[SPATIAL_SCALE_ACTIVE] == "true") {
            val fit = text(SPATIAL_SCALE_FIT)
                ?.let { name -> ScaleFit.entries.firstOrNull { it.name == name } }
                ?: ScaleFit.EXACT
            if (text(SPATIAL_SCALE_FIT) != null &&
                ScaleFit.entries.none { it.name == text(SPATIAL_SCALE_FIT) }
            ) {
                return null
            }
            ScaleFilter(
                width = text(SPATIAL_SCALE_WIDTH)?.toUIntOrNull(),
                height = text(SPATIAL_SCALE_HEIGHT)?.toUIntOrNull(),
                fit = fit,
            )
        } else {
            null
        }
        if (text(SPATIAL_SCALE_WIDTH) != null && scale?.width == null) return null
        if (text(SPATIAL_SCALE_HEIGHT) != null && scale?.height == null) return null

        val cropKeys = listOf(
            SPATIAL_CROP_WIDTH,
            SPATIAL_CROP_HEIGHT,
            SPATIAL_CROP_X,
            SPATIAL_CROP_Y,
        )
        val crop = if (cropKeys.any { text(it) != null }) {
            val width = text(SPATIAL_CROP_WIDTH)?.toUIntOrNull() ?: return null
            val height = text(SPATIAL_CROP_HEIGHT)?.toUIntOrNull() ?: return null
            val x = text(SPATIAL_CROP_X)?.let { it.toUIntOrNull() ?: return null } ?: 0u
            val y = text(SPATIAL_CROP_Y)?.let { it.toUIntOrNull() ?: return null } ?: 0u
            CropFilter(width = width, height = height, x = x, y = y)
        } else {
            null
        }

        val padKeys = listOf(
            SPATIAL_PAD_WIDTH,
            SPATIAL_PAD_HEIGHT,
            SPATIAL_PAD_X,
            SPATIAL_PAD_Y,
            SPATIAL_PAD_COLOR_HEX,
            SPATIAL_PAD_COLOR_R,
            SPATIAL_PAD_COLOR_G,
            SPATIAL_PAD_COLOR_B,
        )
        val pad = if (padKeys.any { text(it) != null }) {
            val width = text(SPATIAL_PAD_WIDTH)?.toUIntOrNull() ?: return null
            val height = text(SPATIAL_PAD_HEIGHT)?.toUIntOrNull() ?: return null
            val rgbRaw = listOf(
                SPATIAL_PAD_COLOR_R,
                SPATIAL_PAD_COLOR_G,
                SPATIAL_PAD_COLOR_B,
            ).map { text(it) }
            val rgb = if (rgbRaw.all { it == null }) {
                null
            } else {
                val channels = rgbRaw.map { it?.toUByteOrNull() ?: return null }
                RgbColor(channels[0], channels[1], channels[2])
            }
            PadFilter(
                width = width,
                height = height,
                x = text(SPATIAL_PAD_X)?.let { it.toUIntOrNull() ?: return null },
                y = text(SPATIAL_PAD_Y)?.let { it.toUIntOrNull() ?: return null },
                colorHex = text(SPATIAL_PAD_COLOR_HEX),
                colorRgb = rgb,
            )
        } else {
            null
        }

        val rotate = text(SPATIAL_ROTATE)?.toUShortOrNull()
        if (text(SPATIAL_ROTATE) != null && rotate == null) return null
        val flipH = values[SPATIAL_FLIP_H]?.toBooleanStrictOrNull() ?: false
        val flipV = values[SPATIAL_FLIP_V]?.toBooleanStrictOrNull() ?: false
        if (text(SPATIAL_FLIP_H) != null && values[SPATIAL_FLIP_H] != flipH.toString()) return null
        if (text(SPATIAL_FLIP_V) != null && values[SPATIAL_FLIP_V] != flipV.toString()) return null

        return SpatialFilter(
            scale = scale,
            crop = crop,
            pad = pad,
            rotateDegrees = rotate,
            flipH = flipH,
            flipV = flipV,
        )
    }

    private fun encodeTemporal(filter: TemporalFilter?): Map<String, String?> {
        if (filter == null) return emptyMap()
        return linkedMapOf(
            TEMPORAL_ACTIVE to "true",
            TEMPORAL_START_MS to filter.startMs?.toString(),
            TEMPORAL_END_MS to filter.endMs?.toString(),
            TEMPORAL_FPS to filter.fps?.toString(),
            TEMPORAL_SPEED to filter.speed?.toString(),
        )
    }

    private fun decodeTemporal(values: Map<String, String?>): TemporalFilter? {
        if (values[TEMPORAL_ACTIVE] != "true") return null
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }
        return TemporalFilter(
            startMs = text(TEMPORAL_START_MS)?.let { it.toULongOrNull() ?: return null },
            endMs = text(TEMPORAL_END_MS)?.let { it.toULongOrNull() ?: return null },
            fps = text(TEMPORAL_FPS)?.let { it.toDoubleOrNull()?.takeIf(Double::isFinite) ?: return null },
            speed = text(TEMPORAL_SPEED)?.let { it.toDoubleOrNull()?.takeIf(Double::isFinite) ?: return null },
        )
    }

    private fun encodeAudioFilter(filter: AudioFilter?): Map<String, String?> {
        if (filter == null) return emptyMap()
        return linkedMapOf(
            AUDIO_FILTER_ACTIVE to "true",
            AUDIO_FILTER_START_MS to filter.startMs?.toString(),
            AUDIO_FILTER_END_MS to filter.endMs?.toString(),
            AUDIO_FILTER_SPEED to filter.speed?.toString(),
            AUDIO_FILTER_VOLUME_DB to filter.volumeDb?.toString(),
        )
    }

    private fun decodeAudioFilter(values: Map<String, String?>): AudioFilter? {
        if (values[AUDIO_FILTER_ACTIVE] != "true") return null
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }
        return AudioFilter(
            startMs = text(AUDIO_FILTER_START_MS)?.let { it.toULongOrNull() ?: return null },
            endMs = text(AUDIO_FILTER_END_MS)?.let { it.toULongOrNull() ?: return null },
            speed = text(AUDIO_FILTER_SPEED)?.let { it.toDoubleOrNull()?.takeIf(Double::isFinite) ?: return null },
            volumeDb = text(AUDIO_FILTER_VOLUME_DB)?.let { it.toDoubleOrNull()?.takeIf(Double::isFinite) ?: return null },
        )
    }

    private fun encodeVideoOptions(options: VideoOptions?): Map<String, String?> {
        if (options == null) return emptyMap()
        return linkedMapOf(
            VIDEO_OPTIONS_ACTIVE to "true",
            VIDEO_AUDIO_BITRATE to options.audioBitrateKbps?.toString(),
            VIDEO_AUDIO_SAMPLE_RATE to options.audioSampleRate?.toString(),
            VIDEO_AUDIO_CHANNELS to options.audioChannels?.toString(),
            VIDEO_LOOP_COUNT to options.loopCount?.toString(),
        )
    }

    private fun decodeVideoOptions(values: Map<String, String?>): VideoOptions? {
        if (values[VIDEO_OPTIONS_ACTIVE] != "true") return null
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }
        return VideoOptions(
            audioBitrateKbps = text(VIDEO_AUDIO_BITRATE)?.let { it.toUIntOrNull() ?: return null },
            audioSampleRate = text(VIDEO_AUDIO_SAMPLE_RATE)?.let { it.toUIntOrNull() ?: return null },
            audioChannels = text(VIDEO_AUDIO_CHANNELS)?.let { it.toUShortOrNull() ?: return null },
            loopCount = text(VIDEO_LOOP_COUNT)?.let { it.toUShortOrNull() ?: return null },
        )
    }

    private fun operationOf(request: ConversionRequest): String = when (request) {
        is ConversionRequest.ConvertImage -> OP_IMAGE
        is ConversionRequest.ConvertAudio -> OP_AUDIO
        is ConversionRequest.RemuxVideo -> OP_REMUX
        is ConversionRequest.TranscodeVideo -> OP_TRANSCODE
        is ConversionRequest.ExtractFrames -> OP_EXTRACT
        is ConversionRequest.StackImages -> OP_STACK
    }

    /**
     * Escapes backslashes and newlines so a display name never collides with
     * [SOURCE_SEPARATOR]. A null name encodes as the empty string.
     */
    private fun escapeName(name: String?): String =
        name.orEmpty().replace("\\", "\\\\").replace("\n", "\\n")

    private fun unescapeName(encoded: String?): String {
        if (encoded.isNullOrEmpty()) return ""
        val out = StringBuilder(encoded.length)
        var index = 0
        while (index < encoded.length) {
            val character = encoded[index]
            if (character == '\\' && index + 1 < encoded.length) {
                when (encoded[index + 1]) {
                    'n' -> {
                        out.append('\n')
                        index += 2
                    }
                    '\\' -> {
                        out.append('\\')
                        index += 2
                    }
                    else -> {
                        out.append(character)
                        index += 1
                    }
                }
            } else {
                out.append(character)
                index += 1
            }
        }
        return out.toString()
    }
}
