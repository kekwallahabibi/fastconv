package com.fastconv.android

/**
 * Pure extras codec for [ConversionRequest]: encodes to and decodes from a
 * `Map<String, String?>` so every variant round-trips on the plain JVM.
 * [ConversionRequestIntentCodec] only moves these values in and out of an
 * Android [android.content.Intent].
 *
 * Source URIs are joined with a newline: a URI never contains a raw line break.
 * Display names are transported too (escaped) because native target inference
 * needs the target extension when no explicit format is supplied.
 */
internal object ConversionRequestCodec {
    private const val OPERATION = "com.fastconv.android.OPERATION"
    private const val SOURCES = "com.fastconv.android.SOURCES"
    private const val SOURCE_NAMES = "com.fastconv.android.SOURCE_NAMES"
    private const val TARGET = "com.fastconv.android.TARGET"
    private const val TARGET_NAME = "com.fastconv.android.TARGET_NAME"
    private const val FORMAT = "com.fastconv.android.FORMAT"
    private const val QUALITY = "com.fastconv.android.QUALITY"
    private const val LOSSLESS = "com.fastconv.android.LOSSLESS"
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
            TARGET to request.target.uri,
            TARGET_NAME to escapeName(request.target.displayName),
        )
        when (request) {
            is ConversionRequest.ConvertImage -> {
                values[FORMAT] = request.format
                values[QUALITY] = request.quality?.toString()
                values[LOSSLESS] = request.lossless.toString()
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
            }
            is ConversionRequest.ExtractFrames -> {
                values[FORMAT] = request.format
                values[QUALITY] = request.quality?.toString()
                values[EVERY] = request.every?.toString()
                values[FPS] = request.fps?.toString()
                values[START] = request.start.toString()
                values[END] = request.end?.toString()
            }
            is ConversionRequest.StackImages -> {
                values[FPS] = request.fps.toString()
                values[FORMAT] = request.format
                values[VCODEC] = request.vcodec
                values[QUALITY] = request.quality?.toString()
                values[LOOP_COUNT] = request.loopCount?.toString()
                values[BACKEND] = request.backendName
            }
        }
        return values
    }

    fun decode(values: Map<String, String?>): ConversionRequest? {
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }

        val sourceUris = values[SOURCES]
            ?.split(SOURCE_SEPARATOR)
            ?.filter { it.isNotEmpty() }
            .orEmpty()
        val sourceNames = values[SOURCE_NAMES]
            ?.split(SOURCE_SEPARATOR)
            ?.map(::unescapeName)
            .orEmpty()
        val sources = sourceUris.mapIndexed { index, uri ->
            MediaRef(uri, sourceNames.getOrNull(index)?.takeIf { it.isNotEmpty() })
        }
        val target = text(TARGET)
            ?.let { MediaRef(it, unescapeName(values[TARGET_NAME]).takeIf { name -> name.isNotEmpty() }) }
            ?: return null
        return when (values[OPERATION]) {
            OP_IMAGE -> ConversionRequest.ConvertImage(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                quality = text(QUALITY)?.toUByteOrNull(),
                lossless = text(LOSSLESS)?.toBooleanStrictOrNull() ?: false,
            )
            OP_AUDIO -> ConversionRequest.ConvertAudio(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                codec = text(CODEC),
                quality = text(QUALITY)?.toUByteOrNull(),
                options = audioOptions(values),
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
                quality = text(QUALITY)?.toUByteOrNull(),
                vbitrate = text(VBITRATE)?.toUIntOrNull(),
                backendName = text(BACKEND) ?: "auto",
                hwdecode = text(HWDECODE) ?: "auto",
            )
            OP_EXTRACT -> ConversionRequest.ExtractFrames(
                source = sources.firstOrNull() ?: return null,
                target = target,
                format = text(FORMAT),
                quality = text(QUALITY)?.toUByteOrNull(),
                every = text(EVERY)?.toUIntOrNull(),
                fps = text(FPS)?.toDoubleOrNull(),
                start = text(START)?.toULongOrNull() ?: 0uL,
                end = text(END)?.toULongOrNull(),
            )
            OP_STACK -> {
                if (sources.isEmpty()) return null
                ConversionRequest.StackImages(
                    sources = sources,
                    target = target,
                    fps = text(FPS)?.toDoubleOrNull() ?: 30.0,
                    format = text(FORMAT),
                    vcodec = text(VCODEC),
                    quality = text(QUALITY)?.toUByteOrNull(),
                    loopCount = text(LOOP_COUNT)?.toUShortOrNull(),
                    backendName = text(BACKEND) ?: "auto",
                )
            }
            else -> null
        }
    }

    private fun audioOptions(values: Map<String, String?>): AudioOptions? {
        if (values[AUDIO_OPTIONS] == null) return null
        fun text(key: String): String? = values[key]?.takeIf { it.isNotEmpty() }
        return AudioOptions(
            sampleRate = text(SAMPLE_RATE)?.toUIntOrNull(),
            channels = text(CHANNELS)?.toUShortOrNull(),
            bitDepth = text(BIT_DEPTH)?.let { name ->
                AudioBitDepth.entries.firstOrNull { it.name == name }
            },
            bitrateKbps = text(BITRATE_KBPS)?.toUIntOrNull(),
            trackIndex = text(TRACK_INDEX)?.toUIntOrNull(),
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
