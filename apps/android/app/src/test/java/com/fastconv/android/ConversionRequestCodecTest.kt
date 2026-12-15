package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ConversionRequestCodecTest {

    private val source = MediaRef("content://src/in.png")
    private val target = MediaRef("content://dst/out.png")

    private fun roundTrip(request: ConversionRequest): ConversionRequest {
        val decoded = ConversionRequestCodec.decode(ConversionRequestCodec.encode(request))
        assertEquals(request, decoded)
        return requireNotNull(decoded)
    }

    @Test
    fun `convert image round-trips`() {
        roundTrip(
            ConversionRequest.ConvertImage(
                source = source,
                target = target,
                format = "webp",
                quality = 90u,
                lossless = true,
            ),
        )
    }

    @Test
    fun `source and target sizes round-trip so the decoded request stays equal`() {
        roundTrip(
            ConversionRequest.ConvertImage(
                source = MediaRef("content://src/in.png", "in.png", sizeBytes = 1_234_567L),
                target = MediaRef("content://dst/out.webp", "out.webp", sizeBytes = 42L),
                format = "webp",
            ),
        )
        roundTrip(
            ConversionRequest.StackImages(
                sources = listOf(
                    MediaRef("content://src/a.png", "a.png", sizeBytes = 10L),
                    MediaRef("content://src/b.png", "b.png"),
                ),
                target = target,
                fps = 24.0,
            ),
        )
    }

    @Test
    fun `convert audio round-trips with every option`() {
        roundTrip(
            ConversionRequest.ConvertAudio(
                source = source,
                target = target,
                format = "flac",
                codec = "flac",
                quality = 128u,
                options = AudioOptions(
                    sampleRate = 48_000u,
                    channels = 2u,
                    bitDepth = AudioBitDepth.INT24,
                    bitrateKbps = 320u,
                    trackIndex = 3u,
                ),
            ),
        )
    }

    @Test
    fun `convert audio round-trips without options`() {
        roundTrip(ConversionRequest.ConvertAudio(source = source, target = target))
    }

    @Test
    fun `remux video round-trips`() {
        roundTrip(
            ConversionRequest.RemuxVideo(source = source, target = target, format = "mkv"),
        )
    }

    @Test
    fun `transcode video round-trips`() {
        roundTrip(
            ConversionRequest.TranscodeVideo(
                source = source,
                target = target,
                format = "mp4",
                vcodec = "h264",
                acodec = "aac",
                quality = 75u,
                vbitrate = 8_000_000u,
                backendName = "videotoolbox",
                hwdecode = "mediacodec",
            ),
        )
    }

    @Test
    fun `extract frames round-trips`() {
        roundTrip(
            ConversionRequest.ExtractFrames(
                source = source,
                target = target,
                format = "png",
                quality = 60u,
                every = 12u,
                fps = 29.97,
                start = 1_000uL,
                end = 9_000uL,
            ),
        )
    }

    @Test
    fun `stack images round-trips multiple sources`() {
        roundTrip(
            ConversionRequest.StackImages(
                sources = listOf(source, MediaRef("content://src/second.png")),
                target = target,
                fps = 24.0,
                format = "gif",
                vcodec = "gif",
                quality = 50u,
                loopCount = 2u,
                backendName = "cpu",
            ),
        )
    }

    @Test
    fun `default values round-trip`() {
        roundTrip(ConversionRequest.ConvertImage(source, target))
        roundTrip(ConversionRequest.ExtractFrames(source, target))
        roundTrip(ConversionRequest.StackImages(listOf(source), target))
    }

    @Test
    fun `unknown operation decodes to null`() {
        assertNull(ConversionRequestCodec.decode(mapOf("com.fastconv.android.OPERATION" to "bogus")))
    }

    @Test
    fun `missing target decodes to null`() {
        assertNull(
            ConversionRequestCodec.decode(
                mapOf(
                    "com.fastconv.android.OPERATION" to "image",
                    "com.fastconv.android.SOURCES" to source.uri,
                ),
            ),
        )
    }

    @Test
    fun `empty audio options stay present across the round-trip`() {
        roundTrip(ConversionRequest.ConvertAudio(source = source, target = target, options = AudioOptions()))
    }

    @Test
    fun `out of range quality fails the decode instead of wrapping`() {
        val encoded = ConversionRequestCodec
            .encode(ConversionRequest.ConvertImage(source, target))
            .toMutableMap()
        encoded["com.fastconv.android.QUALITY"] = "300"
        assertNull(ConversionRequestCodec.decode(encoded))
    }

    @Test
    fun `display names survive the round-trip`() {
        roundTrip(
            ConversionRequest.StackImages(
                sources = listOf(
                    MediaRef("content://src/a.png", "a.png"),
                    MediaRef("content://src/b.png", "weird\nname\\x.png"),
                ),
                target = MediaRef("content://dst/out.gif", "out.gif"),
            ),
        )
        roundTrip(
            ConversionRequest.ConvertImage(
                source = MediaRef("content://src/in.heic", "in.heic"),
                target = MediaRef("content://dst/out.png", "out.png"),
            ),
        )
    }

    @Test
    fun `image request round-trips the spatial filter`() {
        roundTrip(
            ConversionRequest.ConvertImage(
                source = source,
                target = target,
                format = "png",
                quality = 80u,
                spatialFilter = SpatialFilter(
                    scale = ScaleFilter(1920u, 1080u, ScaleFit.FIT_BOX),
                    crop = CropFilter(100u, 50u, 2u, 3u),
                    pad = PadFilter(200u, 100u, 4u, 5u, colorHex = "#102030"),
                    rotateDegrees = 90.toUShort(),
                    flipH = true,
                ),
            ),
        )
    }

    @Test
    fun `transcode round-trips video options and every filter`() {
        roundTrip(
            ConversionRequest.TranscodeVideo(
                source = source,
                target = target,
                format = "mp4",
                vcodec = "h264",
                acodec = "aac",
                videoOptions = VideoOptions(
                    audioBitrateKbps = 128u,
                    audioSampleRate = 48_000u,
                    audioChannels = 2u,
                    loopCount = 3u,
                ),
                temporalFilter = TemporalFilter(100uL, 200uL, 24.0, 1.5),
                audioFilter = AudioFilter(100uL, 200uL, 1.0, -3.0),
            ),
        )
    }

    @Test
    fun `stack round-trips an rgb pad`() {
        roundTrip(
            ConversionRequest.StackImages(
                sources = listOf(source, MediaRef("content://src/second.png")),
                target = target,
                fps = 12.5,
                format = "gif",
                loopCount = 0u,
                spatialFilter = SpatialFilter(
                    pad = PadFilter(
                        width = 64u,
                        height = 64u,
                        colorRgb = RgbColor(1u.toUByte(), 2u.toUByte(), 3u.toUByte()),
                    ),
                    flipV = true,
                ),
            ),
        )
    }

    @Test
    fun `extract frames round-trips the spatial filter`() {
        roundTrip(
            ConversionRequest.ExtractFrames(
                source = source,
                target = target,
                format = "webp",
                every = 3u,
                start = 5uL,
                end = 15uL,
                spatialFilter = SpatialFilter(scale = ScaleFilter(320u, null, ScaleFit.FIT_WIDTH)),
            ),
        )
    }

    @Test
    fun `absent filters decode as null`() {
        val decoded = ConversionRequestCodec.decode(
            ConversionRequestCodec.encode(ConversionRequest.ConvertImage(source, target)),
        ) as ConversionRequest.ConvertImage
        assertNull(decoded.spatialFilter)
    }

    @Test
    fun `convert image round-trips image encode options`() {
        roundTrip(
            ConversionRequest.ConvertImage(
                source = source,
                target = target,
                format = "tiff",
                imageOptions = ImageEncodeOptions(
                    compressionLevel = CompressionLevel.FAST,
                    tiffCompression = TiffCompression.LZW,
                    chroma = ChromaSubsampling.YUV444,
                ),
            ),
        )
        roundTrip(
            ConversionRequest.ConvertImage(
                source = source,
                target = target,
                format = "jpeg",
                imageOptions = ImageEncodeOptions(chroma = ChromaSubsampling.YUV420),
            ),
        )
    }

    @Test
    fun `an empty image option record encodes as absent`() {
        val decoded = ConversionRequestCodec.decode(
            ConversionRequestCodec.encode(
                ConversionRequest.ConvertImage(
                    source = source,
                    target = target,
                    imageOptions = ImageEncodeOptions(),
                ),
            ),
        ) as ConversionRequest.ConvertImage
        assertNull(decoded.imageOptions)
    }

    @Test
    fun `present but invalid image option enums fail the whole decode`() {
        val keys = listOf(
            "com.fastconv.android.IMAGE_COMPRESSION_LEVEL",
            "com.fastconv.android.IMAGE_TIFF_COMPRESSION",
            "com.fastconv.android.IMAGE_CHROMA",
        )
        for (key in keys) {
            val encoded = ConversionRequestCodec
                .encode(ConversionRequest.ConvertImage(source, target))
                .toMutableMap()
            encoded[key] = "BOGUS"
            assertNull("$key should reject the whole decode", ConversionRequestCodec.decode(encoded))
        }
        // Enum names are matched exactly, never case-insensitively.
        val lowercase = ConversionRequestCodec
            .encode(ConversionRequest.ConvertImage(source, target))
            .toMutableMap()
        lowercase["com.fastconv.android.IMAGE_CHROMA"] = "yuv420"
        assertNull(ConversionRequestCodec.decode(lowercase))
    }

    @Test
    fun `absent image option extras keep the null default`() {
        val decoded = ConversionRequestCodec.decode(
            ConversionRequestCodec.encode(
                ConversionRequest.ConvertImage(source, target, format = "png"),
            ),
        ) as ConversionRequest.ConvertImage
        assertNull(decoded.imageOptions)
    }
}
