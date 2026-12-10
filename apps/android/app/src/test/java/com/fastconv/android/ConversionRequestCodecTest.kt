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
    fun `out of range quality decodes to null instead of wrapping`() {
        val encoded = ConversionRequestCodec
            .encode(ConversionRequest.ConvertImage(source, target))
            .toMutableMap()
        encoded["com.fastconv.android.QUALITY"] = "300"
        val decoded = ConversionRequestCodec.decode(encoded) as ConversionRequest.ConvertImage
        assertNull(decoded.quality)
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
}
