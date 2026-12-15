package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import uniffi.fastconv_ffi.FfiAudioBitDepth
import uniffi.fastconv_ffi.FfiChromaSubsampling
import uniffi.fastconv_ffi.FfiCompressionLevel
import uniffi.fastconv_ffi.FfiTiffCompression

class FfiMappingTest {

    @Test
    fun `image encode enums map one to one`() {
        for (level in CompressionLevel.entries) {
            assertEquals(FfiCompressionLevel.valueOf(level.name), level.toFfi())
        }
        for (compression in TiffCompression.entries) {
            assertEquals(FfiTiffCompression.valueOf(compression.name), compression.toFfi())
        }
        for (chroma in ChromaSubsampling.entries) {
            assertEquals(FfiChromaSubsampling.valueOf(chroma.name), chroma.toFfi())
        }
    }

    @Test
    fun `image encode options keep every field and collapse empty records`() {
        val mapped = ImageEncodeOptions(
            compressionLevel = CompressionLevel.BEST,
            tiffCompression = TiffCompression.LZW,
            chroma = ChromaSubsampling.YUV444,
        ).toFfi()
        assertEquals(FfiCompressionLevel.BEST, mapped?.compressionLevel)
        assertEquals(FfiTiffCompression.LZW, mapped?.tiffCompression)
        assertEquals(FfiChromaSubsampling.YUV444, mapped?.chroma)

        val partial = ImageEncodeOptions(chroma = ChromaSubsampling.YUV420).toFfi()
        assertNull(partial?.compressionLevel)
        assertNull(partial?.tiffCompression)
        assertEquals(FfiChromaSubsampling.YUV420, partial?.chroma)

        assertNull(ImageEncodeOptions().toFfi())
    }

    @Test
    fun `audio bit depths map one to one`() {
        for (depth in AudioBitDepth.entries) {
            assertEquals(FfiAudioBitDepth.valueOf(depth.name), depth.toFfi())
        }
    }

    @Test
    fun `audio options keep every field`() {
        val mapped = AudioOptions(
            sampleRate = 48_000u,
            channels = 2u,
            bitDepth = AudioBitDepth.INT24,
            bitrateKbps = 320u,
            trackIndex = 3u,
        ).toFfi()

        assertEquals(48_000u, mapped.sampleRate)
        assertEquals(2u.toUShort(), mapped.channels)
        assertEquals(FfiAudioBitDepth.INT24, mapped.bitDepth)
        assertEquals(320u, mapped.bitrateKbps)
        assertEquals(3u, mapped.trackIndex)
    }

    @Test
    fun `empty audio options map to an empty record`() {
        val mapped = AudioOptions().toFfi()
        assertNull(mapped.sampleRate)
        assertNull(mapped.channels)
        assertNull(mapped.bitDepth)
        assertNull(mapped.bitrateKbps)
        assertNull(mapped.trackIndex)
    }

    @Test
    fun `scale fits map one to one`() {
        for (fit in ScaleFit.entries) {
            assertEquals(uniffi.fastconv_ffi.FfiScaleFit.valueOf(fit.name), fit.toFfi())
        }
    }

    @Test
    fun `spatial filter maps every stage`() {
        val mapped = SpatialFilter(
            scale = ScaleFilter(1920u, 1080u, ScaleFit.FIT_BOX),
            crop = CropFilter(100u, 50u, 2u, 3u),
            pad = PadFilter(
                width = 200u,
                height = 100u,
                x = 4u,
                y = 5u,
                colorRgb = RgbColor(1u.toUByte(), 2u.toUByte(), 3u.toUByte()),
            ),
            rotateDegrees = 180.toUShort(),
            flipH = true,
            flipV = true,
        ).toFfi()

        assertEquals(1920u, mapped.scale?.width)
        assertEquals(1080u, mapped.scale?.height)
        assertEquals(uniffi.fastconv_ffi.FfiScaleFit.FIT_BOX, mapped.scale?.fit)
        assertEquals(100u, mapped.crop?.width)
        assertEquals(50u, mapped.crop?.height)
        assertEquals(2u, mapped.crop?.x)
        assertEquals(3u, mapped.crop?.y)
        assertEquals(200u, mapped.pad?.width)
        assertEquals(4u, mapped.pad?.x)
        assertEquals(5u, mapped.pad?.y)
        assertNull(mapped.pad?.colorHex)
        assertEquals(1u.toUByte(), mapped.pad?.colorRgb?.r)
        assertEquals(180.toUShort(), mapped.rotateDegrees)
        assertEquals(true, mapped.flipH)
        assertEquals(true, mapped.flipV)
    }

    @Test
    fun `temporal audio and video options keep every field`() {
        val temporal = TemporalFilter(100uL, 200uL, 24.0, 1.5).toFfi()
        assertEquals(100uL, temporal.startMs)
        assertEquals(200uL, temporal.endMs)
        assertEquals(24.0, temporal.fps ?: 0.0, 0.0)
        assertEquals(1.5, temporal.speed ?: 0.0, 0.0)

        val audio = AudioFilter(100uL, 200uL, 2.0, -6.0).toFfi()
        assertEquals(100uL, audio.startMs)
        assertEquals(200uL, audio.endMs)
        assertEquals(2.0, audio.speed ?: 0.0, 0.0)
        assertEquals(-6.0, audio.volumeDb ?: 0.0, 0.0)

        val video = VideoOptions(
            audioBitrateKbps = 128u,
            audioSampleRate = 48_000u,
            audioChannels = 2u,
            loopCount = 0u,
        ).toFfi()
        assertEquals(128u, video.audioBitrateKbps)
        assertEquals(48_000u, video.audioSampleRate)
        assertEquals(2u.toUShort(), video.audioChannels)
        assertEquals(0u.toUShort(), video.loopCount)
    }
}
