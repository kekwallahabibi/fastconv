package com.fastconv.android.ui.convert

import com.fastconv.android.AudioBitDepth
import com.fastconv.android.ChromaSubsampling
import com.fastconv.android.CompressionLevel
import com.fastconv.android.ConversionRequest
import com.fastconv.android.MediaRef
import com.fastconv.android.TiffCompression
import com.fastconv.android.testCapabilities
import com.fastconv.android.ui.sheets.FxDraft
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConversionRequestFactoryTest {

    private val capabilities = testCapabilities()
    private val target = MediaRef("content://media/external/downloads")

    private fun job(
        kind: MediaKind?,
        format: String?,
        probe: ProbeState = ProbeState.Ready(),
        displayName: String = "clip.mp4",
    ) = ConvertJob(
        id = "job",
        uri = "content://doc/source",
        displayName = displayName,
        kind = kind,
        probe = probe,
        targetFormat = format,
    )

    @Test
    fun `image job becomes a convert image request`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.IMAGE, "webp", displayName = "photo.png"),
            target = target,
            capabilities = capabilities,
            options = ConvertOptions(imageQuality = 70.toUByte(), lossless = true),
        )
        assertTrue(request is ConversionRequest.ConvertImage)
        val image = request as ConversionRequest.ConvertImage
        assertEquals("webp", image.format)
        assertEquals(70.toUByte(), image.quality)
        assertTrue(image.lossless)
        assertEquals("photo.webp", image.target.displayName)
    }

    @Test
    fun `audio job becomes a convert audio request`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.AUDIO, "mp3", displayName = "song.wav"),
            target = target,
            capabilities = capabilities,
            options = ConvertOptions(audioBitrateKbps = 256u),
        )
        assertTrue(request is ConversionRequest.ConvertAudio)
        val audio = request as ConversionRequest.ConvertAudio
        assertEquals("mp3", audio.format)
        assertEquals(256u, audio.options?.bitrateKbps)
        assertNull(audio.quality)
    }

    @Test
    fun `lossless audio target drops rate control`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.AUDIO, "flac", displayName = "song.wav"),
            target = target,
            capabilities = capabilities,
        )
        assertTrue(request is ConversionRequest.ConvertAudio)
        val audio = request as ConversionRequest.ConvertAudio
        assertNull(audio.quality)
        assertNull(audio.options?.bitrateKbps)
        // Default sample rate is Auto (null): the encoder keeps the source rate.
        assertNull(audio.options?.sampleRate)
    }

    @Test
    fun `video to a container is a remux`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mkv"),
            target = target,
            capabilities = capabilities,
        )
        assertTrue(request is ConversionRequest.RemuxVideo)
    }

    @Test
    fun `video overrides become a transcode when an encoder exists`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mp4"),
            target = target,
            capabilities = capabilities,
            options = ConvertOptions(
                videoBitrateKbps = 4_000u,
                videoBackend = "mediacodec",
                videoHwDecode = "mediacodec",
            ),
        )
        assertTrue(request is ConversionRequest.TranscodeVideo)
        val transcode = request as ConversionRequest.TranscodeVideo
        assertNull(transcode.quality)
        // The sheet shows kbps; the FFI contract is bits per second.
        assertEquals(4_000_000u, transcode.vbitrate)
        assertEquals("mediacodec", transcode.backendName)
        assertEquals("mediacodec", transcode.hwdecode)
    }

    @Test
    fun `auto routes to mediacodec only when dynamically supported and servable`() {
        // Slim build: MJPEG cannot be carried by MP4 and no CPU encoder
        // serves H.264, so Auto falls to MediaCodec iff the build supports
        // its video output; otherwise it is a clean preflight refusal.
        val supported = com.fastconv.android.slimCapabilities().copy(
            mediacodecCompiled = true,
            mediacodecVideoOutputSupported = true,
        )
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mp4"),
            target = target,
            capabilities = supported,
            options = ConvertOptions(videoQuality = 70.toUByte()),
        )
        assertTrue(request is ConversionRequest.TranscodeVideo)
        val transcode = request as ConversionRequest.TranscodeVideo
        assertEquals("h264", transcode.vcodec)
        assertEquals("mediacodec", transcode.backendName)

        val unsupported = com.fastconv.android.slimCapabilities().copy(
            mediacodecCompiled = true,
        )
        assertNull(
            ConversionRequestFactory.create(
                job = job(MediaKind.VIDEO, "mp4"),
                target = target,
                capabilities = unsupported,
                options = ConvertOptions(videoQuality = 70.toUByte()),
            ),
        )
    }

    @Test
    fun `auto decode avoids mediacodec when a temporal filter is active`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mp4"),
            target = target,
            capabilities = capabilities,
            options = ConvertOptions(
                videoQuality = 70.toUByte(),
                videoBackend = "mediacodec",
                fx = FxDraft(temporalSpeed = "2.0"),
            ),
        )
        assertTrue(request is ConversionRequest.TranscodeVideo)
        // MediaCodec Surface zero-copy cannot carry a CPU temporal filter.
        assertEquals("cpu", (request as ConversionRequest.TranscodeVideo).hwdecode)
    }

    @Test
    fun `explicit cpu backend never dispatches a mediacodec-only codec`() {
        val supported = com.fastconv.android.slimCapabilities().copy(
            mediacodecCompiled = true,
            mediacodecVideoOutputSupported = true,
        )
        // Slim CPU encodes only MJPEG, which MP4 cannot carry: an explicit
        // CPU backend with Auto codec must refuse in preflight instead of
        // handing H.264 to a CPU encoder this build does not compile.
        assertNull(
            ConversionRequestFactory.create(
                job = job(MediaKind.VIDEO, "mp4"),
                target = target,
                capabilities = supported,
                options = ConvertOptions(videoQuality = 70.toUByte(), videoBackend = "cpu"),
            ),
        )
    }

    @Test
    fun `auto codec falls back to a mediacodec codec the container carries`() {
        val supported = com.fastconv.android.slimCapabilities().copy(
            mediacodecCompiled = true,
            mediacodecVideoOutputSupported = true,
        )
        // WebM's default VP9 is not MediaCodec-servable, but WebM carries AV1:
        // Auto must not refuse while the sheet offers AV1.
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "webm"),
            target = target,
            capabilities = supported,
            options = ConvertOptions(videoQuality = 70.toUByte()),
        )
        assertTrue(request is ConversionRequest.TranscodeVideo)
        val transcode = request as ConversionRequest.TranscodeVideo
        assertEquals("av1", transcode.vcodec)
        assertEquals("mediacodec", transcode.backendName)
    }

    @Test
    fun `video overrides without a compiled encoder are a clean preflight error`() {
        val noEncoder = testCapabilities().copy(videoEncodeCodecs = emptyList())
        val videoJob = job(MediaKind.VIDEO, "mp4")
        val options = ConvertOptions(videoQuality = 70.toUByte(), videoBackend = "nvenc")
        val request = ConversionRequestFactory.create(
            job = videoJob,
            target = target,
            capabilities = noEncoder,
            options = options,
        )
        assertNull(request)
        val error = ConversionRequestFactory.userFacingError(videoJob, noEncoder, options)
        assertTrue(error != null && error.contains("MP4"))
        assertTrue(error!!.contains("MOV"))
    }

    @Test
    fun `slim build picks mjpeg for mov and refuses mp4 with video fx`() {
        val slim = com.fastconv.android.slimCapabilities()
        val fx = ConvertOptions(videoQuality = 70.toUByte())

        val movJob = job(MediaKind.VIDEO, "mov")
        val movRequest = ConversionRequestFactory.create(movJob, target, slim, fx)
        assertTrue(movRequest is ConversionRequest.TranscodeVideo)
        assertEquals("mjpeg", (movRequest as ConversionRequest.TranscodeVideo).vcodec)
        assertNull(ConversionRequestFactory.userFacingError(movJob, slim, fx))

        val mp4Job = job(MediaKind.VIDEO, "mp4")
        assertNull(ConversionRequestFactory.create(mp4Job, target, slim, fx))
        assertTrue(
            ConversionRequestFactory.userFacingError(mp4Job, slim, fx)?.contains("MOV") == true,
        )
    }

    @Test
    fun `a container incompatible user codec is refused at preflight`() {
        val slim = com.fastconv.android.slimCapabilities()
        val mp4Job = job(MediaKind.VIDEO, "mp4")
        val options = ConvertOptions(videoQuality = 70.toUByte(), videoCodec = "mjpeg")
        assertNull(ConversionRequestFactory.create(mp4Job, target, slim, options))
        assertTrue(
            ConversionRequestFactory.userFacingError(mp4Job, slim, options) != null,
        )
    }

    @Test
    fun `full build picks h264 as the mp4 default codec`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mp4"),
            target = target,
            capabilities = capabilities,
            options = ConvertOptions(videoQuality = 70.toUByte()),
        )
        assertEquals("h264", (request as ConversionRequest.TranscodeVideo).vcodec)
    }

    @Test
    fun `video overrides count towards the encoding badge`() {
        val options = ConvertOptions(
            videoQuality = 70.toUByte(),
            videoBackend = "cpu",
            videoHwDecode = "cpu",
        )
        assertEquals(3, options.encodingBadgeCount)
    }

    @Test
    fun `video to an audio format extracts audio`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mp3"),
            target = target,
            capabilities = capabilities,
        )
        assertTrue(request is ConversionRequest.ConvertAudio)
        assertEquals("mp3", (request as ConversionRequest.ConvertAudio).format)
    }

    @Test
    fun `unprobed or unsupported jobs produce no request`() {
        assertNull(
            ConversionRequestFactory.create(
                job(MediaKind.IMAGE, "png", probe = ProbeState.Probing),
                target,
                capabilities,
            ),
        )
        assertNull(ConversionRequestFactory.create(job(null, "png"), target, capabilities))
        assertNull(ConversionRequestFactory.create(job(MediaKind.IMAGE, null), target, capabilities))
    }

    @Test
    fun `explicit target display name is preserved`() {
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.IMAGE, "png", displayName = "photo.jpg"),
            target = MediaRef("content://out/doc", "chosen.png"),
            capabilities = capabilities,
        )
        assertEquals("chosen.png", request?.target?.displayName)
    }

    @Test
    fun `image encode options are filtered strictly per target format`() {
        val all = ConvertOptions(
            tiffCompression = TiffCompression.DEFLATE,
            imageCompressionLevel = CompressionLevel.BEST,
            imageChroma = ChromaSubsampling.YUV444,
        )
        fun imageRequest(
            format: String,
            options: ConvertOptions = all,
        ): ConversionRequest.ConvertImage = ConversionRequestFactory.create(
            job = job(MediaKind.IMAGE, format, displayName = "in.png"),
            target = target,
            capabilities = capabilities,
            options = options,
        ) as ConversionRequest.ConvertImage

        val tiff = imageRequest("tiff")
        assertEquals(TiffCompression.DEFLATE, tiff.imageOptions?.tiffCompression)
        assertEquals(CompressionLevel.BEST, tiff.imageOptions?.compressionLevel)
        assertNull(tiff.imageOptions?.chroma)

        // Deflate-only effort: LZW keeps the compression but drops the effort.
        val tiffLzw = imageRequest("tiff", all.copy(tiffCompression = TiffCompression.LZW))
        assertEquals(TiffCompression.LZW, tiffLzw.imageOptions?.tiffCompression)
        assertNull(tiffLzw.imageOptions?.compressionLevel)

        val png = imageRequest("png")
        assertEquals(CompressionLevel.BEST, png.imageOptions?.compressionLevel)
        assertNull(png.imageOptions?.tiffCompression)
        assertNull(png.imageOptions?.chroma)

        val avif = imageRequest("avif")
        assertEquals(CompressionLevel.BEST, avif.imageOptions?.compressionLevel)
        assertEquals(ChromaSubsampling.YUV444, avif.imageOptions?.chroma)
        assertNull(avif.imageOptions?.tiffCompression)

        val jpeg = imageRequest("jpeg")
        assertNull(jpeg.imageOptions?.compressionLevel)
        assertNull(jpeg.imageOptions?.tiffCompression)
        assertEquals(ChromaSubsampling.YUV444, jpeg.imageOptions?.chroma)

        // No field ever crosses into a format whose encoder rejects it.
        for (format in listOf("heic", "gif", "bmp", "qoi", "ico", "pnm")) {
            assertNull("$format must receive no image options", imageRequest(format).imageOptions)
        }
    }

    @Test
    fun `explicit lossless on a non-lossless format refuses the job`() {
        assertNull(
            ConversionRequestFactory.create(
                job(MediaKind.IMAGE, "jpeg"),
                target,
                capabilities,
                ConvertOptions(lossless = true),
            ),
        )
        assertTrue(
            ConversionRequestFactory.create(
                job(MediaKind.IMAGE, "webp"),
                target,
                capabilities,
                ConvertOptions(lossless = true),
            ) is ConversionRequest.ConvertImage,
        )
    }

    @Test
    fun `alac and aiff audio targets carry no lossy rate control`() {
        val caps = testCapabilities(audioOutputs = listOf("wav", "flac", "alac", "aiff", "m4a"))
        val alac = ConversionRequestFactory.create(
            job = job(MediaKind.AUDIO, "alac", displayName = "song.wav"),
            target = target,
            capabilities = caps,
            options = ConvertOptions(audioQuality = 90.toUByte(), audioBitrateKbps = 320u),
        ) as ConversionRequest.ConvertAudio
        assertNull(alac.quality)
        assertNull(alac.options?.bitrateKbps)

        val aiff = ConversionRequestFactory.create(
            job = job(MediaKind.AUDIO, "aiff", displayName = "song.wav"),
            target = target,
            capabilities = caps,
            options = ConvertOptions(
                audioBitDepth = AudioBitDepth.INT24,
                audioBitrateKbps = 320u,
            ),
        ) as ConversionRequest.ConvertAudio
        assertNull(aiff.quality)
        assertNull(aiff.options?.bitrateKbps)
        assertEquals(AudioBitDepth.INT24, aiff.options?.bitDepth)
    }

    @Test
    fun `retained bit depth is dropped when the resolved codec cannot store it`() {
        val caps = testCapabilities(audioOutputs = listOf("wav", "flac", "alac", "aiff", "m4a"))
        fun bitDepth(format: String, depth: AudioBitDepth): AudioBitDepth? {
            val request = ConversionRequestFactory.create(
                job = job(MediaKind.AUDIO, format, displayName = "song.wav"),
                target = target,
                capabilities = caps,
                options = ConvertOptions(audioBitDepth = depth),
            ) as ConversionRequest.ConvertAudio
            return request.options?.bitDepth
        }
        // ALAC stores 16-bit integers only, FLAC at most 24-bit, MP3 none.
        assertNull(bitDepth("alac", AudioBitDepth.INT24))
        assertNull(bitDepth("flac", AudioBitDepth.INT32))
        assertNull(bitDepth("mp3", AudioBitDepth.INT24))
        // Valid PCM-family depths still reach the encoder.
        assertEquals(AudioBitDepth.INT24, bitDepth("aiff", AudioBitDepth.INT24))
        assertEquals(AudioBitDepth.INT24, bitDepth("flac", AudioBitDepth.INT24))
    }

    @Test
    fun `video to an animated target is always a cpu transcode`() {
        val full = testCapabilities().copy(
            animatedOutputs = listOf("gif", "webp", "apng", "jxl", "avif", "heic"),
        )
        for (format in full.animatedOutputs) {
            val request = ConversionRequestFactory.create(
                job = job(MediaKind.VIDEO, format),
                target = target,
                capabilities = full,
                options = ConvertOptions(videoQuality = 70.toUByte()),
            )
            assertTrue("$format should transcode", request is ConversionRequest.TranscodeVideo)
            val transcode = request as ConversionRequest.TranscodeVideo
            assertNull(transcode.vcodec)
            assertNull(transcode.acodec)
            assertNull(transcode.vbitrate)
            assertEquals(70.toUByte(), transcode.quality)
            assertEquals("cpu", transcode.backendName)
            assertNull(transcode.audioFilter)

            // Animations never remux, even with no video override at all.
            assertTrue(
                ConversionRequestFactory.create(
                    job = job(MediaKind.VIDEO, format),
                    target = target,
                    capabilities = full,
                ) is ConversionRequest.TranscodeVideo,
            )

            // The slim preflight never rejects them for a missing video codec.
            assertNull(
                ConversionRequestFactory.userFacingError(
                    job(MediaKind.VIDEO, format),
                    com.fastconv.android.slimCapabilities()
                        .copy(animatedOutputs = full.animatedOutputs),
                    ConvertOptions(videoQuality = 70.toUByte()),
                ),
            )
        }
    }

    @Test
    fun `alac output name keeps the mp4 extension Android understands`() {
        assertEquals(
            "song.m4a",
            ConversionRequestFactory.outputName(
                job(MediaKind.AUDIO, "alac", displayName = "song.wav"),
                "alac",
            ),
        )
        assertEquals(
            "photo.png",
            ConversionRequestFactory.outputName(
                job(MediaKind.IMAGE, "png", displayName = "photo.jpg"),
                "png",
            ),
        )
    }
}
