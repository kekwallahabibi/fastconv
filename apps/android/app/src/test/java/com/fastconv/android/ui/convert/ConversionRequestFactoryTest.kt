package com.fastconv.android.ui.convert

import com.fastconv.android.ConversionRequest
import com.fastconv.android.MediaRef
import com.fastconv.android.testCapabilities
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
        probe: ProbeState = ProbeState.Ready,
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
        assertEquals(48_000u, audio.options?.sampleRate)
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
    fun `video overrides stay a remux without a compiled encoder`() {
        val noEncoder = testCapabilities().copy(videoEncodeCodecs = emptyList())
        val request = ConversionRequestFactory.create(
            job = job(MediaKind.VIDEO, "mp4"),
            target = target,
            capabilities = noEncoder,
            options = ConvertOptions(videoQuality = 70.toUByte(), videoBackend = "nvenc"),
        )
        assertTrue(request is ConversionRequest.RemuxVideo)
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
}
