package com.fastconv.android

import com.fastconv.android.ui.convert.ConvertOptions
import com.fastconv.android.ui.convert.decodeConvertOptions
import com.fastconv.android.ui.convert.encodeForDraft
import com.fastconv.android.ui.convert.toConvertOptions
import com.fastconv.android.ui.convert.toOptionsDraft
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.ImageFormatCapabilities
import com.fastconv.android.ui.sheets.OptionsDraft
import com.fastconv.android.ui.sheets.OptionsTarget
import com.fastconv.android.ui.sheets.OptionsValidationIssue
import com.fastconv.android.ui.sheets.RateControlMode
import com.fastconv.android.ui.sheets.TargetFormats
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OptionsDraftTest {

    private val capabilities = testCapabilities()

    @Test
    fun `defaults are valid for every family`() {
        val issues = OptionsDraft().validationIssues(
            capabilities,
            OptionsTarget.entries.toSet(),
        )
        assertTrue(issues.toString(), issues.isEmpty())
    }

    @Test
    fun `quality and bitrate are bounded`() {
        assertTrue(
            OptionsDraft(imageQuality = 0u)
                .validationIssues(capabilities, setOf(OptionsTarget.IMAGE))
                .any { it is OptionsValidationIssue.QualityOutOfRange },
        )
        assertTrue(
            OptionsDraft(imageQuality = 101u)
                .validationIssues(capabilities, setOf(OptionsTarget.IMAGE))
                .any { it is OptionsValidationIssue.QualityOutOfRange },
        )
        assertTrue(
            OptionsDraft(audioRateControl = RateControlMode.Bitrate(7u))
                .validationIssues(capabilities, setOf(OptionsTarget.AUDIO))
                .any { it is OptionsValidationIssue.BitrateOutOfRange },
        )
        assertTrue(
            OptionsDraft(videoRateControl = RateControlMode.Bitrate(0u))
                .validationIssues(capabilities, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.BitrateOutOfRange },
        )
    }

    @Test
    fun `rate control is exactly one mode when projected`() {
        val base = ConvertOptions(
            audioQuality = 77u,
            audioBitrateKbps = null,
            videoQuality = 66u,
            videoBitrateKbps = null,
        )
        val bitrate = base.toOptionsDraft()
            .copy(
                audioRateControl = RateControlMode.Bitrate(256u),
                videoRateControl = RateControlMode.Bitrate(4_000u),
            )
            .toConvertOptions(base)
        assertEquals(256u, bitrate.audioBitrateKbps)
        assertNull(bitrate.audioQuality)
        assertEquals(4_000u, bitrate.videoBitrateKbps)
        assertNull(bitrate.videoQuality)

        val quality = bitrate.toOptionsDraft()
            .copy(
                audioRateControl = RateControlMode.Quality(60u),
                videoRateControl = RateControlMode.Quality(50u),
            )
            .toConvertOptions(bitrate)
        assertEquals(60u.toUByte(), quality.audioQuality)
        assertNull(quality.audioBitrateKbps)
        assertEquals(50u.toUByte(), quality.videoQuality)
        assertNull(quality.videoBitrateKbps)
    }

    @Test
    fun `mediacodec is kept and reported never rewritten`() {
        val draft = OptionsDraft(videoBackend = EncodeBackend.MediaCodec)
        assertEquals("mediacodec", draft.videoBackend.backendName)
        assertTrue(
            draft.validationIssues(capabilities, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.MediaCodecUnavailable },
        )
        assertFalse(draft.mediaCodecAvailable(capabilities))

        val supported = capabilities.copy(
            mediacodecCompiled = true,
            mediacodecVideoOutputSupported = true,
        )
        // MediaCodec needs an explicit codec it can serve.
        assertFalse(draft.mediaCodecAvailable(supported))
        assertTrue(
            draft.validationIssues(supported, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.MediaCodecUnavailable },
        )

        // With a servable codec the hardware choice is valid ...
        val servable = draft.copy(videoCodec = "h264")
        assertTrue(servable.mediaCodecAvailable(supported))
        assertFalse(
            servable.validationIssues(supported, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.MediaCodecUnavailable },
        )
        // ... and survives a capable build unchanged.
        assertEquals("mediacodec", servable.videoBackend.backendName)
    }

    @Test
    fun `mediacodec codecs are selectable only when video output is supported`() {
        val slim = com.fastconv.android.slimCapabilities()
        assertEquals(listOf("mjpeg"), OptionsDraft.selectableVideoCodecs(slim))

        val supported = slim.copy(
            mediacodecCompiled = true,
            mediacodecVideoOutputSupported = true,
        )
        val selectable = OptionsDraft.selectableVideoCodecs(supported)
        assertTrue(selectable.containsAll(listOf("mjpeg", "h264", "hevc", "av1")))

        // A compiled backend alone never offers hardware-only codecs.
        val compiledOnly = slim.copy(mediacodecCompiled = true)
        assertEquals(listOf("mjpeg"), OptionsDraft.selectableVideoCodecs(compiledOnly))
        // Nor does a reported video-output capability without the backend.
        val supportedOnly = slim.copy(mediacodecVideoOutputSupported = true)
        assertEquals(listOf("mjpeg"), OptionsDraft.selectableVideoCodecs(supportedOnly))
    }

    @Test
    fun `auto backend survives a no-op sheet apply`() {
        val base = ConvertOptions(videoBackend = "auto")
        assertEquals("auto", base.toOptionsDraft().toConvertOptions(base).videoBackend)
    }

    @Test
    fun `mediacodec is never silently rewritten by the sheet`() {
        val base = ConvertOptions(videoBackend = "mediacodec")
        assertEquals("mediacodec", base.toOptionsDraft().toConvertOptions(base).videoBackend)
    }

    @Test
    fun `zero audio bitrate on the video section is rejected`() {
        assertTrue(
            OptionsDraft(videoAudioBitrateKbps = 0u)
                .validationIssues(capabilities, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.BitrateOutOfRange && it.kbps == 0u },
        )
        assertTrue(
            OptionsDraft(videoAudioBitrateKbps = 192u)
                .validationIssues(capabilities, setOf(OptionsTarget.VIDEO))
                .isEmpty(),
        )
    }

    @Test
    fun `codecs must be compiled and gate mediacodec`() {
        assertTrue(
            OptionsDraft(audioCodec = "not-a-codec")
                .validationIssues(capabilities, setOf(OptionsTarget.AUDIO))
                .any { it is OptionsValidationIssue.CodecNotCompiled },
        )
        assertTrue(
            OptionsDraft(videoCodec = "not-a-codec")
                .validationIssues(capabilities, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.CodecNotCompiled },
        )
        assertTrue(
            OptionsDraft(videoCodec = "not-a-codec", videoBackend = EncodeBackend.MediaCodec)
                .validationIssues(
                    capabilities.copy(
                        mediacodecCompiled = true,
                        mediacodecVideoOutputSupported = true,
                    ),
                    setOf(OptionsTarget.VIDEO),
                )
                .any { it is OptionsValidationIssue.MediaCodecUnavailable },
        )
    }

    @Test
    fun `channels and sample rates are validated`() {
        assertTrue(
            OptionsDraft(audioChannels = 9u.toUShort())
                .validationIssues(capabilities, setOf(OptionsTarget.AUDIO))
                .any { it is OptionsValidationIssue.ChannelsInvalid },
        )
        assertTrue(
            OptionsDraft(audioSampleRate = 0u)
                .validationIssues(capabilities, setOf(OptionsTarget.AUDIO))
                .any { it is OptionsValidationIssue.SampleRateInvalid },
        )
    }

    @Test
    fun `convert options project through the draft without loss`() {
        val options = ConvertOptions(
            imageQuality = 71u,
            lossless = true,
            imageCompressionLevel = CompressionLevel.BEST,
            tiffCompression = TiffCompression.PACKBITS,
            imageChroma = ChromaSubsampling.YUV420,
            audioQuality = null,
            audioBitrateKbps = 320u,
            audioSampleRate = 44_100u,
            audioChannels = 2u,
            audioBitDepth = AudioBitDepth.INT24,
            audioTrackIndex = 1u,
            videoQuality = null,
            videoBitrateKbps = 5_000u,
            videoBackend = "mediacodec",
            videoHwDecode = "mediacodec",
            videoCodec = "h264",
        )
        val projected = options.toOptionsDraft().toConvertOptions(options)
        assertEquals(options.imageQuality, projected.imageQuality)
        assertEquals(options.lossless, projected.lossless)
        assertEquals(options.imageCompressionLevel, projected.imageCompressionLevel)
        assertEquals(options.tiffCompression, projected.tiffCompression)
        assertEquals(options.imageChroma, projected.imageChroma)
        assertEquals(options.audioBitrateKbps, projected.audioBitrateKbps)
        assertNull(projected.audioQuality)
        assertEquals(options.audioSampleRate, projected.audioSampleRate)
        assertEquals(options.audioChannels, projected.audioChannels)
        assertEquals(options.audioBitDepth, projected.audioBitDepth)
        assertEquals(options.audioTrackIndex, projected.audioTrackIndex)
        assertEquals(options.videoBitrateKbps, projected.videoBitrateKbps)
        assertNull(projected.videoQuality)
        assertEquals("mediacodec", projected.videoBackend)
        assertEquals(options.videoCodec, projected.videoCodec)
    }

    @Test
    fun `image capability table gates every control`() {
        // A single concrete target shows exactly its own controls.
        assertFalse(OptionsDraft.imageShowsQuality(setOf("png")))
        assertFalse(OptionsDraft.imageShowsLossless(setOf("png")))
        assertTrue(OptionsDraft.imageAllLosslessOnly(setOf("png")))
        assertTrue(OptionsDraft.imageShowsCompressionLevel(setOf("png"), null))
        assertFalse(OptionsDraft.imageShowsChroma(setOf("png")))

        assertTrue(OptionsDraft.imageShowsQuality(setOf("webp")))
        assertTrue(OptionsDraft.imageShowsLossless(setOf("webp")))

        assertTrue(OptionsDraft.imageShowsQuality(setOf("avif")))
        assertFalse(OptionsDraft.imageShowsLossless(setOf("avif")))
        assertTrue(OptionsDraft.imageShowsChroma(setOf("avif")))

        assertTrue(OptionsDraft.imageShowsQuality(setOf("jpeg")))
        assertFalse(OptionsDraft.imageShowsLossless(setOf("jpeg")))
        assertTrue(OptionsDraft.imageShowsChroma(setOf("jpeg")))

        assertTrue(OptionsDraft.imageShowsQuality(setOf("heic")))
        assertFalse(OptionsDraft.imageShowsCompressionLevel(setOf("heic"), null))

        assertTrue(OptionsDraft.imageShowsTiffCompression(setOf("tiff")))
        assertFalse(OptionsDraft.imageShowsTiffCompression(setOf("png")))
        assertTrue(OptionsDraft.imageAllIndexed(setOf("gif")))
        assertFalse(OptionsDraft.imageShowsQuality(setOf("gif")))
        assertFalse(OptionsDraft.imageShowsLossless(setOf("gif")))

        // An empty target set keeps the standard quality/lossless controls.
        assertTrue(OptionsDraft.imageShowsQuality(emptySet()))
        assertTrue(OptionsDraft.imageShowsLossless(emptySet()))
        assertFalse(OptionsDraft.imageShowsTiffCompression(emptySet()))
    }

    @Test
    fun `tiff effort is only offered for deflate or auto`() {
        assertTrue(OptionsDraft.imageShowsCompressionLevel(setOf("tiff"), null))
        assertTrue(
            OptionsDraft.imageShowsCompressionLevel(setOf("tiff"), TiffCompression.DEFLATE),
        )
        for (blocked in listOf(
            TiffCompression.LZW,
            TiffCompression.PACKBITS,
            TiffCompression.NONE,
        )) {
            assertFalse(OptionsDraft.imageShowsCompressionLevel(setOf("tiff"), blocked))
        }
        // A PNG target still takes effort even when TIFF is LZW-compressed.
        assertTrue(
            OptionsDraft.imageShowsCompressionLevel(
                setOf("tiff", "png"),
                TiffCompression.LZW,
            ),
        )
    }

    @Test
    fun `lossless validation comes from the capability table`() {
        assertTrue(OptionsDraft.imageRejectsLossless("gif"))
        assertTrue(OptionsDraft.imageRejectsLossless("jpeg"))
        assertTrue(OptionsDraft.imageRejectsLossless("avif"))
        assertTrue(OptionsDraft.imageRejectsLossless("heic"))
        assertFalse(OptionsDraft.imageRejectsLossless("webp"))
        assertFalse(OptionsDraft.imageRejectsLossless("png"))
        assertEquals(
            ImageFormatCapabilities.of("tiff"),
            ImageFormatCapabilities.of("tif"),
        )
        assertEquals(
            ImageFormatCapabilities.of("jpeg"),
            ImageFormatCapabilities.of("jpg"),
        )
    }

    @Test
    fun `audio matrices follow compiled capabilities`() {
        val full = testCapabilities(audioOutputs = listOf("wav", "flac", "alac", "aiff", "m4a"))
        assertEquals(setOf("alac"), OptionsDraft.audioCodecsFor(setOf("alac"), full).toSet())
        assertTrue("alac" in OptionsDraft.audioCodecsFor(setOf("m4a"), full))
        assertEquals("alac", OptionsDraft.defaultAudioCodec("alac"))
        assertEquals("pcm", OptionsDraft.defaultAudioCodec("aiff"))
        assertEquals("aac", OptionsDraft.defaultAudioCodec("m4a"))

        // Slim build: no ALAC output means no ALAC codec chip anywhere.
        val slim = testCapabilities(audioOutputs = listOf("wav", "m4a"))
        assertFalse("alac" in OptionsDraft.audioCodecsFor(setOf("m4a"), slim))

        assertTrue(OptionsDraft.audioIsLossless(null, setOf("alac")))
        assertTrue(OptionsDraft.audioIsLossless(null, setOf("aiff")))
        assertTrue(OptionsDraft.audioIsLossless("flac", emptySet()))
        assertTrue(OptionsDraft.audioIsLossless("alac", emptySet()))
        assertFalse(OptionsDraft.audioIsLossless("mp3", emptySet()))
        assertFalse(OptionsDraft.audioIsLossless(null, setOf("wav", "mp3")))

        assertTrue(OptionsDraft.audioSupportsBitDepth("alac", emptySet()))
        assertTrue(OptionsDraft.audioSupportsBitDepth(null, setOf("aiff")))
        assertTrue(OptionsDraft.audioSupportsBitDepth("flac", emptySet()))
        assertFalse(OptionsDraft.audioSupportsBitDepth("opus", emptySet()))
    }

    @Test
    fun `bit depth choices follow the resolved codec`() {
        // ALAC is wired for 16-bit integer samples only.
        assertEquals(
            listOf(null, AudioBitDepth.INT16),
            OptionsDraft.audioBitDepthChoices("alac", emptySet()),
        )
        // FLAC stores at most 24-bit integers.
        assertEquals(
            listOf(null, AudioBitDepth.INT8, AudioBitDepth.INT16, AudioBitDepth.INT24),
            OptionsDraft.audioBitDepthChoices("flac", emptySet()),
        )
        // PCM accepts every depth.
        assertEquals(
            listOf<AudioBitDepth?>(null) + AudioBitDepth.entries,
            OptionsDraft.audioBitDepthChoices("pcm", emptySet()),
        )
        // Lossy encoders take no explicit depth.
        assertEquals(
            listOf<AudioBitDepth?>(null),
            OptionsDraft.audioBitDepthChoices("mp3", emptySet()),
        )
        // Auto resolves the container default: alac to ALAC (16-bit only).
        assertEquals(
            listOf(null, AudioBitDepth.INT16),
            OptionsDraft.audioBitDepthChoices(null, setOf("alac")),
        )
        // A mixed batch intersects the choices, independent of target order.
        for (containers in listOf(
            linkedSetOf("wav", "alac"),
            linkedSetOf("alac", "wav"),
        )) {
            assertEquals(
                listOf(null, AudioBitDepth.INT16),
                OptionsDraft.audioBitDepthChoices(null, containers),
            )
        }
    }

    @Test
    fun `animation targets ignore retained codec and backend settings`() {
        val caps = testCapabilities()
        val retained = OptionsDraft(videoCodec = "h264", videoAudioCodec = "aac")
        // Those settings are hidden for an animated target and the request
        // discards them, so they must not block Apply.
        assertTrue(
            retained
                .validationIssues(
                    caps,
                    setOf(OptionsTarget.VIDEO),
                    TargetFormats(video = setOf("gif")),
                )
                .isEmpty(),
        )
        // A real container still validates them normally.
        assertTrue(
            retained
                .validationIssues(
                    caps,
                    setOf(OptionsTarget.VIDEO),
                    TargetFormats(video = setOf("mp4")),
                )
                .isEmpty(),
        )

        // An unavailable retained backend is likewise ignored for animation
        // but still reported for a real container.
        val hardware = OptionsDraft(videoCodec = "h264", videoBackend = EncodeBackend.MediaCodec)
        assertTrue(
            hardware
                .validationIssues(
                    caps,
                    setOf(OptionsTarget.VIDEO),
                    TargetFormats(video = setOf("gif")),
                )
                .isEmpty(),
        )
        assertFalse(
            hardware
                .validationIssues(
                    caps,
                    setOf(OptionsTarget.VIDEO),
                    TargetFormats(video = setOf("mp4")),
                )
                .isEmpty(),
        )
    }

    @Test
    fun `options saver round-trips the image extras`() {
        val draft = OptionsDraft(
            imageCompressionLevel = CompressionLevel.BEST,
            tiffCompression = TiffCompression.PACKBITS,
            imageChroma = ChromaSubsampling.YUV444,
        )
        val scope = object : androidx.compose.runtime.saveable.SaverScope {
            override fun canBeSaved(value: Any): Boolean = true
        }
        val saved = with(OptionsDraft.Saver) { scope.save(draft) }
        assertEquals(draft, OptionsDraft.Saver.restore(requireNotNull(saved)))

        // A saved list from before the image extras existed (15 legacy
        // entries) restores Auto defaults while keeping the legacy fields.
        val legacy = requireNotNull(saved as List<*>).take(15)
        val restored = requireNotNull(OptionsDraft.Saver.restore(legacy))
        assertNull(restored.imageCompressionLevel)
        assertNull(restored.tiffCompression)
        assertNull(restored.imageChroma)
    }

    @Test
    fun `image extras survive the draft codec and legacy drafts stay readable`() {
        val options = ConvertOptions(
            imageCompressionLevel = CompressionLevel.BEST,
            tiffCompression = TiffCompression.LZW,
            imageChroma = ChromaSubsampling.YUV420,
        )
        assertEquals(options, decodeConvertOptions(options.encodeForDraft()))

        // A 19-field payload written before the extras existed.
        val legacy = com.fastconv.android.data.DraftFieldCodec.encode(
            listOf(
                "82", "false", null, null, null, null, null, null, null, null, null,
                "auto", "auto", null, null, null, null, null, "",
            ),
        )
        assertEquals(ConvertOptions(), decodeConvertOptions(legacy))
    }
}
