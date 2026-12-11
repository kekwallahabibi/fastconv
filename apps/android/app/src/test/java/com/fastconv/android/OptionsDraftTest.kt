package com.fastconv.android

import com.fastconv.android.ui.convert.ConvertOptions
import com.fastconv.android.ui.convert.toConvertOptions
import com.fastconv.android.ui.convert.toOptionsDraft
import com.fastconv.android.ui.sheets.EncodeBackend
import com.fastconv.android.ui.sheets.OptionsDraft
import com.fastconv.android.ui.sheets.OptionsTarget
import com.fastconv.android.ui.sheets.OptionsValidationIssue
import com.fastconv.android.ui.sheets.RateControlMode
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

        val compiled = capabilities.copy(mediacodecCompiled = true)
        // MediaCodec needs an explicit codec it can serve, and video output
        // muxing is not implemented yet, so it stays explained-but-blocked.
        val servable = draft.copy(videoCodec = "h264")
        assertTrue(
            servable.validationIssues(compiled, setOf(OptionsTarget.VIDEO))
                .any { it is OptionsValidationIssue.MediaCodecUnavailable },
        )
        assertFalse(servable.mediaCodecAvailable(compiled))
        // The explicit hardware choice survives a capable build unchanged.
        assertEquals("mediacodec", servable.videoBackend.backendName)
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
                    capabilities.copy(mediacodecCompiled = true),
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
}
