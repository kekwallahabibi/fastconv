package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.fastconv_ffi.FfiResourceBudget

class SafRoutingPolicyTest {

    private val source = MediaRef("content://src/in", "input.bin")
    private val target = MediaRef("content://dst/out", "output.bin")

    private fun audio(
        format: String? = null,
        targetName: String = "output.bin",
        trackIndex: UInt? = null,
    ) = ConversionRequest.ConvertAudio(
        source = source,
        target = target.copy(displayName = targetName),
        format = format,
        options = trackIndex?.let { AudioOptions(trackIndex = it) },
    )

    @Test
    fun `image conversion uses direct descriptors`() {
        assertEquals(
            IoRoutingDecision.DirectFd,
            SafRoutingPolicy.decide(ConversionRequest.ConvertImage(source, target)),
        )
    }

    @Test
    fun `remux uses direct descriptors`() {
        assertEquals(
            IoRoutingDecision.DirectFd,
            SafRoutingPolicy.decide(ConversionRequest.RemuxVideo(source, target)),
        )
    }

    @Test
    fun `probe uses direct descriptors`() {
        assertEquals(IoRoutingDecision.DirectFd, SafRoutingPolicy.decideProbe())
    }

    @Test
    fun `audio to wav without options uses direct descriptors`() {
        assertEquals(IoRoutingDecision.DirectFd, SafRoutingPolicy.decide(audio(format = "wav")))
    }

    @Test
    fun `audio to WAV with track zero uses direct descriptors`() {
        assertEquals(
            IoRoutingDecision.DirectFd,
            SafRoutingPolicy.decide(audio(format = "WAV", trackIndex = 0u)),
        )
    }

    @Test
    fun `audio to wav inferred from extension uses direct descriptors`() {
        assertEquals(
            IoRoutingDecision.DirectFd,
            SafRoutingPolicy.decide(audio(format = null, targetName = "song.wav")),
        )
    }

    @Test
    fun `audio to wave alias uses direct descriptors`() {
        assertEquals(
            IoRoutingDecision.DirectFd,
            SafRoutingPolicy.decide(audio(format = ".wave")),
        )
    }

    @Test
    fun `audio to wav with non zero track is staged`() {
        assertEquals(
            IoRoutingDecision.StagedFile,
            SafRoutingPolicy.decide(audio(format = "wav", trackIndex = 2u)),
        )
    }

    @Test
    fun `audio to non wav is staged`() {
        for (format in listOf("flac", "mp3", "opus", "aac", "m4a")) {
            assertEquals(
                "format=$format",
                IoRoutingDecision.StagedFile,
                SafRoutingPolicy.decide(audio(format = format)),
            )
        }
    }

    @Test
    fun `audio with unknown container is staged`() {
        assertEquals(
            IoRoutingDecision.StagedFile,
            SafRoutingPolicy.decide(audio(format = null, targetName = "output.bin")),
        )
    }

    @Test
    fun `video transcode is staged`() {
        assertEquals(
            IoRoutingDecision.StagedFile,
            SafRoutingPolicy.decide(ConversionRequest.TranscodeVideo(source, target)),
        )
    }

    @Test
    fun `frame extraction stages a directory`() {
        assertEquals(
            IoRoutingDecision.StagedDirectory,
            SafRoutingPolicy.decide(ConversionRequest.ExtractFrames(source, target)),
        )
    }

    @Test
    fun `stacking stages multiple inputs`() {
        assertEquals(
            IoRoutingDecision.StagedMultiInput,
            SafRoutingPolicy.decide(
                ConversionRequest.StackImages(listOf(source, target), target),
            ),
        )
    }

    @Test
    fun `audio format resolution prefers the explicit format`() {
        assertEquals("wav", SafRoutingPolicy.resolveAudioFormat(audio(format = "WAV", targetName = "x.flac")))
        assertEquals("flac", SafRoutingPolicy.resolveAudioFormat(audio(format = ".flac", targetName = "x.wav")))
        assertEquals("wav", SafRoutingPolicy.resolveAudioFormat(audio(format = null, targetName = "x.wav")))
        assertNull(SafRoutingPolicy.resolveAudioFormat(audio(format = null, targetName = "noext")))
    }

    @Test
    fun `wav detection is case insensitive and extension aware`() {
        assertTrue(SafRoutingPolicy.isWavTarget(audio(format = "WAV")))
        assertTrue(SafRoutingPolicy.isWavTarget(audio(format = null, targetName = "song.Wav")))
        assertFalse(SafRoutingPolicy.isWavTarget(audio(format = "flac")))
    }

    @Test
    fun `wave aliases canonicalize to wav for routing and execution`() {
        assertEquals("wav", SafRoutingPolicy.canonicalAudioFormat("WAVE"))
        assertEquals("wav", SafRoutingPolicy.canonicalAudioFormat(".wave"))
        assertEquals("wav", SafRoutingPolicy.resolveAudioFormat(audio(format = null, targetName = "x.wave")))
        assertNull(SafRoutingPolicy.canonicalAudioFormat("  "))
    }
}
