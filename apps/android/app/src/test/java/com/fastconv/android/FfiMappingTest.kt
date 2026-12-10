package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import uniffi.fastconv_ffi.FfiAudioBitDepth

class FfiMappingTest {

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
}
