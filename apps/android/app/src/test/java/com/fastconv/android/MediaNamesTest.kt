package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MediaNamesTest {

    @Test
    fun `plain names are preserved`() {
        assertEquals("clip.mp4", sanitizeDisplayName("clip.mp4", "media"))
        assertEquals("my file_name-1.png", sanitizeDisplayName("my file_name-1.png", "media"))
    }

    @Test
    fun `path components are stripped`() {
        assertEquals("evil.png", sanitizeDisplayName("../../evil.png", "media"))
        assertEquals("evil.png", sanitizeDisplayName("dir\\sub/evil.png", "media"))
    }

    @Test
    fun `unsafe characters are replaced`() {
        assertEquals("a_b_c", sanitizeDisplayName("a:b*c", "media"))
        assertEquals("a_b", sanitizeDisplayName("a\nb", "media"))
    }

    @Test
    fun `dot only names fall back`() {
        assertEquals("media", sanitizeDisplayName("..", "media"))
        assertEquals("media", sanitizeDisplayName(".", "media"))
        assertEquals("media", sanitizeDisplayName("", "media"))
        assertEquals("media", sanitizeDisplayName(null, "media"))
    }

    @Test
    fun `long names are bounded`() {
        val long = "x".repeat(500) + ".png"
        val sanitized = sanitizeDisplayName(long, "media")
        assertEquals(MAX_DISPLAY_NAME_LENGTH, sanitized.length)
    }

    @Test
    fun `long names keep their extension`() {
        val sanitized = sanitizeDisplayName("x".repeat(297) + ".png", "media")
        assertEquals(MAX_DISPLAY_NAME_LENGTH, sanitized.length)
        assertTrue(sanitized.endsWith(".png"))
    }

    @Test
    fun `long names without an extension are simply truncated`() {
        val sanitized = sanitizeDisplayName("y".repeat(200), "media")
        assertEquals(MAX_DISPLAY_NAME_LENGTH, sanitized.length)
        assertEquals("y".repeat(MAX_DISPLAY_NAME_LENGTH), sanitized)
    }

    @Test
    fun `format display names cover common aliases`() {
        assertEquals("TIFF", formatDisplayName("tif"))
        assertEquals("TIFF", formatDisplayName("tiff"))
        assertEquals("HEIF", formatDisplayName("heif"))
        assertEquals("ICO", formatDisplayName("ico"))
        assertEquals("AIFF", formatDisplayName("aif"))
        assertEquals("VP8", formatDisplayName("vp8"))
        assertEquals("APNG", formatDisplayName("apng"))
        assertEquals("XYZ", formatDisplayName("xyz"))
    }

    @Test
    fun `mime types resolve from format or extension`() {
        assertEquals("image/png", mimeTypeFor("png", "whatever"))
        assertEquals("image/jpeg", mimeTypeFor("jpeg", "whatever"))
        assertEquals("video/mp4", mimeTypeFor(null, "movie.MP4"))
        assertEquals("audio/wav", mimeTypeFor(null, "song.wav"))
        assertEquals("application/octet-stream", mimeTypeFor(null, "mystery"))
        assertEquals("application/octet-stream", mimeTypeFor(null, "no-extension"))
    }

    @Test
    fun `aiff and alac route to known audio mime types`() {
        assertEquals("audio/aiff", mimeTypeFor(null, "song.aif"))
        assertEquals("audio/aiff", mimeTypeFor("aiff", "song"))
        assertEquals("audio/mp4", mimeTypeFor("alac", "song.alac"))
        assertEquals("audio/mp4", mimeTypeFor(null, "song.m4a"))
    }

    @Test
    fun `qoi and pnm stay octet-stream so MediaStore routes them to downloads`() {
        // An unrecognized image/* MIME is rejected by Android's MediaProvider;
        // octet-stream lands in Downloads instead of failing the write-back.
        assertEquals("application/octet-stream", mimeTypeFor("qoi", "frame.qoi"))
        assertEquals("application/octet-stream", mimeTypeFor("pnm", "frame.pnm"))
    }
}
