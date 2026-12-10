package com.fastconv.android

import org.junit.Assert.assertEquals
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
    fun `mime types resolve from format or extension`() {
        assertEquals("image/png", mimeTypeFor("png", "whatever"))
        assertEquals("image/jpeg", mimeTypeFor("jpeg", "whatever"))
        assertEquals("video/mp4", mimeTypeFor(null, "movie.MP4"))
        assertEquals("audio/wav", mimeTypeFor(null, "song.wav"))
        assertEquals("application/octet-stream", mimeTypeFor(null, "mystery"))
        assertEquals("application/octet-stream", mimeTypeFor(null, "no-extension"))
    }
}
