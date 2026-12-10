package com.fastconv.android.ui.convert

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MediaIntakeTest {

    @Test
    fun `share send extracts the single stream`() {
        val media = ShareIntentExtractor.extract(
            SharePayload(
                action = ShareIntentExtractor.ACTION_SEND,
                mimeType = "image/*",
                streamUri = "content://doc/photo.png",
            ),
        )
        assertEquals(listOf("content://doc/photo.png"), media.map { it.uri })
    }

    @Test
    fun `share send multiple extracts every stream in order`() {
        val media = ShareIntentExtractor.extract(
            SharePayload(
                action = ShareIntentExtractor.ACTION_SEND_MULTIPLE,
                mimeType = "video/*",
                streamUris = listOf("content://doc/a.mp4", "content://doc/b.mp4"),
            ),
        )
        assertEquals(listOf("content://doc/a.mp4", "content://doc/b.mp4"), media.map { it.uri })
    }

    @Test
    fun `clip data is the fallback when extras are absent`() {
        val media = ShareIntentExtractor.extract(
            SharePayload(
                action = ShareIntentExtractor.ACTION_SEND_MULTIPLE,
                mimeType = "audio/*",
                clipUris = listOf("content://doc/a.flac", "content://doc/b.flac"),
            ),
        )
        assertEquals(listOf("content://doc/a.flac", "content://doc/b.flac"), media.map { it.uri })
    }

    @Test
    fun `extras win over clip data`() {
        val media = ShareIntentExtractor.extract(
            SharePayload(
                action = ShareIntentExtractor.ACTION_SEND,
                mimeType = "image/*",
                streamUri = "content://doc/stream.png",
                clipUris = listOf("content://doc/clip.png"),
            ),
        )
        assertEquals(listOf("content://doc/stream.png"), media.map { it.uri })
    }

    @Test
    fun `unsupported mime types and actions are ignored`() {
        assertTrue(
            ShareIntentExtractor.extract(
                SharePayload(
                    action = ShareIntentExtractor.ACTION_SEND,
                    mimeType = "text/plain",
                    streamUri = "content://doc/note.txt",
                ),
            ).isEmpty(),
        )
        assertTrue(
            ShareIntentExtractor.extract(
                SharePayload(
                    action = "android.intent.action.MAIN",
                    mimeType = "image/*",
                    streamUri = "content://doc/photo.png",
                ),
            ).isEmpty(),
        )
        assertTrue(
            ShareIntentExtractor.extract(
                SharePayload(action = ShareIntentExtractor.ACTION_SEND, mimeType = "image/*"),
            ).isEmpty(),
        )
    }

    @Test
    fun `wildcard mime type accepts any document`() {
        val media = ShareIntentExtractor.extract(
            SharePayload(
                action = ShareIntentExtractor.ACTION_SEND,
                mimeType = "*/*",
                streamUri = "content://doc/unknown.bin",
            ),
        )
        assertEquals(1, media.size)
    }

    @Test
    fun `duplicate share uris are collapsed`() {
        val media = ShareIntentExtractor.extract(
            SharePayload(
                action = ShareIntentExtractor.ACTION_SEND_MULTIPLE,
                mimeType = "image/*",
                streamUris = listOf("content://doc/a.png", "content://doc/a.png", "content://doc/b.png"),
            ),
        )
        assertEquals(listOf("content://doc/a.png", "content://doc/b.png"), media.map { it.uri })
    }

    @Test
    fun `planner deduplicates against the queue using document identity`() {
        val existing = listOf("content://provider/tree/root/document/primary%3AMovies%2Fclip.mp4")
        val candidates = listOf(
            IntakeMedia("content://provider/document/primary%3AMovies%2Fclip.mp4"),
            IntakeMedia("content://provider/document/primary%3AMovies%2Fother.mp4"),
            IntakeMedia("content://provider/document/primary%3AMovies%2Fother.mp4"),
            IntakeMedia(""),
        )
        val accepted = MediaIntakePlanner.accept(candidates, existing)
        assertEquals(
            listOf("content://provider/document/primary%3AMovies%2Fother.mp4"),
            accepted.map { it.uri },
        )
    }
}
