package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SafTargetRoutingTest {

    private val source = MediaRef("content://src/in.png", "in.png")

    private fun image(target: String) = ConversionRequest.ConvertImage(
        source = source,
        target = MediaRef(target),
    )

    private fun remux(target: String) = ConversionRequest.RemuxVideo(
        source = source,
        target = MediaRef(target),
    )

    private fun wavAudio(target: String) = ConversionRequest.ConvertAudio(
        source = source,
        target = MediaRef(target),
        format = "wav",
    )

    @Test
    fun `media store collections are recognized`() {
        assertTrue(SafRoutingPolicy.isMediaStoreCollection("content://media/external/images/media"))
        assertTrue(SafRoutingPolicy.isMediaStoreCollection("content://media/external/downloads"))
        assertTrue(SafRoutingPolicy.isMediaStoreCollection("content://media/external/video/media"))
        assertFalse(SafRoutingPolicy.isMediaStoreCollection("content://media/external/images/media/42"))
        assertFalse(SafRoutingPolicy.isMediaStoreCollection("content://com.example.provider/document/1"))
        assertFalse(SafRoutingPolicy.isMediaStoreCollection("file:///tmp/out.png"))
    }

    @Test
    fun `tree uris are recognized`() {
        assertTrue(
            SafRoutingPolicy.isTreeUri(
                "content://com.android.externalstorage.documents/tree/primary%3APictures",
            ),
        )
        assertFalse(
            SafRoutingPolicy.isTreeUri(
                "content://com.android.externalstorage.documents/document/primary%3APictures%2Fa.png",
            ),
        )
    }

    @Test
    fun `a document inside a tree is not a tree uri`() {
        assertTrue(
            SafRoutingPolicy.isTreeUri(
                "content://authority/tree/primary%3ADownloads",
            ),
        )
        assertFalse(
            SafRoutingPolicy.isTreeUri(
                "content://authority/tree/primary%3ADownloads/document/primary%3ADownloads%2Fout.png",
            ),
        )
    }

    @Test
    fun `media store target forces staged file routing for fd-capable requests`() {
        val collection = "content://media/external/images/media"
        assertEquals(IoRoutingDecision.StagedFile, SafRoutingPolicy.decideTargetAware(image(collection)))
        assertEquals(IoRoutingDecision.StagedFile, SafRoutingPolicy.decideTargetAware(remux(collection)))
        assertEquals(IoRoutingDecision.StagedFile, SafRoutingPolicy.decideTargetAware(wavAudio(collection)))
    }

    @Test
    fun `tree target forces staged file routing for fd-capable requests`() {
        val tree = "content://com.android.externalstorage.documents/tree/primary%3APictures"
        assertEquals(IoRoutingDecision.StagedFile, SafRoutingPolicy.decideTargetAware(image(tree)))
        assertEquals(IoRoutingDecision.StagedFile, SafRoutingPolicy.decideTargetAware(wavAudio(tree)))
    }

    @Test
    fun `document targets keep direct descriptors`() {
        val document = "content://com.android.providers.media.documents/document/primary%3APictures%2Fout.png"
        assertEquals(IoRoutingDecision.DirectFd, SafRoutingPolicy.decideTargetAware(image(document)))
        assertEquals(IoRoutingDecision.DirectFd, SafRoutingPolicy.decideTargetAware(wavAudio(document)))
    }

    @Test
    fun `directory and multi-input requests keep their routing`() {
        val tree = "content://com.android.externalstorage.documents/tree/primary%3APictures"
        assertEquals(
            IoRoutingDecision.StagedDirectory,
            SafRoutingPolicy.decideTargetAware(
                ConversionRequest.ExtractFrames(source, MediaRef(tree)),
            ),
        )
        assertEquals(
            IoRoutingDecision.StagedMultiInput,
            SafRoutingPolicy.decideTargetAware(
                ConversionRequest.StackImages(listOf(source, source), MediaRef(tree)),
            ),
        )
    }

    @Test
    fun `non direct base decisions are unchanged`() {
        val document = "content://com.android.providers.media.documents/document/primary%3APictures%2Fout.flac"
        assertEquals(
            IoRoutingDecision.StagedFile,
            SafRoutingPolicy.decideTargetAware(
                ConversionRequest.ConvertAudio(source, MediaRef(document), format = "flac"),
            ),
        )
    }
}
