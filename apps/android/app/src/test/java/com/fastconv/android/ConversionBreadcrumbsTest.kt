package com.fastconv.android

import com.fastconv.android.data.ConversionBreadcrumbs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ConversionBreadcrumbsTest {

    private val source = MediaRef(
        uri = "content://com.example.provider/document/secret-folder/photo.png",
        displayName = "Family Holiday.png",
        sizeBytes = 1234L,
    )
    private val target = MediaRef(
        uri = "content://com.example.provider/tree/secret-folder",
        displayName = "selected folder",
    )

    @Test
    fun `every request kind has a stable label`() {
        assertEquals(
            "convert_image",
            ConversionBreadcrumbs.kindLabel(
                ConversionRequest.ConvertImage(source, target, format = "png"),
            ),
        )
        assertEquals(
            "convert_audio",
            ConversionBreadcrumbs.kindLabel(
                ConversionRequest.ConvertAudio(source, target, format = "mp3"),
            ),
        )
        assertEquals(
            "remux_video",
            ConversionBreadcrumbs.kindLabel(
                ConversionRequest.RemuxVideo(source, target, format = "mkv"),
            ),
        )
        assertEquals(
            "transcode_video",
            ConversionBreadcrumbs.kindLabel(
                ConversionRequest.TranscodeVideo(source, target, format = "mp4"),
            ),
        )
        assertEquals(
            "extract_frames",
            ConversionBreadcrumbs.kindLabel(
                ConversionRequest.ExtractFrames(source, target, format = "png"),
            ),
        )
        assertEquals(
            "stack_images",
            ConversionBreadcrumbs.kindLabel(
                ConversionRequest.StackImages(listOf(source, source), target, format = "gif"),
            ),
        )
    }

    @Test
    fun `started summary carries kind count and format without paths`() {
        val detail = ConversionBreadcrumbs.startedDetail(
            ConversionRequest.ConvertImage(source, target, format = "webp"),
        )

        assertEquals("kind=convert_image sources=1 target=webp", detail)
        assertFalse(detail.contains("secret-folder"))
        assertFalse(detail.contains("Family Holiday"))
        assertFalse(detail.contains("content://"))
    }

    @Test
    fun `completed summary adds output counts and sizes only`() {
        val detail = ConversionBreadcrumbs.completedDetail(
            ConversionRequest.ExtractFrames(source, target, format = "jpg"),
            ConversionOutcome(
                message = "published into /data/user/0/cache/secret-stage",
                outputUris = listOf("content://out/1", "content://out/2"),
                outputSizeBytes = 2048L,
                sourceSizeBytes = 999L,
            ),
        )

        assertTrue(detail.contains("kind=extract_frames sources=1 target=jpg"))
        assertTrue(detail.contains("outputs=2"))
        assertTrue(detail.contains("outputBytes=2048"))
        assertTrue(detail.contains("sourceBytes=999"))
        assertFalse(detail.contains("/data/user/0"))
        assertFalse(detail.contains("secret-stage"))
    }

    @Test
    fun `failed summary strips staging paths from the error`() {
        val detail = ConversionBreadcrumbs.failedDetail(
            ConversionRequest.ConvertAudio(source, target, format = "flac"),
            FastconvFailure.Io("cannot read /data/user/0/cache/stage/input.bin"),
        )

        assertTrue(detail.contains("kind=convert_audio sources=1 target=flac"))
        assertTrue(detail.contains("error=Io"))
        assertFalse(detail.contains("/cache/stage/"))
    }

    @Test
    fun `failed summary never exports the user-facing message`() {
        val detail = ConversionBreadcrumbs.failedDetail(
            ConversionRequest.ConvertImage(source, target, format = "png"),
            FastconvFailure.Io(
                "cannot create PrivateHoliday.png in " +
                    "content://com.android.externalstorage.documents/tree/primary%3ADCIM",
            ),
        )

        assertTrue(detail.contains("error=Io"))
        assertFalse(detail.contains("PrivateHoliday"))
        assertFalse(detail.contains("content://"))
        assertFalse(detail.contains("primary%3A"))
    }

    @Test
    fun `failed summary redacts content URIs and their document ids`() {
        val detail = ConversionBreadcrumbs.failedDetail(
            ConversionRequest.ConvertImage(source, target, format = "png"),
            FastconvFailure.Io(
                "cannot open 'rw' descriptor for " +
                    "content://com.android.externalstorage.documents/tree/primary%3ADCIM/document/primary%3ADCIM%2Fphoto.jpg",
            ),
        )

        assertTrue(detail.contains("error=Io"))
        assertFalse(detail.contains("content://"))
        assertFalse(detail.contains("primary%3A"))
        assertFalse(detail.contains("photo.jpg"))
    }

    @Test
    fun `cancelled summary is kind format and the flag`() {
        assertEquals(
            "kind=stack_images sources=2 target=gif cancelled=true",
            ConversionBreadcrumbs.cancelledDetail(
                ConversionRequest.StackImages(listOf(source, source), target, format = "gif"),
            ),
        )
    }
}
