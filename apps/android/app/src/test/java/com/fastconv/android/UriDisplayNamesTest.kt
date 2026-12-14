package com.fastconv.android

import com.fastconv.android.ui.common.friendlyUriLabel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class UriDisplayNamesTest {

    @Test
    fun `external storage tree URIs read as a path`() {
        assertEquals(
            "Downloads/fastconv-audit",
            friendlyUriLabel(
                "content://com.android.externalstorage.documents/tree/" +
                    "primary%3ADownload%2Ffastconv-audit",
            ),
        )
        assertEquals(
            "Frames",
            friendlyUriLabel("content://com.android.externalstorage.documents/tree/primary%3AFrames"),
        )
    }

    @Test
    fun `downloads provider raw paths are cleaned`() {
        assertEquals(
            "Downloads/fastconv-audit",
            friendlyUriLabel(
                "content://com.android.providers.downloads.documents/tree/" +
                    "raw%3A%2Fstorage%2Femulated%2F0%2FDownload%2Ffastconv-audit",
            ),
        )
    }

    @Test
    fun `media store collections get a human label`() {
        assertEquals(
            "MediaStore (Videos)",
            friendlyUriLabel("content://media/external/video/media/1000000034"),
        )
        assertEquals(
            "MediaStore (Pictures)",
            friendlyUriLabel("content://media/external/images/media/42"),
        )
        assertEquals(
            "MediaStore (Music)",
            friendlyUriLabel("content://media/external/audio/media/7"),
        )
    }

    @Test
    fun `long labels are ellipsized and blank input stays empty`() {
        val long = friendlyUriLabel("content://provider/" + "x".repeat(120))
        assertTrue(long.length <= 48)
        assertTrue(long.endsWith("…"))
        assertEquals("", friendlyUriLabel("  "))
    }

    @Test
    fun `percent escapes decode without turning plus into a space`() {
        assertEquals(
            "frame+1.png",
            friendlyUriLabel("content://provider/frame%2B1.png"),
        )
    }
}
