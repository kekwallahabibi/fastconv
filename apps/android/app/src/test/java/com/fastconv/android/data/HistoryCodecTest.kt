package com.fastconv.android.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HistoryCodecTest {

    @Test
    fun `v2 round trip keeps total count and folder output`() {
        val original = HistoryEntry(
            id = "id-1",
            timestampMillis = 42L,
            displayName = "frames",
            mimeType = "image/png",
            outputUris = listOf("content://out/1", "content://out/2"),
            sourceFormat = "mov",
            targetFormat = "png",
            sourceSizeBytes = 2_048L,
            outputSizeBytes = 1_024L,
            totalOutputCount = 120,
            isFolderOutput = true,
            folderUri = "content://tree/frames",
        )
        val decoded = HistoryCodec.decode(HistoryCodec.encode(listOf(original))).single()
        assertEquals(original, decoded)
        assertEquals(120, decoded.totalOutputCount)
        assertTrue(decoded.isFolderOutput)
        assertEquals("content://tree/frames", decoded.folderUri)
        assertTrue(decoded.outputsTruncated)
    }

    @Test
    fun `v1 records still decode with derived v2 fields`() {
        val line = "v1|id|42|2048|1024|mov|png|image%2Fpng|frame.png|" +
            "content%3A%2F%2Fout%2F1 content%3A%2F%2Fout%2F2"
        val decoded = HistoryCodec.decode(line).single()
        assertEquals("id", decoded.id)
        assertEquals(2, decoded.totalOutputCount)
        assertFalse(decoded.isFolderOutput)
        assertNull(decoded.folderUri)
        assertEquals("content://out/1", decoded.primaryUri)
    }
}
