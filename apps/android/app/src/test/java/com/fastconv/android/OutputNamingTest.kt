package com.fastconv.android

import com.fastconv.android.data.CollisionStrategy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class OutputNamingTest {

    @Test
    fun `a free name is kept unchanged`() {
        assertEquals(
            "photo.png",
            OutputNaming.resolve("photo.png", emptySet(), CollisionStrategy.AUTO_NUMBER),
        )
    }

    @Test
    fun `an existing name is auto-numbered`() {
        assertEquals(
            "photo (1).png",
            OutputNaming.resolve("photo.png", setOf("photo.png"), CollisionStrategy.AUTO_NUMBER),
        )
        assertEquals(
            "photo (2).png",
            OutputNaming.resolve(
                "photo.png",
                setOf("photo.png", "photo (1).png"),
                CollisionStrategy.AUTO_NUMBER,
            ),
        )
    }

    @Test
    fun `gaps in the numbering are filled`() {
        assertEquals(
            "photo (2).png",
            OutputNaming.resolve(
                "photo.png",
                setOf("photo.png", "photo (1).png", "photo (3).png"),
                CollisionStrategy.AUTO_NUMBER,
            ),
        )
    }

    @Test
    fun `overwrite keeps the requested name even when it exists`() {
        assertEquals(
            "photo.png",
            OutputNaming.resolve("photo.png", setOf("photo.png"), CollisionStrategy.OVERWRITE),
        )
    }

    @Test
    fun `a name without extension gets the suffix at the end`() {
        assertEquals("notes (1)", OutputNaming.numbered("notes", 1))
        assertEquals(
            "notes (1)",
            OutputNaming.resolve("notes", setOf("notes"), CollisionStrategy.AUTO_NUMBER),
        )
    }

    @Test
    fun `a hidden dotfile is not treated as an extension`() {
        assertEquals(".nomedia (1)", OutputNaming.numbered(".nomedia", 1))
    }

    @Test
    fun `a multi-dot name keeps only the last extension`() {
        assertEquals("archive.tar (4).gz", OutputNaming.numbered("archive.tar.gz", 4))
    }

    @Test
    fun `existing names collide case-insensitively`() {
        assertEquals(
            "photo (1).png",
            OutputNaming.resolve("photo.png", setOf("Photo.PNG"), CollisionStrategy.AUTO_NUMBER),
        )
        assertEquals(
            "photo (2).png",
            OutputNaming.resolve(
                "photo.png",
                setOf("PHOTO.PNG", "Photo (1).pNg"),
                CollisionStrategy.AUTO_NUMBER,
            ),
        )
    }

    @Test
    fun `a base name collision is numbered instead of overwritten`() {
        assertEquals(
            "photo (1).png",
            OutputNaming.resolve("photo.png", setOf("photo.png"), CollisionStrategy.AUTO_NUMBER),
        )
    }

    @Test
    fun `blank names resolve to null`() {
        assertNull(OutputNaming.resolve("", emptySet(), CollisionStrategy.AUTO_NUMBER))
        assertNull(OutputNaming.resolve("  ", emptySet(), CollisionStrategy.OVERWRITE))
    }

    @Test
    fun `an exhausted numbering space returns null instead of reusing a name`() {
        val existing = buildSet {
            add("photo.png")
            (1..OutputNaming.MAX_COLLISION_ATTEMPTS).forEach { index ->
                add(OutputNaming.numbered("photo.png", index))
            }
        }
        assertNull(OutputNaming.resolve("photo.png", existing, CollisionStrategy.AUTO_NUMBER))
    }
}
