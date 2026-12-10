package com.fastconv.android

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files

class DocumentIdentityTest {

    @get:Rule
    val temporary = TemporaryFolder()

    @Test
    fun `identical uri strings are the same document`() {
        assertTrue(sameDocument("content://provider/doc/1", "content://provider/doc/1"))
    }

    @Test
    fun `different content uris are different documents`() {
        assertFalse(sameDocument("content://provider/doc/1", "content://provider/doc/2"))
    }

    @Test
    fun `dot dot aliases resolve to the same file`() {
        val file = temporary.newFile("clip.png")
        val nested = File(temporary.root, "nested").apply { assertTrue(mkdir()) }
        val alias = File(nested, "../clip.png")

        assertTrue(sameDocument(file.toURI().toString(), alias.toURI().toString()))
        assertTrue(sameDocument("file://${file.absolutePath}", "file://${alias.absolutePath}"))
    }

    @Test
    fun `symlink aliases resolve to the same file`() {
        val file = temporary.newFile("clip.png")
        val link = File(temporary.root, "alias.png")
        Files.createSymbolicLink(link.toPath(), file.toPath())

        assertTrue(sameDocument(file.toURI().toString(), link.toURI().toString()))
    }

    @Test
    fun `different files stay different`() {
        val first = temporary.newFile("first.png")
        val second = temporary.newFile("second.png")
        assertFalse(sameDocument(first.toURI().toString(), second.toURI().toString()))
    }

    @Test
    fun `non file uris only match exactly`() {
        assertNull(canonicalFileUri("content://provider/doc/1"))
        assertFalse(sameDocument("content://provider/doc/../1", "content://provider/1"))
    }

    @Test
    fun `malformed file uris are not treated as documents`() {
        assertNull(canonicalFileUri("file:not a uri with spaces"))
    }

    @Test
    fun `saf document and tree forms of the same document match`() {
        val document =
            "content://com.android.providers.media.documents/document/primary%3AMovies%2Fsong.flac"
        val tree =
            "content://com.android.providers.media.documents/tree/primary%3AMovies/document/primary%3AMovies%2Fsong.flac"

        assertTrue(sameDocument(document, tree))
        assertTrue(sameDocument(tree, document))
    }

    @Test
    fun `saf documents only match within the same authority`() {
        val first =
            "content://com.android.providers.media.documents/document/primary%3AMovies%2Fsong.flac"
        val otherAuthority =
            "content://com.example.other/document/primary%3AMovies%2Fsong.flac"

        assertFalse(sameDocument(first, otherAuthority))
    }

    @Test
    fun `different saf documents stay different`() {
        val first = "content://provider/document/primary%3AMovies%2Fa.flac"
        val second = "content://provider/document/primary%3AMovies%2Fb.flac"

        assertFalse(sameDocument(first, second))
    }

    @Test
    fun `plus signs in saf ids are not decoded as spaces`() {
        val literalPlus = "content://provider/document/primary%3AMusic%2Fa+b.flac"
        val space = "content://provider/document/primary%3AMusic%2Fa%20b.flac"

        assertFalse(sameDocument(literalPlus, space))
    }

    @Test
    fun `a document id literally named document still matches its tree form`() {
        val document = "content://provider/document/document"
        val tree = "content://provider/tree/root/document/document"

        assertTrue(sameDocument(document, tree))
    }
}
