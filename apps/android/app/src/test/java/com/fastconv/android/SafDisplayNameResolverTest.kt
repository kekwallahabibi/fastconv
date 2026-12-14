package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class SafDisplayNameResolverTest {

    @Test
    fun `a successful query passes its value through`() {
        assertEquals("photo.png", SafDisplayNameResolver.querySafely { "photo.png" })
        assertNull(SafDisplayNameResolver.querySafely<String> { null })
    }

    @Test
    fun `every provider refusal maps to null instead of crashing`() {
        assertNull(SafDisplayNameResolver.querySafely<String> { throw SecurityException("revoked") })
        assertNull(
            SafDisplayNameResolver.querySafely<String> { throw IllegalArgumentException("tree") },
        )
        assertNull(
            SafDisplayNameResolver.querySafely<String> {
                throw UnsupportedOperationException("collection")
            },
        )
        assertNull(
            SafDisplayNameResolver.querySafely<String> { throw IllegalStateException("closed") },
        )
    }

    @Test
    fun `unrelated failures still propagate`() {
        assertThrows(RuntimeException::class.java) {
            SafDisplayNameResolver.querySafely<String> { throw RuntimeException("bug") }
        }
    }
}
