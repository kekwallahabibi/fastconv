package com.fastconv.android

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class CallCancellationTest {

    @Test
    fun `cancel before a call starts is preserved`() = runTest {
        val calls = CallCancellation()
        calls.cancel()

        val token = calls.begin()

        assertTrue("a cancel racing call entry must not be wiped", token.isCancelled)
    }

    @Test
    fun `cancel during a call targets that call`() = runTest {
        val calls = CallCancellation()
        val token = calls.begin()

        calls.cancel()

        assertTrue(token.isCancelled)
    }

    @Test
    fun `a cancel aimed at one call never leaks into the next`() = runTest {
        val calls = CallCancellation()
        val first = calls.begin()
        calls.cancel()
        calls.end(first)

        val second = calls.begin()

        assertTrue(first.isCancelled)
        assertFalse(second.isCancelled)
    }

    @Test
    fun `cancel between calls applies to the next call`() = runTest {
        val calls = CallCancellation()
        val first = calls.begin()
        calls.end(first)

        calls.cancel()
        val second = calls.begin()

        assertFalse(first.isCancelled)
        assertTrue(second.isCancelled)
    }

    @Test
    fun `completing the calling coroutine cancels its token`() = runTest {
        val calls = CallCancellation()
        var token: CallCancellation.Token? = null

        // Keep the coroutine alive like a long native call does.
        val job = launch {
            token = calls.begin()
            awaitCancellation()
        }
        advanceUntilIdle()
        assertNotNull(token)
        assertFalse(token?.isCancelled == true)

        job.cancel()
        advanceUntilIdle()

        assertTrue("the job's completion must cancel the native call", token?.isCancelled == true)
    }
}
