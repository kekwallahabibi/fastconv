package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.fastconv_ffi.FfiException

class FastconvFailureTest {

    @Test
    fun `every ffi error maps to its android mirror`() {
        assertEquals(
            FastconvFailure.InvalidArgument("bad argument"),
            FastconvFailure.from(FfiException.InvalidArgument("bad argument")),
        )
        assertEquals(FastconvFailure.Io("disk full"), FastconvFailure.from(FfiException.Io("disk full")))
        assertEquals(FastconvFailure.Probe("not media"), FastconvFailure.from(FfiException.Probe("not media")))
        assertEquals(
            FastconvFailure.Pipeline("decoder failed"),
            FastconvFailure.from(FfiException.Pipeline("decoder failed")),
        )
        assertEquals(
            FastconvFailure.Unsupported("no backend"),
            FastconvFailure.from(FfiException.Unsupported("no backend")),
        )
        assertEquals(FastconvFailure.Cancelled, FastconvFailure.from(FfiException.Cancelled()))
        assertEquals(
            FastconvFailure.FeatureDisabled("mediacodec", "compiled out"),
            FastconvFailure.from(FfiException.FeatureDisabled("mediacodec", "compiled out")),
        )
    }

    @Test
    fun `user messages strip cargo hints and staging paths`() {
        val dirty = FastconvFailure.Pipeline(
            "encoder failed --features img-avif in /data/user/0/com.fastconv/cache/stage/input.png: enable the img-avif feature",
        )
        val shown = dirty.userMessage
        assertFalse(shown.contains("--features"))
        assertFalse(shown.contains("/data/user"))
        assertFalse(shown.contains("enable the"))
        assertFalse(shown.contains("img-avif"))
        assertTrue(shown.contains("input.png"))

        val disabled = FastconvFailure.FeatureDisabled("mediacodec", "rebuild with --features mediacodec")
        assertFalse(disabled.userMessage.contains("--features"))
        assertFalse(disabled.userMessage.contains("mediacodec"))
        // The lossless mapping above still keeps the raw payload.
        assertEquals("rebuild with --features mediacodec", disabled.reason)
    }

    @Test
    fun `feature name and reason survive the mapping`() {
        val failure = FastconvFailure.from(FfiException.FeatureDisabled("img-avif", "enable img-avif"))
        val disabled = failure as FastconvFailure.FeatureDisabled
        assertEquals("img-avif", disabled.feature)
        assertEquals("enable img-avif", disabled.reason)
        assertEquals("enable img-avif", disabled.message)
    }
}
