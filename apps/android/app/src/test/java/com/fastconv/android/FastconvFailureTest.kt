package com.fastconv.android

import org.junit.Assert.assertEquals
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
    fun `feature name and reason survive the mapping`() {
        val failure = FastconvFailure.from(FfiException.FeatureDisabled("img-avif", "enable img-avif"))
        val disabled = failure as FastconvFailure.FeatureDisabled
        assertEquals("img-avif", disabled.feature)
        assertEquals("enable img-avif", disabled.reason)
        assertEquals("enable img-avif", disabled.message)
    }
}
