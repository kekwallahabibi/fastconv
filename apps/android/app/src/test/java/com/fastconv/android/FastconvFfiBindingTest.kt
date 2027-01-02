package com.fastconv.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.fastconv_ffi.FastconvJson
import uniffi.fastconv_ffi.FastconvJsonParser
import uniffi.fastconv_ffi.FfiException
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.decodeBudgetJson
import uniffi.fastconv_ffi.encodeBudgetJson
import uniffi.fastconv_ffi.encodeEndpointJson
import uniffi.fastconv_ffi.encodeNullableDouble
import uniffi.fastconv_ffi.quoted
import uniffi.fastconv_ffi.unwrapNativeResponse

/**
 * The maintained JNI binding layer's wire format: request encoding and
 * response/error decoding are pure JSON work, so they are covered on the
 * host JVM without loading the native library.
 */
class FastconvFfiBindingTest {

    @Test
    fun `budget roundtrips through the wire format`() {
        val budget = testBudget()
        val decoded = decodeBudgetJson(FastconvJsonParser(encodeBudgetJson(budget)).parseDocument())
        assertEquals(budget, decoded)
    }

    @Test
    fun `endpoint encoding keeps fd and display name`() {
        val json = encodeEndpointJson(FfiMediaEndpoint.Fd(7, "clip 😀.mp4"))
        assertTrue(json.isAscii())
        val parsed = FastconvJsonParser(json).parseDocument() as FastconvJson.Obj
        assertEquals("7", (parsed.fields["fd"] as FastconvJson.Num).raw)
        assertEquals("clip 😀.mp4", (parsed.fields["display_name"] as FastconvJson.Str).value)
        assertTrue(json.contains("\"fd\":7"))
        assertTrue(json.contains("\"kind\":\"fd\""))
    }

    @Test
    fun `quoting escapes to ASCII and roundtrips`() {
        val original = "emoji 😀 quote \" newline \n backslash \\"
        val wire = quoted(original)
        assertTrue(wire.isAscii())
        val parsed = FastconvJsonParser(wire).parseDocument()
        assertEquals(original, (parsed as uniffi.fastconv_ffi.FastconvJson.Str).value)
    }

    @Test
    fun `non-finite doubles are invalid arguments, never silent nulls`() {
        val error = assertThrows(FfiException.InvalidArgument::class.java) {
            encodeNullableDouble(Double.NaN)
        }
        assertTrue(error.reason.contains("finite"))
        assertThrows(FfiException.InvalidArgument::class.java) {
            encodeNullableDouble(Double.POSITIVE_INFINITY)
        }
        assertEquals("1.5", encodeNullableDouble(1.5))
        assertEquals("null", encodeNullableDouble(null))
    }

    @Test
    fun `error responses map to the matching FfiException`() {
        val disabled = assertThrows(FfiException.FeatureDisabled::class.java) {
            unwrapNativeResponse(
                """{"error":{"kind":"feature_disabled","reason":"compiled out","feature":"img-avif"}}""",
            )
        }
        assertEquals("img-avif", disabled.feature)
        assertEquals("compiled out", disabled.reason)

        assertThrows(FfiException.Cancelled::class.java) {
            unwrapNativeResponse("""{"error":{"kind":"cancelled","reason":"x"}}""")
        }
        assertThrows(FfiException.InvalidArgument::class.java) {
            unwrapNativeResponse("""{"error":{"kind":"invalid_argument","reason":"bad"}}""")
        }
        val unknown = assertThrows(FfiException.Pipeline::class.java) {
            unwrapNativeResponse("""{"error":{"kind":"mystery","reason":"bad"}}""")
        }
        assertTrue(unknown.reason.contains("mystery"))
    }

    @Test
    fun `malformed responses are pipeline failures, not defaults`() {
        assertThrows(FfiException.Pipeline::class.java) {
            unwrapNativeResponse("{not json")
        }
        assertThrows(FfiException.Pipeline::class.java) {
            unwrapNativeResponse("{}")
        }
        // Decoding must reject the non-numeric budget field by name.
        val badField = assertThrows(FfiException.Pipeline::class.java) {
            decodeBudgetJson(
                unwrapNativeResponse(
                    """{"result":{"max_heavy_image_workers":2,"max_animation_workers":2,"max_cpu_video_file_workers":2,"max_scratch_bytes":"lots","max_decoded_video_frame_pool_bytes":134217728,"prefer_performance_cores":false}}"""" ,
                ),
            )
        }
        assertTrue(badField.message?.contains("max_scratch_bytes") == true)
    }

    private fun String.isAscii(): Boolean = all { it.code < 0x80 }
}
