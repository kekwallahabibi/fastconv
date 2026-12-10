package com.fastconv.android

import uniffi.fastconv_ffi.FfiException

/**
 * Android-side mirror of the FFI error surface. Every variant keeps the full
 * payload of its FFI counterpart (reason text, missing feature) so nothing is
 * lost when the error crosses into Kotlin.
 */
sealed class FastconvFailure(message: String, cause: Throwable? = null) : Exception(message, cause) {
    data class InvalidArgument(val reason: String) : FastconvFailure(reason)

    data class Io(val reason: String) : FastconvFailure(reason)

    data class Probe(val reason: String) : FastconvFailure(reason)

    data class Pipeline(val reason: String) : FastconvFailure(reason)

    data class Unsupported(val reason: String) : FastconvFailure(reason)

    data object Cancelled : FastconvFailure("conversion cancelled")

    data class FeatureDisabled(val feature: String, val reason: String) : FastconvFailure(reason)

    /** Non-FFI failures (I/O on the SAF side, staging limits, bugs). */
    data class Unexpected(val reason: String) : FastconvFailure(reason)

    companion object {
        /** Exhaustive, lossless mapping of the generated UniFFI error type. */
        fun from(error: FfiException): FastconvFailure = when (error) {
            is FfiException.InvalidArgument -> InvalidArgument(error.reason)
            is FfiException.Io -> Io(error.reason)
            is FfiException.Probe -> Probe(error.reason)
            is FfiException.Pipeline -> Pipeline(error.reason)
            is FfiException.Unsupported -> Unsupported(error.reason)
            is FfiException.Cancelled -> Cancelled
            is FfiException.FeatureDisabled -> FeatureDisabled(error.feature, error.reason)
        }
    }
}
