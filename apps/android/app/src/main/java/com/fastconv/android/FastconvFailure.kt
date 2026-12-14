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

    /**
     * Message safe to show a user: Cargo feature hints (`--features …`,
     * "enable the … feature") and internal staging paths are stripped so a
     * failed job never leaks build instructions or cache directories. The
     * lossless [message] above stays for logs and tests.
     */
    val userMessage: String
        get() = when (this) {
            is FeatureDisabled ->
                "That encoder is not included in this build. Pick another format or codec."
            is Cancelled -> "conversion cancelled"
            else -> sanitizeUserMessage(message ?: toString())
        }

    companion object {
        /**
         * Removes build-internal details from an error string: `--features`
         * flags, "enable the X feature" hints and absolute staging paths
         * (reduced to the bare file name). Whitespace is collapsed.
         */
        fun sanitizeUserMessage(raw: String): String {
            var text = raw
            text = FEATURE_FLAG_REGEX.replace(text, "")
            text = FEATURE_FLAG_EQUALS_REGEX.replace(text, "")
            text = ENABLE_FEATURE_REGEX.replace(text, "not available in this build")
            text = FEATURE_NOT_ENABLED_REGEX.replace(text, "not available in this build")
            text = ABSOLUTE_PATH_REGEX.replace(text) { match ->
                match.value.substringAfterLast('/')
            }
            return text.replace(WHITESPACE_REGEX, " ").trim()
                .trimEnd(' ', ',', ';', ':')
                .ifBlank { "conversion failed" }
        }

        private val FEATURE_FLAG_REGEX = Regex("""--features\s+\S+""")
        private val FEATURE_FLAG_EQUALS_REGEX = Regex("""--features=\S+""")
        private val ENABLE_FEATURE_REGEX =
            Regex("""enable (?:the )?[\w.\-]+ feature""", RegexOption.IGNORE_CASE)
        private val FEATURE_NOT_ENABLED_REGEX =
            Regex("""feature [\w.\-]+ (?:is )?not enabled""", RegexOption.IGNORE_CASE)
        private val ABSOLUTE_PATH_REGEX = Regex("""/(?:[A-Za-z0-9._\-+]+/)+[A-Za-z0-9._\-+]*""")
        private val WHITESPACE_REGEX = Regex("""\s+""")

        /**
         * User-facing text for any error crossing the FFI boundary: mapped
         * failures use [userMessage], raw FFI errors go through [from] first,
         * and anything else is sanitized directly. No UI site should render a
         * raw [Throwable.message] on its own.
         */
        fun userMessageOf(error: Throwable): String = when (error) {
            is FastconvFailure -> error.userMessage
            is FfiException -> from(error).userMessage
            else -> sanitizeUserMessage(error.message ?: error.toString())
        }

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
