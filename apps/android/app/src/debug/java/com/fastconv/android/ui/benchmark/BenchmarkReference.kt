package com.fastconv.android.ui.benchmark

import java.util.Locale

/**
 * Stored desktop ffmpeg reference for one suite workload.
 *
 * [ffmpegMedianMs] is the median wall time from the canonical STATE.md
 * `xtask bench` table named by [workloadId]; [desktopWorkload] spells out
 * the input that time was measured on, because the on-device suite fixture
 * is deliberately much smaller. The ratio against a device time is therefore
 * a cross-workload scale indicator, never a same-work speedup claim.
 */
data class BenchmarkReferenceEntry(
    val workloadId: String,
    val ffmpegMedianMs: Double,
    val ffmpegTool: String,
    val desktopWorkload: String,
)

/** Where the stored references were measured; shown verbatim in UI and reports. */
data class BenchmarkReferenceProvenance(
    val host: String,
    val ffmpegVersion: String,
    val source: String,
    val sourceSha: String,
    val measured: String,
    val note: String,
)

/**
 * The stored reference table shipped as `assets/benchmark_reference.json`.
 *
 * An absent or unparsable asset yields [EMPTY]: every row then honestly
 * shows "no reference" instead of borrowing a number from a different
 * workload or inventing one.
 */
data class BenchmarkReferenceTable(
    val provenance: BenchmarkReferenceProvenance?,
    val entries: Map<String, BenchmarkReferenceEntry>,
) {
    fun forWorkload(workloadId: String?): BenchmarkReferenceEntry? =
        workloadId?.let { entries[it] }

    companion object {
        val EMPTY = BenchmarkReferenceTable(provenance = null, entries = emptyMap())

        /**
         * Parses the shipped asset. Malformed JSON, duplicate workload ids
         * and non-positive medians are rejected loudly instead of being
         * silently dropped, so a corrupted table can never masquerade as
         * "no reference" for rows that do have one.
         */
        fun parse(json: String): BenchmarkReferenceTable {
            val root = BenchmarkJson.parse(json) as? Map<*, *>
                ?: throw IllegalArgumentException("reference asset root is not a JSON object")
            val provenance = (root["provenance"] as? Map<*, *>)?.let { fields ->
                BenchmarkReferenceProvenance(
                    host = fields.string("host"),
                    ffmpegVersion = fields.string("ffmpegVersion"),
                    source = fields.string("source"),
                    sourceSha = fields.string("sourceSha"),
                    measured = fields.string("measured"),
                    note = fields.string("note"),
                )
            }
            val rawEntries = root["entries"] as? List<*>
                ?: throw IllegalArgumentException("reference asset has no entries array")
            val entries = LinkedHashMap<String, BenchmarkReferenceEntry>()
            for (raw in rawEntries) {
                val fields = raw as? Map<*, *>
                    ?: throw IllegalArgumentException("reference entry is not a JSON object: $raw")
                val entry = BenchmarkReferenceEntry(
                    workloadId = fields.string("workloadId"),
                    ffmpegMedianMs = fields.number("ffmpegMedianMs"),
                    ffmpegTool = fields.string("ffmpegTool"),
                    desktopWorkload = fields.string("desktopWorkload"),
                )
                require(entry.workloadId.isNotBlank()) { "reference entry with blank workloadId" }
                require(entry.ffmpegMedianMs > 0.0) {
                    "reference ${entry.workloadId} has non-positive median ${entry.ffmpegMedianMs}"
                }
                require(!entries.containsKey(entry.workloadId)) {
                    "duplicate reference workloadId: ${entry.workloadId}"
                }
                entries[entry.workloadId] = entry
            }
            return BenchmarkReferenceTable(provenance = provenance, entries = entries)
        }

        private fun Map<*, *>.string(key: String): String =
            this[key] as? String
                ?: throw IllegalArgumentException("reference field '$key' is missing or not a string")

        private fun Map<*, *>.number(key: String): Double =
            this[key] as? Double
                ?: throw IllegalArgumentException("reference field '$key' is missing or not a number")
    }
}

/**
 * Reference/device ratio for one row, or null without a reference or a
 * usable device median. Reuses [speedup] with a one-sample ffmpeg side so
 * the direction (> 1 = device faster than the stored desktop median) stays
 * identical to the head-to-head report. The inputs differ in size (see
 * [BenchmarkReferenceEntry.desktopWorkload]); callers must label it so.
 */
fun referenceRatio(deviceMedianMs: Double?, entry: BenchmarkReferenceEntry?): Double? {
    if (deviceMedianMs == null || entry == null) return null
    val device = TimingStats(runs = 1, medianMs = deviceMedianMs, minMs = deviceMedianMs, maxMs = deviceMedianMs, meanMs = deviceMedianMs)
    val reference = TimingStats(
        runs = 1,
        medianMs = entry.ffmpegMedianMs,
        minMs = entry.ffmpegMedianMs,
        maxMs = entry.ffmpegMedianMs,
        meanMs = entry.ffmpegMedianMs,
    )
    return speedup(device, reference)
}

/**
 * Minimal strict JSON parser (objects, arrays, strings, numbers, booleans,
 * null) for the reference asset and for round-tripping suite exports in
 * tests. Android's org.json is stubbed on the host JVM, and the suite must
 * not pull a serialization dependency into the debug APK for one file.
 */
object BenchmarkJson {

    fun parse(text: String): Any? {
        val parser = Parser(text)
        val value = parser.parseValue()
        parser.skipWhitespace()
        require(parser.atEnd()) { "trailing characters after JSON value at ${parser.position()}" }
        return value
    }

    /** Escapes a string for inclusion between JSON double quotes. */
    fun escape(value: String): String = buildString {
        for (char in value) {
            when (char) {
                '"' -> append("\\\"")
                '\\' -> append("\\\\")
                '\n' -> append("\\n")
                '\r' -> append("\\r")
                '\t' -> append("\\t")
                else -> {
                    if (char.code < 0x20) append(String.format(Locale.ROOT, "\\u%04x", char.code)) else append(char)
                }
            }
        }
    }

    private class Parser(private val text: String) {
        private var index = 0

        fun position(): Int = index

        fun atEnd(): Boolean = index >= text.length

        fun skipWhitespace() {
            while (index < text.length && text[index].isWhitespace()) index++
        }

        fun parseValue(): Any? {
            skipWhitespace()
            require(!atEnd()) { "unexpected end of JSON" }
            return when (val char = text[index]) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> parseString()
                't' -> parseLiteral("true", true)
                'f' -> parseLiteral("false", false)
                'n' -> parseLiteral("null", null)
                else -> if (char == '-' || char.isDigit()) parseNumber() else {
                    throw IllegalArgumentException("unexpected JSON character '$char' at $index")
                }
            }
        }

        private fun parseObject(): Map<String, Any?> {
            expect('{')
            val fields = LinkedHashMap<String, Any?>()
            skipWhitespace()
            if (!atEnd() && text[index] == '}') {
                index++
                return fields
            }
            while (true) {
                skipWhitespace()
                val key = parseString()
                skipWhitespace()
                expect(':')
                fields[key] = parseValue()
                skipWhitespace()
                require(!atEnd()) { "unterminated JSON object" }
                when (text[index]) {
                    ',' -> index++
                    '}' -> {
                        index++
                        return fields
                    }

                    else -> throw IllegalArgumentException("expected ',' or '}' at $index")
                }
            }
        }

        private fun parseArray(): List<Any?> {
            expect('[')
            val values = mutableListOf<Any?>()
            skipWhitespace()
            if (!atEnd() && text[index] == ']') {
                index++
                return values
            }
            while (true) {
                values += parseValue()
                skipWhitespace()
                require(!atEnd()) { "unterminated JSON array" }
                when (text[index]) {
                    ',' -> index++
                    ']' -> {
                        index++
                        return values
                    }

                    else -> throw IllegalArgumentException("expected ',' or ']' at $index")
                }
            }
        }

        private fun parseString(): String {
            expect('"')
            val out = StringBuilder()
            while (true) {
                require(index < text.length) { "unterminated JSON string" }
                when (val char = text[index++]) {
                    '"' -> return out.toString()
                    '\\' -> out.append(parseEscape())
                    else -> out.append(char)
                }
            }
        }

        private fun parseEscape(): Char {
            require(index < text.length) { "unterminated JSON escape" }
            return when (val escape = text[index++]) {
                '"' -> '"'
                '\\' -> '\\'
                '/' -> '/'
                'b' -> '\b'
                'f' -> ''
                'n' -> '\n'
                'r' -> '\r'
                't' -> '\t'
                'u' -> {
                    require(index + 4 <= text.length) { "truncated unicode escape" }
                    val hex = text.substring(index, index + 4)
                    index += 4
                    hex.toIntOrNull(16)?.toChar()
                        ?: throw IllegalArgumentException("invalid unicode escape \\u$hex")
                }

                else -> throw IllegalArgumentException("invalid JSON escape '\\$escape'")
            }
        }

        private fun parseNumber(): Double {
            val start = index
            if (text[index] == '-') index++
            while (index < text.length && (text[index].isDigit() || text[index] in ".eE+-")) index++
            val raw = text.substring(start, index)
            return raw.toDoubleOrNull()
                ?: throw IllegalArgumentException("invalid JSON number '$raw' at $start")
        }

        private fun parseLiteral(literal: String, value: Any?): Any? {
            require(text.startsWith(literal, index)) { "invalid JSON literal at $index" }
            index += literal.length
            return value
        }

        private fun expect(char: Char) {
            skipWhitespace()
            require(!atEnd() && text[index] == char) { "expected '$char' at $index" }
            index++
        }
    }
}
