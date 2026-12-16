package com.fastconv.android.ui.benchmark

/** One contender's row in the report table. */
data class EngineReportRow(
    val engineLabel: String,
    val toolLabel: String,
    val stats: TimingStats?,
    val outputBytes: Long?,
    val validationPassed: Boolean?,
    val failure: String? = null,
    val stderrTail: String? = null,
)

/** Everything the formatter needs; assembled by the ViewModel after a run. */
data class BenchmarkReportInput(
    val headerLines: List<String>,
    val fixtureLine: String,
    val presetLine: String,
    val fairnessLine: String,
    val fastconvParams: String,
    /** Exact ffmpeg argv in comparison mode; null when fastconv-only skipped ffmpeg. */
    val ffmpegArgv: List<String>?,
    val warmupRuns: Int,
    val measuredRuns: Int,
    val rows: List<EngineReportRow>,
    val speedup: Double?,
    val checks: List<ValidationCheck>,
    val notes: List<String> = emptyList(),
)

/**
 * Plain-text report shared by the in-app table, the clipboard and the
 * exported file. Pure on purpose: the exact text is unit-tested on the host.
 */
object BenchmarkReport {

    fun format(input: BenchmarkReportInput): String = buildString {
        appendLine("fastconv Android debug benchmark")
        appendLine("================================")
        for (line in input.headerLines) appendLine(line)
        appendLine()
        appendLine(input.fixtureLine)
        appendLine(input.presetLine)
        appendLine(input.fairnessLine)
        appendLine()
        appendLine("warm-up runs : ${input.warmupRuns} per engine (not reported)")
        appendLine("repeats      : ${input.measuredRuns} per engine")
        appendLine("fastconv     : ${input.fastconvParams}")
        appendLine("ffmpeg       : ${input.ffmpegArgv?.joinToString(" ") ?: "skipped (fastconv-only mode)"}")
        appendLine()
        appendTable(input.rows)
        appendLine()
        appendLine("speedup      : ${formatSpeedup(input.speedup)} (ffmpeg median / fastconv median, > 1 = fastconv faster)")
        appendLine()
        appendLine("validation")
        if (input.checks.isEmpty()) {
            appendLine("- no objective checks ran")
        } else {
            for (check in input.checks) {
                val status = if (check.passed) "PASS" else "FAIL"
                val detail = if (check.detail.isEmpty()) "" else " (${check.detail})"
                appendLine("- [$status] ${check.label}$detail")
            }
        }
        val failures = input.rows.filter { it.failure != null || it.stderrTail != null }
        if (failures.isNotEmpty()) {
            appendLine()
            appendLine("failures")
            for (row in failures) {
                row.failure?.let { appendLine("- ${row.engineLabel}: $it") }
                row.stderrTail?.takeIf { it.isNotBlank() }?.let { tail ->
                    appendLine("  ${row.engineLabel} output tail:")
                    tail.lines().forEach { appendLine("  | $it") }
                }
            }
        }
        if (input.notes.isNotEmpty()) {
            appendLine()
            appendLine("notes")
            for (note in input.notes) appendLine("- $note")
        }
    }

    private fun StringBuilder.appendTable(rows: List<EngineReportRow>) {
        val headers = listOf("engine", "median", "min", "max", "runs", "size", "validation")
        val cells = rows.map { row ->
            listOf(
                row.engineLabel,
                row.stats?.let { formatMs(it.medianMs) } ?: "n/a",
                row.stats?.let { formatMs(it.minMs) } ?: "n/a",
                row.stats?.let { formatMs(it.maxMs) } ?: "n/a",
                row.stats?.runs?.toString() ?: "0",
                formatBytes(row.outputBytes),
                when {
                    row.failure != null -> "FAIL"
                    row.validationPassed == true -> "PASS"
                    row.validationPassed == false -> "FAIL"
                    else -> "n/a"
                },
            )
        }
        val widths = headers.indices.map { column ->
            (listOf(headers[column]) + cells.map { it[column] }).maxOf { it.length }
        }
        fun line(values: List<String>) {
            appendLine(values.mapIndexed { index, value -> value.padEnd(widths[index]) }.joinToString(" | ").trimEnd())
        }
        line(headers)
        line(widths.map { "-".repeat(it) })
        for (row in cells) line(row)
        val toolLabels = rows.map { "${it.engineLabel}: ${it.toolLabel}" }.filter { it.isNotBlank() }
        if (toolLabels.isNotEmpty()) {
            appendLine()
            for (label in toolLabels) appendLine("tool  $label")
        }
    }
}
