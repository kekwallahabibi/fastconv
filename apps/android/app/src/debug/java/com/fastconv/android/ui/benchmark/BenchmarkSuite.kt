package com.fastconv.android.ui.benchmark

import androidx.annotation.StringRes
import com.fastconv.android.R
import java.util.Locale

/** Which generated on-device fixture feeds a suite row. All are built in-app; no user file and no ffmpeg binary is involved. */
enum class SuiteInput { PNG_IMAGE, JPEG_IMAGE, WAV_AUDIO, VIDEO_CLIP }

/** How a suite row's output is validated after its timed repeats (untimed). */
enum class SuiteValidation {
    /** Convert the output back to PNG with fastconv, then check decoded dimensions. */
    IMAGE_DECODE_BACK,

    /** Convert the output back to WAV with fastconv, then check rate/channels/duration from the WAV header. */
    AUDIO_DECODE_BACK_WAV,

    /** Probe the output with fastconv (dimensions/streams/codec) plus the platform retriever when it answers. */
    VIDEO_PROBE,
}

/**
 * One row of the one-click suite: a single fastconv conversion measured
 * [BenchmarkSuite.REPEATS] times on device.
 *
 * [referenceWorkloadId] names the canonical STATE.md `xtask bench` workload
 * whose stored ffmpeg median this row is compared against, or null when no
 * canonical row covers this workload class - those rows show "no reference"
 * instead of a fabricated ratio.
 */
data class SuiteRow(
    val id: String,
    @StringRes val labelRes: Int,
    val input: SuiteInput,
    val plan: FastconvPlan,
    val outputExtension: String,
    val referenceWorkloadId: String?,
    val validation: SuiteValidation,
)

/**
 * Result of one suite row. [passed] is deliberately strict: all
 * [BenchmarkSuite.REPEATS] timed samples present, no conversion failure and
 * every validation check green. A row that was never validated (conversion
 * failed first) is a FAIL, never an implicit pass.
 */
data class SuiteRowResult(
    val rowId: String,
    val samplesMs: List<Double>,
    val outputBytes: Long? = null,
    val checks: List<ValidationCheck> = emptyList(),
    /** Non-null when the conversion itself failed; validation then did not run. */
    val failure: String? = null,
    /** Stored reference snapshot attached by the ViewModel for display; null means no reference. */
    val reference: BenchmarkReferenceEntry? = null,
) {
    /**
     * Statistics only for a complete median-of-[BenchmarkSuite.REPEATS] set:
     * an incomplete row keeps its raw [samplesMs] for diagnostics but exposes
     * no median to the screen, text report or JSON export.
     */
    val stats: TimingStats? get() = if (samplesMs.size == BenchmarkSuite.REPEATS) TimingStats.of(samplesMs) else null

    val passed: Boolean
        get() = failure == null &&
            samplesMs.size == BenchmarkSuite.REPEATS &&
            checks.isNotEmpty() &&
            checks.all { it.passed }

    /** Reference/device ratio; null without complete stats or without a stored reference. */
    fun ratioAgainst(entry: BenchmarkReferenceEntry?): Double? =
        referenceRatio(stats?.medianMs, entry)
}

/** The one-click suite catalog: image, audio and video rows in execution order. */
object BenchmarkSuite {

    /** Median-of-3 timed repeats per row, per the suite contract. */
    const val REPEATS = 3

    private val allRows: List<SuiteRow> = listOf(
        SuiteRow(
            id = "png_to_jpeg",
            labelRes = R.string.benchmark_suite_row_png_jpeg,
            input = SuiteInput.PNG_IMAGE,
            plan = FastconvPlan.Image(format = "jpeg", quality = 80u),
            outputExtension = "jpg",
            referenceWorkloadId = "png_to_jpeg",
            validation = SuiteValidation.IMAGE_DECODE_BACK,
        ),
        SuiteRow(
            id = "png_to_webp",
            labelRes = R.string.benchmark_suite_row_png_webp,
            input = SuiteInput.PNG_IMAGE,
            plan = FastconvPlan.Image(format = "webp", quality = 80u),
            outputExtension = "webp",
            referenceWorkloadId = "png_to_webp",
            validation = SuiteValidation.IMAGE_DECODE_BACK,
        ),
        SuiteRow(
            id = "png_to_avif",
            labelRes = R.string.benchmark_suite_row_png_avif,
            input = SuiteInput.PNG_IMAGE,
            plan = FastconvPlan.Image(format = "avif", quality = 80u),
            outputExtension = "avif",
            referenceWorkloadId = "png_to_avif",
            validation = SuiteValidation.IMAGE_DECODE_BACK,
        ),
        SuiteRow(
            id = "png_to_gif",
            labelRes = R.string.benchmark_suite_row_png_gif,
            input = SuiteInput.PNG_IMAGE,
            plan = FastconvPlan.Image(format = "gif"),
            outputExtension = "gif",
            // No canonical still png->gif row in STATE.md (the GIF row there
            // is the 60-frame stack workload), so this row has no reference.
            referenceWorkloadId = null,
            validation = SuiteValidation.IMAGE_DECODE_BACK,
        ),
        SuiteRow(
            id = "jpeg_to_png",
            labelRes = R.string.benchmark_suite_row_jpeg_png,
            input = SuiteInput.JPEG_IMAGE,
            plan = FastconvPlan.Image(format = "png"),
            outputExtension = "png",
            // STATE.md has webp_to_png and jpeg_to_webp, but no jpeg_to_png
            // row; mapping either would compare a different decode.
            referenceWorkloadId = null,
            validation = SuiteValidation.IMAGE_DECODE_BACK,
        ),
        SuiteRow(
            id = "wav_to_flac",
            labelRes = R.string.benchmark_suite_row_wav_flac,
            input = SuiteInput.WAV_AUDIO,
            plan = FastconvPlan.Audio(format = "flac"),
            outputExtension = "flac",
            referenceWorkloadId = "audio_60s_wav_to_flac",
            validation = SuiteValidation.AUDIO_DECODE_BACK_WAV,
        ),
        SuiteRow(
            id = "wav_to_aac",
            labelRes = R.string.benchmark_suite_row_wav_aac,
            input = SuiteInput.WAV_AUDIO,
            plan = FastconvPlan.Audio(format = "aac", bitrateKbps = 128u),
            outputExtension = "aac",
            referenceWorkloadId = "audio_60s_wav_to_aac",
            validation = SuiteValidation.AUDIO_DECODE_BACK_WAV,
        ),
        SuiteRow(
            id = "wav_to_opus",
            labelRes = R.string.benchmark_suite_row_wav_opus,
            input = SuiteInput.WAV_AUDIO,
            plan = FastconvPlan.Audio(format = "opus", bitrateKbps = 128u),
            outputExtension = "opus",
            referenceWorkloadId = "audio_60s_wav_to_opus",
            validation = SuiteValidation.AUDIO_DECODE_BACK_WAV,
        ),
        SuiteRow(
            id = "wav_to_mp3",
            labelRes = R.string.benchmark_suite_row_wav_mp3,
            input = SuiteInput.WAV_AUDIO,
            plan = FastconvPlan.Audio(format = "mp3", bitrateKbps = 192u),
            outputExtension = "mp3",
            referenceWorkloadId = "audio_60s_wav_to_mp3",
            validation = SuiteValidation.AUDIO_DECODE_BACK_WAV,
        ),
        SuiteRow(
            id = "video_remux_mp4_to_mkv",
            labelRes = R.string.benchmark_suite_row_video_remux,
            input = SuiteInput.VIDEO_CLIP,
            plan = FastconvPlan.Remux(format = "mkv"),
            outputExtension = "mkv",
            referenceWorkloadId = "remux_mp4_to_mkv",
            validation = SuiteValidation.VIDEO_PROBE,
        ),
        SuiteRow(
            id = "video_transcode_h264",
            labelRes = R.string.benchmark_suite_row_video_transcode,
            input = SuiteInput.VIDEO_CLIP,
            plan = FastconvPlan.Video(format = "mp4", vcodec = "h264", acodec = null, quality = 80u),
            outputExtension = "mp4",
            // The canonical CPU transcode row in STATE.md is fastconv-only
            // (no ffmpeg opponent time), and the NVENC rows measure a GPU
            // path this device row does not take.
            referenceWorkloadId = null,
            validation = SuiteValidation.VIDEO_PROBE,
        ),
    )

    /** Every row, in execution order. Rows run strictly sequentially. */
    val all: List<SuiteRow> get() = allRows

    fun byId(id: String): SuiteRow? = allRows.firstOrNull { it.id == id }
}

/**
 * Whether this build can plausibly run [plan], derived from
 * `FfiCompiledCapabilities` (R-ANDROID-04). An empty capability list means
 * "unknown" and never gates a row out: the native call then decides and its
 * error becomes the row's honest FAIL.
 */
fun suitePlanSupported(
    plan: FastconvPlan,
    imageOutputs: Set<String>,
    audioOutputs: Set<String>,
    videoContainers: Set<String>,
    videoEncodeCodecs: Set<String>,
): Boolean {
    fun contains(list: Set<String>, token: String): Boolean =
        list.isEmpty() || token.lowercase(Locale.ROOT) in list.map { it.lowercase(Locale.ROOT) }

    return when (plan) {
        is FastconvPlan.Image -> contains(imageOutputs, plan.format)
        is FastconvPlan.Audio -> contains(audioOutputs, plan.format)
        is FastconvPlan.Remux -> contains(videoContainers, plan.format)
        is FastconvPlan.Video -> contains(videoContainers, plan.format) && contains(videoEncodeCodecs, plan.vcodec)
        is FastconvPlan.Stack -> true
    }
}

/** Parsed WAV header facts the audio validator checks against the fixture. */
data class WavInfo(
    val channels: Int,
    val sampleRate: Int,
    val bitsPerSample: Int,
    val dataBytes: Long,
    val durationMs: Long,
)

/**
 * Parses a PCM WAV header from [bytes] (only the leading bytes are needed).
 * Walks RIFF chunks honoring the even-size padding byte and derives the
 * duration from the data chunk size and the fmt byte rate. Returns null for
 * anything that is not a decodable fmt+data WAV instead of guessing.
 */
fun parseWavHeader(bytes: ByteArray): WavInfo? {
    fun ascii(offset: Int, length: Int): String? {
        if (offset + length > bytes.size) return null
        return bytes.copyOfRange(offset, offset + length).toString(Charsets.US_ASCII)
    }

    fun u16Le(offset: Int): Int? {
        if (offset + 2 > bytes.size) return null
        return (bytes[offset].toInt() and 0xFF) or ((bytes[offset + 1].toInt() and 0xFF) shl 8)
    }

    fun u32Le(offset: Int): Long? {
        if (offset + 4 > bytes.size) return null
        return (bytes[offset].toLong() and 0xFF) or
            ((bytes[offset + 1].toLong() and 0xFF) shl 8) or
            ((bytes[offset + 2].toLong() and 0xFF) shl 16) or
            ((bytes[offset + 3].toLong() and 0xFF) shl 24)
    }

    if (ascii(0, 4) != "RIFF" || ascii(8, 4) != "WAVE") return null
    var channels = 0
    var sampleRate = 0
    var bitsPerSample = 0
    var byteRate = 0L
    var dataBytes: Long? = null
    var offset = 12
    while (offset + 8 <= bytes.size) {
        val chunkId = ascii(offset, 4) ?: return null
        val chunkSize = u32Le(offset + 4) ?: return null
        val payload = offset + 8
        when (chunkId) {
            "fmt " -> {
                if (chunkSize < 16 || payload + 16 > bytes.size) return null
                // audioFormat 1 = PCM, 3 = IEEE float; both are what the
                // decode-back WAV conversion in this suite produces.
                val audioFormat = u16Le(payload) ?: return null
                if (audioFormat != 1 && audioFormat != 3) return null
                channels = u16Le(payload + 2) ?: return null
                sampleRate = (u32Le(payload + 4) ?: return null).toInt()
                byteRate = u32Le(payload + 8) ?: return null
                bitsPerSample = u16Le(payload + 14) ?: return null
            }

            "data" -> dataBytes = chunkSize
        }
        // Chunks are word-aligned: odd sizes carry one padding byte.
        val advance = 8L + chunkSize + (chunkSize % 2L)
        if (advance <= 0L || advance > Int.MAX_VALUE) return null
        offset += advance.toInt()
        if (chunkId == "data") break
    }
    val data = dataBytes ?: return null
    if (channels <= 0 || sampleRate <= 0 || byteRate <= 0L) return null
    return WavInfo(
        channels = channels,
        sampleRate = sampleRate,
        bitsPerSample = bitsPerSample,
        dataBytes = data,
        durationMs = data * 1000L / byteRate,
    )
}

/**
 * Container magic check for a suite output's leading bytes. This only
 * proves the encoder wrote the container it claimed; the decode-back
 * conversion is the real decodability proof.
 */
fun outputHeaderMatches(extension: String, header: ByteArray): Boolean {
    fun ascii(offset: Int, length: Int): String =
        if (offset + length <= header.size) {
            header.copyOfRange(offset, offset + length).toString(Charsets.US_ASCII)
        } else {
            ""
        }

    fun byteAt(offset: Int): Int = if (offset < header.size) header[offset].toInt() and 0xFF else -1

    return when (extension.lowercase(Locale.ROOT)) {
        "jpg", "jpeg" -> byteAt(0) == 0xFF && byteAt(1) == 0xD8 && byteAt(2) == 0xFF
        "png" -> byteAt(0) == 0x89 && ascii(1, 3) == "PNG"
        "webp" -> ascii(0, 4) == "RIFF" && ascii(8, 4) == "WEBP"
        "gif" -> ascii(0, 6) == "GIF87a" || ascii(0, 6) == "GIF89a"
        "avif" -> ascii(4, 4) == "ftyp" && (ascii(8, 4) == "avif" || ascii(8, 4) == "avis")
        "flac" -> ascii(0, 4) == "fLaC"
        // MP3: ID3 tag or an MPEG audio frame sync (11 bits set).
        "mp3" -> ascii(0, 3) == "ID3" || (byteAt(0) == 0xFF && (byteAt(1) and 0xE0) == 0xE0)
        // AAC ADTS syncword, optionally without CRC distinction.
        "aac" -> byteAt(0) == 0xFF && (byteAt(1) and 0xF0) == 0xF0
        "opus" -> ascii(0, 4) == "OggS"
        "wav" -> ascii(0, 4) == "RIFF" && ascii(8, 4) == "WAVE"
        // Matroska EBML header word.
        "mkv" -> byteAt(0) == 0x1A && byteAt(1) == 0x45 && byteAt(2) == 0xDF && byteAt(3) == 0xA3
        // ISO-BMFF: 4-byte box size, then the ftyp brand box.
        "mp4", "mov" -> ascii(4, 4) == "ftyp"
        else -> false
    }
}

/**
 * Plain-text and JSON suite reports. Pure on purpose: the ViewModel assembles
 * header lines, the formatter is unit-tested on the host, and both exports
 * (share intent / saved file) render from the same [SuiteRowResult] list.
 */
object BenchmarkSuiteReport {

    fun formatText(
        headerLines: List<String>,
        results: List<SuiteRowResult>,
        references: BenchmarkReferenceTable,
        summaryLine: String,
        notes: List<String> = emptyList(),
    ): String = buildString {
        appendLine("fastconv Android on-device suite benchmark")
        appendLine("==========================================")
        for (line in headerLines) appendLine(line)
        appendReferenceProvenance(references.provenance)
        appendLine()
        appendLine("repeats      : ${BenchmarkSuite.REPEATS} timed runs per row (median reported); rows run sequentially")
        appendLine()
        appendTable(results, references)
        appendLine()
        appendLine(summaryLine)
        for (result in results) {
            appendLine()
            appendLine("${result.rowId}: ${if (result.passed) "PASS" else "FAIL"}")
            val entry = references.forWorkload(BenchmarkSuite.byId(result.rowId)?.referenceWorkloadId)
            if (entry == null) {
                appendLine("- reference: no reference (no canonical STATE.md row for this workload)")
            } else {
                appendLine(
                    "- reference: ${formatMs(entry.ffmpegMedianMs)} stored ffmpeg median " +
                        "(${entry.ffmpegTool}, ${entry.desktopWorkload})",
                )
                appendLine(
                    "- ratio reference/device: ${formatSpeedup(result.ratioAgainst(entry))} " +
                        "(stored desktop median / on-device median; different input sizes, see provenance note)",
                )
            }
            result.failure?.let { appendLine("- failure: $it") }
            for (check in result.checks) {
                val status = if (check.passed) "PASS" else "FAIL"
                val detail = if (check.detail.isEmpty()) "" else " (${check.detail})"
                appendLine("- [$status] ${check.label}$detail")
            }
        }
        if (notes.isNotEmpty()) {
            appendLine()
            appendLine("notes")
            for (note in notes) appendLine("- $note")
        }
    }

    fun formatJson(
        headerLines: List<String>,
        results: List<SuiteRowResult>,
        references: BenchmarkReferenceTable,
    ): String = buildString {
        fun quoted(value: String?): String =
            if (value == null) "null" else "\"${BenchmarkJson.escape(value)}\""

        fun number(value: Double?): String =
            if (value == null) "null" else String.format(Locale.ROOT, "%.3f", value)

        appendLine("{")
        appendLine("  \"kind\": \"fastconv-android-suite-benchmark\",")
        appendLine("  \"header\": [")
        headerLines.forEachIndexed { index, line ->
            appendLine("    ${quoted(line)}${if (index < headerLines.lastIndex) "," else ""}")
        }
        appendLine("  ],")
        val provenance = references.provenance
        if (provenance == null) {
            appendLine("  \"provenance\": null,")
        } else {
            appendLine("  \"provenance\": {")
            appendLine("    \"host\": ${quoted(provenance.host)},")
            appendLine("    \"ffmpegVersion\": ${quoted(provenance.ffmpegVersion)},")
            appendLine("    \"source\": ${quoted(provenance.source)},")
            appendLine("    \"sourceSha\": ${quoted(provenance.sourceSha)},")
            appendLine("    \"measured\": ${quoted(provenance.measured)},")
            appendLine("    \"note\": ${quoted(provenance.note)}")
            appendLine("  },")
        }
        appendLine("  \"rows\": [")
        results.forEachIndexed { index, result ->
            val entry = references.forWorkload(BenchmarkSuite.byId(result.rowId)?.referenceWorkloadId)
            val stats = result.stats
            val comma = if (index < results.lastIndex) "," else ""
            appendLine("    {")
            appendLine("      \"id\": ${quoted(result.rowId)},")
            appendLine("      \"passed\": ${result.passed},")
            appendLine("      \"failure\": ${quoted(result.failure)},")
            appendLine("      \"medianMs\": ${number(stats?.medianMs)},")
            appendLine("      \"minMs\": ${number(stats?.minMs)},")
            appendLine("      \"maxMs\": ${number(stats?.maxMs)},")
            appendLine("      \"meanMs\": ${number(stats?.meanMs)},")
            appendLine("      \"runs\": ${result.samplesMs.size},")
            appendLine("      \"outputBytes\": ${result.outputBytes?.toString() ?: "null"},")
            if (entry == null) {
                appendLine("      \"reference\": null,")
                appendLine("      \"ratioReferenceOverDevice\": null,")
            } else {
                appendLine("      \"reference\": {")
                appendLine("        \"workloadId\": ${quoted(entry.workloadId)},")
                appendLine("        \"ffmpegMedianMs\": ${number(entry.ffmpegMedianMs)},")
                appendLine("        \"ffmpegTool\": ${quoted(entry.ffmpegTool)},")
                appendLine("        \"desktopWorkload\": ${quoted(entry.desktopWorkload)}")
                appendLine("      },")
                appendLine("      \"ratioReferenceOverDevice\": ${number(result.ratioAgainst(entry))},")
            }
            appendLine("      \"checks\": [")
            result.checks.forEachIndexed { checkIndex, check ->
                val checkComma = if (checkIndex < result.checks.lastIndex) "," else ""
                appendLine(
                    "        {\"label\": ${quoted(check.label)}, \"passed\": ${check.passed}, " +
                        "\"detail\": ${quoted(check.detail)}}$checkComma",
                )
            }
            appendLine("      ]")
            appendLine("    }$comma")
        }
        appendLine("  ]")
        appendLine("}")
    }

    private fun StringBuilder.appendReferenceProvenance(provenance: BenchmarkReferenceProvenance?) {
        if (provenance == null) {
            appendLine("ffmpeg reference: unavailable (stored reference asset missing or unparsable)")
            return
        }
        appendLine("ffmpeg reference: stored desktop medians, no ffmpeg binary runs on device")
        appendLine("reference host : ${provenance.host}")
        appendLine("reference ffmpeg: ${provenance.ffmpegVersion}")
        appendLine("reference source: ${provenance.source}")
        appendLine("reference sha  : ${provenance.sourceSha} (measured ${provenance.measured})")
        appendLine("reference note : ${provenance.note}")
    }

    private fun StringBuilder.appendTable(results: List<SuiteRowResult>, references: BenchmarkReferenceTable) {
        val headers = listOf("feature", "device median", "ffmpeg reference (stored)", "ref/device", "validation")
        val cells = results.map { result ->
            val entry = references.forWorkload(BenchmarkSuite.byId(result.rowId)?.referenceWorkloadId)
            listOf(
                result.rowId,
                result.stats?.let { formatMs(it.medianMs) } ?: "n/a",
                entry?.let { "${formatMs(it.ffmpegMedianMs)} (${it.desktopWorkload})" } ?: "no reference",
                formatSpeedup(result.ratioAgainst(entry)),
                if (result.passed) "PASS" else "FAIL",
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
    }
}
