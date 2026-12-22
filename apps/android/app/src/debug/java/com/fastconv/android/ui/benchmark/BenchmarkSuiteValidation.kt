package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlinx.coroutines.CancellationException
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiResourceBudget

/** Reads at most [maxBytes] leading bytes; never loads a whole output into memory. */
fun readLeadingBytes(file: File, maxBytes: Int): ByteArray {
    require(maxBytes >= 0) { "maxBytes must not be negative" }
    if (!file.isFile || maxBytes == 0) return ByteArray(0)
    val buffer = ByteArray(maxBytes)
    var total = 0
    file.inputStream().use { input ->
        while (total < maxBytes) {
            val read = input.read(buffer, total, maxBytes - total)
            if (read < 0) break
            total += read
        }
    }
    return if (total == maxBytes) buffer else buffer.copyOf(total)
}

/**
 * Production [SuiteRowValidator]: every check is objective and mirrors the
 * desktop validators in spirit - the output exists, carries the claimed
 * container header, and survives a fastconv decode-back (image to PNG,
 * audio to WAV) whose dimensions or WAV header are then checked against
 * the fixture. Video outputs are probed through fastconv itself plus the
 * platform metadata retriever when it can read the container.
 *
 * Runs on the suite's IO dispatcher (never the main thread, R-ANDROID-02)
 * and rethrows cancellation instead of converting it into a row failure.
 */
class FastconvSuiteValidator(
    private val engine: FastconvEngine,
    private val budget: FfiResourceBudget,
    private val decoder: OutputImageDecoder,
    private val probe: MediaProbe,
    /**
     * Duration probe for the ffmpeg live side only (the ffprobe shipped
     * beside the discovered ffmpeg); null reuses the fastconv-side [probe].
     * The fastconv side always keeps [probe] (MediaMetadataRetriever in the
     * suite wiring), so product-side regression detection is unchanged.
     */
    private val ffmpegProbe: MediaProbe? = null,
) : SuiteRowValidator {

    override suspend fun validate(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck> = validateImpl(row, output, workDir, isCancelled, probe, ffmpegSide = false)

    override suspend fun validateFfmpeg(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck> = validateImpl(
        row, output, workDir, isCancelled, ffmpegProbe ?: probe, ffmpegSide = true,
    )

    private suspend fun validateImpl(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
        durationProbe: MediaProbe,
        ffmpegSide: Boolean,
    ): List<ValidationCheck> {
        if (row.validation == SuiteValidation.FRAMES_EXTRACTED) {
            return framesChecks(row, output, isCancelled)
        }
        val checks = mutableListOf<ValidationCheck>()
        val exists = output.isFile
        val size = if (exists) output.length() else 0L
        checks += ValidationCheck("output exists", exists, output.absolutePath)
        checks += ValidationCheck("output size > 0", exists && size > 0, formatBytes(size))
        if (!exists || size <= 0L) return checks

        val header = readLeadingBytes(output, HEADER_BYTES)
        checks += ValidationCheck(
            "output header matches .${row.outputExtension}",
            outputHeaderMatches(row.outputExtension, header),
            "first ${header.size} byte(s)",
        )

        return when (row.validation) {
            SuiteValidation.IMAGE_DECODE_BACK -> checks + imageChecks(row, output, workDir, isCancelled)
            SuiteValidation.AUDIO_DECODE_BACK_WAV -> checks + audioChecks(row, output, workDir, isCancelled)
            SuiteValidation.VIDEO_PROBE -> checks + videoChecks(row, output, isCancelled, durationProbe, ffmpegSide)
            SuiteValidation.FRAMES_EXTRACTED -> checks
        }
    }

    /** Frame extraction: [output] is the frames directory; count and per-frame dimensions are checked. */
    private suspend fun framesChecks(
        row: SuiteRow,
        output: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck> {
        if (isCancelled()) throw CancellationException("suite cancelled")
        val isDir = output.isDirectory
        val files = if (isDir) {
            output.walkTopDown().filter { it.isFile }.toList()
        } else {
            emptyList()
        }
        val checks = mutableListOf(
            ValidationCheck("frames directory exists", isDir, output.absolutePath),
            ValidationCheck("frame count >= 1", files.isNotEmpty(), "${files.size} frame file(s)"),
        )
        if (files.isEmpty()) return checks
        val allSized = files.all { it.length() > 0L }
        checks += ValidationCheck(
            "frame sizes > 0",
            allSized,
            files.joinToString(", ") { "${it.name}:${it.length()}" },
        )
        val boundsByFile = files.associate { it to decoder.bounds(it) }
        val boundsOk = boundsByFile.values.all { bounds ->
            bounds != null && bounds.width == BenchmarkFixtures.FRAME_WIDTH &&
                bounds.height == BenchmarkFixtures.FRAME_HEIGHT
        }
        checks += ValidationCheck(
            "frame dimensions ${BenchmarkFixtures.FRAME_WIDTH}x${BenchmarkFixtures.FRAME_HEIGHT}",
            boundsOk,
            files.joinToString(", ") { file ->
                val bounds = boundsByFile[file]
                "${file.name}:${bounds?.let { "${it.width}x${it.height}" } ?: "unreadable"}"
            },
        )
        return checks
    }

    private suspend fun imageChecks(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck> {
        val decoded = File(workDir, "${row.id}-decode-back.png")
        val outcome = decodeBack(
            row = row,
            output = output,
            target = decoded,
            isCancelled = isCancelled,
        ) {
            engine.convertImage(
                source = FfiMediaEndpoint.Path(output.absolutePath),
                target = FfiMediaEndpoint.Path(decoded.absolutePath),
                format = "png",
                quality = null,
                lossless = false,
                imageOptions = null,
                spatialFilter = null,
                budget = budget,
                observer = it,
            )
            Unit
        }
        val decodedFile = outcome.file ?: return listOf(
            ValidationCheck("decode-back via fastconv (png)", passed = false, detail = outcome.failure ?: "conversion failed"),
        )
        val checks = mutableListOf(
            ValidationCheck(
                "decode-back via fastconv (png)",
                passed = true,
                detail = decodedFile.absolutePath,
            ),
        )
        val bounds = decoder.bounds(decodedFile)
        checks += ValidationCheck(
            "decoded dimensions",
            bounds != null && bounds.width == BenchmarkFixtures.IMAGE_WIDTH && bounds.height == BenchmarkFixtures.IMAGE_HEIGHT,
            "expected ${BenchmarkFixtures.IMAGE_WIDTH}x${BenchmarkFixtures.IMAGE_HEIGHT}, got " +
                (bounds?.let { "${it.width}x${it.height}" } ?: "unreadable"),
        )
        return checks
    }

    private suspend fun audioChecks(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck> {
        val decoded = File(workDir, "${row.id}-decode-back.wav")
        val outcome = decodeBack(row = row, output = output, target = decoded, isCancelled = isCancelled) {
            engine.convertAudio(
                source = FfiMediaEndpoint.Path(output.absolutePath),
                target = FfiMediaEndpoint.Path(decoded.absolutePath),
                format = "wav",
                codec = null,
                quality = null,
                options = null,
                audioFilter = null,
                budget = budget,
                observer = it,
            )
            Unit
        }
        val decodedFile = outcome.file ?: return listOf(
            ValidationCheck("decode-back via fastconv (wav)", passed = false, detail = outcome.failure ?: "conversion failed"),
        )
        val checks = mutableListOf(
            ValidationCheck(
                "decode-back via fastconv (wav)",
                passed = true,
                detail = decodedFile.absolutePath,
            ),
        )
        val wav = parseWavHeader(readLeadingBytes(decodedFile, WAV_HEADER_BYTES))
        if (wav == null) {
            checks += ValidationCheck("decode-back WAV header parseable", passed = false, detail = decodedFile.absolutePath)
            return checks
        }
        // Opus is a 48 kHz-native codec: the encoder resamples the 44.1 kHz
        // fixture up and the decode-back WAV legitimately comes back at
        // 48000 Hz (channels and duration are unaffected).
        val expectedSampleRate = if (row.outputExtension == "opus") {
            OPUS_SAMPLE_RATE
        } else {
            BenchmarkFixtures.AUDIO_SAMPLE_RATE
        }
        checks += ValidationCheck(
            "decode-back sample rate",
            wav.sampleRate == expectedSampleRate,
            "expected $expectedSampleRate Hz, got ${wav.sampleRate} Hz",
        )
        checks += ValidationCheck(
            "decode-back channels",
            wav.channels == BenchmarkFixtures.AUDIO_CHANNELS,
            "expected ${BenchmarkFixtures.AUDIO_CHANNELS}, got ${wav.channels}",
        )
        val expectedDurationMs = row.expectedDurationMs
            ?: (BenchmarkFixtures.AUDIO_SECONDS * 1000L)
        val toleranceMs = max(BenchmarkValidator.MIN_DURATION_TOLERANCE_MS, expectedDurationMs / 10)
        checks += ValidationCheck(
            "decode-back duration",
            abs(wav.durationMs - expectedDurationMs) <= toleranceMs,
            "expected $expectedDurationMs ms +/- $toleranceMs, got ${wav.durationMs} ms",
        )
        return checks
    }

    private suspend fun videoChecks(
        row: SuiteRow,
        output: File,
        isCancelled: () -> Boolean,
        durationProbe: MediaProbe,
        ffmpegSide: Boolean,
    ): List<ValidationCheck> {
        if (isCancelled()) throw CancellationException("suite cancelled")
        val checks = mutableListOf<ValidationCheck>()
        try {
            val info = engine.probeMedia(FfiMediaEndpoint.Path(output.absolutePath))
            val width = info.width.toInt()
            val height = info.height.toInt()
            checks += ValidationCheck(
                "fastconv probe dimensions",
                width == BenchmarkFixtures.FRAME_WIDTH && height == BenchmarkFixtures.FRAME_HEIGHT,
                "expected ${BenchmarkFixtures.FRAME_WIDTH}x${BenchmarkFixtures.FRAME_HEIGHT}, got ${width}x$height",
            )
            checks += ValidationCheck(
                "fastconv probe streams",
                info.streams > 0u,
                "${info.streams} stream(s) of format ${info.format}",
            )
            checks += ValidationCheck(
                "fastconv probe video codec",
                !info.videoCodec.isNullOrBlank(),
                info.videoCodec ?: "none reported",
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            val detail = if (failure is FastconvFailure) {
                FastconvFailure.userMessageOf(failure)
            } else {
                failure.message ?: failure.toString()
            }
            checks += ValidationCheck("fastconv probe", passed = false, detail = detail)
            return checks
        }
        // Duration is only checked when the side's probe can read the
        // container; entries it cannot (some Matroska files under the
        // retriever) simply have no duration check instead of a fabricated
        // pass. A probe that FAILED is a failed check, never an omission.
        // The fastconv side reads through the platform retriever; the ffmpeg
        // live side reads through the ffprobe shipped beside the ffmpeg that
        // ran, against its own expectation where container timestamp
        // semantics legitimately differ (see SuiteRow).
        checks += durationChecks(durationProbe.probe(output), expectedDurationFor(row, ffmpegSide))
        return checks
    }

    /**
     * Runs one decode-back conversion. [DecodeBackOutcome.file] is the target
     * on success; on failure it is null and [DecodeBackOutcome.failure] keeps
     * the concrete reason for the failed check instead of a generic string.
     */
    private suspend fun decodeBack(
        row: SuiteRow,
        output: File,
        target: File,
        isCancelled: () -> Boolean,
        convert: suspend (ConversionObserver) -> Unit,
    ): DecodeBackOutcome {
        if (isCancelled()) throw CancellationException("suite cancelled")
        val observer = object : ConversionObserver {
            override fun onProgress(completed: ULong, total: ULong?) = Unit

            override fun isCancelled(): Boolean = isCancelled()
        }
        return try {
            convert(observer)
            if (target.isFile && target.length() > 0L) {
                DecodeBackOutcome(target, null)
            } else {
                DecodeBackOutcome(null, "conversion produced no output at ${target.absolutePath}")
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (cancelled: FastconvFailure.Cancelled) {
            throw CancellationException("suite cancelled")
        } catch (failure: Exception) {
            val detail = if (failure is FastconvFailure) {
                FastconvFailure.userMessageOf(failure)
            } else {
                failure.message ?: failure.toString()
            }
            DecodeBackOutcome(null, detail)
        }
    }

    /** Success carries [file]; failure carries [failure] and no file. */
    private data class DecodeBackOutcome(val file: File?, val failure: String?)

    companion object {
        private const val HEADER_BYTES = 16
        private const val WAV_HEADER_BYTES = 64 * 1024
        private const val OPUS_SAMPLE_RATE = 48_000
    }
}

/**
 * Expected container duration for one side: the ffmpeg side may carry its own
 * expectation (CFR vsync requantization, R-ANDROID-05), otherwise both sides
 * share the row's expectation and fall back to the fixture length.
 */
internal fun expectedDurationFor(row: SuiteRow, ffmpegSide: Boolean): Long {
    val perSide = if (ffmpegSide) {
        row.ffmpegExpectedDurationMs ?: row.expectedDurationMs
    } else {
        row.expectedDurationMs
    }
    return perSide ?: (BenchmarkFixtures.FRAME_COUNT * 1000L / BenchmarkFixtures.FRAME_FPS.toLong())
}

/**
 * Duration check(s) for one probe result. A probe FAILURE becomes a failed
 * check (never a silently dropped one); a probe without a duration and
 * without a failure (container unreadable) yields no check rather than a
 * fabricated pass.
 */
internal fun durationChecks(probed: ProbedMedia, expectedDurationMs: Long): List<ValidationCheck> {
    probed.failure?.let { failure ->
        return listOf(ValidationCheck("duration (${probed.label})", passed = false, detail = failure))
    }
    val durationMs = probed.durationMs ?: return emptyList()
    val toleranceMs = max(BenchmarkValidator.MIN_DURATION_TOLERANCE_MS, expectedDurationMs / 10)
    return listOf(
        ValidationCheck(
            "duration (${probed.label})",
            abs(durationMs - expectedDurationMs) <= toleranceMs,
            "expected $expectedDurationMs ms +/- $toleranceMs, got $durationMs ms",
        ),
    )
}
