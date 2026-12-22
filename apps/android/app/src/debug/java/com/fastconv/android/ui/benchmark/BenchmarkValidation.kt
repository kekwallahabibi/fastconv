package com.fastconv.android.ui.benchmark

import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import java.io.File
import java.io.IOException
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

/** Stable, non-localized check prefix for [engine]; the report is English by design. */
fun EngineKind.checkName(): String = when (this) {
    EngineKind.FASTCONV -> "fastconv"
    EngineKind.FFMPEG -> "ffmpeg"
}

/**
 * Per-engine verdict for a report row. Checks prefixed with an engine name
 * belong to that engine; checks prefixed with neither ("PSNR fastconv vs
 * ffmpeg", "lossless: decoded pixels identical", ...) compare both contenders
 * and therefore count for both rows - a failed shared check never leaves a row
 * green.
 */
fun engineValidationPassed(engine: EngineKind, run: EngineRun, checks: List<ValidationCheck>): Boolean? {
    if (run.failure != null) return false
    val relevant = checks.filter { check ->
        check.label.startsWith(engine.checkName()) ||
            EngineKind.entries.none { check.label.startsWith(it.checkName()) }
    }
    if (relevant.isEmpty()) return null
    return relevant.all { it.passed }
}

/** What a probe could read from an output file; null fields mean "unknown". */
data class ProbedMedia(
    val label: String,
    val width: Int? = null,
    val height: Int? = null,
    val durationMs: Long? = null,
    val failure: String? = null,
)

/**
 * Duration/dimension probe. Uses ffprobe when the located ffmpeg ships one,
 * otherwise MediaMetadataRetriever - the report always names which one ran
 * ("ffprobe-style (MediaMetadataRetriever)" when ffprobe is absent).
 */
class MediaProbe(private val ffprobe: FfmpegTool?) {

    val label: String
        get() = if (ffprobe != null) "ffprobe" else RETRIEVER_LABEL

    suspend fun probe(file: File): ProbedMedia =
        if (ffprobe != null) probeWithFfprobe(ffprobe, file) else probeWithRetriever(file)

    private suspend fun probeWithFfprobe(tool: FfmpegTool, file: File): ProbedMedia {
        val binary = tool.path
        // Fail closed: a companion selected at discovery must carry a verified
        // identity, and it must still match. An absent identity is refused
        // instead of executed; a replaced probe likewise.
        val identity = tool.identity
        if (identity == null || !FfmpegIdentity.matches(File(binary), identity)) {
            val reason = if (identity == null) {
                "has no verified identity"
            } else {
                "changed after discovery"
            }
            return ProbedMedia(
                label = "ffprobe",
                failure = "ffprobe at $binary $reason; refusing to execute it",
            )
        }
        val result = FfmpegProcess(binary).run(
            listOf(
                "-v", "error",
                "-show_entries", "stream=width,height,duration",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1",
                file.absolutePath,
            ),
        )
        if (!result.succeeded) {
            return ProbedMedia(
                label = "ffprobe",
                failure = "ffprobe exited with code ${result.exitCode}: ${result.output.trim().takeLast(300)}",
            )
        }
        val values = result.output.lineSequence()
            .mapNotNull { line ->
                val key = line.substringBefore("=", "").trim()
                val value = line.substringAfter("=", "").trim()
                if (key.isEmpty()) null else key to value
            }
            .toMap()
        return ProbedMedia(
            label = "ffprobe",
            width = values["width"]?.toIntOrNull(),
            height = values["height"]?.toIntOrNull(),
            durationMs = values["duration"]?.toDoubleOrNull()?.let { (it * 1000).toLong() },
        )
    }

    private fun probeWithRetriever(file: File): ProbedMedia {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(file.absolutePath)
            ProbedMedia(
                label = RETRIEVER_LABEL,
                width = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                    ?.toIntOrNull(),
                height = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                    ?.toIntOrNull(),
                durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull(),
            )
        } catch (failure: RuntimeException) {
            // The retriever throws on formats it cannot parse; callers show the
            // failure instead of treating the output as valid.
            ProbedMedia(label = RETRIEVER_LABEL, failure = failure.message)
        } finally {
            try {
                retriever.release()
            } catch (close: Exception) {
                // Releasing a failed retriever is best effort; the probe result
                // already carries the real failure (release declares IOException
                // but implementations may throw runtime exceptions).
            }
        }
    }

    companion object {
        const val RETRIEVER_LABEL = "ffprobe-style (MediaMetadataRetriever)"
    }
}

/** Exact pixel dimensions of a decodable image. */
data class ImageBounds(val width: Int, val height: Int)

/**
 * Decodes an output image to sampled ARGB pixels for PSNR/exactness checks.
 * BitmapFactory handles PNG/JPEG/WebP/GIF/BMP; formats it cannot read (QOI)
 * are first converted to PNG with the located ffmpeg, outside the timed run.
 * The converted scratch file is always deleted, so a later call never samples
 * a stale decode.
 */
class OutputImageDecoder(
    private val ffmpeg: FfmpegTool?,
    private val scratchDir: File,
) {

    suspend fun decode(file: File, maxPixels: Int = MAX_SAMPLED_PIXELS): SampledImage? {
        decodeWithBitmapFactory(file, maxPixels)?.let { return it }
        val converted = convertToPng(file) ?: return null
        return try {
            decodeWithBitmapFactory(converted, maxPixels)
        } finally {
            converted.delete()
        }
    }

    /** Full-size dimensions, converting through ffmpeg for formats BitmapFactory cannot read (QOI). */
    suspend fun bounds(file: File): ImageBounds? {
        bitmapFactoryBounds(file)?.let { return it }
        val converted = convertToPng(file) ?: return null
        return try {
            bitmapFactoryBounds(converted)
        } finally {
            converted.delete()
        }
    }

    /** Converts [file] to PNG with the located ffmpeg; null when unavailable or it failed. */
    private suspend fun convertToPng(file: File): File? {
        val tool = ffmpeg ?: return null
        val converted = File(scratchDir, "${file.nameWithoutExtension}-decoded.png")
        val result = FfmpegProcess(tool.path).run(
            listOf(
                "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                "-i", file.absolutePath,
                converted.absolutePath,
            ),
        )
        return if (result.succeeded) converted else null
    }

    private fun bitmapFactoryBounds(file: File): ImageBounds? {
        if (!file.isFile) return null
        qoiBounds(file)?.let { return it }
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
        return ImageBounds(bounds.outWidth, bounds.outHeight)
    }

    /**
     * QOI's 14-byte header carries the dimensions; BitmapFactory cannot read
     * QOI at all, and without ffmpeg (fastconv-only mode) there is nothing to
     * convert it to PNG first - so the header is parsed directly.
     */
    private fun qoiBounds(file: File): ImageBounds? {
        val header = ByteArray(QOI_HEADER_BYTES)
        val read = try {
            file.inputStream().use { stream ->
                var total = 0
                // Single read() calls may return fewer bytes than requested.
                while (total < header.size) {
                    val n = stream.read(header, total, header.size - total)
                    if (n < 0) break
                    total += n
                }
                total
            }
        } catch (failure: IOException) {
            return null
        }
        if (read < QOI_HEADER_BYTES) return null
        if (!header.copyOf(QOI_MAGIC.size).contentEquals(QOI_MAGIC)) return null
        fun beInt(offset: Int): Int =
            ((header[offset].toInt() and 0xFF) shl 24) or
                ((header[offset + 1].toInt() and 0xFF) shl 16) or
                ((header[offset + 2].toInt() and 0xFF) shl 8) or
                (header[offset + 3].toInt() and 0xFF)
        val width = beInt(QOI_WIDTH_OFFSET)
        val height = beInt(QOI_HEIGHT_OFFSET)
        if (width <= 0 || height <= 0) return null
        return ImageBounds(width, height)
    }

    private fun decodeWithBitmapFactory(file: File, maxPixels: Int): SampledImage? {
        val bounds = bitmapFactoryBounds(file) ?: return null
        var sampleSize = 1
        while ((bounds.width / sampleSize).toLong() * (bounds.height / sampleSize) > maxPixels) {
            sampleSize *= 2
        }
        val options = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        val bitmap = BitmapFactory.decodeFile(file.absolutePath, options) ?: return null
        return try {
            val pixels = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            ImageMetrics.downsample(pixels, bitmap.width, bitmap.height, maxPixels)
        } finally {
            bitmap.recycle()
        }
    }

    companion object {
        /** 256x256 is plenty for a PSNR and keeps two decoded images small. */
        const val MAX_SAMPLED_PIXELS = 256 * 256

        private const val QOI_HEADER_BYTES = 14
        private const val QOI_WIDTH_OFFSET = 4
        private const val QOI_HEIGHT_OFFSET = 8
        private val QOI_MAGIC = byteArrayOf(
            'q'.code.toByte(),
            'o'.code.toByte(),
            'i'.code.toByte(),
            'f'.code.toByte(),
        )
    }
}

/**
 * Objective per-run-set validation: output exists and is non-empty, dimensions
 * match the fixture, audio/video duration is within tolerance, and image
 * presets compare fastconv against ffmpeg (exact pixels for lossless, PSNR for
 * lossy). Every check is returned, passing or failing - the report prints all.
 */
object BenchmarkValidator {

    suspend fun validate(
        preset: BenchmarkPreset,
        fixture: PreparedFixture,
        fastconv: EngineRun,
        /** Null in fastconv-only mode; the cross-contender checks are then recorded as skipped. */
        ffmpeg: EngineRun?,
        probe: MediaProbe,
        decoder: OutputImageDecoder,
    ): List<ValidationCheck> {
        val checks = mutableListOf<ValidationCheck>()
        checks += engineChecks(EngineKind.FASTCONV, fastconv)
        val fastconvFile = fastconv.outputPath?.let(::File)
        if (ffmpeg == null) {
            // fastconv-only mode: validate the fastconv output on its own, then
            // record explicitly that nothing compared it against ffmpeg.
            // passed=true keeps the fastconv row green - the entry is a marker,
            // not a claim - and its detail starts with "skipped" so the report
            // can never be read as a completed comparison.
            if (fastconvFile != null) {
                checks += fastconvOnlyChecks(preset, fixture, fastconvFile, probe, decoder)
            }
            checks += ValidationCheck(
                "ffmpeg comparison skipped (fastconv-only mode)",
                passed = true,
                detail = "no PSNR/exactness cross-checks without an ffmpeg output",
            )
            return checks
        }
        checks += engineChecks(EngineKind.FFMPEG, ffmpeg)
        val ffmpegFile = ffmpeg.outputPath?.let(::File)
        if (fastconvFile == null || ffmpegFile == null) {
            checks += ValidationCheck(
                "both contenders produced an output to compare",
                false,
                "fastconv=${fastconv.outputPath ?: "none"}, ffmpeg=${ffmpeg.outputPath ?: "none"}",
            )
            return checks
        }

        when (preset.fixture) {
            FixtureKind.IMAGE -> checks += imageChecks(preset, fixture, fastconvFile, ffmpegFile, decoder)
            FixtureKind.ANIMATED, FixtureKind.STACK ->
                checks += frameSequenceChecks(fixture, fastconvFile, ffmpegFile, decoder)
            FixtureKind.AUDIO, FixtureKind.VIDEO -> checks += mediaChecks(
                fixture,
                listOf(EngineKind.FASTCONV to fastconvFile, EngineKind.FFMPEG to ffmpegFile),
                probe,
            )
        }
        return checks
    }

    /** fastconv-only structure checks: no second contender, so no cross-comparison. */
    private suspend fun fastconvOnlyChecks(
        preset: BenchmarkPreset,
        fixture: PreparedFixture,
        fastconvFile: File,
        probe: MediaProbe,
        decoder: OutputImageDecoder,
    ): List<ValidationCheck> = when (preset.fixture) {
        FixtureKind.IMAGE, FixtureKind.ANIMATED, FixtureKind.STACK -> {
            val width = fixture.width
            val height = fixture.height
            if (width != null && height != null) {
                listOf(boundsCheck(decoder, EngineKind.FASTCONV, fastconvFile, width, height))
            } else {
                listOf(
                    ValidationCheck(
                        "fastconv output decodable",
                        decoder.decode(fastconvFile) != null,
                        fastconvFile.absolutePath,
                    ),
                )
            }
        }

        FixtureKind.AUDIO, FixtureKind.VIDEO ->
            mediaChecks(fixture, listOf(EngineKind.FASTCONV to fastconvFile), probe)
    }

    private fun engineChecks(engine: EngineKind, run: EngineRun): List<ValidationCheck> {
        val name = engine.checkName()
        val file = run.outputPath?.let(::File)
        val exists = file?.isFile == true
        val size = file?.length() ?: 0L
        return listOf(
            ValidationCheck("$name exit status", run.failure == null, run.failure ?: "ok"),
            ValidationCheck("$name output exists", exists, file?.absolutePath ?: "no output written"),
            ValidationCheck("$name output size > 0", exists && size > 0, formatBytes(size)),
        )
    }

    private suspend fun imageChecks(
        preset: BenchmarkPreset,
        fixture: PreparedFixture,
        fastconvFile: File,
        ffmpegFile: File,
        decoder: OutputImageDecoder,
    ): List<ValidationCheck> {
        val checks = mutableListOf<ValidationCheck>()
        val expectedWidth = fixture.width
        val expectedHeight = fixture.height
        // Exactness is only meaningful on every decoded pixel, so lossless
        // presets decode at the fixture's full resolution; the sampling cap
        // stays for PSNR, where a downsampled proxy is enough.
        val decodeCap = if (
            preset.validation == ValidationMode.LOSSLESS_PIXELS &&
            expectedWidth != null && expectedHeight != null
        ) {
            (expectedWidth.toLong() * expectedHeight).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        } else {
            OutputImageDecoder.MAX_SAMPLED_PIXELS
        }
        val fastconvImage = decoder.decode(fastconvFile, decodeCap)
        val ffmpegImage = decoder.decode(ffmpegFile, decodeCap)
        if (expectedWidth != null && expectedHeight != null) {
            // Full-size bounds, not the sampled decode: downsampling keeps the
            // aspect ratio but not the exact pixel dimensions.
            checks += boundsCheck(decoder, EngineKind.FASTCONV, fastconvFile, expectedWidth, expectedHeight)
            checks += boundsCheck(decoder, EngineKind.FFMPEG, ffmpegFile, expectedWidth, expectedHeight)
        }
        if (fastconvImage == null || ffmpegImage == null) {
            checks += ValidationCheck(
                "decoded pixels available for comparison",
                false,
                "fastconv=${fastconvImage != null}, ffmpeg=${ffmpegImage != null}",
            )
            return checks
        }
        if (fastconvImage.width != ffmpegImage.width || fastconvImage.height != ffmpegImage.height) {
            checks += ValidationCheck(
                "contender dimensions match each other",
                false,
                "fastconv ${fastconvImage.width}x${fastconvImage.height} vs ffmpeg ${ffmpegImage.width}x${ffmpegImage.height}",
            )
            return checks
        }
        val psnr = ImageMetrics.psnrDb(fastconvImage.pixels, ffmpegImage.pixels)
        checks += ValidationCheck(
            "PSNR fastconv vs ffmpeg",
            when (preset.validation) {
                ValidationMode.LOSSY_PSNR -> psnr >= ImageMetrics.MIN_LOSSY_PSNR_DB
                else -> true
            },
            if (psnr.isInfinite()) "identical pixels" else String.format(Locale.ROOT, "%.2f dB", psnr),
        )
        if (preset.validation == ValidationMode.LOSSLESS_PIXELS) {
            checks += ValidationCheck(
                "lossless: decoded pixels identical",
                ImageMetrics.exactRgb(fastconvImage.pixels, ffmpegImage.pixels),
                "exact RGB comparison on sampled pixels",
            )
        }
        return checks
    }

    private suspend fun frameSequenceChecks(
        fixture: PreparedFixture,
        fastconvFile: File,
        ffmpegFile: File,
        decoder: OutputImageDecoder,
    ): List<ValidationCheck> {
        val width = fixture.width
        val height = fixture.height
        if (width == null || height == null) return emptyList()
        return listOf(
            boundsCheck(decoder, EngineKind.FASTCONV, fastconvFile, width, height),
            boundsCheck(decoder, EngineKind.FFMPEG, ffmpegFile, width, height),
        )
    }

    private suspend fun mediaChecks(
        fixture: PreparedFixture,
        engines: List<Pair<EngineKind, File>>,
        probe: MediaProbe,
    ): List<ValidationCheck> {
        val checks = mutableListOf<ValidationCheck>()
        val expectedDuration = fixture.durationMs
        for ((engineKind, file) in engines) {
            val engine = engineKind.checkName()
            val probed = probe.probe(file)
            if (probed.failure != null) {
                checks += ValidationCheck("$engine ${probed.label} probe", false, probed.failure)
                continue
            }
            val width = fixture.width
            val height = fixture.height
            if (width != null && height != null) {
                checks += ValidationCheck(
                    "$engine dimensions (${probed.label})",
                    probed.width == width && probed.height == height,
                    "expected ${width}x$height, got ${probed.width ?: "?"}x${probed.height ?: "?"}",
                )
            }
            if (expectedDuration != null) {
                val actual = probed.durationMs
                val tolerance = max(MIN_DURATION_TOLERANCE_MS, expectedDuration / 10)
                checks += ValidationCheck(
                    "$engine duration (${probed.label})",
                    actual != null && abs(actual - expectedDuration) <= tolerance,
                    "expected ${expectedDuration} ms +/- $tolerance, got ${actual ?: "?"} ms",
                )
            }
        }
        return checks
    }

    private suspend fun boundsCheck(
        decoder: OutputImageDecoder,
        engine: EngineKind,
        file: File,
        expectedWidth: Int,
        expectedHeight: Int,
    ): ValidationCheck {
        // Goes through the decoder so formats BitmapFactory cannot read (QOI)
        // are converted first instead of comparing -1x-1 against the fixture.
        val bounds = decoder.bounds(file)
        return ValidationCheck(
            "${engine.checkName()} dimensions",
            bounds != null && bounds.width == expectedWidth && bounds.height == expectedHeight,
            "expected ${expectedWidth}x$expectedHeight, got " +
                (bounds?.let { "${it.width}x${it.height}" } ?: "unreadable"),
        )
    }

    /** Encoder delay and container rounding make exact durations impossible. */
    const val MIN_DURATION_TOLERANCE_MS = 300L
}
