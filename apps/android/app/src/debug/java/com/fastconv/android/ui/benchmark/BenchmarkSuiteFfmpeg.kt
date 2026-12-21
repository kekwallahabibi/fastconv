package com.fastconv.android.ui.benchmark

import java.io.File
import java.util.Locale

/**
 * Which contenders the one-click suite runs per row.
 *
 * Order inside a row is grouped and sequential (documented choice): all
 * fastconv repeats and their validation finish before any ffmpeg repeat of
 * that row starts, then the next row begins. Rows never run in parallel and
 * the two contenders of one row never interleave, matching the suite's
 * strictly-sequential contract; the single-preset runner keeps its own
 * interleaved order.
 */
enum class SuiteSource {
    FASTCONV_ONLY,
    FFMPEG_ONLY,
    BOTH,
    ;

    val includesFastconv: Boolean get() = this != FFMPEG_ONLY
    val includesFfmpeg: Boolean get() = this != FASTCONV_ONLY

    /** Stable English label for reports. */
    fun reportLabel(): String = when (this) {
        FASTCONV_ONLY -> "fastconv-only"
        FFMPEG_ONLY -> "ffmpeg-only"
        BOTH -> "both (fastconv live + ffmpeg live)"
    }
}

/**
 * Default suite source once ffmpeg discovery settles: [SuiteSource.BOTH] when
 * a usable binary was found, otherwise [SuiteSource.FASTCONV_ONLY]. An
 * explicit user choice (see `suiteSourceLocked` in the ViewModel) is never
 * overridden by this; an explicitly chosen ffmpeg side without a binary
 * surfaces as a concrete per-row ffmpeg error instead of a silent skip.
 */
fun defaultSuiteSource(ffmpegAvailable: Boolean): SuiteSource =
    if (ffmpegAvailable) SuiteSource.BOTH else SuiteSource.FASTCONV_ONLY

/**
 * Runs one ffmpeg invocation for a suite row: argv list (never a shell
 * string), bounded captured output and a hard per-run timeout. The
 * production implementation delegates to [FfmpegProcess], whose coroutine
 * cancellation destroys the child process; unit tests inject scripted fakes
 * (success / timeout / missing binary / exec failure / cancellation).
 *
 * Implementations throw [BenchmarkToolException] when the binary cannot
 * start and rethrow [kotlinx.coroutines.CancellationException] on cancel.
 */
fun interface SuiteFfmpegExecutor {
    suspend fun run(binaryPath: String, args: List<String>, timeoutMs: Long): FfmpegResult
}

/** Production [SuiteFfmpegExecutor] backed by [FfmpegProcess]. */
object ProcessSuiteFfmpegExecutor : SuiteFfmpegExecutor {
    override suspend fun run(binaryPath: String, args: List<String>, timeoutMs: Long): FfmpegResult =
        FfmpegProcess(binaryPath, timeoutMs).run(args)
}

/**
 * [SuiteFfmpegExecutor] that re-verifies the probed binary's identity before
 * EVERY repeat and refuses to execute a replaced binary with a concrete
 * error. Closes the window between the one-time check at run start and the
 * later repeats (TOCTOU); the digest is computed on the caller's IO context.
 */
class IdentityBoundSuiteFfmpegExecutor(
    private val expectedIdentity: FfmpegBinaryIdentity?,
    private val delegate: SuiteFfmpegExecutor = ProcessSuiteFfmpegExecutor,
) : SuiteFfmpegExecutor {
    override suspend fun run(binaryPath: String, args: List<String>, timeoutMs: Long): FfmpegResult {
        if (!FfmpegIdentity.matches(File(binaryPath), expectedIdentity)) {
            throw BenchmarkToolException(
                "ffmpeg binary changed since it was probed; refusing to execute it: $binaryPath",
            )
        }
        return delegate.run(binaryPath, args, timeoutMs)
    }
}

/**
 * Fair ffmpeg argv (codec arguments only, after [FfmpegPlan.base]) for one
 * suite row, mirroring the canonical `xtask bench` pairings on the same
 * generated input the fastconv row converts:
 *
 * - png_to_jpeg: mjpeg `-q:v 3` (xtask `run_ffmpeg_jpeg_batch`)
 * - png_to_webp: libwebp `-quality 80` (xtask `run_ffmpeg_webp_batch`)
 * - png_to_avif: libsvtav1 preset 8 / crf 30 (xtask AVIF contender preference;
 *   builds without it fail the row loudly with ffmpeg's own error)
 * - png_to_gif: gif encoder; jpeg_to_png: png encoder
 * - wav audio rows: flac -5 / aac 128k / libopus 128k / libmp3lame 192k
 *   (xtask audio bench codec args; fastconv bitrates match the suite rows)
 * - video_remux_mp4_to_mkv: `-c copy -f matroska`
 * - video_transcode_h264: libx264 medium / crf 23 + audio copy (xtask
 *   `video_1080p60_h264_cpu`); fastconv runs its q80 CPU path, so this pairs
 *   the canonical CPU transcode settings rather than a numeric quality match.
 *
 * A build lacking an encoder fails that row with ffmpeg's concrete error;
 * nothing here invents a substitute encoder.
 */
fun suiteFfmpegCodecArgs(row: SuiteRow): List<String> = when (row.id) {
    "png_to_jpeg" -> listOf("-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "3")
    "png_to_jpeg_quality_30" -> listOf("-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "8")
    "png_to_jpeg_quality_95" -> listOf("-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "1")
    "png_to_webp" -> listOf("-c:v", "libwebp", "-quality", "80")
    "png_to_webp_lossless" -> listOf("-c:v", "libwebp", "-lossless", "1")
    "png_to_avif" -> listOf("-c:v", "libsvtav1", "-preset", "8", "-crf", "30", "-g", "1", "-svtav1-params", "tune=0")
    "png_to_gif" -> listOf("-c:v", "gif")
    "jpeg_to_png" -> listOf("-c:v", "png")
    "wav_to_flac" -> listOf("-c:a", "flac", "-compression_level", "5")
    "wav_to_aac" -> listOf("-c:a", "aac", "-b:a", "128k")
    "wav_to_opus" -> listOf("-c:a", "libopus", "-b:a", "128k")
    "wav_to_mp3" -> listOf("-c:a", "libmp3lame", "-b:a", "192k")
    "wav_to_mp3_bitrate_64k" -> listOf("-c:a", "libmp3lame", "-b:a", "64k")
    "video_remux_mp4_to_mkv", "video_remux_speed_control" -> listOf("-c", "copy", "-f", "matroska")
    "video_transcode_h264", "video_transcode_hwdecode_cpu" ->
        listOf("-c:v", "libx264", "-preset", "medium", "-crf", "23", "-c:a", "copy")

    "video_transcode_speed_unity" -> listOf("-c:v", "libx264", "-preset", "medium", "-crf", "23", "-c:a", "copy")
    "video_speed_2x_transcode" -> listOf("-vf", "setpts=PTS/2", "-c:v", "libx264", "-preset", "medium", "-crf", "23")
    "video_transcode_bitrate_400k" -> listOf("-c:v", "libx264", "-preset", "medium", "-b:v", "400k", "-c:a", "copy")
    "audio_speed_2x_mp3" -> listOf("-af", "atempo=2.0", "-c:a", "libmp3lame", "-b:a", "192k")
    "audio_speed_half_opus" -> listOf("-af", "atempo=0.5", "-c:a", "libopus", "-b:a", "128k")
    "video_extract_audio_aac" -> listOf("-vn", "-c:a", "aac", "-b:a", "128k")
    "video_extract_audio_mp3" -> listOf("-vn", "-c:a", "libmp3lame", "-b:a", "192k")
    "stack_frames_to_mp4" -> listOf("-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p")
    "stack_frames_to_mov" -> listOf("-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "3")
    "video_extract_frames_png", "video_extract_frames_jpeg" -> emptyList()
    else -> throw IllegalArgumentException("no ffmpeg argv mapping for suite row ${row.id}")
}

/**
 * Exact argv (after the binary) for one live ffmpeg suite run of [row] on
 * the row's generated input(s) into its per-repeat directory. Stack rows
 * use the image2 pattern over the generated frames; extraction rows write
 * a numbered frame pattern into the per-run directory.
 */
fun suiteFfmpegArgs(row: SuiteRow, inputFiles: List<File>, perRunDir: File, output: File): List<String> {
    val inputPath = inputFiles.first().absolutePath
    return when {
        row.stackVideo -> {
            val plan = row.plan as FastconvPlan.Stack
            val framesDir = inputFiles.first().parentFile
            val pattern = File(framesDir, "frame_%02d.png").absolutePath
            FfmpegPlan.FrameSequence(fps = plan.fps, codecArgs = suiteFfmpegCodecArgs(row))
                .args(listOf(pattern), output.absolutePath)
        }

        row.extractFrames -> {
            val pattern = File(perRunDir, "frame_%02d.${row.outputExtension}").absolutePath
            FfmpegPlan.base() + listOf(
                "-i", inputPath, "-frames:v", BenchmarkFixtures.FRAME_COUNT.toString(), pattern,
            )
        }

        else -> FfmpegPlan.SingleInput(suiteFfmpegCodecArgs(row))
            .args(listOf(inputPath), output.absolutePath)
    }
}

/** Human-readable ffmpeg pairing for reports, e.g. "ffmpeg (mjpeg qv=3)". */
fun suiteFfmpegToolLabel(row: SuiteRow): String = when (row.id) {
    "png_to_jpeg" -> "ffmpeg (mjpeg qv=3)"
    "png_to_webp" -> "ffmpeg (libwebp q=80)"
    "png_to_avif" -> "ffmpeg (libsvtav1 preset 8)"
    "png_to_gif" -> "ffmpeg (gif)"
    "jpeg_to_png" -> "ffmpeg (png)"
    "wav_to_flac" -> "ffmpeg (flac -5)"
    "wav_to_aac" -> "ffmpeg (aac 128k)"
    "wav_to_opus" -> "ffmpeg (libopus 128k)"
    "wav_to_mp3" -> "ffmpeg (libmp3lame 192k)"
    "video_remux_mp4_to_mkv" -> "ffmpeg (-c copy)"
    "video_transcode_h264" -> "ffmpeg (libx264 medium crf 23)"
    else -> "ffmpeg (${suiteFfmpegCodecArgs(row).joinToString(" ").lowercase(Locale.ROOT)})"
}
