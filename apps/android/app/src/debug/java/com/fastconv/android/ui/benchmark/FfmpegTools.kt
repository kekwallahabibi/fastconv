package com.fastconv.android.ui.benchmark

import android.content.Context
import android.os.Build
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardOpenOption
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext

/** Where a located tool came from; every hit is labelled in the UI and report. */
enum class FfmpegSource { USER_INPUT, DEBUG_ASSET, FILES_DIR, TMP }

/** A located executable plus its provenance. */
data class FfmpegTool(val path: String, val source: FfmpegSource)

/** Result of the documented search; [tool] null means "blocking error card". */
data class FfmpegLookup(
    val tool: FfmpegTool?,
    val ffprobe: FfmpegTool?,
    val notes: List<String>,
)

/** Thrown when a tool process cannot start or is killed by the timeout. */
class BenchmarkToolException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * Documented ffmpeg search order, first executable hit wins:
 * (a) the path typed on the benchmark screen, (b) an extracted debug asset
 * (`filesDir/ffmpeg/<abi>/ffmpeg`), (c) `filesDir/ffmpeg/ffmpeg`, (d)
 * `/data/local/tmp/ffmpeg`. Pure so the order is unit-tested.
 */
object FfmpegSearchOrder {
    const val TMP_FFMPEG: String = "/data/local/tmp/ffmpeg"

    fun candidates(
        userPath: String?,
        extractedAssetPath: String?,
        filesDirPath: String?,
        tmpPath: String = TMP_FFMPEG,
    ): List<FfmpegCandidate> = listOfNotNull(
        userPath?.trim()?.takeIf { it.isNotEmpty() }?.let { FfmpegCandidate(it, FfmpegSource.USER_INPUT) },
        extractedAssetPath?.let { FfmpegCandidate(it, FfmpegSource.DEBUG_ASSET) },
        filesDirPath?.let { FfmpegCandidate(it, FfmpegSource.FILES_DIR) },
        FfmpegCandidate(tmpPath, FfmpegSource.TMP),
    )
}

data class FfmpegCandidate(val path: String, val source: FfmpegSource)

/**
 * Locates ffmpeg/ffprobe on the device. The debug asset is optional: when
 * `src/debug/assets/ffmpeg/<abi>/ffmpeg` exists it is extracted once into the
 * app files directory and made executable; its absence is not an error, the
 * other search locations still apply (README documents how to add it).
 */
class FfmpegLocator(private val context: Context) {

    fun locate(userPath: String?): FfmpegLookup {
        val abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a"
        val notes = mutableListOf<String>()
        val extracted = extractDebugAsset(abi, notes)
        val candidates = FfmpegSearchOrder.candidates(
            userPath = userPath,
            extractedAssetPath = extracted,
            filesDirPath = File(context.filesDir, "ffmpeg/ffmpeg").absolutePath,
        )
        val tool = candidates
            .firstOrNull { isExecutableFile(it.path) }
            ?.let { FfmpegTool(it.path, it.source) }
        val ffprobe = candidates
            .map { candidate ->
                FfmpegCandidate(
                    path = File(File(candidate.path).parentFile, "ffprobe").absolutePath,
                    source = candidate.source,
                )
            }
            .firstOrNull { isExecutableFile(it.path) }
            ?.let { FfmpegTool(it.path, it.source) }
        if (tool == null) {
            notes += "no executable ffmpeg found in: ${candidates.joinToString(", ") { it.path }}"
        }
        return FfmpegLookup(tool = tool, ffprobe = ffprobe, notes = notes)
    }

    private fun isExecutableFile(path: String): Boolean {
        val file = File(path)
        return file.isFile && file.canExecute()
    }

    private fun extractDebugAsset(abi: String, notes: MutableList<String>): String? {
        val target = File(context.filesDir, "ffmpeg/$abi/ffmpeg")
        if (target.isFile) {
            if (!target.canExecute() && !target.setExecutable(true)) {
                notes += "debug asset ffmpeg is not executable: $target"
                return null
            }
            return target.absolutePath
        }
        return try {
            context.assets.open("ffmpeg/$abi/ffmpeg").use { input ->
                val parent = target.parentFile
                if (parent == null || (!parent.isDirectory && !parent.mkdirs())) {
                    notes += "cannot create asset directory for $target"
                    return null
                }
                // Exclusive staging: never overwrite a partially extracted file.
                val temp = File(parent, "ffmpeg.tmp")
                Files.newOutputStream(
                    temp.toPath(),
                    StandardOpenOption.CREATE_NEW,
                    StandardOpenOption.WRITE,
                ).use { output -> input.copyTo(output) }
                if (!temp.renameTo(target)) {
                    temp.delete()
                    notes += "cannot move extracted ffmpeg into place: $target"
                    return null
                }
            }
            if (!target.setExecutable(true)) {
                notes += "extracted ffmpeg is not executable: $target"
                return null
            }
            target.absolutePath
        } catch (missing: FileNotFoundException) {
            // Optional asset: the other search locations still apply.
            null
        } catch (failure: IOException) {
            notes += "debug ffmpeg asset extraction failed: ${failure.message}"
            null
        }
    }
}

/** Exit status and capped merged output of one ffmpeg invocation. */
data class FfmpegResult(val exitCode: Int, val output: String, val timedOut: Boolean) {
    val succeeded: Boolean get() = exitCode == 0 && !timedOut
}

/**
 * Runs ffmpeg through [ProcessBuilder] with an argv list (never a shell
 * string), merged stderr, a drainer thread and a hard timeout. Cancellation
 * interrupts the wait and the finally block destroys the child process.
 */
class FfmpegProcess(
    private val binary: String,
    private val timeoutMs: Long = DEFAULT_TIMEOUT_MS,
) {

    suspend fun run(args: List<String>): FfmpegResult = withContext(Dispatchers.IO) {
        val process = try {
            ProcessBuilder(listOf(binary) + args)
                .redirectErrorStream(true)
                .start()
        } catch (failure: IOException) {
            throw BenchmarkToolException("could not start $binary: ${failure.message}", failure)
        }
        try {
            // The drainer keeps only a bounded tail, and every read/write of it
            // is synchronized: a drainer that outlives the join must never be
            // read concurrently (StringBuilder is not thread-safe).
            val output = StringBuilder()
            val outputLock = Any()
            val drainer = thread(name = "benchmark-ffmpeg-drainer", isDaemon = true) {
                process.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        synchronized(outputLock) {
                            output.appendLine(line)
                            val excess = output.length - MAX_OUTPUT_CHARS
                            if (excess > 0) output.delete(0, excess)
                        }
                    }
                }
            }
            val finished = runInterruptible { process.waitFor(timeoutMs, TimeUnit.MILLISECONDS) }
            val exitCode = if (finished) {
                process.exitValue()
            } else {
                process.destroyForcibly()
                process.waitFor(KILL_GRACE_MS, TimeUnit.MILLISECONDS)
                TIMEOUT_EXIT_CODE
            }
            // A drainer that outlives the join is left running: the bounded,
            // synchronized tail we have is still useful, waiting forever is not.
            drainer.join(DRAIN_JOIN_MS)
            FfmpegResult(
                exitCode = exitCode,
                output = synchronized(outputLock) { output.toString() },
                timedOut = !finished,
            )
        } finally {
            if (process.isAlive) process.destroyForcibly()
        }
    }

    companion object {
        const val DEFAULT_TIMEOUT_MS: Long = 120_000
        private const val KILL_GRACE_MS = 2_000L
        private const val DRAIN_JOIN_MS = 2_000L
        private const val MAX_OUTPUT_CHARS = 8_000
        private const val TIMEOUT_EXIT_CODE = -1
    }
}
