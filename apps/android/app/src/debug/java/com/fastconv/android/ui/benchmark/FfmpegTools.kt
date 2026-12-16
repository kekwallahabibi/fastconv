package com.fastconv.android.ui.benchmark

import android.content.Context
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext

/** Where a located tool came from; every hit is labelled in the UI and report. */
enum class FfmpegSource { USER_INPUT, BUNDLED_LIB, TMP }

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
 * (a) the path typed on the benchmark screen, (b) a bundled debug binary in
 * the app's native library directory (`jniLibs/<abi>/libffmpeg.so`), (c)
 * `/data/local/tmp/ffmpeg`. Only the native library directory is guaranteed
 * executable by the app on API 29+: files in the app home directory can no
 * longer be exec'd there. Pure so the order is unit-tested.
 */
object FfmpegSearchOrder {
    const val TMP_FFMPEG: String = "/data/local/tmp/ffmpeg"

    /** Name of the optional bundled binary inside the native library directory. */
    const val BUNDLED_FFMPEG: String = "libffmpeg.so"

    fun candidates(
        userPath: String?,
        nativeLibPath: String?,
        tmpPath: String = TMP_FFMPEG,
    ): List<FfmpegCandidate> = listOfNotNull(
        userPath?.trim()?.takeIf { it.isNotEmpty() }?.let { FfmpegCandidate(it, FfmpegSource.USER_INPUT) },
        nativeLibPath?.let { FfmpegCandidate(it, FfmpegSource.BUNDLED_LIB) },
        FfmpegCandidate(tmpPath, FfmpegSource.TMP),
    )
}

data class FfmpegCandidate(val path: String, val source: FfmpegSource)

/**
 * Locates ffmpeg/ffprobe on the device.
 *
 * A bundled debug binary is optional: drop it at
 * `src/debug/jniLibs/<abi>/libffmpeg.so` and the debug manifest's
 * `extractNativeLibs` makes the platform unpack it into the native library
 * directory, the one app-owned location Android allows to execute on API 29+.
 * Nothing is cached in app data, so a rebuilt APK always wins.
 *
 * ffprobe is accepted only from the same directory as the selected ffmpeg, so
 * a probe from another install can never validate this run's outputs.
 */
class FfmpegLocator(private val context: Context) {

    fun locate(userPath: String?): FfmpegLookup {
        val notes = mutableListOf<String>()
        val candidates = FfmpegSearchOrder.candidates(
            userPath = userPath,
            nativeLibPath = bundledFfmpegPath(),
        )
        val tool = candidates
            .firstOrNull { isExecutableFile(it.path) }
            ?.let { FfmpegTool(it.path, it.source) }
        val ffprobe = tool?.let { probeBeside(it) }
        if (tool == null) {
            notes += "no executable ffmpeg found in: ${candidates.joinToString(", ") { it.path }}"
        }
        return FfmpegLookup(tool = tool, ffprobe = ffprobe, notes = notes)
    }

    /** `nativeLibraryDir/libffmpeg.so`, or null when the platform did not extract libs. */
    private fun bundledFfmpegPath(): String? {
        val dir = context.applicationInfo.nativeLibraryDir ?: return null
        if (dir.isEmpty()) return null
        return File(dir, FfmpegSearchOrder.BUNDLED_FFMPEG).absolutePath
    }

    /** ffprobe next to the selected ffmpeg only, plain or `lib`-prefixed. */
    private fun probeBeside(ffmpeg: FfmpegTool): FfmpegTool? {
        val dir = File(ffmpeg.path).parentFile ?: return null
        val probe = listOf("ffprobe", "libffprobe.so")
            .map { File(dir, it) }
            .firstOrNull { isExecutableFile(it.absolutePath) }
            ?: return null
        return FfmpegTool(probe.absolutePath, ffmpeg.source)
    }

    private fun isExecutableFile(path: String): Boolean {
        val file = File(path)
        return file.isFile && file.canExecute()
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
