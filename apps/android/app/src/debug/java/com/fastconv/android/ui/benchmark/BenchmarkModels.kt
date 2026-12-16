package com.fastconv.android.ui.benchmark

import androidx.annotation.StringRes
import com.fastconv.android.R

/**
 * Fixture families the debug menu can generate on device.
 *
 * Mirrors the desktop fixture set in `xtask/src/fixtures.rs` at a much smaller
 * scale: emulator-friendly sizes, same media kinds. Sizes differ deliberately
 * (mobile), the mapping is documented in apps/android/README.md.
 */
enum class FixtureKind(@StringRes val labelRes: Int) {
    IMAGE(R.string.benchmark_fixture_image),
    AUDIO(R.string.benchmark_fixture_audio),
    VIDEO(R.string.benchmark_fixture_video),

    /** Frame sequence to an animated WebP target (needs libwebp_anim in ffmpeg). */
    ANIMATED(R.string.benchmark_fixture_animated),

    /** Frame sequence to an animated GIF target. */
    STACK(R.string.benchmark_fixture_stack),
}

/** The two contenders of a benchmark run. */
enum class EngineKind { FASTCONV, FFMPEG }

/**
 * Which contenders a run schedules. fastconv-only never silently drops the
 * comparison: results, report and validation all label ffmpeg as skipped.
 */
enum class BenchmarkMode {
    /** Both engines run and are compared (speedup, PSNR/exactness). */
    COMPARISON,

    /** Only fastconv runs; ffmpeg is skipped by explicit user choice. */
    FASTCONV_ONLY,
    ;

    /** Stable English label for the report (the UI localizes its own). */
    fun reportLabel(): String = when (this) {
        COMPARISON -> "comparison"
        FASTCONV_ONLY -> "fastconv-only"
    }
}

/**
 * What a fastconv run does, expressed as plain data so the runner maps it to
 * the injected [com.fastconv.android.FastconvEngine] calls and unit tests can
 * assert the fairness pairing without touching the engine.
 */
sealed interface FastconvPlan {
    data class Image(
        val format: String,
        val quality: UByte? = null,
        val lossless: Boolean = false,
    ) : FastconvPlan

    data class Audio(
        val format: String,
        val bitrateKbps: UInt? = null,
    ) : FastconvPlan

    data class Remux(val format: String) : FastconvPlan

    data class Video(
        val format: String,
        val vcodec: String,
        val acodec: String?,
        val quality: UByte?,
    ) : FastconvPlan

    data class Stack(
        val format: String,
        val fps: Double,
        val quality: UByte? = null,
        val loopCount: UShort? = 0u,
    ) : FastconvPlan

    /** Human-readable parameters for the report (not localized: technical). */
    fun describe(): String = when (this) {
        is Image -> "convertImage(format=$format, quality=${quality ?: "-"}, lossless=$lossless)"
        is Audio -> "convertAudio(format=$format, bitrateKbps=${bitrateKbps ?: "-"})"
        is Remux -> "remuxVideo(format=$format)"
        is Video -> "transcodeVideo(format=$format, vcodec=$vcodec, acodec=${acodec ?: "-"}, quality=${quality ?: "-"})"
        is Stack -> "stackImages(format=$format, fps=$fps, quality=${quality ?: "-"}, loopCount=${loopCount ?: "-"})"
    }
}

/**
 * What the ffmpeg contender runs. [args] builds the exact argv (a list, never a
 * shell string) after the ffmpeg binary for the given inputs and output.
 */
sealed interface FfmpegPlan {
    fun args(inputs: List<String>, output: String): List<String>

    /** One input file (image, audio or video). */
    data class SingleInput(val codecArgs: List<String>) : FfmpegPlan {
        override fun args(inputs: List<String>, output: String): List<String> =
            base() + listOf("-i", inputs.single()) + codecArgs + output
    }

    /**
     * Image-sequence input, e.g. stacked PNG frames. `-start_number 1` matches
     * the frame_01.png first frame (the image2 demuxer defaults to 0), and
     * `-framerate` must precede `-i` as an input option.
     */
    data class FrameSequence(val fps: Double, val codecArgs: List<String>) : FfmpegPlan {
        override fun args(inputs: List<String>, output: String): List<String> =
            base() + listOf("-start_number", "1", "-framerate", fpsLabel(fps), "-i", inputs.single()) +
                codecArgs + output
    }

    companion object {
        fun base(): List<String> =
            listOf("-hide_banner", "-nostdin", "-loglevel", "error", "-y")

        /** Compacts whole rates to "2" and keeps fractional ones as "29.97". */
        fun fpsLabel(fps: Double): String =
            if (fps % 1.0 == 0.0) fps.toInt().toString() else fps.toString()
    }
}

/** How outputs are validated once both contenders have run. */
enum class ValidationMode {
    /** Lossless preset: the decoded RGB pixels of both outputs must be identical. */
    LOSSLESS_PIXELS,

    /** Lossy preset: PSNR between both decoded outputs must reach the labelled bar. */
    LOSSY_PSNR,

    /** Audio/video/animation: structure only (size, dimensions, duration). */
    STRUCTURE,
}

/**
 * One fair head-to-head preset: the same source, the same compression class on
 * both contenders, plus the exact parameters shown in the report.
 */
data class BenchmarkPreset(
    val id: String,
    @StringRes val labelRes: Int,
    @StringRes val fairnessNoteRes: Int,
    val fixture: FixtureKind,
    val outputExtension: String,
    val validation: ValidationMode,
    val fastconv: FastconvPlan,
    val ffmpeg: FfmpegPlan,
)

/** One objective check of a run set, rendered PASS/FAIL in the report. */
data class ValidationCheck(
    val label: String,
    val passed: Boolean,
    val detail: String = "",
)

/** Measured repeats of one contender; warm-up runs are already dropped. */
data class EngineRun(
    val engine: EngineKind,
    val samplesMs: List<Double>,
    val outputPath: String? = null,
    val outputBytes: Long? = null,
    /** Non-null when the contender failed; the report keeps the message. */
    val failure: String? = null,
    /** Tail of ffmpeg's merged output (or the native error) for failures. */
    val stderrTail: String? = null,
)
