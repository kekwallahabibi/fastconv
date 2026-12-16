package com.fastconv.android.ui.benchmark

import com.fastconv.android.R

/**
 * The head-to-head preset catalog.
 *
 * Fairness rule (AGENTS.md #9): both contenders get the same input and the
 * same compression class - lossless vs lossless, lossy vs lossy at a
 * comparable quality/bitrate. Every entry names the exact ffmpeg argv and the
 * fastconv parameters in the report; entries whose ffmpeg encoder is missing
 * from the located build fail loudly instead of being hidden.
 *
 * Desktop source of truth: `xtask/src/bench.rs` (head-to-head suite) with
 * fixtures from `xtask/src/fixtures.rs`. The citations per preset are kept in
 * apps/android/README.md; sizes and image content differ deliberately because
 * this runs on an emulator-sized budget.
 */
object BenchmarkPresets {

    private val allPresets: List<BenchmarkPreset> = listOf(
        BenchmarkPreset(
            id = "image_png_to_webp_lossless",
            labelRes = R.string.benchmark_preset_png_webp_lossless,
            fairnessNoteRes = R.string.benchmark_fairness_png_webp_lossless,
            fixture = FixtureKind.IMAGE,
            outputExtension = "webp",
            validation = ValidationMode.LOSSLESS_PIXELS,
            fastconv = FastconvPlan.Image(format = "webp", lossless = true),
            // xtask bench.rs: png_to_webp (ffmpeg libwebp q=80); lossless is the
            // only class where "same settings both sides" is exactly provable.
            ffmpeg = FfmpegPlan.SingleInput(listOf("-c:v", "libwebp", "-lossless", "1")),
        ),
        BenchmarkPreset(
            id = "image_png_to_jpeg_q85",
            labelRes = R.string.benchmark_preset_png_jpeg_q85,
            fairnessNoteRes = R.string.benchmark_fairness_png_jpeg_q85,
            fixture = FixtureKind.IMAGE,
            outputExtension = "jpg",
            validation = ValidationMode.LOSSY_PSNR,
            fastconv = FastconvPlan.Image(format = "jpeg", quality = 85u),
            // xtask bench.rs compares fastconv q=80 with mjpeg -q:v 3; the
            // numeric scales are not equivalent, which the note says honestly.
            ffmpeg = FfmpegPlan.SingleInput(
                listOf("-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "3"),
            ),
        ),
        BenchmarkPreset(
            id = "image_png_to_png_lossless",
            labelRes = R.string.benchmark_preset_png_png_lossless,
            fairnessNoteRes = R.string.benchmark_fairness_png_png_lossless,
            fixture = FixtureKind.IMAGE,
            outputExtension = "png",
            validation = ValidationMode.LOSSLESS_PIXELS,
            fastconv = FastconvPlan.Image(format = "png"),
            ffmpeg = FfmpegPlan.SingleInput(listOf("-c:v", "png")),
        ),
        BenchmarkPreset(
            id = "image_png_to_qoi",
            labelRes = R.string.benchmark_preset_png_qoi,
            fairnessNoteRes = R.string.benchmark_fairness_png_qoi,
            fixture = FixtureKind.IMAGE,
            outputExtension = "qoi",
            validation = ValidationMode.LOSSLESS_PIXELS,
            fastconv = FastconvPlan.Image(format = "qoi"),
            // xtask bench.rs: png_to_qoi pairs this with `-c:v qoi`.
            ffmpeg = FfmpegPlan.SingleInput(listOf("-c:v", "qoi")),
        ),
        BenchmarkPreset(
            id = "audio_wav_to_mp3_192k",
            labelRes = R.string.benchmark_preset_wav_mp3,
            fairnessNoteRes = R.string.benchmark_fairness_wav_mp3,
            fixture = FixtureKind.AUDIO,
            outputExtension = "mp3",
            validation = ValidationMode.STRUCTURE,
            fastconv = FastconvPlan.Audio(format = "mp3", bitrateKbps = 192u),
            ffmpeg = FfmpegPlan.SingleInput(listOf("-c:a", "libmp3lame", "-b:a", "192k")),
        ),
        BenchmarkPreset(
            id = "video_mov_to_mkv_remux",
            labelRes = R.string.benchmark_preset_mov_mkv,
            fairnessNoteRes = R.string.benchmark_fairness_mov_mkv,
            fixture = FixtureKind.VIDEO,
            outputExtension = "mkv",
            validation = ValidationMode.STRUCTURE,
            fastconv = FastconvPlan.Remux(format = "mkv"),
            ffmpeg = FfmpegPlan.SingleInput(listOf("-c", "copy", "-f", "matroska")),
        ),
        BenchmarkPreset(
            id = "stack_frames_to_gif",
            labelRes = R.string.benchmark_preset_stack_gif,
            fairnessNoteRes = R.string.benchmark_fairness_stack_gif,
            fixture = FixtureKind.STACK,
            outputExtension = "gif",
            validation = ValidationMode.STRUCTURE,
            fastconv = FastconvPlan.Stack(format = "gif", fps = 2.0),
            ffmpeg = FfmpegPlan.FrameSequence(
                fps = 2.0,
                codecArgs = listOf("-c:v", "gif", "-loop", "0"),
            ),
        ),
        BenchmarkPreset(
            id = "animated_frames_to_webp",
            labelRes = R.string.benchmark_preset_frames_webp,
            fairnessNoteRes = R.string.benchmark_fairness_frames_webp,
            fixture = FixtureKind.ANIMATED,
            outputExtension = "webp",
            validation = ValidationMode.STRUCTURE,
            fastconv = FastconvPlan.Stack(format = "webp", fps = 2.0),
            ffmpeg = FfmpegPlan.FrameSequence(
                fps = 2.0,
                codecArgs = listOf("-c:v", "libwebp_anim", "-loop", "0"),
            ),
        ),
    )

    /** Every preset, in menu order. */
    val all: List<BenchmarkPreset> get() = allPresets

    /** Presets the selected fixture can feed; never empty for a real fixture. */
    fun forFixture(fixture: FixtureKind): List<BenchmarkPreset> =
        allPresets.filter { it.fixture == fixture }

    fun byId(id: String): BenchmarkPreset? = allPresets.firstOrNull { it.id == id }
}
