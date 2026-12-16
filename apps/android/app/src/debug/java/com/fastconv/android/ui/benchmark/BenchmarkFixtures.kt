package com.fastconv.android.ui.benchmark

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.util.Locale
import kotlin.math.PI
import kotlin.math.sin

/** One generated fixture: input file(s) plus the metadata validation compares against. */
data class PreparedFixture(
    val kind: FixtureKind,
    val inputs: List<File>,
    /** `frame_%02d.png` pattern for ffmpeg image2 input, for frame sequences. */
    val ffmpegPattern: String? = null,
    val width: Int? = null,
    val height: Int? = null,
    val durationMs: Long? = null,
)

/**
 * Generates small deterministic fixtures on device in a fresh run directory.
 *
 * Same media kinds as the desktop generator in `xtask/src/fixtures.rs`, but
 * emulator-sized on purpose: 512x384 stills, 2 s audio, 320x240/2 s video and
 * 3-frame sequences instead of 4K batches. Nothing is read from the repo and
 * nothing is added to it - every byte is generated here.
 */
object BenchmarkFixtures {

    const val IMAGE_WIDTH = 512
    const val IMAGE_HEIGHT = 384
    const val FRAME_WIDTH = 320
    const val FRAME_HEIGHT = 240
    const val FRAME_COUNT = 3
    const val FRAME_FPS = 2.0
    const val AUDIO_SAMPLE_RATE = 44_100
    const val AUDIO_SECONDS = 2
    const val AUDIO_CHANNELS = 2
    const val VIDEO_WIDTH = 320
    const val VIDEO_HEIGHT = 240
    const val VIDEO_SECONDS = 2
    const val VIDEO_FPS = 30

    /**
     * Builds the fixture for [kind] under [dir]. The video fixture is the only
     * one that needs ffmpeg; [ffmpeg] must be non-null there, callers show the
     * actionable "ffmpeg missing" card otherwise.
     */
    suspend fun prepare(kind: FixtureKind, dir: File, ffmpeg: FfmpegTool?): PreparedFixture {
        if (!dir.isDirectory && !dir.mkdirs()) {
            throw BenchmarkToolException("cannot create fixture directory: $dir")
        }
        return when (kind) {
            FixtureKind.IMAGE -> {
                val file = File(dir, "image.png")
                writePng(drawStill(IMAGE_WIDTH, IMAGE_HEIGHT), file)
                PreparedFixture(kind, listOf(file), width = IMAGE_WIDTH, height = IMAGE_HEIGHT)
            }

            FixtureKind.AUDIO -> {
                val file = File(dir, "audio.wav")
                writeWavSine(file)
                PreparedFixture(
                    kind,
                    listOf(file),
                    width = null,
                    height = null,
                    durationMs = AUDIO_SECONDS * 1000L,
                )
            }

            FixtureKind.VIDEO -> {
                requireNotNull(ffmpeg) { "the video fixture needs ffmpeg" }
                val file = File(dir, "video.mov")
                generateTestsrcVideo(ffmpeg, file)
                PreparedFixture(
                    kind,
                    listOf(file),
                    width = VIDEO_WIDTH,
                    height = VIDEO_HEIGHT,
                    durationMs = VIDEO_SECONDS * 1000L,
                )
            }

            FixtureKind.ANIMATED, FixtureKind.STACK -> {
                val framesDir = File(dir, "frames")
                if (!framesDir.isDirectory && !framesDir.mkdirs()) {
                    throw BenchmarkToolException("cannot create frames directory: $framesDir")
                }
                val frames = (0 until FRAME_COUNT).map { index ->
                    val file = File(framesDir, frameName(index))
                    writePng(drawStill(FRAME_WIDTH, FRAME_HEIGHT, frame = index), file)
                    file
                }
                PreparedFixture(
                    kind,
                    frames,
                    ffmpegPattern = File(framesDir, "frame_%02d.png").absolutePath,
                    width = FRAME_WIDTH,
                    height = FRAME_HEIGHT,
                    durationMs = (FRAME_COUNT * 1000L / FRAME_FPS.toLong()).coerceAtLeast(1L),
                )
            }
        }
    }

    // Locale.ROOT: the name must match the literal frame_%02d.png ffmpeg pattern,
    // whatever digits the device locale would otherwise use.
    fun frameName(index: Int): String = String.format(Locale.ROOT, "frame_%02d.png", index + 1)

    private suspend fun generateTestsrcVideo(ffmpeg: FfmpegTool, target: File) {
        val result = FfmpegProcess(ffmpeg.path).run(
            listOf(
                "-y",
                "-f", "lavfi",
                "-i", "testsrc2=size=${VIDEO_WIDTH}x${VIDEO_HEIGHT}:rate=$VIDEO_FPS:duration=$VIDEO_SECONDS",
                // mjpeg wants full-range JPEG YUV; yuv420p makes the encoder
                // refuse on stock ffmpeg builds.
                "-pix_fmt", "yuvj420p",
                // mjpeg is a built-in encoder of every ffmpeg build and fastconv
                // decodes it; no optional libx264 dependency for fixture setup.
                "-c:v", "mjpeg",
                "-q:v", "3",
                "-an",
                // QuickTime writes the `jpeg` sample entry fastconv recognises;
                // the MP4 muxer writes `mp4v`, which its container parser drops.
                "-f", "mov",
                target.absolutePath,
            ),
        )
        if (!result.succeeded) {
            throw BenchmarkToolException(
                "ffmpeg could not generate the video fixture (exit ${result.exitCode}): " +
                    result.output.trim().takeLast(600),
            )
        }
        if (!target.isFile || target.length() == 0L) {
            throw BenchmarkToolException("ffmpeg produced no video fixture at $target")
        }
    }

    /** Deterministic gradient + grid + circle motif; [frame] shifts the hue. */
    private fun drawStill(width: Int, height: Int, frame: Int = 0): Bitmap {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val shift = frame * 40
        paint.shader = LinearGradient(
            0f,
            0f,
            width.toFloat(),
            height.toFloat(),
            intArrayOf(
                Color.rgb(20, 60 + shift, 120),
                Color.rgb(180, 90 + shift, 40),
                Color.rgb(40, 140, 110 + shift),
            ),
            null,
            Shader.TileMode.CLAMP,
        )
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), paint)
        paint.shader = null

        // Checkerboard adds high-frequency detail so codecs cannot win by
        // collapsing the image to a flat gradient.
        val cell = (width / 16).coerceAtLeast(8)
        paint.color = Color.argb(48, 255, 255, 255)
        var y = 0
        while (y < height) {
            var x = 0
            while (x < width) {
                if (((x / cell) + (y / cell)) % 2 == 0) {
                    canvas.drawRect(x.toFloat(), y.toFloat(), (x + cell).toFloat(), (y + cell).toFloat(), paint)
                }
                x += cell
            }
            y += cell
        }

        paint.color = Color.argb(220, 255, 240, 200)
        val radius = (height / 6).toFloat()
        val offset = frame * radius / 2f
        canvas.drawCircle(width / 3f + offset, height / 2f, radius, paint)
        paint.color = Color.argb(200, 30, 30, 60)
        canvas.drawCircle(width * 2 / 3f - offset, height / 3f, radius / 2f, paint)
        return bitmap
    }

    private fun writePng(bitmap: Bitmap, file: File) {
        try {
            BufferedOutputStream(FileOutputStream(file)).use { output ->
                check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, output)) {
                    "PNG encoding failed for ${file.name}"
                }
            }
        } finally {
            bitmap.recycle()
        }
    }

    /** Manual 16-bit PCM WAV: deterministic sine pair, no Android codec involved. */
    private fun writeWavSine(file: File) {
        val frames = AUDIO_SAMPLE_RATE * AUDIO_SECONDS
        val blockAlign = AUDIO_CHANNELS * 2
        val dataBytes = frames * blockAlign
        BufferedOutputStream(FileOutputStream(file)).use { out ->
            out.writeAscii("RIFF")
            out.writeIntLe(36 + dataBytes)
            out.writeAscii("WAVE")
            out.writeAscii("fmt ")
            out.writeIntLe(16)
            out.writeShortLe(1)
            out.writeShortLe(AUDIO_CHANNELS)
            out.writeIntLe(AUDIO_SAMPLE_RATE)
            out.writeIntLe(AUDIO_SAMPLE_RATE * blockAlign)
            out.writeShortLe(blockAlign)
            out.writeShortLe(16)
            out.writeAscii("data")
            out.writeIntLe(dataBytes)
            for (frame in 0 until frames) {
                val t = frame.toDouble() / AUDIO_SAMPLE_RATE
                val left = (sin(2 * PI * 440.0 * t) * 0.6 * Short.MAX_VALUE).toInt().toShort()
                val right = (sin(2 * PI * 660.0 * t) * 0.4 * Short.MAX_VALUE).toInt().toShort()
                out.writeShortLe(left.toInt())
                out.writeShortLe(right.toInt())
            }
        }
    }

    private fun OutputStream.writeAscii(text: String) {
        write(text.toByteArray(Charsets.US_ASCII))
    }

    private fun OutputStream.writeIntLe(value: Int) {
        write(value and 0xFF)
        write((value shr 8) and 0xFF)
        write((value shr 16) and 0xFF)
        write((value shr 24) and 0xFF)
    }

    private fun OutputStream.writeShortLe(value: Int) {
        write(value and 0xFF)
        write((value shr 8) and 0xFF)
    }
}
