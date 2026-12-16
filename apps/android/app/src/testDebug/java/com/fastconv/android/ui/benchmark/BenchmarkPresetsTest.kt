package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkPresetsTest {

    private val input = "/data/user/0/com.fastconv.Fastconv/cache/benchmark/run/fixture/image.png"
    private val output = "/data/user/0/com.fastconv.Fastconv/cache/benchmark/run/fastconv/run-00.webp"

    @Test
    fun idsAreUniqueAndResolvable() {
        val ids = BenchmarkPresets.all.map { it.id }
        assertEquals(ids.size, ids.toSet().size)
        ids.forEach { assertNotNull(BenchmarkPresets.byId(it)) }
    }

    @Test
    fun everyFixtureHasAtLeastOnePreset() {
        FixtureKind.entries.forEach { kind ->
            assertTrue("no preset for $kind", BenchmarkPresets.forFixture(kind).isNotEmpty())
        }
    }

    @Test
    fun forFixtureReturnsExactlyTheMatchingPresets() {
        FixtureKind.entries.forEach { kind ->
            val filtered = BenchmarkPresets.forFixture(kind)
            assertTrue("unexpected fixture in $kind filter", filtered.all { it.fixture == kind })
            assertEquals(BenchmarkPresets.all.filter { it.fixture == kind }, filtered)
        }
    }

    @Test
    fun losslessPresetsAreLosslessOnBothSides() {
        BenchmarkPresets.all
            .filter { it.validation == ValidationMode.LOSSLESS_PIXELS }
            .forEach { preset ->
                val fastconv = preset.fastconv
                assertTrue("${preset.id} must be an image or stack plan", fastconv is FastconvPlan.Image)
                fastconv as FastconvPlan.Image
                assertEquals("${preset.id} must not request a quality", null, fastconv.quality)
                val args = preset.ffmpeg.args(listOf(input), output)
                assertFalse(
                    "${preset.id} ffmpeg side must not set a lossy quality",
                    args.any { it == "-q:v" || it == "-quality" || it == "-b:v" },
                )
                if (preset.outputExtension == "webp") {
                    // Removing -lossless would silently make ffmpeg lossy while
                    // fastconv stays lossless - exactly the unfair pair this
                    // test exists to prevent.
                    assertTrue("${preset.id} ffmpeg side must encode WebP losslessly", args.contains("-lossless"))
                }
            }
    }

    @Test
    fun lossyPresetSetsQualityOnBothSides() {
        val preset = BenchmarkPresets.byId("image_png_to_jpeg_q85")!!
        assertEquals(ValidationMode.LOSSY_PSNR, preset.validation)
        val fastconv = preset.fastconv as FastconvPlan.Image
        assertEquals(85.toUByte(), fastconv.quality)
        assertTrue(preset.ffmpeg.args(listOf(input), output).contains("-q:v"))
    }

    @Test
    fun ffmpegArgsAreAnArgvListNeverAShellString() {
        BenchmarkPresets.all.forEach { preset ->
            val args = preset.ffmpeg.args(listOf(input), output)
            args.forEach { arg ->
                assertFalse("${preset.id}: arg contains a space: '$arg'", arg.contains(' '))
                assertFalse("${preset.id}: arg contains a shell operator: '$arg'", arg.contains("&&") || arg.contains("|"))
            }
            assertTrue("${preset.id}: -i missing", args.contains("-i"))
            assertEquals("${preset.id}: input must follow -i", input, args[args.indexOf("-i") + 1])
            assertEquals("${preset.id}: output must be last", output, args.last())
        }
    }

    @Test
    fun frameSequencePresetsPassFramerateBeforeInput() {
        BenchmarkPresets.all
            .filter { it.ffmpeg is FfmpegPlan.FrameSequence }
            .forEach { preset ->
                val args = preset.ffmpeg.args(listOf(input), output)
                val framerate = args.indexOf("-framerate")
                assertTrue("${preset.id}: no -framerate", framerate >= 0)
                assertTrue("${preset.id}: -i must follow -framerate", args.indexOf("-i") > framerate)
                // Frames are frame_01.png...; without this image2 defaults to 0.
                val startNumber = args.indexOf("-start_number")
                assertTrue("${preset.id}: no -start_number", startNumber >= 0)
                assertEquals("1", args[startNumber + 1])
                assertTrue("${preset.id}: -i must follow -start_number", args.indexOf("-i") > startNumber)
            }
    }

    @Test
    fun fastconvPlansDescribeTheirExactParameters() {
        assertEquals(
            "convertImage(format=webp, quality=-, lossless=true)",
            FastconvPlan.Image(format = "webp", lossless = true).describe(),
        )
        assertEquals(
            "convertAudio(format=mp3, bitrateKbps=192)",
            FastconvPlan.Audio(format = "mp3", bitrateKbps = 192u).describe(),
        )
    }

    @Test
    fun fpsLabelCompactsWholeRatesOnly() {
        assertEquals("2", FfmpegPlan.fpsLabel(2.0))
        assertEquals("29.97", FfmpegPlan.fpsLabel(29.97))
    }
}
