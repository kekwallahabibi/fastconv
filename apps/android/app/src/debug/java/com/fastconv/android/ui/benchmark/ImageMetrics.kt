package com.fastconv.android.ui.benchmark

import kotlin.math.ceil
import kotlin.math.log10
import kotlin.math.sqrt

/** Downsampled ARGB pixels with the dimensions they were sampled at. */
class SampledImage(
    val pixels: IntArray,
    val width: Int,
    val height: Int,
)

/**
 * Pure-Kotlin image math shared by the on-device validator and its host-JVM
 * tests. Pixels are packed ARGB ints as returned by `Bitmap.getPixels`; the
 * metrics compare the RGB channels (the benchmark images are opaque).
 */
object ImageMetrics {

    /** Minimum PSNR a lossy preset must reach between fastconv and ffmpeg output. */
    const val MIN_LOSSY_PSNR_DB = 30.0

    /** Exact RGB equality, ignoring alpha. */
    fun exactRgb(reference: IntArray, candidate: IntArray): Boolean {
        require(reference.size == candidate.size) {
            "pixel arrays differ in size: ${reference.size} != ${candidate.size}"
        }
        for (index in reference.indices) {
            if (rgb(reference[index]) != rgb(candidate[index])) return false
        }
        return true
    }

    /**
     * PSNR in dB over the RGB channels (255 peak). Identical pixels return
     * [Double.POSITIVE_INFINITY] so a perfect match always clears the bar.
     */
    fun psnrDb(reference: IntArray, candidate: IntArray): Double {
        require(reference.size == candidate.size) {
            "pixel arrays differ in size: ${reference.size} != ${candidate.size}"
        }
        require(reference.isNotEmpty()) { "cannot compute PSNR of empty pixel arrays" }
        var squaredError = 0.0
        for (index in reference.indices) {
            val a = reference[index]
            val b = candidate[index]
            val dr = ((a shr 16) and 0xFF) - ((b shr 16) and 0xFF)
            val dg = ((a shr 8) and 0xFF) - ((b shr 8) and 0xFF)
            val db = (a and 0xFF) - (b and 0xFF)
            squaredError += (dr * dr + dg * dg + db * db).toDouble()
        }
        val mse = squaredError / (reference.size * 3.0)
        if (mse == 0.0) return Double.POSITIVE_INFINITY
        return 10.0 * log10(255.0 * 255.0 / mse)
    }

    /**
     * Caps the pixel count for PSNR by sampling on a regular grid, so a 4K
     * output never allocates two full-size int arrays on a phone. The same
     * dimensions always produce the same grid, keeping both contenders aligned.
     */
    fun downsample(pixels: IntArray, width: Int, height: Int, maxPixels: Int): SampledImage {
        require(width > 0 && height > 0) { "image dimensions must be positive" }
        require(pixels.size == width * height) {
            "pixel count ${pixels.size} does not match ${width}x$height"
        }
        require(maxPixels > 0) { "maxPixels must be positive" }
        if (width.toLong() * height <= maxPixels) return SampledImage(pixels.copyOf(), width, height)
        // A single uniform stride can still overshoot the cap for extreme
        // aspect ratios (one wide row samples to maxPixels columns); grow the
        // stride until the sampled grid really fits. Long math avoids the
        // Int overflow of width*height for very large images.
        var stride = ceil(sqrt(width.toDouble() * height / maxPixels)).toInt().coerceAtLeast(1)
        var outWidth = (width + stride - 1) / stride
        var outHeight = (height + stride - 1) / stride
        while (outWidth.toLong() * outHeight > maxPixels) {
            stride += 1
            outWidth = (width + stride - 1) / stride
            outHeight = (height + stride - 1) / stride
        }
        val out = IntArray(outWidth * outHeight)
        for (y in 0 until outHeight) {
            val row = y * stride
            for (x in 0 until outWidth) {
                out[y * outWidth + x] = pixels[row * width + x * stride]
            }
        }
        return SampledImage(out, outWidth, outHeight)
    }

    private fun rgb(pixel: Int): Int = pixel and 0x00FFFFFF
}
