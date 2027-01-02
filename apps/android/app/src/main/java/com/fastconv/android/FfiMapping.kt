package com.fastconv.android

import uniffi.fastconv_ffi.FfiAudioBitDepth
import uniffi.fastconv_ffi.FfiAudioFilter
import uniffi.fastconv_ffi.FfiAudioOptions
import uniffi.fastconv_ffi.FfiChromaSubsampling
import uniffi.fastconv_ffi.FfiCompressionLevel
import uniffi.fastconv_ffi.FfiCrop
import uniffi.fastconv_ffi.FfiImageOptions
import uniffi.fastconv_ffi.FfiPad
import uniffi.fastconv_ffi.FfiRgbColor
import uniffi.fastconv_ffi.FfiScale
import uniffi.fastconv_ffi.FfiScaleFit
import uniffi.fastconv_ffi.FfiSpatialFilter
import uniffi.fastconv_ffi.FfiTemporalFilter
import uniffi.fastconv_ffi.FfiTiffCompression
import uniffi.fastconv_ffi.FfiVideoOptions

/**
 * Converts the pure-JVM app models into the JNI binding-layer records. This is
 * the only file that knows both worlds, so every workspace maps through here.
 */

internal fun AudioOptions.toFfi(): FfiAudioOptions = FfiAudioOptions(
    sampleRate = sampleRate,
    channels = channels,
    bitDepth = bitDepth?.toFfi(),
    bitrateKbps = bitrateKbps,
    trackIndex = trackIndex,
)

internal fun CompressionLevel.toFfi(): FfiCompressionLevel = when (this) {
    CompressionLevel.FAST -> FfiCompressionLevel.FAST
    CompressionLevel.BALANCED -> FfiCompressionLevel.BALANCED
    CompressionLevel.BEST -> FfiCompressionLevel.BEST
}

internal fun TiffCompression.toFfi(): FfiTiffCompression = when (this) {
    TiffCompression.DEFLATE -> FfiTiffCompression.DEFLATE
    TiffCompression.LZW -> FfiTiffCompression.LZW
    TiffCompression.PACKBITS -> FfiTiffCompression.PACKBITS
    TiffCompression.NONE -> FfiTiffCompression.NONE
}

internal fun ChromaSubsampling.toFfi(): FfiChromaSubsampling = when (this) {
    ChromaSubsampling.YUV420 -> FfiChromaSubsampling.YUV420
    ChromaSubsampling.YUV444 -> FfiChromaSubsampling.YUV444
}

/** Empty records collapse to null so the native side keeps its defaults. */
internal fun ImageEncodeOptions.toFfi(): FfiImageOptions? {
    if (isEmpty()) return null
    return FfiImageOptions(
        compressionLevel = compressionLevel?.toFfi(),
        tiffCompression = tiffCompression?.toFfi(),
        chroma = chroma?.toFfi(),
    )
}

internal fun AudioBitDepth.toFfi(): FfiAudioBitDepth = when (this) {
    AudioBitDepth.INT8 -> FfiAudioBitDepth.INT8
    AudioBitDepth.INT16 -> FfiAudioBitDepth.INT16
    AudioBitDepth.INT24 -> FfiAudioBitDepth.INT24
    AudioBitDepth.INT32 -> FfiAudioBitDepth.INT32
    AudioBitDepth.FLOAT32 -> FfiAudioBitDepth.FLOAT32
}

internal fun ScaleFit.toFfi(): FfiScaleFit = when (this) {
    ScaleFit.EXACT -> FfiScaleFit.EXACT
    ScaleFit.FIT_WIDTH -> FfiScaleFit.FIT_WIDTH
    ScaleFit.FIT_HEIGHT -> FfiScaleFit.FIT_HEIGHT
    ScaleFit.FIT_BOX -> FfiScaleFit.FIT_BOX
}

internal fun RgbColor.toFfi(): FfiRgbColor = FfiRgbColor(r = r, g = g, b = b)

internal fun ScaleFilter.toFfi(): FfiScale = FfiScale(
    width = width,
    height = height,
    fit = fit.toFfi(),
)

internal fun CropFilter.toFfi(): FfiCrop = FfiCrop(
    width = width,
    height = height,
    x = x,
    y = y,
)

internal fun PadFilter.toFfi(): FfiPad = FfiPad(
    width = width,
    height = height,
    x = x,
    y = y,
    colorHex = colorHex,
    colorRgb = colorRgb?.toFfi(),
)

internal fun SpatialFilter.toFfi(): FfiSpatialFilter = FfiSpatialFilter(
    scale = scale?.toFfi(),
    crop = crop?.toFfi(),
    pad = pad?.toFfi(),
    rotateDegrees = rotateDegrees,
    flipH = flipH,
    flipV = flipV,
)

internal fun TemporalFilter.toFfi(): FfiTemporalFilter = FfiTemporalFilter(
    startMs = startMs,
    endMs = endMs,
    fps = fps,
    speed = speed,
)

internal fun AudioFilter.toFfi(): FfiAudioFilter = FfiAudioFilter(
    startMs = startMs,
    endMs = endMs,
    speed = speed,
    volumeDb = volumeDb,
)

internal fun VideoOptions.toFfi(): FfiVideoOptions = FfiVideoOptions(
    audioBitrateKbps = audioBitrateKbps,
    audioSampleRate = audioSampleRate,
    audioChannels = audioChannels,
    loopCount = loopCount,
)
