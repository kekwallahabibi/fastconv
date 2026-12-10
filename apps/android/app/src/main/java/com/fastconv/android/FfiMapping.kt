package com.fastconv.android

import uniffi.fastconv_ffi.FfiAudioBitDepth
import uniffi.fastconv_ffi.FfiAudioOptions

/** Converts the app-level audio settings into the generated FFI record. */
internal fun AudioOptions.toFfi(): FfiAudioOptions = FfiAudioOptions(
    sampleRate = sampleRate,
    channels = channels,
    bitDepth = bitDepth?.toFfi(),
    bitrateKbps = bitrateKbps,
    trackIndex = trackIndex,
)

internal fun AudioBitDepth.toFfi(): FfiAudioBitDepth = when (this) {
    AudioBitDepth.INT8 -> FfiAudioBitDepth.INT8
    AudioBitDepth.INT16 -> FfiAudioBitDepth.INT16
    AudioBitDepth.INT24 -> FfiAudioBitDepth.INT24
    AudioBitDepth.INT32 -> FfiAudioBitDepth.INT32
    AudioBitDepth.FLOAT32 -> FfiAudioBitDepth.FLOAT32
}
