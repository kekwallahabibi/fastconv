package com.fastconv.android

import android.content.Intent

/**
 * Moves a [ConversionRequest] in and out of service intent extras. The actual
 * encoding lives in [ConversionRequestCodec] (a pure string map), so SAF URIs
 * travel as strings and the service never needs the activity's grant context.
 */
internal object ConversionRequestIntentCodec {
    fun write(intent: Intent, request: ConversionRequest): Intent {
        for ((key, value) in ConversionRequestCodec.encode(request)) {
            if (value != null) intent.putExtra(key, value)
        }
        return intent
    }

    fun read(intent: Intent): ConversionRequest? {
        val extras = intent.extras ?: return null
        val values = extras.keySet()
            .filterNot { it.startsWith(ConversionSettingsIntentCodec.PREFIX) }
            .associateWith { key -> intent.getStringExtra(key) }
        return ConversionRequestCodec.decode(values)
    }
}
