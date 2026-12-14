package com.fastconv.android.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.fastconv.android.ui.sheets.FxDraft
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

/**
 * Length-prefixed field codec for workspace drafts. Field values may contain
 * any separator, colon or newline (URIs and display names do), so joining
 * with a delimiter would corrupt them; the length prefix cannot.
 */
object DraftFieldCodec {

    fun encode(fields: List<String?>): String = buildString {
        for (field in fields) {
            if (field == null) {
                append("N;")
            } else {
                append('V')
                append(field.length)
                append(':')
                append(field)
                append(';')
            }
        }
    }

    /** Tolerant decode: a malformed draft yields fewer fields, never throws. */
    fun decode(raw: String?): List<String?> {
        if (raw.isNullOrEmpty()) return emptyList()
        val fields = mutableListOf<String?>()
        var index = 0
        while (index < raw.length) {
            when (raw[index]) {
                'N' -> {
                    if (index + 1 >= raw.length || raw[index + 1] != ';') return fields
                    fields += null
                    index += 2
                }
                'V' -> {
                    val colon = raw.indexOf(':', index)
                    if (colon < 0) return fields
                    val length = raw.substring(index + 1, colon).toIntOrNull() ?: return fields
                    if (length < 0) return fields
                    val start = colon + 1
                    // Compare against the remaining input before computing the
                    // end: `start + length` could overflow for a huge prefix.
                    if (length > raw.length - start) return fields
                    val end = start + length
                    if (end >= raw.length || raw[end] != ';') return fields
                    fields += raw.substring(start, end)
                    index = end + 1
                }
                else -> return fields
            }
        }
        return fields
    }
}

/** Encodes every [FxDraft] field (in [FxDraft.Saver] order) as draft fields. */
fun FxDraft.encodeFxDraft(): String = DraftFieldCodec.encode(
    listOf(
        scaleWidth,
        scaleHeight,
        scaleFit.name,
        cropWidth,
        cropHeight,
        cropX,
        cropY,
        padWidth,
        padHeight,
        padX,
        padY,
        padColorHex,
        padColorR,
        padColorG,
        padColorB,
        rotateDegrees.toString(),
        flipH.toString(),
        flipV.toString(),
        temporalStartMs,
        temporalEndMs,
        temporalFps,
        temporalSpeed,
        audioStartMs,
        audioEndMs,
        audioSpeed,
        audioVolumeDb,
    ),
)

/** Inverse of [encodeFxDraft]; any malformed payload restores a default draft. */
fun String?.decodeFxDraft(): FxDraft {
    val fields = DraftFieldCodec.decode(this)
    if (fields.size < 26) return FxDraft()
    fun text(index: Int): String = fields[index].orEmpty()
    return FxDraft(
        scaleWidth = text(0),
        scaleHeight = text(1),
        scaleFit = com.fastconv.android.ScaleFit.entries.firstOrNull {
            it.name == fields[2]
        } ?: com.fastconv.android.ScaleFit.EXACT,
        cropWidth = text(3),
        cropHeight = text(4),
        cropX = text(5),
        cropY = text(6),
        padWidth = text(7),
        padHeight = text(8),
        padX = text(9),
        padY = text(10),
        padColorHex = text(11),
        padColorR = text(12),
        padColorG = text(13),
        padColorB = text(14),
        rotateDegrees = fields[15]?.toIntOrNull() ?: 0,
        flipH = fields[16]?.toBoolean() ?: false,
        flipV = fields[17]?.toBoolean() ?: false,
        temporalStartMs = text(18),
        temporalEndMs = text(19),
        temporalFps = text(20),
        temporalSpeed = text(21),
        audioStartMs = text(22),
        audioEndMs = text(23),
        audioSpeed = text(24),
        audioVolumeDb = text(25),
    )
}

/** One queued Convert document as it should survive process death. */
data class ConvertJobDraft(
    val id: String,
    val uri: String,
    val displayName: String,
    val targetFormat: String? = null,
    val sourceSizeBytes: Long? = null,
)

/** Convert workspace draft; [optionsEncoded] is [ConvertOptions] opaque form. */
data class ConvertDraft(
    val jobs: List<ConvertJobDraft> = emptyList(),
    val outputTargetUri: String? = null,
    val outputTargetName: String? = null,
    val optionsEncoded: String? = null,
)

/** Frames workspace draft; [cadence] is `all` / `every:N` / `fps:D`. */
data class FramesDraft(
    val sourceUri: String? = null,
    val sourceName: String? = null,
    val outputUri: String? = null,
    val outputName: String? = null,
    val format: String? = null,
    val quality: Int = 90,
    val cadence: String = "all",
    val startFrame: ULong = 0uL,
    val endFrame: ULong? = null,
    val fx: String? = null,
    /** True when [outputUri] was picked by the user, not resolved automatically. */
    val outputPicked: Boolean = false,
)

/** One ordered Stack source image in a draft. */
data class StackItemDraft(
    val uri: String,
    val displayName: String? = null,
)

/** Stack workspace draft; [loop] is `infinite` / `once` / `custom:N`. */
data class StackDraft(
    val items: List<StackItemDraft> = emptyList(),
    val targetUri: String? = null,
    val targetName: String? = null,
    val format: String? = null,
    val vcodec: String? = null,
    val fps: Double = 30.0,
    val loop: String = "infinite",
    val quality: UByte = 80u,
    val backendName: String = "cpu",
    val fx: String? = null,
    val dismissed: Boolean = false,
    /** True when [targetUri] was picked by the user, not resolved automatically. */
    val targetPicked: Boolean = false,
)

/**
 * Process-death persistence for the three workspaces, backed by a compact
 * [DataStore]<[Preferences]>. Each draft is one encoded string: queue/target
 * URIs and display names survive a kill without a JSON dependency, and a
 * corrupt payload decodes to "no draft" instead of crashing startup.
 */
class WorkspaceDraftStore(private val dataStore: DataStore<Preferences>) {

    // Read failures propagate to the caller on purpose: a collector must be
    // able to tell "no draft" from "could not read the draft", or it would
    // overwrite the stored draft with initial state after a failed restore.
    val convertDraft: Flow<ConvertDraft?> = dataStore.data
        .map { preferences -> decodeConvert(preferences[CONVERT_KEY]) }

    val framesDraft: Flow<FramesDraft?> = dataStore.data
        .map { preferences -> decodeFrames(preferences[FRAMES_KEY]) }

    val stackDraft: Flow<StackDraft?> = dataStore.data
        .map { preferences -> decodeStack(preferences[STACK_KEY]) }

    suspend fun saveConvertDraft(draft: ConvertDraft) {
        dataStore.edit { it[CONVERT_KEY] = encodeConvert(draft) }
    }

    suspend fun saveFramesDraft(draft: FramesDraft) {
        dataStore.edit { it[FRAMES_KEY] = encodeFrames(draft) }
    }

    suspend fun saveStackDraft(draft: StackDraft) {
        dataStore.edit { it[STACK_KEY] = encodeStack(draft) }
    }

    companion object {
        internal val CONVERT_KEY = stringPreferencesKey("workspace_convert_draft")
        internal val FRAMES_KEY = stringPreferencesKey("workspace_frames_draft")
        internal val STACK_KEY = stringPreferencesKey("workspace_stack_draft")

        fun encodeConvert(draft: ConvertDraft): String = DraftFieldCodec.encode(
            buildList {
                add(draft.jobs.size.toString())
                draft.jobs.forEach { job ->
                    add(job.id)
                    add(job.uri)
                    add(job.displayName)
                    add(job.targetFormat)
                    add(job.sourceSizeBytes?.toString())
                }
                add(draft.outputTargetUri)
                add(draft.outputTargetName)
                add(draft.optionsEncoded)
            },
        )

        fun decodeConvert(raw: String?): ConvertDraft? {
            val fields = DraftFieldCodec.decode(raw)
            val count = fields.firstOrNull()?.toIntOrNull() ?: return null
            // Long arithmetic: a huge count must not wrap the required size.
            if (count < 0 || fields.size.toLong() < 1L + count.toLong() * 5L + 3L) return null
            val jobs = (0 until count).map { index ->
                val base = 1 + index * 5
                ConvertJobDraft(
                    id = fields[base].orEmpty(),
                    uri = fields[base + 1].orEmpty(),
                    displayName = fields[base + 2].orEmpty(),
                    targetFormat = fields[base + 3],
                    sourceSizeBytes = fields[base + 4]?.toLongOrNull(),
                )
            }.filter { it.uri.isNotBlank() }
            val tail = 1 + count * 5
            return ConvertDraft(
                jobs = jobs,
                outputTargetUri = fields[tail],
                outputTargetName = fields[tail + 1],
                optionsEncoded = fields[tail + 2],
            )
        }

        fun encodeFrames(draft: FramesDraft): String = DraftFieldCodec.encode(
            listOf(
                draft.sourceUri,
                draft.sourceName,
                draft.outputUri,
                draft.outputName,
                draft.format,
                draft.quality.toString(),
                draft.cadence,
                draft.startFrame.toString(),
                draft.endFrame?.toString(),
                draft.fx,
                draft.outputPicked.toString(),
            ),
        )

        fun decodeFrames(raw: String?): FramesDraft? {
            val fields = DraftFieldCodec.decode(raw)
            if (fields.size < 10) return null
            return FramesDraft(
                sourceUri = fields[0],
                sourceName = fields[1],
                outputUri = fields[2],
                outputName = fields[3],
                format = fields[4],
                quality = fields[5]?.toIntOrNull() ?: 90,
                cadence = fields[6] ?: "all",
                startFrame = fields[7]?.toULongOrNull() ?: 0uL,
                endFrame = fields[8]?.toULongOrNull(),
                fx = fields[9],
                // Legacy drafts have no origin field and their URI may have been
                // an automatic Settings folder. The origin cannot be recovered,
                // so treat it as automatic: Settings keeps resolving the right
                // folder and the user can re-pick if they had chosen another.
                outputPicked = fields.getOrNull(10)?.toBoolean() ?: false,
            )
        }

        fun encodeStack(draft: StackDraft): String = DraftFieldCodec.encode(
            buildList {
                add(draft.items.size.toString())
                draft.items.forEach { item ->
                    add(item.uri)
                    add(item.displayName)
                }
                add(draft.targetUri)
                add(draft.targetName)
                add(draft.format)
                add(draft.vcodec)
                add(draft.fps.toString())
                add(draft.loop)
                add(draft.quality.toString())
                add(draft.backendName)
                add(draft.fx)
                add(draft.dismissed.toString())
                add(draft.targetPicked.toString())
            },
        )

        fun decodeStack(raw: String?): StackDraft? {
            val fields = DraftFieldCodec.decode(raw)
            val count = fields.firstOrNull()?.toIntOrNull() ?: return null
            // Long arithmetic: a huge count must not wrap the required size.
            if (count < 0 || fields.size.toLong() < 1L + count.toLong() * 2L + 10L) return null
            val items = (0 until count).map { index ->
                StackItemDraft(
                    uri = fields[1 + index * 2].orEmpty(),
                    displayName = fields[2 + index * 2],
                )
            }.filter { it.uri.isNotBlank() }
            val tail = 1 + count * 2
            return StackDraft(
                items = items,
                targetUri = fields[tail],
                targetName = fields[tail + 1],
                format = fields[tail + 2],
                vcodec = fields[tail + 3],
                fps = fields[tail + 4]?.toDoubleOrNull() ?: 30.0,
                loop = fields[tail + 5] ?: "infinite",
                quality = (fields[tail + 6]?.toIntOrNull() ?: 80).coerceIn(1, 100).toUByte(),
                backendName = fields[tail + 7] ?: "cpu",
                fx = fields[tail + 8],
                dismissed = fields[tail + 9]?.toBoolean() ?: false,
                // Legacy drafts have no origin field and their URI may have been
                // an automatic target. The origin cannot be recovered, so treat
                // it as automatic: Settings and the format keep resolving the
                // right collection and the user can re-pick if needed.
                targetPicked = fields.getOrNull(tail + 10)?.toBoolean() ?: false,
            )
        }
    }
}

/** Process-wide DataStore for workspace drafts; tests swap in their own store. */
val Context.workspaceDraftDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "workspace_drafts",
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
)
