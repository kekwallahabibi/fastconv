package com.fastconv.android.data

import com.fastconv.android.ChromaSubsampling
import com.fastconv.android.CompressionLevel
import com.fastconv.android.InMemoryPreferencesDataStore
import com.fastconv.android.TiffCompression
import com.fastconv.android.ui.convert.ConvertOptions
import com.fastconv.android.ui.convert.decodeConvertOptions
import com.fastconv.android.ui.convert.encodeForDraft
import com.fastconv.android.ui.sheets.FxDraft
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

class WorkspaceDraftStoreTest {

    @Test
    fun `field codec round-trips separators nulls and unicode`() {
        val fields = listOf("a;b:c", null, "line\nbreak", "ünïçødé 🎬", "", "V3:fake;N;")
        assertEquals(fields, DraftFieldCodec.decode(DraftFieldCodec.encode(fields)))
    }

    @Test
    fun `fx draft round-trips through its saver form`() {
        val fx = FxDraft(scaleWidth = "640", scaleHeight = "480", rotateDegrees = 90, flipH = true)
        assertEquals(fx, fx.encodeFxDraft().decodeFxDraft())
        assertEquals(FxDraft(), "garbage".decodeFxDraft())
        assertEquals(FxDraft(), null.decodeFxDraft())
    }

    @Test
    fun `draft encodings round-trip`() {
        val convert = ConvertDraft(
            jobs = listOf(
                ConvertJobDraft("1", "content://a", "a;b: c.mp4", "mkv", 42L),
                ConvertJobDraft("2", "content://b", "b.png", null, null),
            ),
            outputTargetUri = "content://tree/out",
            outputTargetName = "Out;Folder",
            optionsEncoded = "opaque;value",
        )
        assertEquals(convert, WorkspaceDraftStore.decodeConvert(WorkspaceDraftStore.encodeConvert(convert)))

        val frames = FramesDraft(
            sourceUri = "content://v",
            sourceName = "v;1.mp4",
            outputUri = "content://tree",
            format = "webp",
            quality = 55,
            cadence = "every:3",
            startFrame = 7uL,
            endFrame = 9uL,
            fx = "fx-value",
            outputPicked = true,
        )
        assertEquals(frames, WorkspaceDraftStore.decodeFrames(WorkspaceDraftStore.encodeFrames(frames)))

        val stack = StackDraft(
            items = listOf(StackItemDraft("content://1", "1.png"), StackItemDraft("content://2")),
            targetUri = "content://tree",
            format = "mov",
            vcodec = "mjpeg",
            fps = 12.5,
            loop = "custom:4",
            quality = 66u,
            backendName = "cpu",
            fx = "fx",
            dismissed = true,
            targetPicked = true,
        )
        assertEquals(stack, WorkspaceDraftStore.decodeStack(WorkspaceDraftStore.encodeStack(stack)))
    }

    @Test
    fun `convert image options survive the workspace draft store`() {
        val options = ConvertOptions(
            imageCompressionLevel = CompressionLevel.BEST,
            tiffCompression = TiffCompression.DEFLATE,
            imageChroma = ChromaSubsampling.YUV420,
        )
        val draft = ConvertDraft(
            jobs = emptyList(),
            outputTargetUri = null,
            outputTargetName = null,
            optionsEncoded = options.encodeForDraft(),
        )
        val restored = WorkspaceDraftStore.decodeConvert(WorkspaceDraftStore.encodeConvert(draft))
        assertEquals(draft, restored)
        assertEquals(
            options,
            decodeConvertOptions(restored?.optionsEncoded),
        )
    }

    @Test
    fun `malformed lengths and item counts decode to no fields`() {
        assertEquals(emptyList<String?>(), DraftFieldCodec.decode("V-1:x;"))
        assertEquals(emptyList<String?>(), DraftFieldCodec.decode("V2147483647:x;"))
        // A field without its terminator is malformed, not a valid tail.
        assertEquals(emptyList<String?>(), DraftFieldCodec.decode("V3:ab"))
        // Counts that would overflow the required-field arithmetic are rejected.
        assertNull(WorkspaceDraftStore.decodeConvert("V9:429496729;"))
        assertNull(WorkspaceDraftStore.decodeStack("V10:1073741824;"))
        // Zero-length fields and nulls still round-trip.
        assertEquals(listOf("", null), DraftFieldCodec.decode("V0:;N;"))
    }

    @Test
    fun `legacy drafts without an origin field restore as automatic`() {
        // Payload shape written before the origin field existed: the URI may be
        // an automatic Settings folder, so the migration policy treats it as
        // automatic instead of blocking later Settings changes.
        val legacyFrames = DraftFieldCodec.encode(
            listOf(null, null, "content://tree/out", null, "png", "90", "all", "0", null, null),
        )
        assertFalse(WorkspaceDraftStore.decodeFrames(legacyFrames)?.outputPicked ?: true)

        val legacyStack = DraftFieldCodec.encode(
            listOf(
                "0",
                "content://tree/out",
                null,
                "mov",
                "mjpeg",
                "30.0",
                "infinite",
                "80",
                "cpu",
                null,
                "false",
            ),
        )
        assertFalse(WorkspaceDraftStore.decodeStack(legacyStack)?.targetPicked ?: true)
    }

    @Test
    fun `corrupt payloads decode to no draft`() {
        assertNull(WorkspaceDraftStore.decodeConvert("not a draft"))
        assertNull(WorkspaceDraftStore.decodeFrames(""))
        assertNull(WorkspaceDraftStore.decodeStack(null))
    }

    @Test
    fun `drafts survive a simulated process death`() = runTest {
        val backing = InMemoryPreferencesDataStore()
        val beforeDeath = WorkspaceDraftStore(backing)
        val convert = ConvertDraft(
            jobs = listOf(ConvertJobDraft("job-1", "content://a", "a.mp4", "mkv", 7L)),
            outputTargetUri = "content://tree/out",
            optionsEncoded = "encoded-options",
        )
        val frames = FramesDraft(
            sourceUri = "content://v",
            format = "jpeg",
            cadence = "fps:24.0",
            fx = FxDraft(rotateDegrees = 180).encodeFxDraft(),
        )
        val stack = StackDraft(
            items = listOf(StackItemDraft("content://1", "1.png")),
            format = "gif",
            loop = "once",
        )
        beforeDeath.saveConvertDraft(convert)
        beforeDeath.saveFramesDraft(frames)
        beforeDeath.saveStackDraft(stack)

        // A brand-new store instance over the same persisted preferences is
        // exactly what a restarted process reads back.
        val afterDeath = WorkspaceDraftStore(backing)
        assertEquals(convert, afterDeath.convertDraft.first())
        assertEquals(frames, afterDeath.framesDraft.first())
        assertEquals(stack, afterDeath.stackDraft.first())
    }
}
