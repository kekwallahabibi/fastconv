package com.fastconv.android.ui.icons

import androidx.compose.ui.unit.dp
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Guards the media glyph contract: every icon keeps the same square 24dp
 * viewport (no stretched History ellipse) and a unique name.
 */
class FastconvIconsTest {

    private val mediaIcons = linkedMapOf(
        "Movie" to FastconvIcons.Movie,
        "Image" to FastconvIcons.Image,
        "Frames" to FastconvIcons.Frames,
        "MusicNote" to FastconvIcons.MusicNote,
        "Layers" to FastconvIcons.Layers,
        "History" to FastconvIcons.History,
    )

    @Test
    fun `six media icons keep a square 24dp viewport`() {
        assertEquals(6, mediaIcons.size)
        for ((label, icon) in mediaIcons) {
            assertEquals("$label defaultWidth", 24.dp, icon.defaultWidth)
            assertEquals("$label defaultHeight", 24.dp, icon.defaultHeight)
            assertEquals("$label viewportWidth", 24f, icon.viewportWidth, 0f)
            assertEquals("$label viewportHeight", 24f, icon.viewportHeight, 0f)
        }
    }

    @Test
    fun `icon names stay distinct`() {
        val names = mediaIcons.map { (label, icon) -> label to icon.name }
        for ((label, name) in names) {
            assertEquals(label, name)
        }
        assertEquals(names.size, names.map { it.second }.toSet().size)
    }
}
