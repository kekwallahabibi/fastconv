package com.fastconv.android.ui.icons

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.dp

/**
 * App icons missing from `material-icons-core`.
 *
 * Only the small core icon set ships with the app, so every media/domain icon
 * is drawn here with [ImageVector.Builder] instead of pulling the huge
 * extended artifact.
 */
object FastconvIcons {

    val Movie: ImageVector by lazy {
        icon("Movie") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(3f, 5f)
                lineTo(21f, 5f)
                lineTo(21f, 19f)
                lineTo(3f, 19f)
                close()
            }
            path(fill = SolidColor(Color.Black)) {
                moveTo(10f, 9f)
                lineTo(16f, 12f)
                lineTo(10f, 15f)
                close()
            }
        }
    }

    val Image: ImageVector by lazy {
        icon("Image") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(3f, 5f)
                lineTo(21f, 5f)
                lineTo(21f, 19f)
                lineTo(3f, 19f)
                close()
            }
            path(fill = SolidColor(Color.Black)) {
                moveTo(8.5f, 8f)
                quadTo(9.5f, 8f, 9.5f, 9f)
                quadTo(9.5f, 10f, 8.5f, 10f)
                quadTo(7.5f, 10f, 7.5f, 9f)
                quadTo(7.5f, 8f, 8.5f, 8f)
                close()
            }
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(5f, 17f)
                lineTo(10f, 11f)
                lineTo(13f, 14f)
                lineTo(16f, 10f)
                lineTo(19f, 17f)
            }
        }
    }

    /**
     * Film strip for the Frames workspace: deliberately distinct from
     * [Image], which marks a single still picture elsewhere.
     */
    val Frames: ImageVector by lazy {
        icon("Frames") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(3f, 5f)
                lineTo(21f, 5f)
                lineTo(21f, 19f)
                lineTo(3f, 19f)
                close()
                moveTo(7f, 5f)
                lineTo(7f, 19f)
                moveTo(17f, 5f)
                lineTo(17f, 19f)
            }
            path(fill = SolidColor(Color.Black)) {
                listOf(8f, 12f, 16f).forEach { y ->
                    moveTo(4f, y - 1f)
                    lineTo(6f, y - 1f)
                    lineTo(6f, y + 1f)
                    lineTo(4f, y + 1f)
                    close()
                    moveTo(18f, y - 1f)
                    lineTo(20f, y - 1f)
                    lineTo(20f, y + 1f)
                    lineTo(18f, y + 1f)
                    close()
                }
            }
            path(fill = SolidColor(Color.Black)) {
                moveTo(10f, 9f)
                lineTo(15f, 12f)
                lineTo(10f, 15f)
                close()
            }
        }
    }

    /** Circled exclamation, the error counterpart of [Icons.Filled.Warning]. */
    val ErrorOutline: ImageVector by lazy {
        icon("ErrorOutline") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(12f, 3f)
                arcTo(9f, 9f, 0f, isMoreThanHalf = false, isPositiveArc = true, x1 = 21f, y1 = 12f)
                arcTo(9f, 9f, 0f, isMoreThanHalf = false, isPositiveArc = true, x1 = 12f, y1 = 21f)
                arcTo(9f, 9f, 0f, isMoreThanHalf = false, isPositiveArc = true, x1 = 3f, y1 = 12f)
                arcTo(9f, 9f, 0f, isMoreThanHalf = false, isPositiveArc = true, x1 = 12f, y1 = 3f)
                close()
            }
            path(fill = SolidColor(Color.Black)) {
                moveTo(11f, 7f)
                lineTo(13f, 7f)
                lineTo(13f, 13f)
                lineTo(11f, 13f)
                close()
                moveTo(11f, 15f)
                lineTo(13f, 15f)
                lineTo(13f, 17f)
                lineTo(11f, 17f)
                close()
            }
        }
    }

    val MusicNote: ImageVector by lazy {
        icon("MusicNote") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(9f, 18f)
                verticalLineTo(6f)
                lineTo(19f, 4f)
                verticalLineTo(16f)
            }
            path(fill = SolidColor(Color.Black)) {
                noteHead(cx = 7f, cy = 19f)
                noteHead(cx = 17f, cy = 17f)
            }
        }
    }

    val Tune: ImageVector by lazy {
        icon("Tune") {
            // Material Tune sliders: three horizontal tracks broken by vertical
            // thumb bars so the glyph never reads as a hamburger menu at 18dp.
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f, strokeLineCap = StrokeCap.Round) {
                moveTo(3f, 6f)
                lineTo(7f, 6f)
                moveTo(13f, 6f)
                lineTo(21f, 6f)
                moveTo(10f, 3.5f)
                lineTo(10f, 8.5f)

                moveTo(3f, 12f)
                lineTo(13f, 12f)
                moveTo(19f, 12f)
                lineTo(21f, 12f)
                moveTo(16f, 9.5f)
                lineTo(16f, 14.5f)

                moveTo(3f, 18f)
                lineTo(5f, 18f)
                moveTo(11f, 18f)
                lineTo(21f, 18f)
                moveTo(8f, 15.5f)
                lineTo(8f, 20.5f)
            }
        }
    }

    val Layers: ImageVector by lazy {
        icon("Layers") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 3f)
                lineTo(21f, 8f)
                lineTo(12f, 13f)
                lineTo(3f, 8f)
                close()
                moveTo(3f, 12f)
                lineTo(12f, 17f)
                lineTo(21f, 12f)
            }
        }
    }

    val OpenInNew: ImageVector by lazy {
        icon("OpenInNew") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f, strokeLineCap = StrokeCap.Round) {
                moveTo(14f, 4f)
                lineTo(20f, 4f)
                lineTo(20f, 10f)
                moveTo(20f, 4f)
                lineTo(11f, 13f)
                moveTo(18f, 14f)
                lineTo(18f, 20f)
                lineTo(4f, 20f)
                lineTo(4f, 6f)
                lineTo(10f, 6f)
            }
        }
    }

    val FolderOpen: ImageVector by lazy {
        icon("FolderOpen") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(3f, 7f)
                lineTo(9f, 7f)
                lineTo(11f, 9f)
                lineTo(21f, 9f)
                lineTo(18f, 19f)
                lineTo(3f, 19f)
                close()
            }
        }
    }

    val Stop: ImageVector by lazy {
        icon("Stop") {
            path(fill = SolidColor(Color.Black)) {
                moveTo(6f, 6f)
                lineTo(18f, 6f)
                lineTo(18f, 18f)
                lineTo(6f, 18f)
                close()
            }
        }
    }

    /** Clock face with a counter-clockwise arrow: recent conversions. */
    val History: ImageVector by lazy {
        icon("History") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f, strokeLineCap = StrokeCap.Round) {
                moveTo(3f, 12f)
                quadTo(3f, 5f, 12f, 5f)
                quadTo(21f, 5f, 21f, 12f)
                quadTo(21f, 19f, 12f, 19f)
                quadTo(6f, 19f, 4f, 14f)
                moveTo(12f, 8f)
                lineTo(12f, 12f)
                lineTo(15f, 14f)
                moveTo(3f, 8f)
                lineTo(3f, 12f)
                lineTo(7f, 12f)
            }
        }
    }

    /** Three connected nodes: the platform share action. */
    val Share: ImageVector by lazy {
        icon("Share") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f) {
                moveTo(8f, 12f)
                lineTo(16f, 7f)
                moveTo(8f, 12f)
                lineTo(16f, 17f)
            }
            path(fill = SolidColor(Color.Black)) {
                circle(cx = 18f, cy = 6f)
                circle(cx = 6f, cy = 12f)
                circle(cx = 18f, cy = 18f)
            }
        }
    }

    /** Trash can with a lid: delete a history entry. */
    val Delete: ImageVector by lazy {
        icon("Delete") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f, strokeLineCap = StrokeCap.Round) {
                moveTo(4f, 7f)
                lineTo(20f, 7f)
                moveTo(9f, 7f)
                verticalLineTo(4f)
                lineTo(15f, 4f)
                verticalLineTo(7f)
                moveTo(6f, 7f)
                lineTo(7f, 20f)
                lineTo(17f, 20f)
                lineTo(18f, 7f)
                moveTo(10f, 11f)
                verticalLineTo(16f)
                moveTo(14f, 11f)
                verticalLineTo(16f)
            }
        }
    }

    private fun androidx.compose.ui.graphics.vector.PathBuilder.circle(cx: Float, cy: Float) {
        val radius = 2.2f
        moveTo(cx - radius, cy)
        quadTo(cx, cy - radius * 1.4f, cx + radius, cy)
        quadTo(cx, cy + radius * 1.4f, cx - radius, cy)
        close()
    }

    val Convert: ImageVector by lazy {
        icon("Convert") {
            path(stroke = SolidColor(Color.Black), strokeLineWidth = 2f, strokeLineCap = StrokeCap.Round) {
                moveTo(4f, 8f)
                lineTo(18f, 8f)
                moveTo(15f, 5f)
                lineTo(18f, 8f)
                lineTo(15f, 11f)
                moveTo(20f, 16f)
                lineTo(6f, 16f)
                moveTo(9f, 13f)
                lineTo(6f, 16f)
                lineTo(9f, 19f)
            }
        }
    }

    /** Solid rounded boomerang chevron down (mirrors linux-cosmic's icon). */
    val ChevronSolidDown: ImageVector by lazy {
        icon("ChevronSolidDown") {
            path(fill = SolidColor(Color.Black)) {
                moveTo(4.7f, 8.3f)
                quadTo(6.5f, 6.5f, 8.3f, 8.3f)
                lineTo(12f, 12f)
                lineTo(15.7f, 8.3f)
                quadTo(17.5f, 6.5f, 19.3f, 8.3f)
                quadTo(21.1f, 10.1f, 19.3f, 11.9f)
                lineTo(13.9f, 17.3f)
                quadTo(12f, 19.1f, 10.1f, 17.3f)
                lineTo(4.7f, 11.9f)
                quadTo(2.9f, 10.1f, 4.7f, 8.3f)
                close()
            }
        }
    }

    /** Solid rounded boomerang chevron up: the vertical flip of [ChevronSolidDown]. */
    val ChevronSolidUp: ImageVector by lazy {
        icon("ChevronSolidUp") {
            path(fill = SolidColor(Color.Black)) {
                moveTo(4.7f, 15.7f)
                quadTo(6.5f, 17.5f, 8.3f, 15.7f)
                lineTo(12f, 12f)
                lineTo(15.7f, 15.7f)
                quadTo(17.5f, 17.5f, 19.3f, 15.7f)
                quadTo(21.1f, 13.9f, 19.3f, 12.1f)
                lineTo(13.9f, 6.7f)
                quadTo(12f, 4.9f, 10.1f, 6.7f)
                lineTo(4.7f, 12.1f)
                quadTo(2.9f, 13.9f, 4.7f, 15.7f)
                close()
            }
        }
    }

    private fun icon(name: String, block: ImageVector.Builder.() -> Unit): ImageVector =
        ImageVector.Builder(
            name = name,
            defaultWidth = 24.dp,
            defaultHeight = 24.dp,
            viewportWidth = 24f,
            viewportHeight = 24f,
        ).apply(block).build()

    private fun androidx.compose.ui.graphics.vector.PathBuilder.noteHead(cx: Float, cy: Float) {
        moveTo(cx - 2f, cy)
        quadTo(cx, cy - 1.5f, cx + 2f, cy)
        quadTo(cx, cy + 1.5f, cx - 2f, cy)
        close()
    }
}
