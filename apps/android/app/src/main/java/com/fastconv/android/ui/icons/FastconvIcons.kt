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
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                roundedRect(left = 3f, top = 5f, right = 21f, bottom = 19f, radius = 3f)
            }
            path(fill = SolidColor(Color.Black)) {
                playHead(left = 10f, top = 9f, right = 16f, bottom = 15f)
            }
        }
    }

    val Image: ImageVector by lazy {
        icon("Image") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                roundedRect(left = 3f, top = 5f, right = 21f, bottom = 19f, radius = 3f)
                moveTo(5f, 17f)
                lineTo(10f, 11f)
                lineTo(13f, 14f)
                lineTo(16f, 10f)
                lineTo(19f, 17f)
            }
            path(fill = SolidColor(Color.Black)) {
                dot(cx = 8.5f, cy = 9f, radius = 1.5f)
            }
        }
    }

    /**
     * Film strip for the Frames workspace: deliberately distinct from
     * [Image], which marks a single still picture elsewhere.
     */
    val Frames: ImageVector by lazy {
        icon("Frames") {
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                roundedRect(left = 3f, top = 5f, right = 21f, bottom = 19f, radius = 3f)
                moveTo(7f, 5.5f)
                lineTo(7f, 18.5f)
                moveTo(17f, 5.5f)
                lineTo(17f, 18.5f)
            }
            path(fill = SolidColor(Color.Black)) {
                listOf(8f, 12f, 16f).forEach { y ->
                    dot(cx = 5f, cy = y, radius = 0.8f)
                    dot(cx = 19f, cy = y, radius = 0.8f)
                }
            }
            path(fill = SolidColor(Color.Black)) {
                playHead(left = 10.5f, top = 9f, right = 15.5f, bottom = 15f)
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
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(9f, 18f)
                verticalLineTo(6f)
                lineTo(19f, 4f)
                verticalLineTo(16f)
            }
            path(fill = SolidColor(Color.Black)) {
                dot(cx = 7f, cy = 19f, radius = 2f)
                dot(cx = 17f, cy = 17f, radius = 2f)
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
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                moveTo(12f, 5.5f)
                lineTo(21f, 10f)
                lineTo(12f, 14.5f)
                lineTo(3f, 10f)
                close()
                moveTo(3f, 14f)
                lineTo(12f, 18.5f)
                lineTo(21f, 14f)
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
            path(
                stroke = SolidColor(Color.Black),
                strokeLineWidth = 2f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round,
            ) {
                // True circular dial (center 12,12 r 8.5) with a left gap; the
                // arrowhead closes the gap from above, counter-clockwise.
                moveTo(4.01f, 14.91f)
                arcTo(8.5f, 8.5f, 0f, isMoreThanHalf = true, isPositiveArc = false, x1 = 4.01f, y1 = 9.09f)
                moveTo(3.63f, 6.93f)
                lineTo(4.01f, 9.09f)
                lineTo(5.7f, 7.68f)
                moveTo(12f, 12f)
                lineTo(12f, 7.5f)
                moveTo(12f, 12f)
                lineTo(15.3f, 13.8f)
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

    /** Rounded-rect frame shared by the media glyphs (2dp stroke, r ~3). */
    private fun androidx.compose.ui.graphics.vector.PathBuilder.roundedRect(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        radius: Float,
    ) {
        moveTo(left + radius, top)
        lineTo(right - radius, top)
        quadTo(right, top, right, top + radius)
        lineTo(right, bottom - radius)
        quadTo(right, bottom, right - radius, bottom)
        lineTo(left + radius, bottom)
        quadTo(left, bottom, left, bottom - radius)
        lineTo(left, top + radius)
        quadTo(left, top, left + radius, top)
        close()
    }

    /** Filled play head with softened corners so it matches the rounded frames. */
    private fun androidx.compose.ui.graphics.vector.PathBuilder.playHead(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
    ) {
        val middle = (top + bottom) / 2f
        val corner = 0.25f
        val outX = left + (right - left) * corner
        val outY = top + (middle - top) * corner
        val inTopY = middle + (top - middle) * corner
        val inBottomY = middle + (bottom - middle) * corner
        val inBottomX = left + (right - left) * corner
        moveTo(outX, outY)
        lineTo(right + (left - right) * corner, inTopY)
        quadTo(right, middle, right + (left - right) * corner, inBottomY)
        lineTo(inBottomX, bottom + (middle - bottom) * corner)
        quadTo(left, bottom, left, bottom + (top - bottom) * corner)
        lineTo(left, top + (bottom - top) * corner)
        quadTo(left, top, outX, outY)
        close()
    }

    /** True filled circle (the old quad ellipse read as a flattened blob). */
    private fun androidx.compose.ui.graphics.vector.PathBuilder.dot(cx: Float, cy: Float, radius: Float) {
        moveTo(cx - radius, cy)
        arcTo(radius, radius, 0f, isMoreThanHalf = false, isPositiveArc = true, cx + radius, cy)
        arcTo(radius, radius, 0f, isMoreThanHalf = false, isPositiveArc = true, cx - radius, cy)
        close()
    }
}
