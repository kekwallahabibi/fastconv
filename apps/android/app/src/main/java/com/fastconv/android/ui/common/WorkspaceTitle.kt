package com.fastconv.android.ui.common

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.fastconv.android.ui.theme.LocalExpressiveTypography

/**
 * Shared workspace chrome measurements: the container padding and spacing
 * every top-level workspace (Convert/Frames/Stack/Settings) applies at its
 * top edge, so titles line up identically in portrait, landscape, light and
 * dark. Referencing these constants (never literals) keeps them in lockstep.
 */
object WorkspaceLayout {
    /** Leading/trailing inset of every workspace container and title row. */
    val horizontalPadding = 24.dp

    /** Top inset of every workspace container. */
    val topPadding = 16.dp

    /** Bottom inset paired with [topPadding] in scrollable containers. */
    val bottomPadding = 16.dp

    /** Gap between a workspace title and its subtitle, where one exists. */
    val titleSubtitleGap = 4.dp

    /** Gap between the title block and the first section below it. */
    val sectionSpacing = 16.dp

    /** Vertical padding (top and bottom) for scrollable workspace containers. */
    val verticalPadding = topPadding
}

/**
 * The one top workspace title used by all four workspaces: emphasized
 * headlineMedium with heading semantics, and — when [subtitle] is present —
 * a [MaterialTheme.typography.bodyMedium] subtitle in onSurfaceVariant,
 * [WorkspaceLayout.titleSubtitleGap] below the title.
 *
 * No fixed heights: at 2.0x font scale the title and subtitle wrap/grow
 * freely instead of clipping. Container insets are the caller's job and must
 * come from [WorkspaceLayout] so every workspace aligns.
 */
@Composable
fun WorkspaceTitle(
    title: String,
    modifier: Modifier = Modifier,
    subtitle: String? = null,
) {
    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(WorkspaceLayout.titleSubtitleGap),
    ) {
        Text(
            text = title,
            style = LocalExpressiveTypography.current.emphasized.headlineMedium,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.semantics { heading() },
        )
        if (subtitle != null) {
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
