package com.fastconv.android.ui.components

import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.ui.theme.ExpressiveMotion
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalReducedMotion

/**
 * M3 Expressive split button: a bold primary segment plus a trailing trigger
 * (for example opening a target-format sheet). The shared container morphs its
 * corners while the sheet is open and the chevron rotates; both fall back to an
 * immediate state change when motion is reduced.
 *
 * [enabled] gates the primary action only. [trailingEnabled] is separate so
 * choosing a target stays possible while the primary action is blocked (for
 * example when the batch has no output folder yet).
 */
@Composable
fun ExpressiveSplitButton(
    label: String,
    onClick: () -> Unit,
    expanded: Boolean,
    onTrailingClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    trailingEnabled: Boolean = enabled,
    menuContentDescription: String? = null,
) {
    val shapes = LocalExpressiveShapes.current
    val reducedMotion = LocalReducedMotion.current
    val corner by animateDpAsState(
        targetValue = if (expanded) shapes.largeCorner else shapes.mediumCorner,
        animationSpec = if (reducedMotion) snap() else ExpressiveMotion.spatialFast.animationSpec(),
        label = "SplitButtonCorner",
    )
    val chevronRotation by animateFloatAsState(
        targetValue = if (expanded) 180f else 0f,
        animationSpec = if (reducedMotion) snap() else ExpressiveMotion.spatialFast.animationSpec(),
        label = "SplitButtonChevron",
    )
    val menuDescription = menuContentDescription
        ?: stringResource(R.string.expressive_more_options)
    val shape = RoundedCornerShape(corner)
    val scheme = MaterialTheme.colorScheme
    val containerColor = if (enabled) {
        scheme.primary
    } else {
        scheme.onSurface.copy(alpha = DisabledContainerAlpha)
    }
    val contentColor = if (enabled) {
        scheme.onPrimary
    } else {
        scheme.onSurface.copy(alpha = DisabledContentAlpha)
    }
    // The trailing segment keeps its own contrast when only it is enabled.
    val trailingContainer = if (trailingEnabled) {
        scheme.primary
    } else {
        scheme.onSurface.copy(alpha = DisabledContainerAlpha)
    }
    val trailingContent = if (trailingEnabled) {
        scheme.onPrimary
    } else {
        scheme.onSurface.copy(alpha = DisabledContentAlpha)
    }

    Surface(
        shape = shape,
        color = containerColor,
        contentColor = contentColor,
        // heightIn, not a fixed height: at 2.0x font scale the label grows and
        // must not be clipped by a hard 52dp box. IntrinsicSize.Min prevents
        // fillMaxHeight() children from expanding the button to the full screen.
        modifier = modifier.heightIn(min = 52.dp),
    ) {
        Row(
            Modifier
                .fillMaxWidth()
                .height(IntrinsicSize.Min)
                .heightIn(min = 52.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Row(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .clickable(
                        enabled = enabled,
                        role = Role.Button,
                        onClick = onClick,
                    )
                    .padding(horizontal = 20.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = label,
                    style = MaterialTheme.typography.titleMedium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.weight(1f),
                )
            }
            Box(
                Modifier
                    .width(1.dp)
                    .height(24.dp)
                    .background(contentColor.copy(alpha = 0.24f)),
            )
            Box(
                modifier = Modifier
                    .width(52.dp)
                    .fillMaxHeight()
                    // The outer Surface may be disabled while the chevron is
                    // not: paint the trailing segment's own container.
                    .background(trailingContainer)
                    .clickable(
                        enabled = trailingEnabled,
                        role = Role.Button,
                        onClick = onTrailingClick,
                    )
                    .semantics { contentDescription = menuDescription },
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = Icons.Filled.KeyboardArrowDown,
                    contentDescription = null,
                    tint = trailingContent,
                    modifier = Modifier.rotate(chevronRotation),
                )
            }
        }
    }
}

// Material 3 disabled-state opacities for filled buttons.
private const val DisabledContainerAlpha = 0.12f
private const val DisabledContentAlpha = 0.38f
