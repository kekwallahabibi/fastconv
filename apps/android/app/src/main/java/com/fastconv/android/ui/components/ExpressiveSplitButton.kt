package com.fastconv.android.ui.components

import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.ui.theme.ExpressiveMotion
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalReducedMotion

/** One entry of the split button's trailing menu. */
data class ExpressiveSplitMenuItem(
    val label: String,
    val onClick: () -> Unit,
    val enabled: Boolean = true,
)

/**
 * M3 Expressive split button: a bold primary segment plus a trailing menu
 * trigger. The shared container morphs its corners while the menu is open and
 * the chevron rotates; both fall back to an immediate state change when motion
 * is reduced.
 */
@Composable
fun ExpressiveSplitButton(
    label: String,
    onClick: () -> Unit,
    menuItems: List<ExpressiveSplitMenuItem>,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    menuContentDescription: String? = null,
) {
    var expanded by remember { mutableStateOf(false) }
    // A caller can disable the button while the menu is open; the menu must not
    // stay actionable behind a disabled trigger.
    LaunchedEffect(enabled) {
        if (!enabled) expanded = false
    }
    Box(modifier) {
        SplitButtonChrome(
            label = label,
            enabled = enabled,
            expanded = expanded,
            onPrimaryClick = onClick,
            onTrailingClick = { expanded = true },
            menuContentDescription = menuContentDescription,
        )
        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
        ) {
            menuItems.forEach { item ->
                DropdownMenuItem(
                    text = { Text(item.label) },
                    onClick = {
                        expanded = false
                        item.onClick()
                    },
                    enabled = enabled && item.enabled,
                )
            }
        }
    }
}

/**
 * Split button whose trailing segment is a pure trigger (for example opening a
 * modal sheet) instead of a dropdown menu.
 */
@Composable
fun ExpressiveSplitButton(
    label: String,
    onClick: () -> Unit,
    expanded: Boolean,
    onTrailingClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    menuContentDescription: String? = null,
) {
    SplitButtonChrome(
        label = label,
        enabled = enabled,
        expanded = expanded,
        onPrimaryClick = onClick,
        onTrailingClick = onTrailingClick,
        menuContentDescription = menuContentDescription,
        modifier = modifier,
    )
}

@Composable
private fun SplitButtonChrome(
    label: String,
    enabled: Boolean,
    expanded: Boolean,
    onPrimaryClick: () -> Unit,
    onTrailingClick: () -> Unit,
    menuContentDescription: String?,
    modifier: Modifier = Modifier,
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
    val containerColor = if (enabled) scheme.primary else scheme.onSurface.copy(alpha = DisabledContainerAlpha)
    val contentColor = if (enabled) scheme.onPrimary else scheme.onSurface.copy(alpha = DisabledContentAlpha)

    Surface(
        shape = shape,
        color = containerColor,
        contentColor = contentColor,
        modifier = modifier.height(52.dp),
    ) {
        Row(Modifier.fillMaxSize(), verticalAlignment = Alignment.CenterVertically) {
            Row(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .clickable(
                        enabled = enabled,
                        role = Role.Button,
                        onClick = onPrimaryClick,
                    )
                    .padding(horizontal = 20.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = label,
                    style = MaterialTheme.typography.titleMedium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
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
                    .clickable(
                        enabled = enabled,
                        role = Role.Button,
                        onClick = onTrailingClick,
                    )
                    .semantics { contentDescription = menuDescription },
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    imageVector = Icons.Filled.KeyboardArrowDown,
                    contentDescription = null,
                    modifier = Modifier.rotate(chevronRotation),
                )
            }
        }
    }
}

// Material 3 disabled-state opacities for filled buttons.
private const val DisabledContainerAlpha = 0.12f
private const val DisabledContentAlpha = 0.38f
