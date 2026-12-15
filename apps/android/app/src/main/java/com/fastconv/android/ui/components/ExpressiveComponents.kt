package com.fastconv.android.ui.components

import android.os.Build
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalInspectionMode
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.ExpressiveTealDarkColorScheme
import com.fastconv.android.ui.theme.ExpressiveTealLightColorScheme
import com.fastconv.android.ui.theme.LocalExpressiveShapes
import com.fastconv.android.ui.theme.LocalExpressiveTypography
import com.fastconv.android.ui.theme.LocalSemanticColors
import com.fastconv.android.ui.theme.SleekDarkPalette
import com.fastconv.android.ui.theme.SleekWhitePalette

/** Severity of a [TonalStatusPill]. */
enum class StatusTone {
    NEUTRAL,
    INFO,
    SUCCESS,
    WARNING,
    ERROR,
}

/**
 * Warning banner with an explicit container/foreground pair that meets WCAG AA
 * and an optional dismiss action.
 */
@Composable
fun ExpressiveWarningBanner(
    message: String,
    modifier: Modifier = Modifier,
    title: String? = null,
    onDismiss: (() -> Unit)? = null,
) {
    val semantic = LocalSemanticColors.current
    val shapes = LocalExpressiveShapes.current
    val resolvedTitle = title ?: stringResource(R.string.expressive_warning_title)
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(shapes.mediumCorner),
        color = semantic.warningContainer,
        contentColor = semantic.onWarningContainer,
    ) {
        Row(
            modifier = Modifier.padding(16.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.Top,
        ) {
            Icon(imageVector = Icons.Filled.Warning, contentDescription = null)
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text(resolvedTitle, style = MaterialTheme.typography.titleSmall)
                Text(message, style = MaterialTheme.typography.bodyMedium)
            }
            if (onDismiss != null) {
                IconButton(onClick = onDismiss) {
                    Icon(
                        imageVector = Icons.Filled.Close,
                        contentDescription = stringResource(R.string.expressive_dismiss),
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
        }
    }
}

/** Compact tonal status indicator, e.g. for conversion results. */
@Composable
fun TonalStatusPill(
    label: String,
    modifier: Modifier = Modifier,
    tone: StatusTone = StatusTone.NEUTRAL,
    leadingIcon: ImageVector? = null,
) {
    val semantic = LocalSemanticColors.current
    val scheme = MaterialTheme.colorScheme
    val shapes = LocalExpressiveShapes.current
    val (containerColor, contentColor) = when (tone) {
        StatusTone.NEUTRAL -> scheme.surfaceContainerHigh to scheme.onSurface
        StatusTone.INFO -> scheme.secondaryContainer to scheme.onSecondaryContainer
        StatusTone.SUCCESS -> semantic.successContainer to semantic.onSuccessContainer
        StatusTone.WARNING -> semantic.warningContainer to semantic.onWarningContainer
        StatusTone.ERROR -> semantic.errorContainer to semantic.onErrorContainer
    }
    val icon = leadingIcon ?: when (tone) {
        StatusTone.SUCCESS -> Icons.Filled.Check
        StatusTone.INFO -> Icons.Filled.Info
        StatusTone.WARNING -> Icons.Filled.Warning
        StatusTone.ERROR -> FastconvIcons.ErrorOutline
        StatusTone.NEUTRAL -> null
    }
    Surface(
        modifier = modifier,
        // A pill clips a wrapping multi-line error horizontally; status
        // banners use a soft rounded rectangle instead.
        shape = if (tone == StatusTone.ERROR) {
            RoundedCornerShape(12.dp)
        } else {
            shapes.pill
        },
        color = containerColor,
        contentColor = contentColor,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (icon != null) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    modifier = Modifier.size(16.dp),
                )
            }
            Text(label, style = MaterialTheme.typography.labelLarge)
        }
    }
}

/** Elevated section container with an emphasized heading. */
@Composable
fun ExpressiveSectionCard(
    title: String,
    modifier: Modifier = Modifier,
    subtitle: String? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val shapes = LocalExpressiveShapes.current
    val typography = LocalExpressiveTypography.current
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(shapes.largeCorner),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = title,
                    style = typography.emphasized.titleLarge,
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
            content()
        }
    }
}

/** Selectable swatch that previews one [ThemeMode]. */
@Composable
fun ThemePreviewCard(
    label: String,
    mode: ThemeMode,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    darkPreference: DarkThemePreference = DarkThemePreference.SYSTEM,
) {
    val shapes = LocalExpressiveShapes.current
    val scheme = MaterialTheme.colorScheme
    val (canvas, accent) = mode.previewColors(darkPreference)
    Surface(
        // `selectable` with the RadioButton role makes TalkBack announce the
        // swatch's selection state instead of reading it as a plain button.
        modifier = modifier.selectable(
            selected = selected,
            onClick = onClick,
            role = Role.RadioButton,
        ),
        shape = RoundedCornerShape(shapes.mediumCorner),
        color = scheme.surfaceContainerLow,
        border = BorderStroke(
            if (selected) 2.dp else 1.dp,
            if (selected) scheme.primary else scheme.outlineVariant,
        ),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(36.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(canvas)
                    .padding(8.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    Modifier
                        .size(12.dp)
                        .clip(CircleShape)
                        .background(accent),
                )
                Box(
                    Modifier
                        .size(12.dp)
                        .clip(CircleShape)
                        .background(accent.copy(alpha = 0.5f)),
                )
            }
            Text(
                text = label,
                style = MaterialTheme.typography.labelLarge,
                color = scheme.onSurface,
            )
        }
    }
}

/**
 * Canvas/accent of one theme swatch.
 *
 * `Dynamic` must preview the *actual* Material You palette, not the scheme
 * currently applied (which may be Sleek White while the user looks at the
 * Dynamic card). On API 31+ that is the platform palette; older devices and
 * previews fall back to the expressive teal baseline the resolver uses.
 */
@Composable
private fun ThemeMode.previewColors(
    darkPreference: DarkThemePreference,
): Pair<Color, Color> {
    val context = LocalContext.current
    val inspection = LocalInspectionMode.current
    return when (this) {
        ThemeMode.DYNAMIC -> {
            // Preview what will actually be applied: the stored preference
            // wins over the system theme, not the currently applied scheme.
            val dark = when (darkPreference) {
                DarkThemePreference.SYSTEM -> isSystemInDarkTheme()
                DarkThemePreference.LIGHT -> false
                DarkThemePreference.DARK -> true
            }
            val scheme = when {
                inspection -> if (dark) {
                    ExpressiveTealDarkColorScheme
                } else {
                    ExpressiveTealLightColorScheme
                }
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> if (dark) {
                    dynamicDarkColorScheme(context)
                } else {
                    dynamicLightColorScheme(context)
                }
                dark -> ExpressiveTealDarkColorScheme
                else -> ExpressiveTealLightColorScheme
            }
            scheme.surface to scheme.primary
        }
        ThemeMode.SLEEK_WHITE -> SleekWhitePalette.canvas to SleekWhitePalette.primary
        ThemeMode.SLEEK_DARK -> SleekDarkPalette.canvas to SleekDarkPalette.primary
    }
}

/**
 * Read-only capability badge.
 *
 * Deliberately flatter than a FilterChip (no selected container, no
 * interaction): a static fact must not look tappable. Chips wrap inside a
 * FlowRow, so a long format list never clips at 2.0x font scale.
 */
@Composable
fun CapabilityChip(label: String, modifier: Modifier = Modifier) {
    Surface(
        modifier = modifier,
        shape = MaterialTheme.shapes.small,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
        )
    }
}
