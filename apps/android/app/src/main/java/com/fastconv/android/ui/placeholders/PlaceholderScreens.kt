package com.fastconv.android.ui.placeholders

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.fastconv.android.R
import com.fastconv.android.ui.components.ExpressiveSectionCard
import com.fastconv.android.ui.components.TonalStatusPill
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.theme.LocalExpressiveTypography

/** Frames extraction workspace placeholder. */
@Composable
fun FramesScreen() {
    PlaceholderScreen(
        title = stringResource(R.string.nav_frames),
        subtitle = stringResource(R.string.frames_subtitle),
        icon = FastconvIcons.Image,
    )
}

/** Image stacking workspace placeholder. */
@Composable
fun StackScreen() {
    PlaceholderScreen(
        title = stringResource(R.string.nav_stack),
        subtitle = stringResource(R.string.stack_subtitle),
        icon = FastconvIcons.Layers,
    )
}

@Composable
private fun PlaceholderScreen(title: String, subtitle: String, icon: ImageVector) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text(
            text = title,
            style = LocalExpressiveTypography.current.emphasized.headlineLarge,
            color = MaterialTheme.colorScheme.onSurface,
        )
        ExpressiveSectionCard(title = title, subtitle = subtitle) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                modifier = Modifier.size(48.dp),
                tint = MaterialTheme.colorScheme.primary,
            )
            TonalStatusPill(
                label = stringResource(R.string.placeholder_coming_soon),
                tone = StatusTone.INFO,
            )
            Text(
                text = stringResource(R.string.placeholder_ready_note),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
