package com.fastconv.android.ui.common

import androidx.compose.ui.unit.dp
import org.junit.Assert.assertEquals
import org.junit.Test

class WorkspaceLayoutTest {

    @Test
    fun `workspace chrome constants are normalized across all four workspaces`() {
        assertEquals(24.dp, WorkspaceLayout.horizontalPadding)
        assertEquals(16.dp, WorkspaceLayout.topPadding)
        assertEquals(16.dp, WorkspaceLayout.bottomPadding)
        assertEquals(16.dp, WorkspaceLayout.verticalPadding)
        assertEquals(4.dp, WorkspaceLayout.titleSubtitleGap)
        assertEquals(16.dp, WorkspaceLayout.sectionSpacing)
        // Vertical padding is the shared top/bottom pair used by the
        // scrollable containers (Frames column, Stack LazyColumn, Settings).
        assertEquals(WorkspaceLayout.topPadding, WorkspaceLayout.verticalPadding)
        assertEquals(WorkspaceLayout.bottomPadding, WorkspaceLayout.verticalPadding)
    }
}
