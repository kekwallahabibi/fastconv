package com.fastconv.android.ui.navigation

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.fastconv.android.FastconvEngine
import com.fastconv.android.R
import com.fastconv.android.data.DarkThemePreference
import com.fastconv.android.data.ThemeMode
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.ui.convert.ConvertRoute
import com.fastconv.android.ui.convert.ConvertViewModel
import com.fastconv.android.ui.convert.SharedIntake
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.placeholders.FramesScreen
import com.fastconv.android.ui.placeholders.StackScreen
import com.fastconv.android.ui.settings.SettingsScreen

/** Top-level tabs; [icon] comes from the core icon set or [FastconvIcons]. */
private enum class FastconvDestination(
    val route: String,
    val labelRes: Int,
    val icon: ImageVector,
) {
    CONVERT("convert", R.string.nav_convert, FastconvIcons.Convert),
    FRAMES("frames", R.string.nav_frames, FastconvIcons.Image),
    STACK("stack", R.string.nav_stack, FastconvIcons.Layers),
    SETTINGS("settings", R.string.nav_settings, Icons.Filled.Settings),
}

/**
 * Adaptive M3 Expressive shell.
 *
 * Compact widths get a [NavigationBar], medium/expanded widths a
 * [NavigationRail]. The [ConvertViewModel] is created here, outside the
 * [NavHost], so the queue survives every tab switch; each destination is
 * restored with `saveState`/`restoreState`.
 */
@Composable
fun AdaptiveNavigationShell(
    engine: FastconvEngine,
    themeSettings: ThemeSettings,
    onThemeModeSelected: (ThemeMode) -> Unit,
    onDarkPreferenceSelected: (DarkThemePreference) -> Unit,
    sharedIntake: SharedIntake,
    onSharedIntakeConsumed: () -> Unit,
) {
    val context = LocalContext.current
    val convertViewModel: ConvertViewModel = viewModel(
        factory = ConvertViewModel.factory(context, engine),
    )
    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route ?: FastconvDestination.CONVERT.route

    BoxWithConstraints(Modifier.fillMaxSize()) {
        val widthClass = NavigationWidthClass.classify(maxWidth.value.toInt())
        val navigate: (FastconvDestination) -> Unit = { destination ->
            if (currentRoute != destination.route) {
                navController.navigate(destination.route) {
                    popUpTo(navController.graph.findStartDestination().id) { saveState = true }
                    launchSingleTop = true
                    restoreState = true
                }
            }
        }
        Scaffold(
            bottomBar = {
                if (!widthClass.usesNavigationRail) {
                    NavigationBar {
                        FastconvDestination.entries.forEach { destination ->
                            NavigationBarItem(
                                selected = currentRoute == destination.route,
                                onClick = { navigate(destination) },
                                icon = {
                                    Icon(imageVector = destination.icon, contentDescription = null)
                                },
                                label = { Text(stringResource(destination.labelRes)) },
                            )
                        }
                    }
                }
            },
        ) { padding ->
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding),
            ) {
                if (widthClass.usesNavigationRail) {
                    // The surrounding Scaffold already applies the safe-area
                    // padding, so the rail must not add its own insets again.
                    NavigationRail(
                        modifier = Modifier.fillMaxHeight(),
                        windowInsets = WindowInsets(0, 0, 0, 0),
                    ) {
                        FastconvDestination.entries.forEach { destination ->
                            NavigationRailItem(
                                selected = currentRoute == destination.route,
                                onClick = { navigate(destination) },
                                icon = {
                                    Icon(imageVector = destination.icon, contentDescription = null)
                                },
                                label = { Text(stringResource(destination.labelRes)) },
                            )
                        }
                    }
                }
                NavHost(
                    navController = navController,
                    startDestination = FastconvDestination.CONVERT.route,
                    modifier = Modifier.weight(1f),
                ) {
                    composable(FastconvDestination.CONVERT.route) {
                        ConvertRoute(
                            viewModel = convertViewModel,
                            sharedIntake = sharedIntake,
                            onSharedIntakeConsumed = onSharedIntakeConsumed,
                        )
                    }
                    composable(FastconvDestination.FRAMES.route) { FramesScreen() }
                    composable(FastconvDestination.STACK.route) { StackScreen() }
                    composable(FastconvDestination.SETTINGS.route) {
                        SettingsScreen(
                            engine = engine,
                            themeSettings = themeSettings,
                            onThemeModeSelected = onThemeModeSelected,
                            onDarkPreferenceSelected = onDarkPreferenceSelected,
                        )
                    }
                }
            }
        }
    }
}
