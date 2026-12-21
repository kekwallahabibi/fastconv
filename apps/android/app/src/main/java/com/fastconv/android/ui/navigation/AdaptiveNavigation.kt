package com.fastconv.android.ui.navigation

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.fastconv.android.BuildConfig
import com.fastconv.android.FastconvEngine
import com.fastconv.android.R
import com.fastconv.android.data.HistoryRepository
import com.fastconv.android.data.PreviousExitBannerGate
import com.fastconv.android.data.historyPreferencesDataStore
import com.fastconv.android.data.shouldShowExitBanner
import com.fastconv.android.ui.benchmark.BenchmarkFeatureRegistry
import com.fastconv.android.ui.convert.ConvertRoute
import com.fastconv.android.ui.convert.ConvertViewModel
import com.fastconv.android.ui.convert.SharedIntake
import com.fastconv.android.ui.frames.FramesRoute
import com.fastconv.android.ui.frames.FramesViewModel
import com.fastconv.android.ui.history.HistorySheet
import com.fastconv.android.ui.icons.FastconvIcons
import com.fastconv.android.ui.settings.PreviousExitBanner
import com.fastconv.android.ui.settings.SettingsScreen
import com.fastconv.android.ui.settings.SettingsViewModel
import com.fastconv.android.ui.stack.StackRoute
import com.fastconv.android.ui.stack.StackViewModel
import com.fastconv.android.ui.theme.ExpressiveMotion
import com.fastconv.android.ui.theme.LocalReducedMotion
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiCompiledCapabilities

/** Top-level tabs; [icon] comes from the core icon set or [FastconvIcons]. */
private enum class FastconvDestination(
    val route: String,
    /** Main-res label; null when the label lives in the debug source set only. */
    val labelRes: Int?,
    val icon: ImageVector,
) {
    CONVERT("convert", R.string.nav_convert, FastconvIcons.Convert),
    // Film strip, not the single-image icon shared with the media pills.
    FRAMES("frames", R.string.nav_frames, FastconvIcons.Frames),
    STACK("stack", R.string.nav_stack, FastconvIcons.Layers),
    SETTINGS("settings", R.string.nav_settings, Icons.Filled.Settings),

    // Debug-only benchmark menu. The label is resolved from the debug res at
    // runtime (main code cannot reference debug resources), so release
    // carries neither the tab nor any benchmark string.
    DEBUG_TOOLS("debug-tools", null, FastconvIcons.Tune),
}

/**
 * Adaptive M3 Expressive shell.
 *
 * Compact widths get a [NavigationBar], medium/expanded widths a
 * [NavigationRail]. The workspace ViewModels are created here, outside the
 * [NavHost], so queue, picked media and in-flight runs survive every tab
 * switch; each destination is restored with `saveState`/`restoreState`.
 */
@Composable
fun AdaptiveNavigationShell(
    engine: FastconvEngine,
    sharedIntake: SharedIntake,
    onSharedIntakeConsumed: (Int) -> Unit,
    onConversionActiveChanged: (Boolean) -> Unit = {},
) {
    val context = LocalContext.current
    val appContext = context.applicationContext
    // Loading the native library can fail on an unsupported device: resolve
    // capabilities with the previous home screen's error fallback instead of
    // letting the failure escape composition.
    var capabilitiesRetry by remember { mutableIntStateOf(0) }
    val capabilitiesState by produceState<Result<FfiCompiledCapabilities>?>(
        initialValue = null,
        engine,
        capabilitiesRetry,
    ) {
        value = withContext(Dispatchers.IO) {
            try {
                Result.success(engine.compiledCapabilities())
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                Result.failure(failure)
            }
        }
    }
    val capabilities = capabilitiesState
    if (capabilities == null) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            CircularProgressIndicator()
        }
        return
    }
    val failure = capabilities.exceptionOrNull()
    if (failure != null) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Column(
                modifier = Modifier.padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Text(
                    text = stringResource(
                        R.string.main_native_error,
                        com.fastconv.android.FastconvFailure.userMessageOf(failure),
                    ),
                    color = MaterialTheme.colorScheme.error,
                )
                Button(onClick = { capabilitiesRetry += 1 }) {
                    Text(stringResource(R.string.main_native_retry))
                }
            }
        }
        return
    }
    val compiled = capabilities.getOrThrow()

    val settingsViewModel: SettingsViewModel = viewModel(
        factory = SettingsViewModel.factory(context, engine),
    )
    val settings by settingsViewModel.uiState.collectAsStateWithLifecycle()
    val outputSettings = settingsViewModel.outputSettings

    // Previous-exit banner: shown once per abnormal exit. The gate persists
    // the acknowledged exit key, so dismissing or sharing hides it for good
    // (until a later exit happens). The preferences read runs on IO behind a
    // loaded flag, so a seen banner never flashes before the read lands.
    val previousExit = settings.lastExit
    val bannerGate = remember(appContext) { PreviousExitBannerGate(appContext) }
    var acknowledgedBannerKey by remember { mutableStateOf<String?>(null) }
    var seenBannerKey by remember { mutableStateOf<String?>(null) }
    var bannerGateLoaded by remember { mutableStateOf(false) }
    LaunchedEffect(bannerGate) {
        seenBannerKey = withContext(Dispatchers.IO) { bannerGate.seenKey() }
        bannerGateLoaded = true
    }
    val showPreviousExitBanner =
        bannerGateLoaded &&
            shouldShowExitBanner(previousExit, seenBannerKey) &&
            acknowledgedBannerKey != previousExit?.bannerKey()

    val historyRepository = remember(appContext) {
        HistoryRepository(appContext.historyPreferencesDataStore)
    }
    val history by historyRepository.entries.collectAsStateWithLifecycle(
        initialValue = emptyList(),
    )
    val historyScope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    // The history sheet is a separate modal window: a snackbar on the shell
    // host would render underneath it, so while it is open failures go to a
    // host rendered inside the sheet instead.
    val historySnackbarHostState = remember { SnackbarHostState() }
    var showHistory by rememberSaveable { mutableStateOf(false) }
    // A failure bound to the sheet's host, kept until the sheet shows it: the
    // host disappears when the sheet closes and would otherwise leave the
    // collector suspended on a snackbar that can never time out.
    var historyFailure by remember { mutableStateOf<String?>(null) }
    val historyWriteFailed = stringResource(R.string.history_update_failed)
    // Best-effort history writes report failures here instead of vanishing.
    LaunchedEffect(historyWriteFailed) {
        // Process-wide channel: the foreground service records history with
        // its own repository instance, so collect the companion flow.
        HistoryRepository.failures.collect {
            if (showHistory) {
                historyFailure = historyWriteFailed
            } else {
                snackbarHostState.showSnackbar(historyWriteFailed)
            }
        }
    }

    // Every converter reads the current preset at run time, so switching it in
    // Settings applies to the next conversion without recreating anything.
    val budgetProvider = { settingsViewModel.currentBudget() }
    val collisionProvider = { settingsViewModel.currentCollisionStrategy() }

    val convertViewModel: ConvertViewModel = viewModel(
        factory = ConvertViewModel.factory(
            context = context,
            engine = engine,
            capabilities = compiled,
            outputSettings = outputSettings,
            budgetProvider = budgetProvider,
            collisionStrategyProvider = collisionProvider,
        ),
    )
    // Hoisted alongside Convert so both workspaces keep their picked media,
    // options and in-flight run across tab switches.
    val framesViewModel: FramesViewModel = viewModel(
        factory = FramesViewModel.factory(
            context = context,
            engine = engine,
            capabilities = compiled,
            outputSettings = outputSettings,
            budgetProvider = budgetProvider,
            collisionStrategyProvider = collisionProvider,
            historyRepository = historyRepository,
        ),
    )
    val stackViewModel: StackViewModel = viewModel(
        factory = StackViewModel.factory(
            context = context,
            engine = engine,
            capabilities = compiled,
            outputSettings = outputSettings,
            budgetProvider = budgetProvider,
            collisionStrategyProvider = collisionProvider,
            historyRepository = historyRepository,
        ),
    )

    // Keep-screen-awake is an Activity concern: report whether any workspace is
    // converting and let MainActivity combine it with the persisted toggle.
    val convertState by convertViewModel.state.collectAsStateWithLifecycle()
    val framesState by framesViewModel.state.collectAsStateWithLifecycle()
    val stackState by stackViewModel.state.collectAsStateWithLifecycle()
    val converting = convertState.canCancel || framesState.run.isRunning || stackState.run.isRunning
    LaunchedEffect(converting) {
        onConversionActiveChanged(converting)
    }
    DisposableEffect(Unit) {
        onDispose { onConversionActiveChanged(false) }
    }

    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route ?: FastconvDestination.CONVERT.route
    // Captured once for the NavHost transition lambdas (not composable scopes):
    // reduced motion snaps with no slide, per ExpressiveMotion.tabEnterTransition.
    val reducedMotion = LocalReducedMotion.current
    // The benchmark tab exists only in debug builds where the ServiceLoader
    // found an implementation; release short-circuits on BuildConfig.DEBUG and
    // never even touches the registry.
    val debugToolsAvailable = BuildConfig.DEBUG && BenchmarkFeatureRegistry.feature != null
    val destinations = remember(debugToolsAvailable) {
        FastconvDestination.entries.filter { it != FastconvDestination.DEBUG_TOOLS || debugToolsAvailable }
    }
    val orderedRoutes = destinations.map { it.route }

    // A warm share must land on the workspace that consumes it, whichever tab
    // the user left open. Key on the restored route too: after rotation the
    // back stack is initially null, and a pending share must still navigate
    // once the real route arrives.
    LaunchedEffect(sharedIntake.sequence, backStackEntry?.destination?.route) {
        val route = backStackEntry?.destination?.route ?: return@LaunchedEffect
        if (sharedIntake.items.isNotEmpty() && route != FastconvDestination.CONVERT.route) {
            navController.navigate(FastconvDestination.CONVERT.route) {
                popUpTo(navController.graph.findStartDestination().id) { saveState = true }
                launchSingleTop = true
                restoreState = true
            }
        }
    }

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
            topBar = {
                if (showPreviousExitBanner && previousExit != null) {
                    PreviousExitBanner(
                        info = previousExit,
                        crashReportProvider = settingsViewModel::crashReport,
                        onAcknowledge = {
                            bannerGate.markSeen(previousExit)
                            acknowledgedBannerKey = previousExit.bannerKey()
                        },
                    )
                }
            },
            snackbarHost = { SnackbarHost(snackbarHostState) },
            bottomBar = {
                if (!widthClass.usesNavigationRail) {
                    NavigationBar {
                        destinations.forEach { destination ->
                            NavigationBarItem(
                                selected = currentRoute == destination.route,
                                onClick = { navigate(destination) },
                                icon = {
                                    Icon(imageVector = destination.icon, contentDescription = null)
                                },
                                label = { DestinationLabel(destination) },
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
                        destinations.forEach { destination ->
                            NavigationRailItem(
                                selected = currentRoute == destination.route,
                                onClick = { navigate(destination) },
                                icon = {
                                    Icon(imageVector = destination.icon, contentDescription = null)
                                },
                                label = { DestinationLabel(destination) },
                            )
                        }
                    }
                    // Separates the rail from the content on wide layouts
                    // instead of letting it float against the page.
                    VerticalDivider(modifier = Modifier.fillMaxHeight())
                }
                NavHost(
                    navController = navController,
                    startDestination = FastconvDestination.CONVERT.route,
                    modifier = Modifier.weight(1f),
                    // Direction-aware shared-axis slide (fwd = enter from right /
                    // exit left, back = vice versa) by destination ordinal.
                    // Pop reuses the same initial->target direction, so the slide
                    // reverses. Reduced motion resolves to NONE inside the helper
                    // and snaps with EnterTransition.None/ExitTransition.None.
                    // Navigation semantics (navigate/popUpTo/saveState) unchanged.
                    enterTransition = {
                        ExpressiveMotion.tabEnterTransition(
                            ExpressiveMotion.tabSlideDirection(
                                initialState.destination.route,
                                targetState.destination.route,
                                orderedRoutes,
                                reducedMotion,
                            ),
                        )
                    },
                    exitTransition = {
                        ExpressiveMotion.tabExitTransition(
                            ExpressiveMotion.tabSlideDirection(
                                initialState.destination.route,
                                targetState.destination.route,
                                orderedRoutes,
                                reducedMotion,
                            ),
                        )
                    },
                    popEnterTransition = {
                        ExpressiveMotion.tabEnterTransition(
                            ExpressiveMotion.tabSlideDirection(
                                initialState.destination.route,
                                targetState.destination.route,
                                orderedRoutes,
                                reducedMotion,
                            ),
                        )
                    },
                    popExitTransition = {
                        ExpressiveMotion.tabExitTransition(
                            ExpressiveMotion.tabSlideDirection(
                                initialState.destination.route,
                                targetState.destination.route,
                                orderedRoutes,
                                reducedMotion,
                            ),
                        )
                    },
                ) {
                    composable(FastconvDestination.CONVERT.route) {
                        ConvertRoute(
                            viewModel = convertViewModel,
                            sharedIntake = sharedIntake,
                            onSharedIntakeConsumed = onSharedIntakeConsumed,
                            historyCount = history.size,
                            onOpenHistory = { showHistory = true },
                        )
                    }
                    composable(FastconvDestination.FRAMES.route) {
                        FramesRoute(viewModel = framesViewModel)
                    }
                    composable(FastconvDestination.STACK.route) {
                        StackRoute(viewModel = stackViewModel)
                    }
                    composable(FastconvDestination.SETTINGS.route) {
                        SettingsScreen(
                            state = settings,
                            historyCount = history.size,
                            messages = settingsViewModel.messages,
                            onThemeModeSelected = settingsViewModel::setThemeMode,
                            onDarkPreferenceSelected = settingsViewModel::setDarkPreference,
                            onSaveLocationSelected = settingsViewModel::setSaveLocationMode,
                            onCustomFolderPicked = settingsViewModel::setCustomFolder,
                            onResetCustomFolder = settingsViewModel::resetCustomFolder,
                            onCollisionStrategySelected = settingsViewModel::setCollisionStrategy,
                            onKeepScreenAwakeChanged = settingsViewModel::setKeepScreenAwake,
                            onMemoryPresetSelected = settingsViewModel::setMemoryPreset,
                            onRefreshHardware = settingsViewModel::refreshHardware,
                            onOpenHistory = { showHistory = true },
                            crashReportProvider = settingsViewModel::crashReport,
                        )
                    }
                    // Registered even when the feature is absent so the route
                    // explains itself instead of crashing; without the tab it
                    // stays unreachable in release builds.
                    composable(FastconvDestination.DEBUG_TOOLS.route) {
                        val feature = BenchmarkFeatureRegistry.feature
                        if (feature != null) {
                            feature.BenchmarkScreen(
                                engine = engine,
                                onBack = { navController.popBackStack() },
                            )
                        } else {
                            DebugToolsUnavailable(BenchmarkFeatureRegistry.unavailableReason)
                        }
                    }
                }
            }
        }
    }

    if (showHistory) {
        HistorySheet(
            entries = history,
            onDismiss = { showHistory = false },
            onDelete = { id ->
                historyScope.launch {
                    try {
                        historyRepository.delete(id)
                    } catch (cancellation: CancellationException) {
                        throw cancellation
                    } catch (_: IOException) {
                        // Best-effort maintenance must not crash the app, but
                        // silently keeping the entry would look like a no-op.
                        val message = context.getString(R.string.history_update_failed)
                        if (showHistory) {
                            historyFailure = message
                        } else {
                            snackbarHostState.showSnackbar(message)
                        }
                    }
                }
            },
            onClear = {
                historyScope.launch {
                    try {
                        historyRepository.clear()
                    } catch (cancellation: CancellationException) {
                        throw cancellation
                    } catch (_: IOException) {
                        val message = context.getString(R.string.history_update_failed)
                        if (showHistory) {
                            historyFailure = message
                        } else {
                            snackbarHostState.showSnackbar(message)
                        }
                    }
                }
            },
            snackbarHostState = historySnackbarHostState,
            pendingMessage = historyFailure,
            onMessageShown = { historyFailure = null },
        )
    }
}

/**
 * Tab label for [destination]. The debug tools entry has no main-res label:
 * its text lives in the debug source set and is resolved by name, so the
 * release APK contains neither the tab nor a benchmark string.
 */
@Composable
private fun DestinationLabel(destination: FastconvDestination) {
    val labelRes = destination.labelRes
    if (labelRes != null) {
        Text(stringResource(labelRes))
    } else {
        Text(debugOnlyString("debug_tools_tab"))
    }
}

/**
 * Resolves a string that only exists in the debug source set. Main code
 * cannot reference debug resources directly (the release variant generates no
 * R entry for them), so the name is looked up at runtime; [fallback] keeps the
 * placeholder readable if the resource is ever absent.
 */
@Composable
private fun debugOnlyString(name: String, fallback: String = name): String {
    val context = LocalContext.current
    val id = remember(name, context) {
        context.resources.getIdentifier(name, "string", context.packageName)
    }
    return if (id != 0) stringResource(id) else fallback
}

/** Placeholder for the debug tools route when no implementation is registered. */
@Composable
private fun DebugToolsUnavailable(reason: String?) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(
            text = debugOnlyString("debug_tools_unavailable", "Unavailable in this build"),
            style = MaterialTheme.typography.titleMedium,
        )
        if (reason != null) {
            Text(
                text = reason,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}
