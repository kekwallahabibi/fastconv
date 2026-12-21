package com.fastconv.android

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.res.stringResource
import androidx.core.content.ContextCompat
import androidx.core.content.IntentCompat
import androidx.lifecycle.ViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.data.AppPreferences
import com.fastconv.android.data.OutputSettings
import com.fastconv.android.data.ThemePreferences
import com.fastconv.android.data.ThemeSettings
import com.fastconv.android.data.appPreferencesDataStore
import com.fastconv.android.data.themePreferencesDataStore
import com.fastconv.android.ui.convert.IntakeMedia
import com.fastconv.android.ui.convert.SharedIntake
import com.fastconv.android.ui.convert.ShareIntentExtractor
import com.fastconv.android.ui.convert.SharePayload
import com.fastconv.android.ui.navigation.AdaptiveNavigationShell
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Single activity hosting the adaptive Compose shell.
 *
 * It owns the two Android-only intake paths (SAF launchers live in Compose,
 * share intents here) and converts them into the platform-neutral models the
 * pure UI core consumes.
 */
class MainActivity : ComponentActivity() {

    /**
     * The system prompt is only launched from the in-app rationale dialog, once
     * the UI is visible: a bare popup over a blank screen explains nothing.
     * A denial is acknowledged non-blockingly instead of being dropped.
     */
    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (!granted) {
                Toast.makeText(
                    this,
                    getString(R.string.notification_permission_denied),
                    Toast.LENGTH_LONG,
                ).show()
            }
        }

    // A ViewModel survives configuration changes, so a share that is not yet
    // consumed is not lost on rotation.
    private val shareIntake: ShareIntakeViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Edge-to-edge before the first frame: FastconvTheme later fine-tunes
        // the icon contrast for the resolved scheme.
        enableEdgeToEdge()
        // A configuration change re-delivers the original launch intent. Only
        // the first creation may enqueue it, or a share the user already
        // removed from the queue would silently reappear after a rotation.
        if (savedInstanceState == null) {
            publishShareIntent(intent)
            // First creation of a fresh process/task: leave the launch
            // breadcrumb the crash report uses to bracket a previous exit.
            // record() is memory-only inline; disk I/O runs on the store's IO
            // scope, never on this main thread.
            com.fastconv.android.data.BreadcrumbStore.get(applicationContext).record(
                com.fastconv.android.data.BreadcrumbCategory.APP,
                "app_launched",
                "sdk=${Build.VERSION.SDK_INT}",
            )
        }
        val engine = NativeFastconvEngine(applicationContext)
        val themePreferences = ThemePreferences(applicationContext.themePreferencesDataStore)
        val appPreferences = AppPreferences(applicationContext.appPreferencesDataStore)
        setContent {
            // Immediate defaults until the first DataStore emission: the
            // window background already matches the light surface, so
            // rendering now never shows an empty black void while loading;
            // the persisted values replace the defaults in place.
            val themeSettings by themePreferences.settings.collectAsStateWithLifecycle(
                initialValue = ThemeSettings(),
            )
            val outputSettings by appPreferences.settings.collectAsStateWithLifecycle(
                initialValue = OutputSettings(),
            )
            // The shell reports whether a conversion is running; the flag is
            // only held while the toggle is on and work is actually active, so
            // an idle app never keeps the screen on.
            var conversionActive by remember { mutableStateOf(false) }
            val keepScreenOn = outputSettings.keepScreenAwake && conversionActive
            LaunchedEffect(keepScreenOn) {
                if (keepScreenOn) {
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                } else {
                    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
            }
            DisposableEffect(Unit) {
                onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            }
            // Ask for POST_NOTIFICATIONS once per install, with an explanation,
            // and only after the UI exists: the foreground service uses
            // notifications for background progress and the shade Cancel
            // control. The install-scoped preference keeps a dismissal from
            // reappearing on every rotation or activity recreation.
            var showNotificationRationale by remember {
                mutableStateOf(shouldExplainNotifications())
            }
            FastconvTheme(themeSettings = themeSettings) {
                val intake by shareIntake.intake.collectAsStateWithLifecycle()
                AdaptiveNavigationShell(
                    engine = engine,
                    sharedIntake = intake,
                    onSharedIntakeConsumed = { count -> shareIntake.consume(count) },
                    onConversionActiveChanged = { active -> conversionActive = active },
                )
                if (showNotificationRationale) {
                    AlertDialog(
                        onDismissRequest = {
                            showNotificationRationale = false
                            markNotificationRationaleShown()
                        },
                        title = { Text(stringResource(R.string.notifications_rationale_title)) },
                        text = { Text(stringResource(R.string.notifications_rationale_body)) },
                        confirmButton = {
                            TextButton(
                                onClick = {
                                    showNotificationRationale = false
                                    markNotificationRationaleShown()
                                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                                        requestNotificationPermission.launch(
                                            Manifest.permission.POST_NOTIFICATIONS,
                                        )
                                    }
                                },
                            ) {
                                Text(stringResource(R.string.notifications_rationale_allow))
                            }
                        },
                        dismissButton = {
                            TextButton(
                                onClick = {
                                    showNotificationRationale = false
                                    markNotificationRationaleShown()
                                },
                            ) {
                                Text(stringResource(R.string.notifications_rationale_not_now))
                            }
                        },
                    )
                }
            }
        }
    }

    /** Share sheet warm start: singleTop delivers the new intent here. */
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        publishShareIntent(intent)
    }

    /**
     * Whether the notification rationale must be shown: Android 13+, not
     * granted yet, and not already asked on this install.
     */
    private fun shouldExplainNotifications(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return false
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.POST_NOTIFICATIONS,
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) return false
        return !getSharedPreferences(NOTIFICATION_PREFS, MODE_PRIVATE)
            .getBoolean(NOTIFICATION_ASKED, false)
    }

    private fun markNotificationRationaleShown() {
        getSharedPreferences(NOTIFICATION_PREFS, MODE_PRIVATE)
            .edit()
            .putBoolean(NOTIFICATION_ASKED, true)
            .apply()
    }

    private fun publishShareIntent(intent: Intent?) {
        val payload = intent?.toSharePayload() ?: return
        val media = ShareIntentExtractor.extract(payload)
        // Display names come from a provider binder call: resolve them off the
        // main thread inside the ViewModel and publish when they arrive.
        val resolver = applicationContext.contentResolver
        shareIntake.publish(media) { uri -> SafDisplayNameResolver.queryDisplayName(resolver, uri) }
    }

    /**
     * Reads shared URIs with the typed API 33+ accessors through IntentCompat
     * (legacy fallback below), plus clipData for providers that only set it.
     */
    private fun Intent.toSharePayload(): SharePayload {
        val clipUris = buildList {
            val clip = clipData ?: return@buildList
            for (index in 0 until clip.itemCount) {
                clip.getItemAt(index).uri?.let { uri -> add(uri.toString()) }
            }
        }
        val streamUri = if (action == Intent.ACTION_SEND) {
            IntentCompat
                .getParcelableExtra(this, Intent.EXTRA_STREAM, Uri::class.java)
                ?.toString()
        } else {
            null
        }
        val streamUris = if (action == Intent.ACTION_SEND_MULTIPLE) {
            IntentCompat
                .getParcelableArrayListExtra(this, Intent.EXTRA_STREAM, Uri::class.java)
                ?.map { uri -> uri.toString() }
                .orEmpty()
        } else {
            emptyList()
        }
        return SharePayload(
            action = action,
            mimeType = type,
            streamUri = streamUri,
            streamUris = streamUris,
            clipUris = clipUris,
        )
    }

    private companion object {
        const val NOTIFICATION_PREFS = "fastconv_notifications"
        const val NOTIFICATION_ASKED = "rationale_shown"
    }
}

/**
 * Pending share-sheet intake. Lives in a ViewModel so rotation does not drop
 * an unconsumed share, and appends instead of replacing when a second share
 * arrives before the first was consumed.
 */
class ShareIntakeViewModel : ViewModel() {
    private val mutable = MutableStateFlow(SharedIntake())
    val intake: StateFlow<SharedIntake> = mutable.asStateFlow()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var sequence = 0L

    /** Resolves names off the main thread, then appends to any pending share. */
    fun publish(items: List<IntakeMedia>, resolveName: (String) -> String?) {
        if (items.isEmpty()) return
        scope.launch {
            val resolved = withContext(Dispatchers.IO) {
                items.map { item ->
                    item.copy(displayName = item.displayName ?: resolveName(item.uri))
                }
            }
            sequence += 1
            mutable.value = SharedIntake(sequence = sequence, items = mutable.value.items + resolved)
        }
    }

    /** Drops exactly the [count] items a consumer enqueued, keeping newer shares. */
    fun consume(count: Int) {
        val current = mutable.value
        mutable.value = current.copy(items = current.items.drop(count.coerceIn(0, current.items.size)))
    }

    override fun onCleared() {
        scope.cancel()
    }
}
