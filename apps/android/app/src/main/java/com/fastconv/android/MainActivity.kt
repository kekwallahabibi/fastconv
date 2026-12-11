package com.fastconv.android

import android.Manifest
import android.content.ContentResolver
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.core.content.IntentCompat
import androidx.lifecycle.ViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fastconv.android.data.AppPreferences
import com.fastconv.android.data.ThemePreferences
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

    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    // A ViewModel survives configuration changes, so a share that is not yet
    // consumed is not lost on rotation.
    private val shareIntake: ShareIntakeViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestNotificationPermissionIfNeeded()
        // A configuration change re-delivers the original launch intent. Only
        // the first creation may enqueue it, or a share the user already
        // removed from the queue would silently reappear after a rotation.
        if (savedInstanceState == null) {
            publishShareIntent(intent)
        }
        val engine = NativeFastconvEngine(applicationContext)
        // Edge-to-edge (including the system bar icon contrast) is applied by
        // FastconvTheme once the resolved light/dark scheme is known.
        val themePreferences = ThemePreferences(applicationContext.themePreferencesDataStore)
        val appPreferences = AppPreferences(applicationContext.appPreferencesDataStore)
        setContent {
            // Unloaded is a distinct state: rendering with defaults first would
            // flash the wrong theme (and system bar contrast) when the saved
            // settings differ from the system state.
            val themeSettings by themePreferences.settings.collectAsStateWithLifecycle(
                initialValue = null,
            )
            val outputSettings by appPreferences.settings.collectAsStateWithLifecycle(
                initialValue = null,
            )
            // The shell reports whether a conversion is running; the flag is
            // only held while the toggle is on and work is actually active, so
            // an idle app never keeps the screen on.
            var conversionActive by remember { mutableStateOf(false) }
            val keepScreenOn = outputSettings?.keepScreenAwake == true && conversionActive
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
            themeSettings?.let { settings ->
                FastconvTheme(themeSettings = settings) {
                    val intake by shareIntake.intake.collectAsStateWithLifecycle()
                    AdaptiveNavigationShell(
                        engine = engine,
                        sharedIntake = intake,
                        onSharedIntakeConsumed = { count -> shareIntake.consume(count) },
                        onConversionActiveChanged = { active -> conversionActive = active },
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

    /** The foreground conversion notification needs POST_NOTIFICATIONS on Android 13+. */
    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.POST_NOTIFICATIONS,
        ) == PackageManager.PERMISSION_GRANTED
        if (!granted) {
            requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    private fun publishShareIntent(intent: Intent?) {
        val payload = intent?.toSharePayload() ?: return
        val media = ShareIntentExtractor.extract(payload)
        // Display names come from a provider binder call: resolve them off the
        // main thread inside the ViewModel and publish when they arrive.
        val resolver = applicationContext.contentResolver
        shareIntake.publish(media) { uri -> queryDisplayName(resolver, uri) }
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

    private fun queryDisplayName(resolver: ContentResolver, uri: String): String? = try {
        resolver
            .query(Uri.parse(uri), arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
    } catch (_: SecurityException) {
        null
    } catch (_: IllegalArgumentException) {
        null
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
