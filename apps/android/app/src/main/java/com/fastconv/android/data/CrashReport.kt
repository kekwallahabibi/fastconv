package com.fastconv.android.data

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * Previous-process exit classification, mirroring
 * `android.app.ApplicationExitInfo` reason codes (API 30+). The raw codes are
 * duplicated here so the mapping is pure JVM logic with fakes in unit tests;
 * the Android reader below translates the platform constants into them.
 */
enum class ExitKind(val reasonCode: Int, val abnormal: Boolean) {
    UNKNOWN(0, abnormal = false),
    EXIT_SELF(1, abnormal = false),
    SIGNALED(2, abnormal = true),
    LOW_MEMORY(3, abnormal = true),
    CRASH(4, abnormal = true),
    CRASH_NATIVE(5, abnormal = true),
    ANR(6, abnormal = true),
    INITIALIZATION_FAILURE(7, abnormal = true),
    PERMISSION_CHANGE(8, abnormal = false),
    EXCESSIVE_RESOURCE_USAGE(9, abnormal = false),
    USER_REQUESTED(10, abnormal = false),
    USER_STOPPED(11, abnormal = false),
    DEPENDENCY_DIED(12, abnormal = false),
    OTHER(13, abnormal = false),
    FREEZER(14, abnormal = false),
    PACKAGE_STATE_CHANGE(15, abnormal = false),
    PACKAGE_UPDATED(16, abnormal = false),
    ;

    companion object {
        fun fromReasonCode(reasonCode: Int): ExitKind =
            entries.firstOrNull { it.reasonCode == reasonCode } ?: OTHER
    }
}

/**
 * The last recorded exit of this app's previous process. Pure data built by
 * [LastExitMapper]; the Android framework object never leaks into the report
 * formatter or the banner logic, so both stay JVM-testable with fakes.
 */
data class LastExitInfo(
    val kind: ExitKind,
    val reasonCode: Int,
    val timestampEpochMs: Long,
    val pid: Int,
    val importance: Int,
    /** Signal/status reported by the platform, when it supplied one. */
    val status: Int? = null,
    val description: String? = null,
) {
    val isAbnormal: Boolean get() = kind.abnormal

    /** Stable identity of one exit, used to show the banner once per exit. */
    fun bannerKey(): String = "$reasonCode:$timestampEpochMs:$pid"
}

/** Maps raw platform exit fields onto [LastExitInfo]. Pure and JVM-testable. */
object LastExitMapper {

    fun map(
        reasonCode: Int,
        timestampEpochMs: Long,
        pid: Int,
        importance: Int,
        status: Int? = null,
        description: String? = null,
    ): LastExitInfo = LastExitInfo(
        kind = ExitKind.fromReasonCode(reasonCode),
        reasonCode = reasonCode,
        timestampEpochMs = timestampEpochMs,
        pid = pid,
        importance = importance,
        status = status,
        description = description
            ?.let { BreadcrumbText.sanitize(it, BreadcrumbStore.MAX_DETAIL_CHARS) }
            ?.takeIf { it.isNotBlank() },
    )
}

/**
 * Whether the previous-exit banner should be visible: the last exit was
 * abnormal and this exact exit has not been acknowledged yet. Pure so the
 * show-once rule is unit-testable with fakes.
 */
fun shouldShowExitBanner(info: LastExitInfo?, seenBannerKey: String?): Boolean =
    info != null &&
        info.isAbnormal &&
        info.timestampEpochMs > 0L &&
        seenBannerKey != info.bannerKey()

/** Device and build facts included in an exported report. No identifiers. */
data class DeviceBuildInfo(
    val manufacturer: String,
    val model: String,
    val androidRelease: String,
    val sdkInt: Int,
    val appVersionName: String,
    val appVersionCode: Long,
    val supportedAbis: List<String>,
) {
    companion object {
        fun unknown(): DeviceBuildInfo = DeviceBuildInfo(
            manufacturer = "unknown",
            model = "unknown",
            androidRelease = "unknown",
            sdkInt = 0,
            appVersionName = "unknown",
            appVersionCode = 0L,
            supportedAbis = emptyList(),
        )
    }
}

/**
 * Reads the device/build facts for [CrashReportFormatter]. Called from the
 * settings ViewModel on an IO dispatcher: resolving the package version is a
 * binder call and must not happen on the main thread.
 */
fun androidDeviceInfo(context: Context): DeviceBuildInfo {
    val packageInfo = try {
        context.packageManager.getPackageInfo(context.packageName, 0)
    } catch (_: PackageManager.NameNotFoundException) {
        null
    }
    return DeviceBuildInfo(
        manufacturer = Build.MANUFACTURER.orEmpty().ifBlank { "unknown" },
        model = Build.MODEL.orEmpty().ifBlank { "unknown" },
        androidRelease = Build.VERSION.RELEASE.orEmpty().ifBlank { "unknown" },
        sdkInt = Build.VERSION.SDK_INT,
        appVersionName = packageInfo?.versionName ?: "unknown",
        // longVersionCode is API 28+; minSdk is 26, so fall back to the int code.
        appVersionCode = when {
            packageInfo == null -> 0L
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.P -> packageInfo.longVersionCode
            else -> packageInfo.versionCode.toLong()
        },
        supportedAbis = Build.SUPPORTED_ABIS?.toList().orEmpty(),
    )
}

/**
 * Source of the previous process exit. Blocking by contract: implementations
 * do binder IPC, so callers must invoke it off the main thread.
 */
fun interface HistoricalExitSource {
    fun readLastExit(): LastExitInfo?
}

/**
 * Reads [ActivityManager.getHistoricalProcessExitReasons] for this package.
 * Returns null below API 30 (the API does not exist) and when the platform
 * recorded no previous exit; the formatter and banner state that honestly
 * instead of inventing a clean exit.
 */
class AndroidHistoricalExitReader(context: Context) : HistoricalExitSource {

    private val appContext = context.applicationContext

    override fun readLastExit(): LastExitInfo? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        val manager = appContext.getSystemService(ActivityManager::class.java) ?: return null
        val exits = try {
            manager.getHistoricalProcessExitReasons(appContext.packageName, 0, 1)
        } catch (_: Exception) {
            // A binder failure means "unknown", reported as no recorded exit
            // rather than a fabricated reason.
            return null
        }
        val latest = exits.firstOrNull() ?: return null
        return LastExitMapper.map(
            reasonCode = latest.reason,
            timestampEpochMs = latest.timestamp,
            pid = latest.pid,
            importance = latest.importance,
            status = latest.status,
            description = latest.description,
        )
    }
}

/** Remembers which previous exit the banner was already acknowledged for. */
class PreviousExitBannerGate(context: Context) {

    private val preferences = context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun seenKey(): String? = preferences.getString(KEY, null)

    fun markSeen(info: LastExitInfo) {
        preferences.edit().putString(KEY, info.bannerKey()).apply()
    }

    private companion object {
        const val PREFS = "fastconv_crash_banner"
        const val KEY = "seen_banner_key"
    }
}

/**
 * Formats the plain-text crash report: breadcrumbs, last-exit facts and
 * device/build info. Deliberately contains no file contents and no paths
 * beyond the bounded breadcrumb summaries the user already triggered.
 *
 * Pure JVM logic (fake inputs in tests); every field is re-sanitized here so
 * a hand-built [Breadcrumb] cannot inject lines into the report either.
 */
object CrashReportFormatter {

    private val timestampFormat: DateTimeFormatter =
        DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.ROOT)
            .withZone(ZoneOffset.UTC)

    /** Honest limits, stated in every export (and mirrored in the UI). */
    val LIMITS: List<String> = listOf(
        "Full logcat is not readable by the app on modern Android (no READ_LOGS permission).",
        "Native tombstones are not readable by the app; the system handles native crashes itself.",
        "No native signal handler is installed: the exit reason above plus these breadcrumbs are the evidence available.",
        "This report contains no file contents; breadcrumbs hold operation summaries only.",
    )

    fun formatTimestamp(epochMs: Long): String =
        timestampFormat.format(Instant.ofEpochMilli(epochMs))

    fun format(
        breadcrumbs: List<Breadcrumb>,
        lastExit: LastExitInfo?,
        device: DeviceBuildInfo,
        generatedAtEpochMs: Long,
        persistFailureCount: Long = 0L,
    ): String {
        val capped = breadcrumbs.takeLast(BreadcrumbStore.DEFAULT_CAPACITY)
        return buildString {
            appendLine("fastconv crash report")
            appendLine("generated: ${formatTimestamp(generatedAtEpochMs)} ($generatedAtEpochMs)")
            appendLine()
            appendLine("Device & build")
            appendLine("device: ${sanitize(device.manufacturer)} ${sanitize(device.model)}")
            appendLine("android: ${sanitize(device.androidRelease)} (SDK ${device.sdkInt})")
            appendLine("app: ${sanitize(device.appVersionName)} (versionCode ${device.appVersionCode})")
            appendLine(
                "abis: " + (
                    device.supportedAbis
                        .map { sanitize(it) }
                        .takeIf { it.isNotEmpty() }
                        ?.joinToString(", ")
                        ?: "unknown"
                    ),
            )
            appendLine()
            appendLine("Last process exit")
            if (lastExit == null) {
                appendLine("none recorded (no previous exit kept by the platform, or API < 30)")
            } else {
                appendLine("reason: ${lastExit.kind.name} (${lastExit.reasonCode})")
                appendLine("timestamp: ${formatTimestamp(lastExit.timestampEpochMs)} (${lastExit.timestampEpochMs})")
                appendLine("pid: ${lastExit.pid}")
                appendLine("importance: ${lastExit.importance}")
                lastExit.status?.let { appendLine("status: $it") }
                lastExit.description?.let { appendLine("description: ${sanitize(it)}") }
                appendLine("abnormal: ${lastExit.isAbnormal}")
            }
            if (persistFailureCount > 0L) {
                appendLine()
                appendLine("breadcrumb writes failed: $persistFailureCount")
            }
            appendLine()
            appendLine("Breadcrumb log (${capped.size} entries, oldest first)")
            if (capped.isEmpty()) {
                appendLine("(no operations recorded yet)")
            } else {
                for (breadcrumb in capped) {
                    appendLine(
                        "[${formatTimestamp(breadcrumb.timestampEpochMs)}] " +
                            "${breadcrumb.category.name} " +
                            "${sanitize(breadcrumb.event)} - ${sanitize(breadcrumb.detail)}",
                    )
                }
            }
            appendLine()
            appendLine("Limits")
            for (limit in LIMITS) appendLine("- $limit")
        }
    }

    private fun sanitize(value: String): String =
        BreadcrumbText.sanitize(value, BreadcrumbStore.MAX_DETAIL_CHARS)
}
