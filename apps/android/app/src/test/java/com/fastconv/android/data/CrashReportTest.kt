package com.fastconv.android.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CrashReportTest {

    private val device = DeviceBuildInfo(
        manufacturer = "ACME",
        model = "Pixel-ish",
        androidRelease = "15",
        sdkInt = 35,
        appVersionName = "0.1.0",
        appVersionCode = 7L,
        supportedAbis = listOf("arm64-v8a", "x86_64"),
    )

    private fun exit(
        kind: ExitKind,
        timestamp: Long = 1_700_000_000_000L,
        pid: Int = 4242,
    ): LastExitInfo = LastExitMapper.map(
        reasonCode = kind.reasonCode,
        timestampEpochMs = timestamp,
        pid = pid,
        importance = 100,
        status = -11,
        description = "signal 11",
    )

    @Test
    fun `every platform reason code maps to its kind`() {
        for (kind in ExitKind.entries) {
            assertEquals(kind, ExitKind.fromReasonCode(kind.reasonCode))
        }
        assertEquals(ExitKind.OTHER, ExitKind.fromReasonCode(99))
        assertFalse(ExitKind.fromReasonCode(99).abnormal)
    }

    @Test
    fun `crash and signal exits are abnormal, orderly exits are not`() {
        assertTrue(exit(ExitKind.CRASH_NATIVE).isAbnormal)
        assertTrue(exit(ExitKind.CRASH).isAbnormal)
        assertTrue(exit(ExitKind.SIGNALED).isAbnormal)
        assertTrue(exit(ExitKind.ANR).isAbnormal)
        assertTrue(exit(ExitKind.LOW_MEMORY).isAbnormal)
        assertFalse(exit(ExitKind.EXIT_SELF).isAbnormal)
        assertFalse(exit(ExitKind.USER_STOPPED).isAbnormal)
        assertFalse(exit(ExitKind.USER_REQUESTED).isAbnormal)
        assertFalse(exit(ExitKind.PACKAGE_UPDATED).isAbnormal)
    }

    @Test
    fun `mapper sanitizes the platform description`() {
        val info = LastExitMapper.map(
            reasonCode = ExitKind.CRASH.reasonCode,
            timestampEpochMs = 1L,
            pid = 1,
            importance = 100,
            description = "first\nsecond\tthird",
        )

        assertEquals("first second third", info.description)
    }

    @Test
    fun `banner shows once per abnormal exit`() {
        val crash = exit(ExitKind.CRASH_NATIVE)

        assertTrue(shouldShowExitBanner(crash, seenBannerKey = null))
        assertTrue(shouldShowExitBanner(crash, seenBannerKey = "0:0:0"))
        assertFalse(shouldShowExitBanner(crash, seenBannerKey = crash.bannerKey()))
        assertFalse(shouldShowExitBanner(exit(ExitKind.EXIT_SELF), seenBannerKey = null))
        assertFalse(shouldShowExitBanner(null, seenBannerKey = null))
        assertFalse(
            shouldShowExitBanner(
                exit(ExitKind.CRASH_NATIVE, timestamp = 0L),
                seenBannerKey = null,
            ),
        )
    }

    @Test
    fun `formatter includes device exit breadcrumbs and honest limits`() {
        val report = CrashReportFormatter.format(
            breadcrumbs = listOf(
                Breadcrumb(
                    timestampEpochMs = 1_700_000_000_000L,
                    category = BreadcrumbCategory.APP,
                    event = "app_launched",
                    detail = "sdk=35",
                ),
                Breadcrumb(
                    timestampEpochMs = 1_700_000_060_000L,
                    category = BreadcrumbCategory.CONVERSION,
                    event = "conversion_completed",
                    detail = "kind=convert_image sources=1 target=png outputs=1",
                ),
            ),
            lastExit = exit(ExitKind.CRASH_NATIVE),
            device = device,
            generatedAtEpochMs = 1_700_000_120_000L,
            persistFailureCount = 2L,
        )
        val lines = report.lines()

        assertTrue(lines.contains("fastconv crash report"))
        assertTrue(lines.contains("generated: 2023-11-14T22:15:20Z (1700000120000)"))
        assertTrue(lines.contains("device: ACME Pixel-ish"))
        assertTrue(lines.contains("android: 15 (SDK 35)"))
        assertTrue(lines.contains("app: 0.1.0 (versionCode 7)"))
        assertTrue(lines.contains("abis: arm64-v8a, x86_64"))
        assertTrue(lines.contains("reason: CRASH_NATIVE (5)"))
        assertTrue(lines.contains("timestamp: 2023-11-14T22:13:20Z (1700000000000)"))
        assertTrue(lines.contains("pid: 4242"))
        assertTrue(lines.contains("importance: 100"))
        assertTrue(lines.contains("status: -11"))
        assertTrue(lines.contains("description: signal 11"))
        assertTrue(lines.contains("abnormal: true"))
        assertTrue(lines.contains("breadcrumb writes failed: 2"))
        assertTrue(lines.contains("Breadcrumb log (2 entries, oldest first)"))
        assertTrue(
            lines.any {
                it.contains("APP app_launched - sdk=35") && it.startsWith("[2023-11-14T22:13:20Z]")
            },
        )
        assertTrue(
            lines.any {
                it.contains("CONVERSION conversion_completed - kind=convert_image")
            },
        )
        // Order: the earlier breadcrumb prints first.
        val launched = lines.indexOfFirst { it.contains("app_launched") }
        val converted = lines.indexOfFirst { it.contains("conversion_completed") }
        assertTrue(launched in 0 until converted)
        assertTrue(lines.any { it.contains("logcat") && it.contains("READ_LOGS") })
        assertTrue(lines.any { it.contains("tombstones") })
        assertTrue(lines.any { it.contains("No native signal handler") })
    }

    @Test
    fun `formatter states missing exit and empty log honestly`() {
        val report = CrashReportFormatter.format(
            breadcrumbs = emptyList(),
            lastExit = null,
            device = DeviceBuildInfo.unknown(),
            generatedAtEpochMs = 0L,
        )
        val lines = report.lines()

        assertEquals("1970-01-01T00:00:00Z", CrashReportFormatter.formatTimestamp(0L))
        assertTrue(lines.contains("generated: 1970-01-01T00:00:00Z (0)"))
        assertTrue(lines.any { it.startsWith("none recorded") })
        assertTrue(lines.contains("Breadcrumb log (0 entries, oldest first)"))
        assertTrue(lines.contains("(no operations recorded yet)"))
        assertFalse(lines.contains("breadcrumb writes failed: 0") || lines.any { it.contains("writes failed") })
    }

    @Test
    fun `formatter neutralizes breadcrumb line injection`() {
        val report = CrashReportFormatter.format(
            breadcrumbs = listOf(
                Breadcrumb(
                    timestampEpochMs = 1_700_000_000_000L,
                    category = BreadcrumbCategory.CONVERSION,
                    event = "conversion_failed",
                    detail = "error=Io: tried\ninjected: line",
                ),
            ),
            lastExit = null,
            device = device,
            generatedAtEpochMs = 1_700_000_000_000L,
        )

        assertFalse(report.lines().contains("injected: line") || report.lines().any { it == "injected: line" })
        assertTrue(report.lines().any { it.contains("error=Io: tried injected: line") })
    }

    @Test
    fun `formatter caps breadcrumbs defensively`() {
        val many = (0 until 250).map { index ->
            Breadcrumb(
                timestampEpochMs = 1_700_000_000_000L + index,
                category = BreadcrumbCategory.APP,
                event = "event_$index",
                detail = "d",
            )
        }

        val report = CrashReportFormatter.format(
            breadcrumbs = many,
            lastExit = null,
            device = device,
            generatedAtEpochMs = 1_700_000_000_000L,
        )

        assertTrue(report.lines().contains("Breadcrumb log (200 entries, oldest first)"))
        assertTrue(report.contains("event_50"))
        assertFalse(report.contains("event_49 "))
        assertFalse(report.contains("event_0 "))
    }
}
