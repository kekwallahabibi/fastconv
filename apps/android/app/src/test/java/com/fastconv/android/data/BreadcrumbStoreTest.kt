package com.fastconv.android.data

import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

@OptIn(ExperimentalCoroutinesApi::class)
class BreadcrumbStoreTest {

    @get:Rule
    val temporary = TemporaryFolder()

    private fun TestScope.newStore(
        directory: File = temporary.root,
        capacity: Int = BreadcrumbStore.DEFAULT_CAPACITY,
        maxBytes: Int = BreadcrumbStore.DEFAULT_MAX_BYTES,
        clock: () -> Long = { 1_700_000_000_000L },
    ): BreadcrumbStore = BreadcrumbStore(
        directory = directory,
        capacity = capacity,
        maxBytes = maxBytes,
        clock = clock,
        scope = CoroutineScope(UnconfinedTestDispatcher(testScheduler)),
    )

    @Test
    fun `ring buffer drops the oldest entries beyond capacity`() = runTest {
        val store = newStore(capacity = 3)
        store.recordAndPersist(BreadcrumbCategory.APP, "e1", "d")
        store.recordAndPersist(BreadcrumbCategory.APP, "e2", "d")
        store.recordAndPersist(BreadcrumbCategory.APP, "e3", "d")
        store.recordAndPersist(BreadcrumbCategory.APP, "e4", "d")

        assertEquals(listOf("e2", "e3", "e4"), store.snapshot().map { it.event })
        assertEquals(3, store.count.value)
    }

    @Test
    fun `persisted log round trips through a fresh store`() = runTest {
        val directory = temporary.newFolder("crash-reports")
        val first = newStore(directory = directory)
        first.recordAndPersist(
            BreadcrumbCategory.CONVERSION,
            "conversion_completed",
            "kind=convert_image sources=1 target=png outputs=1",
        )
        first.recordAndPersist(BreadcrumbCategory.SETTINGS, "memory_preset_changed", "preset=low_ram")

        val second = newStore(directory = directory)
        second.load()

        assertEquals(first.snapshot(), second.snapshot())
        assertEquals(2, second.count.value)
        assertTrue(File(directory, BreadcrumbStore.FILE_NAME).isFile)
    }

    @Test
    fun `byte budget rotates oldest entries and caps the file`() = runTest {
        val directory = temporary.newFolder("crash-reports")
        val store = newStore(directory = directory, maxBytes = 1024)
        repeat(100) { index ->
            store.recordAndPersist(
                BreadcrumbCategory.CONVERSION,
                "conversion_completed",
                "kind=convert_image detail=${"x".repeat(200)} index=$index",
            )
        }

        val file = File(directory, BreadcrumbStore.FILE_NAME)
        assertTrue("log ${file.length()} bytes must stay within budget", file.length() <= 1024L)
        assertTrue(store.snapshot().size < 100)
        assertTrue(store.snapshot().last().detail.endsWith("index=99"))
    }

    @Test
    fun `detail sanitizing caps length and removes control characters`() = runTest {
        val store = newStore()
        store.recordAndPersist(
            BreadcrumbCategory.CONVERSION,
            "evt\nwith\ttabs",
            "line one\nline two\tend\u0001 ${"y".repeat(500)}",
        )

        val saved = store.snapshot().single()
        assertEquals("evt with tabs", saved.event)
        assertFalse(saved.detail.contains('\n'))
        assertFalse(saved.detail.contains('\t'))
        assertFalse(saved.detail.contains('\u0001'))
        assertTrue(saved.detail.length <= BreadcrumbStore.MAX_DETAIL_CHARS)

        // The persisted form is exactly one physical line per breadcrumb.
        val lines = File(temporary.root, BreadcrumbStore.FILE_NAME).readLines()
        assertEquals(1, lines.size)
    }

    @Test
    fun `line codec round trips escapes`() {
        val original = Breadcrumb(
            timestampEpochMs = 42L,
            category = BreadcrumbCategory.CONVERSION,
            event = "plain_event",
            detail = "literal \\t and \\\\ separators",
        )

        assertEquals(original, BreadcrumbText.decodeLine(BreadcrumbText.encodeLine(original)))
    }

    @Test
    fun `malformed persisted lines are skipped on load`() = runTest {
        val directory = temporary.newFolder("crash-reports")
        File(directory, BreadcrumbStore.FILE_NAME).writeText(
            listOf(
                "not a breadcrumb",
                "",
                "1700000000000\tAPP\tapp_launched\tsdk=35",
                "bogus\tAPP\tx\ty",
                "1700000000001\tNOPE\tx\ty",
                "1700000000002\tSETTINGS\tmemory_preset_changed\tpreset=auto",
            ).joinToString("\n") + "\n",
        )

        val store = newStore(directory = directory)
        store.load()

        assertEquals(
            listOf("app_launched", "memory_preset_changed"),
            store.snapshot().map { it.event },
        )
    }

    @Test
    fun `oversized corrupt log is read only up to the byte budget`() = runTest {
        val directory = temporary.newFolder("crash-reports")
        // One newline-free line far beyond the budget: a naive readLine would
        // materialize the whole file before the caps apply.
        File(directory, BreadcrumbStore.FILE_NAME).writeText("x".repeat(4 * 1024 * 1024))

        val store = newStore(directory = directory, maxBytes = 1024)
        store.load()

        // The truncated line is not a valid breadcrumb; nothing was recovered
        // and the store stays usable within its budget.
        assertEquals(0, store.snapshot().size)
        store.recordAndPersist(BreadcrumbCategory.APP, "app_launched", "sdk=35")
        assertEquals(1, store.snapshot().size)
        assertTrue(File(directory, BreadcrumbStore.FILE_NAME).length() <= 1024L)
    }

    @Test
    fun `async record persists through the injected scope`() = runTest {
        val directory = temporary.newFolder("crash-reports")
        val store = newStore(directory = directory)

        store.record(BreadcrumbCategory.APP, "app_launched", "sdk=35")
        testScheduler.runCurrent()

        val lines = File(directory, BreadcrumbStore.FILE_NAME).readLines()
        assertEquals(1, lines.size)
        assertEquals("app_launched", BreadcrumbText.decodeLine(lines.single())?.event)
        assertEquals(0L, store.persistFailureCount)
    }
}
