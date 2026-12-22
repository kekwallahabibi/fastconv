package com.fastconv.android.ui.benchmark

import android.content.Context
import android.os.Build
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.fastconv.android.BuildConfig
import com.fastconv.android.FastconvEngine
import com.fastconv.android.R
import java.io.File
import java.io.IOException
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiMediaEndpoint

/** What the benchmark initializer does after restoring a persisted ffmpeg path. */
enum class InitDiscovery {
    /** Install the saved path and discover it without exec-probing (restored, R-ANDROID-06). */
    PROBE_RESTORED,

    /** No path anywhere yet: run the documented search immediately. */
    LOOKUP_BLANK,

    /** The user already selected a path: its lookup owns discovery and must not be superseded. */
    SKIP_USER_SELECTION,
}

/**
 * Decides the initializer's discovery step after the (IO) preference read:
 * a selection made meanwhile keeps its explicit provenance and its lookup
 * instead of being discarded by the older initializer generation.
 */
fun initDiscoveryDecision(restoredPath: String?, currentInput: String): InitDiscovery = when {
    currentInput.isNotBlank() -> InitDiscovery.SKIP_USER_SELECTION
    restoredPath != null -> InitDiscovery.PROBE_RESTORED
    else -> InitDiscovery.LOOKUP_BLANK
}

/** What the run is doing right now; the screen renders it localized. */
sealed interface BenchmarkPhase {
    data object Idle : BenchmarkPhase
    data object PreparingFixtures : BenchmarkPhase
    data class RunningEngine(
        val engine: EngineKind,
        val completedRuns: Int,
        val totalRuns: Int,
        /** Sub-run progress reported by the native observer, 0..1. */
        val nativeFraction: Float? = null,
    ) : BenchmarkPhase

    data object Validating : BenchmarkPhase

    /** One-click suite: [completedRows] rows finished before [rowId]. */
    data class RunningSuite(val rowId: String, val completedRows: Int, val totalRows: Int) : BenchmarkPhase

    data object Finished : BenchmarkPhase
}

/** Failure that changes what the screen shows: the ffmpeg card or a message. */
sealed interface BenchmarkError {
    data object FfmpegMissing : BenchmarkError
    data class Failure(val message: String) : BenchmarkError
}

/** Why the Run button is disabled; the screen maps each case to a string. */
sealed interface RunBlocker {
    data object NoPreset : RunBlocker

    /** ffmpeg is missing or rejected; [state] is the candidate verdict to explain (null before the first lookup). */
    data class FfmpegUnavailable(val state: FfmpegSetupState?) : RunBlocker

    /** fastconv-only still needs ffmpeg to generate the video fixture. */
    data object VideoFixtureNeedsFfmpeg : RunBlocker
}

/** One immutable snapshot for the whole benchmark workspace. */
data class BenchmarkUiState(
    val fixture: FixtureKind = FixtureKind.IMAGE,
    val presets: List<BenchmarkPreset> = BenchmarkPresets.forFixture(FixtureKind.IMAGE),
    val preset: BenchmarkPreset? = BenchmarkPresets.forFixture(FixtureKind.IMAGE).firstOrNull(),
    val mode: BenchmarkMode = BenchmarkMode.COMPARISON,
    val warmupRuns: Int = 1,
    val repeats: Int = 3,
    val ffmpegPathInput: String = "",
    val ffmpegLookup: FfmpegLookup? = null,
    /** Path field value the current [ffmpegLookup] was computed for. */
    val ffmpegLookupInput: String? = null,
    val phase: BenchmarkPhase = BenchmarkPhase.Idle,
    val running: Boolean = false,
    val cancelling: Boolean = false,
    val fastconv: EngineRun? = null,
    val ffmpeg: EngineRun? = null,
    val checks: List<ValidationCheck> = emptyList(),
    val speedup: Double? = null,
    val report: String? = null,
    val reportPath: String? = null,
    val error: BenchmarkError? = null,
    /** One-click suite state; [running] is the shared lock against single runs. */
    val suiteSource: SuiteSource = SuiteSource.FASTCONV_ONLY,
    /** True once the user picked a suite source explicitly; discovery defaults stop overriding it. */
    val suiteSourceLocked: Boolean = false,
    val suiteRunning: Boolean = false,
    val suiteCurrentRowId: String? = null,
    val suiteCompletedRows: Int = 0,
    val suiteResults: List<SuiteRowResult> = emptyList(),
    val suiteReportText: String? = null,
    val suiteReportJson: String? = null,
    val suiteReportPath: String? = null,
    val suiteJsonPath: String? = null,
) {
    val ffmpegTool: FfmpegTool? get() = ffmpegLookup?.tool

    /**
     * The accepted executable that can govern a run: the lookup must still
     * describe the path currently in the field. After the field changes (a
     * newer selection or a pending Re-check) the old accepted fallback is
     * stale and a run re-discovers instead of ignoring the new path.
     */
    val acceptedFfmpegTool: FfmpegTool?
        get() = ffmpegTool?.takeIf {
            // A deferred candidate (e.g. the saved first-choice path not probed
            // yet) may outrank this fallback: let Run re-discover and probe it.
            ffmpegLookupInput == ffmpegPathInput && ffmpegLookup?.deferredStatus == null
        }

    /**
     * Why Run is disabled right now, or null when it can start. Pure (no
     * coroutines, no Android) so the gating matrix is unit-tested directly.
     */
    fun runBlockReason(): RunBlocker? {
        val selected = preset ?: return RunBlocker.NoPreset
        // A deferred candidate (gates passed, probe waits for Run) is not
        // "unavailable": the explicit run action probes it before use.
        val ffmpegReady = ffmpegTool != null || ffmpegLookup?.deferredStatus != null
        return when (mode) {
            BenchmarkMode.COMPARISON ->
                if (ffmpegReady) null else RunBlocker.FfmpegUnavailable(ffmpegLookup?.primaryStatus?.state)

            BenchmarkMode.FASTCONV_ONLY ->
                if (selected.fixture == FixtureKind.VIDEO && !ffmpegReady) {
                    RunBlocker.VideoFixtureNeedsFfmpeg
                } else {
                    null
                }
        }
    }

    val canRun: Boolean get() = !running && runBlockReason() == null
}

/**
 * Benchmark workspace state holder (Axis A: ViewModel-centric).
 *
 * Owns every decision - fixture/preset selection, tool lookup, the run,
 * validation and report assembly - while the composables only render [state]
 * and forward taps. The runner executes the interleaved order from
 * [BenchmarkRunOrder], so both engines see the same thermal/load conditions.
 */
class BenchmarkViewModel(
    private val context: Context,
    private val engine: FastconvEngine,
) : ViewModel() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    // Benchmark runs join the same breadcrumb log as conversions so a crash
    // during a benchmark run is diagnosable from the exported report too.
    private val breadcrumbs = com.fastconv.android.data.BreadcrumbStore.get(context.applicationContext)
    private val cancelRequested = AtomicBoolean(false)
    /** Monotonic ffmpeg-discovery request id; stale completions are discarded. */
    private val discoveryGeneration = AtomicLong(0)
    private var runJob: Job? = null

    private val mutableState = MutableStateFlow(BenchmarkUiState())
    val state: StateFlow<BenchmarkUiState> = mutableState.asStateFlow()

    init {
        // Restore a previously picked ffmpeg binary before discovery, so a
        // SAF pick survives process death and stays the first candidate.
        scope.launch {
            val launchGeneration = discoveryGeneration.get()
            val restored = withContext(Dispatchers.IO) { restoredPickedFfmpegPath() }
            // A run OR another discovery started while the preference read was
            // in flight owns the lookup and the field: never publish over it.
            if (mutableState.value.running) return@launch
            if (discoveryGeneration.get() != launchGeneration) return@launch
            val restoredPath = restored?.takeIf { it.isNotBlank() }
            val currentInput = mutableState.value.ffmpegPathInput
            when (initDiscoveryDecision(restoredPath, currentInput)) {
                InitDiscovery.PROBE_RESTORED -> {
                    val path = restoredPath ?: return@launch
                    mutableState.update { it.copy(ffmpegPathInput = path) }
                    // A restored picker path was not chosen in this session: do
                    // not exec it until the user acts (R-ANDROID-06).
                    refreshFfmpeg(restoredUserPath = true)
                }
                // Nothing else could own discovery: run the documented search.
                InitDiscovery.LOOKUP_BLANK -> refreshFfmpeg()
                // A selection started meanwhile: its lookup must not be
                // superseded (and discarded) by this initializer.
                InitDiscovery.SKIP_USER_SELECTION -> Unit
            }
        }
    }

    private fun restoredPickedFfmpegPath(): String? = try {
        context.getSharedPreferences(PICKED_FFMPEG_PREFS, Context.MODE_PRIVATE)
            .getString(PICKED_FFMPEG_KEY, null)
    } catch (failure: RuntimeException) {
        null
    }

    private fun persistPickedFfmpegPath(path: String) {
        try {
            // apply() updates the in-memory prefs synchronously and queues the
            // disk write in call order; independent IO launches could persist
            // an older pick after a newer one.
            context.getSharedPreferences(PICKED_FFMPEG_PREFS, Context.MODE_PRIVATE)
                .edit().putString(PICKED_FFMPEG_KEY, path).apply()
        } catch (failure: RuntimeException) {
            // Persistence is a convenience: the in-memory pick still
            // drives this session's discovery and runs.
        }
    }

    fun selectFixture(kind: FixtureKind) {
        if (mutableState.value.running) return
        val presets = BenchmarkPresets.forFixture(kind)
        mutableState.update {
            it.copy(
                fixture = kind,
                presets = presets,
                preset = presets.firstOrNull(),
                fastconv = null,
                ffmpeg = null,
                checks = emptyList(),
                speedup = null,
                report = null,
                reportPath = null,
                error = null,
            )
        }
    }

    fun selectPreset(id: String) {
        if (mutableState.value.running) return
        val preset = BenchmarkPresets.byId(id) ?: return
        mutableState.update {
            it.copy(
                preset = preset,
                fastconv = null,
                ffmpeg = null,
                checks = emptyList(),
                speedup = null,
                report = null,
                reportPath = null,
                error = null,
            )
        }
    }

    fun setFfmpegPathInput(value: String) {
        if (mutableState.value.running) return
        mutableState.update { it.copy(ffmpegPathInput = value) }
    }

    /** A path picked from the system file picker: persist it, store it, then re-run detection. */
    fun setFfmpegPathFromPicker(path: String) {
        if (mutableState.value.running) return
        persistPickedFfmpegPath(path)
        mutableState.update { it.copy(ffmpegPathInput = path) }
        refreshFfmpeg()
    }

    /**
     * Explicit one-click suite source choice. Locks the selector against
     * discovery defaults and clears stale suite results, whose source
     * labels would otherwise describe a run that used another contender set.
     */
    fun selectSuiteSource(source: SuiteSource) {
        if (mutableState.value.running) return
        mutableState.update {
            it.copy(
                suiteSource = source,
                suiteSourceLocked = true,
                suiteResults = emptyList(),
                suiteReportText = null,
                suiteReportJson = null,
                suiteReportPath = null,
                suiteJsonPath = null,
                suiteCompletedRows = 0,
            )
        }
    }

    fun selectMode(mode: BenchmarkMode) {
        if (mutableState.value.running || mutableState.value.mode == mode) return
        // A new mode invalidates the previous run's rows: fastconv-only would
        // otherwise keep showing an ffmpeg row and a speedup it claims to skip.
        mutableState.update {
            it.copy(
                mode = mode,
                fastconv = null,
                ffmpeg = null,
                checks = emptyList(),
                speedup = null,
                report = null,
                reportPath = null,
                error = null,
            )
        }
    }

    fun adjustWarmup(delta: Int) {
        if (mutableState.value.running) return
        mutableState.update {
            it.copy(warmupRuns = (it.warmupRuns + delta).coerceIn(MIN_WARMUP, MAX_WARMUP))
        }
    }

    fun adjustRepeats(delta: Int) {
        if (mutableState.value.running) return
        mutableState.update {
            it.copy(repeats = (it.repeats + delta).coerceIn(MIN_REPEATS, MAX_REPEATS))
        }
    }

    /**
     * Re-runs the documented ffmpeg search with the currently typed path.
     * [restoredUserPath] marks a path restored from persistence rather than
     * typed/picked in this session, so it is not exec-probed before the user acts.
     */
    fun refreshFfmpeg(restoredUserPath: Boolean = false) {
        val userPath = mutableState.value.ffmpegPathInput
        // Only the newest lookup may publish: an older, slower discovery must
        // never overwrite the state of a newer path (it could flip the source
        // back to fastconv-only while the field holds a valid newer binary).
        val generation = discoveryGeneration.incrementAndGet()
        scope.launch {
            val lookup = withContext(Dispatchers.IO) {
                FfmpegLocator(context).locate(userPath, restoredUserPath = restoredUserPath)
            }
            mutableState.update { current ->
                if (generation != discoveryGeneration.get()) {
                    return@update current
                }
                // Default Both when a binary is found (and fastconv-only when
                // none is) only until the user chooses a source explicitly.
                // A running suite keeps the source it started with, and a
                // discovery-driven source change invalidates the previous
                // suite exports whose labels would describe another set.
                val source = when {
                    current.running -> current.suiteSource
                    current.suiteSourceLocked -> current.suiteSource
                    else -> defaultSuiteSource(lookup.tool != null)
                }
                val sourceChanged = source != current.suiteSource
                current.copy(
                    ffmpegLookup = lookup,
                    ffmpegLookupInput = userPath,
                    suiteSource = source,
                    suiteResults = if (sourceChanged) emptyList() else current.suiteResults,
                    suiteCompletedRows = if (sourceChanged) 0 else current.suiteCompletedRows,
                    suiteReportText = if (sourceChanged) null else current.suiteReportText,
                    suiteReportJson = if (sourceChanged) null else current.suiteReportJson,
                    suiteReportPath = if (sourceChanged) null else current.suiteReportPath,
                    suiteJsonPath = if (sourceChanged) null else current.suiteJsonPath,
                )
            }
        }
    }

    fun run() {
        if (mutableState.value.running) return
        val preset = mutableState.value.preset ?: return
        cancelRequested.set(false)
        runJob = scope.launch {
            mutableState.update {
                it.copy(
                    running = true,
                    cancelling = false,
                    fastconv = null,
                    ffmpeg = null,
                    checks = emptyList(),
                    speedup = null,
                    report = null,
                    reportPath = null,
                    error = null,
                    phase = BenchmarkPhase.PreparingFixtures,
                )
            }
            breadcrumbs.record(
                com.fastconv.android.data.BreadcrumbCategory.BENCHMARK,
                "benchmark_started",
                "preset=${preset.id} fixture=${preset.fixture.name.lowercase(Locale.ROOT)} " +
                    "mode=${mutableState.value.mode.name.lowercase(Locale.ROOT)}",
            )
            // Invalidate pending discovery on Main BEFORE the run is dispatched:
            // a stale lookup can then never publish between the check and the run.
            discoveryGeneration.incrementAndGet()
            try {
                withContext(Dispatchers.IO) { execute(preset) }
            } catch (cancelled: CancellationException) {
                breadcrumbs.record(
                    com.fastconv.android.data.BreadcrumbCategory.BENCHMARK,
                    "benchmark_cancelled",
                    "preset=${preset.id}",
                )
                throw cancelled
            } catch (failure: Exception) {
                breadcrumbs.record(
                    com.fastconv.android.data.BreadcrumbCategory.BENCHMARK,
                    "benchmark_failed",
                    // Simple class name only: exception messages can carry
                    // cache paths that must not enter the exported report.
                    "preset=${preset.id} error=${failure::class.simpleName}",
                )
                mutableState.update {
                    it.copy(error = BenchmarkError.Failure(failure.message ?: failure.toString()))
                }
            } finally {
                if (mutableState.value.phase == BenchmarkPhase.Finished) {
                    breadcrumbs.record(
                        com.fastconv.android.data.BreadcrumbCategory.BENCHMARK,
                        "benchmark_completed",
                        "preset=${preset.id} repeats=${mutableState.value.repeats}",
                    )
                }
                mutableState.update { current ->
                    // A cancelled or failed run must not leave "preparing",
                    // "running" or "validating" on screen; a finished run keeps
                    // its report visible.
                    val phase = if (current.phase == BenchmarkPhase.Finished) {
                        current.phase
                    } else {
                        BenchmarkPhase.Idle
                    }
                    current.copy(running = false, cancelling = false, phase = phase)
                }
            }
        }
    }

    fun cancel() {
        if (!mutableState.value.running) return
        cancelRequested.set(true)
        mutableState.update { it.copy(cancelling = true) }
        runJob?.cancel()
    }

    /**
     * One-click suite: generates every fixture on device, then runs all
     * [BenchmarkSuite] rows sequentially for the selected [SuiteSource].
     * The live ffmpeg side (when selected) runs the discovered ffmpeg:
     * the bundled debug binary when this debug build staged one, otherwise
     * a user-supplied one (release builds never bundle ffmpeg and have no
     * benchmark menu). Discovery is the same as the single-preset runs, on
     * the same generated inputs. Stored desktop
     * references stay visible as their own labelled column in every mode.
     * Shares the [running] lock and the cancel flag with the single-preset
     * run, so the two can never overlap.
     */
    fun runSuite() {
        if (mutableState.value.running) return
        cancelRequested.set(false)
        runJob = scope.launch {
            mutableState.update {
                it.copy(
                    running = true,
                    suiteRunning = true,
                    cancelling = false,
                    suiteCurrentRowId = null,
                    suiteCompletedRows = 0,
                    suiteResults = emptyList(),
                    suiteReportText = null,
                    suiteReportJson = null,
                    suiteReportPath = null,
                    suiteJsonPath = null,
                    error = null,
                    phase = BenchmarkPhase.PreparingFixtures,
                )
            }
            discoveryGeneration.incrementAndGet()
            try {
                withContext(Dispatchers.IO) { executeSuite() }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                mutableState.update {
                    it.copy(error = BenchmarkError.Failure(failure.message ?: failure.toString()))
                }
            } finally {
                mutableState.update { current ->
                    val phase = if (current.phase == BenchmarkPhase.Finished) {
                        current.phase
                    } else {
                        BenchmarkPhase.Idle
                    }
                    current.copy(
                        running = false,
                        suiteRunning = false,
                        cancelling = false,
                        suiteCurrentRowId = null,
                        phase = phase,
                    )
                }
            }
        }
    }

    /** Runs the selected mode (interleaved comparison or fastconv-only), then validation and report. */
    private suspend fun execute(preset: BenchmarkPreset) {
        val snapshot = mutableState.value
        val mode = snapshot.mode
        // The executable accepted in the setup card governs this run: only a
        // path changed since that lookup (or a deferred candidate with no
        // accepted tool yet) re-runs discovery - with the explicit-run probe.
        val accepted = snapshot.acceptedFfmpegTool
        // Never exec a candidate just because Run was tapped when this preset
        // needs no ffmpeg (fastconv-only image/audio): the explicit-run probe
        // is only for a run that can actually use it.
        val needsFfmpeg = mode == BenchmarkMode.COMPARISON || preset.fixture == FixtureKind.VIDEO
        val lookup = if (accepted != null || !needsFfmpeg) {
            snapshot.ffmpegLookup ?: FfmpegLocator(context).locate(snapshot.ffmpegPathInput)
        } else {
            FfmpegLocator(context).locate(
                snapshot.ffmpegPathInput,
                probeUnverifiedSources = true,
            ).also { located ->
                mutableState.update {
                    it.copy(ffmpegLookup = located, ffmpegLookupInput = snapshot.ffmpegPathInput)
                }
            }
        }
        val discovered = lookup.tool
        if (discovered != null && !FfmpegIdentity.matches(File(discovered.path), discovered.identity)) {
            mutableState.update {
                it.copy(
                    error = BenchmarkError.Failure(
                        "ffmpeg binary changed since it was probed: ${discovered.path}; re-select it and retry",
                    ),
                    phase = BenchmarkPhase.Idle,
                )
            }
            return
        }
        val ffmpeg = discovered
        // Comparison always needs ffmpeg; fastconv-only still needs it to
        // generate the video fixture (the only ffmpeg use left in that mode).
        if (ffmpeg == null && (mode == BenchmarkMode.COMPARISON || preset.fixture == FixtureKind.VIDEO)) {
            mutableState.update { it.copy(error = BenchmarkError.FfmpegMissing, phase = BenchmarkPhase.Idle) }
            return
        }
        val runDir = createRunDirectory()
        val fixture = BenchmarkFixtures.prepare(
            kind = preset.fixture,
            dir = File(runDir, "fixture"),
            ffmpeg = ffmpeg,
        )
        ensureNotCancelled()
        val runner = BenchmarkRunner(
            engine = engine,
            ffmpeg = ffmpeg,
            budget = engine.deviceResourceBudget(),
        )
        val session = runner.runSession(
            preset = preset,
            fixture = fixture,
            outputDir = runDir,
            warmup = snapshot.warmupRuns,
            repeats = snapshot.repeats,
            onRun = { contender, completed, total ->
                mutableState.update {
                    it.copy(phase = BenchmarkPhase.RunningEngine(contender, completed, total))
                }
            },
            onNativeProgress = { completed, total ->
                val fraction = total
                    ?.takeIf { it > 0uL }
                    ?.let { (completed.toDouble() / it.toDouble()).toFloat().coerceIn(0f, 1f) }
                mutableState.update { current ->
                    val phase = current.phase
                    if (phase is BenchmarkPhase.RunningEngine && phase.engine == EngineKind.FASTCONV) {
                        current.copy(phase = phase.copy(nativeFraction = fraction))
                    } else {
                        current
                    }
                }
            },
            isCancelled = { cancelRequested.get() },
            mode = mode,
        )
        ensureNotCancelled()
        val fastconvRun = session.fastconv
        // Null only when the mode skipped ffmpeg; a failed ffmpeg is non-null with a failure.
        val ffmpegRun = session.ffmpeg
        mutableState.update {
            it.copy(fastconv = fastconvRun, ffmpeg = ffmpegRun, phase = BenchmarkPhase.Validating)
        }

        val probe = MediaProbe(lookup.ffprobe)
        val checks = BenchmarkValidator.validate(
            preset = preset,
            fixture = fixture,
            fastconv = fastconvRun,
            ffmpeg = ffmpegRun,
            probe = probe,
            decoder = OutputImageDecoder(ffmpeg, runDir),
        )
        // A failed run keeps its earlier samples: never present them as a
        // median or speedup (the failure is shown instead).
        val fastconvStats = fastconvRun.takeIf { it.failure == null }?.let { TimingStats.of(it.samplesMs) }
        val ffmpegStats = ffmpegRun?.takeIf { it.failure == null }?.let { TimingStats.of(it.samplesMs) }
        val ratio = speedup(fastconvStats, ffmpegStats)
        val ffmpegVersion = lookup.validStatus?.versionLine
        val report = BenchmarkReport.format(
            BenchmarkReportInput(
                headerLines = headerLines(
                    runDir = runDir,
                    ffmpeg = ffmpeg,
                    ffmpegVersion = ffmpegVersion,
                    ffprobe = lookup.ffprobe,
                    probeLabel = probe.label,
                    mode = mode,
                    ffmpegSkipReason = ffmpegSkipReason(mode, lookup),
                ) + "run order: ${BenchmarkRunOrder.describe(session.plan)}",
                fixtureLine = "fixture  : ${context.getString(preset.fixture.labelRes)} - ${fixture.inputs.size} input(s)",
                presetLine = "preset   : ${preset.id} (${context.getString(preset.labelRes)})",
                fairnessLine = "fairness : ${context.getString(preset.fairnessNoteRes)}",
                fastconvParams = preset.fastconv.describe(),
                ffmpegArgv = ffmpeg?.takeIf { mode == BenchmarkMode.COMPARISON }?.let { tool ->
                    listOf(tool.path) + preset.ffmpeg.args(
                        inputs = fixture.ffmpegPattern?.let { listOf(it) }
                            ?: fixture.inputs.map { it.absolutePath },
                        output = File(runDir, "ffmpeg/repeat-0/out.${preset.outputExtension}").absolutePath,
                    )
                },
                warmupRuns = snapshot.warmupRuns,
                measuredRuns = snapshot.repeats,
                rows = listOfNotNull(
                    row(EngineKind.FASTCONV, "profile ${fastconvProfile()}", fastconvRun, checks),
                    ffmpegRun?.let { row(EngineKind.FFMPEG, ffmpegVersion ?: "ffmpeg", it, checks) },
                ),
                speedup = ratio,
                checks = checks,
                notes = reportNotes(probe.label, mode),
            ),
        )
        // Exclusive staging: the report is never overwritten, only created once
        // in this run's fresh directory.
        val reportFile = File(runDir, "report.txt")
        if (!reportFile.createNewFile()) {
            throw IOException("report file already exists (exclusive staging): $reportFile")
        }
        reportFile.writeText(report)
        mutableState.update {
            it.copy(
                checks = checks,
                speedup = ratio,
                report = report,
                reportPath = reportFile.absolutePath,
                phase = BenchmarkPhase.Finished,
            )
        }
    }

    /** Suite implementation: fixtures, sequential run, validation, text+JSON exports. */
    private suspend fun executeSuite() {
        val suiteSnapshot = mutableState.value
        val suiteSource = suiteSnapshot.suiteSource
        // Pin the accepted executable when there is one; otherwise (deferred
        // candidate) this explicit Run action may probe app-data/PATH
        // candidates (R-ANDROID-06).
        val acceptedSuiteTool = suiteSnapshot.acceptedFfmpegTool
        val ffmpegLookup = if (acceptedSuiteTool != null) {
            suiteSnapshot.ffmpegLookup ?: FfmpegLocator(context).locate(suiteSnapshot.ffmpegPathInput)
        } else {
            FfmpegLocator(context).locate(
                suiteSnapshot.ffmpegPathInput,
                probeUnverifiedSources = true,
            )
        }
        mutableState.update {
            it.copy(ffmpegLookup = ffmpegLookup, ffmpegLookupInput = suiteSnapshot.ffmpegPathInput)
        }
        // Bind execution to the identity accepted at probe time: a binary
        // replaced between discovery and this run is refused, not executed.
        val probedTool = ffmpegLookup.tool
        val identityMismatch = probedTool != null &&
            !FfmpegIdentity.matches(File(probedTool.path), probedTool.identity)
        val ffmpegTool = probedTool?.takeIf { !identityMismatch }
        val ffmpegVersionLine = if (ffmpegTool != null) ffmpegLookup.validStatus?.versionLine else null
        val ffmpegUnavailableReason = when {
            identityMismatch ->
                "ffmpeg binary changed since it was probed (identity mismatch): ${probedTool?.path}; " +
                    "re-select it and run again"
            ffmpegTool == null -> {
                val primary = ffmpegLookup.primaryStatus
                if (primary != null) {
                    "no usable ffmpeg binary: ${primary.path} [${primary.source}]: ${primary.detail}"
                } else {
                    "no usable ffmpeg binary discovered; none bundled in this build and no user-supplied binary usable"
                }
            }
            else -> null
        }
        val (references, referenceError) = loadReferenceTable()
        val suiteDir = createSuiteDirectory()
        val prepared = prepareSuiteInputs(suiteDir, ffmpegTool)
        ensureNotCancelled()

        val capabilities = try {
            engine.compiledCapabilities()
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            null
        }
        val supported: (FastconvPlan) -> Boolean = { plan ->
            capabilities == null || suitePlanSupported(
                plan = plan,
                imageOutputs = capabilities.imageOutputs.toSet(),
                audioOutputs = capabilities.audioOutputs.toSet(),
                videoContainers = capabilities.videoContainers.toSet(),
                videoEncodeCodecs = capabilities.videoEncodeCodecs.toSet(),
            )
        }
        val budget = engine.deviceResourceBudget()
        val runner = BenchmarkSuiteRunner(
            engine = engine,
            budget = budget,
            validator = FastconvSuiteValidator(
                engine = engine,
                budget = budget,
                decoder = OutputImageDecoder(ffmpeg = null, scratchDir = suiteDir),
                probe = MediaProbe(ffprobe = null),
                // The ffprobe beside the accepted (identity-verified) ffmpeg
                // validates the ffmpeg live side's durations; the fastconv
                // side keeps the retriever probe above, unchanged.
                ffmpegProbe = ffmpegLookup.ffprobe?.let { MediaProbe(it) },
            ),
            supported = supported,
            source = suiteSource,
            ffmpegBinaryPath = ffmpegTool?.path,
            ffmpegSource = ffmpegTool?.source,
            ffmpegVersionLine = ffmpegVersionLine,
            ffmpegUnavailableReason = ffmpegUnavailableReason,
            // Re-checked before every repeat, outside the timed section: a binary
            // replaced after the run-start check is refused, never executed.
            ffmpegIdentity = ffmpegTool?.identity,
            factoryCapabilities = capabilities,
            onRowStartPersist = { row, index, total ->
                // Inline-persisted BEFORE the row's native code runs: a crash
                // mid-row leaves this row as the last breadcrumb, which the
                // previous-exit banner + diagnostics export surface on relaunch.
                recordBenchmarkBreadcrumb(
                    "suite_row_started",
                    "row=${row.id} index=$index/$total source=${suiteSource.name.lowercase(Locale.ROOT)} " +
                        "dispatch=${row.dispatchLabel.take(60)}",
                )
            },
        )
        recordBenchmarkBreadcrumb(
            "suite_started",
            "source=${suiteSource.name.lowercase(Locale.ROOT)} rows=${BenchmarkSuite.all.size} " +
                "ffmpeg_source=${ffmpegTool?.source?.name ?: "none"}",
        )
        val results = runner.runSuite(
            inputs = prepared.inputs,
            setupFailures = prepared.failures,
            outputDir = File(suiteDir, "rows"),
            isCancelled = { cancelRequested.get() },
            onRowStarted = { row, index, total ->
                mutableState.update {
                    it.copy(
                        suiteCurrentRowId = row.id,
                        phase = BenchmarkPhase.RunningSuite(row.id, index, total),
                    )
                }
            },
            onRowFinished = { result ->
                val enriched = result.copy(
                    reference = references.forWorkload(BenchmarkSuite.byId(result.rowId)?.referenceWorkloadId),
                )
                mutableState.update { current ->
                    val updated = current.suiteResults + enriched
                    current.copy(suiteResults = updated, suiteCompletedRows = updated.size)
                }
            },
            multiInputs = prepared.multiInputs,
        )
        recordBenchmarkBreadcrumb(
            "suite_finished",
            "source=${suiteSource.name.lowercase(Locale.ROOT)} rows=${results.size} " +
                "passed=${results.count { it.passed }}",
        )
        ensureNotCancelled()

        val passedCount = results.count { it.passed }
        val summaryLine = "summary      : $passedCount passed, ${results.size - passedCount} failed " +
            "of ${results.size} rows"
        val headerLines = listOf(
            "device   : ${Build.MANUFACTURER} ${Build.MODEL} (API ${Build.VERSION.SDK_INT}, ${Build.SUPPORTED_ABIS.firstOrNull() ?: "?"})",
            "app      : ${context.packageName} ${BuildConfig.VERSION_NAME} (debug)",
            "run dir  : ${suiteDir.absolutePath}",
            "mode     : one-click suite, source=${suiteSource.reportLabel()} (per row: fastconv repeats, then live ffmpeg repeats when selected; rows sequential)",
            if (ffmpegTool == null) {
                "ffmpeg   : no usable binary (${ffmpegUnavailableReason ?: "none discovered"}); release builds never bundle ffmpeg"
            } else if (ffmpegTool.source == FfmpegSource.BUNDLED_LIB) {
                "ffmpeg   : ${ffmpegProvenanceLabel(ffmpegTool.source, ffmpegVersionLine)}"
            } else {
                "ffmpeg   : user-supplied (${sourceLabel(ffmpegTool.source)})"
            },
            if (ffmpegTool != null) {
                "ffmpeg at: ${ffmpegTool.path} [${sourceLabel(ffmpegTool.source)}] version: ${ffmpegVersionLine ?: "unavailable"}"
            } else if (suiteSource.includesFfmpeg) {
                "ffmpeg at: unavailable (${ffmpegUnavailableReason ?: "no usable binary discovered"})"
            } else {
                "ffmpeg at: not selected (stored references only)"
            },
            "fixtures : generated on device in ${File(suiteDir, "fixtures").absolutePath} " +
                "(${BenchmarkFixtures.IMAGE_WIDTH}x${BenchmarkFixtures.IMAGE_HEIGHT} PNG, " +
                "${BenchmarkFixtures.AUDIO_SECONDS} s ${BenchmarkFixtures.AUDIO_SAMPLE_RATE} Hz WAV, " +
                "${BenchmarkFixtures.FRAME_COUNT} ${BenchmarkFixtures.FRAME_WIDTH}x${BenchmarkFixtures.FRAME_HEIGHT} frames; " +
                "JPEG still and MP4 clip derived with fastconv itself)",
        )
        val notes = buildList {
            add(
                "Stored ffmpeg medians are desktop times for the named desktop workload on SCHWARZBAER2 " +
                    "(ffmpeg n9.1); the on-device fixtures are much smaller, so ref/device is a cross-workload " +
                    "scale indicator, not a same-work speedup. The stored-reference ratio is shown only while " +
                    "no live ffmpeg median exists for the row.",
            )
            if (suiteSource.includesFfmpeg) {
                val provenance = ffmpegTool?.let {
                    ffmpegProvenanceLabel(it.source, ffmpegVersionLine)
                } ?: "none found"
                add(
                    "Live ffmpeg rows run the $provenance binary ${ffmpegTool?.path ?: "(none found)"} " +
                        "on the same generated inputs as the fastconv rows (median of 3, per-run timeout " +
                        "${FfmpegProcess.DEFAULT_TIMEOUT_MS / 1000} s, bounded captured output); the live speedup " +
                        "is reported only when both sides completed all repeats.",
                )
                if (suiteSource == SuiteSource.BOTH) {
                    add("Both mode order per row: fastconv repeats and validation first, then ffmpeg repeats and validation; rows run sequentially.")
                }
            }
            if (ffmpegTool?.source == FfmpegSource.BUNDLED_LIB) {
                add("The live ffmpeg binary is the bundled debug build (staged by scripts/build-debug-ffmpeg.sh); release builds never bundle ffmpeg.")
            } else {
                add("No bundled ffmpeg ran in this build (release builds never bundle ffmpeg); without a user-supplied binary the live ffmpeg side fails per row with the discovery verdict.")
            }
            add("Decode-back validation runs through fastconv FFI after the timed repeats and is not timed.")
            add(
                "Video duration is checked per side when that side's probe can read the container " +
                    "(MediaMetadataRetriever for the fastconv side, the ffprobe beside the ffmpeg binary " +
                    "for the ffmpeg side); a failing probe is reported as a failed check. " +
                    "Dimensions and codec come from the fastconv probe.",
            )
            if (capabilities == null) {
                add("Compiled capabilities were unavailable; rows relied on native per-row errors instead of capability gating.")
            }
            if (prepared.failures.isNotEmpty()) {
                add("Fixture setup failures: ${prepared.failures.entries.joinToString(", ") { "${it.key}: ${it.value}" }}")
            }
            if (references.provenance == null) {
                add(
                    "The stored reference asset was unavailable" +
                        (referenceError?.let { " ($it)" } ?: "") +
                        ", so every row shows no reference.",
                )
            }
        }
        val reportText = BenchmarkSuiteReport.formatText(
            headerLines = headerLines,
            results = results,
            references = references,
            summaryLine = summaryLine,
            notes = notes,
        )
        val reportJson = BenchmarkSuiteReport.formatJson(
            headerLines = headerLines,
            results = results,
            references = references,
        )
        val reportFile = File(suiteDir, "suite-report.txt")
        val jsonFile = File(suiteDir, "suite-results.json")
        // Each export is written and published independently: a failed JSON
        // write must never withhold an already saved text report (or vice
        // versa) from the copy/share actions.
        fun writeExport(file: File, content: String): String? = try {
            if (!file.createNewFile()) {
                throw IOException("export file already exists (exclusive staging): $file")
            }
            file.writeText(content)
            null
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            failure.message ?: failure.toString()
        }

        val textFailure = writeExport(reportFile, reportText)
        val jsonFailure = writeExport(jsonFile, reportJson)
        val firstExportFailure = textFailure ?: jsonFailure
        if (textFailure != null && jsonFailure != null) {
            throw IOException("both suite exports failed: text=$textFailure json=$jsonFailure")
        }
        mutableState.update {
            it.copy(
                suiteResults = results.map { result ->
                    result.copy(
                        reference = references.forWorkload(
                            BenchmarkSuite.byId(result.rowId)?.referenceWorkloadId,
                        ),
                    )
                },
                suiteCompletedRows = results.size,
                suiteReportText = reportText.takeIf { textFailure == null },
                suiteReportJson = reportJson.takeIf { jsonFailure == null },
                suiteReportPath = reportFile.absolutePath.takeIf { textFailure == null },
                suiteJsonPath = jsonFile.absolutePath.takeIf { jsonFailure == null },
                error = firstExportFailure?.let { BenchmarkError.Failure("export failed: $it") } ?: it.error,
                phase = BenchmarkPhase.Finished,
            )
        }
    }

    private data class PreparedSuiteInputs(
        val inputs: Map<SuiteInput, File>,
        val failures: Map<SuiteInput, String>,
        val multiInputs: Map<SuiteInput, List<File>> = emptyMap(),
    )

    /**
     * Generates every suite fixture on device. Each input is prepared
     * independently: a failure (for example the derived MP4 clip) is
     * recorded per input and fails only the rows that need it, while the
     * rest of the suite still runs.
     */
    private suspend fun prepareSuiteInputs(suiteDir: File, ffmpegTool: FfmpegTool?): PreparedSuiteInputs {
        val fixturesDir = File(suiteDir, "fixtures")
        val inputs = mutableMapOf<SuiteInput, File>()
        val failures = mutableMapOf<SuiteInput, String>()

        suspend fun prepare(key: SuiteInput, block: suspend () -> File) {
            try {
                inputs[key] = block()
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                val detail = if (failure is com.fastconv.android.FastconvFailure) {
                    com.fastconv.android.FastconvFailure.userMessageOf(failure)
                } else {
                    failure.message ?: failure.toString()
                }
                failures[key] = detail
            }
        }

        prepare(SuiteInput.PNG_IMAGE) {
            BenchmarkFixtures.prepare(FixtureKind.IMAGE, File(fixturesDir, "image"), ffmpeg = null)
                .inputs.first()
        }
        prepare(SuiteInput.WAV_AUDIO) {
            BenchmarkFixtures.prepare(FixtureKind.AUDIO, File(fixturesDir, "audio"), ffmpeg = null)
                .inputs.first()
        }
        val frames = prepareFrames(fixturesDir, failures)

        val png = inputs[SuiteInput.PNG_IMAGE]
        if (png != null) {
            prepare(SuiteInput.JPEG_IMAGE) {
                val budget = engine.deviceResourceBudget()
                val jpeg = File(fixturesDir, "image.jpg")
                engine.convertImage(
                    source = FfiMediaEndpoint.Path(png.absolutePath),
                    target = FfiMediaEndpoint.Path(jpeg.absolutePath),
                    format = "jpeg",
                    quality = 80u,
                    lossless = false,
                    imageOptions = null,
                    spatialFilter = null,
                    budget = budget,
                    observer = suiteObserver(),
                )
                jpeg
            }
        } else {
            failures[SuiteInput.JPEG_IMAGE] = "PNG fixture unavailable"
        }

        if (frames != null) {
            prepare(SuiteInput.VIDEO_CLIP) {
                val budget = engine.deviceResourceBudget()
                val clip = File(fixturesDir, "clip.mp4")
                engine.stackImages(
                    sources = frames.map { it.absolutePath },
                    target = clip.absolutePath,
                    fps = BenchmarkFixtures.FRAME_FPS,
                    format = "mp4",
                    vcodec = "h264",
                    quality = 80u,
                    loopCount = null,
                    backendName = "cpu",
                    spatialFilter = null,
                    budget = budget,
                    observer = suiteObserver(),
                )
                clip
            }
        } else {
            // Keep the concrete cause prepareFrames recorded instead of
            // overwriting it with a generic message.
            failures.getOrPut(SuiteInput.VIDEO_CLIP) { "frame fixture unavailable" }
        }

        // Audio+video clip for the extraction rows. fastconv has no
        // audio+video muxing entry for a silent stacked clip, so this
        // fixture is generated with the discovered ffmpeg (bundled debug
        // build or user-supplied) when present; without one the extraction
        // rows fail with this concrete setup reason instead of a
        // fabricated clip.
        if (ffmpegTool != null) {
            prepare(SuiteInput.AV_CLIP) {
                val clip = File(fixturesDir, "av-clip.mp4")
                // Re-check the accepted identity right before this launch: a
                // binary replaced after the run-start check is refused.
                if (!FfmpegIdentity.matches(File(ffmpegTool.path), ffmpegTool.identity)) {
                    throw BenchmarkToolException(
                        "ffmpeg binary changed since it was probed; refusing to execute it: ${ffmpegTool.path}",
                    )
                }
                val result = FfmpegProcess(ffmpegTool.path).run(
                    listOf(
                        "-nostdin",
                        "-y",
                        "-f", "lavfi",
                        "-i", "testsrc2=size=${BenchmarkFixtures.VIDEO_WIDTH}x${BenchmarkFixtures.VIDEO_HEIGHT}:rate=30:duration=2",
                        "-f", "lavfi",
                        "-i", "sine=frequency=440:sample_rate=${BenchmarkFixtures.AUDIO_SAMPLE_RATE}:duration=2",
                        "-map", "0:v", "-map", "1:a",
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-ac", BenchmarkFixtures.AUDIO_CHANNELS.toString(),
                        "-shortest",
                        clip.absolutePath,
                    ),
                )
                if (!result.succeeded || !clip.isFile || clip.length() == 0L) {
                    throw BenchmarkToolException(
                        "ffmpeg could not generate the audio+video fixture " +
                            "(exit ${result.exitCode}): ${result.output.trim().takeLast(400)}",
                    )
                }
                clip
            }
        } else {
            failures[SuiteInput.AV_CLIP] =
                "audio+video fixture needs an ffmpeg binary (none found); no bundled debug ffmpeg and no user-supplied binary"
        }

        val multiInputs = buildMap {
            if (frames != null) put(SuiteInput.FRAMES, frames)
        }
        if (frames == null) {
            failures.getOrPut(SuiteInput.FRAMES) { failures[SuiteInput.VIDEO_CLIP] ?: "frame fixture unavailable" }
        }
        return PreparedSuiteInputs(inputs = inputs, failures = failures, multiInputs = multiInputs)
    }

    private suspend fun prepareFrames(
        fixturesDir: File,
        failures: MutableMap<SuiteInput, String>,
    ): List<File>? {
        return try {
            BenchmarkFixtures.prepare(FixtureKind.STACK, File(fixturesDir, "frames"), ffmpeg = null).inputs
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            failures[SuiteInput.VIDEO_CLIP] = failure.message ?: failure.toString()
            null
        }
    }

    private fun suiteObserver() = object : com.fastconv.android.ConversionObserver {
        override fun onProgress(completed: ULong, total: ULong?) = Unit

        override fun isCancelled(): Boolean = cancelRequested.get()
    }

    /** Loads the stored reference asset; any failure degrades to [BenchmarkReferenceTable.EMPTY] with the reason kept. */
    private fun loadReferenceTable(): Pair<BenchmarkReferenceTable, String?> {
        return try {
            val json = context.assets.open(REFERENCE_ASSET).bufferedReader().use { it.readText() }
            BenchmarkReferenceTable.parse(json) to null
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            BenchmarkReferenceTable.EMPTY to (failure.message ?: failure.toString())
        }
    }

    private fun createSuiteDirectory(): File {
        val root = File(context.cacheDir, "benchmark")
        if (!root.isDirectory && !root.mkdirs()) {
            throw IOException("cannot create benchmark cache directory: $root")
        }
        val suiteDir = File(root, "suite-${System.currentTimeMillis()}")
        if (suiteDir.exists()) throw IOException("suite directory already exists (exclusive staging): $suiteDir")
        if (!suiteDir.mkdirs()) throw IOException("cannot create suite directory: $suiteDir")
        return suiteDir
    }

    private fun row(engine: EngineKind, toolLabel: String, run: EngineRun, checks: List<ValidationCheck>): EngineReportRow =
        EngineReportRow(
            engineLabel = engine.checkName(),
            toolLabel = toolLabel,
            stats = run.takeIf { it.failure == null }?.let { TimingStats.of(it.samplesMs) },
            outputBytes = run.outputBytes,
            validationPassed = engineValidationPassed(engine, run, checks),
            failure = run.failure,
            stderrTail = run.stderrTail,
        )

    /**
     * Cancellation is cooperative for the native call (the observer polls the
     * flag) and interrupt-based for ffmpeg; both sets return normally, so the
     * straight-line run checks the flag between steps and unwinds here.
     */
    private fun ensureNotCancelled() {
        if (cancelRequested.get()) throw CancellationException("benchmark cancelled")
    }

    private fun createRunDirectory(): File {
        val root = File(context.cacheDir, "benchmark")
        if (!root.isDirectory && !root.mkdirs()) {
            throw IOException("cannot create benchmark cache directory: $root")
        }
        // Fresh per-run subdirectory: repeat outputs never overwrite each other
        // or a fixture input. Fail loudly if it already exists instead of
        // reusing (and mixing numbers from) an older run.
        val runDir = File(root, "run-${System.currentTimeMillis()}")
        if (runDir.exists()) throw IOException("run directory already exists (exclusive staging): $runDir")
        if (!runDir.mkdirs()) throw IOException("cannot create run directory: $runDir")
        return runDir
    }

    private fun headerLines(
        runDir: File,
        ffmpeg: FfmpegTool?,
        ffmpegVersion: String?,
        ffprobe: FfmpegTool?,
        probeLabel: String,
        mode: BenchmarkMode,
        ffmpegSkipReason: String?,
    ): List<String> = buildList {
        add("device   : ${Build.MANUFACTURER} ${Build.MODEL} (API ${Build.VERSION.SDK_INT}, ${Build.SUPPORTED_ABIS.firstOrNull() ?: "?"})")
        add("app      : ${context.packageName} ${BuildConfig.VERSION_NAME} (debug)")
        add("run dir  : ${runDir.absolutePath}")
        add(
            "mode     : ${mode.reportLabel()}" +
                (ffmpegSkipReason?.let { " (ffmpeg comparison skipped: $it)" } ?: ""),
        )
        add(
            "ffmpeg   : " + if (mode == BenchmarkMode.COMPARISON) {
                ffmpegVersion ?: ffmpeg?.path ?: "unavailable"
            } else {
                "skipped (fastconv-only mode)"
            },
        )
        if (ffmpeg != null) {
            add(
                "ffmpeg at: ${ffmpeg.path} [${sourceLabel(ffmpeg.source)}]" +
                    if (mode == BenchmarkMode.FASTCONV_ONLY) {
                        " (not a contender: detection, fixture generation and probing only)"
                    } else {
                        ""
                    },
            )
        }
        add("ffprobe  : ${if (ffprobe != null) ffprobe.path else probeLabel}")
    }

    /** Why ffmpeg was skipped in fastconv-only mode, for the report's mode line. */
    private fun ffmpegSkipReason(mode: BenchmarkMode, lookup: FfmpegLookup): String? {
        if (mode != BenchmarkMode.FASTCONV_ONLY) return null
        val primary = lookup.primaryStatus ?: return "no ffmpeg detected"
        return if (primary.valid) "disabled by the user" else "${primary.path}: ${primary.detail}"
    }

    /**
     * Best-effort benchmark breadcrumb: a diagnostics write failure (full
     * disk, unwritable cache) must never abort the benchmark it describes.
     * Cancellation still propagates.
     */
    private suspend fun recordBenchmarkBreadcrumb(event: String, detail: String) {
        try {
            breadcrumbs.recordAndPersist(
                com.fastconv.android.data.BreadcrumbCategory.BENCHMARK,
                event,
                detail,
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Exception) {
            // Diagnostics are best-effort; the benchmark result is unaffected.
        }
    }

    private fun sourceLabel(source: FfmpegSource): String = when (source) {
        FfmpegSource.USER_INPUT -> "typed/picked path"
        FfmpegSource.EXTERNAL_FILES -> "app external files"
        FfmpegSource.BUNDLED_LIB -> "bundled (debug build)"
        FfmpegSource.TMP -> "/data/local/tmp"
        FfmpegSource.PATH_LOOKUP -> "PATH lookup"
    }

    private fun fastconvProfile(): String = try {
        engine.compiledCapabilities().profileName
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: Exception) {
        "unavailable: ${failure.message}"
    }

    private fun reportNotes(probeLabel: String, mode: BenchmarkMode): List<String> = buildList {
        add("Timing wraps only the contender call (System.nanoTime); fixture generation, validation and ffmpeg -version are outside it.")
        add("Fixtures are emulator-sized versions of xtask/src/fixtures.rs (512x384 stills, 2 s audio, 320x240/2 s video, 3 frames); the desktop suite uses 4K batches - the sizes differ deliberately.")
        add("Preset/fairness pairs mirror the head-to-head suite in xtask/src/bench.rs; see apps/android/README.md for the per-preset mapping.")
        add("fastconv runs go through the same process-wide native pipeline mutex as normal conversions, one at a time.")
        add("Animated outputs are validated on dimensions and size only; frame timing is not validated (decoder support varies).")
        add("Durations were probed with $probeLabel.")
        if (mode == BenchmarkMode.FASTCONV_ONLY) {
            add(
                "fastconv-only mode: the ffmpeg contender was not run, so there is no speedup and no cross-contender PSNR/exactness check; " +
                    "detection (-version), fixture generation and media probing may still invoke ffmpeg/ffprobe. The validation list records the skip explicitly.",
            )
        }
    }

    override fun onCleared() {
        // Leaving the screen must also stop an in-flight native run: the
        // observer polls this flag, while scope.cancel() interrupts ffmpeg.
        cancelRequested.set(true)
        scope.cancel()
    }

    companion object {
        const val REFERENCE_ASSET = "benchmark_reference.json"

        private const val PICKED_FFMPEG_PREFS = "benchmark_ffmpeg"
        private const val PICKED_FFMPEG_KEY = "picked_ffmpeg_path"

        const val MIN_WARMUP = 0
        const val MAX_WARMUP = 3
        const val MIN_REPEATS = 1
        const val MAX_REPEATS = 5

        fun factory(context: Context, engine: FastconvEngine): ViewModelProvider.Factory =
            object : ViewModelProvider.Factory {
                @Suppress("UNCHECKED_CAST")
                override fun <T : ViewModel> create(modelClass: Class<T>): T {
                    require(modelClass.isAssignableFrom(BenchmarkViewModel::class.java)) {
                        "Unknown ViewModel class: ${modelClass.name}"
                    }
                    return BenchmarkViewModel(context.applicationContext, engine) as T
                }
            }
    }
}
