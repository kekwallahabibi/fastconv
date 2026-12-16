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
import java.util.concurrent.atomic.AtomicBoolean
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
) {
    val ffmpegTool: FfmpegTool? get() = ffmpegLookup?.tool

    /**
     * Why Run is disabled right now, or null when it can start. Pure (no
     * coroutines, no Android) so the gating matrix is unit-tested directly.
     */
    fun runBlockReason(): RunBlocker? {
        val selected = preset ?: return RunBlocker.NoPreset
        val ffmpegReady = ffmpegTool != null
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
    private val cancelRequested = AtomicBoolean(false)
    private var runJob: Job? = null

    private val mutableState = MutableStateFlow(BenchmarkUiState())
    val state: StateFlow<BenchmarkUiState> = mutableState.asStateFlow()

    init {
        refreshFfmpeg()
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

    /** A path picked from the system file picker: store it, then re-run detection. */
    fun setFfmpegPathFromPicker(path: String) {
        if (mutableState.value.running) return
        mutableState.update { it.copy(ffmpegPathInput = path) }
        refreshFfmpeg()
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

    /** Re-runs the documented ffmpeg search with the currently typed path. */
    fun refreshFfmpeg() {
        val userPath = mutableState.value.ffmpegPathInput
        scope.launch {
            val lookup = withContext(Dispatchers.IO) {
                FfmpegLocator(context).locate(userPath)
            }
            mutableState.update { it.copy(ffmpegLookup = lookup) }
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
            try {
                withContext(Dispatchers.IO) { execute(preset) }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                mutableState.update {
                    it.copy(error = BenchmarkError.Failure(failure.message ?: failure.toString()))
                }
            } finally {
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

    /** Runs the selected mode (interleaved comparison or fastconv-only), then validation and report. */
    private suspend fun execute(preset: BenchmarkPreset) {
        val snapshot = mutableState.value
        val mode = snapshot.mode
        val lookup = FfmpegLocator(context).locate(snapshot.ffmpegPathInput)
        mutableState.update { it.copy(ffmpegLookup = lookup) }
        val ffmpeg = lookup.tool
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
        val fastconvStats = TimingStats.of(fastconvRun.samplesMs)
        val ffmpegStats = ffmpegRun?.let { TimingStats.of(it.samplesMs) }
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

    private fun row(engine: EngineKind, toolLabel: String, run: EngineRun, checks: List<ValidationCheck>): EngineReportRow =
        EngineReportRow(
            engineLabel = engine.checkName(),
            toolLabel = toolLabel,
            stats = TimingStats.of(run.samplesMs),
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

    private fun sourceLabel(source: FfmpegSource): String = when (source) {
        FfmpegSource.USER_INPUT -> "typed path"
        FfmpegSource.BUNDLED_LIB -> "bundled native library"
        FfmpegSource.TMP -> "/data/local/tmp"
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
