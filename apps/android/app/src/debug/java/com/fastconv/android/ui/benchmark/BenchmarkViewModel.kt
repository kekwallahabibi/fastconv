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

/** One immutable snapshot for the whole benchmark workspace. */
data class BenchmarkUiState(
    val fixture: FixtureKind = FixtureKind.IMAGE,
    val presets: List<BenchmarkPreset> = BenchmarkPresets.forFixture(FixtureKind.IMAGE),
    val preset: BenchmarkPreset? = BenchmarkPresets.forFixture(FixtureKind.IMAGE).firstOrNull(),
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
    val canRun: Boolean
        get() = !running && preset != null && ffmpegTool != null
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

    /** Interleaved run (warm-ups + repeats alternating engines), then validation and report. */
    private suspend fun execute(preset: BenchmarkPreset) {
        val snapshot = mutableState.value
        val lookup = FfmpegLocator(context).locate(snapshot.ffmpegPathInput)
        mutableState.update { it.copy(ffmpegLookup = lookup) }
        val ffmpeg = lookup.tool
        if (ffmpeg == null) {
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
        )
        ensureNotCancelled()
        val fastconvRun = session.fastconv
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
        val ffmpegStats = TimingStats.of(ffmpegRun.samplesMs)
        val ratio = speedup(fastconvStats, ffmpegStats)
        val ffmpegVersion = ffmpegVersionLabel(ffmpeg)
        val report = BenchmarkReport.format(
            BenchmarkReportInput(
                headerLines = headerLines(runDir, ffmpeg, lookup.ffprobe, probe.label, ffmpegVersion) +
                    "run order: ${BenchmarkRunOrder.describe(session.plan)}",
                fixtureLine = "fixture  : ${context.getString(preset.fixture.labelRes)} - ${fixture.inputs.size} input(s)",
                presetLine = "preset   : ${preset.id} (${context.getString(preset.labelRes)})",
                fairnessLine = "fairness : ${context.getString(preset.fairnessNoteRes)}",
                fastconvParams = preset.fastconv.describe(),
                ffmpegArgv = listOf(ffmpeg.path) + preset.ffmpeg.args(
                    inputs = fixture.ffmpegPattern?.let { listOf(it) }
                        ?: fixture.inputs.map { it.absolutePath },
                    output = File(runDir, "ffmpeg/repeat-0/out.${preset.outputExtension}").absolutePath,
                ),
                warmupRuns = snapshot.warmupRuns,
                measuredRuns = snapshot.repeats,
                rows = listOf(
                    row(EngineKind.FASTCONV, "profile ${fastconvProfile()}", fastconvRun, checks),
                    row(EngineKind.FFMPEG, ffmpegVersion, ffmpegRun, checks),
                ),
                speedup = ratio,
                checks = checks,
                notes = reportNotes(probe.label),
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
        ffmpeg: FfmpegTool,
        ffprobe: FfmpegTool?,
        probeLabel: String,
        ffmpegVersion: String,
    ): List<String> = listOf(
        "device   : ${Build.MANUFACTURER} ${Build.MODEL} (API ${Build.VERSION.SDK_INT}, ${Build.SUPPORTED_ABIS.firstOrNull() ?: "?"})",
        "app      : ${context.packageName} ${BuildConfig.VERSION_NAME} (debug)",
        "run dir  : ${runDir.absolutePath}",
        "ffmpeg   : $ffmpegVersion",
        "ffmpeg at: ${ffmpeg.path} [${sourceLabel(ffmpeg.source)}]",
        "ffprobe  : ${if (ffprobe != null) ffprobe.path else probeLabel}",
    )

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

    private suspend fun ffmpegVersionLabel(tool: FfmpegTool): String {
        val result = try {
            FfmpegProcess(tool.path).run(listOf("-version"))
        } catch (failure: BenchmarkToolException) {
            return "${tool.path} (version unavailable: ${failure.message})"
        }
        if (!result.succeeded) return "${tool.path} (version unavailable: exit ${result.exitCode})"
        return result.output.lineSequence().firstOrNull { it.startsWith("ffmpeg version") }
            ?: result.output.lineSequence().firstOrNull().orEmpty()
    }

    private fun reportNotes(probeLabel: String): List<String> = listOf(
        "Timing wraps only the contender call (System.nanoTime); fixture generation, validation and ffmpeg -version are outside it.",
        "Fixtures are emulator-sized versions of xtask/src/fixtures.rs (512x384 stills, 2 s audio, 320x240/2 s video, 3 frames); the desktop suite uses 4K batches - the sizes differ deliberately.",
        "Preset/fairness pairs mirror the head-to-head suite in xtask/src/bench.rs; see apps/android/README.md for the per-preset mapping.",
        "fastconv runs go through the same process-wide native pipeline mutex as normal conversions, one at a time.",
        "Animated outputs are validated on dimensions and size only; frame timing is not validated (decoder support varies).",
        "Durations were probed with $probeLabel.",
    )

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
