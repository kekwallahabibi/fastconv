package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import java.io.File
import kotlinx.coroutines.CancellationException
import uniffi.fastconv_ffi.FfiAudioOptions
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiResourceBudget

/** Both contenders' measured repeats plus the order they actually ran in. */
data class SessionRuns(
    val fastconv: EngineRun,
    /**
     * Null when the mode skipped ffmpeg; a failed ffmpeg is a non-null run
     * with [EngineRun.failure] set - "skipped" and "tried and failed" never
     * collapse into the same value.
     */
    val ffmpeg: EngineRun?,
    val plan: List<PlannedRun>,
)

/**
 * Executes both contenders for one preset in the interleaved order from
 * [BenchmarkRunOrder] (Axis A harness; B's ordering guard ported): fastconv,
 * ffmpeg, fastconv, ffmpeg, ... including warm-ups, so thermal drift and
 * background load hit both engines equally instead of favouring whichever set
 * ran first. Timing wraps only the engine/process call with [System.nanoTime];
 * every run writes into its own exclusive per-run directory, so no fixture
 * input is ever overwritten. A contender failure is captured in the returned
 * [EngineRun] instead of thrown, so the other engine still finishes its
 * repeats and the report can compare both sides; a process that cannot start
 * is one engine's FAIL, never an abort of the whole run. Cancellation is
 * always rethrown.
 */
class BenchmarkRunner(
    private val engine: FastconvEngine,
    private val ffmpeg: FfmpegTool?,
    private val budget: FfiResourceBudget,
    private val timeoutMs: Long = FfmpegProcess.DEFAULT_TIMEOUT_MS,
) {

    suspend fun runSession(
        preset: BenchmarkPreset,
        fixture: PreparedFixture,
        outputDir: File,
        warmup: Int,
        repeats: Int,
        onRun: (engine: EngineKind, completed: Int, total: Int) -> Unit,
        onNativeProgress: (completed: ULong, total: ULong?) -> Unit,
        isCancelled: () -> Boolean,
        mode: BenchmarkMode = BenchmarkMode.COMPARISON,
    ): SessionRuns {
        val includeFfmpeg = mode == BenchmarkMode.COMPARISON
        // The ViewModel gates Run, so comparison without a tool is a caller bug,
        // not a runtime condition to paper over with a fake failure.
        require(!includeFfmpeg || ffmpeg != null) { "comparison mode needs an ffmpeg tool" }
        val plan = if (includeFfmpeg) {
            BenchmarkRunOrder.interleaved(warmup, repeats)
        } else {
            BenchmarkRunOrder.fastconvOnly(warmup, repeats)
        }
        val perEngineTotal = warmup + repeats
        val samples = mapOf(
            EngineKind.FASTCONV to mutableListOf<Double>(),
            EngineKind.FFMPEG to mutableListOf<Double>(),
        )
        val completed = mutableMapOf(EngineKind.FASTCONV to 0, EngineKind.FFMPEG to 0)
        val lastOutput = mutableMapOf<EngineKind, File>()
        var fastconvFailure: String? = null
        var ffmpegFailure: String? = null
        var ffmpegTail: String? = null
        val process = if (includeFfmpeg) FfmpegProcess(requireNotNull(ffmpeg).path, timeoutMs) else null
        val ffmpegInputs = fixture.ffmpegPattern?.let { listOf(it) }
            ?: fixture.inputs.map { it.absolutePath }

        for (planned in plan) {
            if (isCancelled()) throw CancellationException("benchmark cancelled")
            val contender = planned.engine
            // Once an engine has failed, stop scheduling its remaining slots but
            // let the other contender finish the rest of the plan.
            val failed = if (contender == EngineKind.FASTCONV) fastconvFailure != null else ffmpegFailure != null
            if (failed) continue
            val phase = if (planned.warmup) "warmup-${planned.repeatIndex}" else "repeat-${planned.repeatIndex}"
            val perRunDir = File(File(outputDir, contender.name.lowercase()), phase)
            if (perRunDir.exists()) {
                throw IllegalStateException("per-run directory already exists (exclusive staging): $perRunDir")
            }
            if (!perRunDir.mkdirs()) throw IllegalStateException("cannot create per-run directory: $perRunDir")
            val output = File(perRunDir, "out.${preset.outputExtension}")

            // Announce the contender before it runs: the UI's active phase (and
            // its native-progress guard) must name the engine that is working,
            // not the one that just finished.
            onRun(contender, completed.getValue(contender) + 1, perEngineTotal)
            when (contender) {
                EngineKind.FASTCONV -> {
                    val observer = object : ConversionObserver {
                        override fun onProgress(completed: ULong, total: ULong?) =
                            onNativeProgress(completed, total)

                        override fun isCancelled(): Boolean = isCancelled()
                    }
                    try {
                        val started = System.nanoTime()
                        runFastconvOnce(preset, fixture, output, observer)
                        val elapsedMs = (System.nanoTime() - started) / 1_000_000.0
                        // Only measured runs feed the report: validating a warm-up
                        // artifact would hide that every measured repeat failed.
                        if (!planned.warmup) {
                            lastOutput[contender] = output
                            samples.getValue(contender).add(elapsedMs)
                        }
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (failure: FastconvFailure) {
                        fastconvFailure = FastconvFailure.userMessageOf(failure)
                    } catch (failure: Exception) {
                        fastconvFailure = failure.message ?: failure.toString()
                    }
                }

                EngineKind.FFMPEG -> {
                    val active = process ?: continue
                    val tool = requireNotNull(ffmpeg)
                    // Re-verify before every repeat, outside the timer: a binary
                    // replaced since discovery is refused, never executed.
                    if (!FfmpegIdentity.matches(File(tool.path), tool.identity)) {
                        ffmpegFailure = "ffmpeg binary changed since it was probed; refusing to execute it: ${tool.path}"
                        ffmpegTail = ffmpegFailure
                        continue
                    }
                    val args = preset.ffmpeg.args(ffmpegInputs, output.absolutePath)
                    try {
                        val started = System.nanoTime()
                        val result = active.run(args)
                        val elapsedMs = (System.nanoTime() - started) / 1_000_000.0
                        if (result.succeeded && !planned.warmup) {
                            lastOutput[contender] = output
                            samples.getValue(contender).add(elapsedMs)
                        } else if (!result.succeeded) {
                            ffmpegFailure = if (result.timedOut) {
                                "ffmpeg timed out after ${timeoutMs / 1000} s"
                            } else {
                                "ffmpeg exited with code ${result.exitCode}"
                            }
                            ffmpegTail = result.output
                        }
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (failure: BenchmarkToolException) {
                        // The binary could not start (missing/not executable):
                        // report it as this engine's FAIL with its message as
                        // the stderr tail instead of aborting the whole run.
                        ffmpegFailure = failure.message ?: failure.toString()
                        ffmpegTail = failure.message
                    }
                }
            }
            completed[contender] = completed.getValue(contender) + 1
        }

        fun outcome(contender: EngineKind, failure: String?, tail: String? = null) = EngineRun(
            engine = contender,
            samplesMs = samples.getValue(contender),
            outputPath = lastOutput[contender]?.absolutePath,
            outputBytes = lastOutput[contender]?.length(),
            failure = failure,
            stderrTail = tail,
        )
        return SessionRuns(
            fastconv = outcome(EngineKind.FASTCONV, fastconvFailure),
            ffmpeg = if (includeFfmpeg) outcome(EngineKind.FFMPEG, ffmpegFailure, ffmpegTail) else null,
            plan = plan,
        )
    }

    private suspend fun runFastconvOnce(
        preset: BenchmarkPreset,
        fixture: PreparedFixture,
        target: File,
        observer: ConversionObserver,
    ) = runFastconvPlan(engine, preset.fastconv, fixture.inputs, target, budget, observer)
}

/**
 * Executes one [FastconvPlan] through the injected engine. Shared by the
 * preset runner above and the one-click suite runner, so both dispatch
 * every plan kind through exactly the same FFI calls.
 */
suspend fun runFastconvPlan(
    engine: FastconvEngine,
    plan: FastconvPlan,
    inputs: List<File>,
    target: File,
    budget: FfiResourceBudget,
    observer: ConversionObserver,
) {
    val source = FfiMediaEndpoint.Path(inputs.first().absolutePath)
    val targetEndpoint = FfiMediaEndpoint.Path(target.absolutePath)
    when (plan) {
        is FastconvPlan.Image -> engine.convertImage(
            source = source,
            target = targetEndpoint,
            format = plan.format,
            quality = plan.quality,
            lossless = plan.lossless,
            imageOptions = null,
            spatialFilter = null,
            budget = budget,
            observer = observer,
        )

        is FastconvPlan.Audio -> engine.convertAudio(
            source = source,
            target = targetEndpoint,
            format = plan.format,
            codec = null,
            quality = null,
            options = plan.bitrateKbps?.let { bitrate ->
                FfiAudioOptions(
                    sampleRate = null,
                    channels = null,
                    bitDepth = null,
                    bitrateKbps = bitrate,
                    trackIndex = null,
                )
            },
            audioFilter = null,
            budget = budget,
            observer = observer,
        )

        is FastconvPlan.Remux -> engine.remuxVideo(
            source = source,
            target = targetEndpoint,
            format = plan.format,
            budget = budget,
            observer = observer,
        )

        is FastconvPlan.Video -> engine.transcodeVideo(
            source = source,
            target = targetEndpoint,
            format = plan.format,
            vcodec = plan.vcodec,
            acodec = plan.acodec,
            quality = plan.quality,
            vbitrate = null,
            // The FFI transcodeVideo entry rejects "auto" (only stackImages
            // maps it to CPU); explicit cpu/cpu keeps the timed path honest.
            backendName = "cpu",
            hwdecode = "cpu",
            videoOptions = null,
            spatialFilter = null,
            temporalFilter = null,
            audioFilter = null,
            budget = budget,
            observer = observer,
        )

        is FastconvPlan.Stack -> engine.stackImages(
            sources = inputs.map { it.absolutePath },
            target = target.absolutePath,
            fps = plan.fps,
            format = plan.format,
            vcodec = null,
            quality = plan.quality,
            loopCount = plan.loopCount,
            backendName = "cpu",
            spatialFilter = null,
            budget = budget,
            observer = observer,
        )
    }
}
