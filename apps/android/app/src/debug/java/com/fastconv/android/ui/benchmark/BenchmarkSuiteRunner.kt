package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import com.fastconv.android.ui.convert.ConversionRequestFactory
import java.io.File
import kotlinx.coroutines.CancellationException
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import uniffi.fastconv_ffi.FfiResourceBudget

/**
 * Untimed per-row validation, run once on the last repeat's output.
 * Implementations convert the output back through fastconv and check
 * dimensions / duration / samples; a thrown failure becomes a failed check
 * for that row, never an abort of the suite.
 */
fun interface SuiteRowValidator {
    suspend fun validate(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck>

    /**
     * Validation for the ffmpeg live side of a row. Defaults to [validate];
     * the production validator overrides it to read duration through the
     * ffprobe shipped beside the ffmpeg that ran (speed/transcode rows),
     * while the fastconv side keeps the platform retriever unchanged.
     */
    suspend fun validateFfmpeg(
        row: SuiteRow,
        output: File,
        workDir: File,
        isCancelled: () -> Boolean,
    ): List<ValidationCheck> = validate(row, output, workDir, isCancelled)
}

/**
 * Executes the one-click suite: every [BenchmarkSuite.all] row in order,
 * [BenchmarkSuite.REPEATS] timed repeats each, strictly sequentially (rows
 * never run in parallel, and the native pipeline mutex inside the engine
 * serializes against other conversions the same way). Timing wraps only the
 * conversion call; fixture generation and validation are outside it.
 *
 * Per-row order is grouped (documented choice): when [source] includes both
 * contenders, all fastconv repeats and their validation finish before the
 * ffmpeg repeats of that row start; then the next row begins. The live
 * ffmpeg side uses the same generated input, the same median-of-3 protocol
 * and the same [validator] decode-back checks (plus exit-code/output
 * evidence from the process run). A failed repeat stops that contender's
 * remaining repeats but never the suite: the row records the failure and
 * the next row (or the other contender) still runs. When ffmpeg is selected
 * but no usable binary was discovered, every row records the concrete
 * discovery failure on its ffmpeg side and the suite continues - never a
 * fake PASS and never a silent substitution of the stored reference.
 *
 * Rows marked with factory options run the real Convert-workspace dispatch
 * ([ConversionRequestFactory]) instead of a raw plan call; stack and
 * extract rows run the Stack/Frames request shapes. See
 * [BenchmarkSuiteDispatch.kt].
 *
 * Crash safety: [onRowStartPersist] is awaited BEFORE each row executes so
 * the persistently logged row-started breadcrumb is on disk before any
 * native code for that row runs; a native crash mid-row leaves exactly
 * that row as the last breadcrumb (surfaced on relaunch by the previous-
 * exit banner). In-process row errors never abort the suite; process
 * death is the only abort and it leaves that evidence.
 *
 * Cancellation is checked between repeats and polled by the native observer
 * during a fastconv call; cancelling the coroutine interrupts a live ffmpeg
 * wait and [FfmpegProcess] destroys the child. Cancellation is always
 * rethrown as [CancellationException].
 */
class BenchmarkSuiteRunner(
    private val engine: FastconvEngine,
    private val budget: FfiResourceBudget,
    private val validator: SuiteRowValidator,
    private val clock: () -> Long = { System.nanoTime() },
    private val supported: (FastconvPlan) -> Boolean = { true },
    private val source: SuiteSource = SuiteSource.FASTCONV_ONLY,
    private val ffmpegBinaryPath: String? = null,
    private val ffmpegSource: FfmpegSource? = null,
    private val ffmpegVersionLine: String? = null,
    private val ffmpegUnavailableReason: String? = null,
    private val ffmpegExecutor: SuiteFfmpegExecutor? = null,
    private val ffmpegTimeoutMs: Long = FfmpegProcess.DEFAULT_TIMEOUT_MS,
    /**
     * Identity accepted at probe time. Re-verified before every repeat, OUTSIDE
     * the timed section so the digest never inflates ffmpeg samples.
     */
    private val ffmpegIdentity: FfmpegBinaryIdentity? = null,
    /** Compiled capabilities for factory-dispatched rows; null fails those rows concretely. */
    private val factoryCapabilities: FfiCompiledCapabilities? = null,
    /**
     * Crash-safety hook invoked (and awaited) BEFORE each row executes: the
     * ViewModel persists a suite-row-started breadcrumb here, so a native
     * crash mid-row leaves the crashing row as the last breadcrumb after
     * relaunch. Production persistence is inline (`recordAndPersist`).
     */
    private val onRowStartPersist: suspend (row: SuiteRow, index: Int, total: Int) -> Unit = { _, _, _ -> },
) {

    suspend fun runSuite(
        inputs: Map<SuiteInput, File>,
        setupFailures: Map<SuiteInput, String>,
        outputDir: File,
        isCancelled: () -> Boolean,
        onRowStarted: (row: SuiteRow, index: Int, total: Int) -> Unit = { _, _, _ -> },
        onRowFinished: (result: SuiteRowResult) -> Unit = {},
        multiInputs: Map<SuiteInput, List<File>> = emptyMap(),
    ): List<SuiteRowResult> {
        val results = mutableListOf<SuiteRowResult>()
        BenchmarkSuite.all.forEachIndexed { index, row ->
            if (isCancelled()) throw CancellationException("suite cancelled")
            onRowStarted(row, index, BenchmarkSuite.all.size)
            onRowStartPersist(row, index, BenchmarkSuite.all.size)
            val result = runRow(
                row,
                inputs[row.input],
                multiInputs[row.input],
                setupFailures[row.input],
                outputDir,
                isCancelled,
            )
            results += result
            onRowFinished(result)
        }
        return results
    }

    private suspend fun runRow(
        row: SuiteRow,
        input: File?,
        multiInput: List<File>?,
        setupFailure: String?,
        outputDir: File,
        isCancelled: () -> Boolean,
    ): SuiteRowResult {
        val rowDir = File(outputDir, row.id)
        val inputFiles: List<File> = if (row.stackVideo) {
            multiInput?.filter { it.isFile } ?: emptyList()
        } else {
            listOfNotNull(input?.takeIf { it.isFile })
        }
        if (inputFiles.isEmpty()) {
            val detail = setupFailure ?: "input fixture was not generated"
            return SuiteRowResult(
                rowId = row.id,
                samplesMs = emptyList(),
                checks = listOf(ValidationCheck("input fixture available", passed = false, detail = detail)),
                failure = if (source.includesFastconv) detail else null,
                source = source,
                ffmpegChecks = ffmpegUnavailableChecks(
                    "input fixture unavailable, live ffmpeg did not run: $detail",
                ),
                ffmpegFailure = if (source.includesFfmpeg) {
                    "input fixture unavailable, live ffmpeg did not run: $detail"
                } else {
                    null
                },
                // No live invocation happened in these setup-failure paths.
                ffmpegBinaryPath = null,
                ffmpegVersionLine = null,
            )
        }
        if (!rowDir.exists() && !rowDir.mkdirs()) {
            val detail = "cannot create row directory: $rowDir"
            return SuiteRowResult(
                rowId = row.id,
                samplesMs = emptyList(),
                checks = listOf(ValidationCheck("row directory", passed = false, detail = detail)),
                failure = if (source.includesFastconv) detail else null,
                source = source,
                ffmpegChecks = ffmpegUnavailableChecks(detail),
                ffmpegFailure = if (source.includesFfmpeg) detail else null,
                // No live invocation happened in these setup-failure paths.
                ffmpegBinaryPath = null,
                ffmpegVersionLine = null,
            )
        }

        val fastconv = if (source.includesFastconv) {
            runFastconvSide(row, inputFiles, rowDir, isCancelled)
        } else {
            FastconvSide(emptyList(), emptyList(), null, null, null)
        }
        val ffmpeg = if (source.includesFfmpeg) {
            runFfmpegSide(row, inputFiles, rowDir, isCancelled)
        } else {
            FfmpegSide(emptyList(), emptyList(), null, null, null, emptyList())
        }

        return SuiteRowResult(
            rowId = row.id,
            samplesMs = fastconv.samplesMs,
            outputBytes = fastconv.outputBytes,
            checks = fastconv.checks,
            failure = fastconv.failure,
            source = source,
            ffmpegSamplesMs = ffmpeg.samplesMs,
            ffmpegOutputBytes = ffmpeg.outputBytes,
            ffmpegChecks = ffmpeg.checks,
            ffmpegFailure = ffmpeg.failure,
            ffmpegStderrTail = ffmpeg.stderrTail,
            ffmpegBinaryPath = ffmpeg.binaryPath,
            ffmpegSource = if (ffmpeg.binaryPath != null) ffmpegSource else null,
            ffmpegVersionLine = if (ffmpeg.binaryPath != null) ffmpegVersionLine else null,
            ffmpegArgv = ffmpeg.argv,
            dispatchKind = fastconv.dispatchKind,
        )
    }

    private data class FastconvSide(
        val samplesMs: List<Double>,
        val checks: List<ValidationCheck>,
        val failure: String?,
        val outputBytes: Long?,
        val dispatchKind: String?,
    )

    private data class FfmpegSide(
        val samplesMs: List<Double>,
        val checks: List<ValidationCheck>,
        val failure: String?,
        val stderrTail: String?,
        val outputBytes: Long?,
        val argv: List<String>,
        /** Binary that actually started a live run; null when no invocation happened. */
        val binaryPath: String? = null,
    )

    private suspend fun runFastconvSide(
        row: SuiteRow,
        inputFiles: List<File>,
        rowDir: File,
        isCancelled: () -> Boolean,
    ): FastconvSide {
        // Factory-dispatched rows are gated by the factory's own capability
        // preflight (it picks a compiled codec or refuses with its own
        // error); the direct-plan gate applies only to direct rows.
        if (row.factoryOptions == null && !row.stackVideo && !supported(row.plan)) {
            val detail = "format not in this build's capabilities: ${row.plan.describe()}"
            return FastconvSide(
                samplesMs = emptyList(),
                checks = listOf(ValidationCheck("supported by this build", passed = false, detail = detail)),
                failure = detail,
                outputBytes = null,
                dispatchKind = null,
            )
        }
        val samples = mutableListOf<Double>()
        var failure: String? = null
        var lastOutput: File? = null
        var dispatchKind: String? = null
        for (repeat in 0 until BenchmarkSuite.REPEATS) {
            if (isCancelled()) throw CancellationException("suite cancelled")
            val perRunDir = File(rowDir, "repeat-$repeat")
            if (perRunDir.exists()) {
                failure = "per-run directory already exists (exclusive staging): $perRunDir"
                break
            }
            if (!perRunDir.mkdirs()) {
                failure = "cannot create per-run directory: $perRunDir"
                break
            }
            val output = File(perRunDir, "out.${row.outputExtension}")
            val observer = object : ConversionObserver {
                override fun onProgress(completed: ULong, total: ULong?) = Unit

                override fun isCancelled(): Boolean = isCancelled()
            }
            try {
                val started = clock()
                val outcomeOutput = runFastconvRepeat(row, inputFiles, perRunDir, output, observer) { kind ->
                    dispatchKind = kind
                }
                val elapsedMs = (clock() - started) / 1_000_000.0
                samples += elapsedMs
                lastOutput = outcomeOutput
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (cancelled: FastconvFailure.Cancelled) {
                // A native cancel is a cancellation, not a failed row: rethrow
                // it as CancellationException so the suite unwinds instead of
                // publishing a FAIL row.
                throw CancellationException("suite cancelled")
            } catch (failureCause: FastconvFailure) {
                failure = FastconvFailure.userMessageOf(failureCause)
                break
            } catch (failureCause: Exception) {
                failure = failureCause.message ?: failureCause.toString()
                break
            }
        }

        val checks = mutableListOf<ValidationCheck>()
        val output = lastOutput
        if (failure == null && output != null) {
            try {
                checks += validator.validate(row, output, rowDir, isCancelled)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (validationFailure: Exception) {
                checks += ValidationCheck(
                    "output validation",
                    passed = false,
                    detail = validationFailure.message ?: validationFailure.toString(),
                )
            }
        }
        val outputBytes = output?.let { file ->
            if (file.isDirectory) {
                file.walkTopDown().filter { it.isFile }.sumOf { it.length() }
            } else if (file.isFile) {
                file.length()
            } else {
                null
            }
        }
        return FastconvSide(
            samplesMs = samples,
            checks = checks,
            failure = failure,
            outputBytes = outputBytes,
            dispatchKind = dispatchKind,
        )
    }

    /**
     * One timed fastconv repeat through the row's dispatch path. Returns the
     * produced output (file, or directory for frame extraction) and reports
     * the executed request kind via [onDispatchKind].
     */
    private suspend fun runFastconvRepeat(
        row: SuiteRow,
        inputFiles: List<File>,
        perRunDir: File,
        output: File,
        observer: ConversionObserver,
        onDispatchKind: (String) -> Unit,
    ): File {
        val input = inputFiles.first()
        return when {
            row.stackVideo -> {
                val request = buildSuiteStackRequest(row, inputFiles, output)
                onDispatchKind(suiteDispatchKind(request))
                executeSuiteRequest(engine, request, inputFiles, output, perRunDir, budget, observer)
                output
            }

            row.extractFrames -> {
                val framesDir = File(perRunDir, "frames")
                if (!framesDir.mkdirs()) {
                    throw IllegalStateException("cannot create frames directory: $framesDir")
                }
                val request = buildSuiteExtractRequest(row, input, framesDir)
                onDispatchKind(suiteDispatchKind(request))
                executeSuiteRequest(engine, request, inputFiles, output, framesDir, budget, observer)
                framesDir
            }

            row.factoryOptions != null -> {
                val capabilities = factoryCapabilities
                    ?: throw IllegalStateException(
                        "compiled capabilities unavailable for Convert dispatch of ${row.id}",
                    )
                val request = buildSuiteFactoryRequest(row, input, output, capabilities)
                    ?: throw IllegalStateException(
                        ConversionRequestFactory.userFacingError(
                            job = com.fastconv.android.ui.convert.ConvertJob(
                                id = row.id,
                                uri = input.absolutePath,
                                displayName = input.name,
                                kind = suiteMediaKind(row.input),
                                probe = com.fastconv.android.ui.convert.ProbeState.Ready(),
                                targetFormat = row.factoryFormat,
                            ),
                            capabilities = capabilities,
                            options = row.factoryOptions,
                        ) ?: "ConversionRequestFactory refused row ${row.id} (dispatch preflight)",
                    )
                onDispatchKind(suiteDispatchKind(request))
                executeSuiteRequest(engine, request, inputFiles, output, perRunDir, budget, observer)
                output
            }

            else -> {
                onDispatchKind(row.dispatchLabel)
                runFastconvPlan(engine, row.plan, inputFiles, output, budget, observer)
                output
            }
        }
    }

    private fun ffmpegUnavailableChecks(detail: String): List<ValidationCheck> =
        if (source.includesFfmpeg) {
            listOf(ValidationCheck("ffmpeg binary available", passed = false, detail = detail))
        } else {
            emptyList()
        }

    private suspend fun runFfmpegSide(
        row: SuiteRow,
        inputFiles: List<File>,
        rowDir: File,
        isCancelled: () -> Boolean,
    ): FfmpegSide {
        val binary = ffmpegBinaryPath
        val executor = ffmpegExecutor
            ?: binary?.let { ProcessSuiteFfmpegExecutor }
        if (binary == null || executor == null) {
            val detail = ffmpegUnavailableReason
                ?: "no usable ffmpeg binary discovered (bundled debug, typed/picked, external files, /data/local/tmp, or PATH)"
            return FfmpegSide(
                samplesMs = emptyList(),
                checks = ffmpegUnavailableChecks(detail),
                failure = detail,
                stderrTail = null,
                outputBytes = null,
                argv = emptyList(),
            )
        }
        val samples = mutableListOf<Double>()
        var failure: String? = null
        var stderrTail: String? = null
        var lastOutput: File? = null
        var argv: List<String> = emptyList()
        var ranBinary: String? = null
        for (repeat in 0 until BenchmarkSuite.REPEATS) {
            if (isCancelled()) throw CancellationException("suite cancelled")
            val perRunDir = File(rowDir, "ffmpeg-repeat-$repeat")
            if (perRunDir.exists()) {
                failure = "per-run directory already exists (exclusive staging): $perRunDir"
                break
            }
            if (!perRunDir.mkdirs()) {
                failure = "cannot create per-run directory: $perRunDir"
                break
            }
            val output = File(perRunDir, "out.${row.outputExtension}")
            // Argv arrays only: the binary comes from discovery/picker state,
            // the input/output paths from generated fixtures and this runner.
            val args = suiteFfmpegArgs(row, inputFiles, perRunDir, output)
            argv = args
            // Verify the binary BEFORE the timer starts: the check hashes the
            // whole file and must never count as conversion time. A replaced
            // binary is refused, never executed. Production always supplies the
            // identity with a valid tool (null only in tests without a binary).
            if (ffmpegIdentity != null && !FfmpegIdentity.matches(File(binary), ffmpegIdentity)) {
                failure = "ffmpeg binary changed since it was probed; refusing to execute it: $binary"
                stderrTail = failure
                break
            }
            try {
                val started = clock()
                val result = executor.run(binary, args, ffmpegTimeoutMs)
                // Only after the child actually launched: a refused/failed
                // start must not export a binary path that never ran. Timeouts
                // return normally (timedOut result), so they keep the metadata.
                ranBinary = binary
                val elapsedMs = (clock() - started) / 1_000_000.0
                when {
                    result.timedOut -> {
                        failure = "ffmpeg timed out after ${ffmpegTimeoutMs / 1000} s"
                        stderrTail = result.output
                        break
                    }

                    !result.succeeded -> {
                        failure = "ffmpeg exited with code ${result.exitCode}"
                        stderrTail = result.output
                        break
                    }

                    else -> {
                        samples += elapsedMs
                        lastOutput = if (row.extractFrames) perRunDir else output
                    }
                }
            } catch (cancelled: CancellationException) {
                // FfmpegProcess destroys the child when the wait is cancelled;
                // the exception propagates and the suite unwinds.
                throw cancelled
            } catch (toolFailure: BenchmarkToolException) {
                failure = toolFailure.message ?: toolFailure.toString()
                stderrTail = failure
                break
            } catch (runFailure: Exception) {
                failure = runFailure.message ?: runFailure.toString()
                stderrTail = failure
                break
            }
        }

        val checks = mutableListOf<ValidationCheck>()
        if (failure == null) {
            checks += ValidationCheck("ffmpeg exit code 0", passed = true, detail = binary)
        } else {
            checks += ValidationCheck("ffmpeg run", passed = false, detail = failure)
        }
        val output = lastOutput
        if (failure == null && output != null) {
            try {
                checks += validator.validateFfmpeg(row, output, rowDir, isCancelled)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (validationFailure: Exception) {
                checks += ValidationCheck(
                    "ffmpeg output validation",
                    passed = false,
                    detail = validationFailure.message ?: validationFailure.toString(),
                )
            }
        }
        val outputBytes = output?.let { file ->
            if (file.isDirectory) {
                file.walkTopDown().filter { it.isFile }.sumOf { it.length() }
            } else if (file.isFile) {
                file.length()
            } else {
                null
            }
        }
        return FfmpegSide(
            binaryPath = ranBinary,
            samplesMs = samples,
            checks = checks,
            failure = failure,
            stderrTail = stderrTail,
            outputBytes = outputBytes,
            argv = argv,
        )
    }
}
