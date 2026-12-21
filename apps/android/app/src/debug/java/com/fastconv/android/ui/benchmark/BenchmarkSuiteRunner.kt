package com.fastconv.android.ui.benchmark

import com.fastconv.android.ConversionObserver
import com.fastconv.android.FastconvEngine
import com.fastconv.android.FastconvFailure
import java.io.File
import kotlinx.coroutines.CancellationException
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
}

/**
 * Executes the one-click suite: every [BenchmarkSuite.all] row in order,
 * [BenchmarkSuite.REPEATS] timed repeats each, strictly sequentially (rows
 * never run in parallel, and the native pipeline mutex inside the engine
 * serializes against other conversions the same way). Timing wraps only the
 * conversion call; fixture generation and validation are outside it.
 *
 * A failed repeat stops that row's remaining repeats but never the suite:
 * the row records the failure and the next row runs. Cancellation is
 * checked between repeats and polled by the native observer during a call,
 * and is always rethrown as [CancellationException].
 */
class BenchmarkSuiteRunner(
    private val engine: FastconvEngine,
    private val budget: FfiResourceBudget,
    private val validator: SuiteRowValidator,
    private val clock: () -> Long = { System.nanoTime() },
    private val supported: (FastconvPlan) -> Boolean = { true },
) {

    suspend fun runSuite(
        inputs: Map<SuiteInput, File>,
        setupFailures: Map<SuiteInput, String>,
        outputDir: File,
        isCancelled: () -> Boolean,
        onRowStarted: (row: SuiteRow, index: Int, total: Int) -> Unit = { _, _, _ -> },
        onRowFinished: (result: SuiteRowResult) -> Unit = {},
    ): List<SuiteRowResult> {
        val results = mutableListOf<SuiteRowResult>()
        BenchmarkSuite.all.forEachIndexed { index, row ->
            if (isCancelled()) throw CancellationException("suite cancelled")
            onRowStarted(row, index, BenchmarkSuite.all.size)
            val result = runRow(row, inputs[row.input], setupFailures[row.input], outputDir, isCancelled)
            results += result
            onRowFinished(result)
        }
        return results
    }

    private suspend fun runRow(
        row: SuiteRow,
        input: File?,
        setupFailure: String?,
        outputDir: File,
        isCancelled: () -> Boolean,
    ): SuiteRowResult {
        if (input == null || !input.isFile) {
            val detail = setupFailure ?: "input fixture was not generated"
            return SuiteRowResult(
                rowId = row.id,
                samplesMs = emptyList(),
                checks = listOf(ValidationCheck("input fixture available", passed = false, detail = detail)),
                failure = detail,
            )
        }
        if (!supported(row.plan)) {
            val detail = "format not in this build's capabilities: ${row.plan.describe()}"
            return SuiteRowResult(
                rowId = row.id,
                samplesMs = emptyList(),
                checks = listOf(ValidationCheck("supported by this build", passed = false, detail = detail)),
                failure = detail,
            )
        }

        val samples = mutableListOf<Double>()
        var failure: String? = null
        var lastOutput: File? = null
        val rowDir = File(outputDir, row.id)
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
                runFastconvPlan(engine, row.plan, listOf(input), output, budget, observer)
                val elapsedMs = (clock() - started) / 1_000_000.0
                samples += elapsedMs
                lastOutput = output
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
        return SuiteRowResult(
            rowId = row.id,
            samplesMs = samples,
            outputBytes = output?.takeIf { it.isFile }?.length(),
            checks = checks,
            failure = failure,
        )
    }
}
