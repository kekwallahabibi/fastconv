package com.fastconv.android.ui.benchmark

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.fastconv.android.FastconvEngine

/**
 * Debug implementation of the benchmark seam, registered through
 * `src/debug/resources/META-INF/services/com.fastconv.android.ui.benchmark.BenchmarkFeature`.
 *
 * It owns the whole debug-only feature: the ViewModel-backed screen here,
 * on-device fixture generation in [BenchmarkFixtures], the interleaved runner
 * in [BenchmarkRunner] and the validation in [BenchmarkValidator].
 */
class DebugBenchmarkFeature : BenchmarkFeature {

    @Composable
    override fun BenchmarkScreen(engine: FastconvEngine, onBack: () -> Unit) {
        val context = LocalContext.current
        val viewModel: BenchmarkViewModel = viewModel(
            factory = BenchmarkViewModel.factory(context, engine),
        )
        val state by viewModel.state.collectAsStateWithLifecycle()
        BenchmarkScreenContent(
            state = state,
            onSelectFixture = viewModel::selectFixture,
            onSelectPreset = viewModel::selectPreset,
            onSelectMode = viewModel::selectMode,
            onWarmupDelta = viewModel::adjustWarmup,
            onRepeatsDelta = viewModel::adjustRepeats,
            onFfmpegPathChange = viewModel::setFfmpegPathInput,
            onFfmpegPathPicked = viewModel::setFfmpegPathFromPicker,
            onRefreshFfmpeg = viewModel::refreshFfmpeg,
            onRun = viewModel::run,
            onRunSuite = viewModel::runSuite,
            onSelectSuiteSource = viewModel::selectSuiteSource,
            onCancel = viewModel::cancel,
            onBack = onBack,
        )
    }
}
