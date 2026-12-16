package com.fastconv.android.ui.benchmark

import androidx.compose.runtime.Composable
import com.fastconv.android.FastconvEngine
import java.util.ServiceConfigurationError
import java.util.ServiceLoader

/**
 * Debug-only benchmark seam.
 *
 * Main sources know only this interface: the implementation (fixtures,
 * runners, UI) lives in the debug source set and is discovered through
 * [BenchmarkFeatureRegistry]. Release builds ship neither an implementation
 * nor the debug resources, so the registry always resolves to null there.
 */
interface BenchmarkFeature {
    /**
     * The benchmark workspace. [engine] is the app's already-constructed
     * engine and [onBack] returns to the previous destination.
     */
    @Composable
    fun BenchmarkScreen(engine: FastconvEngine, onBack: () -> Unit)
}

/** Cached outcome of the [ServiceLoader] lookup. */
class BenchmarkFeatureLookup(
    val feature: BenchmarkFeature?,
    /** Failure detail for the placeholder; null when the lookup was merely empty. */
    val failure: String? = null,
)

/**
 * Resolves the debug implementation exactly once through [ServiceLoader]
 * (the service file lives in the debug source set) and caches it for the
 * process lifetime. A broken service configuration is reported as "absent"
 * instead of crashing the shell: the benchmark menu is optional tooling and
 * the navigation placeholder explains its absence.
 */
object BenchmarkFeatureRegistry {

    private val lookup: BenchmarkFeatureLookup by lazy { load() }

    val feature: BenchmarkFeature? get() = lookup.feature

    val unavailableReason: String? get() = lookup.failure

    private fun load(): BenchmarkFeatureLookup = try {
        BenchmarkFeatureLookup(feature = ServiceLoader.load(BenchmarkFeature::class.java).firstOrNull())
    } catch (configuration: ServiceConfigurationError) {
        // Malformed META-INF/services entry: optional tooling must not take the app down.
        BenchmarkFeatureLookup(feature = null, failure = configuration.message)
    } catch (failure: LinkageError) {
        // A provider whose class cannot be linked (missing dependency, wrong
        // ABI) is an Error, not an Exception; report it as absent too.
        BenchmarkFeatureLookup(feature = null, failure = failure.message)
    } catch (failure: Exception) {
        BenchmarkFeatureLookup(feature = null, failure = failure.message)
    }
}
