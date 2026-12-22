package com.fastconv.android.ui.benchmark

import android.content.Context
import android.os.Build
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.security.NoSuchAlgorithmException
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext

/** Where a located tool came from; every hit is labelled in the UI and report. */
enum class FfmpegSource { USER_INPUT, EXTERNAL_FILES, BUNDLED_LIB, TMP, PATH_LOOKUP }

/** Version token ("n9.1") from a full "ffmpeg version ..." line, or null. */
fun ffmpegVersionToken(versionLine: String?): String? {
    val line = versionLine ?: return null
    // Require the delimiter: "contains(marker)" alone also matches
    // "ffmpeg version" or "ffmpeg versioning", and substringAfter would then
    // return the whole line as a bogus token.
    return FFMPEG_VERSION_TOKEN.find(line)?.groupValues?.get(1)?.takeIf { it.isNotEmpty() }
}

private val FFMPEG_VERSION_TOKEN = Regex("""ffmpeg version (\S+)""")

/**
 * Provenance label shared by the report text (the UI has localized
 * equivalents): a bundled binary is named with the version its probe
 * actually printed, every other source is a user-supplied binary. Release
 * builds never reach this code (it lives in `src/debug`) and never bundle
 * ffmpeg; reports state that separately instead of labelling a binary.
 */
fun ffmpegProvenanceLabel(source: FfmpegSource, versionLine: String?): String = when (source) {
    FfmpegSource.BUNDLED_LIB -> {
        val token = ffmpegVersionToken(versionLine)
        if (token != null) "bundled (debug build, ffmpeg $token)" else "bundled (debug build)"
    }
    FfmpegSource.USER_INPUT, FfmpegSource.EXTERNAL_FILES,
    FfmpegSource.TMP, FfmpegSource.PATH_LOOKUP -> "user-supplied"
}

/** A located executable plus its provenance. */
data class FfmpegTool(
    val path: String,
    val source: FfmpegSource,
    /** Byte identity captured by the version probe; null when it was not probed. */
    val identity: FfmpegBinaryIdentity? = null,
)

/**
 * True for locations whose contents the app does not exclusively control
 * (app external files, process PATH): the `-version` probe executes whatever
 * binary sits there, so it waits for an explicit run action (R-ANDROID-06).
 */
val FfmpegSource.probeNeedsExplicitRun: Boolean
    get() = this == FfmpegSource.EXTERNAL_FILES || this == FfmpegSource.PATH_LOOKUP

/**
 * Whether a candidate's `-version` probe (an exec) may run during a lookup
 * that was not triggered by an explicit run action. [restoredUserPath] marks
 * a picker path restored from persistence: nobody chose it in this session,
 * so it is treated like the other app-data locations until the user acts.
 */
fun FfmpegSource.mayProbeBeforeExplicitRun(restoredUserPath: Boolean): Boolean = when (this) {
    FfmpegSource.USER_INPUT -> !restoredUserPath
    FfmpegSource.EXTERNAL_FILES, FfmpegSource.PATH_LOOKUP -> false
    FfmpegSource.BUNDLED_LIB, FfmpegSource.TMP -> true
}

/**
 * Byte identity of the binary that passed the version probe: length,
 * last-modified and SHA-256. Execution re-checks it, so a binary replaced
 * between discovery and the run is refused instead of executed.
 */
data class FfmpegBinaryIdentity(
    val length: Long,
    val lastModifiedMs: Long,
    val sha256: String,
)

/** Captures and re-verifies [FfmpegBinaryIdentity]; pure JVM, host-tested. */
object FfmpegIdentity {
    const val ALGORITHM: String = "SHA-256"
    private const val BUFFER_BYTES: Int = 64 * 1024

    /** Identity of [file], or null when it cannot be read. */
    fun of(file: File): FfmpegBinaryIdentity? {
        if (!file.isFile) return null
        return try {
            val digest = MessageDigest.getInstance(ALGORITHM)
            file.inputStream().use { stream ->
                val buffer = ByteArray(BUFFER_BYTES)
                while (true) {
                    val read = stream.read(buffer)
                    if (read < 0) break
                    digest.update(buffer, 0, read)
                }
            }
            FfmpegBinaryIdentity(
                length = file.length(),
                lastModifiedMs = file.lastModified(),
                sha256 = digest.digest().joinToString("") { byte ->
                    byte.toInt().and(0xFF).toString(16).padStart(2, '0')
                },
            )
        } catch (failure: IOException) {
            null
        } catch (failure: NoSuchAlgorithmException) {
            null
        }
    }

    /**
     * True only when [file] still is the accepted binary: cheap metadata
     * match first, then the digest (an attacker can preserve metadata but
     * not the digest of a different payload).
     */
    fun matches(file: File, identity: FfmpegBinaryIdentity?): Boolean {
        if (identity == null || !file.isFile) return false
        if (file.length() != identity.length) return false
        if (file.lastModified() != identity.lastModifiedMs) return false
        return of(file)?.sha256 == identity.sha256
    }

    /** A probe result plus the identity it is valid for; null probe means "changed during probe". */
    data class StableProbe(val probe: FfmpegVersionProbe?, val identity: FfmpegBinaryIdentity?)

    /**
     * Runs [probe] between two identity captures of [file]: the result is
     * accepted only when the binary did not change, so a replacement during
     * the probe can never acquire the accepted identity.
     */
    suspend fun stableProbe(
        file: File,
        probe: suspend () -> FfmpegVersionProbe,
    ): StableProbe {
        val before = of(file)
        val result = probe()
        val unchanged = before != null && matches(file, before)
        return if (unchanged) {
            StableProbe(result, before)
        } else {
            StableProbe(
                FfmpegVersionProbe.Threw("ffmpeg binary changed during the version probe"),
                null,
            )
        }
    }
}

/**
 * Why one candidate path is or is not usable. Sealed so the setup card and the
 * run gating have to handle every state instead of a nullable tool; the data
 * variants keep the offending detail (and version line when one was read) for
 * the UI and the report.
 */
sealed interface FfmpegSetupState {
    /** Human-readable explanation; the debug UI shows it verbatim like the report. */
    val detail: String

    /** First "ffmpeg version ..." line when the probe produced one. */
    val versionLine: String?

    /** Probe passed: a file, executable, matching ABI and a real `ffmpeg -version` line. */
    data class Valid(override val versionLine: String) : FfmpegSetupState {
        override val detail: String get() = versionLine
    }

    /** No file at the path (missing, or a directory). */
    data class NotFound(override val detail: String) : FfmpegSetupState {
        override val versionLine: String? get() = null
    }

    /** A file, but the process could not exec it. */
    data class NotExecutable(override val detail: String) : FfmpegSetupState {
        override val versionLine: String? get() = null
    }

    /** ELF header unreadable, not ELF, or an ABI the device does not support. */
    data class WrongAbi(override val detail: String) : FfmpegSetupState {
        override val versionLine: String? get() = null
    }

    /** Executable with the right ABI, but `ffmpeg -version` failed or printed no version. */
    data class VersionFailed(
        override val detail: String,
        override val versionLine: String? = null,
    ) : FfmpegSetupState

    /**
     * File, exec bit and ABI are fine, but the `-version` probe (an exec) was
     * deferred to an explicit run action (R-ANDROID-06). Distinct from
     * [VersionFailed] so the UI can offer Run instead of "unavailable".
     */
    data class NotProbed(override val detail: String) : FfmpegSetupState {
        override val versionLine: String? get() = null
    }
}

/** One searched candidate with its verdict; the UI can explain every rejected path. */
data class FfmpegCandidateStatus(
    val candidate: FfmpegCandidate,
    val state: FfmpegSetupState,
) {
    val path: String get() = candidate.path
    val source: FfmpegSource get() = candidate.source
    val detail: String get() = state.detail
    val versionLine: String? get() = state.versionLine
    val valid: Boolean get() = state is FfmpegSetupState.Valid
}

/** Result of the documented search; [tool] null means "blocking error card". */
data class FfmpegLookup(
    val tool: FfmpegTool?,
    val ffprobe: FfmpegTool?,
    val notes: List<String>,
    /** Every searched candidate with why it was accepted or rejected. */
    val candidateStatuses: List<FfmpegCandidateStatus> = emptyList(),
) {
    /** The accepted candidate, if any. */
    val validStatus: FfmpegCandidateStatus? get() = candidateStatuses.firstOrNull { it.valid }

    /**
     * A candidate whose cheap gates passed but whose version probe waits for
     * an explicit run action; Run may still validate it (R-ANDROID-06).
     */
    val deferredStatus: FfmpegCandidateStatus?
        get() = candidateStatuses.firstOrNull { it.state is FfmpegSetupState.NotProbed }

    /**
     * The state the setup card explains: the accepted tool, else the typed
     * path (that is what the user can fix), else the first searched candidate.
     */
    val primaryStatus: FfmpegCandidateStatus?
        get() = validStatus
            ?: candidateStatuses.firstOrNull { it.source == FfmpegSource.USER_INPUT }
            ?: candidateStatuses.firstOrNull()
}

/** What the ELF header says about the binary's ABI; pure so it is host-JVM tested. */
sealed interface ElfAbiResult {
    /** e_machine mapped to an Android ABI name. */
    data class Known(val abi: String, val machine: Int) : ElfAbiResult

    data class UnknownMachine(val machine: Int) : ElfAbiResult

    data object NotElf : ElfAbiResult

    data object TooShort : ElfAbiResult

    /** Big-endian ELF: every Android ABI is little-endian, so e_machine is not byte-swapped. */
    data object UnsupportedEndianness : ElfAbiResult

    data class Unreadable(val message: String) : ElfAbiResult
}

/**
 * Minimal ELF ABI reader: magic 0x7F "ELF", then e_machine (u16 at offset 18).
 *
 * Android ABIs are little-endian, so e_machine is decoded little-endian and a
 * big-endian ELF (EI_DATA != 1) is rejected instead of being misread.
 */
object ElfAbi {
    const val EI_DATA_OFFSET: Int = 5
    const val ELF_DATA_LITTLE_ENDIAN: Int = 1
    const val E_MACHINE_OFFSET: Int = 18
    const val MIN_HEADER_BYTES: Int = E_MACHINE_OFFSET + 2
    const val EM_ARM64: Int = 0xB7
    const val EM_X86_64: Int = 0x3E
    const val EM_ARM: Int = 0x28
    const val EM_386: Int = 0x03

    private const val MAGIC_0 = 0x7F
    private const val MAGIC_1 = 0x45 // 'E'
    private const val MAGIC_2 = 0x4C // 'L'
    private const val MAGIC_3 = 0x46 // 'F'

    /** Android ABI name for an ELF e_machine value, or null when it is not one. */
    fun abiName(machine: Int): String? = when (machine) {
        EM_ARM64 -> "arm64-v8a"
        EM_X86_64 -> "x86_64"
        EM_ARM -> "armeabi-v7a"
        EM_386 -> "x86"
        else -> null
    }

    fun parse(header: ByteArray): ElfAbiResult {
        val magic = header.size >= 4 &&
            header[0].toInt() and 0xFF == MAGIC_0 &&
            header[1].toInt() and 0xFF == MAGIC_1 &&
            header[2].toInt() and 0xFF == MAGIC_2 &&
            header[3].toInt() and 0xFF == MAGIC_3
        if (!magic) return ElfAbiResult.NotElf
        if (header.size < MIN_HEADER_BYTES) return ElfAbiResult.TooShort
        if (header[EI_DATA_OFFSET].toInt() and 0xFF != ELF_DATA_LITTLE_ENDIAN) {
            return ElfAbiResult.UnsupportedEndianness
        }
        val machine = (header[E_MACHINE_OFFSET].toInt() and 0xFF) or
            ((header[E_MACHINE_OFFSET + 1].toInt() and 0xFF) shl 8)
        val abi = abiName(machine) ?: return ElfAbiResult.UnknownMachine(machine)
        return ElfAbiResult.Known(abi, machine)
    }
}

/** Outcome of `ffmpeg -version`, modelled so [FfmpegDetection] stays pure. */
sealed interface FfmpegVersionProbe {
    data class Success(val output: String) : FfmpegVersionProbe

    data class Failed(val exitCode: Int, val output: String) : FfmpegVersionProbe

    data class TimedOut(val output: String) : FfmpegVersionProbe

    /** The process could not start (missing, not executable, exec format error, ...). */
    data class Threw(val message: String) : FfmpegVersionProbe
}

/**
 * Pure mapping from what was observed on device to an [FfmpegSetupState].
 *
 * The production [FfmpegLocator] does the I/O (file checks, ELF header,
 * `--version` probe); every decision is made here so the whole state machine is
 * unit-tested on the host JVM without Android framework classes.
 */
object FfmpegDetection {
    const val VERSION_MARKER: String = "ffmpeg version"

    fun classify(
        exists: Boolean,
        executable: Boolean,
        elfAbi: ElfAbiResult?,
        versionResult: FfmpegVersionProbe?,
        supportedAbis: List<String>,
    ): FfmpegSetupState {
        if (!exists) return FfmpegSetupState.NotFound("no file at this path")
        if (!executable) {
            return FfmpegSetupState.NotExecutable("file exists but is not executable (chmod 755?)")
        }
        val expected = abiLabel(supportedAbis)
        when (elfAbi) {
            null -> return FfmpegSetupState.WrongAbi("could not inspect the ELF header; device needs $expected")
            ElfAbiResult.NotElf -> return FfmpegSetupState.WrongAbi("not an ELF binary; device needs $expected")
            ElfAbiResult.TooShort ->
                return FfmpegSetupState.WrongAbi("ELF header too short to read the ABI; device needs $expected")
            ElfAbiResult.UnsupportedEndianness ->
                return FfmpegSetupState.WrongAbi(
                    "big-endian ELF; Android ABIs are little-endian, device needs $expected",
                )
            is ElfAbiResult.Unreadable ->
                return FfmpegSetupState.WrongAbi("cannot read the ELF header (${elfAbi.message}); device needs $expected")
            is ElfAbiResult.UnknownMachine -> return FfmpegSetupState.WrongAbi(
                "ELF machine 0x${elfAbi.machine.toString(16).uppercase()} is not an Android ABI; device needs $expected",
            )
            is ElfAbiResult.Known -> if (elfAbi.abi !in supportedAbis) {
                return FfmpegSetupState.WrongAbi("binary is ${elfAbi.abi}, device needs $expected")
            }
        }
        return when (versionResult) {
            // Gates passed but the probe was deferred: not a failure, and an
            // explicit run may still validate this binary.
            null -> FfmpegSetupState.NotProbed("ffmpeg -version not probed yet; it runs on an explicit run action")
            is FfmpegVersionProbe.Success -> {
                val line = versionLine(versionResult.output)
                if (line == null) {
                    FfmpegSetupState.VersionFailed("output has no \"$VERSION_MARKER\" line")
                } else {
                    FfmpegSetupState.Valid(versionLine = line)
                }
            }
            is FfmpegVersionProbe.Failed -> FfmpegSetupState.VersionFailed(
                "ffmpeg -version exited with code ${versionResult.exitCode}",
                versionLine(versionResult.output),
            )
            is FfmpegVersionProbe.TimedOut -> FfmpegSetupState.VersionFailed(
                "ffmpeg -version timed out",
                versionLine(versionResult.output),
            )
            is FfmpegVersionProbe.Threw ->
                FfmpegSetupState.VersionFailed("ffmpeg -version could not run: ${versionResult.message}")
        }
    }

    /** First line containing the version marker; the UI and report show it verbatim. */
    fun versionLine(output: String): String? =
        output.lineSequence().firstOrNull { it.contains(VERSION_MARKER) }?.trim()?.takeIf { it.isNotEmpty() }

    /** "arm64-v8a/armeabi-v7a" for a device's supported ABIs; used in every ABI detail. */
    fun abiLabel(supportedAbis: List<String>): String =
        if (supportedAbis.isEmpty()) "an unknown ABI" else supportedAbis.joinToString("/")

    /** First valid candidate wins; every candidate keeps its verdict. */
    fun firstValid(statuses: List<FfmpegCandidateStatus>): FfmpegTool? =
        statuses.firstOrNull { it.valid }?.let { FfmpegTool(it.path, it.source) }
}

/** Thrown when a tool process cannot start or is killed by the timeout. */
class BenchmarkToolException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * Documented ffmpeg search order, first valid hit wins:
 * (a) the bundled debug binary in the app's native library directory
 * (`jniLibs/<abi>/libffmpeg.so`, staged by `scripts/build-debug-ffmpeg.sh`
 * for debug builds only), (b) the user-supplied path (typed, or picked
 * through the SAF picker and persisted), (c) `ffmpeg` in the app external
 * files directory, (d) `/data/local/tmp/ffmpeg`, (e) a `ffmpeg` found by
 * scanning the process `PATH`.
 *
 * This code lives in `src/debug`, so release builds contain no benchmark
 * menu and never bundle ffmpeg: there the bundled candidate simply does not
 * exist and only user-supplied discovery remains. In a debug build built
 * with `-PfastconvBundleFfmpeg=false` the staged file is absent too and the
 * bundled candidate is recorded as not found instead of silently winning.
 * Only the native library directory is guaranteed executable by the app on
 * API 29+ (W^X, R-ANDROID-06): an external-files or picked binary may be
 * rejected by the exec-bit/ELF/`-version` probes below and then surfaces as
 * a concrete per-candidate verdict instead of a silent skip. Pure so the
 * order is unit-tested.
 */
object FfmpegSearchOrder {
    const val TMP_FFMPEG: String = "/data/local/tmp/ffmpeg"

    /** Name of the optional bundled binary inside the native library directory. */
    const val BUNDLED_FFMPEG: String = "libffmpeg.so"

    /** Binary file name looked for in the external files directory and on PATH. */
    const val BINARY_NAME: String = "ffmpeg"

    fun candidates(
        userPath: String?,
        nativeLibPath: String?,
        tmpPath: String = TMP_FFMPEG,
        externalFilesPath: String? = null,
        pathFfmpegPath: String? = null,
    ): List<FfmpegCandidate> = listOfNotNull(
        nativeLibPath?.let { FfmpegCandidate(it, FfmpegSource.BUNDLED_LIB) },
        userPath?.trim()?.takeIf { it.isNotEmpty() }?.let { FfmpegCandidate(it, FfmpegSource.USER_INPUT) },
        externalFilesPath?.takeIf { it.isNotBlank() }?.let { FfmpegCandidate(it, FfmpegSource.EXTERNAL_FILES) },
        FfmpegCandidate(tmpPath, FfmpegSource.TMP),
        pathFfmpegPath?.takeIf { it.isNotBlank() }?.let { FfmpegCandidate(it, FfmpegSource.PATH_LOOKUP) },
    )

    /**
     * First executable `ffmpeg` file found scanning [pathEnv] (split on ':'),
     * or null. A non-executable file is skipped so a later usable PATH entry
     * still wins. Pure given the [isFile] probe so it is host-tested without
     * Android.
     */
    fun pathLookupCandidate(
        pathEnv: String?,
        isFile: (String) -> Boolean = { defaultIsExecutableFile(it) },
    ): String? {
        if (pathEnv.isNullOrBlank()) return null
        return pathEnv.split(':')
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .map { File(it, BINARY_NAME).absolutePath }
            .firstOrNull(isFile)
    }

    private fun defaultIsExecutableFile(path: String): Boolean =
        File(path).let { it.isFile && it.canExecute() }
}

data class FfmpegCandidate(val path: String, val source: FfmpegSource)

/**
 * Locates ffmpeg/ffprobe on the device.
 *
 * A bundled debug binary is optional: drop it at
 * `src/debug/jniLibs/<abi>/libffmpeg.so` and the debug manifest's
 * `extractNativeLibs` makes the platform unpack it into the native library
 * directory, the one app-owned location Android allows to execute on API 29+.
 * Nothing is cached in app data, so a rebuilt APK always wins.
 *
 * ffprobe is accepted only from the same directory as the selected ffmpeg, so
 * a probe from another install can never validate this run's outputs.
 */
class FfmpegLocator(private val context: Context) {

    /**
     * Locates a usable ffmpeg. Suspend so the `-version` probe stays in the
     * caller's cancellation context; callers run it on Dispatchers.IO.
     *
     * [probeUnverifiedSources] is the explicit run action: it allows the
     * `-version` probe (an exec) of any candidate, including app external
     * files and process PATH. Without it, [FfmpegSource.mayProbeBeforeExplicitRun]
     * decides per source - a restored picker path is not probed on screen
     * load, and app-data/PATH candidates are only listed with their
     * file/exec-bit/ABI verdict (R-ANDROID-06: no passive exec of app-data
     * binaries). A path the user typed or picked in this session is explicit.
     */
    suspend fun locate(
        userPath: String?,
        probeUnverifiedSources: Boolean = false,
        restoredUserPath: Boolean = false,
    ): FfmpegLookup {
        val notes = mutableListOf<String>()
        val candidates = FfmpegSearchOrder.candidates(
            userPath = userPath,
            nativeLibPath = bundledFfmpegPath(),
            externalFilesPath = externalFilesFfmpegPath(),
            pathFfmpegPath = FfmpegSearchOrder.pathLookupCandidate(System.getenv("PATH")),
        )
        // Search order is authoritative: stop after the first VALID candidate so
        // locate() costs at most one version probe. Rejected entries stay recorded.
        var acceptedIdentity: FfmpegBinaryIdentity? = null
        val statuses = buildList {
            for (candidate in candidates) {
                val mayProbe = probeUnverifiedSources ||
                    candidate.source.mayProbeBeforeExplicitRun(restoredUserPath)
                val inspection = inspect(candidate.path, mayProbe)
                val status = FfmpegCandidateStatus(candidate, inspection.state)
                add(status)
                if (status.valid) {
                    acceptedIdentity = inspection.identity
                    break
                }
            }
        }
        // Bind the identity captured AROUND the probe (not after it) so
        // execution can refuse a replacement between probe and run (TOCTOU).
        val tool = FfmpegDetection.firstValid(statuses)?.copy(identity = acceptedIdentity)
        val ffprobe = tool?.let { probeBeside(it) }
        if (tool == null) {
            notes += "no usable ffmpeg found in: ${candidates.joinToString(", ") { it.path }}"
            statuses.forEach { notes += "${it.path} [${it.source}]: ${it.detail}" }
        }
        return FfmpegLookup(tool = tool, ffprobe = ffprobe, notes = notes, candidateStatuses = statuses)
    }

    /** One candidate's verdict plus the identity it is valid for (null when not probed). */
    private data class Inspection(val state: FfmpegSetupState, val identity: FfmpegBinaryIdentity?)

    /**
     * I/O for one candidate; the verdict itself is [FfmpegDetection.classify].
     * The version probe only runs once the cheap gates (file, exec bit, ABI)
     * passed - spawning a binary the kernel would reject is pointless - and it
     * is bracketed by identity captures so a binary replaced during the probe
     * is rejected instead of being accepted with the new file's identity.
     */
    private suspend fun inspect(path: String, mayProbeVersion: Boolean): Inspection {
        val file = File(path)
        val exists = file.isFile
        val executable = exists && file.canExecute()
        val elf = if (exists) readElf(file) else null
        val abis = supportedAbis()
        if (!mayProbeVersion || !executable || elf !is ElfAbiResult.Known || elf.abi !in abis) {
            return Inspection(
                state = FfmpegDetection.classify(
                    exists = exists,
                    executable = executable,
                    elfAbi = elf,
                    versionResult = null,
                    supportedAbis = abis,
                ),
                identity = null,
            )
        }
        val stable = FfmpegIdentity.stableProbe(file) { probeVersion(path) }
        return Inspection(
            state = FfmpegDetection.classify(
                exists = exists,
                executable = executable,
                elfAbi = elf,
                versionResult = stable.probe,
                supportedAbis = abis,
            ),
            identity = stable.identity,
        )
    }

    private fun supportedAbis(): List<String> = Build.SUPPORTED_ABIS.toList()

    private fun readElf(file: File): ElfAbiResult = try {
        file.inputStream().use { stream ->
            val header = ByteArray(ELF_HEADER_BYTES)
            var total = 0
            // InputStream.read may return fewer bytes than requested; a short
            // read would misclassify a valid ELF as TooShort.
            while (total < header.size) {
                val read = stream.read(header, total, header.size - total)
                if (read < 0) break
                total += read
            }
            ElfAbi.parse(header.copyOf(total))
        }
    } catch (failure: IOException) {
        ElfAbiResult.Unreadable(failure.message ?: failure.toString())
    }

    /**
     * Runs `ffmpeg -version` with a short timeout in the caller's context, so
     * cancelling the benchmark interrupts the wait and destroys the child.
     */
    private suspend fun probeVersion(path: String): FfmpegVersionProbe {
        val result = try {
            FfmpegProcess(path, VERSION_TIMEOUT_MS, outputRetention = OutputRetention.HEAD)
                .run(listOf("-version"))
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: BenchmarkToolException) {
            return FfmpegVersionProbe.Threw(failure.message ?: failure.toString())
        } catch (failure: Exception) {
            // Any other throw (e.g. SecurityException from ProcessBuilder) is
            // still a probe verdict shown in the card, never a silent crash.
            return FfmpegVersionProbe.Threw(failure.message ?: failure.toString())
        }
        return when {
            result.timedOut -> FfmpegVersionProbe.TimedOut(result.output)
            result.exitCode != 0 -> FfmpegVersionProbe.Failed(result.exitCode, result.output)
            else -> FfmpegVersionProbe.Success(result.output)
        }
    }

    /** `ffmpeg` inside the app external files directory, or null when unavailable. */
    private fun externalFilesFfmpegPath(): String? {
        val dir = try {
            context.getExternalFilesDir(null)
        } catch (failure: RuntimeException) {
            null
        } ?: return null
        return File(dir, FfmpegSearchOrder.BINARY_NAME).absolutePath
    }

    /** `nativeLibraryDir/libffmpeg.so`, or null when the platform did not extract libs. */
    private fun bundledFfmpegPath(): String? {
        val dir = context.applicationInfo.nativeLibraryDir ?: return null
        if (dir.isEmpty()) return null
        return File(dir, FfmpegSearchOrder.BUNDLED_FFMPEG).absolutePath
    }

    /** ffprobe next to the selected ffmpeg only, plain or `lib`-prefixed. */
    private fun probeBeside(ffmpeg: FfmpegTool): FfmpegTool? {
        val dir = File(ffmpeg.path).parentFile ?: return null
        val probe = listOf("ffprobe", "libffprobe.so")
            .map { File(dir, it) }
            .firstOrNull { isExecutableFile(it.absolutePath) }
            ?: return null
        // Same byte identity the ffmpeg side gets: MediaProbe re-verifies it
        // before executing the probe, so a swap after discovery is refused.
        return FfmpegTool(probe.absolutePath, ffmpeg.source, FfmpegIdentity.of(probe))
    }

    private fun isExecutableFile(path: String): Boolean {
        val file = File(path)
        return file.isFile && file.canExecute()
    }

    companion object {
        /** `-version` answers instantly or not at all; 10 s keeps a hung binary from freezing the screen. */
        const val VERSION_TIMEOUT_MS: Long = 10_000L

        private const val ELF_HEADER_BYTES = 64
    }
}

/** Exit status and capped merged output of one ffmpeg invocation. */
data class FfmpegResult(val exitCode: Int, val output: String, val timedOut: Boolean) {
    val succeeded: Boolean get() = exitCode == 0 && !timedOut
}

/** Which end of an over-long process output survives the cap: the head (version) or the tail (errors). */
enum class OutputRetention { HEAD, TAIL }

/**
 * Runs ffmpeg through [ProcessBuilder] with an argv list (never a shell
 * string), merged stderr, a drainer thread and a hard timeout. Cancellation
 * interrupts the wait and the finally block destroys the child process.
 */
class FfmpegProcess(
    private val binary: String,
    private val timeoutMs: Long = DEFAULT_TIMEOUT_MS,
    private val outputRetention: OutputRetention = OutputRetention.TAIL,
) {

    suspend fun run(args: List<String>): FfmpegResult = withContext(Dispatchers.IO) {
        val process = try {
            ProcessBuilder(listOf(binary) + args)
                .redirectErrorStream(true)
                .start()
        } catch (failure: IOException) {
            throw BenchmarkToolException("could not start $binary: ${failure.message}", failure)
        }
        try {
            // The drainer keeps only a bounded output window, and every
            // read/write of it is synchronized: a drainer that outlives the
            // join must never be read concurrently (StringBuilder is not
            // thread-safe).
            val output = StringBuilder()
            val outputLock = Any()
            val drainer = thread(name = "benchmark-ffmpeg-drainer", isDaemon = true) {
                process.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        synchronized(outputLock) {
                            when (outputRetention) {
                                // Version probes need the first lines
                                // (ffmpeg prints its version before the build
                                // configuration); diagnostics need the last.
                                OutputRetention.HEAD -> {
                                    val room = MAX_OUTPUT_CHARS - output.length
                                    if (room > 0) output.appendLine(line.take(room))
                                }

                                OutputRetention.TAIL -> {
                                    output.appendLine(line)
                                    val excess = output.length - MAX_OUTPUT_CHARS
                                    if (excess > 0) output.delete(0, excess)
                                }
                            }
                        }
                    }
                }
            }
            val finished = runInterruptible { process.waitFor(timeoutMs, TimeUnit.MILLISECONDS) }
            val exitCode = if (finished) {
                process.exitValue()
            } else {
                process.destroyForcibly()
                process.waitFor(KILL_GRACE_MS, TimeUnit.MILLISECONDS)
                TIMEOUT_EXIT_CODE
            }
            // A drainer that outlives the join is left running: the bounded,
            // synchronized tail we have is still useful, waiting forever is not.
            drainer.join(DRAIN_JOIN_MS)
            FfmpegResult(
                exitCode = exitCode,
                output = synchronized(outputLock) { output.toString() },
                timedOut = !finished,
            )
        } finally {
            if (process.isAlive) process.destroyForcibly()
        }
    }

    companion object {
        const val DEFAULT_TIMEOUT_MS: Long = 120_000
        private const val KILL_GRACE_MS = 2_000L
        private const val DRAIN_JOIN_MS = 2_000L
        private const val MAX_OUTPUT_CHARS = 8_000
        private const val TIMEOUT_EXIT_CODE = -1
    }
}
