package com.fastconv.android

import android.content.ContentResolver
import android.content.Context
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import com.fastconv.android.data.CollisionStrategy
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import uniffi.fastconv_ffi.FfiMediaEndpoint
import uniffi.fastconv_ffi.FfiMediaInfo
import uniffi.fastconv_ffi.FfiResourceBudget
import java.io.File
import java.io.IOException
import java.util.Locale
import java.util.UUID

/**
 * Bridges Storage Access Framework documents to the native engine.
 *
 * Routing is a pure decision ([SafRoutingPolicy]); this class only carries it
 * out:
 * - direct descriptors stay open for the whole FFI call and are always closed
 *   in `finally` blocks, falling back to staging when a provider returns a
 *   non-seekable (pipe) descriptor or a video-container audio source the FD
 *   path cannot decode;
 * - staged requests copy inputs into an exclusive app-cache transaction, watch
 *   the staging quota while native output is written, and write back only
 *   after the native call succeeded and only while the job is not cancelled;
 * - the target descriptor is opened `"rw"`, never `"rwt"`, so a rejected
 *   request cannot truncate the user's document before Rust validates it.
 */
class SafMediaBridge(
    private val context: Context,
    private val engine: FastconvEngine,
    private val stagingRoot: File = File(context.cacheDir, STAGING_DIRECTORY),
    private val maxStagedBytes: Long = DEFAULT_MAX_STAGED_BYTES,
    private val collisionStrategy: () -> CollisionStrategy = { CollisionStrategy.AUTO_NUMBER },
    private val newJobId: () -> String = { UUID.randomUUID().toString() },
) : ConversionMediaExecutor {

    private val resolver: ContentResolver get() = context.contentResolver

    /** Probes a document through its descriptor; probing never stages. */
    suspend fun probeMedia(source: MediaRef): FfiMediaInfo = withContext(Dispatchers.IO) {
        val uri = Uri.parse(source.uri)
        if (openDescriptor(uri, "r").use { isSeekable(it) }) {
            openDescriptor(uri, "r").use { descriptor ->
                engine.probeMedia(FfiMediaEndpoint.Fd(descriptor.fd, displayName(source, uri)))
            }
        } else {
            // A pipe cannot be probed through the FD boundary (it seeks to the
            // end first), so stage the stream and probe the path instead.
            val staged = stageProbeInput(uri)
            try {
                engine.probeMedia(FfiMediaEndpoint.Path(staged.absolutePath))
            } finally {
                staged.delete()
            }
        }
    }

    override suspend fun execute(
        request: ConversionRequest,
        budget: FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
    ): ConversionOutcome = withContext(Dispatchers.IO) {
        for (source in request.sources) {
            // Compare canonical file:// paths too: `dir/../out.png` or a
            // symlinked alias is the same document as the target.
            if (sameDocument(source.uri, request.target.uri)) {
                throw FastconvFailure.InvalidArgument(
                    "source and target must be different documents: ${request.target.uri}",
                )
            }
        }
        // Snapshot the collision strategy when the job starts: it is applied
        // at commit time, and a Settings change mid-conversion must not
        // retarget the running job's naming (or turn AUTO_NUMBER into an
        // overwrite of an existing output).
        val strategy = collisionStrategy()
        when (resolveDecision(request)) {
            IoRoutingDecision.DirectFd ->
                executeDirect(request, budget, observer, onPhase)
            IoRoutingDecision.StagedFile ->
                executeStagedFile(request, budget, observer, onPhase, strategy)
            IoRoutingDecision.StagedDirectory ->
                executeStagedDirectory(request, budget, observer, onPhase, strategy)
            IoRoutingDecision.StagedMultiInput ->
                executeStagedMultiInput(request, budget, observer, onPhase, strategy)
        }
    }

    /**
     * Refines the pure routing decision with facts only the descriptor knows:
     * non-seekable sources and video-container audio must go through staging.
     */
    private suspend fun resolveDecision(request: ConversionRequest): IoRoutingDecision {
        val decision = SafRoutingPolicy.decideTargetAware(request)
        if (decision != IoRoutingDecision.DirectFd) return decision
        val source = request.sources.first()
        val uri = Uri.parse(source.uri)
        if (!openDescriptor(uri, "r").use { isSeekable(it) }) {
            return IoRoutingDecision.StagedFile
        }
        if (request is ConversionRequest.ConvertAudio) {
            val kind = try {
                probeMedia(source).kind
            } catch (failure: FastconvFailure) {
                return IoRoutingDecision.StagedFile
            }
            // The FD audio path rejects audio demuxed from a video container;
            // the path pipeline supports it.
            if (kind == "video") return IoRoutingDecision.StagedFile
        }
        return decision
    }

    private suspend fun executeDirect(
        request: ConversionRequest,
        budget: FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
    ): ConversionOutcome {
        onPhase(ExecutionPhase.RUNNING)
        val sourceRef = request.sources.first()
        val sourceUri = Uri.parse(sourceRef.uri)
        val targetUri = Uri.parse(request.target.uri)
        return openDescriptor(sourceUri, "r").use { sourceDescriptor ->
            openDescriptor(targetUri, "rw").use { targetDescriptor ->
                val sourceSize = sourceDescriptor.statSize.takeIf { it >= 0L }
                val message = callNative(
                    request = request,
                    sourceEndpoint = FfiMediaEndpoint.Fd(
                        sourceDescriptor.fd,
                        displayName(sourceRef, sourceUri),
                    ),
                    targetEndpoint = FfiMediaEndpoint.Fd(
                        targetDescriptor.fd,
                        displayName(request.target, targetUri),
                    ),
                    targetPath = null,
                    outputDir = null,
                    stackSources = null,
                    budget = budget,
                    observer = observer,
                )
                val outputSize = targetDescriptor.statSize.takeIf { it >= 0L }
                ConversionOutcome(
                    message = message,
                    outputUris = listOf(targetUri.toString()),
                    outputSizeBytes = outputSize,
                    sourceSizeBytes = sourceSize,
                )
            }
        }
    }

    private suspend fun executeStagedFile(
        request: ConversionRequest,
        budget: FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
        strategy: CollisionStrategy,
    ): ConversionOutcome {
        onPhase(ExecutionPhase.STAGING)
        val root = jobStagingRoot()
        return AtomicStagingTransaction(root, maxStagedBytes, observer::isCancelled).use { staging ->
            val source = request.sources.first()
            val input = staging.stageFile("input-${sanitizeDisplayName(source.displayName, "input")}")
            stageSource(staging, source, input)
            val output = staging.stageFile("output-${stagedOutputName(request)}")

            onPhase(ExecutionPhase.RUNNING)
            val quota = StagingQuotaGuard(root, maxStagedBytes)
            val message = callNativeWithQuota(quota, observer) { guarded ->
                callNative(
                    request = request,
                    sourceEndpoint = FfiMediaEndpoint.Path(input.absolutePath),
                    targetEndpoint = FfiMediaEndpoint.Path(output.absolutePath),
                    targetPath = null,
                    outputDir = null,
                    stackSources = null,
                    budget = budget,
                    observer = guarded,
                )
            }
            ensureNotCancelled(observer)

            onPhase(ExecutionPhase.COMMITTING)
            val targetUri = Uri.parse(request.target.uri)
            val targetName = targetDisplayName(request, targetUri)
            val mimeType = mimeTypeFor(formatOf(request), targetName)
            var written: WrittenDocument? = null
            staging.commit {
                written = SafTargetWriter(context, strategy, request.sources.map { it.uri }.toSet()).writeFile(
                    targetUri,
                    output,
                    targetName,
                    mimeType,
                    observer::isCancelled,
                )
            }
            ConversionOutcome(
                message = message,
                outputUris = listOfNotNull(written?.uri?.toString()),
                outputSizeBytes = written?.sizeBytes,
                sourceSizeBytes = input.length(),
                outputDisplayName = written?.displayName,
            )
        }
    }

    private suspend fun executeStagedDirectory(
        request: ConversionRequest,
        budget: FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
        strategy: CollisionStrategy,
    ): ConversionOutcome {
        onPhase(ExecutionPhase.STAGING)
        val root = jobStagingRoot()
        return AtomicStagingTransaction(root, maxStagedBytes, observer::isCancelled).use { staging ->
            val source = request.sources.first()
            val input = staging.stageFile("input-${sanitizeDisplayName(source.displayName, "input")}")
            stageSource(staging, source, input)
            val framesDirectory = staging.stageDirectory("frames")

            onPhase(ExecutionPhase.RUNNING)
            val quota = StagingQuotaGuard(root, maxStagedBytes)
            val message = callNativeWithQuota(quota, observer) { guarded ->
                callNative(
                    request = request,
                    sourceEndpoint = FfiMediaEndpoint.Path(input.absolutePath),
                    targetEndpoint = null,
                    targetPath = null,
                    outputDir = framesDirectory.absolutePath,
                    stackSources = null,
                    budget = budget,
                    observer = guarded,
                )
            }
            ensureNotCancelled(observer)

            onPhase(ExecutionPhase.COMMITTING)
            val frames = framesDirectory.listFiles()
                ?.filter { it.isFile }
                ?.sortedBy { it.name }
                .orEmpty()
            val format = formatOf(request)
            var written: List<WrittenDocument> = emptyList()
            staging.commit {
                written = SafTargetWriter(context, strategy, request.sources.map { it.uri }.toSet()).writeDirectory(
                    Uri.parse(request.target.uri),
                    frames,
                    { file -> mimeTypeFor(format, file.name) },
                    observer::isCancelled,
                )
            }
            ConversionOutcome(
                message = message,
                outputUris = written.map { it.uri.toString() },
                outputSizeBytes = written.sumOf { it.sizeBytes },
                sourceSizeBytes = input.length(),
                outputDisplayName = written.firstOrNull()?.displayName,
            )
        }
    }

    private suspend fun executeStagedMultiInput(
        request: ConversionRequest,
        budget: FfiResourceBudget,
        observer: ConversionObserver,
        onPhase: (ExecutionPhase) -> Unit,
        strategy: CollisionStrategy,
    ): ConversionOutcome {
        onPhase(ExecutionPhase.STAGING)
        val root = jobStagingRoot()
        return AtomicStagingTransaction(root, maxStagedBytes, observer::isCancelled).use { staging ->
            val stagedSources = request.sources.mapIndexed { index, source ->
                val file = staging.stageFile(
                    "input-$index-${sanitizeDisplayName(source.displayName, "input")}",
                )
                stageSource(staging, source, file)
                file.absolutePath
            }
            val output = staging.stageFile("output-${stagedOutputName(request)}")

            onPhase(ExecutionPhase.RUNNING)
            val quota = StagingQuotaGuard(root, maxStagedBytes)
            val message = callNativeWithQuota(quota, observer) { guarded ->
                callNative(
                    request = request,
                    sourceEndpoint = null,
                    targetEndpoint = null,
                    targetPath = output.absolutePath,
                    outputDir = null,
                    stackSources = stagedSources,
                    budget = budget,
                    observer = guarded,
                )
            }
            ensureNotCancelled(observer)

            onPhase(ExecutionPhase.COMMITTING)
            val targetUri = Uri.parse(request.target.uri)
            val targetName = targetDisplayName(request, targetUri)
            val mimeType = mimeTypeFor(formatOf(request), targetName)
            var written: WrittenDocument? = null
            staging.commit {
                written = SafTargetWriter(context, strategy, request.sources.map { it.uri }.toSet()).writeFile(
                    targetUri,
                    output,
                    targetName,
                    mimeType,
                    observer::isCancelled,
                )
            }
            ConversionOutcome(
                message = message,
                outputUris = listOfNotNull(written?.uri?.toString()),
                outputSizeBytes = written?.sizeBytes,
                sourceSizeBytes = stagedSources.sumOf { File(it).length() },
                outputDisplayName = written?.displayName,
            )
        }
    }

    /**
     * A collection/tree target has no document name of its own; derive one
     * from the request so MediaStore rows and tree children get a real name.
     */
    private fun targetDisplayName(request: ConversionRequest, targetUri: Uri): String =
        if (
            SafRoutingPolicy.isMediaStoreCollection(request.target.uri) ||
            SafRoutingPolicy.isTreeUri(request.target.uri)
        ) {
            stagedOutputName(request)
        } else {
            displayName(request.target, targetUri)
        }

    /**
     * Runs [block] with an observer that also enforces the staging quota, and
     * turns the resulting native cancellation into a staging-limit error when
     * the quota is what stopped it.
     */
    private suspend fun callNativeWithQuota(
        quota: StagingQuotaGuard,
        observer: ConversionObserver,
        block: suspend (ConversionObserver) -> String,
    ): String {
        val guarded = object : ConversionObserver {
            override fun onProgress(completed: ULong, total: ULong?) = observer.onProgress(completed, total)

            override fun isCancelled(): Boolean = observer.isCancelled() || quota.check()
        }
        val message = try {
            block(guarded)
        } catch (failure: FastconvFailure) {
            if (quota.isExceeded) throw StagingLimitExceededException(maxStagedBytes)
            throw failure
        }
        if (quota.isExceeded) throw StagingLimitExceededException(maxStagedBytes)
        return message
    }

    private suspend fun callNative(
        request: ConversionRequest,
        sourceEndpoint: FfiMediaEndpoint?,
        targetEndpoint: FfiMediaEndpoint?,
        targetPath: String?,
        outputDir: String?,
        stackSources: List<String>?,
        budget: FfiResourceBudget,
        observer: ConversionObserver?,
    ): String = when (request) {
        is ConversionRequest.ConvertImage -> engine.convertImage(
            source = requireEndpoint(sourceEndpoint, "source"),
            target = requireEndpoint(targetEndpoint, "target"),
            format = request.format,
            quality = request.quality,
            lossless = request.lossless,
            spatialFilter = request.spatialFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )
        is ConversionRequest.ConvertAudio -> engine.convertAudio(
            source = requireEndpoint(sourceEndpoint, "source"),
            target = requireEndpoint(targetEndpoint, "target"),
            // Forward the same canonical container routing uses: the native
            // parser accepts `wav`, not the `.wave`/`wave` aliases.
            format = SafRoutingPolicy.resolveAudioFormat(request),
            codec = request.codec,
            quality = request.quality,
            options = request.options?.toFfi(),
            audioFilter = request.audioFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )
        is ConversionRequest.RemuxVideo -> engine.remuxVideo(
            source = requireEndpoint(sourceEndpoint, "source"),
            target = requireEndpoint(targetEndpoint, "target"),
            format = request.format,
            budget = budget,
            observer = observer,
        )
        is ConversionRequest.TranscodeVideo -> engine.transcodeVideo(
            source = requireEndpoint(sourceEndpoint, "source"),
            target = requireEndpoint(targetEndpoint, "target"),
            format = request.format,
            vcodec = request.vcodec,
            acodec = request.acodec,
            quality = request.quality,
            vbitrate = request.vbitrate,
            backendName = request.backendName,
            hwdecode = request.hwdecode,
            videoOptions = request.videoOptions?.toFfi(),
            spatialFilter = request.spatialFilter?.toFfi(),
            temporalFilter = request.temporalFilter?.toFfi(),
            audioFilter = request.audioFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )
        is ConversionRequest.ExtractFrames -> engine.extractFrames(
            source = requireEndpoint(sourceEndpoint, "source"),
            outputDir = requireNotNull(outputDir) { "frame extraction requires an output directory" },
            format = request.format,
            quality = request.quality,
            every = request.every,
            fps = request.fps,
            start = request.start,
            end = request.end,
            spatialFilter = request.spatialFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )
        is ConversionRequest.StackImages -> engine.stackImages(
            sources = requireNotNull(stackSources) { "stacking requires staged sources" },
            target = requireNotNull(targetPath) { "stacking requires a target path" },
            fps = request.fps,
            format = request.format,
            vcodec = request.vcodec,
            quality = request.quality,
            loopCount = request.loopCount,
            backendName = request.backendName,
            spatialFilter = request.spatialFilter?.toFfi(),
            budget = budget,
            observer = observer,
        )
    }

    private fun stageSource(staging: AtomicStagingTransaction, source: MediaRef, target: File) {
        val uri = Uri.parse(source.uri)
        val input = resolver.openInputStream(uri)
            ?: throw IOException("cannot open input stream for $uri")
        input.use { staging.copyInto(it, target) }
    }

    private fun openDescriptor(uri: Uri, mode: String): ParcelFileDescriptor =
        resolver.openFileDescriptor(uri, mode)
            ?: throw IOException("cannot open '$mode' descriptor for $uri")

    /** A descriptor is seekable unless the provider handed back a pipe. */
    private fun isSeekable(descriptor: ParcelFileDescriptor): Boolean = try {
        Os.lseek(descriptor.fileDescriptor, 0L, OsConstants.SEEK_CUR)
        true
    } catch (_: ErrnoException) {
        false
    }

    /** Copies a non-seekable provider stream into a temporary probe file. */
    private fun stageProbeInput(uri: Uri): File {
        val directory = File(context.cacheDir, STAGING_DIRECTORY)
        if (!directory.isDirectory && !directory.mkdirs()) {
            throw IOException("cannot create staging directory: $directory")
        }
        // Keep the source extension: the native probe dispatches on it, so a
        // `.media` suffix would classify WAV/MP3 data as video and reject it.
        val extension = uri.lastPathSegment
            ?.substringAfterLast('.', "")
            ?.filter { it.isLetterOrDigit() }
            ?.take(8)
            ?.takeIf { it.isNotEmpty() }
        val file = File.createTempFile("probe-", extension?.let { ".$it" } ?: ".media", directory)
        try {
            val input = resolver.openInputStream(uri)
                ?: throw IOException("cannot open input stream for $uri")
            input.use { stream ->
                file.outputStream().use { output ->
                    val buffer = ByteArray(AtomicStagingTransaction.COPY_BUFFER_SIZE)
                    var copied = 0L
                    while (true) {
                        val read = stream.read(buffer)
                        if (read < 0) break
                        copied += read
                        if (copied > maxStagedBytes) {
                            throw StagingLimitExceededException(maxStagedBytes)
                        }
                        output.write(buffer, 0, read)
                    }
                }
            }
        } catch (error: Throwable) {
            file.delete()
            throw error
        }
        return file
    }

    private fun displayName(ref: MediaRef, uri: Uri): String =
        sanitizeDisplayName(queryDisplayName(uri) ?: ref.displayName ?: uri.lastPathSegment, "media")

    private fun queryDisplayName(uri: Uri): String? = try {
        resolver
            .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
    } catch (_: SecurityException) {
        // Revoked or transient provider grant: the caller's fallback name wins.
        null
    } catch (_: IllegalArgumentException) {
        // Collection/tree URIs are not queryable as documents.
        null
    }

    private fun jobStagingRoot(): File = File(stagingRoot, "job-${newJobId()}")

    /**
     * Staging name for a single output. Keeps the target extension and, when
     * the provider name has none, appends the requested format so native target
     * inference never sees an extensionless file.
     */
    private fun stagedOutputName(request: ConversionRequest): String {
        val uri = Uri.parse(request.target.uri)
        // The provider may only expose the file name through a query; resolve it
        // before deriving the staged name so the extension is never lost.
        // A collection or tree URI is not a document: querying it returns a
        // listing entry (the first existing child), which would name the output
        // after an unrelated file.
        val providerName = if (
            SafRoutingPolicy.isMediaStoreCollection(request.target.uri) ||
            SafRoutingPolicy.isTreeUri(request.target.uri)
        ) {
            null
        } else {
            queryDisplayName(uri)
        }
        val base = sanitizeDisplayName(
            providerName ?: request.target.displayName ?: uri.lastPathSegment,
            "output",
        )
        if (base.substringAfterLast('.', "").isNotEmpty() && !base.endsWith('.')) return base
        val extension = when (request) {
            is ConversionRequest.ConvertAudio -> SafRoutingPolicy.resolveAudioFormat(request)
            else -> formatOf(request)
                ?.trim()
                ?.lowercase(Locale.ROOT)
                ?.removePrefix(".")
                ?.takeIf { it.isNotEmpty() }
        } ?: return base
        return "$base.$extension"
    }

    private fun requireEndpoint(endpoint: FfiMediaEndpoint?, role: String): FfiMediaEndpoint =
        requireNotNull(endpoint) { "$role endpoint missing for this operation" }

    private fun ensureNotCancelled(observer: ConversionObserver) {
        if (observer.isCancelled()) {
            throw CancellationException("conversion cancelled before write-back")
        }
    }

    private fun formatOf(request: ConversionRequest): String? = when (request) {
        is ConversionRequest.ConvertImage -> request.format
        is ConversionRequest.ConvertAudio -> request.format
        is ConversionRequest.RemuxVideo -> request.format
        is ConversionRequest.TranscodeVideo -> request.format
        is ConversionRequest.ExtractFrames -> request.format
        is ConversionRequest.StackImages -> request.format
    }

    companion object {
        const val STAGING_DIRECTORY = "fastconv-staging"

        /** Staging is app-cache space; 512 MiB bounds a single job's disk use. */
        const val DEFAULT_MAX_STAGED_BYTES = 512L * 1024 * 1024
    }
}
