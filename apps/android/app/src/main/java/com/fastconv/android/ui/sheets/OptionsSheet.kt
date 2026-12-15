package com.fastconv.android.ui.sheets

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.fastconv.android.ChromaSubsampling
import com.fastconv.android.CompressionLevel
import com.fastconv.android.R
import com.fastconv.android.TiffCompression
import com.fastconv.android.formatDisplayName
import com.fastconv.android.message
import com.fastconv.android.ui.components.ExpressiveWarningBanner
import com.fastconv.android.ui.components.StatusTone
import com.fastconv.android.ui.components.TonalStatusPill
import uniffi.fastconv_ffi.FfiCompiledCapabilities
import kotlin.math.roundToInt

/**
 * Context-sensitive encoding options shared by the workspaces.
 *
 * Only sections whose family is present in [targets] are rendered. A selected
 * MediaCodec backend that cannot serve the build or codec stays selected and
 * blocks Apply with an inline warning: it is never rewritten to CPU.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun OptionsSheet(
    targets: Set<OptionsTarget>,
    initial: OptionsDraft,
    capabilities: FfiCompiledCapabilities,
    onApply: (OptionsDraft) -> Unit,
    onDismiss: () -> Unit,
    formats: TargetFormats = TargetFormats(),
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    // Saveable so a rotation mid-edit does not silently discard the draft.
    var draft by rememberSaveable(stateSaver = OptionsDraft.Saver) {
        mutableStateOf(initial)
    }
    var tab by rememberSaveable { mutableIntStateOf(0) }
    // Raw track-index text lives here so Reset clears it and Apply can be
    // blocked while it is unparseable (the draft would otherwise keep a stale
    // value the field no longer shows).
    var trackText by rememberSaveable {
        mutableStateOf(initial.audioTrackIndex?.toString().orEmpty())
    }
    // Only the Audio section owns the track index; a hidden tab must never
    // block Apply.
    val trackValid = OptionsTarget.AUDIO !in targets ||
        trackText.isBlank() ||
        trackText.trim().toUIntOrNull() != null
    val issues = draft.validationIssues(capabilities, targets, formats)
    val sections = remember(targets) {
        OptionsTarget.entries.filter { it in targets }.ifEmpty { listOf(OptionsTarget.IMAGE) }
    }
    val activeTab = tab.coerceIn(0, sections.lastIndex)

    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .imePadding()
                .padding(horizontal = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            // Sticky header: title/reset stay put while the tab body scrolls.
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.options_sheet_title),
                    style = MaterialTheme.typography.headlineSmall,
                    modifier = Modifier
                        .weight(1f)
                        .semantics { heading() },
                )
                TextButton(
                    onClick = {
                        draft = OptionsDraft()
                        trackText = ""
                    },
                ) {
                    Text(
                        text = stringResource(R.string.fx_reset),
                        softWrap = false,
                    )
                }
            }
            if (sections.size > 1) {
                PrimaryTabRow(
                    selectedTabIndex = activeTab,
                    containerColor = Color.Transparent,
                ) {
                    sections.forEachIndexed { index, section ->
                        Tab(
                            selected = activeTab == index,
                            onClick = { tab = index },
                            text = { Text(section.label()) },
                        )
                    }
                }
            }
            Column(
                modifier = Modifier
                    .weight(1f, fill = false)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                when (sections[activeTab]) {
                    OptionsTarget.IMAGE -> ImageSection(draft, capabilities, formats) { draft = it }
                    OptionsTarget.AUDIO -> AudioSection(
                        draft = draft,
                        capabilities = capabilities,
                        formats = formats,
                        trackText = trackText,
                        trackValid = trackValid,
                        onTrackText = { text ->
                            trackText = text
                            if (text.isBlank()) {
                                draft = draft.copy(audioTrackIndex = null)
                            } else {
                                text.trim().toUIntOrNull()?.let {
                                    draft = draft.copy(audioTrackIndex = it)
                                }
                            }
                        },
                    ) { draft = it }
                    OptionsTarget.VIDEO -> VideoSection(draft, capabilities, formats) { draft = it }
                }
                if (issues.isNotEmpty()) {
                    Text(
                        text = stringResource(R.string.fx_validation_title),
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                    issues.distinct().forEach { issue ->
                        TonalStatusPill(
                            label = issue.message,
                            tone = StatusTone.ERROR,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
                if (OptionsTarget.AUDIO in targets && !trackValid) {
                    TonalStatusPill(
                        label = stringResource(R.string.options_track_index_invalid),
                        tone = StatusTone.ERROR,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }
            HorizontalDivider()
            Row(
                modifier = Modifier.padding(vertical = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(onClick = onDismiss, modifier = Modifier.weight(1f)) {
                    Text(stringResource(R.string.cancel))
                }
                Button(
                    onClick = {
                        onApply(draft)
                        onDismiss()
                    },
                    modifier = Modifier.weight(1f),
                    enabled = issues.isEmpty() && trackValid,
                ) {
                    Text(stringResource(R.string.fx_apply))
                }
            }
        }
    }
}

@Composable
private fun ImageSection(
    draft: OptionsDraft,
    capabilities: FfiCompiledCapabilities,
    formats: TargetFormats,
    onChange: (OptionsDraft) -> Unit,
) {
    // No "Image" heading here: the tab is already labeled Image.
    val targets = formats.image
    val losslessOnly = OptionsDraft.imageAllLosslessOnly(targets)
    val indexedOnly = OptionsDraft.imageAllIndexed(targets)
    val showsQuality = OptionsDraft.imageShowsQuality(targets)
    val showsLossless = OptionsDraft.imageShowsLossless(targets)
    when {
        indexedOnly -> {
            ImageNote(
                text = stringResource(R.string.options_gif_indexed_note),
            )
            // A flag carried over from a previous lossy/lossless target must
            // stay clearable here: validation rejects it for GIF and the
            // toggle is otherwise hidden, leaving Apply disabled.
            if (draft.lossless) {
                ToggleRow(
                    label = stringResource(R.string.options_lossless),
                    checked = true,
                    onCheckedChange = { onChange(draft.copy(lossless = it)) },
                )
            }
        }
        losslessOnly -> ImageNote(
            text = stringResource(
                R.string.options_image_lossless_note,
                targets.joinToString(" + ") { formatDisplayName(it) },
            ),
        )
        else -> {
            // Lossless hides quality only when every target has a lossless
            // mode; a mixed set with a lossy target still needs the slider.
            val qualityHiddenByLossless = draft.lossless && showsLossless &&
                targets.all { ImageFormatCapabilities.of(it).supportsLossless }
            if (showsQuality && !qualityHiddenByLossless) {
                SliderRow(
                    label = stringResource(R.string.options_quality),
                    display = draft.imageQuality.toString(),
                    value = draft.imageQuality.toFloat(),
                    range = 1f..100f,
                    onValueChange = {
                        onChange(draft.copy(imageQuality = it.roundToInt().toUByte()))
                    },
                )
            }
            if (showsLossless || draft.lossless) {
                ToggleRow(
                    label = stringResource(R.string.options_lossless),
                    checked = draft.lossless,
                    onCheckedChange = { onChange(draft.copy(lossless = it)) },
                )
            }
            if (!showsQuality && !showsLossless) {
                // Mixed set of formats without any lossy knob (e.g. PNG+GIF):
                // only call the set lossless when no target is indexed.
                val allLosslessOnly = targets.all {
                    ImageFormatCapabilities.of(it).losslessOnly
                }
                ImageNote(
                    text = stringResource(
                        if (allLosslessOnly) {
                            R.string.options_image_lossless_note
                        } else {
                            R.string.options_image_mixed_indexed_note
                        },
                        targets.joinToString(" + ") { formatDisplayName(it) },
                    ),
                )
            }
        }
    }
    if (OptionsDraft.imageShowsCompressionLevel(targets, draft.tiffCompression)) {
        SectionTitle(stringResource(R.string.options_image_compression))
        ChipRow(
            values = listOf<CompressionLevel?>(null) + CompressionLevel.entries,
            selected = draft.imageCompressionLevel,
            label = { level ->
                level?.label() ?: stringResource(R.string.options_auto)
            },
            onSelect = { onChange(draft.copy(imageCompressionLevel = it)) },
        )
    }
    if (OptionsDraft.imageShowsTiffCompression(targets)) {
        SectionTitle(stringResource(R.string.options_image_tiff_compression))
        ChipRow(
            values = listOf<TiffCompression?>(null) + TiffCompression.entries,
            selected = draft.tiffCompression,
            label = { compression ->
                compression?.label() ?: stringResource(R.string.options_tiff_auto_deflate)
            },
            onSelect = { onChange(draft.copy(tiffCompression = it)) },
        )
    }
    if (OptionsDraft.imageShowsChroma(targets)) {
        SectionTitle(stringResource(R.string.options_image_chroma))
        ChipRow(
            values = listOf<ChromaSubsampling?>(null) + ChromaSubsampling.entries,
            selected = draft.imageChroma,
            label = { chroma ->
                chroma?.label() ?: stringResource(R.string.options_auto)
            },
            onSelect = { onChange(draft.copy(imageChroma = it)) },
        )
    }
    if (capabilities.imageOutputs.isEmpty()) {
        Text(stringResource(R.string.options_no_image_outputs))
    }
}

@Composable
private fun ImageNote(text: String) {
    Text(
        text = text,
        style = MaterialTheme.typography.bodyMedium,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@Composable
private fun CompressionLevel.label(): String = when (this) {
    CompressionLevel.FAST -> stringResource(R.string.options_compression_fast)
    CompressionLevel.BALANCED -> stringResource(R.string.options_compression_balanced)
    CompressionLevel.BEST -> stringResource(R.string.options_compression_best)
}

@Composable
private fun TiffCompression.label(): String = when (this) {
    TiffCompression.DEFLATE -> stringResource(R.string.options_tiff_deflate)
    TiffCompression.LZW -> stringResource(R.string.options_tiff_lzw)
    TiffCompression.PACKBITS -> stringResource(R.string.options_tiff_packbits)
    TiffCompression.NONE -> stringResource(R.string.options_tiff_none)
}

@Composable
private fun ChromaSubsampling.label(): String = when (this) {
    ChromaSubsampling.YUV420 -> stringResource(R.string.options_chroma_420)
    ChromaSubsampling.YUV444 -> stringResource(R.string.options_chroma_444)
}

@Composable
private fun AudioSection(
    draft: OptionsDraft,
    capabilities: FfiCompiledCapabilities,
    formats: TargetFormats,
    trackText: String,
    trackValid: Boolean,
    onTrackText: (String) -> Unit,
    onChange: (OptionsDraft) -> Unit,
) {
    SectionTitle(stringResource(R.string.options_audio_codec))
    ChipRow(
        values = listOf<String?>(null) + OptionsDraft.audioCodecsFor(formats.audio, capabilities),
        selected = draft.audioCodec,
        label = { it?.let(::formatDisplayName) ?: stringResource(R.string.options_auto) },
        onSelect = { onChange(draft.copy(audioCodec = it)) },
    )
    SectionTitle(stringResource(R.string.options_rate_control))
    val losslessAudio = OptionsDraft.audioIsLossless(draft.audioCodec, formats.audio)
    if (losslessAudio) {
        // PCM/FLAC/ALAC are lossless: quality and bitrate do not apply.
        Text(
            text = stringResource(
                R.string.options_audio_lossless_note,
                formatDisplayName(
                    draft.audioCodec
                        ?: formats.audio.firstOrNull().orEmpty(),
                ),
            ),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    } else {
        RateControlPicker(
            target = OptionsTarget.AUDIO,
            mode = draft.audioRateControl,
            onMode = { onChange(draft.copy(audioRateControl = it)) },
        )
    }
    SectionTitle(stringResource(R.string.options_sample_rate))
    ChipRow(
        values = listOf<UInt?>(null, 44_100u, 48_000u, 96_000u),
        selected = draft.audioSampleRate,
        label = { it?.let { rate -> "$rate Hz" } ?: stringResource(R.string.options_auto) },
        onSelect = { onChange(draft.copy(audioSampleRate = it)) },
    )
    SectionTitle(stringResource(R.string.options_channels))
    ChipRow(
        values = listOf<UShort?>(null, 1u, 2u, 6u, 8u),
        selected = draft.audioChannels,
        label = { it?.let { count -> "$count ch" } ?: stringResource(R.string.options_auto) },
        onSelect = { onChange(draft.copy(audioChannels = it)) },
    )
    // Bit depth is a PCM-family setting: WAV/AIFF, FLAC and ALAC accept it,
    // lossy codecs ignore it.
    if (OptionsDraft.audioSupportsBitDepth(draft.audioCodec, formats.audio)) {
        SectionTitle(stringResource(R.string.options_bit_depth))
        // Choices follow the resolved codec: ALAC is 16-bit only, FLAC caps at
        // 24-bit. Auto stays first so an incompatible retained value is
        // always clearable.
        ChipRow(
            values = OptionsDraft.audioBitDepthChoices(draft.audioCodec, formats.audio),
            selected = draft.audioBitDepth,
            label = { it?.name ?: stringResource(R.string.options_auto) },
            onSelect = { onChange(draft.copy(audioBitDepth = it)) },
        )
    }
    NumberField(
        label = stringResource(R.string.options_track_index),
        value = trackText,
        onValueChange = onTrackText,
        modifier = Modifier.fillMaxWidth(),
        isError = !trackValid,
    )
}

@Composable
private fun VideoSection(
    draft: OptionsDraft,
    capabilities: FfiCompiledCapabilities,
    formats: TargetFormats,
    onChange: (OptionsDraft) -> Unit,
) {
    val allAnimation = formats.video.isNotEmpty() &&
        formats.video.all { OptionsDraft.isAnimationContainer(it, capabilities) }
    if (allAnimation) {
        // Animated image targets are CPU image encoders: no video codec, no
        // encoder backend, no audio track. Quality is the only knob that maps.
        val quality = (draft.videoRateControl as? RateControlMode.Quality)?.value ?: 80u
        SliderRow(
            label = stringResource(R.string.options_quality),
            display = quality.toString(),
            value = quality.toFloat(),
            range = 1f..100f,
            onValueChange = {
                onChange(
                    draft.copy(
                        videoRateControl = RateControlMode.Quality(it.roundToInt().toUByte()),
                    ),
                )
            },
        )
        Text(
            text = stringResource(R.string.options_animation_note),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        return
    }
    SectionTitle(stringResource(R.string.options_video_codec))
    ChipRow(
        values = listOf<String?>(null) + OptionsDraft.selectableVideoCodecs(capabilities),
        selected = draft.videoCodec,
        label = { it?.let(::formatDisplayName) ?: stringResource(R.string.options_auto) },
        onSelect = { onChange(draft.copy(videoCodec = it)) },
    )
    RateControlPicker(
        target = OptionsTarget.VIDEO,
        mode = draft.videoRateControl,
        onMode = { onChange(draft.copy(videoRateControl = it)) },
    )
    SectionTitle(stringResource(R.string.options_video_backend))
    ChipRow(
        values = EncodeBackend.all,
        selected = draft.videoBackend,
        label = { backend ->
            when (backend) {
                EncodeBackend.Auto -> stringResource(R.string.options_backend_auto)
                EncodeBackend.Cpu -> stringResource(R.string.options_backend_cpu)
                EncodeBackend.MediaCodec -> stringResource(R.string.options_backend_mediacodec)
            }
        },
        onSelect = { onChange(draft.copy(videoBackend = it)) },
        // Unavailable MediaCodec is disabled instead of a tappable dead end;
        // an already-selected unavailable backend stays tappable so the user
        // can move away from it. The inline hint below says why.
        enabled = { backend ->
            backend != EncodeBackend.MediaCodec ||
                draft.videoBackend == EncodeBackend.MediaCodec ||
                draft.mediaCodecAvailable(capabilities)
        },
    )
    // Distinguish "this build/device cannot encode with MediaCodec" from
    // "no MediaCodec-servable codec is picked yet" so the hint stays true.
    if (!capabilities.mediacodecVideoOutputSupported || !capabilities.mediacodecCompiled) {
        Text(
            text = stringResource(R.string.options_mediacodec_encode_unavailable),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    } else if (!draft.mediaCodecAvailable(capabilities)) {
        Text(
            text = stringResource(R.string.options_mediacodec_pick_codec),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
    if (draft.videoBackend == EncodeBackend.MediaCodec && !draft.mediaCodecAvailable(capabilities)) {
        ExpressiveWarningBanner(
            message = stringResource(
                R.string.options_mediacodec_unavailable,
                draft.videoCodec ?: stringResource(R.string.options_auto),
            ),
        )
    }
    SectionTitle(stringResource(R.string.options_audio_codec))
    ChipRow(
        values = listOf<String?>(null) +
            OptionsDraft.videoAudioCodecsFor(formats.video, capabilities) +
            OptionsDraft.VIDEO_AUDIO_PASSTHROUGH,
        selected = draft.videoAudioCodec,
        label = { it?.let(::formatDisplayName) ?: stringResource(R.string.options_auto) },
        onSelect = { codec ->
            onChange(
                if (codec in OptionsDraft.VIDEO_AUDIO_PASSTHROUGH) {
                    draft.copy(
                        videoAudioCodec = codec,
                        videoAudioBitrateKbps = null,
                        videoAudioSampleRate = null,
                        videoAudioChannels = null,
                    )
                } else {
                    draft.copy(videoAudioCodec = codec)
                },
            )
        },
    )
    // Never render a slider at its minimum while the label claims "Auto":
    // Auto means no explicit bitrate, so the slider only exists once a value
    // was actually chosen.
    val audioBitrate = draft.videoAudioBitrateKbps
    if (audioBitrate == null) {
        TextButton(
            onClick = {
                onChange(draft.copy(videoAudioBitrateKbps = DEFAULT_VIDEO_AUDIO_BITRATE_KBPS))
            },
        ) {
            Text(stringResource(R.string.options_set_bitrate))
        }
    } else {
        SliderRow(
            label = stringResource(R.string.options_audio_bitrate),
            display = "$audioBitrate kbps",
            value = audioBitrate.toFloat(),
            // A zero bitrate is never a valid audio setting: the slider starts
            // at the smallest encoder-supported rate.
            range = OptionsDraft.BITRATE_RANGE.first.toFloat()..
                OptionsDraft.BITRATE_RANGE.last.toFloat(),
            onValueChange = {
                onChange(draft.copy(videoAudioBitrateKbps = it.roundToInt().toUInt()))
            },
        )
        TextButton(onClick = { onChange(draft.copy(videoAudioBitrateKbps = null)) }) {
            Text(stringResource(R.string.options_use_auto))
        }
    }
    SectionTitle(stringResource(R.string.options_sample_rate))
    ChipRow(
        values = listOf<UInt?>(null, 44_100u, 48_000u, 96_000u),
        selected = draft.videoAudioSampleRate,
        label = { it?.let { rate -> "$rate Hz" } ?: stringResource(R.string.options_auto) },
        onSelect = { onChange(draft.copy(videoAudioSampleRate = it)) },
    )
    SectionTitle(stringResource(R.string.options_channels))
    ChipRow(
        values = listOf<UShort?>(null, 1u, 2u, 6u, 8u),
        selected = draft.videoAudioChannels,
        label = { it?.let { count -> "$count ch" } ?: stringResource(R.string.options_auto) },
        onSelect = { onChange(draft.copy(videoAudioChannels = it)) },
    )
}

/** Quality/bitrate segmented control; the sealed mode keeps them exclusive. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RateControlPicker(
    target: OptionsTarget,
    mode: RateControlMode?,
    onMode: (RateControlMode?) -> Unit,
) {
    FlowRow(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        // Auto clears the mode again, so a video job can return to stream copy
        // without resetting every tab.
        FilterChip(
            selected = mode == null,
            onClick = { onMode(null) },
            label = { Text(stringResource(R.string.options_auto)) },
        )
        FilterChip(
            selected = mode is RateControlMode.Quality,
            onClick = {
                onMode(RateControlMode.Quality((mode as? RateControlMode.Quality)?.value ?: 80u))
            },
            label = { Text(stringResource(R.string.options_rate_quality)) },
        )
        FilterChip(
            selected = mode is RateControlMode.Bitrate,
            onClick = {
                onMode(
                    RateControlMode.Bitrate(
                        (mode as? RateControlMode.Bitrate)?.kbps
                            ?: if (target == OptionsTarget.VIDEO) 4_000u else 192u,
                    ),
                )
            },
            label = { Text(stringResource(R.string.options_rate_bitrate)) },
        )
    }
    when (mode) {
        null -> Text(
            // Audio has no video stream to copy; the audio hint must not talk
            // about stream-copying video.
            text = stringResource(
                if (target == OptionsTarget.AUDIO) {
                    R.string.options_rate_audio_auto_hint
                } else {
                    R.string.options_rate_auto_hint
                },
            ),
            style = MaterialTheme.typography.bodySmall,
        )
        is RateControlMode.Quality -> SliderRow(
            label = stringResource(R.string.options_quality),
            display = mode.value.toString(),
            value = mode.value.toFloat(),
            range = 1f..100f,
            onValueChange = { onMode(RateControlMode.Quality(it.roundToInt().toUByte())) },
        )
        is RateControlMode.Bitrate -> SliderRow(
            label = stringResource(R.string.options_bitrate),
            display = "${mode.kbps} kbps",
            value = mode.kbps.toFloat(),
            range = if (target == OptionsTarget.VIDEO) {
                OptionsDraft.VIDEO_BITRATE_RANGE.first.toFloat()..
                    OptionsDraft.VIDEO_BITRATE_RANGE.last.toFloat()
            } else {
                OptionsDraft.BITRATE_RANGE.first.toFloat()..
                    OptionsDraft.BITRATE_RANGE.last.toFloat()
            },
            onValueChange = { onMode(RateControlMode.Bitrate(it.roundToInt().toUInt())) },
        )
    }
}

@Composable
private fun OptionsTarget.label(): String = when (this) {
    OptionsTarget.IMAGE -> stringResource(R.string.options_target_image)
    OptionsTarget.AUDIO -> stringResource(R.string.options_target_audio)
    OptionsTarget.VIDEO -> stringResource(R.string.options_target_video)
}

/** First explicit video-audio bitrate the "Set bitrate" action offers. */
private const val DEFAULT_VIDEO_AUDIO_BITRATE_KBPS: UInt = 192u
